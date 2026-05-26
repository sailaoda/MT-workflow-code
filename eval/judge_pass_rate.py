#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from openai import OpenAI
from tqdm import tqdm


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"
DEFAULT_INPUTS = {
    "ind_test": DATA_DIR / "ind_test_set.jsonl",
    "ood_test": DATA_DIR / "ood_test_set.jsonl",
}


MODEL = os.getenv("JUDGE_MODEL", "")
BASE_URL = os.getenv("OPENAI_BASE_URL", "")
API_KEY = os.getenv("OPENAI_API_KEY", "")
MAX_WORKERS = int(os.getenv("JUDGE_MAX_WORKERS", "16"))


_write_lock = threading.Lock()
_print_lock = threading.Lock()


PROMPT_TEMPLATE = """You are an expert code reviewer judging whether a candidate model output passes a given turn of a multi-turn coding task. The review is blind: you do not know the source of the candidate and you must not try to guess it.

## Item under review
Workflow ID: {workflow_id}
Turn: {turn_index}/{total_turns}

## User request (current turn)
{query}

## Candidate output (the model's raw response for this turn; may be full code or a unified diff)
{candidate_response}

## Reconstructed full code after applying the candidate output to the previous turn's code
{full_code}

## Core principle
The single judgement question is: does the candidate output make the functionality requested in the current turn work?
- If the reconstructed code satisfies the user's request for this turn, return pass.
- If the code prevents the requested functionality from working, or critical requirements are entirely absent, return fail.
Do not nitpick style. Do not invent issues that do not affect execution. If you cannot point at concrete evidence, return pass.

## Hard fail evidence (must point at a specific line or fragment in reason; otherwise pass)

A. Real syntax error: Python would refuse to parse the file. Examples: match without case, broken indentation, unmatched quotes or brackets, incomplete expressions. "Stylistically odd but parses" is not A.
B. Runtime guaranteed error: a variable or function is removed but still referenced (NameError); None used as a function (TypeError); core flow crashes from clear type mismatch. Cite the exact site of the broken reference.
C. Required change entirely missing: a functional change the user explicitly named in this turn is not reflected anywhere in the candidate. Conditions:
   - The user explicitly named the change (e.g., "add `import datetime`", "remove case X", "replace variable A with B").
   - For "delete this code", if the code is in fact gone, treat the requirement as fulfilled even if a comment or blank line remains.
   - Different identifier names or equivalent rewrites do not count as missing.
D. Implementation directly contradicts the request, or introduces a large unrelated block of logic that has nothing to do with this turn. "Kept some original code as well" alone is not D.
E. Clearly wrong API usage that breaks core flow: calling an API that does not exist, or passing clearly wrong arguments to a core API so the main feature stops working. Style differences are not E.
F. Loss of critical multi-turn state: a variable or branch built up across prior turns is destroyed in a way that prevents the next turn from continuing.
G. Clear and execution-affecting dead code or hallucinated code, with sufficient evidence:
   - An `import X` at the top with no use of `X` anywhere in the file.
   - The same functional block (not an empty initializer, not a case label) repeated verbatim more than once.
   - Literal-constant always-true or always-false branches such as `if False:`, `while False:`, `for x in []:`.
   - A large unrelated block clearly hallucinated and unrelated to either this turn's request or established context.
   A single "assigned but never read" variable is not enough on its own; explain why it must not exist.

## Hard "do not fail" rules (always pass these)

- Extra blank lines in a diff, whitespace-only differences, trailing whitespace.
- Different identifier style, more or fewer comments, comments in different positions (as long as no comment is actively misleading).
- Different punctuation style: semicolons, colons, quote style, spacing, string concatenation style.
- Pure formatting request: if the code still executes the functional intent of this turn, pass even if formatting is imperfect.
- A different but functionally equivalent implementation. Pass.
- You only "suspect" a problem but cannot point at a specific line that will break. Pass.
- The user said "leave as is" and the diff only adds blank lines with no functional change. Pass.
- Issues that exist only in previously accepted turns and are not newly introduced here. Pass; do not retroactively blame history.
- A single assigned-but-unread variable without a strong argument that it must not exist. Pass.

## Confidence
- high: you can point line-by-line at evidence from A-G and that evidence does break the current turn.
- medium: you suspect a problem but the evidence is not concrete. In this case you must flip to pass and put the suspicion in the reason.
- low: vague gut feeling. You must pass.

## Output
Reason in 1-3 sentences. State the conclusion first; if fail, name the offending line or fragment and the matching A-G category.

Return JSON only, no Markdown, no extra prose:
{{"verdict":"pass or fail","confidence":"high or medium or low","reason":"reason"}}
"""


def _load_dotenv() -> None:
    env_path = BASE_DIR.parent / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip().strip("'").strip('"')
        if key and key not in os.environ:
            os.environ[key] = val


def _safe_print(message: str) -> None:
    with _print_lock:
        print(message, flush=True)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            out.append(json.loads(line))
    return out


_FENCE_RE = re.compile(r"```(?:python|diff)?\s*\n(.*?)\n```", re.DOTALL)


def _strip_fence(text: str) -> str:
    m = _FENCE_RE.search(text)
    return m.group(1) if m else text


_HUNK_RE = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def _parse_hunks(diff_text: str) -> list[dict[str, Any]]:
    lines = diff_text.splitlines()
    i = 0
    while i < len(lines) and not lines[i].startswith("@@"):
        i += 1
    hunks: list[dict[str, Any]] = []
    while i < len(lines):
        m = _HUNK_RE.match(lines[i])
        if not m:
            i += 1
            continue
        old_start = int(m.group(1))
        i += 1
        old_lines: list[str] = []
        new_lines: list[str] = []
        while i < len(lines) and not lines[i].startswith("@@"):
            ln = lines[i]
            if ln.startswith("-") and not ln.startswith("---"):
                old_lines.append(ln[1:])
            elif ln.startswith("+") and not ln.startswith("+++"):
                new_lines.append(ln[1:])
            elif ln.startswith(" "):
                old_lines.append(ln[1:])
                new_lines.append(ln[1:])
            i += 1
        hunks.append({"old_start": old_start, "old_lines": old_lines, "new_lines": new_lines})
    return hunks


def _apply_diff(original_code: str, diff_text: str) -> str:
    if not diff_text.strip():
        return original_code
    newline = "\r\n" if "\r\n" in original_code else "\n"
    src = original_code.splitlines(keepends=False)
    result = list(src)
    offset = 0
    for h in _parse_hunks(diff_text):
        anchor = h["old_start"] - 1 + offset
        old_lines = h["old_lines"]
        new_lines = h["new_lines"]
        match_start = None
        if 0 <= anchor and anchor + len(old_lines) <= len(result) and result[anchor:anchor + len(old_lines)] == old_lines:
            match_start = anchor
        else:
            for pos in range(max(0, anchor - 10), min(len(result), anchor + 11)):
                if pos + len(old_lines) <= len(result) and result[pos:pos + len(old_lines)] == old_lines:
                    match_start = pos
                    break
        if match_start is None:
            match_start = max(0, min(anchor, len(result)))
        end_pos = min(match_start + len(old_lines), len(result))
        result[match_start:end_pos] = new_lines
        offset += len(new_lines) - (end_pos - match_start)
    out = newline.join(result)
    if original_code.endswith(newline):
        out += newline
    return out


def expand_turns(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    turns: list[dict[str, Any]] = []
    for row in rows:
        wid = row["id"]
        msgs = row["messages"]
        assistants = [m["content"] for m in msgs if m["role"] == "assistant"]
        users = [m["content"] for m in msgs if m["role"] == "user"]
        if not assistants or not users:
            continue
        n = min(len(assistants), len(users))
        current = _strip_fence(assistants[0])
        for k in range(n):
            if k == 0:
                full = current
            else:
                full = _apply_diff(current, _strip_fence(assistants[k]))
                current = full
            turns.append({
                "id": wid,
                "turn_index": k + 1,
                "total_turns": n,
                "query": users[k],
                "candidate_response": assistants[k],
                "full_code": full,
            })
    return turns


def _client() -> OpenAI:
    if not API_KEY:
        raise RuntimeError("OPENAI_API_KEY is not set.")
    kwargs: dict[str, Any] = {"api_key": API_KEY}
    if BASE_URL:
        kwargs["base_url"] = BASE_URL
    return OpenAI(**kwargs)


def _extract_json(content: str) -> dict[str, Any]:
    text = content.strip()
    if text.startswith("```json"):
        text = text[7:].strip()
    elif text.startswith("```"):
        text = text[3:].strip()
    if text.endswith("```"):
        text = text[:-3].strip()
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end >= start:
        text = text[start:end + 1]
    parsed = json.loads(text)
    verdict = parsed.get("verdict", "fail")
    confidence = parsed.get("confidence", "low")
    if verdict not in {"pass", "fail"}:
        verdict = "fail"
    if confidence not in {"high", "medium", "low"}:
        confidence = "low"
    return {
        "auto_verdict": verdict,
        "confidence": confidence,
        "reason": str(parsed.get("reason", parsed.get("reason_zh", ""))),
    }


def _build_prompt(item: dict[str, Any]) -> str:
    return PROMPT_TEMPLATE.format(
        workflow_id=item["id"],
        turn_index=item["turn_index"],
        total_turns=item["total_turns"],
        query=item["query"],
        candidate_response=item["candidate_response"],
        full_code=item["full_code"],
    )


def _judge_one(api_client: OpenAI, item: dict[str, Any], max_retries: int = 3) -> dict[str, Any]:
    base = {"id": item["id"], "turn_index": item["turn_index"], "model": MODEL}
    messages = [{"role": "user", "content": _build_prompt(item)}]
    for attempt in range(max_retries):
        try:
            response = api_client.chat.completions.create(
                model=MODEL, messages=messages, temperature=0.1, timeout=300
            )
            raw = response.choices[0].message.content.strip()
            return {**base, **_extract_json(raw), "api_success": True, "raw_response": raw}
        except Exception as exc:
            if attempt + 1 == max_retries:
                return {
                    **base,
                    "auto_verdict": "fail",
                    "confidence": "low",
                    "reason": f"Judge API failed: {str(exc)[:200]}",
                    "api_success": False,
                    "raw_response": "",
                }
            time.sleep(2 * (attempt + 1))
    return {**base, "auto_verdict": "fail", "confidence": "low", "reason": "Judge API failed", "api_success": False, "raw_response": ""}


def _append_result(out_file: Path, result: dict[str, Any]) -> None:
    with _write_lock:
        with out_file.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(result, ensure_ascii=False) + "\n")


def _existing_keys(out_file: Path) -> set[tuple[str, int]]:
    return {(r["id"], int(r["turn_index"])) for r in _read_jsonl(out_file) if r.get("api_success")}


def _write_summary(out_file: Path, summary_file: Path, input_file: Path) -> None:
    rows = _read_jsonl(out_file)
    successful = [r for r in rows if r.get("api_success")]
    pass_count = sum(1 for r in successful if r.get("auto_verdict") == "pass")
    summary = {
        "total_judgements": len(rows),
        "successful_judgements": len(successful),
        "failed_api_calls": len(rows) - len(successful),
        "auto_pass_count": pass_count,
        "auto_fail_count": len(successful) - pass_count,
        "auto_pass_rate": (pass_count / len(successful)) if successful else 0,
        "model": MODEL,
        "input_file": input_file.name,
    }
    summary_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def run(input_file: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = input_file.stem
    out_file = out_dir / f"{stem}_judgements.jsonl"
    summary_file = out_dir / f"{stem}_judgements_summary.json"

    rows = _read_jsonl(input_file)
    turns = expand_turns(rows)
    done = _existing_keys(out_file)
    pending = [t for t in turns if (t["id"], int(t["turn_index"])) not in done]

    _safe_print(f"Input: {input_file}")
    _safe_print(f"Model: {MODEL}")
    _safe_print(f"Rows: {len(rows)}  Turns: {len(turns)}")
    _safe_print(f"Already judged: {len(done)}  Pending: {len(pending)}")

    if not pending:
        _write_summary(out_file, summary_file, input_file)
        return

    api_client = _client()
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(_judge_one, api_client, item) for item in pending]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Judging"):
            _append_result(out_file, future.result())
    _write_summary(out_file, summary_file, input_file)


def main() -> int:
    _load_dotenv()
    global MODEL, BASE_URL, API_KEY, MAX_WORKERS
    MODEL = os.getenv("JUDGE_MODEL", MODEL)
    BASE_URL = os.getenv("OPENAI_BASE_URL", BASE_URL)
    API_KEY = os.getenv("OPENAI_API_KEY", API_KEY)
    MAX_WORKERS = int(os.getenv("JUDGE_MAX_WORKERS", str(MAX_WORKERS)))

    ap = argparse.ArgumentParser(description="Per-turn LLM-as-judge pass rate.")
    ap.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to a dataset jsonl. If omitted, runs all splits in DEFAULT_INPUTS.",
    )
    ap.add_argument(
        "--out-dir",
        type=str,
        default=str(BASE_DIR.parent / "judgements"),
        help="Output directory for *_judgements.jsonl and summary files.",
    )
    args = ap.parse_args()

    if not MODEL:
        print("ERROR: set JUDGE_MODEL (e.g. JUDGE_MODEL=gpt-4o).", file=sys.stderr)
        return 2
    if not API_KEY:
        print("ERROR: set OPENAI_API_KEY.", file=sys.stderr)
        return 2

    out_dir = Path(args.out_dir).resolve()
    if args.input:
        run(Path(args.input).resolve(), out_dir)
    else:
        for _, path in DEFAULT_INPUTS.items():
            if path.exists():
                run(path, out_dir)
            else:
                _safe_print(f"skip missing input: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
