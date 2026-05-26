#!/usr/bin/env python3
# coding: utf-8

import difflib
import re
import sys

def generate_diff(original_code, updated_code, context=1):
    """
    Generate diff between two code strings
    
    Args:
        original_code (str): Original code
        updated_code (str): Updated code
        context (int): Number of context lines around changes, default 1
    
    Returns:
        str: Generated diff
    """
    diff = difflib.unified_diff(
        original_code.splitlines(keepends=False),
        updated_code.splitlines(keepends=False),
        fromfile="---",
        tofile="+++",
        lineterm="",
        n=context
    )
    
    diff_text = "\n".join(diff)
    
    return diff_text

def apply_diff_patch(original_code, diff_text):
    """
    Apply diff to original code to generate updated code
    
    Args:
        original_code (str): Original code
        diff_text (str): Diff text
    
    Returns:
        str: Updated code
    """
    if not diff_text or diff_text.strip() == "":
        return original_code
    
    try:
        newline = "\r\n" if "\r\n" in original_code else "\n"
        from io import StringIO
        import sys
        
        orig_file = StringIO(original_code)
        
        from unittest.mock import patch
        import io
        
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        
        try:
            patched_output = StringIO()
            sys.stdout = patched_output
            sys.stderr = StringIO()
            
            orig_lines = original_code.splitlines(keepends=False)
            hunks = parse_unified_diff(diff_text)
            
            result_lines = apply_hunks(orig_lines, hunks)
            
            result = newline.join(result_lines)
            
            if original_code.endswith(newline):
                result += newline
                
            return result
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr
    except Exception as e:
        return original_code

def parse_unified_diff(diff_text):
    hunks = []
    lines = diff_text.splitlines(keepends=False)
    i = 0
    
    while i < len(lines) and not lines[i].startswith("@@"):
        i += 1
    
    while i < len(lines):
        if lines[i].startswith("@@"):
            match = re.match(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", lines[i])
            if not match:
                i += 1
                continue
            
            old_start = int(match.group(1))
            old_count = int(match.group(2)) if match.group(2) else 1
            new_start = int(match.group(3))
            new_count = int(match.group(4)) if match.group(4) else 1
            
            i += 1
            old_lines = []
            new_lines = []
            
            hunk_start = i
            while i < len(lines) and not lines[i].startswith("@@"):
                if lines[i].startswith("-"):
                    old_lines.append(lines[i][1:])
                elif lines[i].startswith("+"):
                    new_lines.append(lines[i][1:])
                elif lines[i].startswith(" "):
                    old_lines.append(lines[i][1:])
                    new_lines.append(lines[i][1:])
                i += 1
            
            hunks.append({
                'old_start': old_start,
                'old_count': old_count,
                'new_start': new_start,
                'new_count': new_count,
                'old_lines': old_lines,
                'new_lines': new_lines,
                'hunk_lines': lines[hunk_start:i]
            })
        else:
            i += 1
    
    return hunks

def apply_hunks(lines, hunks):
    result = lines.copy()
    offset = 0
    
    for hunk in hunks:
        old_start = hunk['old_start'] - 1
        adjusted_start = old_start + offset
        old_lines = hunk['old_lines']
        new_lines = hunk['new_lines']
        
        match_start = None
        exact_match = False
        
        if (adjusted_start >= 0 and 
            adjusted_start + len(old_lines) <= len(result) and 
            result[adjusted_start:adjusted_start+len(old_lines)] == old_lines):
            match_start = adjusted_start
            exact_match = True
        
        if not exact_match:
            search_range = 10
            for pos in range(max(0, adjusted_start - search_range), 
                           min(len(result), adjusted_start + search_range + 1)):
                if (pos + len(old_lines) <= len(result) and
                    all(a == b for a, b in zip(result[pos:pos+len(old_lines)], old_lines))):
                    match_start = pos
                    exact_match = True
                    break
        
        if not exact_match:
            match_start = adjusted_start
            if match_start < 0:
                match_start = 0
            elif match_start >= len(result):
                match_start = len(result) - 1
        
        if match_start is not None:
            end_pos = min(match_start + len(old_lines), len(result))
            result[match_start:end_pos] = new_lines
            offset += len(new_lines) - (end_pos - match_start)
    
    return result

def restore_from_diff(first_code, diffs):
    """
    Restore all rounds of code from the first complete code and a series of diffs
    
    Args:
        first_code (str): The first round of complete code
        diffs (list): A list of diffs for subsequent rounds
    
    Returns:
        list: A list of all rounds of complete code
    """
    codes = [first_code]
    current_code = first_code
    
    for diff in diffs:
        updated_code = apply_diff_patch(current_code, diff)
        codes.append(updated_code)
        current_code = updated_code
    
    return codes

def normalize_newlines(text):
    """
    Normalize the line breaks in the text to ensure consistent comparison across platforms
    Only used for comparison, does not change the original code
    
    Args:
        text (str): Input text
    
    Returns:
        str: Normalized text
    """
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    return text

def test_diff():
    print("Testing diff generation and restoration")
    
    original_code1 = """def hello():
    print("Hello, world!")
    

x = 42
"""

    updated_code1 = """def hello():
    print("Hello, updated world!")
    

y = 100
x = 43
"""

    print("\n=== Test sample 1: Simple code modification (with empty lines) ===")
    print("Original code (using \\n for line breaks):")
    print(repr(original_code1))
    print("Updated code (using \\n for line breaks):")
    print(repr(updated_code1))
    
    diff1 = generate_diff(original_code1, updated_code1)
    print("\nGenerated diff:")
    print(diff1)
    
    restored_code1 = apply_diff_patch(original_code1, diff1)
    print("\nRestored code (using \\n for line breaks):")
    print(repr(restored_code1))
    
    print("\nRestored code matches original updated code:", restored_code1 == updated_code1)
    if restored_code1 != updated_code1:
        print("\nDifferences (byte-by-byte comparison):")
        for i, (c1, c2) in enumerate(zip(updated_code1, restored_code1)):
            if c1 != c2:
                print(f"Position {i}: Expected '{repr(c1)}', Actual '{repr(c2)}'")
        
        if len(updated_code1) != len(restored_code1):
            print(f"Length mismatch: Expected {len(updated_code1)}, Actual {len(restored_code1)}")
    
    original_code2 = """# Initialize configuration
config = {
    "name": "test",
    "version": "1.0",
    "debug": False
}

def process_data(data):
    result = []
    for item in data:
        if item > 0:
            result.append(item * 2)
    return result

def main():
    data = [1, 2, 3, -1, 4, -2]
    processed = process_data(data)
    
if __name__ == "__main__":
    main()
"""

    updated_code2 = """# Initialize configuration
config = {
    "name": "test",
    "version": "1.1",
    "debug": True,
    "log_level": "info"
}

def process_data(data):
    result = []
    for item in data:
        if item > 0:
            result.append(item * 2)
        else:
            result.append(0)
    return result

def log(message, level="info"):
    if config["debug"]:
        print(f"[{level.upper()}] {message}")

def main():
    log("Program started")
    data = [1, 2, 3, -1, 4, -2]
    processed = process_data(data)
    log("Data processing completed")
    print("Processing result:", processed)
    
if __name__ == "__main__":
    main()
"""

    print("\n\n=== Test sample 2: Large code modification ===")
    
    for ctx in [0, 1, 2, 3]:
        print(f"\n--- Using context={ctx} ---")
        diff2 = generate_diff(original_code2, updated_code2, context=ctx)
        print(f"Generated diff (context={ctx}):")
        print(diff2)
        
        restored_code2 = apply_diff_patch(original_code2, diff2)
        
        is_match = restored_code2 == updated_code2
        print(f"Restored code matches original updated code: {is_match}")
        
        if not is_match:
            print(f"Length mismatch: Expected {len(updated_code2)}, Actual {len(restored_code2)}")
            updated_lines = updated_code2.splitlines()
            restored_lines = restored_code2.splitlines()
            
            for i, (line1, line2) in enumerate(zip(updated_lines, restored_lines)):
                if line1 != line2:
                    print(f"First different line {i+1}:")
                    print(f"   Expected: '{line1}'")
                    print(f"   Actual: '{line2}'")
                    break
            
            if len(updated_lines) != len(restored_lines):
                print(f"Line count mismatch: Expected {len(updated_lines)}, Actual {len(restored_lines)}")
    
    original_code3 = """line1

line2
line3

line4
"""

    updated_code3 = """line1
line2

line3

line4
"""

    print("\n\n=== Test sample 3: Empty line handling ===")
    print("Original code (using \\n for line breaks):")
    print(repr(original_code3))
    print("Updated code (using \\n for line breaks):")
    print(repr(updated_code3))
    
    diff3 = generate_diff(original_code3, updated_code3)
    print("\nGenerated diff:")
    print(diff3)
    
    restored_code3 = apply_diff_patch(original_code3, diff3)
    print("\nRestored code (using \\n for line breaks):")
    print(repr(restored_code3))
    
    print("\nRestored code matches original updated code:", restored_code3 == updated_code3)
    if restored_code3 != updated_code3:
        print("\nDifferences (byte-by-byte comparison):")
        for i, (c1, c2) in enumerate(zip(updated_code3, restored_code3)):
            if c1 != c2:
                print(f"Position {i}: Expected '{repr(c1)}', Actual '{repr(c2)}'")
        
        if len(updated_code3) != len(restored_code3):
            print(f"Length mismatch: Expected {len(updated_code3)}, Actual {len(restored_code3)}")

if __name__ == "__main__":
    test_diff() 