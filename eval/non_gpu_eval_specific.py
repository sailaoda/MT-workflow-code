#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import os
import argparse
import pandas as pd
import numpy as np
from tqdm import tqdm
import traceback
from datetime import datetime
import concurrent.futures
import warnings
from collections import Counter
import nltk
from nltk.translate.bleu_score import sentence_bleu, corpus_bleu
import multiprocessing
import hashlib
import re
import signal
import time

import crystalbleu  

import sys
sys.path.append('./')
from TSED import Calculate as calc_tsed

warnings.filterwarnings("ignore")

crystalbleu_cache = {}
tsed_cache = {}

TARGET_MODELS = {
    "Claude-Sonnet-4": "claude-sonnet-4-20250514",
    "Claude-3.7-Sonnet": "claude-3-7-sonnet-20250219", 
    "OpenAI GPT-4.1": "gpt-4.1",
    "OpenAI GPT-4.1-mini": "gpt-4.1-mini-2025-04-14",
    "OpenAI GPT-4.1-nano": "gpt-4.1-nano",
    "OpenAI GPT4o": "gpt-4o-2024-11-20",
    "OpenAI GPT-4o-mini": "gpt-4o-mini",
    "Llama-3.1-8B": "llama-3.1-8B-Instruct",
    "DeepSeek-R1-Distill-Qwen-7B": "DeepSeek-R1-Distill-Qwen-7B",
    "Qwen2.5-7B-Instruct": "Qwen2.5-7B-Instruct",
    "Qwen2.5-14B-Instruct": "Qwen2.5-14B-Instruct", 
    "MiniCPM-4-8B": "openbmb_MiniCPM4-8B",
    "MTWorkflowQwen": "Qwen2.5-7B-Instruct-diff",
    "Qwen2.5-7B-Instruct-main-origin-query": "Qwen2.5-7B-Instruct-main-origin-query",
    "Qwen2.5-7B-Instruct-origin-query": "Qwen2.5-7B-Instruct-origin-query"
}

TIMEOUT_SECONDS = 30 * 60  

def ensure_dir(dir_path):
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)

def get_cache_key(reference_code, generated_code):
    content = f"{reference_code}|||{generated_code}"
    return hashlib.md5(content.encode('utf-8')).hexdigest()

def extract_model_base_name(model_name):
    pattern = r'_(\d{8}_\d{6})$'
    match = re.search(pattern, model_name)
    if match:
        return model_name[:match.start()]
    return model_name

def get_target_model_dirs(results_dir):
    model_groups = {}

    if not os.path.isdir(results_dir):
        return {}
    
    all_dirs = []
    for item in os.listdir(results_dir):
        item_path = os.path.join(results_dir, item)
        if os.path.isdir(item_path):
            all_dirs.append(item)

    for dir_name in all_dirs:
        base_name = extract_model_base_name(dir_name)
        if base_name not in model_groups:
            model_groups[base_name] = []
        model_groups[base_name].append(dir_name)

    target_dirs = {}
    for display_name, target_base_name in TARGET_MODELS.items():
        if target_base_name in model_groups:
            model_groups[target_base_name].sort()
            target_dirs[display_name] = model_groups[target_base_name][0]
    
    return target_dirs

class TimeoutError(Exception):
    pass

def timeout_handler(signum, frame):
    raise TimeoutError("Timeout occurred")

def safe_calc_crystalbleu_with_timeout(reference_code, generated_code, timeout=TIMEOUT_SECONDS):
    try:
        if not reference_code or not generated_code:
            return {"crystalbleu": 0, "error": "Empty code"}

        cache_key = get_cache_key(reference_code, generated_code)
        if cache_key in crystalbleu_cache:
            return crystalbleu_cache[cache_key]

        old_handler = signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(timeout)
        
        try:
            score = crystalbleu.score([generated_code], [reference_code], lang="python")
            result = {"crystalbleu": score}
            crystalbleu_cache[cache_key] = result
            return result
        except TimeoutError:
            result = {"crystalbleu": 0, "error": "Timeout"}
            crystalbleu_cache[cache_key] = result
            return result
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)
            
    except Exception as e:
        return {"crystalbleu": 0, "error": str(e)}

def safe_calc_tsed_with_timeout(reference_code, generated_code, timeout=TIMEOUT_SECONDS):
    try:
        if not reference_code or not generated_code:
            return {"tsed": 0, "error": "Empty code"}

        cache_key = get_cache_key(reference_code, generated_code)
        if cache_key in tsed_cache:
            return tsed_cache[cache_key]

        old_handler = signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(timeout)
        
        try:
            score = calc_tsed(reference_code, generated_code)
            result = {"tsed": score}
            tsed_cache[cache_key] = result
            return result
        except TimeoutError:
            result = {"tsed": 0, "error": "Timeout"}
            tsed_cache[cache_key] = result
            return result
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)
            
    except Exception as e:
        return {"tsed": 0, "error": str(e)}

def collect_sample_codes(sample):
    code_pairs = []
    
    if "rounds" in sample:
        for round_data in sample["rounds"]:
            reference_code = round_data.get("gold_code_without_comment", "")
            generated_code = round_data.get("generated_code_without_comment", "")
            if reference_code and generated_code:
                code_pairs.append((reference_code, generated_code, round_data.get("key", "")))
    else:
        reference_code = sample.get("gold_code_without_comment", "")
        generated_code = sample.get("generated_code_without_comment", "")
        if reference_code and generated_code:
            code_pairs.append((reference_code, generated_code, sample.get("key", "")))
    
    return code_pairs

def process_metrics_batch_optimized(samples, max_workers=0):
    all_code_pairs = []
    sample_mapping = {}

    for sample in samples:
        code_pairs = collect_sample_codes(sample)
        for i, (ref_code, gen_code, key) in enumerate(code_pairs):
            pair_id = len(all_code_pairs)
            all_code_pairs.append((ref_code, gen_code))

            if sample["key"] not in sample_mapping:
                sample_mapping[sample["key"]] = []
            sample_mapping[sample["key"]].append((pair_id, key, i))

    results = {}
    timeout_count = 0
    error_count = 0
    
    def process_single_pair(pair_data):
        pair_id, (ref_code, gen_code) = pair_data
        
        crystalbleu_result = safe_calc_crystalbleu_with_timeout(ref_code, gen_code)
        tsed_result = safe_calc_tsed_with_timeout(ref_code, gen_code)
        
        result = {
            "crystalbleu": crystalbleu_result.get("crystalbleu", 0),
            "tsed": tsed_result.get("tsed", 0)
        }
        
        if "error" in crystalbleu_result or "error" in tsed_result:
            result["error"] = crystalbleu_result.get("error", "") + " " + tsed_result.get("error", "")
        
        return pair_id, result

    if max_workers == 0:
        max_workers = multiprocessing.cpu_count()

    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_to_pair = {executor.submit(process_single_pair, (i, pair)): i 
                          for i, pair in enumerate(all_code_pairs)}
        
        for future in tqdm(concurrent.futures.as_completed(future_to_pair), 
                          total=len(all_code_pairs), desc="Processing metrics"):
            try:
                pair_id, result = future.result()
                results[pair_id] = result
                
                if "error" in result:
                    if "Timeout" in result["error"]:
                        timeout_count += 1
                    else:
                        error_count += 1
            except Exception as e:
                pair_id = future_to_pair[future]
                results[pair_id] = {
                    "crystalbleu": 0,
                    "tsed": 0,
                    "error": str(e)
                }
                error_count += 1

    processed_samples = []
    for sample in samples:
        processed_sample = {"key": sample["key"]}
        
        if "rounds" in sample:
            processed_sample["rounds"] = []
            for round_data in sample["rounds"]:
                processed_round = {
                    "round": round_data["round"],
                    "key": round_data["key"]
                }

                if sample["key"] in sample_mapping:
                    for pair_id, key, round_idx in sample_mapping[sample["key"]]:
                        if key == round_data["key"]:
                            if pair_id in results:
                                processed_round.update(results[pair_id])
                            break
                
                processed_sample["rounds"].append(processed_round)
        else:
            if sample["key"] in sample_mapping:
                for pair_id, key, round_idx in sample_mapping[sample["key"]]:
                    if pair_id in results:
                        processed_sample.update(results[pair_id])
                    break
        
        processed_samples.append(processed_sample)
    
    return processed_samples

def print_result(results_list, description="Results", by_round=False):
    if by_round:
        round_stats = {}
        
        for sample in results_list:
            if 'rounds' in sample:
                for round_data in sample['rounds']:
                    round_num = str(round_data.get('round', 'unknown'))
                    if round_num not in round_stats:
                        round_stats[round_num] = []
                    round_stats[round_num].append(round_data)
            else:
                round_num = "1"
                if round_num not in round_stats:
                    round_stats[round_num] = []
                round_stats[round_num].append(sample)

        metrics_keys = ["crystalbleu", "tsed"]
        
        by_round_metrics = {}
        total_samples = 0
        overall_metrics = {f"average_{key}": 0 for key in metrics_keys}
        
        for round_num, round_samples in sorted(round_stats.items(), key=lambda x: int(x[0]) if x[0].isdigit() else float('inf')):
            round_metrics = {
                "count": len(round_samples),
                "error_count": sum(1 for sample in round_samples if 'error' in sample),
                "timeout_count": sum(1 for sample in round_samples if sample.get('error') == 'Timeout')
            }

            for key in metrics_keys:
                scores = [float(sample.get(key, 0)) for sample in round_samples]
                avg_score = np.mean(scores) if scores else 0
                round_metrics[f"average_{key}"] = avg_score
                overall_metrics[f"average_{key}"] += avg_score * len(round_samples)
            
            by_round_metrics[round_num] = round_metrics
            total_samples += len(round_samples)

        if total_samples > 0:
            for key in metrics_keys:
                overall_metrics[f"average_{key}"] /= total_samples
            
            overall_metrics["count"] = total_samples

        total_timeout = sum(metrics.get('timeout_count', 0) for metrics in by_round_metrics.values())
        
        return {
            "by_round": by_round_metrics,
            "count": total_samples,
            "total_timeout_count": total_timeout,
            **overall_metrics
        }
    else:
        flat_results = []
        for sample in results_list:
            if 'rounds' in sample:
                flat_results.extend(sample['rounds'])
            else:
                flat_results.append(sample)

        metrics_summary = {
            "count": len(flat_results),
            "error_count": sum(1 for sample in flat_results if 'error' in sample),
            "timeout_count": sum(1 for sample in flat_results if sample.get('error') == 'Timeout')
        }

        metrics_keys = ["crystalbleu", "tsed"]
        
        for key in metrics_keys:
            scores = [float(sample.get(key, 0)) for sample in flat_results]
            avg_score = np.mean(scores) if scores else 0
            metrics_summary[f"average_{key}"] = avg_score
        
        return metrics_summary

def evaluate_results(results_file, output_dir, model_name, test_type, max_workers=0):
    start_time = datetime.now()
    ensure_dir(output_dir)

    metrics_file = os.path.join(output_dir, "non_gpu_metrics_summary_specific.json")

    if os.path.exists(metrics_file):
        try:
            with open(metrics_file, 'r', encoding='utf-8') as f:
                existing_metrics = json.load(f)
            return existing_metrics
        except Exception as e:
            pass

    try:
        with open(results_file, 'r', encoding='utf-8') as f:
            results = json.load(f)
    except Exception as e:
        return

    processed_samples = process_metrics_batch_optimized(results, max_workers=max_workers)
    metrics_summary = print_result(processed_samples, description=f"{model_name} {test_type}", by_round=True)

    with open(metrics_file, 'w', encoding='utf-8') as f:
        json.dump(metrics_summary, f, indent=4)

    end_time = datetime.now()
    duration = end_time - start_time

    crystalbleu_cache.clear()
    tsed_cache.clear()
    
    return metrics_summary

def main():
    global TIMEOUT_SECONDS
    
    parser = argparse.ArgumentParser(description="Non-GPU evaluation script")
    parser.add_argument("--results_dir", type=str, required=True, help="Results directory")
    parser.add_argument("--display_name", type=str, required=True, help="Model display name")
    parser.add_argument("--model_dir", type=str, required=True, help="Model directory")
    parser.add_argument("--test_type", type=str, required=True, help="Test type")
    parser.add_argument("--max_workers", type=int, default=0, help="Max workers")
    parser.add_argument("--timeout", type=int, default=TIMEOUT_SECONDS, help="Timeout seconds")
    args = parser.parse_args()

    TIMEOUT_SECONDS = args.timeout

    model_path = os.path.join(args.results_dir, args.model_dir)
    test_path = os.path.join(model_path, args.test_type)
    
    if os.path.isdir(test_path):
        results_file = os.path.join(test_path, "final_results.json")
        if os.path.isfile(results_file):
            evaluate_results(
                results_file=results_file,
                output_dir=test_path,
                model_name=args.display_name,
                test_type=args.test_type,
                max_workers=args.max_workers
            )

if __name__ == "__main__":
    main() 