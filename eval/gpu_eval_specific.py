#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os

if os.path.exists("./"):
    os.environ["HF_HOME"] = "./"
    os.environ["TRANSFORMERS_CACHE"] = "./"
elif os.path.exists("/data/huggingface_cache"):
    os.environ["HF_HOME"] = "/data/huggingface_cache"
    os.environ["TRANSFORMERS_CACHE"] = "/data/huggingface_cache/hub"

os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3,4,5,6,7"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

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
import multiprocessing
import hashlib
import re
import torch
import signal
import time

from code_bert_score import score as code_bert_score

warnings.filterwarnings("ignore")

code_bert_cache = {}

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

def safe_calc_code_bert_score_with_timeout(reference_code, generated_code, language="python", timeout=TIMEOUT_SECONDS):
    try:
        if not reference_code or not generated_code:
            return {
                "code_bert_score": 0,
                "code_bert_precision": 0,
                "code_bert_recall": 0,
                "code_bert_f3": 0,
                "error": "Empty code"
            }

        cache_key = get_cache_key(reference_code, generated_code)
        if cache_key in code_bert_cache:
            return code_bert_cache[cache_key]

        old_handler = signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(timeout)
        
        try:
            P, R, F, F3 = code_bert_score([generated_code], [reference_code], lang=language)
            
            result = {
                "code_bert_score": F.item(),
                "code_bert_precision": P.item(),
                "code_bert_recall": R.item(),
                "code_bert_f3": F3.item()
            }

            code_bert_cache[cache_key] = result
            return result
            
        except TimeoutError:
            result = {
                "code_bert_score": 0,
                "code_bert_precision": 0,
                "code_bert_recall": 0,
                "code_bert_f3": 0,
                "error": "Timeout"
            }
            code_bert_cache[cache_key] = result
            return result
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)
            
    except Exception as e:
        return {
            "code_bert_score": 0,
            "code_bert_precision": 0,
            "code_bert_recall": 0,
            "code_bert_f3": 0,
            "error": str(e)
        }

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

def process_code_bert_scores_batch_optimized(samples, batch_size=128):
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

    code_bert_results = {}
    timeout_count = 0
    error_count = 0
    
    total_batches = (len(all_code_pairs) + batch_size - 1) // batch_size
    
    for batch_idx in tqdm(range(0, len(all_code_pairs), batch_size), desc="Processing batches"):
        try:
            batch_pairs = all_code_pairs[batch_idx:batch_idx+batch_size]

            cached_results = {}
            uncached_pairs = []
            uncached_indices = []
            
            for j, (ref_code, gen_code) in enumerate(batch_pairs):
                pair_id = batch_idx + j
                cache_key = get_cache_key(ref_code, gen_code)
                
                if cache_key in code_bert_cache:
                    cached_results[pair_id] = code_bert_cache[cache_key]
                elif ref_code and gen_code:  
                    uncached_pairs.append((ref_code, gen_code))
                    uncached_indices.append(pair_id)
                else:
                    empty_result = {
                        "code_bert_score": 0,
                        "code_bert_precision": 0,
                        "code_bert_recall": 0,
                        "code_bert_f3": 0,
                        "error": "Empty code"
                    }
                    cached_results[pair_id] = empty_result

            code_bert_results.update(cached_results)

            if uncached_pairs:
                try:
                    old_handler = signal.signal(signal.SIGALRM, timeout_handler)
                    signal.alarm(TIMEOUT_SECONDS)
                    
                    try:
                        generated_codes = [pair[1] for pair in uncached_pairs]
                        reference_codes = [pair[0] for pair in uncached_pairs]

                        P, R, F, F3 = code_bert_score(generated_codes, reference_codes, lang="python")

                        for i, pair_id in enumerate(uncached_indices):
                            result = {
                                "code_bert_score": F[i].item(),
                                "code_bert_precision": P[i].item(),
                                "code_bert_recall": R[i].item(),
                                "code_bert_f3": F3[i].item()
                            }
                            code_bert_results[pair_id] = result

                            ref_code, gen_code = uncached_pairs[i]
                            cache_key = get_cache_key(ref_code, gen_code)
                            code_bert_cache[cache_key] = result
                            
                    except TimeoutError:
                        timeout_result = {
                            "code_bert_score": 0,
                            "code_bert_precision": 0,
                            "code_bert_recall": 0,
                            "code_bert_f3": 0,
                            "error": "Timeout"
                        }
                        for pair_id in uncached_indices:
                            code_bert_results[pair_id] = timeout_result
                        timeout_count += len(uncached_indices)
                    finally:
                        signal.alarm(0)
                        signal.signal(signal.SIGALRM, old_handler)
                        
                except Exception as e:
                    error_result = {
                        "code_bert_score": 0,
                        "code_bert_precision": 0,
                        "code_bert_recall": 0,
                        "code_bert_f3": 0,
                        "error": str(e)
                    }
                    for pair_id in uncached_indices:
                        code_bert_results[pair_id] = error_result
                    error_count += len(uncached_indices)
            
        except Exception as e:
            for j in range(len(batch_pairs)):
                pair_id = batch_idx + j
                if pair_id not in code_bert_results:
                    code_bert_results[pair_id] = {
                        "code_bert_score": 0,
                        "code_bert_precision": 0,
                        "code_bert_recall": 0,
                        "code_bert_f3": 0,
                        "error": str(e)
                    }
            error_count += len(batch_pairs)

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
                            if pair_id in code_bert_results:
                                processed_round.update(code_bert_results[pair_id])
                            break
                
                processed_sample["rounds"].append(processed_round)
        else:
            if sample["key"] in sample_mapping:
                for pair_id, key, round_idx in sample_mapping[sample["key"]]:
                    if pair_id in code_bert_results:
                        processed_sample.update(code_bert_results[pair_id])
                    break
        
        processed_samples.append(processed_sample)
    
    return processed_samples

def process_code_bert_scores_with_timeout(samples, batch_size=32):
    return process_code_bert_scores_batch_optimized(samples, batch_size)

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

        metrics_keys = [
            "code_bert_score", "code_bert_precision", "code_bert_recall", "code_bert_f3"
        ]
        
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

        metrics_keys = [
            "code_bert_score", "code_bert_precision", "code_bert_recall", "code_bert_f3"
        ]
        
        for key in metrics_keys:
            scores = [float(sample.get(key, 0)) for sample in flat_results]
            avg_score = np.mean(scores) if scores else 0
            metrics_summary[f"average_{key}"] = avg_score
        
        return metrics_summary

def check_all_shards_validity(output_dir, total_shards):
    if total_shards <= 1:
        return []
    
    invalid_shard_indices = []
    
    for i in range(total_shards):
        shard_suffix = f"_shard_{i}of{total_shards}"
        metrics_file = os.path.join(output_dir, f"gpu_metrics_summary_specific{shard_suffix}.json")
        
        if not os.path.exists(metrics_file):
            invalid_shard_indices.append(i)
            continue
            
        try:
            with open(metrics_file, 'r', encoding='utf-8') as f:
                metrics = json.load(f)
            
            avg_score = metrics.get('average_code_bert_score', 0)
            total_count = metrics.get('count', 0)
            
            if avg_score == 0 or total_count == 0:
                invalid_shard_indices.append(i)
                
        except Exception as e:
            invalid_shard_indices.append(i)
    
    if invalid_shard_indices:
        deleted_files = []
        for i in invalid_shard_indices:
            shard_suffix = f"_shard_{i}of{total_shards}"
            metrics_file = os.path.join(output_dir, f"gpu_metrics_summary_specific{shard_suffix}.json")
            
            if os.path.exists(metrics_file):
                try:
                    os.remove(metrics_file)
                    deleted_files.append(metrics_file)
                except Exception as e:
                    pass
    
    return invalid_shard_indices

def evaluate_results(results_file, output_dir, model_name, test_type, batch_size=32, shard_index=0, total_shards=1):
    start_time = datetime.now()

    if total_shards > 1:
        shard_suffix = f"_shard_{shard_index}of{total_shards}"
    else:
        shard_suffix = ""

    ensure_dir(output_dir)

    should_recalculate_current_shard = True
    if total_shards > 1:
        invalid_shard_indices = check_all_shards_validity(output_dir, total_shards)

        if invalid_shard_indices:
            if shard_index in invalid_shard_indices:
                should_recalculate_current_shard = True
            else:
                metrics_file = os.path.join(output_dir, f"gpu_metrics_summary_specific{shard_suffix}.json")
                if os.path.exists(metrics_file):
                    try:
                        with open(metrics_file, 'r', encoding='utf-8') as f:
                            existing_metrics = json.load(f)
                        return existing_metrics
                    except Exception as e:
                        should_recalculate_current_shard = True
                else:
                    should_recalculate_current_shard = True
        else:
            should_recalculate_current_shard = False

    metrics_file = os.path.join(output_dir, f"gpu_metrics_summary_specific{shard_suffix}.json")

    if not should_recalculate_current_shard and os.path.exists(metrics_file):
        try:
            with open(metrics_file, 'r', encoding='utf-8') as f:
                existing_metrics = json.load(f)
            return existing_metrics
        except Exception as e:
            should_recalculate_current_shard = True

    try:
        with open(results_file, 'r', encoding='utf-8') as f:
            results = json.load(f)

        if total_shards > 1:
            total_samples = len(results)
            shard_size = (total_samples + total_shards - 1) // total_shards  
            start_idx = shard_index * shard_size
            end_idx = min(start_idx + shard_size, total_samples)
            
            results = results[start_idx:end_idx]
            
    except Exception as e:
        return

    processed_samples = process_code_bert_scores_batch_optimized(results, batch_size=batch_size)
    metrics_summary = print_result(processed_samples, description=f"{model_name} {test_type}", by_round=True)

    with open(metrics_file, 'w', encoding='utf-8') as f:
        json.dump(metrics_summary, f, indent=4)

    end_time = datetime.now()
    duration = end_time - start_time

    code_bert_cache.clear()
    
    return metrics_summary

def main():
    global TIMEOUT_SECONDS
    
    parser = argparse.ArgumentParser(description="GPU evaluation script")
    parser.add_argument("--results_dir", type=str, required=True, help="Results directory")
    parser.add_argument("--gpu_memory_fraction", type=float, default=0.5, help="GPU memory fraction")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size")
    parser.add_argument("--timeout", type=int, default=TIMEOUT_SECONDS, help="Timeout seconds")
    parser.add_argument("--gpu_id", type=int, default=None, help="GPU ID")
    parser.add_argument("--shard_index", type=int, default=0, help="Shard index")
    parser.add_argument("--total_shards", type=int, default=1, help="Total shards")
    args = parser.parse_args()

    TIMEOUT_SECONDS = args.timeout

    if args.gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)

    if torch.cuda.is_available():
        for device in range(torch.cuda.device_count()):
            torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction, device)

    target_model_dirs = get_target_model_dirs(args.results_dir)
    
    if not target_model_dirs:
        return

    for display_name, model_dir in target_model_dirs.items():
        model_path = os.path.join(args.results_dir, model_dir)

        for test_type in ["IND_test", "OOD_test"]:
            test_path = os.path.join(model_path, test_type)
            if os.path.isdir(test_path):
                results_file = os.path.join(test_path, "final_results.json")
                if os.path.isfile(results_file):
                    evaluate_results(
                        results_file=results_file,
                        output_dir=test_path,
                        model_name=display_name,
                        test_type=test_type,
                        batch_size=args.batch_size,
                        shard_index=args.shard_index,
                        total_shards=args.total_shards
                    )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main() 