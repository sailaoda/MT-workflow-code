#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import json
import argparse
import subprocess
import time
from datetime import datetime
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from collections import defaultdict

def run_single_gpu_evaluation(gpu_id, results_dir, shard_index, total_shards, batch_size, timeout):
    cmd = [
        "python", "gpu_eval_specific.py",
        "--results_dir", results_dir,
        "--gpu_id", str(gpu_id),
        "--shard_index", str(shard_index),
        "--total_shards", str(total_shards),
        "--batch_size", str(batch_size),
        "--timeout", str(timeout),
        "--gpu_memory_fraction", "0.95"  
    ]
    
    try:
        start_time = time.time()
        result = subprocess.run(cmd, 
                               capture_output=True, 
                               text=True, 
                               timeout=timeout + 600)  
        
        end_time = time.time()
        duration = end_time - start_time
        
        if result.returncode == 0:
            return {
                "gpu_id": gpu_id,
                "shard_index": shard_index,
                "success": True,
                "duration": duration,
                "stdout": result.stdout,
                "stderr": result.stderr
            }
        else:
            return {
                "gpu_id": gpu_id,
                "shard_index": shard_index,
                "success": False,
                "duration": duration,
                "returncode": result.returncode,
                "stdout": result.stdout,
                "stderr": result.stderr
            }
    except subprocess.TimeoutExpired:
        return {
            "gpu_id": gpu_id,
            "shard_index": shard_index,
            "success": False,
            "error": "timeout",
            "duration": timeout
        }
    except Exception as e:
        return {
            "gpu_id": gpu_id,
            "shard_index": shard_index,
            "success": False,
            "error": str(e),
            "duration": 0
        }

def merge_shard_results(output_dir, model_name, test_type, total_shards):
    all_metrics = []
    total_samples = 0
    total_timeout_count = 0

    for shard_index in range(total_shards):
        shard_file = os.path.join(output_dir, f"gpu_metrics_summary_specific_shard_{shard_index}of{total_shards}.json")
        
        if os.path.exists(shard_file):
            try:
                with open(shard_file, 'r', encoding='utf-8') as f:
                    shard_metrics = json.load(f)
                all_metrics.append(shard_metrics)
                total_samples += shard_metrics.get('count', 0)
                total_timeout_count += shard_metrics.get('total_timeout_count', 0)
            except Exception as e:
                pass
    
    if not all_metrics:
        return False

    merged_by_round = {}
    all_round_nums = set()
    
    for metrics in all_metrics:
        if "by_round" in metrics:
            for round_num, round_data in metrics["by_round"].items():
                all_round_nums.add(round_num)
                if round_num not in merged_by_round:
                    merged_by_round[round_num] = {
                        "count": 0,
                        "error_count": 0,
                        "timeout_count": 0,
                        "total_score": 0,
                        "total_precision": 0,
                        "total_recall": 0,
                        "total_f3": 0
                    }
                
                merged_by_round[round_num]["count"] += round_data.get("count", 0)
                merged_by_round[round_num]["error_count"] += round_data.get("error_count", 0)
                merged_by_round[round_num]["timeout_count"] += round_data.get("timeout_count", 0)
                merged_by_round[round_num]["total_score"] += round_data.get("average_code_bert_score", 0) * round_data.get("count", 0)
                merged_by_round[round_num]["total_precision"] += round_data.get("average_code_bert_precision", 0) * round_data.get("count", 0)
                merged_by_round[round_num]["total_recall"] += round_data.get("average_code_bert_recall", 0) * round_data.get("count", 0)
                merged_by_round[round_num]["total_f3"] += round_data.get("average_code_bert_f3", 0) * round_data.get("count", 0)

    final_by_round = {}
    for round_num, data in merged_by_round.items():
        count = data["count"]
        if count > 0:
            final_by_round[round_num] = {
                "count": count,
                "error_count": data["error_count"],
                "timeout_count": data["timeout_count"],
                "average_code_bert_score": data["total_score"] / count,
                "average_code_bert_precision": data["total_precision"] / count,
                "average_code_bert_recall": data["total_recall"] / count,
                "average_code_bert_f3": data["total_f3"] / count
            }

    total_score_sum = sum(data["total_score"] for data in merged_by_round.values())
    total_precision_sum = sum(data["total_precision"] for data in merged_by_round.values())
    total_recall_sum = sum(data["total_recall"] for data in merged_by_round.values())
    total_f3_sum = sum(data["total_f3"] for data in merged_by_round.values())
    
    merged_metrics = {
        "by_round": final_by_round,
        "count": total_samples,
        "total_timeout_count": total_timeout_count,
        "average_code_bert_score": total_score_sum / total_samples if total_samples > 0 else 0,
        "average_code_bert_precision": total_precision_sum / total_samples if total_samples > 0 else 0,
        "average_code_bert_recall": total_recall_sum / total_samples if total_samples > 0 else 0,
        "average_code_bert_f3": total_f3_sum / total_samples if total_samples > 0 else 0
    }

    merged_file = os.path.join(output_dir, "gpu_metrics_summary_specific.json")
    with open(merged_file, 'w', encoding='utf-8') as f:
        json.dump(merged_metrics, f, indent=4)
    
    return True

def main():
    parser = argparse.ArgumentParser(description="Multi-GPU evaluation")
    parser.add_argument("--results_dir", type=str, required=True, help="Results directory")
    parser.add_argument("--num_gpus", type=int, default=8, help="Number of GPUs")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--timeout", type=int, default=1800, help="Timeout in seconds")
    args = parser.parse_args()
    
    start_time = time.time()

    with ProcessPoolExecutor(max_workers=args.num_gpus) as executor:
        futures = []
        
        for gpu_id in range(args.num_gpus):
            future = executor.submit(
                run_single_gpu_evaluation,
                gpu_id, args.results_dir, gpu_id, args.num_gpus, 
                args.batch_size, args.timeout
            )
            futures.append(future)

        results = []
        for future in as_completed(futures):
            result = future.result()
            results.append(result)

    successful_gpus = [r for r in results if r["success"]]
    failed_gpus = [r for r in results if not r["success"]]
    
    total_time = time.time() - start_time

if __name__ == "__main__":
    main()