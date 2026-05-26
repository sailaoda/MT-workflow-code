#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import argparse
from datetime import datetime
import glob

def find_shard_files(directory, total_shards):
    shard_files = []
    for shard_index in range(total_shards):
        pattern = os.path.join(directory, f"gpu_metrics_summary_specific_shard_{shard_index}of{total_shards}.json")
        if os.path.exists(pattern):
            shard_files.append((shard_index, pattern))
    
    return shard_files

def merge_shard_results(directory, total_shards):
    shard_files = find_shard_files(directory, total_shards)
    
    if not shard_files:
        return False
    
    all_metrics = []
    total_samples = 0
    total_timeout_count = 0

    for shard_index, shard_file in shard_files:
        try:
            with open(shard_file, 'r', encoding='utf-8') as f:
                shard_metrics = json.load(f)
            all_metrics.append(shard_metrics)
            total_samples += shard_metrics.get('count', 0)
            total_timeout_count += shard_metrics.get('total_timeout_count', 0)
        except Exception as e:
            return False

    merged_by_round = {}
    
    for metrics in all_metrics:
        if "by_round" in metrics:
            for round_num, round_data in metrics["by_round"].items():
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
                
                count = round_data.get("count", 0)
                merged_by_round[round_num]["count"] += count
                merged_by_round[round_num]["error_count"] += round_data.get("error_count", 0)
                merged_by_round[round_num]["timeout_count"] += round_data.get("timeout_count", 0)
                merged_by_round[round_num]["total_score"] += round_data.get("average_code_bert_score", 0) * count
                merged_by_round[round_num]["total_precision"] += round_data.get("average_code_bert_precision", 0) * count
                merged_by_round[round_num]["total_recall"] += round_data.get("average_code_bert_recall", 0) * count
                merged_by_round[round_num]["total_f3"] += round_data.get("average_code_bert_f3", 0) * count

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

    merged_file = os.path.join(directory, "gpu_metrics_summary_specific.json")
    with open(merged_file, 'w', encoding='utf-8') as f:
        json.dump(merged_metrics, f, indent=4)
    
    return True

def find_all_test_dirs(results_dir):
    test_dirs = []
    
    for model_dir in os.listdir(results_dir):
        model_path = os.path.join(results_dir, model_dir)
        if os.path.isdir(model_path):
            for test_type in ["IND_test", "OOD_test"]:
                test_path = os.path.join(model_path, test_type)
                if os.path.isdir(test_path):
                    shard_pattern = os.path.join(test_path, "gpu_metrics_summary_specific_shard_*of*.json")
                    shard_files = glob.glob(shard_pattern)
                    if shard_files:
                        test_dirs.append((model_dir, test_type, test_path))
    
    return test_dirs

def main():
    parser = argparse.ArgumentParser(description="Merge GPU shard results")
    parser.add_argument("--results_dir", type=str, required=True, help="Results directory")
    parser.add_argument("--total_shards", type=int, default=8, help="Total number of shards")
    parser.add_argument("--specific_dir", type=str, help="Specific directory to merge")
    args = parser.parse_args()
    
    if args.specific_dir:
        if os.path.isdir(args.specific_dir):
            success = merge_shard_results(args.specific_dir, args.total_shards)
    else:
        test_dirs = find_all_test_dirs(args.results_dir)
        
        success_count = 0
        for model_dir, test_type, test_path in test_dirs:
            if merge_shard_results(test_path, args.total_shards):
                success_count += 1

if __name__ == "__main__":
    main()