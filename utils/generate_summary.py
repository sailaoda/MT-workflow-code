#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import argparse
from datetime import datetime

EXPERIMENTS = {
    "Main_Training": [
        "gpt-4o-mini",
        "Qwen2.5-7B-Instruct", 
        "Qwen2.5-7B-Instruct-diff",
        "openbmb_MiniCPM4-8B",
        "claude-sonnet-4-20250514", 
        "llama-3.1-8B-Instruct",
        "gemini-2.5-pro",
        "Qwen2.5-14B-Instruct",
        "DeepSeek-R1-Distill-Qwen-7B",
        "deepseek-v3-250324",
        "claude-3-7-sonnet-20250219",
        "gpt-4.1-mini-2025-04-14",
        "gpt-4.1",
        "gpt-4.1-nano", 
        "gpt-4o-2024-11-20"
    ],
    "Without_Comment": [
        "Qwen2.5-7B-Instruct-main-without-comment",
        "Qwen2.5-7B-Instruct-without-comment"
    ],
    "Origin_Query": [
        "Qwen2.5-7B-Instruct-main-origin-query", 
        "Qwen2.5-7B-Instruct-origin-query"
    ]
}

def ensure_dir(dir_path):
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)

def extract_model_base_name(model_name):
    import re
    pattern = r'_(\d{8}_\d{6})$'
    match = re.search(pattern, model_name)
    if match:
        return model_name[:match.start()]
    return model_name

def find_model_dir(results_dir, target_base_name):
    if not os.path.exists(results_dir) or not os.path.isdir(results_dir):
        return None
    
    model_dirs = []
    for item in os.listdir(results_dir):
        item_path = os.path.join(results_dir, item)
        if os.path.isdir(item_path):
            base_name = extract_model_base_name(item)
            if base_name == target_base_name:
                model_dirs.append(item)
    
    if model_dirs:
        model_dirs.sort()
        return model_dirs[0]
    return None

def collect_evaluation_results(results_dir, experiment_name, model_names):
    experiment_results = {"experiment_name": experiment_name, "models": []}
    
    for model_name in model_names:
        model_dir = find_model_dir(results_dir, model_name)
        if not model_dir:
            continue
            
        model_path = os.path.join(results_dir, model_dir)
        model_results = {"model_name": model_name, "test_results": {}}
        
        for test_type in ["IND_test", "OOD_test"]:
            test_path = os.path.join(model_path, test_type)
            if os.path.isdir(test_path):
                test_results = {}
                
                metrics_files = {
                    "codebleu": "metrics_summary.json",
                    "non_gpu": "non_gpu_metrics_summary_specific.json",
                    "gpu": "gpu_metrics_summary_specific.json"
                }
                
                for metric_type, filename in metrics_files.items():
                    file_path = os.path.join(test_path, filename)
                    if os.path.isfile(file_path):
                        try:
                            with open(file_path, 'r', encoding='utf-8') as f:
                                data = json.load(f)
                            test_results[metric_type] = data
                        except Exception as e:
                            pass
                
                if test_results:
                    model_results["test_results"][test_type] = test_results
        
        if model_results["test_results"]:
            experiment_results["models"].append(model_results)
    
    return experiment_results if experiment_results["models"] else None

def generate_summary_json(results_dir, output_file):
    summary = {
        "generation_time": datetime.now().isoformat(),
        "results_directory": results_dir,
        "experiments": []
    }
    
    for experiment_name, model_names in EXPERIMENTS.items():
        experiment_results = collect_evaluation_results(results_dir, experiment_name, model_names)
        if experiment_results:
            summary["experiments"].append(experiment_results)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    
    return summary

def main():
    parser = argparse.ArgumentParser(description="Generate evaluation summary")
    parser.add_argument("--results_dir", type=str, required=True, help="Results directory")
    parser.add_argument("--output_dir", type=str, default="./", help="Output directory")
    args = parser.parse_args()
    
    ensure_dir(args.output_dir)
    
    json_output = os.path.join(args.output_dir, "evaluation_summary.json")
    summary = generate_summary_json(args.results_dir, json_output)

if __name__ == "__main__":
    main() 