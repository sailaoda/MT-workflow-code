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
import re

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

def run_single_model_evaluation(model_info, results_dir, max_workers, timeout):
    display_name, model_dir = model_info
    
    model_path = os.path.join(results_dir, model_dir)

    if not os.path.isdir(model_path):
        return {
            "display_name": display_name,
            "model_dir": model_dir,
            "success": False,
            "error": "Model directory not found",
            "duration": 0,
            "test_results": {}
        }

    start_time = time.time()
    test_results = {}
    
    for test_type in ["IND_test", "OOD_test"]:
        test_path = os.path.join(model_path, test_type)
        if os.path.isdir(test_path):
            results_file = os.path.join(test_path, "final_results.json")
            if os.path.isfile(results_file):
                cmd = [
                    "python", "non_gpu_eval_specific.py",
                    "--results_dir", results_dir,
                    "--display_name", display_name,
                    "--model_dir", model_dir,
                    "--test_type", test_type,
                    "--max_workers", str(max_workers),
                    "--timeout", str(timeout)
                ]
                
                try:
                    result = subprocess.run(cmd, 
                                           capture_output=True, 
                                           text=True, 
                                           timeout=timeout + 300)
                    
                    if result.returncode == 0:
                        test_results[test_type] = {
                            "success": True,
                            "stdout": result.stdout,
                            "stderr": result.stderr
                        }
                    else:
                        test_results[test_type] = {
                            "success": False,
                            "returncode": result.returncode,
                            "stdout": result.stdout,
                            "stderr": result.stderr
                        }
                except subprocess.TimeoutExpired:
                    test_results[test_type] = {
                        "success": False,
                        "error": "timeout"
                    }
                except Exception as e:
                    test_results[test_type] = {
                        "success": False,
                        "error": str(e)
                    }

    duration = time.time() - start_time
    
    return {
        "display_name": display_name,
        "model_dir": model_dir,
        "success": True,
        "duration": duration,
        "test_results": test_results
    }

def main():
    parser = argparse.ArgumentParser(description="Multi-process non-GPU evaluation")
    parser.add_argument("--results_dir", type=str, required=True, help="Results directory")
    parser.add_argument("--timeout", type=int, default=300, help="Timeout in seconds")
    parser.add_argument("--max_workers", type=int, default=0, help="Max workers per model")
    parser.add_argument("--max_models", type=int, default=None, help="Max concurrent models")
    args = parser.parse_args()
    
    target_model_dirs = get_target_model_dirs(args.results_dir)
    
    if not target_model_dirs:
        return

    start_time = time.time()
    
    if args.max_models is None:
        max_models = max(1, multiprocessing.cpu_count() // 2)
    else:
        max_models = args.max_models

    with ProcessPoolExecutor(max_workers=max_models) as executor:
        futures = []
        
        for display_name, model_dir in target_model_dirs.items():
            future = executor.submit(
                run_single_model_evaluation,
                (display_name, model_dir),
                args.results_dir,
                args.max_workers,
                args.timeout
            )
            futures.append(future)

        results = []
        for future in as_completed(futures):
            result = future.result()
            results.append(result)

    total_time = time.time() - start_time
    successful_models = [r for r in results if r["success"]]
    failed_models = [r for r in results if not r["success"]]

if __name__ == "__main__":
    main() 