#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Utility functions for LLM training and evaluation
"""

import json
import os
import re
import warnings
from datetime import datetime
import logging
from typing import List, Dict, Any, Optional

warnings.filterwarnings("ignore")

def clean_and_format_code(code_str: str) -> str:
    if not isinstance(code_str, str) or not code_str.strip():
        return ""
    
    lines = code_str.strip().split('\n')
    cleaned_lines = []
    
    for line in lines:
        line = line.rstrip()
        if line:
            cleaned_lines.append(line)
    
    return '\n'.join(cleaned_lines)

def remove_code_comments(code: str) -> str:
    if not isinstance(code, str):
        return ""
    
    lines = code.split('\n')
    result = []
    
    for line in lines:
        comment_index = line.find('#')
        if comment_index != -1:
            line = line[:comment_index].rstrip()
        
        if line.strip():
            result.append(line)
    
    return '\n'.join(result)

def extract_python_code_from_text(text: str) -> str:
    if not text:
        return ""
    
    patterns = [
        r'```python\s*(.*?)```',
        r'```py\s*(.*?)```',
        r'```\s*(.*?)```'
    ]
    
    for pattern in patterns:
        matches = re.findall(pattern, text, re.DOTALL)
        if matches:
            return matches[-1].strip()
    
    return text.strip()

def save_json_data(data: Any, filepath: str, ensure_ascii: bool = False) -> bool:
    try:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=ensure_ascii)
        return True
    except Exception as e:
        return False

def load_json_data(filepath: str) -> Optional[Any]:
    if not os.path.exists(filepath):
        return None
    
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        return None

def load_jsonl_data(filepath: str) -> List[Dict[str, Any]]:
    if not os.path.exists(filepath):
        return []
    
    data = []
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                
                try:
                    item = json.loads(line)
                    data.append(item)
                except json.JSONDecodeError as e:
                    continue
    except Exception as e:
        pass
    
    return data

def save_jsonl_data(data: List[Dict[str, Any]], filepath: str) -> bool:
    try:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w', encoding='utf-8') as f:
            for item in data:
                json_line = json.dumps(item, ensure_ascii=False)
                f.write(json_line + '\n')
        return True
    except Exception as e:
        return False

def ensure_directory_exists(directory_path: str) -> bool:
    try:
        os.makedirs(directory_path, exist_ok=True)
        return True
    except Exception as e:
        return False

def validate_data_format(data: Any, expected_keys: List[str]) -> bool:
    if not isinstance(data, dict):
        return False
    
    for key in expected_keys:
        if key not in data:
            return False
    
    return True

def get_file_extension(filepath: str) -> str:
    return os.path.splitext(filepath)[1].lower()

def is_valid_python_syntax(code: str) -> bool:
    try:
        compile(code, '<string>', 'exec')
        return True
    except SyntaxError:
        return False
    except Exception:
        return False

def truncate_text(text: str, max_length: int = 1000) -> str:
    if not isinstance(text, str):
        return ""
    
    if len(text) <= max_length:
        return text
    
    return text[:max_length-3] + "..."

def normalize_whitespace(text: str) -> str:
    if not isinstance(text, str):
        return ""
    
    lines = text.split('\n')
    normalized_lines = []
    
    for line in lines:
        normalized_line = re.sub(r'\s+', ' ', line.strip())
        if normalized_line:
            normalized_lines.append(normalized_line)
    
    return '\n'.join(normalized_lines)

def calculate_metrics_summary(metrics_list: List[Dict[str, float]]) -> Dict[str, float]:
    if not metrics_list:
        return {}
    
    summary = {}
    
    for key in metrics_list[0].keys():
        values = [m.get(key, 0) for m in metrics_list if isinstance(m.get(key), (int, float))]
        if values:
            summary[f"avg_{key}"] = sum(values) / len(values)
            summary[f"max_{key}"] = max(values)
            summary[f"min_{key}"] = min(values)
    
    return summary

def filter_valid_samples(samples: List[Dict[str, Any]], required_keys: List[str]) -> List[Dict[str, Any]]:
    valid_samples = []
    
    for sample in samples:
        if validate_data_format(sample, required_keys):
            valid_samples.append(sample)
    
    return valid_samples

def create_output_directory(base_dir: str, experiment_name: str) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(base_dir, f"{experiment_name}_{timestamp}")
    ensure_directory_exists(output_dir)
    return output_dir

def batch_process_data(data: List[Any], batch_size: int) -> List[List[Any]]:
    batches = []
    for i in range(0, len(data), batch_size):
        batch = data[i:i + batch_size]
        batches.append(batch)
    return batches

def merge_dictionaries(dict_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    merged = {}
    for d in dict_list:
        if isinstance(d, dict):
            merged.update(d)
    return merged

def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    if denominator == 0:
        return default
    return numerator / denominator

class SimpleTimer:
    def __init__(self):
        self.start_time = None
        self.end_time = None
    
    def start(self):
        self.start_time = datetime.now()
    
    def stop(self):
        self.end_time = datetime.now()
    
    def elapsed_seconds(self) -> float:
        if self.start_time is None or self.end_time is None:
            return 0.0
        return (self.end_time - self.start_time).total_seconds()
    
    def elapsed_string(self) -> str:
        seconds = self.elapsed_seconds()
        return f"{seconds:.2f}s"

def format_number(num: float, decimals: int = 4) -> str:
    if isinstance(num, (int, float)):
        return f"{num:.{decimals}f}"
    return str(num)

def get_timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def setup_basic_logging(log_file: Optional[str] = None) -> None:
    handlers = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=handlers
    )

if __name__ == "__main__":
    pass
