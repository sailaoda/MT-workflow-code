import json
import pandas as pd
import re
import argparse
import os
import time
import concurrent.futures
from tqdm import tqdm
from openai import OpenAI
from openai import APIError, APITimeoutError, RateLimitError
from codebleu import calc_codebleu
import warnings
from accelerate import Accelerator
from accelerate.utils import gather_object
from datetime import datetime
from diff_utils import apply_diff_patch, generate_diff

try:
    import tiktoken
    TIKTOKEN_AVAILABLE = True
except ImportError:
    TIKTOKEN_AVAILABLE = False

warnings.filterwarnings("ignore")

def remove_comments(code: str) -> str:
    if not isinstance(code, str): return "" 
    lines = code.split('\n')
    result = []
    for line in lines:
        comment_index = line.find('#')
        if comment_index != -1:
            line = line[:comment_index].rstrip()
        if line.strip():
            result.append(line)
    return '\n'.join(result)

def load_multiturn_data(file_path):
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                item = json.loads(line.strip())
                data.append(item)
            except json.JSONDecodeError:
                continue
    return data

def extract_code(text):
    pattern = r'```(?:python|diff|py)?\s*(.*?)```'
    matches = re.findall(pattern, text, re.DOTALL)
    if matches:
        return matches[-1].strip()
    return text.strip()

def count_tokens(text, model="gpt-4"):
    if not TIKTOKEN_AVAILABLE:
        return len(text.split()) * 1.3
    
    try:
        encoding = tiktoken.encoding_for_model(model)
        return len(encoding.encode(text))
    except:
        return len(text.split()) * 1.3

def make_api_call(client, model, messages, max_tokens=4096, temperature=0):
    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature
        )
        return response.choices[0].message.content, response.usage
    except Exception as e:
        return None, None

def evaluate_sample(sample, client, model, max_tokens, temperature):
    if 'rounds' not in sample:
        return None
    
    total_input_tokens = 0
    total_output_tokens = 0
    
    conversation_history = []
    results = {
        'key': sample.get('key', ''),
        'source': sample.get('source', ''),
        'rounds': []
    }
    
    for round_data in sample['rounds']:
        round_num = round_data.get('round', 1)
        query = round_data.get('query', '')
        gold_code = round_data.get('code', '')
        
        if not query or not gold_code:
            continue
        
        current_messages = conversation_history + [{'role': 'user', 'content': query}]
        
        generated_content, usage = make_api_call(
            client, model, current_messages, max_tokens, temperature
        )
        
        if generated_content is None:
            continue
        
        if usage:
            total_input_tokens += usage.prompt_tokens
            total_output_tokens += usage.completion_tokens
        
        generated_code = extract_code(generated_content)
        
        try:
            codebleu_score = calc_codebleu([gold_code], [generated_code], lang="python")
            codebleu = codebleu_score.get('codebleu', 0)
        except:
            codebleu = 0
        
        conversation_history.extend([
            {'role': 'user', 'content': query},
            {'role': 'assistant', 'content': generated_content}
        ])
        
        round_result = {
            'round': round_num,
            'key': round_data.get('key', ''),
            'query': query,
            'gold_code': gold_code,
            'generated_code': generated_code,
            'gold_code_without_comment': remove_comments(gold_code),
            'generated_code_without_comment': remove_comments(generated_code),
            'codebleu': codebleu
        }
        
        results['rounds'].append(round_result)
    
    results['total_input_tokens'] = total_input_tokens
    results['total_output_tokens'] = total_output_tokens
    results['total_tokens'] = total_input_tokens + total_output_tokens
    
    return results

def process_batch(batch, client, model, max_tokens, temperature):
    batch_results = []
    for sample in batch:
        result = evaluate_sample(sample, client, model, max_tokens, temperature)
        if result:
            batch_results.append(result)
    return batch_results

def main():
    parser = argparse.ArgumentParser(description="API evaluation")
    parser.add_argument("ind_test_file", help="IND test file")
    parser.add_argument("ood_test_file", help="OOD test file")
    parser.add_argument("--eval_batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--openai_api_key", required=True, help="API key")
    parser.add_argument("--openai_base_url", default="https://api.openai.com/v1/", help="Base URL")
    parser.add_argument("--openai_model", default="gpt-4", help="Model name")
    parser.add_argument("--max_tokens", type=int, default=4096, help="Max tokens")
    parser.add_argument("--temperature", type=float, default=0, help="Temperature")
    parser.add_argument("--max_workers", type=int, default=30, help="Max workers")
    args = parser.parse_args()
    
    client = OpenAI(api_key=args.openai_api_key, base_url=args.openai_base_url)
    
    ind_data = load_multiturn_data(args.ind_test_file)
    ood_data = load_multiturn_data(args.ood_test_file)
    
    for dataset_name, data in [("IND", ind_data), ("OOD", ood_data)]:
        output_dir = f"{args.openai_model}_{dataset_name}_test"
        os.makedirs(output_dir, exist_ok=True)
        
        batch_size = args.eval_batch_size
        batches = [data[i:i+batch_size] for i in range(0, len(data), batch_size)]
        
        all_results = []
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as executor:
            futures = []
            for batch in batches:
                future = executor.submit(
                    process_batch, batch, client, args.openai_model, 
                    args.max_tokens, args.temperature
                )
                futures.append(future)
            
            for future in tqdm(concurrent.futures.as_completed(futures), 
                             total=len(futures), desc=f"Processing {dataset_name}"):
                try:
                    batch_results = future.result()
                    all_results.extend(batch_results)
                except Exception as e:
                    continue
        
        output_file = os.path.join(output_dir, "final_results.json")
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)

if __name__ == "__main__":
    main()
