#!/usr/bin/env python3
# coding: utf-8

"""
Multi-turn workflow training script
"""

import json
import os
import re
import warnings
import argparse
from datetime import timedelta

import torch
import torch.distributed as dist
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from datasets import Dataset
from tqdm import tqdm
from accelerate import Accelerator
from accelerate.utils import gather_object
from codebleu import calc_codebleu

# Suppress warnings
warnings.filterwarnings("ignore")
os.environ['TOKENIZERS_PARALLELISM'] = "false"

# Initialize accelerator
accelerator = Accelerator(mixed_precision='bf16')

parser = argparse.ArgumentParser(description="Optimized multi-turn workflow training script")
parser.add_argument("--model_id", required=True, help="Model ID or path")
parser.add_argument("--ind_train_file", required=True, help="Training data file")
parser.add_argument("--ind_test_file", required=True, help="IND test data file")
parser.add_argument("--ood_test_file", required=True, help="OOD test data file")
parser.add_argument("--epochs", type=int, default=3, help="Training epochs")
parser.add_argument("--batch_size", type=int, default=1, help="Batch size per GPU")
parser.add_argument("--eval_batch_size", type=int, default=1, help="Evaluation batch size")
parser.add_argument("--max_seq_length", type=int, default=16384, help="Maximum sequence length")
parser.add_argument("--learning_rate", type=float, default=1e-5, help="Processing...")
parser.add_argument("--warmup_ratio", type=float, default=0.1, help="Processing...")
parser.add_argument("--max_grad_norm", type=float, default=0.3, help="Processing...")
parser.add_argument("--gradient_accumulation_steps", type=int, default=4, help="Processing...")
parser.add_argument("--save_total_limit", type=int, default=2, help="Processing...")
parser.add_argument("--output_dir_name", default="optimized_run", help="Processing...")
parser.add_argument("--do_train", action="store_true", help="Processing...")
parser.add_argument("--do_eval", action="store_true", help="Processing...")
parser.add_argument("--debug", action="store_true", help="Processing...")

args = parser.parse_args()

def load_jsonl_data(file_path):
    """Processed content"""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                data.append(json.loads(line.strip()))
            except json.JSONDecodeError:
                continue
    return data

def format_conversation(messages):
    """Processed content"""
    formatted_text = ""
    for message in messages:
        role = message.get('role', '')
        content = message.get('content', '')
        if role == 'system':
            formatted_text += f"<|im_start|>system\n{content}<|im_end|>\n"
        elif role == 'user':
            formatted_text += f"<|im_start|>user\n{content}<|im_end|>\n"
        elif role == 'assistant':
            formatted_text += f"<|im_start|>assistant\n{content}<|im_end|>\n"
    return formatted_text

def preprocess_function(examples, tokenizer, max_length):
    """Processed content"""
    texts = []
    for messages in examples['messages']:
        text = format_conversation(messages)
        texts.append(text)

    tokenized = tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        padding=False,
        return_tensors=None
    )

    labels = []
    assistant_start_tokens = tokenizer.encode("<|im_start|>assistant", add_special_tokens=False)
    im_end_tokens = tokenizer.encode("<|im_end|>", add_special_tokens=False)
    
    for input_ids in tokenized["input_ids"]:
        
        label_ids = [-100] * len(input_ids)

        i = 0
        while i < len(input_ids):
            
            if (i + len(assistant_start_tokens) <= len(input_ids) and 
                input_ids[i:i+len(assistant_start_tokens)] == assistant_start_tokens):

                i += len(assistant_start_tokens)

                while i < len(input_ids):
                    
                    if (i + len(im_end_tokens) <= len(input_ids) and 
                        input_ids[i:i+len(im_end_tokens)] == im_end_tokens):
                        
                        for j in range(len(im_end_tokens)):
                            if i + j < len(input_ids):
                                label_ids[i + j] = input_ids[i + j]
                        i += len(im_end_tokens)
                        break
                    else:
                        
                        label_ids[i] = input_ids[i]
                        i += 1
            else:
                i += 1
        
        labels.append(label_ids)
    
    tokenized["labels"] = labels
    return tokenized

def compute_metrics_batch(predictions, references):
    """Processed content"""
    results = []
    for pred, ref in zip(predictions, references):
        try:
            
            pred_code_match = re.search(r"```(?:python|diff)?\s*([\s\S]*?)\s*```", pred)
            pred_code = pred_code_match.group(1).strip() if pred_code_match else pred
            
            ref_code_match = re.search(r"```(?:python|diff)?\s*([\s\S]*?)\s*```", ref)
            ref_code = ref_code_match.group(1).strip() if ref_code_match else ref

            if pred_code and ref_code:
                codebleu_scores = calc_codebleu(
                    [ref_code], 
                    [pred_code], 
                    lang="python", 
                    weights=(0.1, 0.1, 0.4, 0.4)
                )
                codebleu = codebleu_scores.get('codebleu', 0)
            else:
                codebleu = 0
            
            results.append({
                'codebleu': codebleu,
                'pred_code': pred_code,
                'ref_code': ref_code
            })
        except Exception:
            results.append({
                'codebleu': 0,
                'pred_code': "",
                'ref_code': ""
            })
    
    return results

def evaluate_model(model, tokenizer, dataset, batch_size, max_length, description="Evaluation"):
    """Processed content"""
    model.eval()
    all_results = []
    
    for i in tqdm(range(0, len(dataset), batch_size), desc=f"Evaluating {description}"):
        batch = dataset[i:i+batch_size]

        inputs = []
        references = []
        for item in batch:
            messages = item['messages']
            
            input_messages = []
            ref_message = ""
            
            for msg in messages:
                if msg['role'] != 'assistant':
                    input_messages.append(msg)
                else:
                    ref_message = msg['content']
                    break
            
            input_text = format_conversation(input_messages)
            inputs.append(input_text)
            references.append(ref_message)

        tokenizer.padding_side = "left"
        tokenized = tokenizer(
            inputs,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        ).to(accelerator.device)
        
        with torch.no_grad():
            outputs = model.generate(
                input_ids=tokenized['input_ids'],
                attention_mask=tokenized['attention_mask'],
                max_new_tokens=1024,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        predictions = []
        for j, output in enumerate(outputs):
            input_length = tokenized['input_ids'][j].shape[0]
            generated_tokens = output[input_length:]
            pred_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
            predictions.append(pred_text)

        batch_results = compute_metrics_batch(predictions, references)
        all_results.extend(batch_results)
        
        torch.cuda.empty_cache()
    
    model.train()
    return all_results

def main():
    if accelerator.is_main_process:
        print("Processing...")
        print("Processing...")
        print("Processing...")
        print("Processing...")
        print("Processing...")

    output_dir = f"./output/{args.output_dir_name}"
    if accelerator.is_main_process:
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs("./logs", exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if accelerator.is_main_process:
        print("Processing...")
    
    train_data = load_jsonl_data(args.ind_train_file)
    ind_test_data = load_jsonl_data(args.ind_test_file)
    ood_test_data = load_jsonl_data(args.ood_test_file)
    
    if args.debug:
        train_data = train_data[:100]
        ind_test_data = ind_test_data[:20]
        ood_test_data = ood_test_data[:20]
    
    if accelerator.is_main_process:
        print("Processing...")}")
        print("Processing...")}")
        print("Processing...")}")

    train_dataset = Dataset.from_list(train_data)

    train_dataset = train_dataset.map(
        lambda x: preprocess_function(x, tokenizer, args.max_seq_length),
        batched=True,
        remove_columns=train_dataset.column_names
    )

    if accelerator.is_main_process:
        print("Processing...")
    
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        use_cache=False
    )
    
    if args.do_train:
        
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            learning_rate=args.learning_rate,
            warmup_ratio=args.warmup_ratio,
            max_grad_norm=args.max_grad_norm,
            logging_steps=10,
            save_strategy="epoch",
            save_total_limit=args.save_total_limit,
            remove_unused_columns=False,
            dataloader_drop_last=True,
            bf16=True,
            gradient_checkpointing=True,
            report_to="tensorboard",
            save_safetensors=True,  
            deepspeed="./configs/ds_config.json" if os.path.exists("./configs/ds_config.json") else None,
        )

        data_collator = DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=False,
            pad_to_multiple_of=8
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            data_collator=data_collator,
            tokenizer=tokenizer,
        )

        if accelerator.is_main_process:
            print("Processing...")
        
        trainer.train()

        if args.do_eval:
            del model, trainer
            torch.cuda.empty_cache()
            
            model = AutoModelForCausalLM.from_pretrained(
                final_model_path,
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
                device_map="auto"
            )
            model = accelerator.prepare(model)

    if args.do_eval:
        if accelerator.is_main_process:
            print("Processing...")

        if accelerator.is_main_process:
            print("Processing...")
        
        ind_results = evaluate_model(
            model, tokenizer, ind_test_data, 
            args.eval_batch_size, args.max_seq_length,
            "IND Test"
        )

        if accelerator.is_main_process:
            print("Processing...")
        
        ood_results = evaluate_model(
            model, tokenizer, ood_test_data,
            args.eval_batch_size, args.max_seq_length, 
            "OOD Test"
        )

        if accelerator.is_main_process:
            ind_codebleu = sum(r['codebleu'] for r in ind_results) / len(ind_results)
            ood_codebleu = sum(r['codebleu'] for r in ood_results) / len(ood_results)
            
            print("Processing...")
            print("Processing...")
            print("Processing...")

            results_path = os.path.join(output_dir, "evaluation_results.json")
            with open(results_path, 'w', encoding='utf-8') as f:
                json.dump({
                    'ind_results': ind_results,
                    'ood_results': ood_results,
                    'summary': {
                        'ind_codebleu': ind_codebleu,
                        'ood_codebleu': ood_codebleu
                    }
                }, f, indent=2, ensure_ascii=False)
            
            print("Processing...")
    
    if accelerator.is_main_process:
        print("Processing...")

if __name__ == "__main__":
    main() 