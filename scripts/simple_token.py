#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
简化的tokenization脚本
专门用于将现有数据快速转换为tokenized格式，以替代JSONL数据加载

使用示例:
python scripts/simple_tokenize.py \
    --model_path /path/to/qwen3-8b \
    --data_path /path/to/data.json \
    --output_path /path/to/tokenized_data \
    --max_length 4096
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, List, Any

# 添加src路径
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer
from llamafactory.data.template import get_template_and_fix_tokenizer
from llamafactory.data.processor import SupervisedDatasetProcessor
from llamafactory.hparams import DataArguments


def load_data(data_path: str) -> List[Dict[str, Any]]:
    """加载数据文件"""
    print(f"🔄 加载数据: {data_path}")
    
    with open(data_path, 'r', encoding='utf-8') as f:
        if data_path.endswith('.jsonl'):
            data = [json.loads(line) for line in f if line.strip()]
        else:
            data = json.load(f)
    
    print(f"✅ 加载了 {len(data)} 条数据")
    return data


def convert_to_internal_format(data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """转换为LLaMA-Factory内部格式"""
    print("🔄 转换数据格式...")
    
    converted_data = []
    for item in data:
        # 处理不同的数据格式
        if "conversations" in item:
            # ShareGPT格式
            conversations = item["conversations"]
            prompt = []
            response = []
            
            for conv in conversations:
                role = conv.get("from", conv.get("role", ""))
                content = conv.get("value", conv.get("content", ""))
                
                if role in ["human", "user"]:
                    prompt.append({"role": "user", "content": content})
                elif role in ["gpt", "assistant"]:
                    response.append({"role": "assistant", "content": content})
            
            if prompt and response:
                converted_data.append({
                    "_prompt": prompt,
                    "_response": response,
                    "_system": None,
                    "_tools": None,
                    "_images": None,
                    "_videos": None,
                    "_audios": None
                })
                
        elif "messages" in item:
            # OpenAI格式
            messages = item["messages"]
            prompt = []
            response = []
            
            for msg in messages:
                role = msg.get("role", "")
                content = msg.get("content", "")
                
                if role == "user":
                    prompt.append({"role": "user", "content": content})
                elif role == "assistant":
                    response.append({"role": "assistant", "content": content})
            
            if prompt and response:
                converted_data.append({
                    "_prompt": prompt,
                    "_response": response,
                    "_system": None,
                    "_tools": None,
                    "_images": None,
                    "_videos": None,
                    "_audios": None
                })
                
        elif all(key in item for key in ["instruction", "output"]):
            # Alpaca格式
            instruction = item["instruction"]
            input_text = item.get("input", "")
            output = item["output"]
            
            user_content = f"{instruction}\n{input_text}" if input_text else instruction
            
            converted_data.append({
                "_prompt": [{"role": "user", "content": user_content}],
                "_response": [{"role": "assistant", "content": output}],
                "_system": None,
                "_tools": None,
                "_images": None,
                "_videos": None,
                "_audios": None
            })
    
    print(f"✅ 转换了 {len(converted_data)} 条有效数据")
    return converted_data


def tokenize_data(
    data: List[Dict[str, Any]], 
    model_path: str, 
    max_length: int = 4096,
    template: str = "default"
) -> Dataset:
    """对数据进行tokenization"""
    print("🔄 初始化tokenizer和模板...")
    
    # 加载tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    
    # 创建数据参数
    data_args = DataArguments()
    data_args.template = template
    data_args.cutoff_len = max_length
    data_args.train_on_prompt = False
    data_args.mask_history = True
    data_args.preprocessing_num_workers = 4
    data_args.preprocessing_batch_size = 1000
    
    # 获取模板
    template_obj = get_template_and_fix_tokenizer(tokenizer, data_args)
    
    # 创建处理器
    processor = SupervisedDatasetProcessor(
        template=template_obj,
        tokenizer=tokenizer,
        processor=None,
        data_args=data_args
    )
    
    print("🔄 开始tokenization...")
    
    # 创建Dataset
    dataset = Dataset.from_list(data)
    
    # 应用tokenization
    tokenized_dataset = dataset.map(
        processor.preprocess_dataset,
        batched=True,
        batch_size=data_args.preprocessing_batch_size,
        num_proc=data_args.preprocessing_num_workers,
        remove_columns=dataset.column_names,
        desc="Tokenizing"
    )
    
    print(f"✅ Tokenization完成，处理了 {len(tokenized_dataset)} 个样本")
    
    # 显示样本信息
    if len(tokenized_dataset) > 0:
        sample = tokenized_dataset[0]
        print(f"📊 样本统计:")
        print(f"  - Input IDs长度: {len(sample['input_ids'])}")
        print(f"  - Labels长度: {len(sample['labels'])}")
        print(f"  - 示例输入: {tokenizer.decode(sample['input_ids'][:50], skip_special_tokens=False)}...")
    
    return tokenized_dataset


def save_tokenized_dataset(dataset: Dataset, output_path: str, val_ratio: float = 0.1):
    """保存tokenized数据集"""
    print(f"🔄 保存数据到: {output_path}")
    
    # 创建输出目录
    os.makedirs(output_path, exist_ok=True)
    
    # 分割数据集
    if val_ratio > 0 and len(dataset) > 10:
        dataset_split = dataset.train_test_split(test_size=val_ratio, seed=42)
        dataset_dict = DatasetDict({
            "train": dataset_split["train"],
            "validation": dataset_split["test"]
        })
    else:
        dataset_dict = DatasetDict({"train": dataset})
    
    # 保存
    dataset_dict.save_to_disk(output_path)
    
    print("✅ 保存完成!")
    print(f"📊 数据集统计:")
    print(f"  - 训练集: {len(dataset_dict['train'])} 样本")
    if 'validation' in dataset_dict:
        print(f"  - 验证集: {len(dataset_dict['validation'])} 样本")
    
    return output_path


def main():
    parser = argparse.ArgumentParser(description="简化的数据tokenization工具")
    parser.add_argument("--model_path", type=str, required=True, help="模型路径")
    parser.add_argument("--data_path", type=str, required=True, help="输入数据路径")
    parser.add_argument("--output_path", type=str, required=True, help="输出路径")
    parser.add_argument("--max_length", type=int, default=4096, help="最大序列长度")
    parser.add_argument("--template", type=str, default="default", help="对话模板")
    parser.add_argument("--val_ratio", type=float, default=0.1, help="验证集比例")
    
    args = parser.parse_args()
    
    print("=" * 50)
    print("🚀 开始数据tokenization")
    print("=" * 50)
    print(f"模型路径: {args.model_path}")
    print(f"数据路径: {args.data_path}")
    print(f"输出路径: {args.output_path}")
    print(f"最大长度: {args.max_length}")
    print("=" * 50)
    
    # 步骤1: 加载数据
    raw_data = load_data(args.data_path)
    
    # 步骤2: 转换格式
    converted_data = convert_to_internal_format(raw_data)
    
    if not converted_data:
        print("❌ 没有找到有效数据，请检查数据格式")
        return
    
    # 步骤3: Tokenization
    tokenized_dataset = tokenize_data(
        converted_data, 
        args.model_path, 
        args.max_length,
        args.template
    )
    
    # 步骤4: 保存
    output_path = save_tokenized_dataset(tokenized_dataset, args.output_path, args.val_ratio)
    
    print("=" * 50)
    print("🎉 处理完成!")
    print(f"📁 Tokenized数据保存在: {output_path}")
    print("💡 现在可以在训练脚本中使用 --tokenized_path 参数")
    print("=" * 50)


if __name__ == "__main__":
    main()
