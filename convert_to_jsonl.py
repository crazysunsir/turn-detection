#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将文本文件转换为 JSONL 格式
支持将文本文件转换为与 SFT.jsonl 相同格式的 JSONL 文件
"""

import json
import argparse
from pathlib import Path


def convert_txt_to_jsonl(input_file: str, output_file: str, target: int = 0):
    """
    将文本文件转换为 JSONL 格式
    
    Args:
        input_file: 输入文本文件路径
        output_file: 输出 JSONL 文件路径
        target: 目标标签值（默认 0）
    """
    input_path = Path(input_file)
    output_path = Path(output_file)
    
    # 检查输入文件是否存在
    if not input_path.exists():
        raise FileNotFoundError(f"输入文件不存在: {input_file}")
    
    # 读取文本文件
    print(f"正在读取文件: {input_file}")
    with open(input_path, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f if line.strip()]
    
    print(f"读取到 {len(lines)} 条记录")
    
    # 转换为 JSONL 格式
    print(f"正在转换为 JSONL 格式，target={target}...")
    converted_count = 0
    
    with open(output_path, 'w', encoding='utf-8') as f:
        for line in lines:
            data = {
                'input': f'user: {line}',
                'target': target
            }
            f.write(json.dumps(data, ensure_ascii=False) + '\n')
            converted_count += 1
    
    print(f"✅ 成功转换 {converted_count} 条记录到 {output_file}")
    
    # 验证输出文件
    print(f"\n验证输出文件...")
    with open(output_path, 'r', encoding='utf-8') as f:
        sample_lines = [f.readline().strip() for _ in range(min(3, converted_count))]
    
    print("前3条记录示例:")
    for i, line in enumerate(sample_lines, 1):
        data = json.loads(line)
        print(f"  {i}. input: {data['input'][:50]}...")
        print(f"     target: {data['target']}")
    
    # 验证所有 target 值
    with open(output_path, 'r', encoding='utf-8') as f:
        targets = [json.loads(line.strip())['target'] for line in f]
    
    unique_targets = set(targets)
    print(f"\n验证结果:")
    print(f"  总记录数: {len(targets)}")
    print(f"  所有 target 都是 {target}: {all(t == target for t in targets)}")
    print(f"  target 值分布: {unique_targets}")
    
    if len(unique_targets) == 1 and target in unique_targets:
        print("✅ 验证通过！")
    else:
        print("⚠️  警告: target 值不符合预期")


def main():
    parser = argparse.ArgumentParser(description="将文本文件转换为 JSONL 格式")
    parser.add_argument("--input", type=str, required=True,
                       help="输入文本文件路径")
    parser.add_argument("--output", type=str, required=True,
                       help="输出 JSONL 文件路径")
    parser.add_argument("--target", type=int, default=0,
                       help="目标标签值（默认: 0）")
    
    args = parser.parse_args()
    
    try:
        convert_txt_to_jsonl(args.input, args.output, args.target)
    except Exception as e:
        print(f"❌ 错误: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())

