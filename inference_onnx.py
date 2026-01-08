#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Turn Detection ONNX 推理模块
使用 ONNX Runtime 进行对话轮次检测推理
"""

import json
import argparse
import time
from typing import List, Dict, Any, Union
from pathlib import Path
import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

# 读取system prompt
def load_system_prompt_cn():
    with open("system_prompt_cn.txt", "r", encoding="utf-8") as f:
        return f.read().strip()

def load_system_prompt_en():
    with open("system_prompt_en.txt", "r", encoding="utf-8") as f:
        return f.read().strip()

class TurnDetectorONNX:
    """基于 ONNX 的对话轮次检测器"""
    
    def __init__(self, model_path: str, use_quantized: bool = True):
        """
        初始化检测器
        
        Args:
            model_path: ONNX 模型路径（目录）
            use_quantized: 是否使用量化模型
        """
        self.model_path = model_path
        
        # 加载 tokenizer
        print(f"Loading tokenizer from: {model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        
        # 查找 ONNX 模型文件
        model_dir = Path(model_path).resolve()  # 直接使用 resolve() 获取绝对路径
        
        # 调试信息
        if not model_dir.exists():
            raise ValueError(f"模型路径不存在: {model_dir}")
        
        if not model_dir.is_dir():
            raise ValueError(f"模型路径不是目录: {model_dir}")
        
        # 查找所有 ONNX 文件
        all_onnx = list(model_dir.glob("*.onnx"))
        if not all_onnx:
            all_onnx = list(model_dir.rglob("*.onnx"))
        
        # 根据 use_quantized 参数过滤
        if use_quantized:
            # 优先使用量化模型
            onnx_files = [f for f in all_onnx if "quantized" in str(f)]
            # 如果没找到量化模型，使用所有 onnx 文件
            if not onnx_files:
                onnx_files = all_onnx
        else:
            # 排除量化模型
            onnx_files = [f for f in all_onnx if "quantized" not in str(f)]
        
        if not onnx_files:
            # 列出目录内容以便调试
            all_files = list(model_dir.iterdir()) if model_dir.is_dir() else []
            raise ValueError(f"在 {model_path} 中未找到 ONNX 文件。目录内容: {[f.name for f in all_files[:10]]}, 找到的onnx: {all_onnx}")
        
        onnx_file = onnx_files[0]
        print(f"Loading ONNX model from: {onnx_file}")
        if "quantized" in str(onnx_file):
            print("✅ 使用量化模型")
        
        # 创建 ONNX Runtime 会话
        providers = ['CPUExecutionProvider']
        if ort.get_device() == 'GPU':
            providers.insert(0, 'CUDAExecutionProvider')
        
        # 配置会话选项
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        
        self.session = ort.InferenceSession(
            str(onnx_file),
            sess_options=sess_options,
            providers=providers
        )
        
        print(f"Using providers: {self.session.get_providers()}")
        
        # 系统提示词
        self.system_prompt_zh = load_system_prompt_cn()
        self.system_prompt_en = load_system_prompt_en()
    
    def _detect_language(self, text: str) -> str:
        """检测文本主要语言"""
        clean_text = text.replace("user: ", "").replace("assistant: ", "")
        chinese_chars = len([c for c in clean_text if '\u4e00' <= c <= '\u9fff'])
        total_chars = len([c for c in clean_text if c.isalnum()])
        
        if total_chars == 0:
            return 'zh'
            
        chinese_ratio = chinese_chars / total_chars
        return 'zh' if chinese_ratio > 0.3 else 'en'
    
    def _format_conversation(self, conversation: Union[str, List[Dict[str, str]]]) -> str:
        """格式化对话内容"""
        if isinstance(conversation, str):
            return conversation
            
        formatted_lines = []
        for msg in conversation:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role in ["user", "assistant"]:
                formatted_lines.append(f"{role}: {content}")
                
        return "\n".join(formatted_lines)
    
    def _prepare_model_inputs(self, input_ids: np.ndarray, past_key_values=None, past_seq_len=0):
        """准备模型输入，包括 attention_mask 和 past_key_values"""
        batch_size = input_ids.shape[0]
        seq_len = input_ids.shape[1]
        
        # 准备基础输入
        model_inputs = {
            "input_ids": input_ids.astype(np.int64),
            "attention_mask": np.ones((batch_size, past_seq_len + seq_len), dtype=np.int64)
        }
        
        # past_key_values (KV cache)
        num_layers = 18  # Gemma3-270M 有 18 层
        for i in range(num_layers):
            key_name = f"past_key_values.{i}.key"
            value_name = f"past_key_values.{i}.value"
            
            if past_key_values and key_name in past_key_values and value_name in past_key_values:
                # 使用提供的 past_key_values
                model_inputs[key_name] = past_key_values[key_name].astype(np.float32)
                model_inputs[value_name] = past_key_values[value_name].astype(np.float32)
            else:
                # 第一次推理时，past_key_values 为空
                # 形状: [batch_size, 1, past_sequence_length, 256]
                model_inputs[key_name] = np.zeros((batch_size, 1, past_seq_len, 256), dtype=np.float32)
                model_inputs[value_name] = np.zeros((batch_size, 1, past_seq_len, 256), dtype=np.float32)
        
        return model_inputs
    
    def detect(self, conversation: Union[str, List[Dict[str, str]]], max_new_tokens: int = 10) -> int:
        """
        检测对话轮次状态
        
        Args:
            conversation: 对话内容
            max_new_tokens: 最大生成token数
            
        Returns:
            状态码：0-不完整，1-完整，2-要求等待
        """
        # 格式化对话
        formatted_conv = self._format_conversation(conversation)
        
        # 检测语言
        language = self._detect_language(formatted_conv)
        system_prompt = self.system_prompt_zh if language == 'zh' else self.system_prompt_en
        
        # 构建用户提示词
        if language == 'zh':
            user_content = f"请分析以下对话中用户最后说的话：\n{formatted_conv}"
        else:
            user_content = f"Please analyze the user's last message in the following conversation:\n{formatted_conv}"
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}
        ]
        
        # 应用聊天模板
        input_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        # Tokenize
        inputs = self.tokenizer(input_text, return_tensors="np")
        input_ids = inputs["input_ids"].astype(np.int64)
        
        # 准备模型输入（第一次推理，past_seq_len=0）
        past_seq_len = 0
        model_inputs = self._prepare_model_inputs(input_ids, past_seq_len=past_seq_len)
        
        # 生成
        generated_tokens = []
        past_key_values = None
        
        for step in range(max_new_tokens):
            # 运行模型
            outputs = self.session.run(None, model_inputs)
            
            # 获取输出
            # 输出顺序: logits, present.0.key, present.0.value, present.1.key, present.1.value, ...
            logits = outputs[0]
            
            # 提取 present (作为下一次的 past_key_values)
            num_layers = 18
            past_key_values = {}
            for i in range(num_layers):
                key_idx = 1 + i * 2
                value_idx = 2 + i * 2
                if key_idx < len(outputs) and value_idx < len(outputs):
                    past_key_values[f"past_key_values.{i}.key"] = outputs[key_idx]
                    past_key_values[f"past_key_values.{i}.value"] = outputs[value_idx]
            
            # 获取下一个token
            next_token_logits = logits[0, -1, :]
            next_token_id = int(np.argmax(next_token_logits))
            
            # 检查是否结束
            if next_token_id == self.tokenizer.eos_token_id:
                break
            
            generated_tokens.append(next_token_id)
            
            # 检查是否生成了数字
            next_token = self.tokenizer.decode([next_token_id])
            if next_token.strip() in ['0', '1', '2']:
                # 找到了数字，直接返回
                return int(next_token.strip())
            
            # 准备下一次迭代的输入
            # 只输入新生成的 token (单个token)
            new_input_ids = np.array([[next_token_id]], dtype=np.int64)
            past_seq_len = past_key_values["past_key_values.0.key"].shape[2] if past_key_values else 0
            model_inputs = self._prepare_model_inputs(new_input_ids, past_key_values, past_seq_len)
        
        # 如果循环结束还没找到数字，尝试从生成的序列中提取
        if len(generated_tokens) > 0:
            response = self.tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
        else:
            # 从最后一次 logits 中提取
            response = self.tokenizer.decode([int(np.argmax(logits[0, -1, :]))], skip_special_tokens=True).strip()
        
        # 提取数字结果
        try:
            for char in response:
                if char in ['0', '1', '2']:
                    return int(char)
            # 如果没有找到有效数字，返回默认值
            print(f"Warning: No valid result found in response: '{response}', returning 0")
            return 0
        except Exception as e:
            print(f"Error parsing response: '{response}', error: {e}")
            return 0
    
    def detect_batch(self, conversations: List[Union[str, List[Dict[str, str]]]], max_new_tokens: int = 10) -> List[int]:
        """批量检测对话轮次状态"""
        results = []
        for conv in conversations:
            result = self.detect(conv, max_new_tokens)
            results.append(result)
        return results
    
    def detect_with_explanation(self, conversation: Union[str, List[Dict[str, str]]], max_new_tokens: int = 10) -> Dict[str, Any]:
        """检测对话轮次状态并返回详细信息"""
        result = self.detect(conversation, max_new_tokens)
        
        status_map = {
            0: "不完整",
            1: "完整",
            2: "要求等待"
        }
        
        description_map = {
            0: "用户的话语未说完，存在停顿、犹豫或明显的未完成表达",
            1: "用户的话语表达完整，意思清晰明确，不需要继续补充",
            2: "用户明确表示要打断或暂停AI的回复，要求AI停止说话或等待"
        }
        
        return {
            "status_code": result,
            "status_name": status_map.get(result, "未知"),
            "description": description_map.get(result, "未知状态"),
            "conversation": self._format_conversation(conversation)
        }


def main():
    """命令行接口"""
    parser = argparse.ArgumentParser(description="Turn Detection ONNX 推理工具")
    parser.add_argument("--model_path", type=str, default="./turn-detection-onnx",
                       help="ONNX 模型路径")
    parser.add_argument("--use_quantized", action="store_true", default=None,
                       help="使用量化模型（如果未指定，将根据路径自动判断）")
    parser.add_argument("--input", type=str,
                       help="输入对话内容（字符串格式）")
    parser.add_argument("--input_file", type=str,
                       help="输入对话文件（JSON格式）")
    parser.add_argument("--output_file", type=str,
                       help="输出结果文件")
    parser.add_argument("--interactive", action="store_true",
                       help="交互式模式")
    parser.add_argument("--max_new_tokens", type=int, default=10,
                       help="最大生成token数")
    
    args = parser.parse_args()
    
    # 如果未指定 use_quantized，根据路径自动判断
    use_quantized = args.use_quantized
    if use_quantized is None:
        use_quantized = "quantized" in args.model_path.lower()
        if use_quantized:
            print(f"自动检测到量化模型路径，使用量化模型")
    
    # 初始化检测器
    detector = TurnDetectorONNX(args.model_path, use_quantized)
    
    if args.interactive:
        # 交互式模式
        print("=== Turn Detection ONNX 交互式模式 ===")
        print("输入格式: user: 你好\\nassistant: 你好！\\nuser: 我想...")
        print("输入 'quit' 退出")
        print()
        
        while True:
            try:
                user_input = input("请输入对话内容: ").strip()
                if user_input.lower() == 'quit':
                    break
                    
                if not user_input:
                    continue
                
                start_time = time.time()
                result = detector.detect_with_explanation(user_input, args.max_new_tokens)
                inference_time = (time.time() - start_time) * 1000
                
                print(f"检测结果: {result['status_code']} - {result['status_name']}")
                print(f"说明: {result['description']}")
                print(f"推理时间: {inference_time:.2f} ms")
                print("-" * 50)
                
            except KeyboardInterrupt:
                print("\n退出交互式模式")
                break
            except Exception as e:
                print(f"错误: {e}")
                
    elif args.input:
        # 单次检测
        start_time = time.time()
        result = detector.detect_with_explanation(args.input, args.max_new_tokens)
        inference_time = (time.time() - start_time) * 1000
        
        result["inference_time_ms"] = inference_time
        
        if args.output_file:
            with open(args.output_file, 'w', encoding='utf-8') as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            print(f"结果已保存到: {args.output_file}")
        else:
            print(json.dumps(result, ensure_ascii=False, indent=2))
            
    elif args.input_file:
        # 批量检测
        with open(args.input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        if isinstance(data, list):
            conversations = data
        else:
            conversations = [data]
            
        results = []
        total_time = 0
        
        for i, conv in enumerate(conversations):
            start_time = time.time()
            result = detector.detect_with_explanation(conv, args.max_new_tokens)
            inference_time = (time.time() - start_time) * 1000
            result["inference_time_ms"] = inference_time
            results.append(result)
            total_time += inference_time
            print(f"处理进度: {i+1}/{len(conversations)}, 平均时间: {total_time/(i+1):.2f} ms")
            
        if args.output_file:
            with open(args.output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"结果已保存到: {args.output_file}")
        else:
            print(json.dumps(results, ensure_ascii=False, indent=2))
            
    else:
        # 演示示例
        print("=== Turn Detection ONNX 演示 ===")
        
        examples = [
            "user: 我们来成语接龙吧\nassistant: 杞人忧天\nuser: 天天向上",
            "user: 我想要...",
            "user: 停",
            "user: 今天天气很好",
            "user: 关于这个问题，嗯...",
            "user: 等等，让我想想"
        ]
        
        for example in examples:
            print(f"\n输入: {repr(example)}")
            start_time = time.time()
            result = detector.detect_with_explanation(example, args.max_new_tokens)
            inference_time = (time.time() - start_time) * 1000
            print(f"结果: {result['status_code']} - {result['status_name']}")
            print(f"说明: {result['description']}")
            print(f"推理时间: {inference_time:.2f} ms")


if __name__ == "__main__":
    main()

