#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Turn Detection 模型 ONNX 量化脚本
将训练好的模型转换为 ONNX 格式并进行量化
"""

import os
import json
import argparse
import time
import random
import shutil
from pathlib import Path
from typing import List, Dict, Any, Union, Optional
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
try:
    from optimum.onnxruntime import ORTModelForCausalLM
    try:
        from optimum.onnxruntime.configuration import AutoQuantizationConfig, AutoConfig
    except ImportError:
        # 某些版本的 optimum 可能没有 AutoConfig
        AutoConfig = None
    try:
        from optimum.onnxruntime import ORTQuantizer
    except ImportError:
        ORTQuantizer = None
    OPTIMUM_AVAILABLE = True
except ImportError as e:
    OPTIMUM_AVAILABLE = False
    print(f"警告: optimum 导入失败: {e}")
except Exception as e:
    OPTIMUM_AVAILABLE = False
    print(f"警告: optimum 导入时出现异常: {e}")

import onnxruntime as ort
from onnxruntime.quantization import (
    quantize_static,
    QuantType,
    QuantFormat,
    CalibrationDataReader
)
import numpy as np

# 读取system prompt
def load_system_prompt_cn():
    with open("system_prompt_cn.txt", "r", encoding="utf-8") as f:
        return f.read().strip()

def load_system_prompt_en():
    with open("system_prompt_en.txt", "r", encoding="utf-8") as f:
        return f.read().strip()

def detect_language(text: str) -> str:
    """检测文本主要语言"""
    clean_text = text.replace("user: ", "").replace("assistant: ", "")
    chinese_chars = len([c for c in clean_text if '\u4e00' <= c <= '\u9fff'])
    total_chars = len([c for c in clean_text if c.isalnum()])
    
    if total_chars == 0:
        return 'zh'
        
    chinese_ratio = chinese_chars / total_chars
    return 'zh' if chinese_ratio > 0.3 else 'en'

def format_conversation(conversation: Union[str, List[Dict[str, str]]]) -> str:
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

class CalibrationDataReaderWrapper(CalibrationDataReader):
    """校准数据读取器"""
    def __init__(self, calibration_data: List[Dict[str, np.ndarray]]):
        self.calibration_data = calibration_data
        self.current_index = 0
    
    def get_next(self):
        """获取下一个校准数据样本"""
        if self.current_index >= len(self.calibration_data):
            return None
        data = self.calibration_data[self.current_index]
        self.current_index += 1
        return data
    
    def rewind(self):
        """重置到开始位置"""
        self.current_index = 0

# 模块级变量用于缓存 session
_calibration_session_cache: Optional[ort.InferenceSession] = None

def _get_onnx_session(model_path: str) -> ort.InferenceSession:
    """获取或创建 ONNX Runtime 会话（带缓存）"""
    global _calibration_session_cache
    
    if _calibration_session_cache is not None:
        return _calibration_session_cache
    
    # 查找 ONNX 文件
    if os.path.isdir(model_path):
        onnx_files = list(Path(model_path).rglob("*.onnx"))
        # 排除已量化的模型和推断模型
        onnx_files = [f for f in onnx_files if "quantized" not in str(f) and "inferred" not in str(f)]
        if not onnx_files:
            raise ValueError(f"在 {model_path} 中未找到 ONNX 文件")
        onnx_file = onnx_files[0]
    else:
        onnx_file = Path(model_path)
    
    if not onnx_file.exists():
        raise ValueError(f"ONNX 模型文件不存在: {onnx_file}")
    
    _calibration_session_cache = ort.InferenceSession(
        str(onnx_file),
        providers=['CPUExecutionProvider']
    )
    return _calibration_session_cache

def _prepare_model_inputs(
    input_ids: np.ndarray,
    session: ort.InferenceSession,
    past_seq_len: int = 1
) -> Dict[str, np.ndarray]:
    """
    准备模型输入（包括所有必需的输入）
    
    Args:
        input_ids: 输入的 token IDs
        session: ONNX Runtime 会话
        past_seq_len: past_key_values 的序列长度（用于校准）
    
    Returns:
        模型输入字典
    """
    input_names = [inp.name for inp in session.get_inputs()]
    model_inputs = {}
    
    batch_size = input_ids.shape[0]
    seq_len = input_ids.shape[1]
    
    for name in input_names:
        if name == "input_ids":
            model_inputs[name] = input_ids
        elif name == "attention_mask":
            # attention_mask 需要匹配 past_seq_len + seq_len
            attention_mask = np.ones((batch_size, past_seq_len + seq_len), dtype=np.int64)
            model_inputs[name] = attention_mask
        elif name.startswith("past_key_values"):
            if ".key" in name or ".value" in name:
                # 形状是 [batch, num_heads, past_seq_len, head_dim]
                model_inputs[name] = np.zeros((batch_size, 1, past_seq_len, 256), dtype=np.float32)
    
    return model_inputs

def _process_calibration_sample(
    conversation: str,
    tokenizer: AutoTokenizer,
    session: ort.InferenceSession,
    past_seq_len: int = 1
) -> Optional[Dict[str, np.ndarray]]:
    """
    处理单个校准样本
    
    Args:
        conversation: 对话内容
        tokenizer: Tokenizer
        session: ONNX Runtime 会话
        past_seq_len: past_key_values 的序列长度
    
    Returns:
        模型输入字典，如果处理失败返回 None
    """
    try:
        # 检测语言
        language = detect_language(conversation)
        system_prompt = load_system_prompt_cn() if language == 'zh' else load_system_prompt_en()
        
        # 构建输入
        if language == 'zh':
            user_content = f"请分析以下对话中用户最后说的话：\n{conversation}"
        else:
            user_content = f"Please analyze the user's last utterance in the following conversation:\n{conversation}"
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}
        ]
        
        # 应用聊天模板
        input_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        # Tokenize
        inputs = tokenizer(input_text, return_tensors="np")
        input_ids = inputs["input_ids"].astype(np.int64)
        
        # 准备模型输入
        model_inputs = _prepare_model_inputs(input_ids, session, past_seq_len)
        
        return model_inputs
        
    except Exception as e:
        print(f"警告: 处理校准样本失败: {e}")
        return None

def prepare_calibration_data(
    model_path: str,
    calibration_dataset_path: Optional[str] = None,
    num_samples: int = 100
) -> List[Dict[str, np.ndarray]]:
    """
    准备校准数据集
    
    Args:
        model_path: ONNX 模型路径（用于获取 tokenizer）
        calibration_dataset_path: 校准数据集路径（JSONL格式），如果为None则使用SFT.jsonl
        num_samples: 校准样本数量
    
    Returns:
        校准数据列表
    """
    global _calibration_session_cache
    
    print(f"准备校准数据集（{num_samples} 个样本）...")
    
    # 重置 session 缓存
    _calibration_session_cache = None
    
    # 加载 tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    # 获取 ONNX session
    session = _get_onnx_session(model_path)
    
    # 加载校准数据集
    if calibration_dataset_path is None:
        calibration_dataset_path = "SFT.jsonl"
    
    calibration_data = []
    past_seq_len = 1  # 使用 1 避免 ReduceMax 错误（静态量化要求）
    
    if os.path.exists(calibration_dataset_path):
        # 从文件加载
        with open(calibration_dataset_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            # 随机选择样本
            selected_lines = random.sample(lines, min(num_samples, len(lines)))
            
            for line in selected_lines:
                try:
                    sample = json.loads(line.strip())
                    conversation = sample.get("input", "")
                    
                    model_inputs = _process_calibration_sample(
                        conversation, tokenizer, session, past_seq_len
                    )
                    
                    if model_inputs is not None:
                        calibration_data.append(model_inputs)
                        
                except Exception as e:
                    print(f"警告: 跳过无效样本: {e}")
                    continue
    else:
        # 使用默认样本
        print(f"警告: 校准数据集文件不存在: {calibration_dataset_path}")
        print("使用默认样本生成校准数据...")
        
        default_samples = [
            "user: 你好",
            "user: 我想要...",
            "user: 停",
            "user: 今天天气很好",
            "user: 关于这个问题，嗯...",
        ]
        
        # 重复样本直到达到所需数量
        for conv in default_samples * (num_samples // len(default_samples) + 1):
            if len(calibration_data) >= num_samples:
                break
            
            model_inputs = _process_calibration_sample(
                conv, tokenizer, session, past_seq_len
            )
            
            if model_inputs is not None:
                calibration_data.append(model_inputs)
    
    print(f"✅ 准备了 {len(calibration_data)} 个校准样本")
    return calibration_data

def convert_to_onnx(
    model_path: str,
    output_dir: str,
    device: str = "cpu"
):
    """
    将 PyTorch 模型转换为 ONNX 格式
    
    Args:
        model_path: 原始模型路径
        output_dir: ONNX 模型输出目录
        device: 转换时使用的设备
    """
    print(f"\n{'='*60}")
    print("步骤 1: 转换为 ONNX 格式")
    print(f"{'='*60}")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"加载模型: {model_path}")
    print(f"输出目录: {output_dir}")
    
    # 加载 tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    # 加载模型
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float32,  # ONNX 转换需要 float32
        device_map=None
    )
    model.eval()
    
    if device == "cuda" and torch.cuda.is_available():
        model = model.to("cuda")
        device_str = "cuda"
    else:
        model = model.to("cpu")
        device_str = "cpu"
    
    print(f"使用设备: {device_str}")
    
    # 使用 optimum 转换为 ONNX
    # 运行时再次检查 optimum 是否可用
    try:
        from optimum.onnxruntime import ORTModelForCausalLM
        optimum_available = True
    except ImportError:
        optimum_available = False
        print("❌ optimum 未安装，无法使用自动转换")
        print("请安装: pip install \"optimum[onnxruntime]\"")
        print("尝试使用传统方法转换...")
        return convert_to_onnx_manual(model, tokenizer, output_dir, device_str)
    
    if not optimum_available:
        print("❌ optimum 不可用，尝试使用传统方法转换...")
        return convert_to_onnx_manual(model, tokenizer, output_dir, device_str)
    
    try:
        print("开始转换为 ONNX...")
        print("⚠️  注意: 对于生成式模型，ONNX 转换可能需要较长时间...")
        
        # 先尝试直接导出（从模型路径）
        try:
            print("尝试从模型路径直接导出...")
            onnx_model = ORTModelForCausalLM.from_pretrained(
                model_path,
                export=True,
                provider="CPUExecutionProvider" if device_str == "cpu" else "CUDAExecutionProvider"
            )
            
            # 保存 ONNX 模型
            onnx_model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)
            
            print(f"✅ ONNX 模型已保存到: {output_dir}")
            
            # 计算模型大小
            model_size = sum(f.stat().st_size for f in Path(output_dir).rglob('*.onnx'))
            print(f"ONNX 模型大小: {model_size / 1024 / 1024:.2f} MB")
            
            return onnx_model, tokenizer
            
        except Exception as e1:
            print(f"⚠️  直接导出失败: {e1}")
            print("尝试使用模型对象导出...")
            
            # 备用方法：使用已加载的模型对象
            try:
                # 导出（不使用 AutoConfig，直接使用模型对象）
                onnx_model = ORTModelForCausalLM.from_pretrained(
                    model,
                    export=True,
                    provider="CPUExecutionProvider" if device_str == "cpu" else "CUDAExecutionProvider"
                )
                
                onnx_model.save_pretrained(output_dir)
                tokenizer.save_pretrained(output_dir)
                
                print(f"✅ ONNX 模型已保存到: {output_dir}")
                
                model_size = sum(f.stat().st_size for f in Path(output_dir).rglob('*.onnx'))
                print(f"ONNX 模型大小: {model_size / 1024 / 1024:.2f} MB")
                
                return onnx_model, tokenizer
            except Exception as e2:
                print(f"⚠️  使用模型对象导出也失败: {e2}")
                raise e2
        
    except Exception as e:
        print(f"❌ 使用 optimum 转换失败: {e}")
        print("尝试使用传统方法转换...")
        print("⚠️  注意: 传统方法可能不支持完整的生成功能")
        
        # 备用方法：手动导出
        return convert_to_onnx_manual(model, tokenizer, output_dir, device_str)

def convert_to_onnx_manual(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    output_dir: str,
    device: str
):
    """手动转换为 ONNX（备用方法）"""
    print("使用手动方法转换...")
    
    # 强制禁用 cache 以避免 DynamicCache 报错
    model.config.use_cache = False
    
    # 包装模型以只返回 logits，绕过 DynamicCache 的输出
    class OnnxModelWrapper(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model
        def forward(self, input_ids):
            # 显式传递 use_cache=False
            outputs = self.model(input_ids=input_ids, use_cache=False)
            return outputs.logits

    wrapped_model = OnnxModelWrapper(model)
    wrapped_model.eval()

    # 准备示例输入
    dummy_input = "user: 你好"
    messages = [
        {"role": "system", "content": load_system_prompt_cn()},
        {"role": "user", "content": f"请分析以下对话中用户最后说的话：\n{dummy_input}"}
    ]
    
    input_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    
    inputs = tokenizer(input_text, return_tensors="pt")
    input_ids = inputs["input_ids"]
    
    if device == "cuda":
        input_ids = input_ids.to("cuda")
        wrapped_model = wrapped_model.to("cuda")
    else:
        input_ids = input_ids.to("cpu")
        wrapped_model = wrapped_model.to("cpu")
    
    # 导出 ONNX
    onnx_path = os.path.join(output_dir, "model.onnx")
    
    print(f"开始手动导出到: {onnx_path}")
    torch.onnx.export(
        wrapped_model,
        (input_ids,),
        onnx_path,
        input_names=["input_ids"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "logits": {0: "batch_size", 1: "sequence_length"}
        },
        opset_version=14,
        do_constant_folding=True,
    )
    
    tokenizer.save_pretrained(output_dir)
    print(f"✅ ONNX 模型已保存到: {onnx_path}")
    
    return None, tokenizer

def quantize_onnx_model(
    onnx_model_path: str,
    output_path: str,
    calibration_dataset_path: str = None,
    num_calibration_samples: int = 100
):
    """
    静态量化 ONNX 模型
    
    Args:
        onnx_model_path: ONNX 模型路径或目录
        output_path: 量化后的模型输出路径
        calibration_dataset_path: 校准数据集路径（JSONL格式），如果为None则使用SFT.jsonl
        num_calibration_samples: 校准样本数量
    """
    print(f"\n{'='*60}")
    print("步骤 2: 静态量化 ONNX 模型")
    print(f"{'='*60}")
    
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 查找 ONNX 模型文件
    if os.path.isdir(onnx_model_path):
        onnx_files = list(Path(onnx_model_path).rglob("*.onnx"))
        # 排除已量化的模型和推断模型
        onnx_files = [f for f in onnx_files if "quantized" not in str(f) and "inferred" not in str(f)]
        if not onnx_files:
            raise ValueError(f"在 {onnx_model_path} 中未找到 ONNX 文件")
        main_onnx_file = onnx_files[0]  # 使用第一个找到的 ONNX 文件
    else:
        main_onnx_file = Path(onnx_model_path)
    
    print(f"输入模型: {main_onnx_file}")
    print(f"输出路径: {output_path}")
    
    quantized_model_path = output_path / "model_quantized.onnx"
    
    # 准备校准数据
    print("\n准备校准数据...")
    calibration_data = prepare_calibration_data(
        onnx_model_path,
        calibration_dataset_path,
        num_calibration_samples
    )
    
    if not calibration_data:
        raise ValueError("无法准备校准数据，请检查数据集路径")
    
    print(f"✅ 准备了 {len(calibration_data)} 个校准样本")
    
    # 创建校准数据读取器
    calibration_reader = CalibrationDataReaderWrapper(calibration_data)
    
    # 执行静态量化
    print("\n开始静态量化...")
    print("⚠️  注意: 静态量化可能需要较长时间，请耐心等待...")
    
    # 尝试多种量化配置
    quantization_configs = [
        {
            "name": "QOperator + QUInt8 + 仅量化 MatMul",
            "quant_format": QuantFormat.QOperator,
            "activation_type": QuantType.QUInt8,
            "weight_type": QuantType.QUInt8,
            "op_types": ['MatMul'],  # 只量化 MatMul，避免 KV cache 相关操作
        },
        {
            "name": "QDQ + QUInt8 + 仅量化 MatMul",
            "quant_format": QuantFormat.QDQ,
            "activation_type": QuantType.QUInt8,
            "weight_type": QuantType.QUInt8,
            "op_types": ['MatMul'],  # 只量化 MatMul
        },
        {
            "name": "QOperator + QUInt8 + 量化 MatMul/Add",
            "quant_format": QuantFormat.QOperator,
            "activation_type": QuantType.QUInt8,
            "weight_type": QuantType.QUInt8,
            "op_types": ['MatMul', 'Add'],  # 量化 MatMul 和 Add
        },
        {
            "name": "QOperator + QUInt8 + 所有支持的操作",
            "quant_format": QuantFormat.QOperator,
            "activation_type": QuantType.QUInt8,
            "weight_type": QuantType.QUInt8,
            "op_types": None,  # 量化所有支持的操作
        },
        {
            "name": "QOperator + QInt8 激活",
            "quant_format": QuantFormat.QOperator,
            "activation_type": QuantType.QInt8,
            "weight_type": QuantType.QUInt8,
            "op_types": ['MatMul'],  # 只量化 MatMul
        },
    ]
    
    last_error = None
    for config in quantization_configs:
        try:
            print(f"\n尝试配置: {config['name']}")
            quantize_kwargs = {
                "model_input": str(main_onnx_file),
                "model_output": str(quantized_model_path),
                "calibration_data_reader": calibration_reader,
                "quant_format": config["quant_format"],
                "activation_type": config["activation_type"],
                "weight_type": config["weight_type"],
            }
            
            if config["op_types"] is not None:
                quantize_kwargs["op_types_to_quantize"] = config["op_types"]
            
            quantize_static(**quantize_kwargs)
            print(f"✅ 静态量化成功: {config['name']}")
            print(f"✅ 量化模型已保存到: {quantized_model_path}")
            # 重置校准读取器以便下次使用
            calibration_reader.rewind()
            break
            
        except Exception as e:
            last_error = e
            print(f"❌ 配置 {config['name']} 失败: {e}")
            # 重置校准读取器以便下次尝试
            calibration_reader.rewind()
            continue
    else:
        # 所有配置都失败了
        raise RuntimeError(f"所有静态量化配置都失败了。最后一个错误: {last_error}\n"
                          f"建议: 检查模型结构或减少校准样本数量")
    
    # 复制 tokenizer 文件
    if os.path.isdir(onnx_model_path):
        tokenizer_path = Path(onnx_model_path)
        for file in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", 
                     "added_tokens.json", "tokenizer.model", "chat_template.jinja"]:
            src = tokenizer_path / file
            if src.exists():
                shutil.copy2(src, output_path / file)
    
    # 复制 config 文件
    for file in ["config.json", "generation_config.json"]:
        src = Path(onnx_model_path) / file if os.path.isdir(onnx_model_path) else Path(onnx_model_path).parent / file
        if src.exists():
            shutil.copy2(src, output_path / file)
    
    # 计算模型大小
    original_size = main_onnx_file.stat().st_size
    quantized_size = quantized_model_path.stat().st_size
    compression_ratio = (1 - quantized_size / original_size) * 100
    
    print(f"\n模型大小对比:")
    print(f"  原始 ONNX: {original_size / 1024 / 1024:.2f} MB")
    print(f"  量化后: {quantized_size / 1024 / 1024:.2f} MB")
    print(f"  压缩率: {compression_ratio:.1f}%")
    
    return str(quantized_model_path)

def test_onnx_model(
    model_path: str,
    test_samples: List[Dict[str, Any]] = None,
    use_quantized: bool = False
):
    """
    测试 ONNX 模型
    
    Args:
        model_path: 模型路径
        test_samples: 测试样本列表
        use_quantized: 是否使用量化模型
    """
    print(f"\n{'='*60}")
    print("步骤 3: 测试 ONNX 模型")
    print(f"{'='*60}")
    
    # 加载 tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    # 准备测试样本
    if test_samples is None:
        test_samples = [
            {"input": "user: 你好", "target": 1},
            {"input": "user: 我想要...", "target": 0},
            {"input": "user: 停", "target": 2},
            {"input": "user: 今天天气很好", "target": 1},
            {"input": "user: 关于这个问题，嗯...", "target": 0},
        ]
    
    # 加载 ONNX 模型
    if use_quantized:
        onnx_files = list(Path(model_path).rglob("*quantized*.onnx"))
        if not onnx_files:
            onnx_files = list(Path(model_path).rglob("*.onnx"))
    else:
        onnx_files = list(Path(model_path).rglob("*.onnx"))
        # 排除量化模型
        onnx_files = [f for f in onnx_files if "quantized" not in str(f)]
    
    if not onnx_files:
        raise ValueError(f"在 {model_path} 中未找到 ONNX 文件")
    
    onnx_file = onnx_files[0]
    print(f"使用模型: {onnx_file}")
    
    # 创建 ONNX Runtime 会话
    providers = ['CPUExecutionProvider']
    if ort.get_device() == 'GPU':
        providers.insert(0, 'CUDAExecutionProvider')
    
    session = ort.InferenceSession(
        str(onnx_file),
        providers=providers
    )
    
    print(f"使用执行提供者: {session.get_providers()}")
    
    # 测试推理
    correct = 0
    total = 0
    inference_times = []
    
    zh_system_prompt = load_system_prompt_cn()
    en_system_prompt = load_system_prompt_en()
    
    for i, sample in enumerate(test_samples[:10]):  # 只测试前10个样本
        conversation = sample["input"]
        target = sample["target"]
        
        # 检测语言
        language = detect_language(conversation)
        system_prompt = zh_system_prompt if language == 'zh' else en_system_prompt
        
        # 构建输入
        if language == 'zh':
            user_content = f"请分析以下对话中用户最后说的话：\n{conversation}"
        else:
            user_content = f"Please analyze the user's last utterance in the following conversation:\n{conversation}"
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}
        ]
        
        input_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        # Tokenize
        inputs = tokenizer(input_text, return_tensors="np")
        input_ids = inputs["input_ids"].astype(np.int64)
        
        # 准备模型输入（包括所有必需的输入）
        batch_size = input_ids.shape[0]
        seq_len = input_ids.shape[1]
        past_seq_len = 0  # 第一次推理，past_seq_len=0
        
        # 获取模型输入名称
        input_names = [inp.name for inp in session.get_inputs()]
        
        # 准备模型输入字典
        model_inputs = {
            "input_ids": input_ids,
            "attention_mask": np.ones((batch_size, past_seq_len + seq_len), dtype=np.int64)
        }
        
        # 添加 past_key_values（KV cache）
        # 动态获取层数：从输入名称中提取
        past_key_value_names = [name for name in input_names if name.startswith("past_key_values")]
        layer_indices = set()
        for name in past_key_value_names:
            # 提取层索引，例如 "past_key_values.0.key" -> 0
            parts = name.split(".")
            if len(parts) >= 2 and parts[1].isdigit():
                layer_indices.add(int(parts[1]))
        
        # 为每一层添加 key 和 value
        for layer_idx in sorted(layer_indices):
            key_name = f"past_key_values.{layer_idx}.key"
            value_name = f"past_key_values.{layer_idx}.value"
            
            # 形状: [batch_size, 1, past_sequence_length, 256]
            if key_name in input_names:
                model_inputs[key_name] = np.zeros((batch_size, 1, past_seq_len, 256), dtype=np.float32)
            if value_name in input_names:
                model_inputs[value_name] = np.zeros((batch_size, 1, past_seq_len, 256), dtype=np.float32)
        
        # 推理
        start_time = time.time()
        
        # 运行模型
        outputs = session.run(None, model_inputs)
        logits = outputs[0]
        
        # 获取下一个token的预测
        next_token_logits = logits[0, -1, :]
        
        inference_time = (time.time() - start_time) * 1000  # 转换为毫秒
        inference_times.append(inference_time)
        
        # 解析结果
        try:
            # 首先尝试从 top token 中提取数字
            predicted_label = None
            
            # 获取数字 token 的 ID
            digit_token_ids = {}
            for digit in ['0', '1', '2']:
                token_ids = tokenizer.encode(digit, add_special_tokens=False)
                if token_ids:
                    digit_token_ids[digit] = token_ids[0]
            
            # 检查数字 token 的 logits，选择最高的
            best_digit = None
            best_logit = float('-inf')
            for digit, token_id in digit_token_ids.items():
                if token_id < len(next_token_logits):
                    logit = next_token_logits[token_id]
                    if logit > best_logit:
                        best_logit = logit
                        best_digit = digit
            
            if best_digit is not None:
                predicted_label = int(best_digit)
            else:
                # 如果数字 token 的 logits 都太低，尝试从 top tokens 中查找
                top_tokens = np.argsort(next_token_logits)[-100:][::-1]  # 检查 top 100
                for token_id in top_tokens:
                    token = tokenizer.decode([token_id])
                    for char in token:
                        if char in ['0', '1', '2']:
                            predicted_label = int(char)
                            break
                    if predicted_label is not None:
                        break
            
            if predicted_label == target:
                correct += 1
                status = "✅"
            else:
                status = "❌"
            
            total += 1
            
            print(f"{status} 样本 {i+1}: 预测={predicted_label}, 目标={target}, 时间={inference_time:.2f}ms")
            
        except Exception as e:
            print(f"❌ 样本 {i+1}: 解析错误 - {e}")
            total += 1
    
    if total > 0:
        accuracy = correct / total
        avg_time = np.mean(inference_times)
        print(f"\n准确率: {accuracy:.4f} ({correct}/{total})")
        print(f"平均推理时间: {avg_time:.2f} ms")
        print(f"P95 推理时间: {np.percentile(inference_times, 95):.2f} ms")
    
    return accuracy if total > 0 else 0.0

def compare_models(
    original_model_path: str,
    onnx_model_path: str,
    quantized_model_path: str,
    test_samples: List[Dict[str, Any]] = None
):
    """对比原始模型、ONNX模型和量化模型的性能"""
    print(f"\n{'='*60}")
    print("模型性能对比")
    print(f"{'='*60}")
    
    results = {}
    
    # 测试原始 PyTorch 模型
    print("\n1. 测试原始 PyTorch 模型...")
    try:
        from inference import TurnDetector
        detector = TurnDetector(original_model_path, device="cpu")
        
        if test_samples:
            correct = 0
            times = []
            for sample in test_samples[:10]:
                start = time.time()
                result = detector.detect(sample["input"])
                times.append((time.time() - start) * 1000)
                if result == sample["target"]:
                    correct += 1
            
            results["pytorch"] = {
                "accuracy": correct / len(test_samples[:10]),
                "avg_time": np.mean(times),
                "p95_time": np.percentile(times, 95)
            }
            print(f"   准确率: {results['pytorch']['accuracy']:.4f}")
            print(f"   平均时间: {results['pytorch']['avg_time']:.2f} ms")
    except Exception as e:
        print(f"   ⚠️  测试失败: {e}")
    
    # 测试 ONNX 模型
    print("\n2. 测试 ONNX 模型...")
    try:
        acc = test_onnx_model(onnx_model_path, test_samples, use_quantized=False)
        results["onnx"] = {"accuracy": acc}
    except Exception as e:
        print(f"   ⚠️  测试失败: {e}")
    
    # 测试量化模型
    print("\n3. 测试量化 ONNX 模型...")
    try:
        acc = test_onnx_model(quantized_model_path, test_samples, use_quantized=True)
        results["quantized"] = {"accuracy": acc}
    except Exception as e:
        print(f"   ⚠️  测试失败: {e}")
    
    # 打印对比结果
    print(f"\n{'='*60}")
    print("对比总结")
    print(f"{'='*60}")
    print(f"{'模型':<20} {'准确率':<10} {'平均时间(ms)':<15} {'P95时间(ms)':<15}")
    print("-" * 60)
    
    for model_name, metrics in results.items():
        acc = metrics.get("accuracy", 0)
        avg_t = metrics.get("avg_time", 0)
        p95_t = metrics.get("p95_time", 0)
        print(f"{model_name:<20} {acc:<10.4f} {avg_t:<15.2f} {p95_t:<15.2f}")
    
    return results

def main():
    parser = argparse.ArgumentParser(description="Turn Detection 模型 ONNX 量化工具")
    parser.add_argument("--model_path", type=str, default="./turn-detection",
                       help="原始模型路径")
    parser.add_argument("--output_dir", type=str, default="./turn-detection-onnx",
                       help="ONNX 模型输出目录")
    parser.add_argument("--quantized_dir", type=str, default="./turn-detection-onnx-quantized",
                       help="量化模型输出目录")
    parser.add_argument("--calibration_dataset", type=str, default=None,
                       help="校准数据集路径 (JSONL格式，默认使用 SFT.jsonl)")
    parser.add_argument("--num_calibration_samples", type=int, default=100,
                       help="校准样本数量 (默认: 100)")
    parser.add_argument("--device", type=str, default="cpu",
                       choices=["cpu", "cuda"],
                       help="转换时使用的设备")
    parser.add_argument("--test_file", type=str,
                       help="测试数据文件 (JSON格式)")
    parser.add_argument("--skip_conversion", action="store_true",
                       help="跳过 ONNX 转换（如果已转换）")
    parser.add_argument("--skip_quantization", action="store_true",
                       help="跳过量化（如果已量化）")
    parser.add_argument("--compare", action="store_true",
                       help="对比原始模型和量化模型")
    
    args = parser.parse_args()
    
    # 加载测试数据
    test_samples = None
    if args.test_file:
        with open(args.test_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            if isinstance(data, list):
                test_samples = data
            else:
                test_samples = [data]
    else:
        # 默认使用10个测试样本
        test_samples = [
            {"input": "user: 你好", "target": 1},
            {"input": "user: 我想要...", "target": 0},
            {"input": "user: 停", "target": 2},
            {"input": "user: 今天天气很好", "target": 1},
            {"input": "user: 关于这个问题，嗯...", "target": 0},
            {"input": "user: 请稍等", "target": 2},
            {"input": "user: 我明白了", "target": 1},
            {"input": "user: 那个，我想说...", "target": 0},
            {"input": "user: 好的，谢谢", "target": 1},
            {"input": "user: 等等，让我想想", "target": 2},
        ]
    
    # 步骤1: 转换为 ONNX
    if not args.skip_conversion:
        try:
            onnx_model, tokenizer = convert_to_onnx(
                args.model_path,
                args.output_dir,
                args.device
            )
        except Exception as e:
            print(f"❌ ONNX 转换失败: {e}")
            print("请检查模型路径和依赖是否正确安装")
            return
    else:
        print("跳过 ONNX 转换")
    
    # 步骤2: 静态量化
    if not args.skip_quantization:
        try:
            quantized_path = quantize_onnx_model(
                args.output_dir,
                args.quantized_dir,
                args.calibration_dataset,
                args.num_calibration_samples
            )
        except Exception as e:
            print(f"❌ 静态量化失败: {e}")
            print("\n故障排除建议:")
            print("1. 检查校准数据集路径是否正确")
            print("2. 尝试减少校准样本数量: --num_calibration_samples 50")
            print("3. 确保 ONNX 模型文件完整")
            return
    else:
        print("跳过量化")
        quantized_path = args.quantized_dir
    
    # 步骤3: 测试
    if test_samples:
        print("\n测试量化模型...")
        test_onnx_model(quantized_path, test_samples, use_quantized=True)
    
    # 步骤4: 对比
    import pdb; pdb.set_trace()
    if args.compare:
        compare_models(
            args.model_path,
            args.output_dir,
            quantized_path,
            test_samples
        )
    
    print(f"\n{'='*60}")
    print("✅ 量化完成！")
    print(f"{'='*60}")
    print(f"ONNX 模型: {args.output_dir}")
    print(f"量化模型: {quantized_path}")

if __name__ == "__main__":
    main()

