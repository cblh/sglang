import torch
from transformers import LlamaConfig
from typing import Optional

# SGLang SRT推理引擎核心依赖
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors

# 导入SGLang原生优化版Llama实现（内置RadixAttention、PagedAttention、KV缓存）
from sglang.srt.models.llama import LlamaForCausalLM

class LlamaWrapperModel(LlamaForCausalLM):
    def __init__(
        self,
        config: LlamaConfig,
        quant_config: Optional[QuantizationConfig] = None,
    ):


