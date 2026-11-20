"""The frozen base model shared by every script."""
from __future__ import annotations

MODEL_ID = "allenai/OLMoE-1B-7B-0125-Instruct"


def load_tokenizer(model_id: str = MODEL_ID):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_id)


def load_base_model(model_id: str = MODEL_ID, device: str = "cuda", dtype=None, experts_implementation: str = "grouped_mm"):
    """OLMoE in bf16 on the GPU, in eval mode, with the fused grouped-matmul expert kernel."""
    import torch
    from transformers import AutoModelForCausalLM

    kwargs = dict(dtype=dtype or torch.bfloat16, device_map=device)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, experts_implementation=experts_implementation, **kwargs)
    except (TypeError, ValueError):  # a transformers build without that option
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    return model.eval()
