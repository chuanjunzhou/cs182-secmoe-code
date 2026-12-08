"""The frozen base model shared by every script.

Three environment variables replace the model, the device and the precision, so that the scripts can be rehearsed
without a GPU on a tiny stand-in model (scripts/smoke_test.py): SECMOE_MODEL (a hub id or a folder), SECMOE_DEVICE
(default cuda) and SECMOE_DTYPE (default bfloat16). Left unset, nothing changes.
"""
from __future__ import annotations

import os

MODEL_ID = os.environ.get("SECMOE_MODEL", "allenai/OLMoE-1B-7B-0125-Instruct")


def load_tokenizer(model_id: str = MODEL_ID):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_id)


def load_base_model(model_id: str = MODEL_ID, device: str | None = None, dtype=None, experts_implementation: str = "grouped_mm"):
    """OLMoE in bf16 on the GPU, in eval mode, with the fused grouped-matmul expert kernel."""
    import torch
    from transformers import AutoModelForCausalLM

    device = device or os.environ.get("SECMOE_DEVICE", "cuda")
    dtype = dtype or getattr(torch, os.environ.get("SECMOE_DTYPE", "bfloat16"))
    kwargs = dict(dtype=dtype, device_map=device)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, experts_implementation=experts_implementation, **kwargs)
    except (TypeError, ValueError):  # a transformers build without that option
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    return model.eval()
