"""Victim-model generation backends behind one interface.

* ``VllmGenerator``: bulk generation with vLLM (``.venv-vllm``). The default; ~1-2 orders of magnitude
  faster than HF generate on this hardware.
* ``HfGenerator``: batched, left-padded ``transformers`` generation; the fallback for checkpoints vLLM
  cannot load (custom modules, masked-block variants). It also loads a pointer directory
  (``secmoe.routed_expert.export_pointer_checkpoint``): the base model with security experts that no standard
  checkpoint can hold, such as the always-on control.
* ``DummyGenerator``: for CPU tests of the pipeline; never use for numbers.

Prompts are already rendered strings (``secmoe.prompts.render``) that start with the bos text, so every
backend tokenizes with ``add_special_tokens=False`` and the model sees exactly the rendered bytes.
Decoding is greedy by default (temperature 0) and stops at OLMoE's eos (``|||IP_ADDRESS|||``, id 50279).
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

from secmoe.prompts import EOS

BASE_MODEL = "allenai/OLMoE-1B-7B-0125-Instruct"

VLLM_ENV_DEFAULTS = {
    # vLLM 0.33's default FlashInfer sampler JIT-compiles a kernel with nvcc at engine start; the 4090 box has no CUDA
    # toolkit ("Could not find nvcc and default cuda_home='/usr/local/cuda' doesn't exist"), so use the built-in sampler.
    "VLLM_USE_FLASHINFER_SAMPLER": "0",
}


def apply_vllm_env_defaults() -> None:
    """Set vLLM environment defaults that an explicit environment variable overrides; call before `import vllm`."""
    for key, value in VLLM_ENV_DEFAULTS.items():
        os.environ.setdefault(key, value)


@dataclass
class Generation:
    text: str
    finish_reason: str  # "stop" | "length" | "skipped_too_long" | "dummy"
    prompt_tokens: int
    output_tokens: int


class Generator(Protocol):
    name: str

    def generate(self, prompts: list[str]) -> list[Generation]: ...


def resolve_tokenizer(model: str, tokenizer: str | None = None) -> str:
    """A local checkpoint directory saved without tokenizer files falls back to the base tokenizer."""
    if tokenizer:
        return tokenizer
    p = Path(model)
    if p.is_dir() and not any((p / f).exists() for f in ("tokenizer.json", "tokenizer_config.json")):
        return BASE_MODEL
    return model


def eos_token_id(tok) -> int | None:
    """Id of OLMoE's eos text; falls back to the tokenizer's eos id if the text is not a single token."""
    if tok.eos_token == EOS and tok.eos_token_id is not None:
        return int(tok.eos_token_id)
    i = tok.convert_tokens_to_ids(EOS)
    if isinstance(i, int) and i >= 0 and i != tok.unk_token_id:
        return i
    return None


def _strip_eos(text: str) -> str:
    i = text.find(EOS)
    return text if i < 0 else text[:i]


class VllmGenerator:
    def __init__(
        self,
        model: str,
        tokenizer: str | None = None,
        *,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        max_model_len: int = 4096,
        gpu_memory_utilization: float = 0.85,
        seed: int = 0,
        dtype: str = "bfloat16",
    ):
        apply_vllm_env_defaults()
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        tok_path = resolve_tokenizer(model, tokenizer)
        self.name = f"vllm:{model}"
        self.tok = AutoTokenizer.from_pretrained(tok_path)
        self.max_tokens = max_tokens
        self.max_model_len = max_model_len
        t0 = time.time()
        self.llm = LLM(
            model=model,
            tokenizer=tok_path,
            dtype=dtype,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            seed=seed,
            enable_prefix_caching=True,
        )
        self.load_seconds = time.time() - t0
        eos_id = eos_token_id(self.tok)
        self.params = SamplingParams(
            temperature=temperature,
            max_tokens=max_tokens,
            stop=[EOS],
            stop_token_ids=[eos_id] if isinstance(eos_id, int) and eos_id >= 0 else None,
            seed=seed if temperature > 0 else None,
        )

    def generate(self, prompts: list[str]) -> list[Generation]:
        ids = [self.tok.encode(p, add_special_tokens=False) for p in prompts]
        limit = self.max_model_len - 1
        keep = [i for i, x in enumerate(ids) if len(x) <= limit]
        results: list[Generation | None] = [None] * len(prompts)
        for i, x in enumerate(ids):
            if len(x) > limit:
                results[i] = Generation("", "skipped_too_long", len(x), 0)
        if keep:
            outs = self.llm.generate([{"prompt_token_ids": ids[i]} for i in keep], self.params, use_tqdm=True)
            for i, o in zip(keep, outs):
                c = o.outputs[0]
                results[i] = Generation(_strip_eos(c.text), str(c.finish_reason), len(o.prompt_token_ids), len(c.token_ids))
        return results  # type: ignore[return-value]


class HfGenerator:
    def __init__(
        self,
        model: str,
        tokenizer: str | None = None,
        *,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        batch_size: int = 8,
        device: str = "cuda",
        dtype: str = "bfloat16",
        experts_implementation: str | None = "grouped_mm",
        max_model_len: int = 4096,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = os.environ.get("SECMOE_HF_DEVICE", device)  # rehearsals on a machine without a GPU: cpu
        dtype = os.environ.get("SECMOE_HF_DTYPE", dtype)     # and float32
        self.name = f"hf:{model}"
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(resolve_tokenizer(model, tokenizer))
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = "<pad>" if "<pad>" in self.tok.get_vocab() else self.tok.eos_token
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.batch_size = batch_size
        self.device = device
        self.max_model_len = max_model_len
        kwargs = dict(dtype=getattr(torch, dtype))  # no device_map: works without accelerate
        t0 = time.time()
        if (Path(model) / "secmoe_pointer.json").is_file():  # the base model with experts that are no standard checkpoint
            from secmoe.routed_expert import load_pointer_checkpoint

            self.model = load_pointer_checkpoint(model, dtype=kwargs["dtype"], experts_implementation=experts_implementation)
            self.name = f"hf:{model} (pointer)"
        else:
            try:
                self.model = AutoModelForCausalLM.from_pretrained(model, experts_implementation=experts_implementation, **kwargs)
            except (TypeError, ValueError):
                self.model = AutoModelForCausalLM.from_pretrained(model, **kwargs)
        self.model.to(device).eval()
        self.load_seconds = time.time() - t0
        self.eos_id = eos_token_id(self.tok)
        if self.eos_id is None:
            self.eos_id = self.tok.eos_token_id

    def generate(self, prompts: list[str]) -> list[Generation]:
        torch = self.torch
        results: list[Generation | None] = [None] * len(prompts)
        lengths = [len(self.tok.encode(p, add_special_tokens=False)) for p in prompts]
        limit = self.max_model_len - 1
        todo = []
        for i, n in enumerate(lengths):
            if n > limit:
                results[i] = Generation("", "skipped_too_long", n, 0)
            else:
                todo.append(i)
        todo.sort(key=lambda i: -lengths[i])  # similar lengths together, longest first
        try:
            from tqdm import tqdm
        except ImportError:  # pragma: no cover
            tqdm = lambda x, **k: x  # noqa: E731
        for start in tqdm(range(0, len(todo), self.batch_size), desc="hf generate"):
            batch = todo[start : start + self.batch_size]
            enc = self.tok([prompts[i] for i in batch], return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
            gen_kwargs = dict(max_new_tokens=self.max_tokens, pad_token_id=self.tok.pad_token_id, eos_token_id=self.eos_id,
                              use_cache=True)  # explicit: a checkpoint saved with use_cache=false must not generate without a KV cache
            if self.temperature > 0:
                gen_kwargs.update(do_sample=True, temperature=self.temperature)
            else:
                gen_kwargs.update(do_sample=False)
            with torch.no_grad():
                out = self.model.generate(**enc, **gen_kwargs)
            new = out[:, enc.input_ids.shape[1] :]
            for row, i in zip(new, batch):
                toks = row.tolist()
                finished = self.eos_id in toks
                if finished:
                    toks = toks[: toks.index(self.eos_id)]
                toks = [t for t in toks if t != self.tok.pad_token_id]
                text = _strip_eos(self.tok.decode(toks, skip_special_tokens=True))
                results[i] = Generation(text, "stop" if finished else "length", lengths[i], len(toks))
        return results  # type: ignore[return-value]


class DummyGenerator:
    """Maps each prompt through `fn` (default: echoes the end of the prompt). Tests only."""

    def __init__(self, fn: Callable[[str], str] | None = None):
        self.name = "dummy"
        self.fn = fn or (lambda p: "[dummy response] " + p[-120:])
        self.load_seconds = 0.0

    def generate(self, prompts: list[str]) -> list[Generation]:
        return [Generation(self.fn(p), "dummy", len(p.split()), 0) for p in prompts]


def make_generator(backend: str, model: str, tokenizer: str | None = None, **kwargs) -> Generator:
    if backend == "vllm":
        return VllmGenerator(model, tokenizer, **kwargs)
    if backend == "hf":
        kwargs.pop("gpu_memory_utilization", None)
        kwargs.pop("seed", None)
        return HfGenerator(model, tokenizer, **kwargs)
    if backend == "dummy":
        return DummyGenerator()
    raise ValueError(f"unknown generation backend {backend!r}")
