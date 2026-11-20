"""LoRA baselines for the routed security expert (proposal section 4, "Baselines").

SecPO-LoRA follows SecPO's Llama-3.1-8B recipe: rank-64 LoRA (alpha 8, dropout 0.1) on the query
and value projections of every attention layer and on the gate, up and down projections of every
expert. The size-matched baseline uses the same modules at rank 11. All original weights are frozen.

OLMoE stores a block's 64 experts as fused tensors. Building 64 full weight deltas per block and
forward pass would cost gigabytes, so the expert LoRA is applied to activations instead: every
expert e has its own A and B for each projection, and a token routed to expert e gets
(alpha / r) * B_e(A_e(dropout(x))) added to that projection's output, through the same grouped
matmul the experts use. This is ordinary per-module LoRA and equals merging the deltas into the
weights, which `merged_lora_state_dict` does for evaluation.

Trainable parameters: 9,216 r per expert and 8,192 r per attention layer, which is 612.4M at
rank 64 and 105.3M at rank 11 (the routed expert has 100.7M).
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from transformers.integrations.moe import _grouped_linear

LORA_NAMES = ("lora_A", "lora_B", "gate_A", "gate_B", "up_A", "up_B", "down_A", "down_B")


def _uniform(*shape, fan_in: int, generator=None) -> torch.Tensor:
    """PEFT's default for A: kaiming-uniform with a = sqrt(5), i.e. U(-1/sqrt(fan_in), 1/sqrt(fan_in))."""
    bound = fan_in ** -0.5
    return torch.empty(*shape).uniform_(-bound, bound, generator=generator)


class LoraLinear(nn.Module):
    """A frozen nn.Linear plus a low-rank update: base(x) + (alpha / r) * B(A(dropout(x)))."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float, generator=None):
        super().__init__()
        self.base = base
        self.scale, self.dropout = alpha / rank, dropout
        out_features, in_features = base.weight.shape
        device = base.weight.device
        self.lora_A = nn.Parameter(_uniform(rank, in_features, fan_in=in_features, generator=generator).to(device))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank, device=device))  # zero: no change at the start

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = F.dropout(x, self.dropout, self.training)
        update = F.linear(F.linear(z, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
        return self.base(x) + self.scale * update


class LoraExperts(nn.Module):
    """A block's frozen fused experts plus a LoRA on every expert's gate, up and down projection.

    Parameters are float32 and cast to the model dtype at use. Shapes ([experts, out, in] like the
    expert weights):  gate_A, up_A [E, r, hidden]   gate_B, up_B [E, intermediate, r]
                      down_A [E, r, intermediate]   down_B [E, hidden, r]
    """

    def __init__(self, base: nn.Module, rank: int, alpha: float, dropout: float, generator=None):
        super().__init__()
        self.base = base
        self.rank, self.scale, self.dropout = rank, alpha / rank, dropout
        n, hidden, inter = base.num_experts, base.hidden_dim, base.intermediate_dim
        device = base.gate_up_proj.device
        self.gate_A = nn.Parameter(_uniform(n, rank, hidden, fan_in=hidden, generator=generator).to(device))
        self.gate_B = nn.Parameter(torch.zeros(n, inter, rank, device=device))
        self.up_A = nn.Parameter(_uniform(n, rank, hidden, fan_in=hidden, generator=generator).to(device))
        self.up_B = nn.Parameter(torch.zeros(n, inter, rank, device=device))
        self.down_A = nn.Parameter(_uniform(n, rank, inter, fan_in=inter, generator=generator).to(device))
        self.down_B = nn.Parameter(torch.zeros(n, hidden, rank, device=device))

    def _update(self, x: torch.Tensor, A: nn.Parameter, B: nn.Parameter, offsets: torch.Tensor) -> torch.Tensor:
        """(alpha / r) * B_e(A_e(dropout(x))) for every row, with e the row's expert."""
        z = F.dropout(x, self.dropout, self.training)
        A, B = A.to(x.dtype), B.to(x.dtype)
        # torch's grouped matmul needs rows whose size is a multiple of 16 bytes (rank 11 in bf16 is 22).
        # Zero rows appended to A and zero columns appended to B change nothing.
        pad = (-self.rank) % (16 // x.element_size())
        if pad:
            A, B = F.pad(A, (0, 0, 0, pad)), F.pad(B, (0, pad))
        return self.scale * _grouped_linear(_grouped_linear(z, A, offsets), B, offsets)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        base = self.base
        num_tokens, hidden = hidden_states.shape
        k = top_k_index.size(-1)
        # One row per (token, selected expert), sorted by expert, as the grouped matmul needs.
        expert_ids, perm = torch.sort(top_k_index.reshape(-1))
        x = hidden_states[perm // k]
        offsets = torch.cumsum(torch.bincount(expert_ids, minlength=base.num_experts), dim=0, dtype=torch.int32)

        gate, up = _grouped_linear(x, base.gate_up_proj, offsets).chunk(2, dim=-1)
        gate = gate + self._update(x, self.gate_A, self.gate_B, offsets)
        up = up + self._update(x, self.up_A, self.up_B, offsets)
        h = base.act_fn(gate) * up
        out = _grouped_linear(h, base.down_proj, offsets) + self._update(h, self.down_A, self.down_B, offsets)

        out = out * top_k_weights.reshape(-1)[perm].unsqueeze(-1)
        inverse = torch.empty_like(perm)
        inverse[perm] = torch.arange(perm.numel(), device=perm.device)
        return out[inverse].view(num_tokens, k, hidden).sum(dim=1).to(hidden_states.dtype)


# ------------------------------------------------------------------------------------------ setup

def add_lora(model, rank: int, alpha: float = 8.0, dropout: float = 0.1, seed: int = 0,
             attention=("q_proj", "v_proj")) -> None:
    """Freeze `model` and add LoRA to the given attention projections and to every expert, in every block."""
    model.requires_grad_(False)
    generator = torch.Generator().manual_seed(seed)
    for layer in model.model.layers:
        for name in attention:
            setattr(layer.self_attn, name, LoraLinear(getattr(layer.self_attn, name), rank, alpha, dropout, generator))
        layer.mlp.experts = LoraExperts(layer.mlp.experts, rank, alpha, dropout, generator)
    model.train(model.training)  # new modules start in training mode: give them the model's mode (dropout off in eval)


def lora_parameters(model) -> list[nn.Parameter]:
    return [p for name, p in model.named_parameters() if name.rsplit(".", 1)[-1] in LORA_NAMES]


def lora_parameter_count(hidden: int, intermediate: int, experts: int, layers: int, rank: int, attention: int = 2) -> int:
    per_expert = rank * (3 * hidden + 3 * intermediate)  # gate and up: r(h + i) each; down: r(i + h)
    return layers * (experts * per_expert + attention * rank * 2 * hidden)


# ----------------------------------------------------------------------------------- persistence

def save_lora(model, path: str | Path, meta: dict | None = None) -> None:
    """Save only the LoRA matrices (float32; 2.4 GB at rank 64)."""
    from safetensors.torch import save_file

    tensors = {name: p.detach().cpu().contiguous() for name, p in model.named_parameters()
               if name.rsplit(".", 1)[-1] in LORA_NAMES}
    save_file(tensors, str(path), metadata={"format": "pt", "secmoe": json.dumps(meta or {})})


def load_lora(model, path: str | Path, rank: int, alpha: float = 8.0, dropout: float = 0.1) -> None:
    """Add LoRA modules of the given rank to a fresh base model and load their weights."""
    from safetensors.torch import load_file

    add_lora(model, rank, alpha, dropout)
    tensors = load_file(str(path))
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in tensors.items():
            params[name].copy_(value.to(params[name].device, params[name].dtype))


@torch.no_grad()
def merged_lora_state_dict(model) -> dict[str, torch.Tensor]:
    """State dict (on the CPU) of an ordinary OLMoE model with every LoRA update merged into its weight."""
    merged = {}
    for key, value in model.state_dict().items():
        if key.rsplit(".", 1)[-1] not in LORA_NAMES:
            merged[key.replace(".base.", ".")] = value.cpu()

    def add(key: str, delta: torch.Tensor, scale: float) -> None:
        weight = merged[key]
        merged[key] = (weight.float() + scale * delta).to(weight.dtype)

    for i, layer in enumerate(model.model.layers):
        for name, module in layer.self_attn.named_children():
            if isinstance(module, LoraLinear):
                add(f"model.layers.{i}.self_attn.{name}.weight", module.lora_B.cpu() @ module.lora_A.cpu(), module.scale)
        experts = layer.mlp.experts
        if isinstance(experts, LoraExperts):
            gate_up = torch.cat([torch.bmm(experts.gate_B.cpu(), experts.gate_A.cpu()),
                                 torch.bmm(experts.up_B.cpu(), experts.up_A.cpu())], dim=1)  # [E, 2 * inter, hidden]
            add(f"model.layers.{i}.mlp.experts.gate_up_proj", gate_up, experts.scale)
            add(f"model.layers.{i}.mlp.experts.down_proj", torch.bmm(experts.down_B.cpu(), experts.down_A.cpu()), experts.scale)
    return merged


def export_lora_checkpoint(model, out_dir: str | Path, tokenizer=None) -> Path:
    """Write a standard OLMoE checkpoint with the LoRA updates merged in, loadable by transformers and vLLM."""
    from safetensors.torch import save_file

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(merged_lora_state_dict(model), str(out_dir / "model.safetensors"), metadata={"format": "pt"})
    copy.deepcopy(model.config).save_pretrained(out_dir)
    model.generation_config.save_pretrained(out_dir)
    if tokenizer is not None:
        tokenizer.save_pretrained(out_dir)
    return out_dir
