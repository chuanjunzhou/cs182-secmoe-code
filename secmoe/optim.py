"""AdamW with its moment estimates kept in CPU memory.

The rank-64 LoRA baseline has 612M trainable parameters. Their float32 AdamW state alone is 4.9 GB,
which does not fit on a 24 GB GPU next to the model, the parameters and their gradients. An
optimizer step happens only once per 256 pairs (71 times per epoch), so the state can live on the
CPU and visit the GPU one tensor at a time. The update is torch.optim.AdamW's, unchanged.
"""
from __future__ import annotations

import math

import torch


class OffloadedAdamW:
    def __init__(self, params, lr: float = 1e-3, betas=(0.9, 0.999), eps: float = 1e-8, weight_decay: float = 0.0):
        self.params = list(params)
        self.param_groups = [dict(lr=lr)]  # the handle torch optimizers offer to schedules
        self.betas, self.eps, self.weight_decay = betas, eps, weight_decay
        self.exp_avg = [torch.zeros(p.shape, dtype=p.dtype) for p in self.params]  # on the CPU
        self.exp_avg_sq = [torch.zeros(p.shape, dtype=p.dtype) for p in self.params]
        self.steps = [0] * len(self.params)

    @torch.no_grad()
    def step(self) -> None:
        lr = self.param_groups[0]["lr"]
        beta1, beta2 = self.betas
        for k, p in enumerate(self.params):
            if p.grad is None:
                continue
            self.steps[k] += 1
            if self.weight_decay:
                p.mul_(1 - lr * self.weight_decay)
            m, v = self.exp_avg[k].to(p.device), self.exp_avg_sq[k].to(p.device)
            m.lerp_(p.grad, 1 - beta1)
            v.mul_(beta2).addcmul_(p.grad, p.grad, value=1 - beta2)
            bias1, bias2 = 1 - beta1 ** self.steps[k], 1 - beta2 ** self.steps[k]
            denom = (v.sqrt() / math.sqrt(bias2)).add_(self.eps)
            p.addcdiv_(m, denom, value=-lr / bias1)
            self.exp_avg[k].copy_(m)
            self.exp_avg_sq[k].copy_(v)

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()
