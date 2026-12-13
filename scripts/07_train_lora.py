#!/usr/bin/env python
"""Proposal step 4: train the LoRA baselines on the same data, loss and schedule as the routed expert.

    SecPO-LoRA      --rank 64   612.4M trainable parameters (SecPO's Llama-3.1-8B recipe)
    size-matched    --rank 11   105.3M trainable parameters (the routed expert has 100.7M)

LoRA (alpha 8, dropout 0.1) goes on the query and value projections of every attention layer and
on the gate, up and down projections of every expert; all original weights are frozen. The batches
and their grouping into optimizer steps are the ones 05_train_routed_expert.py uses. AdamW's state
is kept in CPU memory (secmoe/optim.py), which is what lets the rank-64 run fit on a 24 GB GPU.

    .venv/bin/python -u scripts/07_train_lora.py --name lora64 --rank 64 --eval-every 10
    .venv/bin/python -u scripts/07_train_lora.py --name lora11 --rank 11 --eval-every 10
"""
import argparse
import gc
import json
import math
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from secmoe.base import MODEL_ID, load_base_model, load_tokenizer  # noqa: E402
from secmoe.lora import add_lora, export_lora_checkpoint, lora_parameters, save_lora  # noqa: E402
from secmoe.optim import OffloadedAdamW  # noqa: E402
from secmoe.secpo import evaluate, pair_batches  # noqa: E402
from secmoe.train import (add_training_arguments, finish_training_arguments, load_train_val, next_token_logprobs,  # noqa: E402
                          train_secpo)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="results go to outputs/<name>/")
    ap.add_argument("--rank", type=int, required=True, help="64 = SecPO-LoRA, 11 = size-matched")
    ap.add_argument("--alpha", type=float, default=8.0)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--no-export", action="store_true", help="skip the merged checkpoint and its check")
    add_training_arguments(ap)
    args = finish_training_arguments(ap.parse_args())
    if args.objective != "secpo":
        raise SystemExit("the LoRA baselines train with the SecPO loss only (--objective opd is for 05_train_routed_expert.py)")

    torch.manual_seed(args.seed)
    out_dir = ROOT / "outputs" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "args.json").write_text(json.dumps(vars(args), indent=2))

    tok = load_tokenizer()
    pad = tok.pad_token_id
    train, val = load_train_val(args, tok)

    # ---------------------------------------------- model, LoRA, and the check that it starts as a no-op
    model = load_base_model()
    probe = random.Random(args.seed).sample(train, min(len(train), 6))
    probe_ids, probe_mask, _ = pair_batches(probe, pad, model.device)[0]
    original = next_token_logprobs(model, probe_ids, probe_mask)
    add_lora(model, args.rank, args.alpha, args.dropout, seed=args.seed)
    params = lora_parameters(model)
    n_new = sum(p.numel() for p in params)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"LoRA rank {args.rank} (alpha {args.alpha:g}, dropout {args.dropout:g}) on q, v and every expert's gate, up, down: "
          f"{n_new / 1e6:.1f}M trainable of {n_all / 1e9:.2f}B parameters ({100 * n_new / n_all:.2f}%)")
    start = next_token_logprobs(model, probe_ids, probe_mask)
    gap = (start - original).abs().max().item()
    del original, start
    torch.cuda.empty_cache()
    print(f"wiring check: with B = 0 the outputs differ from the original by at most {gap:.2e} nats "
          f"({'exactly equal' if gap == 0 else 'not bit-identical'})", flush=True)
    if gap > 1e-2:
        raise SystemExit("wiring check failed")
    val_original = evaluate(model, val, pad, args.beta)
    print(f"validation SecPO loss before training (the original model): {val_original['loss']:.3f}", flush=True)

    # ------------------------------------------------------------------------------ SecPO training
    optimizer = OffloadedAdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    named = [(name.rsplit(".", 1)[-1], p) for name, p in model.named_parameters() if p.requires_grad]

    def before_step():
        norm = {side: math.sqrt(sum(p.grad.pow(2).sum().item() for name, p in named
                                    if name.endswith(side) and p.grad is not None)) for side in ("A", "B")}
        return dict(grad_norm=norm), f"grad A {norm['A']:.2e} B {norm['B']:.2e}"

    result = train_secpo(model, train, val, pad, optimizer, params, args, out_dir, before_step=before_step)
    val_end = result["val_end"]
    save_lora(model, out_dir / "lora.safetensors",
              meta=dict(model=MODEL_ID, rank=args.rank, alpha=args.alpha, dropout=args.dropout, name=args.name))
    summary = dict(name=args.name, method="lora", rank=args.rank, alpha=args.alpha, dropout=args.dropout,
                   trainable_parameters=n_new, wiring_gap=gap, val_original=val_original, **result)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"validation SecPO loss: original {val_original['loss']:.3f} -> trained {val_end['loss']:.3f}; margin > 0 on "
          f"{val_end['margin_positive']:.1%} of pairs (original {val_original['margin_positive']:.1%})")
    print(f"saved {out_dir / 'lora.safetensors'}", flush=True)

    # --------------------------- merged checkpoint for evaluation, checked against the unmerged model
    if not args.no_export:
        merged_dir = export_lora_checkpoint(model, out_dir / "merged", tok)
        print(f"exported merged checkpoint to {merged_dir}", flush=True)
        del model, optimizer, params, named
        gc.collect()
        torch.cuda.empty_cache()
        val_merged = evaluate(load_base_model(model_id=str(merged_dir)), val, pad, args.beta)
        summary["val_merged"] = val_merged
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        print(f"merged checkpoint reloaded: validation SecPO loss {val_merged['loss']:.3f} "
              f"(unmerged {val_end['loss']:.3f}), margin > 0 on {val_merged['margin_positive']:.1%} of pairs")
    print("TRAINING_DONE", flush=True)


if __name__ == "__main__":
    main()
