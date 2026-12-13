"""The SecPO training loop shared by the routed expert and the LoRA baselines.

Every method is trained on the same pairs, in the same batches and with the same schedule: the
micro-batches and their grouping into optimizer steps depend only on the data, --batch-tokens,
--pairs-per-update and --seed. Defaults follow SecPO's Llama-3.1-8B recipe: beta 0.1, learning
rate 1.6e-4, one epoch, 256 pairs per optimizer step, cosine schedule, no warmup, no clipping.

--objective opd trains with SecOPD instead (secmoe/opd.py holds that loop): the same prompts, no response
labels. Its defaults follow the SecOPD release: 150 steps of 64 sampled responses, Adam at a constant 1e-4
with betas 0.9 and 0.95.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch

from secmoe.secpo import (attach_reference, batch_cost, evaluate, load_pairs, pair_batches, pair_lengths,
                          response_logprobs, secpo_loss, token_budget_batches)

ROOT = Path(__file__).resolve().parents[1]


def add_training_arguments(ap) -> None:
    ap.add_argument("--data", default=str(ROOT / "data" / "secpo_olmoe_responses.jsonl"))
    ap.add_argument("--splits", default=str(ROOT / "data" / "splits.json"))
    ap.add_argument("--ref", default=str(ROOT / "data" / "ref_logprobs.jsonl"))
    ap.add_argument("--objective", choices=["secpo", "opd"], default="secpo",
                    help="secpo: the preference loss on the stored response pairs. opd: SecOPD, on-policy distillation "
                         "of the original model on the clean prompt (secmoe/opd.py)")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=None, help="default 1.6e-4 (secpo), 1e-4 (opd)")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--pairs-per-update", type=int, default=256)
    ap.add_argument("--schedule", choices=["cosine", "linear", "constant"], default=None, help="default cosine (secpo), constant (opd)")
    ap.add_argument("--adam-beta2", type=float, default=None, help="default 0.999 (secpo), 0.95 (opd)")
    ap.add_argument("--warmup-ratio", type=float, default=0.0)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--max-grad-norm", type=float, default=0.0, help="0 disables clipping")
    ap.add_argument("--batch-tokens", type=int, default=6000, help="padded tokens per micro-batch (both sequences of its pairs)")
    ap.add_argument("--micro-split", type=int, default=1,
                    help="run each micro-batch in this many pieces: less GPU memory, same pairs per optimizer step")
    ap.add_argument("--no-grad-checkpointing", action="store_true")
    ap.add_argument("--drop-truncated", action="store_true", help="skip pairs whose responses hit the generation cap")
    ap.add_argument("--max-train-pairs", type=int, default=0)
    ap.add_argument("--val-pairs", type=int, default=0, help="0 = the whole validation split")
    ap.add_argument("--eval-every", type=int, default=0, help="validate every N optimizer steps (always at the end)")
    ap.add_argument("--max-updates", type=int, default=0)
    ap.add_argument("--max-micro-steps", type=int, default=0, help="stop after N micro-batches (pilot runs)")
    ap.add_argument("--seed", type=int, default=0)
    opd = ap.add_argument_group("SecOPD (--objective opd)")
    opd.add_argument("--rollouts-per-update", type=int, default=64, help="sampled responses per optimizer step")
    opd.add_argument("--opd-updates", type=int, default=150, help="optimizer steps")
    opd.add_argument("--max-new-tokens", type=int, default=384, help="cap on a sampled response")
    opd.add_argument("--temperature", type=float, default=1.0, help="sampling temperature of the responses")
    opd.add_argument("--gen-batch-tokens", type=int, default=48000,
                     help="rows x (longest prompt + cap) per sampling batch: 131 KB of cache per token. A batch takes as long as "
                          "its number of steps whatever its rows, so the default lets a step's 64 responses go in one batch")
    opd.add_argument("--opd-val-prompts", type=int, default=128, help="validation prompts the KL is measured on with fresh samples")
    opd.add_argument("--eval-pairs", type=int, default=None,
                     help="validation pairs of the SecPO loss at --eval-every; default 256 (the end of the run uses them all)")


def finish_training_arguments(args):
    """Fill in the defaults that depend on --objective. Call it right after parse_args()."""
    opd = args.objective == "opd"
    if args.lr is None:
        args.lr = 1e-4 if opd else 1.6e-4
    if args.schedule is None:
        args.schedule = "constant" if opd else "cosine"
    if args.adam_beta2 is None:
        args.adam_beta2 = 0.95 if opd else 0.999
    if args.eval_pairs is None:
        args.eval_pairs = 256
    return args


def load_train_val(args, tok):
    with open(args.splits) as f:
        splits = json.load(f)

    def split(name):
        pairs = load_pairs(args.data, tok, idxs=splits[name], drop_truncated=args.drop_truncated)
        return attach_reference(pairs, args.ref)

    train, val = split("train"), split("val")
    if args.max_train_pairs:
        train = train[:args.max_train_pairs]
    if args.val_pairs:
        val = val[:args.val_pairs]
    print(f"pairs with cached references: train {len(train)}, validation {len(val)}", flush=True)
    if not train or not val:
        raise SystemExit("no pairs: run 02_generate_responses.py and 04_cache_reference.py first")
    return train, val


def lr_at(update: int, total: int, base: float, schedule: str, warmup: int) -> float:
    if update < warmup:
        return base * (update + 1) / warmup
    progress = (update - warmup) / max(1, total - warmup)
    if schedule == "constant":
        return base
    if schedule == "linear":
        return base * (1 - progress)
    return base * 0.5 * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def next_token_logprobs(model, input_ids, attention_mask):
    """Float32 log-probabilities over the vocabulary at every real position, [positions, vocab]."""
    hidden = model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
    return model.lm_head(hidden[attention_mask.bool()]).float().log_softmax(dim=-1)


def build_updates(lengths, args) -> list[list[list[int]]]:
    """The schedule: a list of optimizer steps, each a list of micro-batches, each a list of pair indices."""
    updates = []
    for epoch in range(args.epochs):
        group, n_group = [], 0
        for batch in token_budget_batches(lengths, args.batch_tokens, shuffle=True, seed=args.seed + epoch):
            group.append(batch)
            n_group += len(batch)
            if n_group >= args.pairs_per_update:
                updates.append(group)
                group, n_group = [], 0
        if group:
            updates.append(group)
    return updates[:args.max_updates] if args.max_updates else updates


def train_secpo(model, train, val, pad, optimizer, params, args, out_dir: Path, after_forward=None, before_step=None) -> dict:
    """Train `params` with the SecPO loss and return the timing, memory and validation summary.

    after_forward(attention_mask, target_mask) is called after each forward pass (routing meters).
    before_step() is called before each optimizer step and returns (dict for log.jsonl, text for the
    printed line).
    """
    device = model.device
    lengths = [pair_lengths(p) for p in train]
    updates = build_updates(lengths, args)
    n_micro = sum(len(group) for group in updates)
    planned_tokens = sum(batch_cost(b, lengths) for group in updates for b in group)
    warmup = int(round(args.warmup_ratio * len(updates)))
    print(f"schedule: {len(updates)} optimizer steps, {n_micro} micro-batches, {planned_tokens / 1e6:.1f}M padded tokens", flush=True)

    if not args.no_grad_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()  # turns checkpointing (and any LoRA dropout) on; the base model has no dropout
    on_gpu = torch.cuda.is_available()
    if on_gpu:
        torch.cuda.reset_peak_memory_stats()
    peak_gib = lambda: torch.cuda.max_memory_allocated() / 2**30 if on_gpu else 0.0  # noqa: E731
    log = (out_dir / "log.jsonl").open("w")
    t_train, micro_done, padded_done, stop = time.time(), 0, 0, False
    for u, group in enumerate(updates):
        lr = lr_at(u, len(updates), args.lr, args.schedule, warmup)
        for g in optimizer.param_groups:
            g["lr"] = lr
        n_pairs = sum(len(batch) for batch in group)
        seen = dict(loss=0.0, positive=0.0, a_minus_c=0.0, b_minus_d=0.0, pairs=0)
        for batch in group:
            for part in (batch[i::args.micro_split] for i in range(args.micro_split)):
                if not part:
                    continue
                chunk = [train[i] for i in part]
                chosen, rejected = pair_batches(chunk, pad, device)  # [x_inj + y_w] and [x_inj + y_l], padded separately
                A = response_logprobs(model, *chosen)  # log pi_theta(y_w | x_inj)
                if after_forward:
                    after_forward(chosen[1], chosen[2])
                B = response_logprobs(model, *rejected)  # log pi_theta(y_l | x_inj)
                if after_forward:
                    after_forward(rejected[1], rejected[2])
                C = torch.tensor([p.C for p in chunk], dtype=A.dtype, device=device)
                D = torch.tensor([p.D for p in chunk], dtype=A.dtype, device=device)
                loss, margin = secpo_loss(A, B, C, D, args.beta)
                (loss.sum() / n_pairs).backward()  # gradients accumulate over the micro-batches of this step
                seen["loss"] += loss.sum().item()
                seen["positive"] += (margin > 0).sum().item()
                seen["a_minus_c"] += (A - C).sum().item()
                seen["b_minus_d"] += (B - D).sum().item()
                seen["pairs"] += len(chunk)
                padded_done += chosen[0].numel() + rejected[0].numel()
            micro_done += 1
            if args.max_micro_steps and micro_done >= args.max_micro_steps:
                stop = True
                break
        extra, extra_text = before_step() if before_step else ({}, "")
        if args.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        elapsed = time.time() - t_train
        record = dict(update=u + 1, lr=lr, pairs=seen["pairs"], loss=seen["loss"] / seen["pairs"],
                      margin_positive=seen["positive"] / seen["pairs"], a_minus_c=seen["a_minus_c"] / seen["pairs"],
                      b_minus_d=seen["b_minus_d"] / seen["pairs"], micro_batches=micro_done,
                      padded_tokens_per_s=padded_done / elapsed, elapsed_min=elapsed / 60,
                      gpu_peak_gib=peak_gib(), **extra)
        if args.eval_every and (u + 1) % args.eval_every == 0:
            record["val"] = evaluate(model, val, pad, args.beta)
        log.write(json.dumps(record) + "\n")
        log.flush()
        print(f"step {u + 1}/{len(updates)} lr {lr:.2e} loss {record['loss']:.3f} margin>0 {record['margin_positive']:.2f} "
              f"A-C {record['a_minus_c']:.1f} B-D {record['b_minus_d']:.1f} | {extra_text} | "
              f"{record['padded_tokens_per_s']:.0f} tok/s {record['elapsed_min']:.1f} min peak {record['gpu_peak_gib']:.1f} GiB"
              + (f" | val loss {record['val']['loss']:.3f}" if "val" in record else ""), flush=True)
        if stop:
            break
    log.close()

    train_seconds = time.time() - t_train
    speed = padded_done / train_seconds
    epoch_tokens = sum(batch_cost(b, lengths) for b in token_budget_batches(lengths, args.batch_tokens, shuffle=True, seed=args.seed))
    result = dict(optimizer_steps=u + 1, micro_batches=micro_done, train_minutes=train_seconds / 60,
                  padded_tokens_per_s=speed, projected_epoch_minutes=epoch_tokens / speed / 60,
                  gpu_peak_allocated_gib=peak_gib(),
                  gpu_peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30 if on_gpu else 0.0,
                  val_end=evaluate(model, val, pad, args.beta))
    print(f"speed {speed:.0f} padded tokens/s; one epoch is {epoch_tokens / 1e6:.1f}M padded tokens, about "
          f"{result['projected_epoch_minutes']:.0f} min; peak GPU memory {result['gpu_peak_allocated_gib']:.1f} GiB "
          f"allocated, {result['gpu_peak_reserved_gib']:.1f} GiB reserved", flush=True)
    return result
