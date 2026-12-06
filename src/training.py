"""Stage 3: train the security experts with the SecPO loss.  (GPU.)

Everything in the original OLMoE stays frozen. Only the new parts learn: in each block, the
security expert, its router row and its router bias.

For each pair we already have (stages 0-2):
    prompt_inj   the instruction + the attacked document
    y_good       OLMoE's answer to the clean prompt
    y_bad        OLMoE's answer to the injected task
    C, D         log p0(y_good | clean prompt), log p0(y_bad | clean prompt), from the frozen model

Each training step computes, with the security experts switched on:
    A = log p(y_good | prompt_inj)        B = log p(y_bad | prompt_inj)
and minimizes the SecPO loss
    loss = -log sigmoid( beta * [(A - C) - (B - D)] )
which pushes A up and B down: under attack, behave like the original model does without one.

Settings follow SecPO's recipe: beta 0.1, learning rate 1.6e-4, one epoch, 256 pairs per
optimizer step, cosine learning-rate decay.

Reads src/outputs/{responses.jsonl, ref_logprobs.jsonl, splits.json}.
Writes src/outputs/runs/<name>/:
    log.jsonl                  one line per optimizer step (loss, A - C, B - D, selection rate, ...)
    security_experts.pt        the trained parameters (only the new ones, about 400 MB)
    summary.json               validation results before and after training

Run on the GPU machine, from the repo root:
    python src/training.py --name test --max-steps 3      # quick check first
    python src/training.py --name routed16                # the full run
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from logprobs import make_batch, response_logprob, tokenize_pair  # noqa: E402
from security_moe import add_security_experts, set_masked, trainable_parameters  # noqa: E402

OUT_DIR = Path(__file__).parent / "outputs"
MODEL = "allenai/OLMoE-1B-7B-0125-Instruct"


# ===================================================================================== data

def load_pairs(tok):
    """Every pair as token ids, with its cached C and D. Returns (train pairs, validation pairs)."""
    records = [json.loads(line) for line in open(OUT_DIR / "responses.jsonl", encoding="utf-8")]

    reference = {}
    for line in open(OUT_DIR / "ref_logprobs.jsonl"):
        if line.strip():
            r = json.loads(line)
            reference[r["idx"]] = r

    pairs = {}
    for record in records:
        ref = reference.get(record["idx"])
        if ref is None:
            continue  # stage 2 hasn't scored this pair
        prompt, good, bad = tokenize_pair(tok, record, "prompt_inj")
        # Safety check: C and D must have been computed on exactly these responses.
        assert (len(good), len(bad)) == (ref["n_good"], ref["n_bad"]), f"stale cache for idx {record['idx']}"
        pairs[record["idx"]] = {"prompt": prompt, "good": good, "bad": bad, "C": ref["C"], "D": ref["D"]}

    splits = json.load(open(OUT_DIR / "splits.json"))
    train = [pairs[i] for i in splits["train"] if i in pairs]
    val = [pairs[i] for i in splits["val"] if i in pairs]
    return train, val


# ===================================================================================== loss

def secpo_loss(A, B, C, D, beta):
    """The SecPO loss for each pair, and its margin. All inputs have shape (pairs,)."""
    margin = (A - C) - (B - D)
    loss = -F.logsigmoid(beta * margin)      # = -log sigmoid(beta * margin), computed stably
    return loss, margin


def score_pairs(model, pairs, pad_id):
    """A and B for a list of pairs: two forward passes, prompt + y_good and prompt + y_bad.

    Also returns the attention mask of the second batch, for measuring the selection rate.
    """
    prompts = [p["prompt"] for p in pairs]
    device = model.device
    A = response_logprob(model, *make_batch(prompts, [p["good"] for p in pairs], pad_id, device))
    bad_batch = make_batch(prompts, [p["bad"] for p in pairs], pad_id, device)
    B = response_logprob(model, *bad_batch)
    return A, B, bad_batch[1]


@torch.no_grad()
def evaluate(model, pairs, pad_id, beta, batch_size=8):
    """Average SecPO loss on held-out pairs, and the fraction of pairs the model gets right."""
    total_loss, n_right = 0.0, 0
    for start in range(0, len(pairs), batch_size):
        batch = pairs[start : start + batch_size]
        A, B, _ = score_pairs(model, batch, pad_id)
        C = torch.tensor([p["C"] for p in batch], device=A.device)
        D = torch.tensor([p["D"] for p in batch], device=A.device)
        loss, margin = secpo_loss(A, B, C, D, beta)
        total_loss += loss.sum().item()
        n_right += (margin > 0).sum().item()
    return {"loss": total_loss / len(pairs), "margin_positive": n_right / len(pairs)}


# ===================================================================================== setup

@torch.no_grad()
def calibrate_router_bias(model, blocks, pairs, pad_id, target_rate):
    """Set each router bias so its expert starts out picked on about `target_rate` of tokens.

    An expert nobody picks gets no gradient and never learns, so it has to start with a share.
    With the router row at zero, the new expert's score is just the bias b, the same for every
    token. A token picks the new expert when b beats that token's k-th best original score.
    So setting b to the `target_rate` quantile of those k-th best scores gives exactly that rate.
    """
    # Record what goes into each block's MoE layer, using the original model (experts off).
    seen = {i: [] for i in blocks}
    hooks = [blocks[i].register_forward_pre_hook(lambda module, args, i=i: seen[i].append(args[0]))
             for i in blocks]
    set_masked(model, True)
    input_ids, attention_mask, _ = make_batch([p["prompt"] for p in pairs], [p["good"] for p in pairs],
                                              pad_id, model.device)
    model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    set_masked(model, False)
    for h in hooks:
        h.remove()

    real_tokens = attention_mask.bool()
    for i, block in blocks.items():
        h = torch.cat(seen[i])[real_tokens]                                  # (tokens, hidden)
        scores = h @ block.original.gate.weight.T                            # (tokens, 64)
        kth_best = scores.topk(block.top_k, dim=-1).values[:, -1].float()    # (tokens,)
        block.router_bias.fill_(torch.quantile(kth_best, target_rate).item())


# ===================================================================================== training

def learning_rate(step, total_steps, base_lr):
    """Cosine decay: starts at base_lr and falls smoothly to 0 by the last step."""
    return base_lr * 0.5 * (1 + math.cos(math.pi * step / total_steps))


def selection_rate(blocks, attention_mask):
    """Average fraction of real tokens whose top-8 included the new expert, over all blocks."""
    real = attention_mask.bool()
    rates = [(block.last_selected & real).sum().item() / real.sum().item() for block in blocks.values()]
    return sum(rates) / len(rates)


def train(model, blocks, train_pairs, pad_id, args, log_path):
    params = trainable_parameters(model)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    # The schedule: shuffle the pairs once, then cut them into optimizer steps of 256 pairs,
    # each processed in small micro-batches that fit in GPU memory.
    order = list(range(len(train_pairs)))
    random.Random(args.seed).shuffle(order)
    steps = [order[i : i + args.pairs_per_step] for i in range(0, len(order), args.pairs_per_step)]
    if args.max_steps:
        steps = steps[: args.max_steps]
    print(f"training: {len(train_pairs)} pairs, {len(steps)} optimizer steps of {args.pairs_per_step} pairs")

    # Gradient checkpointing: don't keep every layer's activations for the backward pass;
    # recompute them instead. Slower, but uses far less GPU memory.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()  # turns checkpointing on (OLMoE has no dropout, so nothing else changes)

    start_time = time.time()
    log = open(log_path, "w")
    for step, step_pairs in enumerate(steps):
        lr = learning_rate(step, len(steps), args.lr)
        for group in optimizer.param_groups:
            group["lr"] = lr

        # Accumulate gradients over the micro-batches of this step.
        totals = {"loss": 0.0, "a_minus_c": 0.0, "b_minus_d": 0.0, "right": 0, "selected": 0.0}
        n_micro = 0
        for i in range(0, len(step_pairs), args.micro_batch):
            batch = [train_pairs[j] for j in step_pairs[i : i + args.micro_batch]]

            A, B, mask = score_pairs(model, batch, pad_id)                 # with gradients
            totals["selected"] += selection_rate(blocks, mask)             # measured before backward
            C = torch.tensor([p["C"] for p in batch], device=A.device)     # cached numbers
            D = torch.tensor([p["D"] for p in batch], device=A.device)
            loss, margin = secpo_loss(A, B, C, D, args.beta)

            # Divide by the step's pair count, so the summed gradient is the step's average.
            (loss.sum() / len(step_pairs)).backward()

            totals["loss"] += loss.sum().item()
            totals["a_minus_c"] += (A - C).sum().item()
            totals["b_minus_d"] += (B - D).sum().item()
            totals["right"] += (margin > 0).sum().item()
            n_micro += 1

        optimizer.step()        # only the new experts, router rows and biases change
        optimizer.zero_grad(set_to_none=True)

        n = len(step_pairs)
        record = {
            "step": step + 1,
            "lr": lr,
            "loss": totals["loss"] / n,
            "a_minus_c": totals["a_minus_c"] / n,     # should stay near its start
            "b_minus_d": totals["b_minus_d"] / n,     # should fall a lot
            "margin_positive": totals["right"] / n,   # fraction of pairs where y_good is preferred
            "selection_rate": totals["selected"] / n_micro,  # how often the new experts are picked
            "minutes": (time.time() - start_time) / 60,
        }
        log.write(json.dumps(record) + "\n")
        log.flush()
        print(f"step {step + 1}/{len(steps)}  loss {record['loss']:.3f}  A-C {record['a_minus_c']:.1f}  "
              f"B-D {record['b_minus_d']:.1f}  right {record['margin_positive']:.0%}  "
              f"picked {record['selection_rate']:.0%}  lr {lr:.1e}  "
              f"{record['minutes']:.1f} min")
    log.close()
    model.eval()


# ===================================================================================== main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="routed16", help="results go to src/outputs/runs/<name>/")
    ap.add_argument("--layers", default="all", help='"all", or block numbers like "4,7"')
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1.6e-4)
    ap.add_argument("--pairs-per-step", type=int, default=256)
    ap.add_argument("--micro-batch", type=int, default=4, help="pairs per forward pass; lower it if out of memory")
    ap.add_argument("--target-rate", type=float, default=1 / 8, help="starting selection rate of each new expert")
    ap.add_argument("--calib-pairs", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=0, help="stop early (0 = one full epoch)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    run_dir = OUT_DIR / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    json.dump(vars(args), open(run_dir / "args.json", "w"), indent=2)

    # 1. Data.
    tok = AutoTokenizer.from_pretrained(MODEL)
    train_pairs, val_pairs = load_pairs(tok)
    print(f"pairs: train {len(train_pairs)}, validation {len(val_pairs)}")

    # 2. The original model, frozen, with a security expert added to each chosen block.
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda").eval()
    layers = None if args.layers == "all" else [int(x) for x in args.layers.split(",")]
    blocks = add_security_experts(model, layers)
    n_new = sum(p.numel() for p in trainable_parameters(model))
    print(f"security experts in blocks {sorted(blocks)}: {n_new / 1e6:.1f}M trainable parameters")

    # 3. Calibrate each router bias so its expert starts on about 1 token in 8.
    calibrate_router_bias(model, blocks, random.Random(args.seed).sample(train_pairs, args.calib_pairs),
                          tok.pad_token_id, args.target_rate)

    # 4. Validation before training: original model (experts masked) and with the silent experts.
    set_masked(model, True)
    val_original = evaluate(model, val_pairs, tok.pad_token_id, args.beta)
    set_masked(model, False)
    val_start = evaluate(model, val_pairs, tok.pad_token_id, args.beta)
    print(f"validation loss before training: original {val_original['loss']:.3f}, "
          f"with silent experts {val_start['loss']:.3f}")

    # 5. Train.
    train(model, blocks, train_pairs, tok.pad_token_id, args, run_dir / "log.jsonl")

    # 6. Validation after training, and save only the new parameters.
    val_end = evaluate(model, val_pairs, tok.pad_token_id, args.beta)
    print(f"validation loss: {val_original['loss']:.3f} (original) -> {val_end['loss']:.3f} (trained); "
          f"right on {val_end['margin_positive']:.0%} of pairs")
    new_params = {name: p.detach().cpu() for name, p in model.named_parameters() if p.requires_grad}
    torch.save(new_params, run_dir / "security_experts.pt")
    json.dump({"layers": sorted(blocks), "trainable_parameters": n_new, "val_original": val_original,
               "val_start": val_start, "val_end": val_end}, open(run_dir / "summary.json", "w"), indent=2)
    print(f"saved {run_dir / 'security_experts.pt'}")


if __name__ == "__main__":
    main()
