#!/usr/bin/env python
"""Proposal steps 2 and 3: add a routed security expert to frozen OLMoE and train it with the SecPO loss.

  1. load the original model and record its next-token distributions on a small probe batch
  2. add a 65th expert and router row to the chosen blocks; everything else is frozen
  3. wiring check: with the new experts masked, the outputs equal the recorded ones exactly
  4. calibrate each new router row for a selection rate of about 1 token in 8, then measure the
     drift the still-silent experts cause (they output zero but take softmax mass and top-8 slots)
  5. train the new experts and router rows with the SecPO loss
  6. evaluate on the validation split and save the new parameters

Defaults follow SecPO's Llama-3.1-8B recipe: beta 0.1, learning rate 1.6e-4, one epoch, 256 pairs
per optimizer step, cosine schedule, no warmup, no gradient clipping.

    .venv/bin/python -u scripts/05_train_routed_expert.py --name pilot --max-micro-steps 200 --val-pairs 128
    .venv/bin/python -u scripts/05_train_routed_expert.py --name routed16
    .venv/bin/python -u scripts/05_train_routed_expert.py --name routed_k4 --layers 3,7,11,15 --export

With --export and experts in only some blocks, the other blocks get an inert expert before the
checkpoint is written (a standard checkpoint has the same number of experts in every block), and the
script checks that this leaves the model's outputs as they were.
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from secmoe.base import MODEL_ID, load_base_model, load_tokenizer  # noqa: E402
from secmoe.routed_expert import (add_inert_experts, add_security_experts, calibrate_router_rows,  # noqa: E402
                                  check_inert_experts, export_olmoe_checkpoint, masked_experts, save_security_experts,
                                  trainable_parameters)
from secmoe.secpo import evaluate, pair_batches, pair_lengths, token_budget_batches  # noqa: E402
from secmoe.train import add_training_arguments, load_train_val, next_token_logprobs, train_secpo  # noqa: E402


class SelectionMeter:
    """Per block: the share of tokens whose top-8 included the new expert (for prompt and response
    tokens) and the routing weight the new expert got on the tokens that selected it."""

    def __init__(self, blocks):
        self.blocks = blocks
        self.reset()

    def reset(self):
        self.selected = {i: [0, 0] for i in self.blocks}
        self.weight = {i: 0.0 for i in self.blocks}
        self.total = [0, 0]

    def add(self, attention_mask, target_mask):
        real = attention_mask.bool()
        prompt = real & ~target_mask
        self.total[0] += prompt.sum().item()
        self.total[1] += target_mask.sum().item()
        for i, block in self.blocks.items():
            self.selected[i][0] += (block.last_selected & prompt).sum().item()
            self.selected[i][1] += (block.last_selected & target_mask).sum().item()
            self.weight[i] += block.last_weight[real].sum().item()  # 0 on tokens that did not select it

    def rates(self) -> dict:
        n_prompt, n_response = max(1, self.total[0]), max(1, self.total[1])
        return {"all": [(s[0] + s[1]) / (n_prompt + n_response) for s in self.selected.values()],
                "prompt": [s[0] / n_prompt for s in self.selected.values()],
                "response": [s[1] / n_response for s in self.selected.values()],
                "weight_when_selected": [self.weight[i] / max(1, s[0] + s[1]) for i, s in self.selected.items()]}


def fmt(values) -> str:
    return " ".join(f"{v:.3f}" for v in values)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="routed16", help="results go to outputs/<name>/")
    ap.add_argument("--layers", default="all", help='"all" or a comma-separated list of block indices')
    ap.add_argument("--target-rate", type=float, default=None, help="initial selection rate; default top_k / num_experts = 1/8")
    ap.add_argument("--calib-pairs", type=int, default=64)
    ap.add_argument("--export", action="store_true", help="also write a merged 65-expert checkpoint (13.8 GB)")
    add_training_arguments(ap)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    out_dir = ROOT / "outputs" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "args.json").write_text(json.dumps(vars(args), indent=2))

    # ------------------------------------------------------------------------------------- data
    tok = load_tokenizer()
    pad = tok.pad_token_id
    train, val = load_train_val(args, tok)

    # ------------------------------------------------------- steps 1-3: model, experts, wiring check
    model = load_base_model()
    device = model.device
    layers = None if args.layers == "all" else [int(x) for x in args.layers.split(",")]
    sample = rng.sample(train, min(len(train), args.calib_pairs + 6))
    probe, calib = sample[:6], sample[6:]
    probe_ids, probe_mask, _ = pair_batches(probe, pad, device)[0]  # the chosen sequences of six pairs
    calib_batches = [half[:2] for batch in token_budget_batches([pair_lengths(p) for p in calib], 16000, shuffle=False)
                     for half in pair_batches([calib[i] for i in batch], pad, device)]

    original = next_token_logprobs(model, probe_ids, probe_mask)
    blocks = add_security_experts(model, layers, seed=args.seed)
    n_new = sum(p.numel() for p in trainable_parameters(model))
    n_all = sum(p.numel() for p in model.parameters())
    print(f"security experts in blocks {sorted(blocks)}: {n_new / 1e6:.1f}M trainable of {n_all / 1e9:.2f}B "
          f"parameters ({100 * n_new / n_all:.2f}%)")
    with masked_experts(model):
        exact = torch.equal(next_token_logprobs(model, probe_ids, probe_mask), original)
    print(f"wiring check: masked experts reproduce the original outputs exactly: {exact}", flush=True)
    if not exact:
        raise SystemExit("wiring check failed")

    # ---------------------------------------------- step 4: router rows, selection rates, drift
    t0 = time.time()
    info = calibrate_router_rows(model, calib_batches, target_rate=args.target_rate)
    silent = next_token_logprobs(model, probe_ids, probe_mask)
    fresh = [b.last_selected[probe_mask.bool()].float().mean().item() for b in blocks.values()]
    drift = dict(kl=(original.exp() * (original - silent)).sum(dim=-1).mean().item(),
                 top1_agreement=(original.argmax(dim=-1) == silent.argmax(dim=-1)).float().mean().item())
    del original, silent
    torch.cuda.empty_cache()
    n_calib = sum(mask.sum().item() for _, mask in calib_batches)
    print(f"router rows calibrated on {n_calib} tokens in {time.time() - t0:.0f}s")
    print(f"  selection rate per block, calibration tokens: {fmt(v['rate'] for v in info.values())}")
    print(f"  selection rate per block, fresh tokens:       {fmt(fresh)}")
    print(f"  offset per block (logit units):               {fmt(v['offset'] for v in info.values())}")
    print(f"  bias-direction error per block (0 = a true bias): {fmt(v['bias_rmse'] for v in info.values())}")
    print(f"drift of the silent experts on the probe batch: KL(original || with experts) = {drift['kl']:.4f} nats, "
          f"same top-1 token on {drift['top1_agreement']:.1%} of positions", flush=True)
    with masked_experts(model):
        val_original = evaluate(model, val, pad, args.beta)
    val_start = evaluate(model, val, pad, args.beta)
    print(f"validation SecPO loss before training: original model {val_original['loss']:.3f}, "
          f"with silent experts {val_start['loss']:.3f}", flush=True)
    (out_dir / "init.json").write_text(json.dumps(dict(
        calibration=info, fresh_selection=fresh, drift=drift, val_original=val_original, val_start=val_start), indent=2))

    # ------------------------------------------------------------------- step 5: SecPO training
    params = trainable_parameters(model)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    meter = SelectionMeter(blocks)

    def before_step():
        grad_norm = {name: math.sqrt(sum(getattr(b, name).grad.pow(2).sum().item()
                                         for b in blocks.values() if getattr(b, name).grad is not None))
                     for name in ("router_row", "gate_up", "down")}
        rates = meter.rates()
        meter.reset()
        mean = lambda values: sum(values) / len(values)  # noqa: E731
        text = (f"selected {mean(rates['all']):.3f} [{min(rates['all']):.3f}, {max(rates['all']):.3f}] "
                f"prompt {mean(rates['prompt']):.3f} response {mean(rates['response']):.3f} weight "
                f"{mean(rates['weight_when_selected']):.3f} | grad row {grad_norm['router_row']:.2e} "
                f"gate_up {grad_norm['gate_up']:.2e} down {grad_norm['down']:.2e}")
        return dict(grad_norm=grad_norm, selection=rates), text

    result = train_secpo(model, train, val, pad, optimizer, params, args, out_dir,
                         after_forward=meter.add, before_step=before_step)

    # ------------------------------------------------------------------ step 6: evaluate and save
    val_end = result["val_end"]
    save_security_experts(model, out_dir / "security_expert.safetensors",
                          meta=dict(model=MODEL_ID, layers=sorted(blocks), name=args.name))
    summary = dict(name=args.name, method="routed_expert", layers=sorted(blocks), trainable_parameters=n_new,
                   val_original=val_original, val_start=val_start, **result)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"validation SecPO loss: original {val_original['loss']:.3f} -> silent experts {val_start['loss']:.3f} "
          f"-> trained {val_end['loss']:.3f}; margin > 0 on {val_end['margin_positive']:.1%} of pairs "
          f"(original {val_original['margin_positive']:.1%})")
    print(f"saved {out_dir / 'security_expert.safetensors'}")
    if args.export:
        if len(blocks) < len(model.model.layers):
            # A standard checkpoint has an expert in every block: the other blocks get one that no token uses.
            model.eval()
            torch.cuda.empty_cache()
            inert = add_inert_experts(model, calib_batches)
            check = check_inert_experts(model, probe_ids, probe_mask)
            ok = (check["selected"] == 0 and check["largest_probability"] < 1e-9 and check["top1_agreement"] >= 0.999
                  and check["kl"] < 1e-4)
            print(f"inert experts in blocks {sorted(inert)}: selected on {check['selected']} of {check['positions']} probe "
                  f"positions, largest probability {check['largest_probability']:.1e}, largest change of a next-token "
                  f"probability {check['max_probability_difference']:.1e}, KL {check['kl']:.1e}, same top token on "
                  f"{check['top1_agreement']:.2%}: {'ok' if ok else 'FAILED'}", flush=True)
            summary["inert"] = dict(layers=sorted(inert), rows=inert, check=check, ok=ok)
            (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
            if not ok:
                raise SystemExit("the inert experts change the model: no checkpoint was exported")
        print(f"exported merged checkpoint to {export_olmoe_checkpoint(model, out_dir / 'merged', tok)}")
    print("TRAINING_DONE", flush=True)


if __name__ == "__main__":
    main()
