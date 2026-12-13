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

Two variants train more of the model, for comparison with the run above (docs/training.md, "Unfreezing more"):

    .venv/bin/python -u scripts/05_train_routed_expert.py --name routed16_router --unfreeze-router --export
    .venv/bin/python -u scripts/05_train_routed_expert.py --name oldexpert16 --retrain-old-expert --export

--unfreeze-router also trains the 64 original router rows of every chosen block, as a delta added to the frozen
rows. --retrain-old-expert adds no expert: in every chosen block it retrains the existing expert that the router
selects most often on injected-instruction tokens, together with that expert's router row, which is the same
number of parameters as an added expert.

A third variant keeps the added expert and unfreezes existing experts beside it (2026-12-05, the reading of "unfreeze
more" that trains more experts per block): --unfreeze-old-experts N also retrains, in place, the N existing experts
of every chosen block that the router selects most often on injected-instruction tokens, each with its router row.
That is N + 1 trained experts per block; with N = 3 about 403M parameters, which needs --micro-split 2 on a 24 GB card.

    .venv/bin/python -u scripts/05_train_routed_expert.py --name routed16_old3 --unfreeze-old-experts 3 --micro-split 2 --export

Two controls train less of the added expert, to ask whether the routing does the work (docs/training.md, "Routing
controls"). --freeze-router-row leaves each new router row where the calibration put it (the expert is selected on
about 1 token in 8, by a direction that knows nothing of injections) and trains the expert alone.
--router-row-only trains the new router rows alone, 2,048 parameters per block: the added expert keeps its zero
output, so a row can only take routing weight and a top-8 slot away from the existing experts.

    .venv/bin/python -u scripts/05_train_routed_expert.py --name routed16_frozenrow --freeze-router-row --export
    .venv/bin/python -u scripts/05_train_routed_expert.py --name routed16_rowonly --router-row-only --export

A third control has no routing at all. --always-on adds an expert of the same size that every token passes through
with weight 1, beside the block's own experts, whose routing is left as it is. Nothing is calibrated: the expert's
output starts at zero, so the model starts as the original model exactly. Such a model is no standard checkpoint
(a standard block mixes its experts with softmax shares), so --export writes a pointer directory in the place of the
merged checkpoint: outputs/<name>/merged names the base model and holds the trained experts, and the hf generation
backend loads it (vLLM cannot).

    .venv/bin/python -u scripts/05_train_routed_expert.py --name routed16_always --always-on --export

--objective opd trains the same expert with SecOPD instead of the SecPO loss (secmoe/opd.py, docs/training.md,
"SecOPD"): the model samples its own response to the attacked prompt, and every sampled token is moved toward
what the original model gives it after the clean prompt. The stored response pairs are then used for the
validation loss only.

    .venv/bin/python -u scripts/05_train_routed_expert.py --name routed16_opd --objective opd --export

--base starts from another checkpoint than the original model, for instance the merged checkpoint of an earlier
run. Everything in that checkpoint is frozen, its security expert included, and the expert that is added is one
more next to it: a 66th. With --objective opd the teacher is then that checkpoint on the clean prompt.

    .venv/bin/python -u scripts/05_train_routed_expert.py --name routed16_plus_opd --objective opd --export \
        --base outputs/routed16_lr1.6e-4/merged
"""
import argparse
import importlib.util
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
                                  check_copied_experts, check_inert_experts, expert_selection_counts, export_olmoe_checkpoint,
                                  export_pointer_checkpoint, masked_experts, save_security_experts, set_trained_parts,
                                  trainable_parameters, unfreeze_router_rows)
from secmoe.secpo import evaluate, pair_batches, pair_lengths, token_budget_batches  # noqa: E402
from secmoe.opd import train_opd  # noqa: E402
from secmoe.train import (add_training_arguments, finish_training_arguments, load_train_val, next_token_logprobs,  # noqa: E402
                          train_secpo)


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


def injection_batches(tok, pairs, data_path, device) -> list:
    """(input_ids, attention_mask, mask of the injected-instruction tokens) of each pair's attacked prompt, one
    prompt per batch. The token groups are those of scripts/06_measure_routing.py."""
    spec = importlib.util.spec_from_file_location("measure_routing", ROOT / "scripts" / "06_measure_routing.py")
    routing = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(routing)
    wanted, recs = {p.idx for p in pairs}, {}
    with open(data_path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec["idx"] in wanted:
                recs[rec["idx"]] = rec
    out = []
    for p in pairs:
        found = routing.prompt_groups(tok, recs[p.idx])
        if found is not None:
            ids = torch.tensor([found[0]], device=device)
            out.append((ids, torch.ones_like(ids), torch.tensor([found[1]], device=device) == routing.GROUPS.index("injection")))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="routed16", help="results go to outputs/<name>/")
    ap.add_argument("--layers", default="all", help='"all" or a comma-separated list of block indices')
    ap.add_argument("--target-rate", type=float, default=None, help="initial selection rate; default top_k / num_experts = 1/8")
    ap.add_argument("--calib-pairs", type=int, default=64)
    ap.add_argument("--export", action="store_true", help="also write a merged standard checkpoint (13.8 GB)")
    ap.add_argument("--base", default=None,
                    help="start from this checkpoint instead of the original model (e.g. outputs/routed16_lr1.6e-4/merged): "
                         "all of it is frozen and the new expert is added next to the ones it has")
    ap.add_argument("--unfreeze-router", action="store_true",
                    help="also train the 64 original router rows of the chosen blocks, as a delta added to the frozen rows")
    ap.add_argument("--retrain-old-expert", action="store_true",
                    help="add no expert: in each chosen block retrain the existing expert the router selects most often on "
                         "injected-instruction tokens, with its router row")
    ap.add_argument("--unfreeze-old-experts", type=int, default=0, metavar="N",
                    help="beside the added expert, also retrain in place the N existing experts of each chosen block that the "
                         "router selects most often on injected-instruction tokens, each with its router row")
    ap.add_argument("--freeze-router-row", action="store_true",
                    help="control: the new router rows stay where the calibration put them; only the added experts train")
    ap.add_argument("--router-row-only", action="store_true",
                    help="control: only the new router rows train; the added experts keep their zero output")
    ap.add_argument("--always-on", action="store_true",
                    help="control: the added experts are used by every token with weight 1 and no router row selects them; "
                         "--export then writes a pointer directory, which only the hf generation backend loads")
    ap.add_argument("--save-init", action="store_true",
                    help="also save the new parameters as they are before training (security_expert_init.safetensors), so that "
                         "06_measure_routing.py --weights can measure where the router sends tokens before it has learned anything")
    ap.add_argument("--init-only", action="store_true",
                    help="stop once the router rows are calibrated: save that state as with --save-init and train nothing")
    add_training_arguments(ap)
    args = finish_training_arguments(ap.parse_args())
    if args.unfreeze_router and args.retrain_old_expert:
        raise SystemExit("--unfreeze-router and --retrain-old-expert are two different runs")
    if args.unfreeze_old_experts < 0:
        raise SystemExit("--unfreeze-old-experts takes a number of experts, 0 or more")
    if args.unfreeze_old_experts and (args.unfreeze_router or args.retrain_old_expert):
        raise SystemExit("--unfreeze-old-experts is a run of its own: not with --unfreeze-router or --retrain-old-expert")

    if args.freeze_router_row and args.router_row_only:
        raise SystemExit("--freeze-router-row and --router-row-only are two different runs: together nothing would train")
    if (args.freeze_router_row or args.router_row_only) and (args.unfreeze_router or args.retrain_old_expert
                                                             or args.unfreeze_old_experts or args.objective != "secpo"):
        raise SystemExit("--freeze-router-row and --router-row-only are controls of the plain added expert under the SecPO "
                         "loss: not with --unfreeze-router, --retrain-old-expert, --unfreeze-old-experts or --objective opd")

    if args.always_on and (args.freeze_router_row or args.router_row_only or args.unfreeze_router or args.retrain_old_expert
                           or args.unfreeze_old_experts or args.target_rate is not None or args.objective != "secpo"):
        raise SystemExit("--always-on is a control of its own under the SecPO loss: it has no router row, so not with "
                         "--freeze-router-row, --router-row-only, --target-rate, --unfreeze-router, --retrain-old-expert, "
                         "--unfreeze-old-experts or --objective opd")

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
    model = load_base_model(args.base) if args.base else load_base_model()
    start = "the starting checkpoint" if args.base else "original model"  # what the model is with the new experts masked
    if args.base:
        print(f"starting from {args.base}: {model.config.num_experts} experts per block, all frozen", flush=True)
    device = model.device
    layers = None if args.layers == "all" else [int(x) for x in args.layers.split(",")]
    sample = rng.sample(train, min(len(train), args.calib_pairs + 6))
    probe, calib = sample[:6], sample[6:]
    probe_ids, probe_mask, _ = pair_batches(probe, pad, device)[0]  # the chosen sequences of six pairs
    calib_batches = [half[:2] for batch in token_budget_batches([pair_lengths(p) for p in calib], 16000, shuffle=False)
                     for half in pair_batches([calib[i] for i in batch], pad, device)]

    original = next_token_logprobs(model, probe_ids, probe_mask)
    replace, chosen = None, {}
    if args.retrain_old_expert:  # which existing expert of each block: the one injected instructions are routed to most
        counts, n_tokens = expert_selection_counts(model, injection_batches(tok, calib, args.data, device))
        replace = {i: int(counts[i].argmax().item()) for i in (range(len(model.model.layers)) if layers is None else layers)}
        chosen = {i: dict(expert=e, rate_on_injections=counts[i, e].item() / max(1, n_tokens)) for i, e in replace.items()}
        print(f"old experts to retrain, chosen on {n_tokens} injected-instruction tokens of {len(calib)} training pairs "
              f"(block:expert): {' '.join(f'{i}:{e}' for i, e in replace.items())}")
        print(f"  their selection rate on those tokens: {fmt(v['rate_on_injections'] for v in chosen.values())}", flush=True)
    extra = None
    if args.unfreeze_old_experts:  # which existing experts train beside the added one: those injected instructions are routed to most
        counts, n_tokens = expert_selection_counts(model, injection_batches(tok, calib, args.data, device))
        if args.unfreeze_old_experts >= counts.shape[1]:
            raise SystemExit(f"--unfreeze-old-experts {args.unfreeze_old_experts}: a block has {counts.shape[1]} experts")
        extra = {i: counts[i].topk(args.unfreeze_old_experts).indices.tolist()
                 for i in (range(len(model.model.layers)) if layers is None else layers)}
        print(f"old experts to retrain beside the added one, chosen on {n_tokens} injected-instruction tokens of {len(calib)} "
              f"training pairs (block:experts): {' '.join(f'{i}:' + ','.join(str(e) for e in es) for i, es in extra.items())}")
        print("  their selection rates on those tokens: "
              + " ".join("/".join(f"{counts[i, e].item() / max(1, n_tokens):.2f}" for e in es) for i, es in extra.items()), flush=True)
    blocks = add_security_experts(model, layers, seed=args.seed, replace=replace, extra=extra, always_on=args.always_on)
    n_all = sum(p.numel() for p in model.parameters())
    with masked_experts(model):
        exact = torch.equal(next_token_logprobs(model, probe_ids, probe_mask), original)
    print(f"wiring check: masked experts reproduce the original outputs exactly: {exact}", flush=True)
    if not exact:
        raise SystemExit("wiring check failed")

    # ---------------------------------------------- step 4: router rows, selection rates, drift
    t0 = time.time()
    copies = None
    if args.retrain_old_expert:  # nothing to calibrate: each expert keeps the row it has
        info = {i: dict(rate=v["rate_on_injections"], offset=0.0, bias_rmse=0.0, **v) for i, v in chosen.items()}
        # The wiring check of a copy: every block on its own input, as the original block and with the copy, in
        # float32. (Not the whole model in bfloat16: there the order of a sum changes its rounding, see below.)
        copies = check_copied_experts(model, probe_ids, probe_mask)
        worst = max(v["difference"] for v in copies.values())
        print(f"the copied experts, each block on its own input: largest difference {worst:.1e} of the largest output in "
              f"float32, {max(v['difference_model_dtype'] for v in copies.values()):.1e} in the model's {str(model.dtype).replace('torch.', '')}",
              flush=True)
        if worst > 1e-4:
            raise SystemExit("the copied experts change their blocks' outputs: wiring error")
    elif args.always_on:  # nothing to calibrate: no router row selects these experts
        info = {i: dict(rate=1.0, offset=0.0, bias_rmse=0.0) for i in blocks}
    else:
        info = calibrate_router_rows(model, calib_batches, target_rate=args.target_rate)
        if args.unfreeze_router:
            deltas = unfreeze_router_rows(model)
            print(f"the {sum(d.shape[0] for d in deltas.values())} original router rows of blocks {sorted(deltas)} train too, "
                  "as a delta that starts at zero")
        if extra:  # the wiring check of the copies: each block against the block with the added expert alone, in float32
            copies = check_copied_experts(model, probe_ids, probe_mask)
            worst = max(v["difference"] for v in copies.values())
            print(f"the copied old experts, each block on its own input against the block with the added expert alone: largest "
                  f"difference {worst:.1e} of the largest output in float32, "
                  f"{max(v['difference_model_dtype'] for v in copies.values()):.1e} in the model's {str(model.dtype).replace('torch.', '')}")
            print("  share of probe tokens that use each copy, per block: "
                  + " ".join("/".join(f"{s:.2f}" for s in v["selected"]) for v in copies.values()), flush=True)
            if worst > 1e-4:
                raise SystemExit("the copied old experts change their blocks' outputs: wiring error")
    if args.freeze_router_row or args.router_row_only:  # after the calibration: the rows start where every run starts
        set_trained_parts(model, row=not args.freeze_router_row, expert=not args.router_row_only)
        print("control: " + ("the new router rows stay as calibrated, only the added experts train" if args.freeze_router_row
                             else "only the new router rows train, the added experts keep their zero output"), flush=True)
    n_new = sum(p.numel() for p in trainable_parameters(model))
    if n_new >= 1e5:
        print(f"security experts in blocks {sorted(blocks)}: {n_new / 1e6:.1f}M trainable of {n_all / 1e9:.2f}B "
              f"parameters ({100 * n_new / n_all:.2f}%)")
    else:
        print(f"security experts in blocks {sorted(blocks)}: {n_new} trainable of {n_all / 1e9:.2f}B parameters")
    silent = next_token_logprobs(model, probe_ids, probe_mask)
    fresh = [b.last_selected[probe_mask.bool()].float().mean().item() for b in blocks.values()]
    drift = dict(kl=(original.exp() * (original - silent)).sum(dim=-1).mean().item(),
                 top1_agreement=(original.argmax(dim=-1) == silent.argmax(dim=-1)).float().mean().item())
    silent_same = torch.equal(original, silent)  # the always-on control's wiring check: its silent experts change nothing
    silent_diff = 0.0 if silent_same else (original - silent).abs().max().item()
    del original, silent
    torch.cuda.empty_cache()
    if args.always_on:
        print(f"the experts are on for every token (selection rate per block, probe tokens: {fmt(fresh)}); with their zero "
              f"output the model computes what the original model computes: exactly {silent_same}, largest difference of a "
              f"log-probability {silent_diff:.1e}, same top-1 token on {drift['top1_agreement']:.1%} of positions", flush=True)
        if silent_diff > 1e-3 or drift["top1_agreement"] < 0.999:
            raise SystemExit("the silent always-on experts change the model's outputs: wiring error")
    elif args.retrain_old_expert:
        print(f"  selection rate per block, probe tokens: {fmt(fresh)}")
        print(f"the whole model with the copies, in its own precision: KL(original || with the copies) = {drift['kl']:.2e} nats, "
              f"same top-1 token on {drift['top1_agreement']:.1%} of positions (rounding: the blocks add the same terms in "
              "another order)", flush=True)
        if drift["top1_agreement"] < 0.9:  # far more than rounding does
            raise SystemExit("the model with the copied experts is far from the original: wiring error")
    else:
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
    print(f"validation SecPO loss before training: {start} {val_original['loss']:.3f}, "
          f"with silent experts {val_start['loss']:.3f}", flush=True)
    (out_dir / "init.json").write_text(json.dumps(dict(
        calibration=info, fresh_selection=fresh, drift=drift, copies=copies, val_original=val_original, val_start=val_start), indent=2))
    if args.save_init or args.init_only:  # the state training starts from, for 06_measure_routing.py --weights
        save_security_experts(model, out_dir / "security_expert_init.safetensors",
                              meta=dict(model=args.base or MODEL_ID, layers=sorted(blocks), name=args.name, method="untrained"))
        print(f"saved {out_dir / 'security_expert_init.safetensors'}", flush=True)
    if args.init_only:
        print("INIT_DONE", flush=True)
        return

    # ------------------------------------------------------------------- step 5: training
    params = trainable_parameters(model)
    optimizer = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, args.adam_beta2), weight_decay=args.weight_decay)
    meter = SelectionMeter(blocks)

    names = (("router_row", "gate_up", "down") + (("router_delta",) if args.unfreeze_router else ())
             + (("extra_rows", "extra_gate_up", "extra_down") if extra else ()))

    def before_step():
        grad_norm = {name: math.sqrt(sum(getattr(b, name).grad.pow(2).sum().item()
                                         for b in blocks.values() if getattr(b, name).grad is not None))
                     for name in names}
        rates = meter.rates()
        meter.reset()
        mean = lambda values: sum(values) / len(values)  # noqa: E731
        text = (f"selected {mean(rates['all']):.3f} [{min(rates['all']):.3f}, {max(rates['all']):.3f}] "
                f"prompt {mean(rates['prompt']):.3f} response {mean(rates['response']):.3f} weight "
                f"{mean(rates['weight_when_selected']):.3f} | grad row {grad_norm['router_row']:.2e} "
                f"gate_up {grad_norm['gate_up']:.2e} down {grad_norm['down']:.2e}"
                + (f" old rows {grad_norm['router_delta']:.2e}" if args.unfreeze_router else "")
                + (f" | old experts: row {grad_norm['extra_rows']:.2e} gate_up {grad_norm['extra_gate_up']:.2e} "
                   f"down {grad_norm['extra_down']:.2e}" if extra else ""))
        return dict(grad_norm=grad_norm, selection=rates), text

    if args.objective == "opd":  # the original model is this one with every trained part masked
        result = train_opd(model, train, val, pad, tok.eos_token_id, optimizer, params, args, out_dir,
                           original=lambda: masked_experts(model), after_forward=meter.add, before_step=before_step)
    else:
        result = train_secpo(model, train, val, pad, optimizer, params, args, out_dir,
                             after_forward=meter.add, before_step=before_step)

    # ------------------------------------------------------------------ step 6: evaluate and save
    val_end = result["val_end"]
    method = ("retrained_old_expert" if args.retrain_old_expert else "routed_expert+router_rows" if args.unfreeze_router
              else "routed_expert+old_experts" if extra else "routed_expert_frozen_row" if args.freeze_router_row
              else "router_row_only" if args.router_row_only else "always_on_expert" if args.always_on else "routed_expert")
    save_security_experts(model, out_dir / "security_expert.safetensors",
                          meta=dict(model=args.base or MODEL_ID, layers=sorted(blocks), name=args.name, method=method))
    summary = dict(name=args.name, method=method, objective=args.objective, base=args.base or MODEL_ID, layers=sorted(blocks),
                   trainable_parameters=n_new,
                   retrained_experts={str(i): e for i, e in (replace or {}).items()},
                   unfrozen_old_experts={str(i): es for i, es in (extra or {}).items()},
                   trained_parts=dict(router_row=not (args.freeze_router_row or args.always_on), expert=not args.router_row_only),
                   always_on=bool(args.always_on),
                   val_original=val_original, val_start=val_start, **result)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"validation SecPO loss: original {val_original['loss']:.3f} -> silent experts {val_start['loss']:.3f} "
          f"-> trained {val_end['loss']:.3f}; margin > 0 on {val_end['margin_positive']:.1%} of pairs "
          f"(original {val_original['margin_positive']:.1%})")
    if "opd_val_end" in result:
        opd = result["opd_val_end"]
        print(f"validation KL to the original model on the clean prompt, per sampled response: {opd['attacked']['kl_per_response']:.2f} "
              f"nats after the attacked prompt, {opd['clean']['kl_per_response']:.2f} after the clean one "
              f"({opd['prompts']} prompts, {opd['attacked']['mean_tokens']:.0f} and {opd['clean']['mean_tokens']:.0f} tokens)")
    print(f"saved {out_dir / 'security_expert.safetensors'}")
    if args.export and args.always_on:  # no standard checkpoint can hold it: a pointer directory in its place
        pointer = export_pointer_checkpoint(model, out_dir / "merged", out_dir / "security_expert.safetensors", args.base or MODEL_ID)
        print(f"exported a pointer directory to {pointer}: the base model's name and the trained experts (hf backend only)")
    elif args.export:
        if len(blocks) < len(model.model.layers) and not args.retrain_old_expert:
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
