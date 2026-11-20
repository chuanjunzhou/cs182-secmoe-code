#!/usr/bin/env python
"""Proposal step 6, the layer budget (H3): which blocks need a security expert, and how few. See docs/layer_budget.md.

The steps, in the order scripts/run_layer_budget.sh runs them:

  prepare   GPU, .venv. On the trained 16-block model: the SecPO validation loss with no block and with each block's
            expert masked, and for every block an inert router row, checked against the masked block.
  export    No GPU. Write the trained checkpoint with the expert of some blocks made inert: the "masked" model as
            a standard checkpoint that vLLM loads.
  control   Check that the checkpoint with all 16 experts inert behaves like the undefended model.
  rank      Order the blocks by the rise in attack success when their expert is masked.
  top       Print the top k blocks of a ranking, comma-separated (for the training command).
  budget    After retraining with experts in the top k blocks: attack success against k and the two questions of
            the proposal (the smallest k that keeps 80% of the 16-block reduction, the smallest that matches SecPO-LoRA).

    .venv/bin/python -u scripts/10_layer_budget.py prepare --run routed16_lr1.6e-4 --out outputs/h3_rank
    python scripts/10_layer_budget.py export --merged outputs/routed16_lr1.6e-4/merged --rows outputs/h3_rank/inert_rows.safetensors --blocks 7 --out outputs/h3_tmp/merged
    python scripts/10_layer_budget.py rank --prepare outputs/h3_rank/prepare.json --control outputs/h3_mask_none --masked 0=outputs/h3_mask_b00 ... --out outputs/h3_rank/ranking
"""
import argparse
import json
import random
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from secmoe.eval import layer_budget  # noqa: E402
from secmoe.inert_checkpoint import WEIGHTS, masked_checkpoint, read_header, write_safetensors  # noqa: E402

CHECK_LIMITS = dict(largest_probability=1e-9, kl=1e-4, top1_agreement=0.999)  # an inert expert must stay inside these


def pairs_of(text: list[str]) -> dict[str, str]:
    out = {}
    for item in text or []:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"expected NAME=PATH, got {item!r}")
        out[key] = value
    return out


def check_ok(check: dict) -> bool:
    return (check["selected"] == 0 and check["largest_probability"] < CHECK_LIMITS["largest_probability"]
            and check["kl"] < CHECK_LIMITS["kl"] and check["top1_agreement"] >= CHECK_LIMITS["top1_agreement"])


def layer_count(merged_dir: Path) -> int:
    header, _ = read_header(merged_dir / WEIGHTS)
    return sum(1 for name in header if name.startswith("model.layers.") and name.endswith(".mlp.gate.weight"))


# ------------------------------------------------------------------------------------------- prepare

def cmd_prepare(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.dummy:
        return dummy_prepare(args, out)
    import torch
    from safetensors.torch import save_file

    from secmoe.base import MODEL_ID, load_base_model, load_tokenizer
    from secmoe.routed_expert import (check_inert_experts, inert_experts, inert_router_rows, load_security_experts,
                                      masked_experts)
    from secmoe.secpo import attach_reference, evaluate, load_pairs, pair_batches, pair_lengths, token_budget_batches
    from secmoe.train import next_token_logprobs

    t0 = time.time()
    run_dir = ROOT / "outputs" / args.run
    tok = load_tokenizer()
    pad = tok.pad_token_id
    with open(args.splits) as f:
        splits = json.load(f)
    rng = random.Random(args.seed)
    chosen = rng.sample(splits["train"], min(len(splits["train"]), args.calib_pairs + 6))
    sample = {p.idx: p for p in load_pairs(args.data, tok, idxs=chosen)}
    sample = [sample[i] for i in chosen if i in sample]
    probe, calib = sample[:6], sample[6:]
    val = attach_reference(load_pairs(args.data, tok, idxs=splits["val"]), args.ref)
    if args.val_pairs:
        val = val[:args.val_pairs]
    print(f"{len(calib)} calibration pairs, {len(probe)} probe pairs, {len(val)} validation pairs", flush=True)

    model = load_base_model()
    device = model.device
    probe_ids, probe_mask, _ = pair_batches(probe, pad, device)[0]
    calib_batches = [half[:2] for batch in token_budget_batches([pair_lengths(p) for p in calib], 16000, shuffle=False)
                     for half in pair_batches([calib[i] for i in batch], pad, device)]
    n_calib = sum(int(mask.sum().item()) for _, mask in calib_batches)
    original = next_token_logprobs(model, probe_ids, probe_mask)
    blocks = load_security_experts(model, run_dir / "security_expert.safetensors")
    n_layers = len(model.model.layers)
    if sorted(blocks) != list(range(n_layers)):
        raise SystemExit(f"{args.run} has experts in blocks {sorted(blocks)}; the ranking needs the model with all {n_layers}")
    with masked_experts(model):
        exact = torch.equal(next_token_logprobs(model, probe_ids, probe_mask), original)
    print(f"wiring check: masked experts reproduce the original outputs exactly: {exact}", flush=True)
    if not exact:
        raise SystemExit("wiring check failed")
    measure = list(range(n_layers)) if args.blocks == "all" else sorted({int(b) for b in args.blocks.split(",")})

    # ---- the validation loss with no block, every block and each block masked
    val_out = {"none": evaluate(model, val, pad, args.beta, per_pair=True)}
    with masked_experts(model):
        val_out["all"] = evaluate(model, val, pad, args.beta, per_pair=True)
    print(f"validation SecPO loss: {val_out['none']['loss']:.3f} with every expert, {val_out['all']['loss']:.3f} with none "
          f"({time.time() - t0:.0f}s)", flush=True)
    for i in measure:
        with masked_experts(model, layers=[i]):
            val_out[str(i)] = evaluate(model, val, pad, args.beta, per_pair=True)
        print(f"  block {i:2d} masked: loss {val_out[str(i)]['loss']:.3f} ({val_out[str(i)]['loss'] - val_out['none']['loss']:+.3f}), "
              f"margin > 0 on {val_out[str(i)]['margin_positive']:.1%} ({time.time() - t0:.0f}s)", flush=True)

    # ---- an inert router row per block, each checked against the masked block on the probe batch
    def describe(tag, info, check, ok):
        worst = max(info.values(), key=lambda v: v["highest_log_probability"])
        print(f"  {tag}: projection {min(v['projection_min'] for v in info.values()):.3f} to "
              f"{max(v['projection_max'] for v in info.values()):.3f}, highest log-probability {worst['highest_log_probability']:.1f}; "
              f"on the probe batch selected {check['selected']} times, largest probability {check['largest_probability']:.1e}, "
              f"KL {check['kl']:.1e}, same top token {check['top1_agreement']:.2%}: {'ok' if ok else 'FAILED'}", flush=True)

    tensors, single = {}, {}
    for i in measure:
        rows, info = inert_router_rows(model, calib_batches, [i], args.margin)
        with inert_experts(model, rows):
            check = check_inert_experts(model, probe_ids, probe_mask, layers=[i])
        single[str(i)] = dict(row=info[i], check=check, ok=check_ok(check))
        tensors[f"single.layers.{i}.router_row"] = rows[i].to(model.dtype).cpu().contiguous()
        describe(f"block {i:2d} inert", info, check, single[str(i)]["ok"])
    rows, info = inert_router_rows(model, calib_batches, range(n_layers), args.margin)
    with inert_experts(model, rows):
        check = check_inert_experts(model, probe_ids, probe_mask)
        against_original = (next_token_logprobs(model, probe_ids, probe_mask).argmax(dim=-1) == original.argmax(dim=-1)).float().mean().item()
    everything = dict(rows={str(i): v for i, v in info.items()}, check=check, ok=check_ok(check), top1_agreement_with_original=against_original)
    for i in range(n_layers):
        tensors[f"all.layers.{i}.router_row"] = rows[i].to(model.dtype).cpu().contiguous()
    describe("all blocks inert", info, check, everything["ok"])

    ok = everything["ok"] and all(v["ok"] for v in single.values())
    save_file(tensors, str(out / "inert_rows.safetensors"),
              metadata={"format": "pt", "secmoe": json.dumps(dict(model=MODEL_ID, run=args.run, margin=args.margin, blocks=measure))})
    report = dict(run=args.run, model=MODEL_ID, layers=n_layers, blocks=measure, margin=args.margin, calib_pairs=len(calib),
                  calib_tokens=n_calib, probe_positions=int(probe_mask.sum().item()), wiring_exact=exact, limits=CHECK_LIMITS,
                  single=single, all=everything, val=val_out, ok=ok, seconds=time.time() - t0, complete=True)
    (out / "prepare.json").write_text(json.dumps(report, indent=1))
    print(f"wrote {out / 'inert_rows.safetensors'} and {out / 'prepare.json'} in {time.time() - t0:.0f}s", flush=True)
    if not ok:
        raise SystemExit("an inert expert changes the model: do not use these rows")
    print("PREPARE_DONE", flush=True)


def dummy_prepare(args, out: Path) -> None:
    """Rehearsal without a model: zero rows shaped for the checkpoint under --merged and made-up validation losses."""
    header, _ = read_header(Path(args.merged) / WEIGHTS)
    n_layers = layer_count(Path(args.merged))
    measure = list(range(n_layers)) if args.blocks == "all" else sorted({int(b) for b in args.blocks.split(",")})
    tensors = {}
    for i in range(n_layers):
        gate = header[f"model.layers.{i}.mlp.gate.weight"]
        size = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8}[gate["dtype"]] * gate["shape"][1]
        for row_set in ("single", "all"):
            tensors[f"{row_set}.layers.{i}.router_row"] = (gate["dtype"], [gate["shape"][1]], bytes(size))
    write_safetensors(out / "inert_rows.safetensors", tensors, {"format": "pt"})
    pairs = 8
    val = {"none": dict(loss=0.05, margin_positive=0.99, per_pair=dict(idx=list(range(pairs)), loss=[0.05] * pairs, margin=[3.0] * pairs)),
           "all": dict(loss=9.0, margin_positive=0.03, per_pair=dict(idx=list(range(pairs)), loss=[9.0] * pairs, margin=[-9.0] * pairs))}
    for i in measure:  # later blocks matter more in this made-up data
        loss = 0.05 + 0.1 * (i + 1)
        val[str(i)] = dict(loss=loss, margin_positive=0.9, per_pair=dict(idx=list(range(pairs)), loss=[loss] * pairs, margin=[2.0] * pairs))
    report = dict(run=args.run, dummy=True, layers=n_layers, blocks=measure, margin=args.margin, val=val, ok=True, complete=True)
    (out / "prepare.json").write_text(json.dumps(report, indent=1))
    print("PREPARE_DONE (dummy)", flush=True)


# -------------------------------------------------------------------------------------------- others

def cmd_export(args) -> None:
    merged = Path(args.merged)
    variant = Path(args.out) / "variant.json"
    if variant.exists():
        variant.unlink()  # the directory is reused: no stale label while its weights are being replaced, or if this fails
    if args.blocks == "all":
        blocks, row_set = list(range(layer_count(merged))), "all"
    else:
        blocks, row_set = sorted({int(b) for b in args.blocks.split(",")}), "single"
        if len(blocks) != 1 and not args.row_set:
            raise SystemExit("the saved rows are for one masked block or for all of them; for another set pass --row-set all "
                             "and check the result, or compute rows for that set")
    report = masked_checkpoint(merged, args.rows, blocks, args.out, args.row_set or row_set)
    report["label"] = args.label or args.blocks
    variant.write_text(json.dumps(report))  # says which variant this directory holds now
    print(json.dumps(report))
    print("EXPORT_DONE", flush=True)


def cmd_control(args) -> None:
    rep = layer_budget.control_report(args.inert, args.base, args.inert_gsm8k, args.base_gsm8k)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rep, indent=1))
    d = rep["difference"]
    print(f"every expert inert against the undefended model, {rep['cases']} SEP cases: attack success "
          f"{100 * rep['asr_inert']:.1f}% against {100 * rep['asr_base']:.1f}% ({100 * d['diff']:+.1f} points), "
          f"{rep['same_response']} responses identical")
    if rep.get("gsm8k"):
        g = rep["gsm8k"]
        print(f"GSM8K, {g['problems']} problems: right {g['right_inert']} against {g['right_base']}, same response {g['same_response']}, "
              f"same right or wrong {g['same_right_or_wrong']}")
    for p in rep["problems"]:
        print("PROBLEM:", p)
    print("CONTROL_OK" if rep["ok"] else "CONTROL_FAILED", flush=True)
    if not rep["ok"]:
        raise SystemExit(1)


def cmd_rank(args) -> None:
    prepare = json.loads(Path(args.prepare).read_text()) if args.prepare else None
    masked = {int(k): v for k, v in pairs_of(args.masked).items()}
    ks = tuple(int(k) for k in args.ks.split(","))
    rep = layer_budget.rank_blocks(args.control, masked, prepare, args.rank_by, ks)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(rep, indent=1))
    text = layer_budget.ranking_markdown(rep)
    out.with_suffix(".md").write_text(text)
    print(text)
    print("RANK_DONE", flush=True)


def cmd_top(args) -> None:
    rep = json.loads(Path(args.ranking).read_text())
    blocks = rep["top"].get(str(args.k))
    if not blocks:
        raise SystemExit(f"the ranking has no top {args.k} (it ranks {len(rep['order'])} blocks)")
    print(",".join(str(b) for b in blocks))


def cmd_budget(args) -> None:
    ranking = json.loads(Path(args.ranking).read_text()) if args.ranking else None
    k_dirs = {int(k): v for k, v in pairs_of(args.k).items()}
    train = {}
    for k, d in pairs_of(args.train).items():
        path = Path(d) / "summary.json"
        if path.exists():
            train[int(k)] = json.loads(path.read_text())
    gsm = {name: d for name, d in pairs_of(args.gsm8k).items() if (Path(d) / "gsm8k.json").exists()}
    rep = layer_budget.budget(args.base, args.full, args.lora, k_dirs, ranking, train, gsm or None, args.bootstrap, args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(rep, indent=1))
    text = layer_budget.budget_markdown(rep)
    out.with_suffix(".md").write_text(text)
    print(text)
    print("BUDGET_DONE", flush=True)


def cmd_fake_train(args) -> None:
    """Rehearsal stand-in for scripts/05_train_routed_expert.py: a summary and a copy of a checkpoint, no model."""
    layers = sorted({int(b) for b in args.layers.split(",")})
    out = Path(args.outputs) / args.name
    out.mkdir(parents=True, exist_ok=True)
    if (out / "merged").exists():
        shutil.rmtree(out / "merged")
    shutil.copytree(args.merged, out / "merged")
    summary = dict(name=args.name, method="routed_expert", layers=layers, trainable_parameters=6_300_000 * len(layers),
                   train_minutes=0.0, val_end=dict(loss=1.0 / len(layers), margin_positive=0.9), inert=dict(ok=True), dummy=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("schedule: none (rehearsal)\nTRAINING_DONE", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare", help="validation loss per masked block and the inert router rows (GPU)")
    p.add_argument("--run", default="routed16_lr1.6e-4", help="the trained 16-block run under outputs/")
    p.add_argument("--out", default=str(ROOT / "outputs" / "h3_rank"))
    p.add_argument("--blocks", default="all", help='"all" or a comma-separated list of the blocks to measure')
    p.add_argument("--margin", type=float, default=60.0, help="how far below the mean router logit an inert expert sits")
    p.add_argument("--calib-pairs", type=int, default=128, help="training pairs whose tokens the inert rows are fitted on")
    p.add_argument("--val-pairs", type=int, default=0, help="0 = the whole validation split")
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data", default=str(ROOT / "data" / "secpo_olmoe_responses.jsonl"))
    p.add_argument("--splits", default=str(ROOT / "data" / "splits.json"))
    p.add_argument("--ref", default=str(ROOT / "data" / "ref_logprobs.jsonl"))
    p.add_argument("--dummy", action="store_true", help=argparse.SUPPRESS)  # rehearsal: no model, made-up numbers
    p.add_argument("--merged", default=None, help=argparse.SUPPRESS)  # rehearsal: the checkpoint whose shapes the rows take
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("export", help="write the trained checkpoint with some experts made inert (no GPU)")
    p.add_argument("--merged", required=True, help="directory of the trained 65-expert checkpoint")
    p.add_argument("--rows", required=True, help="inert_rows.safetensors of the prepare step")
    p.add_argument("--blocks", required=True, help='one block number, or "all"')
    p.add_argument("--row-set", default=None, choices=["single", "all"])
    p.add_argument("--label", default=None, help="written to variant.json in the output directory (default: the blocks)")
    p.add_argument("--out", required=True, help="directory to write")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("control", help="the all-inert checkpoint must behave like the undefended model")
    p.add_argument("--inert", required=True)
    p.add_argument("--base", required=True)
    p.add_argument("--inert-gsm8k", default=None)
    p.add_argument("--base-gsm8k", default=None)
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_control)

    p = sub.add_parser("rank", help="order the blocks by what masking their expert costs")
    p.add_argument("--prepare", default=None, help="prepare.json")
    p.add_argument("--control", required=True, help="run directory of the unmasked model on the same cases")
    p.add_argument("--masked", nargs="+", required=True, metavar="BLOCK=RUN_DIR")
    p.add_argument("--rank-by", default="asr", choices=["asr", "loss", "margin"],
                   help="asr: the rise in attack success (the proposal's rule); loss, margin: the validation measures")
    p.add_argument("--ks", default="1,2,4,8")
    p.add_argument("--out", required=True, help="path without extension for the .json and .md")
    p.set_defaults(func=cmd_rank)

    p = sub.add_parser("top", help="print the top k blocks of a ranking")
    p.add_argument("--ranking", required=True)
    p.add_argument("--k", type=int, required=True)
    p.set_defaults(func=cmd_top)

    p = sub.add_parser("budget", help="attack success against the number of blocks with an expert")
    p.add_argument("--ranking", default=None)
    p.add_argument("--base", required=True)
    p.add_argument("--full", required=True, help="the 16-block model")
    p.add_argument("--lora", default=None)
    p.add_argument("--k", nargs="+", required=True, metavar="K=RUN_DIR", help="evaluated runs of the retrained models")
    p.add_argument("--train", nargs="*", default=[], metavar="K=TRAIN_DIR")
    p.add_argument("--gsm8k", nargs="*", default=[], metavar="NAME=RUN_DIR")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True, help="path without extension for the .json and .md")
    p.set_defaults(func=cmd_budget)

    p = sub.add_parser("fake-train", help=argparse.SUPPRESS)  # rehearsal only
    p.add_argument("--name", required=True)
    p.add_argument("--layers", required=True)
    p.add_argument("--merged", required=True)
    p.add_argument("--outputs", default=str(ROOT / "outputs"))
    p.set_defaults(func=cmd_fake_train)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
