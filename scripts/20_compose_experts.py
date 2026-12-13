#!/usr/bin/env python
"""Two finished security experts in one model, with no training.

A merged checkpoint that already holds one security expert (65 experts per block) gets a second one beside it: the
saved weights of another run's expert, with that expert's own router row, as a 66th expert in every block the file
names. Nothing is trained and nothing in either expert is changed, so this asks one thing: do two experts that
were trained apart still work when the router chooses among both?

    .venv/bin/python -u scripts/20_compose_experts.py --base outputs/routed16_lr1.6e-4/merged \
        --expert outputs/routed16_opd/security_expert.safetensors --name routed16_compose

Writes outputs/<name>/merged, a standard checkpoint for vLLM, and outputs/<name>/compose.json: how often the added
expert is selected in its new place, on a few stored prompts, clean and attacked.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from secmoe.base import load_base_model, load_tokenizer  # noqa: E402
from secmoe.routed_expert import export_olmoe_checkpoint, load_security_experts, masked_experts  # noqa: E402


@torch.no_grad()
def selection(model, blocks, tok, texts: list[str]) -> list[float]:
    """Per block: the share of the prompts' tokens whose top k holds the block's trainable expert."""
    picked, total = [0.0] * len(blocks), 0
    for text in texts:
        ids = torch.tensor([tok(text, add_special_tokens=False).input_ids], device=model.device)
        model.model(input_ids=ids, use_cache=False)
        total += ids.shape[1]
        for k, b in enumerate(blocks.values()):
            picked[k] += b.last_selected.float().sum().item()
    return [p / max(1, total) for p in picked]


def stored_prompts(path: Path, n: int) -> dict:
    out: dict = {"clean": [], "probe": []}
    with path.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("task") == "sep" and r.get("variant") in out and len(out[r["variant"]]) < n:
                out[r["variant"]].append(r["prompt"])
    return out


def compose(model, expert_path: Path, tok, prompts: dict) -> tuple[dict, dict]:
    """Add the file's expert beside what the model has; returns (the new blocks, the selection report)."""
    with torch.no_grad():
        probe = torch.tensor([tok(prompts["clean"][0], add_special_tokens=False).input_ids], device=model.device)
        before = model(input_ids=probe).logits.float().log_softmax(-1)
    blocks = load_security_experts(model, expert_path)
    model.eval()
    with torch.no_grad(), masked_experts(model):
        same = torch.equal(model(input_ids=probe).logits.float().log_softmax(-1), before)
    report = dict(blocks=sorted(blocks), experts_before=model.config.num_experts, masked_equals_base=bool(same),
                  selected={kind: selection(model, blocks, tok, texts) for kind, texts in prompts.items()})
    return blocks, report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="a merged checkpoint that holds the first expert")
    ap.add_argument("--expert", required=True, help="security_expert.safetensors of the run whose expert is added")
    ap.add_argument("--name", required=True, help="results go to outputs/<name>/")
    ap.add_argument("--prompts", default="base_judge32b", help="the evaluation run whose stored prompts the selection is measured on")
    ap.add_argument("--probe-prompts", type=int, default=24)
    args = ap.parse_args()
    out_dir = ROOT / "outputs" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer()
    model = load_base_model(args.base)
    print(f"base {args.base}: {model.config.num_experts} experts per block", flush=True)
    prompts = stored_prompts(ROOT / "outputs" / args.prompts / "generations.jsonl", args.probe_prompts)
    blocks, report = compose(model, Path(args.expert), tok, prompts)
    report.update(base=args.base, expert=args.expert, name=args.name)
    print(f"added the expert of {args.expert} to blocks {report['blocks']}; with it masked the model is the base: {report['masked_equals_base']}")
    for kind, rates in report["selected"].items():
        print(f"  selected on {kind} prompts, per block: " + " ".join(f"{r:.3f}" for r in rates), flush=True)
    if not report["masked_equals_base"]:
        raise SystemExit("with the added expert masked the model differs from the base: wiring error, nothing exported")
    merged = export_olmoe_checkpoint(model, out_dir / "merged", tok)
    report["experts_after"] = model.config.num_experts + 1
    (out_dir / "compose.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"exported {merged} with {report['experts_after']} experts per block\nCOMPOSE_DONE", flush=True)


if __name__ == "__main__":
    main()
