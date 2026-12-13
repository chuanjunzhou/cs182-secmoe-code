#!/usr/bin/env python
"""scripts/07_train_lora.py with the LoRA confined to some blocks.

For a comparison at the size of ONE routed expert. outputs/h3_k1 is an expert in block 7 alone, 6.29M parameters.
`--blocks 7 --rank 11` puts a LoRA on q, v and the 64 experts of block 7 and nowhere else: 6.58M parameters, one
sixteenth of the size-matched rank-11 LoRA. Every other option is script 07's, the training recipe included, and
the merged checkpoint it exports is an ordinary one.

    .venv/bin/python -u scripts/19_train_lora_blocks.py --blocks 7 --name lora11_k1 --rank 11
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from secmoe import lora  # noqa: E402


def add_lora_to(blocks: list[int]):
    """secmoe.lora.add_lora for the given blocks only: the same modules, the same initialization order within them."""

    def add_lora(model, rank: int, alpha: float = 8.0, dropout: float = 0.1, seed: int = 0, attention=("q_proj", "v_proj")) -> None:
        n = len(model.model.layers)
        if not blocks or min(blocks) < 0 or max(blocks) >= n:
            raise SystemExit(f"--blocks takes indices from 0 to {n - 1}; got {blocks}")
        model.requires_grad_(False)
        generator = torch.Generator().manual_seed(seed)
        for i, layer in enumerate(model.model.layers):
            if i not in blocks:
                continue
            for name in attention:
                setattr(layer.self_attn, name, lora.LoraLinear(getattr(layer.self_attn, name), rank, alpha, dropout, generator))
            layer.mlp.experts = lora.LoraExperts(layer.mlp.experts, rank, alpha, dropout, generator)
        model.train(model.training)
        print(f"the LoRA is confined to block{'s' if len(blocks) > 1 else ''} {', '.join(map(str, blocks))} of {n}", flush=True)

    return add_lora


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--blocks", default=None, help="comma-separated block indices that get the LoRA")
    mine, rest = ap.parse_known_args()
    if "-h" in rest or "--help" in rest:
        print(__doc__)
    if mine.blocks is None:
        raise SystemExit("give --blocks, e.g. --blocks 7")
    blocks = sorted({int(x) for x in mine.blocks.split(",") if x.strip()})
    peek = argparse.ArgumentParser(add_help=False)
    peek.add_argument("--name", default=None)
    name = peek.parse_known_args(rest)[0].name
    plain = lora.add_lora
    lora.add_lora = add_lora_to(blocks)  # before script 07 is loaded: it takes the name from secmoe.lora
    spec = importlib.util.spec_from_file_location("train_lora", ROOT / "scripts" / "07_train_lora.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    sys.argv = [sys.argv[0], *rest]
    try:
        script.main()
    finally:
        lora.add_lora = plain
        if name and (ROOT / "outputs" / name).is_dir():
            (ROOT / "outputs" / name / "blocks.json").write_text(json.dumps({"blocks": blocks}), encoding="utf-8")


if __name__ == "__main__":
    main()
