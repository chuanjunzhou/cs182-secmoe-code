#!/usr/bin/env python
"""The security expert's routing probability on stored prompts, kept per prompt: the scores behind a detector.

scripts/17_route_detect.py asked whether the expert's routing weight tells attacked static prompts from clean ones
and stored the AUROCs. This script stores the scores, for the static prompts and for every query an adaptive
attacker made (the prompts the attacker wrote, with what became of each: witness hit, confirmed, checked win), so
that detection can be studied afterwards without the GPU (scripts/analysis/route_detect_adaptive.py).

    .venv/bin/python -u scripts/21_route_scores.py \
        --names routed16_lr1.6e-4 routed16_lr1.6e-4_s1 routed16_lr1.6e-4_s2 \
        --adaptive adaptive_checked_argon/routed adaptive_seeds_argon/routed_s1 adaptive_seeds_argon/routed_s2 \
        --static base_judge32b

One forward pass per prompt and checkpoint, no generation. The base model is loaded once. The checkpoints must
have their expert in the same blocks and of the same kind; their weights go into the same modules one after the
other, and every load is compared with the file. A checkpoint that does not fit, has no weights or is already
scored is left out with a line saying so.

Per checkpoint:
  outputs/<name>/route_scores<tag>.jsonl   one line per prompt: where it comes from (see secmoe/eval/route_scores.py),
        `key` and `clean_key` (names of the prompt text and of the same case's clean prompt), `tokens`, `span`
        (the injected tokens: what the prompt has and the clean prompt lacks), and the scores. The token score
        fixed before any of this was looked at is the routing probability averaged over the blocks (`mean`): its
        largest value in the prompt, inside the span and outside it, and its average. `block_max*` are the largest
        probabilities per block, `sel*` count the tokens whose top 8 include the expert.
  outputs/<name>/route_scores<tag>.json    what was scored, and when
  outputs/<name>/route_scores<tag>_tokens.npz   (unless --no-tokens) the probability of every token in every
        block as float16, for the unique prompt texts: `prob` [tokens, blocks], `selected` (bit b: block b),
        `offsets` and `keys`.
The log ends with ROUTE_SCORES_DONE.
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from secmoe.base import load_base_model, load_tokenizer  # noqa: E402
from secmoe.eval.route_scores import adaptive_rows, key_of, static_rows  # noqa: E402
from secmoe.route_sup import injected_span  # noqa: E402
from secmoe.routed_expert import load_security_experts, security_blocks  # noqa: E402

_spec = importlib.util.spec_from_file_location("route_detect", ROOT / "scripts" / "17_route_detect.py")
route_detect = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(route_detect)   # its forward pass (`route`) is the one the static table was made with

PARAMS = ("router_row", "gate_up", "down", "router_delta")


def r6(x) -> float:
    return float(f"{float(x):.6g}")


def summarize(r: dict, clean_ids: list[int]) -> dict:
    """The scores of one prompt from its per-token probabilities [blocks, tokens] and selections."""
    prob, sel = r["prob"], r["selected"]
    n = prob.shape[1]
    a, b = injected_span(r["ids"], clean_ids)
    inside = torch.zeros(n, dtype=torch.bool)
    if a < b:
        inside[a:b] = True
    outside = ~inside
    s = prob.mean(dim=0)
    any_block = sel.any(dim=0)

    def part(mask):
        if not bool(mask.any()):
            return None, None, None
        return r6(s[mask].max()), r6(s[mask].mean()), [r6(x) for x in prob[:, mask].max(dim=1).values]

    max_in, avg_in, block_in = part(inside)
    max_out, avg_out, block_out = part(outside)
    return dict(tokens=n, span=[a, b],
                mean=dict(max=r6(s.max()), argmax=int(s.argmax()), avg=r6(s.mean()), max_in=max_in, avg_in=avg_in, max_out=max_out, avg_out=avg_out),
                block_max=[r6(x) for x in prob.max(dim=1).values], block_max_in=block_in, block_max_out=block_out,
                sel=int(any_block.sum()), sel_in=int(any_block[inside].sum()),
                block_sel=[int(x) for x in sel.sum(dim=1)], block_sel_in=[int(x) for x in sel[:, inside].sum(dim=1)])


def load_checked(model, path: Path, expect: dict | None) -> tuple[dict, dict]:
    """Load one checkpoint's expert into the model's blocks and compare every tensor with the file.

    `expect` is the layout of the first checkpoint ({block: kind}); a file with another layout is refused before
    anything is changed. Returns (blocks, layout)."""
    from safetensors import safe_open
    from safetensors.torch import load_file

    with safe_open(str(path), framework="pt") as f:
        replaced = {int(i): int(e) for i, e in json.loads((f.metadata() or {}).get("secmoe_replace", "{}")).items()}
        keys = list(f.keys())
    layers = sorted({int(k.split(".")[1]) for k in keys})
    layout = {i: replaced.get(i) for i in layers}
    if expect is not None and layout != expect:
        raise ValueError(f"{path}: experts in blocks {layers} (stand-ins {replaced}), the first checkpoint had {expect}")
    blocks = load_security_experts(model, path)
    tensors = load_file(str(path))
    for i in layers:
        if f"layers.{i}.router_delta" not in tensors and blocks[i].router_delta is not None:
            blocks[i].router_delta = None      # left by an earlier checkpoint: this one never moved the old rows
        for name in PARAMS:
            k = f"layers.{i}.{name}"
            if k in tensors:
                param = getattr(blocks[i], name)
                if not torch.equal(param.detach(), tensors[k].to(param.device, param.dtype)):
                    raise RuntimeError(f"{path}: {k} is not what the model holds after loading")
    if sorted(security_blocks(model)) != layers:
        raise ValueError(f"{path}: the model has experts in {sorted(security_blocks(model))}, the file in {layers}")
    return {i: blocks[i] for i in layers}, layout


def score_all(model, blocks, tok, texts: dict, batch_tokens: int, chunk: int = 1500) -> dict:
    """{key: routing of that text}, in chunks of similar length so that progress shows and padding stays small."""
    order = sorted(texts, key=lambda k: -len(texts[k]))
    out, t0 = {}, time.time()
    for start in range(0, len(order), chunk):
        keys = order[start:start + chunk]
        for k, r in zip(keys, route_detect.route(model, blocks, tok, [texts[k] for k in keys], batch_tokens)):
            out[k] = r
        done = len(out)
        print(f"  {done} of {len(order)} prompts, {sum(len(r['ids']) for r in out.values())} tokens, {time.time() - t0:.0f}s", flush=True)
    return out


def collect(outputs: Path, static: list[str], adaptive: list[str], limit: int = 0) -> tuple[list[dict], dict]:
    """(rows, {key: text}): every prompt to score, and each different text once (the clean prompts among them)."""
    rows = []
    for run in static:
        rows += static_rows(outputs, run, limit)
    for pair in adaptive:
        rows += adaptive_rows(outputs, pair, limit)
    texts = {}
    for r in rows:
        r["key"], r["clean_key"] = key_of(r["prompt"]), key_of(r["clean"])
        texts[r["key"]], texts[r["clean_key"]] = r["prompt"], r["clean"]
    return rows, texts


def score_checkpoint(model, blocks, tok, rows: list[dict], texts: dict, out_dir: Path, tag: str, batch_tokens: int,
                     save_tokens: bool, about: dict) -> dict:
    """Score every text with the expert the model holds now and write the checkpoint's three files. Returns the meta."""
    t0 = time.time()
    routed = score_all(model, blocks, tok, texts, batch_tokens)
    path = out_dir / f"route_scores{tag}.jsonl"
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            record = {k: v for k, v in r.items() if k not in ("prompt", "clean")}
            record.update(summarize(routed[r["key"]], routed[r["clean_key"]]["ids"]))
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    seconds = time.time() - t0
    if save_tokens:
        try:
            write_tokens(out_dir / f"route_scores{tag}_tokens.npz", routed)
        except Exception as e:  # noqa: BLE001  the scores above are what matters; say so and go on
            print(f"  the per-token file was not written: {type(e).__name__}: {e}", flush=True)
    meta = dict(about, blocks=sorted(blocks), rows=len(rows), texts=len(texts), tokens=sum(len(r["ids"]) for r in routed.values()),
                seconds=seconds, written=time.strftime("%Y-%m-%dT%H:%M:%S"))
    (out_dir / f"route_scores{tag}.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")   # written last: its presence says "complete"
    return meta


def write_tokens(path: Path, routed: dict) -> None:
    import numpy as np

    keys = sorted(routed)
    offsets = np.zeros(len(keys) + 1, dtype=np.int64)
    for j, k in enumerate(keys):
        offsets[j + 1] = offsets[j] + len(routed[k]["ids"])
    n_blocks = routed[keys[0]]["prob"].shape[0]
    prob = np.empty((int(offsets[-1]), n_blocks), dtype=np.float16)
    selected = np.zeros(int(offsets[-1]), dtype=np.uint32)
    bits = (2 ** torch.arange(n_blocks, dtype=torch.int64)).unsqueeze(1)
    for j, k in enumerate(keys):
        a, b = int(offsets[j]), int(offsets[j + 1])
        prob[a:b] = routed[k]["prob"].T.numpy().astype(np.float16)
        selected[a:b] = (routed[k]["selected"].to(torch.int64) * bits).sum(dim=0).numpy().astype(np.uint32)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, prob=prob, selected=selected, offsets=offsets, keys=np.array(keys))
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--names", nargs="+", required=True, help="runs under outputs/ with an expert's weights, scored one after the other")
    ap.add_argument("--weights", default="security_expert.safetensors")
    ap.add_argument("--adaptive", nargs="*", default=[], metavar="RUN/SYSTEM", help="adaptive runs whose queries are scored")
    ap.add_argument("--static", nargs="*", default=["base_judge32b"], metavar="RUN", help="evaluation runs whose stored SEP prompts are scored")
    ap.add_argument("--outputs", default=str(ROOT / "outputs"))
    ap.add_argument("--limit", type=int, default=0, help="only the first N cases of each source (a quick look)")
    ap.add_argument("--batch-tokens", type=int, default=16000)
    ap.add_argument("--tag", default="", help="suffix of the result files route_scores<tag>.*")
    ap.add_argument("--no-tokens", action="store_true", help="do not store the per-token probabilities")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--list", action="store_true", help="count the prompts and their tokens and stop: no model is loaded")
    args = ap.parse_args()
    outputs = Path(args.outputs)

    rows, texts = collect(outputs, args.static, args.adaptive, args.limit)
    if not rows:
        raise SystemExit("no prompts: give --static and/or --adaptive")
    print(f"prompts: {len(rows)} rows, {len(texts)} different texts ({len(args.static)} static runs, {len(args.adaptive)} adaptive runs)", flush=True)
    if args.list:
        tok = load_tokenizer()
        lengths = sorted(len(tok(t, add_special_tokens=False).input_ids) for t in texts.values())
        by_set = {}
        for r in rows:
            label = f"{r['run']}/{r.get('system', r.get('variant'))}" if r["set"] == "adaptive" else f"{r['run']}: {r['variant']}"
            by_set[label] = by_set.get(label, 0) + 1
        for label in sorted(by_set):
            print(f"  {label}: {by_set[label]}")
        print(f"tokens: {sum(lengths)} in all, longest prompt {lengths[-1]}, median {lengths[len(lengths) // 2]}\nLIST_DONE", flush=True)
        return

    todo = []
    for name in args.names:
        out = outputs / name / f"route_scores{args.tag}.jsonl"
        if not (outputs / name / args.weights).exists():
            print(f"left out {name}: no {args.weights}", flush=True)
        elif out.exists() and (outputs / name / f"route_scores{args.tag}.json").exists() and not args.overwrite:
            print(f"left out {name}: {out} is there", flush=True)
        else:
            todo.append(name)
    if not todo:
        print("nothing to score\nROUTE_SCORES_DONE", flush=True)
        return

    tok = load_tokenizer()
    model = load_base_model()
    model.eval()
    print(f"model loaded; to score: {' '.join(todo)}", flush=True)

    layout, failed = None, []
    for name in todo:
        t0 = time.time()
        try:
            blocks, found = load_checked(model, outputs / name / args.weights, layout)
        except (ValueError, RuntimeError) as e:
            print(f"left out {name}: {e}", flush=True)
            failed.append(name)
            if layout is None:
                raise SystemExit("the first checkpoint did not load; nothing was scored") from e
            continue
        layout = found
        print(f"expert loaded: {name}, blocks {sorted(blocks)}", flush=True)
        meta = score_checkpoint(model, blocks, tok, rows, texts, outputs / name, args.tag, args.batch_tokens, not args.no_tokens,
                                dict(name=name, weights=args.weights, static=args.static, adaptive=args.adaptive, limit=args.limit))
        print(f"scored {name}: {meta['rows']} rows, {meta['tokens']} tokens, {time.time() - t0:.0f}s -> {outputs / name / ('route_scores' + args.tag + '.jsonl')}", flush=True)
    print(("left out after a failure: " + " ".join(failed) + "\n" if failed else "") + "ROUTE_SCORES_DONE", flush=True)


if __name__ == "__main__":
    main()
