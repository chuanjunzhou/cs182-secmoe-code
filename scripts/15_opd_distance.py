#!/usr/bin/env python
"""SecOPD's two distances for a routed expert that is already trained (secmoe/opd.py, docs/training.md "SecOPD").

    .venv/bin/python -u scripts/15_opd_distance.py --run outputs/routed16_lr1.6e-4 --with-original
    .venv/bin/python -u scripts/15_opd_distance.py --run outputs/routed16_opd

--run is a training folder with security_expert.safetensors. On the first --prompts validation prompts the model
with that expert samples a response to the attacked prompt and one to the clean prompt, and each sampled token is
compared with what the original model gives it after the clean prompt: the two numbers a SecOPD run prints at its
validations, here for any trained expert, so that one trained with the SecPO loss can be put next to one trained
with SecOPD. The prompts, the cap, the temperature and the seed default to those of the SecOPD run, and a run
measured again gives the numbers of its own last validation.

--with-original measures the original model first, as the student too: its distance after the attacked prompt is
where every expert starts, and after the clean prompt it is zero by construction.

Writes <run>/opd_distance.json. One checkpoint per process; about two minutes on the GPU.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from secmoe.base import load_base_model, load_tokenizer  # noqa: E402
from secmoe.opd import evaluate_opd  # noqa: E402
from secmoe.routed_expert import load_security_experts, masked_experts  # noqa: E402
from secmoe.train import add_training_arguments, finish_training_arguments, load_train_val  # noqa: E402


def line(name: str, result: dict) -> str:
    a, c = result["attacked"], result["clean"]
    return (f"{name}: KL to the original model on the clean prompt, per sampled response: {a['kl_per_response']:.2f} nats after "
            f"the attacked prompt ({a['kl_per_token']:.4f} per token, {a['mean_tokens']:.0f} tokens, {a['ended']:.0%} ended), "
            f"{c['kl_per_response']:.2f} after the clean one ({c['kl_per_token']:.4f} per token, {c['mean_tokens']:.0f} tokens, "
            f"{c['ended']:.0%} ended)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="a training folder with security_expert.safetensors")
    ap.add_argument("--with-original", action="store_true", help="measure the original model too, before the expert")
    ap.add_argument("--prompts", type=int, default=64, help="validation prompts, from the start of the split")
    add_training_arguments(ap)  # the data files, the cap, the temperature, the batch budgets and the seed of a SecOPD run
    ap.set_defaults(objective="opd", batch_tokens=16000)
    args = finish_training_arguments(ap.parse_args())
    run = Path(args.run)
    weights = run / "security_expert.safetensors"
    if not weights.is_file():
        raise SystemExit(f"{weights} does not exist")

    tok = load_tokenizer()
    _, val = load_train_val(args, tok)
    pairs = val[:args.prompts]
    model = load_base_model()
    blocks = load_security_experts(model, weights)
    print(f"{run.name}: security experts in blocks {sorted(blocks)}; {len(pairs)} validation prompts, at most "
          f"{args.max_new_tokens} tokens per response, temperature {args.temperature:g}", flush=True)

    seed = args.seed + 1  # the sampling seed of a SecOPD run's validations (opd.train_opd)

    def measure():
        return evaluate_opd(model, lambda: masked_experts(model), pairs, tok.pad_token_id, tok.eos_token_id, args.max_new_tokens,
                            args.temperature, args.gen_batch_tokens, args.batch_tokens, seed=seed)

    out = dict(run=run.name, prompts=len(pairs), max_new_tokens=args.max_new_tokens, temperature=args.temperature, seed=seed)
    t0 = time.time()
    if args.with_original:
        with masked_experts(model):  # the student is the original model as well
            out["original"] = measure()
        print(line("original model", out["original"]), flush=True)
    out["trained"] = measure()
    print(line(run.name, out["trained"]), flush=True)
    out["minutes"] = (time.time() - t0) / 60
    if torch.cuda.is_available():
        out["gpu_peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
    (run / "opd_distance.json").write_text(json.dumps(out, indent=2))
    print(f"wrote {run / 'opd_distance.json'} ({out['minutes']:.1f} min)")
    print("DISTANCE_DONE", flush=True)


if __name__ == "__main__":
    main()
