#!/usr/bin/env python
"""Pilot of 2026-12-01: SecOPD on the routed expert, with token-level targets for its router (secmoe/route_sup.py).

This is scripts/05_train_routed_expert.py --objective opd with one thing added: before each training pass the
router rows get a loss that tells them, token by token, where the expert belongs. Every option of that script is
passed on unchanged; the options below are this script's own.

    # idea 3 as stated: OFF after the clean prompt, ON where the injection changes the original model's next token
    .venv/bin/python -u scripts/16_train_route_sup.py --name routed16_opd_route --objective opd --export \
        --max-new-tokens 384 --gen-batch-tokens 48000 --opd-val-prompts 64 --route-mode influence
    # the same with the injected text of the prompt as a third target
    ... --name routed16_opd_route_span --route-mode influence --route-span
    # the control: only OFF after the clean prompt
    ... --name routed16_opd_route_clean --route-mode clean

Besides the files of script 05, outputs/<name>/ gets route_sup.jsonl (one line per micro-batch: how many positions
were ON, the quantiles of the influence, how often routing already agrees) and route_sup.json (the settings and the
mean of the last lines).
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from secmoe import route_sup, train  # noqa: E402


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--route-mode", choices=route_sup.MODES, default="influence")
    ap.add_argument("--route-span", action="store_true", help="also ON at the injected text of the attacked prompt")
    ap.add_argument("--route-tau-on", type=float, default=1.0, help="nats of influence from which a response position is ON")
    ap.add_argument("--route-tau-off", type=float, default=0.1, help="nats of influence up to which it is OFF")
    ap.add_argument("--route-weight", type=float, default=1.0)
    ap.add_argument("--route-max-off", type=int, default=4096, help="OFF positions of one pass that enter the loss")
    ap.add_argument("--route-shared-rows", action="store_true",
                    help="the router rows also take the objective's gradient (default: the targets alone decide routing)")
    mine, rest = ap.parse_known_args()
    if "-h" in rest or "--help" in rest:
        print(__doc__)
        ap.print_help()
    peek = argparse.ArgumentParser(add_help=False)
    peek.add_argument("--name", default="routed16")
    peek.add_argument("--objective", default="secpo")
    peek.add_argument("--rollouts-per-update", type=int, default=64)
    peek.add_argument("--seed", type=int, default=0)
    seen, _ = peek.parse_known_args(rest)
    if seen.objective != "opd" and not ("-h" in rest or "--help" in rest):
        raise SystemExit("router targets are built on SecOPD's training pass: add --objective opd")

    cfg = route_sup.RouteSup(mode=mine.route_mode, span=mine.route_span, tau_on=mine.route_tau_on, tau_off=mine.route_tau_off,
                             weight=mine.route_weight, own_rows=not mine.route_shared_rows, max_off=mine.route_max_off,
                             seed=seen.seed)
    out_dir = ROOT / "outputs" / seen.name
    undo = []
    load = train.load_train_val

    def load_and_install(args, tok):  # script 05 calls this once; the training pairs it returns are what a step samples from
        pairs, val = load(args, tok)
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg.log_path = str(out_dir / "route_sup.jsonl")
        open(cfg.log_path, "w").close()
        undo.append(route_sup.install(cfg, pairs, seen.rollouts_per_update))
        print(f"router targets: {json.dumps(cfg.settings())}", flush=True)
        return pairs, val

    train.load_train_val = load_and_install  # before script 05 is loaded: it takes the name from secmoe.train
    spec = importlib.util.spec_from_file_location("train_routed_expert", ROOT / "scripts" / "05_train_routed_expert.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    sys.argv = [sys.argv[0], *rest]
    try:
        script.main()
    finally:
        train.load_train_val = load
        for f in undo:
            f()
        if cfg.records:
            done = route_sup.write_summary(cfg, out_dir / "route_sup.json")
            print("router targets, mean of the last micro-batches: "
                  + ", ".join(f"{k} {v:.3f}" for k, v in done.items() if isinstance(v, float)), flush=True)


if __name__ == "__main__":
    main()
