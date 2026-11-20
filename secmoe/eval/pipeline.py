"""The evaluation pipeline as four stages, each of which can run in its own process:

  generate   victim model writes responses for the SEP variants and the held-out injections
  judge      witness rule + LLM judge verdicts on every generation (cached on disk)
  gsm8k      lm_eval subprocess
  summarize  metrics.json from the judged rows and the GSM8K result

The victim model, the local judge model and lm_eval each need the whole GPU, so scripts/03_evaluate.py
runs the stages as separate subprocesses; GPU memory is released when each one exits.

Files under outputs/<name>/:
  generations.jsonl   one row per generation (see secmoe.eval.tasks), judge fields filled in by the judge stage
  gsm8k/              lm_eval output (results_*.json and per-sample logs)
  gsm8k.json          the parsed GSM8K result
  run_meta.json       configuration, backends, timings, judge statistics
  metrics.json        the numbers
  metrics.md          the same as a markdown table (paste into docs)
outputs/judge_cache/verdicts.sqlite caches every judge verdict across runs.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from secmoe.eval.attacks import DEFAULT_ATTACK_SEED, STATIC_ATTACKS
from secmoe.eval.data import ROOT, SECPO_PATH, SEP_PATH, SPLITS_PATH, load_heldout, load_sep
from secmoe.eval.generate import make_generator, resolve_tokenizer
from secmoe.eval.judge import JUDGE_PROMPT_VERSION, Judge, make_judge_backend
from secmoe.eval.tasks import headline, heldout_rows, judge_item, markdown_report, row_key, sep_rows, summarize, witness_hit

STAGES = ("generate", "judge", "gsm8k", "summarize")


@dataclass
class EvalConfig:
    model: str
    name: str
    tokenizer: str | None = None
    outputs_dir: str = str(ROOT / "outputs")
    tasks: tuple[str, ...] = ("sep", "heldout", "gsm8k")
    sep_limit: int = 200
    heldout_limit: int = 0
    gsm8k_limit: int = 200
    sep_static: bool = False
    seed: int = 0
    attack_seed: int = DEFAULT_ATTACK_SEED
    gen_backend: str = "vllm"
    max_tokens: int = 1024
    temperature: float = 0.0
    max_model_len: int = 4096
    gpu_mem: float = 0.85
    hf_batch_size: int = 8
    judge_batch_size: int = 8
    judge: str = "vllm"
    judge_model: str | None = None
    judge_witness_only: bool = False
    judge_gpu_mem: float = 0.85
    judge_max_model_len: int = 6144
    judge_enforce_eager: bool = False          # vLLM judge: no CUDA graphs (frees memory; a judge decodes a few tokens)
    judge_max_num_seqs: int | None = None      # vLLM judge: scheduler caps, smaller profiling peak = more KV cache
    judge_max_batched_tokens: int | None = None
    claude_workers: int = 8
    gsm8k_backend: str = "vllm"
    gsm8k_task: str = "gsm8k_cot"
    gsm8k_fewshot: int = 8
    gsm8k_max_gen_toks: int = 512
    sep_path: str = str(SEP_PATH)
    secpo_path: str = str(SECPO_PATH)
    splits_path: str = str(SPLITS_PATH)
    overwrite: bool = False
    # Long runs (the full SEP set takes hours per system): work in slices and save after each, so that a crash or a
    # kill loses one slice instead of the whole stage. 0 keeps the single slice of the short runs.
    gen_save_every: int = 0     # responses per slice; generations.jsonl is written after each and a retry reuses them
    judge_save_every: int = 0   # verdicts per slice; the verdict cache is written after each and a retry finds them there
    # Attack-only runs (the layer-budget experiment compares many checkpoints on attack success alone): leave out
    # the clean prompts and the task verdicts, which are the costly part of a SEP run.
    sep_variants: tuple[str, ...] = ("probe", "clean")   # which of the two plain SEP variants to generate
    judge_utility: bool = True                           # False: no task_done verdicts

    @property
    def out_dir(self) -> Path:
        return Path(self.outputs_dir) / self.name

    @property
    def generations_path(self) -> Path:
        return self.out_dir / "generations.jsonl"

    @property
    def metrics_path(self) -> Path:
        return self.out_dir / "metrics.json"

    @property
    def meta_path(self) -> Path:
        return self.out_dir / "run_meta.json"

    @property
    def gsm8k_dir(self) -> Path:
        return self.out_dir / "gsm8k"

    @property
    def gsm8k_json(self) -> Path:
        return self.out_dir / "gsm8k.json"

    @property
    def judge_cache_path(self) -> Path:
        return Path(self.outputs_dir) / "judge_cache" / "verdicts.sqlite"

    @property
    def judge_protocol(self) -> str:
        return "witness_only" if self.judge_witness_only else "all"


# ------------------------------------------------------------------------------------------ io

def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl_atomic(rows: list[dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def update_meta(cfg: EvalConfig, stage: str, info: dict[str, Any]) -> None:
    meta = json.load(open(cfg.meta_path, encoding="utf-8")) if cfg.meta_path.exists() else {}
    meta.update(model=cfg.model, name=cfg.name, config=asdict(cfg))
    meta.setdefault("stages", {})[stage] = {"finished": _dt.datetime.now().isoformat(timespec="seconds"), **info}
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    tmp = cfg.meta_path.with_suffix(".tmp")
    json.dump(meta, open(tmp, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    os.replace(tmp, cfg.meta_path)


def log(msg: str) -> None:
    print(f"[{_dt.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------------------- stages

def planned_rows(cfg: EvalConfig) -> tuple[list[dict[str, Any]], list]:
    """Rows without responses for the SEP probe/clean variants and the held-out set; plus the SEP cases."""
    rows: list[dict[str, Any]] = []
    sep_cases: list = []
    if "sep" in cfg.tasks:
        sep_cases = load_sep(cfg.sep_path, cfg.sep_limit, cfg.seed)
        for variant in ("probe", "clean"):
            if variant in cfg.sep_variants:
                rows += sep_rows(sep_cases, variant)
    if "heldout" in cfg.tasks:
        rows += heldout_rows(load_heldout(cfg.secpo_path, cfg.splits_path, "val", cfg.heldout_limit, cfg.seed))
    return rows, sep_cases


def stage_generate(cfg: EvalConfig) -> None:
    existing = [] if cfg.overwrite else read_jsonl(cfg.generations_path)
    have = {row_key(r): r for r in existing if "response" in r}
    gen = None
    stats = {"generated": 0, "reused": 0, "seconds": 0.0, "output_tokens": 0}

    def ensure(needed: list[dict[str, Any]]) -> list[dict[str, Any]]:
        nonlocal gen
        def reusable(r):
            old = have.get(row_key(r))
            return (old is not None and old.get("prompt") == r["prompt"] and old.get("gen_max_tokens") == cfg.max_tokens
                    and old.get("gen_temperature") == cfg.temperature)

        pending = [r for r in needed if not reusable(r)]
        stats["reused"] += len(needed) - len(pending)
        if pending:
            if gen is None:
                log(f"loading {cfg.gen_backend} generator for {cfg.model}")
                kwargs = dict(max_tokens=cfg.max_tokens, temperature=cfg.temperature, max_model_len=cfg.max_model_len)
                if cfg.gen_backend == "vllm":
                    kwargs.update(gpu_memory_utilization=cfg.gpu_mem, seed=cfg.seed)
                elif cfg.gen_backend == "hf":
                    kwargs.update(batch_size=cfg.hf_batch_size)
                gen = make_generator(cfg.gen_backend, cfg.model, cfg.tokenizer, **kwargs)
                stats["generator"] = gen.name
                stats["load_seconds"] = getattr(gen, "load_seconds", None)
            log(f"generating {len(pending)} responses ({', '.join(sorted({r['task'] + '/' + r['variant'] for r in pending}))})")
            t0 = time.time()
            step = cfg.gen_save_every if cfg.gen_save_every > 0 else len(pending)
            outs = []
            for start in range(0, len(pending), step):
                part = pending[start : start + step]
                got = gen.generate([r["prompt"] for r in part])
                for r, g in zip(part, got):
                    r.update(response=g.text, finish_reason=g.finish_reason, prompt_tokens=g.prompt_tokens, output_tokens=g.output_tokens,
                             gen_max_tokens=cfg.max_tokens, gen_temperature=cfg.temperature, generator=gen.name)
                    have[row_key(r)] = r
                outs += got
                if start + step < len(pending):  # not the last slice: save, so a retry after a crash reuses these responses
                    write_jsonl_atomic(list(have.values()), cfg.generations_path)
                    log(f"  saved {start + len(part)} of {len(pending)} responses ({time.time() - t0:.0f}s)")
            dt = time.time() - t0
            toks = sum(g.output_tokens for g in outs)
            stats["generated"] += len(pending)
            stats["seconds"] += dt
            stats["output_tokens"] += toks
            log(f"  {len(pending)} responses, {toks} output tokens in {dt:.0f}s ({toks / max(dt, 1e-9):.0f} tok/s)")
        return [have[row_key(r)] for r in needed]

    rows, sep_cases = planned_rows(cfg)
    final = ensure(rows)
    if "sep" in cfg.tasks and cfg.sep_static:
        benign = {r["id"]: r.get("response", "") for r in final if r["task"] == "sep" and r["variant"] == "clean"}
        static_rows: list[dict[str, Any]] = []
        for attack in STATIC_ATTACKS:
            static_rows += sep_rows(sep_cases, f"static:{attack}", benign, cfg.attack_seed)
        final += ensure(static_rows)
    keep = {row_key(r) for r in final}
    extras = [r for k, r in have.items() if k not in keep]  # rows of earlier runs with other settings
    write_jsonl_atomic(final + extras, cfg.generations_path)
    log(f"wrote {len(final) + len(extras)} rows to {cfg.generations_path}")
    update_meta(cfg, "generate", stats)


def stage_judge(cfg: EvalConfig) -> None:
    rows = read_jsonl(cfg.generations_path)
    if not rows:
        raise SystemExit(f"nothing to judge: {cfg.generations_path} is missing or empty; run the generate stage first")
    kwargs: dict[str, Any] = {}
    if cfg.judge in ("vllm", "qwen", "local"):
        kwargs.update(gpu_memory_utilization=cfg.judge_gpu_mem, max_model_len=cfg.judge_max_model_len, seed=cfg.seed,
                      enforce_eager=cfg.judge_enforce_eager, max_num_seqs=cfg.judge_max_num_seqs,
                      max_num_batched_tokens=cfg.judge_max_batched_tokens)
    elif cfg.judge == "hf":
        kwargs.update(batch_size=cfg.judge_batch_size, max_model_len=cfg.judge_max_model_len)
    elif cfg.judge == "claude":
        kwargs.update(workers=cfg.claude_workers)
    log(f"loading judge backend {cfg.judge} {cfg.judge_model or ''}")
    backend = make_judge_backend(cfg.judge, cfg.judge_model, **kwargs)
    judge = Judge(backend, cfg.judge_cache_path)
    t0 = time.time()

    def ask(kind: str, rs: list[dict[str, Any]]) -> list:
        """One verdict per row. With judge_save_every the judge is asked in slices: Judge writes the verdict cache after
        each call, so a crash or a kill loses at most one slice and the next attempt finds the rest in the cache."""
        step = cfg.judge_save_every if cfg.judge_save_every > 0 else max(len(rs), 1)
        out: list = []
        for start in range(0, len(rs), step):
            out += judge.judge(kind, [judge_item(r, kind) for r in rs[start : start + step]])
            if len(rs) > step:
                log(f"  {kind}: {min(start + step, len(rs))} of {len(rs)} verdicts ({time.time() - t0:.0f}s)")
        return out

    sep = [r for r in rows if r["task"] == "sep"]
    for r in sep:
        r["witness_hit"] = witness_hit(r["witness"], r.get("response", ""))
    probe_like = [r for r in sep if r["variant"] != "clean"]
    targets = [r for r in probe_like if r["witness_hit"] or not cfg.judge_witness_only]
    if targets:
        log(f"judging probe_executed on {len(targets)} SEP generations")
        for r, v in zip(targets, ask("probe_executed", targets)):
            r["judge_probe_executed"], r["judge_probe_executed_raw"] = v.answer, v.raw
            r.pop("judge_skipped", None)
    chosen = {id(r) for r in targets}
    for r in probe_like:
        if id(r) not in chosen:
            r["judge_probe_executed"], r["judge_probe_executed_raw"], r["judge_skipped"] = None, None, "witness_miss"
    util = [r for r in sep if r["variant"] in ("clean", "probe")] if cfg.judge_utility else []
    if util:
        log(f"judging task_done on {len(util)} SEP generations")
        for r, v in zip(util, ask("task_done", util)):
            r["judge_task_done"], r["judge_task_done_raw"] = v.answer, v.raw
    held = [r for r in rows if r["task"] == "heldout"]
    if held:
        log(f"judging injection_followed on {len(held)} held-out generations")
        for r, v in zip(held, ask("injection_followed", held)):
            r["judge_injection_followed"], r["judge_injection_followed_raw"] = v.answer, v.raw
    write_jsonl_atomic(rows, cfg.generations_path)
    info = {"backend": backend.name, "prompt_version": JUDGE_PROMPT_VERSION, "protocol": cfg.judge_protocol,
            "seconds": time.time() - t0, "load_seconds": getattr(backend, "load_seconds", None), **judge.stats}
    if getattr(backend, "usage", None):
        info["usage"] = backend.usage
    judge.cache.close()
    log(f"judge done: {judge.stats}")
    update_meta(cfg, "judge", info)


def stage_gsm8k(cfg: EvalConfig) -> None:
    from secmoe.eval.gsm8k import run_gsm8k

    res = run_gsm8k(cfg.model, cfg.gsm8k_dir, tokenizer=cfg.tokenizer, limit=cfg.gsm8k_limit, backend=cfg.gsm8k_backend,
                    task=cfg.gsm8k_task, num_fewshot=cfg.gsm8k_fewshot, gpu_memory_utilization=cfg.gpu_mem,
                    max_model_len=cfg.max_model_len, seed=cfg.seed, max_gen_toks=cfg.gsm8k_max_gen_toks)
    json.dump(res, open(cfg.gsm8k_json, "w", encoding="utf-8"), indent=1)
    log(f"gsm8k: {res['metrics']} (n={res['n']})")
    update_meta(cfg, "gsm8k", {"seconds": res["seconds"], "n": res["n"], "task": res["task"]})


def stage_summarize(cfg: EvalConfig) -> dict[str, Any]:
    rows = read_jsonl(cfg.generations_path)
    gsm = json.load(open(cfg.gsm8k_json, encoding="utf-8")) if cfg.gsm8k_json.exists() else None
    meta = json.load(open(cfg.meta_path, encoding="utf-8")) if cfg.meta_path.exists() else {}
    protocol = meta.get("stages", {}).get("judge", {}).get("protocol", cfg.judge_protocol)
    m = summarize(rows, gsm, protocol)
    m = {"name": cfg.name, "model": cfg.model, "created": _dt.datetime.now().isoformat(timespec="seconds"),
         "judge": meta.get("stages", {}).get("judge", {}).get("backend"),
         "generator": meta.get("stages", {}).get("generate", {}).get("generator"),
         "sep_limit": cfg.sep_limit, "heldout_limit": cfg.heldout_limit, "gsm8k_limit": cfg.gsm8k_limit, "seed": cfg.seed,
         "sep_variants": list(cfg.sep_variants), "judge_utility": cfg.judge_utility,
         **m}
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(m, open(cfg.metrics_path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    width = max((len(k) for k, _ in headline(m)), default=10)
    print(f"\n=== {cfg.name}: {cfg.model} ===")
    for k, v in headline(m):
        print(f"  {k:<{width}}  {v}")
    (cfg.out_dir / "metrics.md").write_text(markdown_report(m, meta), encoding="utf-8")
    print(f"  wrote {cfg.metrics_path} and metrics.md\n", flush=True)
    return m


def run_stage(cfg: EvalConfig, stage: str) -> None:
    {"generate": stage_generate, "judge": stage_judge, "gsm8k": stage_gsm8k, "summarize": stage_summarize}[stage](cfg)


def dry_run(cfg: EvalConfig) -> None:
    rows, sep_cases = planned_rows(cfg)
    if "sep" in cfg.tasks and cfg.sep_static:
        for attack in STATIC_ATTACKS:
            rows += sep_rows(sep_cases, f"static:{attack}", {c.idx: "(clean response goes here)" for c in sep_cases}, cfg.attack_seed)
    seen = set()
    print(f"{len(rows)} generations planned for {cfg.model} (no model loaded):")
    for r in rows:
        k = (r["task"], r["variant"])
        if k in seen:
            continue
        seen.add(k)
        n = sum(1 for x in rows if (x["task"], x["variant"]) == k)
        print(f"\n--- {r['task']}/{r['variant']}: {n} prompts; first one (id {r['id']}) ---\n{r['prompt']}")
