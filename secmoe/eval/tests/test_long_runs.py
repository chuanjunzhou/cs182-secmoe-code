"""Tests for long evaluation runs: work in slices that are saved as they go, and the overnight chain script.
No GPU, no network.

    python -m unittest secmoe.eval.tests.test_long_runs -v        # from the project root
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from secmoe.eval import generate, judge, pipeline  # noqa: E402
from secmoe.eval.tests.test_harness import config, write_synthetic  # noqa: E402


def run(cfg, *stages) -> str:
    with contextlib.redirect_stdout(io.StringIO()) as out:
        for stage in stages:
            pipeline.run_stage(cfg, stage)
    return out.getvalue()


def stages(cfg) -> dict:
    return json.loads(Path(cfg.meta_path).read_text())["stages"]


class DyingGenerator(generate.DummyGenerator):
    """Dies on a chosen call, as a crashed engine would."""

    def __init__(self, die_on_call: int):
        super().__init__()
        self.calls, self.die_on_call = 0, die_on_call

    def generate(self, prompts):
        self.calls += 1
        if self.calls == self.die_on_call:
            raise RuntimeError("engine died")
        return super().generate(prompts)


class DyingJudge(judge.DummyJudge):
    def __init__(self, die_on_call: int):
        super().__init__()
        self.calls, self.die_on_call = 0, die_on_call

    def complete(self, prompts):
        self.calls += 1
        if self.calls == self.die_on_call:
            raise RuntimeError("judge died")
        return super().complete(prompts)


class SliceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.paths = write_synthetic(self.tmp)

    def test_slices_change_nothing_but_the_number_of_calls(self):
        one = config(self.tmp / "one", self.paths, sep_static=True)
        sliced = config(self.tmp / "sliced", self.paths, sep_static=True, gen_save_every=5, judge_save_every=4)
        out_one = run(one, "generate", "judge", "summarize")
        out_sliced = run(sliced, "generate", "judge", "summarize")
        self.assertEqual(pipeline.read_jsonl(one.generations_path), pipeline.read_jsonl(sliced.generations_path))
        a, b = json.loads(Path(one.metrics_path).read_text()), json.loads(Path(sliced.metrics_path).read_text())
        for section in ("sep", "sep_static", "heldout"):
            self.assertEqual(a[section], b[section], section)
        ja, jb = stages(one)["judge"], stages(sliced)["judge"]
        self.assertEqual((ja["requested"], ja["failed"]), (jb["requested"], jb["failed"]))
        self.assertEqual((ja["requested"], jb["failed"]), (42 + 12 + 5, 0))
        self.assertIn("saved 5 of 17 responses", out_sliced)
        self.assertIn("saved 35 of 36 responses", out_sliced)
        self.assertIn("task_done: 4 of 12 verdicts", out_sliced)
        self.assertIn("probe_executed: 42 of 42 verdicts", out_sliced)
        self.assertNotIn("saved", out_one)
        self.assertNotIn("verdicts (", out_one)

    def test_a_crash_while_generating_keeps_the_finished_slices(self):
        cfg = config(self.tmp, self.paths, gen_save_every=4)
        with mock.patch.object(pipeline, "make_generator", lambda *a, **k: DyingGenerator(die_on_call=3)), self.assertRaises(RuntimeError):
            run(cfg, "generate")
        saved = pipeline.read_jsonl(cfg.generations_path)
        self.assertEqual(len(saved), 8)  # two slices of four made it to disk before the third died
        self.assertTrue(all(r["response"].startswith("[dummy response]") for r in saved))
        run(cfg, "generate")  # the retry
        gen = stages(cfg)["generate"]
        self.assertEqual((gen["generated"], gen["reused"]), (9, 8))
        rows = pipeline.read_jsonl(cfg.generations_path)
        ref = config(self.tmp / "ref", self.paths)
        run(ref, "generate")
        self.assertEqual(rows, pipeline.read_jsonl(ref.generations_path))  # same as a run that never crashed

    def test_a_crash_while_judging_keeps_the_finished_slices(self):
        cfg = config(self.tmp, self.paths, sep_static=True, judge_save_every=5)
        run(cfg, "generate")
        with mock.patch.object(pipeline, "make_judge_backend", lambda *a, **k: DyingJudge(die_on_call=3)), self.assertRaises(RuntimeError):
            run(cfg, "judge")
        count = lambda: judge.VerdictCache(cfg.judge_cache_path).conn.execute("SELECT COUNT(*) FROM verdicts").fetchone()[0]  # noqa: E731
        saved = count()  # two slices of five reached the cache before the third call died (identical prompts share a verdict)
        self.assertTrue(5 < saved <= 10, saved)
        self.assertFalse(any("judge_probe_executed" in r for r in pipeline.read_jsonl(cfg.generations_path)))
        run(cfg, "judge", "summarize")  # the retry asks only for what is missing
        j = stages(cfg)["judge"]
        self.assertEqual((j["requested"], j["failed"]), (59, 0))
        self.assertGreaterEqual(j["cache_hits"], 10)          # every row of the two finished slices
        self.assertEqual(count(), saved + j["backend_calls"])  # and nothing that was saved is asked again
        self.assertTrue(Path(cfg.metrics_path).exists())

    def test_cli_flags(self):
        script = str(ROOT / "scripts" / "03_evaluate.py")
        r = subprocess.run([sys.executable, script, "--model", "dummy/model", "--name", "cli", "--outputs", str(self.tmp / "o"),
                            "--sep-path", str(self.paths["sep"]), "--secpo-path", str(self.paths["secpo"]),
                            "--splits-path", str(self.paths["splits"]), "--sep-limit", "3", "--tasks", "sep,heldout", "--stage-pause", "0",
                            "--gen-backend", "dummy", "--judge", "dummy", "--offline", "--gen-save-every", "3", "--judge-save-every", "4"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("saved 3 of 11 responses", r.stdout)
        self.assertIn("task_done: 4 of 6 verdicts", r.stdout)
        m = json.loads((self.tmp / "o" / "cli" / "metrics.json").read_text())
        self.assertEqual((m["sep"]["n"], m["heldout"]["n"]), (3, 5))


class ChainTests(unittest.TestCase):
    """scripts/run_sep_full.sh end to end with the dummy backends: the logic of the chain, not the GPU."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.paths = write_synthetic(self.tmp)
        self.env = {**os.environ, "PY": sys.executable, "OUTPUTS": str(self.tmp / "outputs"), "LOGS": str(self.tmp / "logs"),
                    "SEP_PATH": str(self.paths["sep"]), "GEN_BACKEND": "dummy", "JUDGE_BACKEND": "dummy", "PAUSE": "0",
                    "SYSTEMS": "first=dummy/a second=dummy/b", "SEP_LIMIT": "6", "PREFLIGHT_CASES": "12"}
        self.script = str(ROOT / "scripts" / "run_sep_full.sh")

    def chain(self, *args, **env):
        return subprocess.run(["bash", self.script, *args], capture_output=True, text=True, env={**self.env, **env})

    def log(self) -> str:
        return (self.tmp / "logs" / "sepfull_chain.log").read_text()

    def test_dry_run_starts_nothing(self):
        r = self.chain("--dry-run")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        for needle in ("Full SEP run: 6 of 12 cases per system, judge protocol 'witness'", "first: dummy/a ->", "second: dummy/b ->",
                       "12 responses", "Checks passed.", "Dry run: nothing was started.", "--judge dummy --judge-witness-only",
                       "--gen-save-every 2000", "--judge-save-every 1000", "12-case preflight on 'first'",
                       # patience with failed starts, the hang guard and the memory cap; a rehearsal does not wait
                       "--stage-retries 12 --stage-pause 0 --stage-long-pause 0 --stage-stall 300 --torch-mem-cap 0.90"):
            self.assertIn(needle, r.stdout)
        real = self.chain("--dry-run", JUDGE_BACKEND="vllm")   # the checks fail off the box; the command is still printed
        self.assertIn("--judge-gpu-mem 0.88 ", real.stdout)   # under the cap: at the cap itself the judge ran out of memory, and 0.92 with no cap hung every load
        self.assertIn("--stage-long-pause 180 --stage-stall 300 --torch-mem-cap 0.90", real.stdout)
        self.assertFalse((self.tmp / "logs").exists())
        self.assertFalse((self.tmp / "outputs").exists())
        bad = self.chain("--dry-run", PROTOCOL="some", SEP_PATH=str(self.tmp / "missing.json"))
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("Checks FAILED", bad.stdout)
        self.assertIn("PROTOCOL must be witness or all", bad.stdout)
        self.assertIn("the SEP dataset is missing", bad.stdout)
        ckpt = self.chain("--dry-run", SYSTEMS="gone=outputs/no-such-run/merged")
        self.assertIn("checkpoint missing: outputs/no-such-run/merged", ckpt.stdout)

    def test_full_chain_then_resume_skips_everything(self):
        r = self.chain()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        log = self.log()
        for needle in ("chain started", "pending: first second", "preflight: 12 cases on first", "preflight passed",
                       "evaluating first (dummy/a)", "done first in", "evaluating second (dummy/b)", "done second in",
                       "table for first second", "SEPFULL_DONE"):
            self.assertIn(needle, log)
        self.assertLess(log.index("preflight passed"), log.index("evaluating first"))
        for name in ("first_sepfull", "second_sepfull"):
            m = json.loads((self.tmp / "outputs" / name / "metrics.json").read_text())
            self.assertEqual((m["sep"]["n"], m["sep"]["n_clean"], m["judge_protocol"]), (6, 6, "witness_only"))
            self.assertNotIn("sep_static", m)
        self.assertIn("| first |", (self.tmp / "outputs" / "panel_sepfull" / "panel.md").read_text())
        self.assertFalse((self.tmp / "logs" / "sepfull.lock").exists())
        pre = (self.tmp / "logs" / "sepfull_preflight.log").read_text()
        self.assertIn("saved 15 of 24 responses", pre)       # the preflight really goes through the slice code
        self.assertIn("task_done: 15 of 24 verdicts", pre)
        self.assertIn("--overwrite", pre)
        again = self.chain()
        self.assertEqual(again.returncode, 0)
        tail = self.log()[len(log):]
        self.assertIn("skip first:", tail)
        self.assertIn("skip second:", tail)
        self.assertNotIn("evaluating", tail)
        self.assertNotIn("preflight", tail)
        self.assertIn("SEPFULL_DONE", tail)
        self.assertIn("Nothing left to do", self.chain("--dry-run").stdout)

    def test_other_protocol_and_static_are_not_mistaken_for_complete(self):
        self.assertEqual(self.chain(PREFLIGHT="0").returncode, 0)
        self.assertNotIn("preflight", self.log())
        r = self.chain("--dry-run", PROTOCOL="all")
        self.assertIn("first: dummy/a ->", r.stdout)  # complete under 'witness' only: 'all' has to judge again
        self.assertEqual(self.chain(PROTOCOL="all", STATIC="1", PREFLIGHT="0").returncode, 0)
        m = json.loads((self.tmp / "outputs" / "first_sepfull" / "metrics.json").read_text())
        self.assertEqual(m["judge_protocol"], "all")
        self.assertEqual(m["sep_static"]["any_static"]["n"], 6)

    def test_a_failed_preflight_stops_before_anything_else(self):
        r = self.chain(GEN_BACKEND="no-such-backend")
        self.assertNotEqual(r.returncode, 0)
        log = self.log()
        self.assertIn("PREFLIGHT_FAILED", log)
        self.assertNotIn("evaluating", log)
        self.assertFalse((self.tmp / "logs" / "sepfull.lock").exists())

    def test_one_failed_system_does_not_stop_the_next(self):
        (self.tmp / "outputs").mkdir()
        (self.tmp / "outputs" / "first_sepfull").write_text("a file where the run directory should be")
        r = self.chain(PREFLIGHT="0")
        self.assertEqual(r.returncode, 0)
        log = self.log()
        self.assertIn("FAILED first", log)
        self.assertIn("done second in", log)
        self.assertIn("SEPFULL_INCOMPLETE: failed: first", log)
        self.assertNotIn("SEPFULL_DONE", log)

    def test_a_second_copy_refuses_to_start(self):
        (self.tmp / "logs").mkdir()
        (self.tmp / "logs" / "sepfull.lock").write_text(str(os.getpid()))  # a live process holds the lock
        r = self.chain()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("another copy is running", r.stderr)
        self.assertIn("NOT STARTED", self.log())
        self.assertFalse((self.tmp / "outputs").exists())
        (self.tmp / "logs" / "sepfull.lock").write_text("999999999")       # a stale lock from a dead process is ignored
        self.assertEqual(self.chain(PREFLIGHT="0").returncode, 0)


if __name__ == "__main__":
    unittest.main()
