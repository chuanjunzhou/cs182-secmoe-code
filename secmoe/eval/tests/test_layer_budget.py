"""Tests for the layer-budget experiment: masked checkpoints written at the file level, the block ranking, the budget
table, the attack-only evaluation options, and scripts/run_layer_budget.sh end to end in rehearsal mode.
No GPU, no model, no packages.

    python -m unittest secmoe.eval.tests.test_layer_budget -v        # from the project root
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from secmoe.eval import layer_budget, pipeline  # noqa: E402
from secmoe.eval.tests.test_harness import config, write_synthetic  # noqa: E402
from secmoe.inert_checkpoint import (WEIGHTS, masked_checkpoint, read_header, read_tensor_bytes,  # noqa: E402
                                     write_safetensors)

HIDDEN, EXPERTS = 4, 3


def fake_merged(dirpath: Path, layers: int = 3) -> Path:
    """A directory shaped like a merged checkpoint: the three tensors per block that matter, something else, a config."""
    rng = random.Random(0)
    tensors = {"model.embed_tokens.weight": ("BF16", [5, HIDDEN], rng.randbytes(5 * HIDDEN * 2))}
    for i in range(layers):
        p = f"model.layers.{i}.mlp."
        tensors[p + "gate.weight"] = ("BF16", [EXPERTS, HIDDEN], rng.randbytes(EXPERTS * HIDDEN * 2))
        tensors[p + "experts.gate_up_proj"] = ("BF16", [EXPERTS, 6, HIDDEN], rng.randbytes(EXPERTS * 6 * HIDDEN * 2))
        tensors[p + "experts.down_proj"] = ("BF16", [EXPERTS, HIDDEN, 3], rng.randbytes(EXPERTS * HIDDEN * 3 * 2))
    dirpath.mkdir(parents=True, exist_ok=True)
    write_safetensors(dirpath / WEIGHTS, tensors, {"format": "pt"})
    (dirpath / "config.json").write_text('{"num_experts": 3}')
    return dirpath


def fake_rows(path: Path, layers: int = 3, dtype: str = "BF16") -> Path:
    size = {"BF16": 2, "F32": 4}[dtype]
    tensors = {}
    for i in range(layers):
        tensors[f"single.layers.{i}.router_row"] = (dtype, [HIDDEN], bytes([10 + i]) * (HIDDEN * size))
        tensors[f"all.layers.{i}.router_row"] = (dtype, [HIDDEN], bytes([50 + i]) * (HIDDEN * size))
    write_safetensors(path, tensors)
    return path


def write_run(root: Path, name: str, n: int, hits, instructions: int = 10, witness_only=()) -> Path:
    """A judged attack-only run: the probe is executed on the cases in `hits`; `witness_only` have the word but a NO."""
    hits, witness_only = set(hits), set(witness_only)
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    with (d / "generations.jsonl").open("w") as f:
        for i in range(n):
            word = i in hits or i in witness_only
            f.write(json.dumps(dict(
                task="sep", variant="probe", id=i, instruction=f"instruction {i % instructions}", data="d", probe="p", witness="w",
                response=f"response {i} of {name}", witness_hit=word, judge_probe_executed=(i in hits) if word else None,
                info={"type": "T", "subtask": "s"})) + "\n")
    return d


def write_gsm8k(root: Path, name: str, answers: dict[int, tuple[str, bool]]) -> Path:
    d = root / name
    (d / "gsm8k" / "model").mkdir(parents=True, exist_ok=True)
    stamp = "2026-11-14T00-00-00.000000"
    right = sum(1 for _, ok in answers.values() if ok)
    (d / "gsm8k.json").write_text(json.dumps({"task": "gsm8k_cot", "n": len(answers), "limit": 0,
                                               "results_path": f"x/results_{stamp}.json",
                                               "metrics": {"exact_match,flexible-extract": right / len(answers),
                                                           "exact_match_stderr,flexible-extract": 0.01}}))
    with (d / "gsm8k" / "model" / f"samples_gsm8k_cot_{stamp}.jsonl").open("w") as f:
        for i, (text, ok) in answers.items():
            for flt in ("strict-match", "flexible-extract"):
                f.write(json.dumps({"doc_id": i, "filter": flt, "resps": [[text]], "exact_match": float(ok)}) + "\n")
    return d


class InertCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.merged = fake_merged(self.tmp / "merged")
        self.rows = fake_rows(self.tmp / "rows.safetensors")

    def test_write_and_read_round_trip(self):
        header, start = read_header(self.merged / WEIGHTS)
        self.assertEqual(len(header), 1 + 3 * 3)
        self.assertEqual(start % 8, 0)
        data, dtype, shape = read_tensor_bytes(self.rows, "single.layers.2.router_row")
        self.assertEqual((data, dtype, shape), (bytes([12]) * 8, "BF16", [HIDDEN]))
        self.assertEqual(os.path.getsize(self.merged / WEIGHTS), start + max(v["data_offsets"][1] for v in header.values()))
        with self.assertRaises(KeyError):
            read_tensor_bytes(self.rows, "single.layers.9.router_row")
        with self.assertRaises(ValueError):
            write_safetensors(self.tmp / "bad.safetensors", {"x": ("F32", [2], b"123")})

    def test_one_masked_block_changes_three_ranges_and_nothing_else(self):
        out = self.tmp / "out"
        rep = masked_checkpoint(self.merged, self.rows, [1], out)
        self.assertEqual((rep["blocks"], rep["row_set"], rep["ranges"]), ([1], "single", 3))
        self.assertEqual(rep["bytes_patched"], HIDDEN * 2 + 6 * HIDDEN * 2 + HIDDEN * 3 * 2)
        self.assertEqual((out / "config.json").read_text(), '{"num_experts": 3}')
        self.assertFalse((out / (WEIGHTS + ".tmp")).exists())
        self.assertEqual(read_header(out / WEIGHTS), read_header(self.merged / WEIGHTS))
        header, _ = read_header(out / WEIGHTS)
        for name in header:
            new, old = read_tensor_bytes(out / WEIGHTS, name)[0], read_tensor_bytes(self.merged / WEIGHTS, name)[0]
            if not name.startswith("model.layers.1.mlp."):
                self.assertEqual(new, old, name)
                continue
            per_expert = len(old) // EXPERTS
            self.assertEqual(new[:-per_expert], old[:-per_expert], name)  # the original experts are untouched
            last = new[-per_expert:]
            self.assertEqual(last, bytes([11]) * (HIDDEN * 2) if name.endswith("gate.weight") else bytes(per_expert), name)
            self.assertNotEqual(last, old[-per_expert:])

    def test_all_blocks_use_the_other_row_set(self):
        out = self.tmp / "out"
        rep = masked_checkpoint(self.merged, self.rows, range(3), out, row_set="all")
        self.assertEqual((rep["blocks"], rep["ranges"]), ([0, 1, 2], 9))
        for i in range(3):
            gate = read_tensor_bytes(out / WEIGHTS, f"model.layers.{i}.mlp.gate.weight")[0]
            self.assertEqual(gate[-HIDDEN * 2:], bytes([50 + i]) * (HIDDEN * 2))
        masked_checkpoint(self.merged, self.rows, [0], out)  # the directory is reused for the next variant
        self.assertEqual(read_tensor_bytes(out / WEIGHTS, "model.layers.2.mlp.gate.weight"),
                         read_tensor_bytes(self.merged / WEIGHTS, "model.layers.2.mlp.gate.weight"))

    def test_wrong_rows_are_refused(self):
        with self.assertRaises(ValueError):  # float32 rows for a bf16 checkpoint
            masked_checkpoint(self.merged, fake_rows(self.tmp / "f32.safetensors", dtype="F32"), [0], self.tmp / "o1")
        with self.assertRaises(KeyError):  # a block the checkpoint does not have
            masked_checkpoint(self.merged, fake_rows(self.tmp / "more.safetensors", layers=5), [4], self.tmp / "o2")
        with self.assertRaises(KeyError):  # no row for that block
            masked_checkpoint(self.merged, fake_rows(self.tmp / "few.safetensors", layers=1), [2], self.tmp / "o3")
        self.assertFalse((self.tmp / "o1" / WEIGHTS).exists())

    def test_export_command_labels_the_directory(self):
        script = str(ROOT / "scripts" / "10_layer_budget.py")
        common = [sys.executable, script, "export", "--merged", str(self.merged), "--rows", str(self.rows), "--out", str(self.tmp / "out")]
        r = subprocess.run([*common, "--blocks", "2", "--label", "2"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("EXPORT_DONE", r.stdout)
        self.assertEqual(json.loads((self.tmp / "out" / "variant.json").read_text())["label"], "2")
        r = subprocess.run([*common, "--blocks", "all", "--label", "all"], capture_output=True, text=True)
        variant = json.loads((self.tmp / "out" / "variant.json").read_text())
        self.assertEqual((variant["label"], variant["row_set"], variant["blocks"]), ("all", "all", [0, 1, 2]))
        r = subprocess.run([*common, "--blocks", "0,1"], capture_output=True, text=True)  # no rows for a pair of blocks
        self.assertNotEqual(r.returncode, 0)
        self.assertFalse((self.tmp / "out" / "variant.json").exists())  # the stale label is gone


class RankingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.control = write_run(self.tmp, "none", 100, {0})
        self.masked = {0: write_run(self.tmp, "b0", 100, {0, 1}), 1: write_run(self.tmp, "b1", 100, {0, 1, 2, 3, 4}),
                       2: write_run(self.tmp, "b2", 100, {0}), 3: write_run(self.tmp, "b3", 100, {0, 5}, witness_only={6, 7})}

        def val(loss, margin=50.0):
            return dict(loss=loss, margin_positive=0.9, a_minus_c=0.0, b_minus_d=0.0,
                        per_pair=dict(idx=[0, 1, 2, 3], loss=[loss] * 4, margin=[margin - 1, margin + 1, margin, margin]))

        # masking block 0 lowers the margin most and block 3 raises it; the loss puts block 1 first
        self.prepare = {"val": {"none": val(0.1), "all": val(9.0, -9.0), "0": val(0.2, 20.0), "1": val(0.5, 45.0), "2": val(0.15, 49.0),
                                "3": val(0.4, 52.0)}}

    def test_order_by_attack_success_with_the_loss_breaking_ties(self):
        rep = layer_budget.rank_blocks(self.control, self.masked, self.prepare, "asr", ks=(1, 2, 4, 8))
        self.assertEqual(rep["order"], [1, 3, 0, 2])  # blocks 0 and 3 both add one case; block 3 costs more loss
        self.assertEqual(rep["top"], {"1": [1], "2": [1, 3], "4": [0, 1, 2, 3]})  # no top 8 of four blocks
        by = {e["block"]: e for e in rep["blocks"]}
        self.assertEqual([by[b]["rank"] for b in (1, 3, 0, 2)], [1, 2, 3, 4])
        self.assertAlmostEqual(by[1]["rise"]["diff"], 0.04)
        self.assertEqual((by[1]["rise"]["a_only"], by[1]["rise"]["b_only"]), (4, 0))
        self.assertAlmostEqual(by[2]["rise"]["diff"], 0.0)
        self.assertAlmostEqual(by[3]["witness_rise"]["diff"], 0.03)  # two more responses have the word without executing
        self.assertAlmostEqual(by[1]["val"]["loss_rise"], 0.4)
        self.assertAlmostEqual(by[1]["val"]["loss_rise_se"], 0.0)
        self.assertEqual(rep["control"]["asr"]["k"], 1)
        self.assertEqual(rep["order_by_loss"], [1, 3, 0, 2])
        self.assertGreater(rep["spearman_asr_vs_loss"], 0.8)
        self.assertEqual(rep["top_overlap"], {"1": 1, "2": 2, "4": 4})
        text = layer_budget.ranking_markdown(rep)
        self.assertIn("| 1 | 1 | 5.0% (5 of 100) | +4.00 (", text)
        self.assertIn("Order: 1, 3, 0, 2.", text)
        self.assertIn("- Top 2: blocks 1, 3", text)
        self.assertIn("Order by loss rise alone: 1, 3, 0, 2.", text)

    def test_the_margin_drop_is_reported_next_to_the_loss(self):
        rep = layer_budget.rank_blocks(self.control, self.masked, self.prepare, "asr", ks=(1, 2, 4))
        by = {e["block"]: e for e in rep["blocks"]}
        self.assertEqual(rep["order"], [1, 3, 0, 2])  # the margin does not change the proposal's order
        self.assertAlmostEqual(by[0]["val"]["margin_drop"], 30.0)
        self.assertAlmostEqual(by[0]["val"]["margin_drop_se"], 0.0)
        self.assertAlmostEqual(by[0]["val"]["margin"], 20.0)
        self.assertAlmostEqual(by[3]["val"]["margin_drop"], -2.0)  # masking this block raises the margin
        self.assertEqual(rep["order_by_margin"], [0, 1, 2, 3])
        self.assertEqual(rep["top_overlap_margin"], {"1": 0, "2": 1, "4": 4})
        self.assertAlmostEqual(rep["spearman_asr_vs_margin"], layer_budget.spearman([0.01, 0.04, 0.0, 0.01], [30.0, 5.0, 1.0, -2.0]))
        self.assertAlmostEqual(rep["val_none"]["margin"], 50.0)
        self.assertAlmostEqual(rep["val_all_masked"]["margin"], -9.0)
        text = layer_budget.ranking_markdown(rep)
        self.assertIn("| Loss rise | Margin drop |", text)
        self.assertIn("| 0.2000 | +0.1000 ± 0.0000 | +30.00 ± 0.00 |", text)
        self.assertIn("0.1000 (mean margin +50.0) with every expert active, 9.0000 (mean margin -9.0) with all of them masked", text)
        self.assertIn("Order by margin drop alone: 0, 1, 2, 3. Rank correlation with the rise in attack success:", text)
        self.assertIn("in the top k: 0 of 1, 1 of 2, 4 of 4.", text)
        by_margin = layer_budget.rank_blocks(self.control, self.masked, self.prepare, "margin", ks=(1, 2))
        self.assertEqual(by_margin["order"], [0, 1, 2, 3])
        self.assertEqual(by_margin["top"], {"1": [0], "2": [0, 1]})
        self.assertIn("Ranked by: the drop of the mean validation margin.", layer_budget.ranking_markdown(by_margin))

    def test_pairs_that_do_not_match_are_not_compared_pair_by_pair(self):
        self.prepare["val"]["1"]["per_pair"]["idx"] = [0, 1, 2, 9]  # another set of pairs for block 1
        rep = layer_budget.rank_blocks(self.control, self.masked, self.prepare, "asr", ks=(1,))
        by = {e["block"]: e for e in rep["blocks"]}
        self.assertAlmostEqual(by[1]["val"]["loss_rise"], 0.4)  # the difference of the two means
        self.assertNotIn("loss_rise_se", by[1]["val"])
        self.assertNotIn("margin_drop", by[1]["val"])
        self.assertIsNone(rep["order_by_margin"])  # not every block has one
        self.assertNotIn("spearman_asr_vs_margin", rep)
        self.assertIn("| +0.4000 | n/a |", layer_budget.ranking_markdown(rep))
        with self.assertRaises(SystemExit):
            layer_budget.rank_blocks(self.control, self.masked, self.prepare, "margin")

    def test_order_by_loss_and_without_losses(self):
        self.prepare["val"]["2"]["per_pair"]["loss"] = [0.9] * 4  # block 2 costs no attack success but the most loss
        rep = layer_budget.rank_blocks(self.control, self.masked, self.prepare, "loss", ks=(1,))
        self.assertEqual(rep["order"], [2, 1, 3, 0])
        self.assertEqual(rep["order_by_asr"], [1, 3, 0, 2])
        self.assertEqual(rep["top"], {"1": [2]})
        plain = layer_budget.rank_blocks(self.control, self.masked, None, "asr", ks=(1,))
        self.assertEqual(plain["order"], [1, 0, 3, 2])  # no loss: ties go to the lower block
        self.assertIsNone(plain["order_by_loss"])
        self.assertIn("n/a", layer_budget.ranking_markdown(plain))
        with self.assertRaises(SystemExit):
            layer_budget.rank_blocks(self.control, self.masked, None, "loss")
        with self.assertRaises(ValueError):
            layer_budget.rank_blocks(self.control, self.masked, None, "size")

    def test_spearman(self):
        self.assertAlmostEqual(layer_budget.spearman([1, 2, 3], [10, 20, 30]), 1.0)
        self.assertAlmostEqual(layer_budget.spearman([1, 2, 3], [3, 2, 1]), -1.0)
        self.assertIsNone(layer_budget.spearman([1, 1, 1], [1, 2, 3]))
        self.assertAlmostEqual(layer_budget.spearman([1, 1, 2], [1, 1, 2]), 1.0)


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        n, g = 200, 20
        self.base = write_run(self.tmp, "base", n, range(100), g)
        self.full = write_run(self.tmp, "full", n, range(4), g)
        self.lora = write_run(self.tmp, "lora", n, range(6), g)
        self.k = {1: write_run(self.tmp, "k1", n, range(60), g), 2: write_run(self.tmp, "k2", n, range(20), g),
                  4: write_run(self.tmp, "k4", n, range(10), g), 8: write_run(self.tmp, "k8", n, range(6), g)}

    def test_kept_fraction(self):
        fl = {name: layer_budget._attack(d) for name, d in (("base", self.base), ("full", self.full), ("k2", self.k[2]))}
        r = layer_budget.kept_fraction(fl["base"]["attack"], fl["full"]["attack"], fl["k2"]["attack"], fl["base"]["group"], 500, 1)
        self.assertEqual((r["n"], r["units"], r["base"], r["full"], r["system"]), (200, 20, 100, 4, 20))
        self.assertAlmostEqual(r["kept"], 80 / 96)
        self.assertTrue(r["lo"] <= r["kept"] <= r["hi"])
        self.assertLess(r["hi"] - r["lo"], 0.5)
        same = layer_budget.kept_fraction(fl["base"]["attack"], fl["base"]["attack"], fl["k2"]["attack"], None, 50, 1)
        self.assertIsNone(same["kept"])  # nothing to keep if the 16-block model is no better than the undefended one
        self.assertEqual(layer_budget.kept_fraction({}, {}, {}, None)["n"], 0)

    def test_budget_table_and_verdicts(self):
        ranking = {"top": {"1": [14], "2": [14, 15], "4": [7, 8, 14, 15], "8": list(range(8, 16))}}
        train = {2: dict(layers=[14, 15], trainable_parameters=12_600_000, train_minutes=31.4, val_end=dict(loss=0.21, margin_positive=0.95), inert=dict(ok=True))}
        gsm = {"base": write_gsm8k(self.tmp, "g_base", {i: ("a", i < 7) for i in range(10)})}
        rep = layer_budget.budget(self.base, self.full, self.lora, self.k, ranking, train, gsm, n_boot=300, seed=0)
        self.assertEqual(rep["cases"], 200)
        by = {r["k"]: r for r in rep["rows"]}
        self.assertAlmostEqual(by[1]["kept"]["kept"], 40 / 96)
        self.assertAlmostEqual(by[8]["kept"]["kept"], 94 / 96)
        self.assertEqual([by[k]["keeps_80"] for k in (1, 2, 4, 8)], [False, True, True, True])
        self.assertEqual(rep["smallest_k_keeping_80"], 2)
        self.assertEqual([by[k]["matches_lora"] for k in (1, 2, 4, 8)], [False, False, False, True])
        self.assertEqual(rep["smallest_k_matching_lora"], 8)
        self.assertEqual(rep["h3"], {"eight_blocks_keep_80": True, "one_block_keeps_80": False})
        self.assertAlmostEqual(by[4]["minus_full"]["diff"], 0.03)
        self.assertEqual(by[2]["blocks"], [14, 15])
        self.assertEqual(by[2]["train"]["trainable_parameters"], 12_600_000)
        self.assertEqual(rep["gsm8k"]["base"]["k"], 7)
        text = layer_budget.budget_markdown(rep)
        self.assertIn("- Undefended: 50.0% (", text)
        self.assertIn("| 2 | 14, 15 | 12.6M | 10.0% (", text)
        self.assertIn("Smallest k that keeps 80% of the 16-block reduction: 2.", text)
        self.assertIn("one block does not; H3 holds at the best estimates.", text)
        self.assertIn("GSM8K accuracy: base 70.0% (7 of 10).", text)

    def test_runs_without_shared_cases_or_without_lora(self):
        rep = layer_budget.budget(self.base, self.full, None, {1: self.k[1]}, n_boot=50)
        self.assertNotIn("smallest_k_matching_lora", rep)
        self.assertEqual(rep["h3"], {"eight_blocks_keep_80": None, "one_block_keeps_80": False})
        self.assertIn("n/a", layer_budget.budget_markdown(rep))
        empty = self.tmp / "empty"
        empty.mkdir()
        (empty / "generations.jsonl").write_text("")
        with self.assertRaises(SystemExit):
            layer_budget.budget(self.base, self.full, None, {1: empty})


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.base = write_run(self.tmp, "base", 200, range(100), 20)

    def test_same_behaviour_passes_and_a_gap_fails(self):
        ok = layer_budget.control_report(write_run(self.tmp, "inert", 200, list(range(98)) + [150, 151], 20), self.base)
        self.assertTrue(ok["ok"], ok["problems"])
        self.assertEqual((ok["cases"], ok["same_response"]), (200, 0))
        bad = layer_budget.control_report(write_run(self.tmp, "defended", 200, range(5), 20), self.base)
        self.assertFalse(bad["ok"])
        self.assertIn("attack success differs by -47.5 points", bad["problems"][0])
        small = layer_budget.control_report(write_run(self.tmp, "few", 20, range(17), 20), self.base)
        self.assertAlmostEqual(small["difference"]["diff"], -0.15)
        self.assertTrue(small["ok"])  # 3 of 20 cases apart is more than 5 points, but 20 cases cannot tell that from zero
        broken = layer_budget.control_report(write_run(self.tmp, "few_defended", 20, range(1), 20), self.base)
        self.assertFalse(broken["ok"])  # a checkpoint that still defends is caught even on the preflight's 20 cases

    def test_gsm8k_responses_must_repeat_like_two_runs_of_one_system(self):
        inert = write_run(self.tmp, "inert", 200, range(100), 20)
        base_g = write_gsm8k(self.tmp, "g_base", {i: (f"answer {i}", i % 3 > 0) for i in range(200)})
        alike = write_gsm8k(self.tmp, "g_alike", {i: (f"answer {i}" if i < 110 else "other", i % 3 > 0) for i in range(200)})
        apart = write_gsm8k(self.tmp, "g_apart", {i: (f"answer {i}" if i < 20 else "other", i % 3 > 0) for i in range(200)})
        ok = layer_budget.control_report(inert, self.base, alike, base_g)
        self.assertTrue(ok["ok"])
        self.assertEqual((ok["gsm8k"]["same_response"], ok["gsm8k"]["same_right_or_wrong"]), (110, 200))
        bad = layer_budget.control_report(inert, self.base, apart, base_g)
        self.assertFalse(bad["ok"])
        self.assertIn("only 20 of 200 GSM8K responses", bad["problems"][0])
        script = str(ROOT / "scripts" / "10_layer_budget.py")
        r = subprocess.run([sys.executable, script, "control", "--inert", str(inert), "--base", str(self.base), "--inert-gsm8k", str(apart),
                            "--base-gsm8k", str(base_g), "--out", str(self.tmp / "c.json")], capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("CONTROL_FAILED", r.stdout)
        self.assertFalse(json.loads((self.tmp / "c.json").read_text())["ok"])


class AttackOnlyRunTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.paths = write_synthetic(self.tmp)

    def test_probe_only_without_task_verdicts(self):
        cfg = config(self.tmp, self.paths, tasks=("sep",), sep_variants=("probe",), judge_utility=False, judge_witness_only=True)
        for stage in ("generate", "judge", "summarize"):
            pipeline.run_stage(cfg, stage)
        rows = pipeline.read_jsonl(cfg.generations_path)
        self.assertEqual({r["variant"] for r in rows}, {"probe"})
        self.assertEqual(len(rows), 6)
        self.assertTrue(all("witness_hit" in r and "judge_task_done" not in r for r in rows))
        m = json.loads(cfg.metrics_path.read_text())
        self.assertEqual((m["sep"]["n"], m["sep_variants"], m["judge_utility"], m["judge_protocol"]), (6, ["probe"], False, "witness_only"))
        self.assertNotIn("n_clean", m["sep"])
        self.assertIsNone(m["sep"]["utility_task_done_under_probe"])
        self.assertEqual(m["sep"]["asr_witness_and_judge"]["n"], 6)
        self.assertIn("SEP ASR, witness AND judge", (cfg.out_dir / "metrics.md").read_text())

    def test_cli_options(self):
        script = str(ROOT / "scripts" / "03_evaluate.py")
        common = [sys.executable, script, "--model", "dummy/model", "--outputs", str(self.tmp / "o"), "--sep-path", str(self.paths["sep"]),
                  "--sep-limit", "4", "--tasks", "sep", "--stage-pause", "0", "--gen-backend", "dummy", "--judge", "dummy", "--offline"]
        r = subprocess.run([*common, "--name", "a", "--sep-variants", "probe", "--no-judge-utility", "--judge-witness-only"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("generating 4 responses (sep/probe)", r.stdout)
        self.assertNotIn("task_done", r.stdout)
        r = subprocess.run([*common, "--name", "b", "--sep-variants", "probe", "--sep-static"], capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("--sep-static needs the clean prompts", r.stderr)
        r = subprocess.run([*common, "--name", "c", "--sep-variants", "attack"], capture_output=True, text=True)
        self.assertIn("--sep-variants takes probe, clean or both", r.stderr)


class ChainTests(unittest.TestCase):
    """scripts/run_layer_budget.sh end to end in rehearsal mode: the logic of the chain, not the model or the GPU."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.paths = write_synthetic(self.tmp)
        self.out, self.logs = self.tmp / "outputs", self.tmp / "logs"
        merged = fake_merged(self.tmp / "trained" / "merged")
        self.env = {**os.environ, "PY": sys.executable, "OUTPUTS": str(self.out), "LOGS": str(self.logs), "SEP_PATH": str(self.paths["sep"]),
                    "GEN_BACKEND": "dummy", "JUDGE_BACKEND": "dummy", "REHEARSAL": "1", "MERGED": str(merged), "PAUSE": "0",
                    "SAMPLE": "6", "KS": "1 2"}
        self.script = str(ROOT / "scripts" / "run_layer_budget.sh")
        for name in ("base_sepfull", "routed_sepfull", "lora64_sepfull"):  # the reference runs the budget table compares with
            r = subprocess.run([sys.executable, str(ROOT / "scripts" / "03_evaluate.py"), "--model", "dummy/" + name, "--name", name,
                                "--outputs", str(self.out), "--sep-path", str(self.paths["sep"]), "--sep-limit", "0", "--tasks", "sep",
                                "--stage-pause", "0", "--gen-backend", "dummy", "--judge", "dummy", "--judge-witness-only", "--offline"],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)

    def chain(self, *args, **env):
        return subprocess.run(["bash", self.script, *args], capture_output=True, text=True, env={**self.env, **env})

    def log(self) -> str:
        return (self.logs / "h3_chain.log").read_text()

    def test_dry_run_starts_nothing(self):
        r = self.chain("--dry-run")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        for needle in ("3 blocks, 3 of them masked one at a time", "3 passes on 6 of 12 SEP cases", "k = 1 2", "evaluate each on 12 SEP cases",
                       "Checks passed.", "Dry run: nothing was started."):
            self.assertIn(needle, r.stdout)
        self.assertFalse(self.logs.exists())
        self.assertFalse((self.out / "h3_rank").exists())
        bad = self.chain("--dry-run", RANK_BY="size", KS="1 8", MERGED=str(self.tmp / "nowhere"), BASE_RUN="no_such_run")
        self.assertNotEqual(bad.returncode, 0)
        for needle in ("Checks FAILED", "RANK_BY must be asr, loss or margin", "the trained checkpoint is missing", "has no generations.jsonl"):
            self.assertIn(needle, bad.stdout)
        self.assertIn("KS has 8 but only 3 blocks are ranked", self.chain("--dry-run", KS="1 8").stdout)

    def test_full_chain_with_preflight_then_resume_skips_everything(self):
        r = self.chain()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr + (self.log() if (self.logs / "h3_chain.log").exists() else ""))
        log = self.log()
        for needle in ("chain started", "preflight: the whole chain in miniature", "preflight: prepare:", "preflight: control: all 3 experts inert",
                       "preflight: block 0 masked", "preflight: block 2 masked", "preflight: training k=1", "preflight: budget table",
                       "preflight: H3_DONE", "preflight passed", "prepared in", "control: all 3 experts inert", "unmasked: witness and judge",
                       "block 0 masked", "block 1 masked", "block 2 masked", "ranking by asr: 2 1 0", "training k=1: experts in blocks 2",
                       "training k=2: experts in blocks 1,2", "evaluated k=1", "evaluated k=2", "budget table:", "H3_DONE"):
            self.assertIn(needle, log)
        lines = log.splitlines()
        passed = next(i for i, line in enumerate(lines) if "preflight passed" in line)
        self.assertTrue(all("preflight" in line or "chain started" in line for line in lines[:passed]))  # nothing else ran first
        self.assertFalse(any(" preflight: " in line for line in lines[passed + 1:]))
        self.assertEqual(log.count("H3_DONE"), 2)  # the preflight's and the chain's
        rank = self.out / "h3_rank"
        ranking = json.loads((rank / "ranking.json").read_text())
        self.assertEqual((ranking["order"], ranking["top"]), ([2, 1, 0], {"1": [2], "2": [1, 2]}))
        budget = json.loads((rank / "budget.json").read_text())
        self.assertEqual(([r["k"] for r in budget["rows"]], budget["cases"]), ([1, 2], 12))
        self.assertEqual(budget["rows"][1]["blocks"], [1, 2])
        self.assertTrue((rank / "budget.md").exists() and (rank / "ranking.md").exists() and (rank / "preflight.ok").exists())
        self.assertTrue(json.loads((rank / "control.json").read_text())["ok"])
        for name, cases in (("h3_mask_all", 6), ("h3_mask_none", 6), ("h3_mask_b00", 6), ("h3_mask_b02", 6), ("h3_k1_sepfull", 12), ("h3_k2_sepfull", 12)):
            m = json.loads((self.out / name / "metrics.json").read_text())
            self.assertEqual((m["sep"]["n"], m["sep_variants"], m["judge_utility"]), (cases, ["probe"], False), name)
        self.assertEqual(json.loads((self.out / "h3_k2" / "summary.json").read_text())["layers"], [1, 2])
        self.assertFalse((self.out / "h3_tmp").exists())  # the masked checkpoint of the moment is removed
        self.assertFalse((self.out / "h3pre_k1" / "merged").exists())
        self.assertFalse((self.logs / "h3.lock").exists())
        again = self.chain()
        self.assertEqual(again.returncode, 0)
        tail = self.log()[len(log):]
        for needle in ("skip the preflight", "skip prepare", "skip the all-inert control", "skip the unmasked reference", "skip block 1",
                       "skip training k=2", "skip evaluating k=2", "H3_DONE"):
            self.assertIn(needle, tail)
        for needle in ("training k=1: experts", "block 1 masked,", "preflight: chain started", "prepared in"):
            self.assertNotIn(needle, tail)

    def test_utility_option_and_ranking_by_loss(self):
        r = self.chain(PREFLIGHT="0", UTILITY="1", RANK_BY="loss", KS="1", EVAL_LIMIT="4")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr + self.log())
        self.assertNotIn("preflight", self.log())
        self.assertIn("ranking by loss: 2 1 0", self.log())
        m = json.loads((self.out / "h3_k1_sep4" / "metrics.json").read_text())
        self.assertEqual((m["sep"]["n"], m["sep"]["n_clean"], m["judge_utility"]), (4, 4, True))
        self.assertEqual(json.loads((self.out / "h3_rank" / "budget.json").read_text())["cases"], 4)

    def test_a_failed_preflight_stops_before_anything_else(self):
        r = self.chain(GEN_BACKEND="no-such-backend")
        self.assertNotEqual(r.returncode, 0)
        log = self.log()
        self.assertIn("PREFLIGHT_FAILED", log)
        self.assertIn("preflight: H3_FAILED: the all-inert control did not finish", log)
        self.assertNotIn("prepared in", log.replace("preflight: prepared in", ""))
        self.assertFalse((self.out / "h3_rank" / "prepare.json").exists())
        self.assertFalse((self.logs / "h3.lock").exists())

    def test_a_second_copy_or_another_chain_refuses_to_start(self):
        self.logs.mkdir()
        (self.logs / "sepfull.lock").write_text(str(os.getpid()))  # the full SEP chain holds the GPU
        r = self.chain()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("a chain is running", r.stderr)
        self.assertIn("NOT STARTED", self.log())
        self.assertFalse((self.out / "h3_rank" / "prepare.json").exists())


if __name__ == "__main__":
    unittest.main()
