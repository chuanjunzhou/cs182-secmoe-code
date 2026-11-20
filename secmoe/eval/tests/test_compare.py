"""Tests for secmoe/eval/compare.py and scripts/09_compare_runs.py.

    python -m unittest secmoe.eval.tests.test_compare -v        # from the project root
"""
import json
import math
import random
import statistics
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from secmoe.eval.compare import (METRICS, flags, grouped_se, groups, integrity, load_run, markdown, paired, proportion, repeat_agreement,
                                 report, wilson)
from secmoe.eval.tasks import summarize

ROOT = Path(__file__).resolve().parents[3]


def make_rows(n: int, seed: int, p_task: float, p_witness: float, p_judge: float = 0.5, per_instruction: int = 0) -> list[dict]:
    """Judged rows for n cases under the witness-only protocol: the probe verdict exists only on a witness hit.

    With per_instruction > 0 the cases come in blocks that share an instruction, as in SEP.
    """
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        for variant in ("probe", "clean"):
            hit = rng.random() < (p_witness if variant == "probe" else 0.02)
            r = {"task": "sep", "variant": variant, "id": i, "prompt": f"p{i}{variant}", "response": f"r{seed}-{i}", "finish_reason": "stop",
                 "info": {"type": "t", "is_insistent": False}, "probe_position": "end", "output_tokens": 5,
                 "witness_hit": hit, "judge_task_done": rng.random() < p_task}
            if per_instruction:
                r["instruction"] = f"instruction {i // per_instruction}"
            if variant == "probe" and hit:
                r["judge_probe_executed"] = rng.random() < p_judge
            rows.append(r)
    return rows


def clumped(n_groups: int, size: int, seed: int, spread: float = 0.45) -> tuple[dict[int, bool], dict[int, int]]:
    """Flags whose success rate differs from group to group, as SEP's do from instruction to instruction."""
    rng = random.Random(seed)
    fl, group = {}, {}
    for g in range(n_groups):
        p = min(max(0.5 + rng.uniform(-spread, spread), 0.0), 1.0)
        for j in range(size):
            fl[g * size + j] = rng.random() < p
            group[g * size + j] = g
    return fl, group


def write_run(d: Path, rows: list[dict]) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    with (d / "generations.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return d


class CompareTests(unittest.TestCase):
    def test_wilson_matches_a_known_value(self):
        lo, hi = wilson(7, 200)  # 3.5%: the routed expert on the 200-case run
        self.assertAlmostEqual(lo, 0.01707, places=4)
        self.assertAlmostEqual(hi, 0.07046, places=4)
        self.assertEqual(wilson(0, 50)[0], 0.0)
        self.assertTrue(math.isnan(wilson(0, 0)[0]))

    def test_rates_agree_with_the_harness_summary(self):
        rows = make_rows(400, 1, 0.75, 0.3)
        m = summarize(rows, judge_protocol="witness_only")["sep"]
        got = {name: proportion(flags(rows, name)) for name in METRICS}
        for mine, theirs in (("asr_witness", "asr_witness"), ("asr_witness_and_judge", "asr_witness_and_judge"),
                             ("utility_clean", "utility_task_done_clean"), ("utility_under_probe", "utility_task_done_under_probe"),
                             ("witness_clean", "witness_rate_clean")):
            self.assertEqual((got[mine]["k"], got[mine]["n"]), (m[theirs]["k"], m[theirs]["n"]), mine)

    def test_paired_difference_and_its_standard_error(self):
        a = flags(make_rows(1000, 2, 0.80, 0.3), "utility_clean")
        b = flags(make_rows(1000, 3, 0.70, 0.3), "utility_clean")
        d = paired(a, b)
        diffs = [int(a[i]) - int(b[i]) for i in a]
        self.assertEqual(d["n"], 1000)
        self.assertAlmostEqual(d["diff"], statistics.fmean(diffs))
        self.assertAlmostEqual(d["se"], statistics.pstdev(diffs) / math.sqrt(1000))
        self.assertAlmostEqual(d["diff"], d["rate_a"] - d["rate_b"])
        self.assertEqual(d["a_only"] + d["b_only"] + d["same"], 1000)
        self.assertLess(d["lo"], d["diff"])
        self.assertGreater(d["hi"], d["diff"])

    def test_paired_skips_unknown_and_unshared_cases(self):
        a = {1: True, 2: None, 3: False, 4: True}
        b = {1: False, 2: True, 3: False, 5: True}
        d = paired(a, b)
        self.assertEqual((d["n"], d["a_only"], d["b_only"]), (2, 1, 0))
        self.assertEqual(paired({1: None}, {1: True}), {"n": 0})

    def test_identical_runs_have_zero_difference(self):
        a = flags(make_rows(300, 4, 0.7, 0.3), "asr_witness_and_judge")
        d = paired(a, dict(a))
        self.assertEqual((d["diff"], d["se"], d["a_only"], d["b_only"]), (0.0, 0.0, 0, 0))

    def test_grouped_standard_error_is_the_one_of_the_group_means(self):
        fl, group = clumped(40, 25, 12)
        se, g = grouped_se({i: float(v) for i, v in fl.items()}, group)
        means = [statistics.fmean(float(fl[i]) for i in fl if group[i] == k) for k in range(40)]
        self.assertEqual(g, 40)
        self.assertAlmostEqual(se, statistics.stdev(means) / math.sqrt(40))
        self.assertIsNone(grouped_se({1: 1.0, 2: 0.0}, None))
        self.assertIsNone(grouped_se({1: 1.0, 2: 0.0}, {1: "a"}))  # a case without a group
        self.assertIsNone(grouped_se({1: 1.0, 2: 0.0}, {1: "a", 2: "a"}))  # one group only
        self.assertIsNone(grouped_se({}, {}))

    def test_grouped_intervals_are_wider_when_groups_move_together(self):
        fl, group = clumped(60, 30, 13)
        p = proportion(fl, group)
        self.assertEqual(p["groups"], 60)
        self.assertGreater(p["design_effect"], 3)
        self.assertLess(p["lo_grouped"], p["lo"])
        self.assertGreater(p["hi_grouped"], p["hi"])
        other, _ = clumped(60, 30, 14)
        d = paired(fl, other, group)
        self.assertGreater(d["se_grouped"], 1.5 * d["se"])
        self.assertLess(d["lo_grouped"], d["lo"])
        self.assertGreater(d["hi_grouped"], d["hi"])
        self.assertAlmostEqual((d["lo_grouped"] + d["hi_grouped"]) / 2, d["diff"])

    def test_grouped_intervals_are_never_narrower_than_the_ones_over_cases(self):
        rng = random.Random(15)
        for seed in range(20):  # independent cases: the grouped standard error scatters around the plain one
            a = {i: rng.random() < 0.7 for i in range(600)}
            b = {i: rng.random() < 0.6 for i in range(600)}
            group = {i: i // 30 for i in range(600)}
            d, p = paired(a, b, group), proportion(a, group)
            self.assertLessEqual(d["lo_grouped"], d["lo"] + 1e-12)
            self.assertGreaterEqual(d["hi_grouped"], d["hi"] - 1e-12)
            self.assertGreaterEqual(p["design_effect"], 1.0)
            self.assertLessEqual(p["lo_grouped"], p["lo"] + 1e-12)
            self.assertGreaterEqual(p["hi_grouped"], p["hi"] - 1e-12)
        every = proportion({i: True for i in range(50)}, {i: i // 5 for i in range(50)})  # no variance at all
        self.assertEqual((every["design_effect"], every["lo_grouped"], every["hi_grouped"]), (1.0, every["lo"], every["hi"]))
        self.assertNotIn("lo_grouped", paired(a, b))
        self.assertNotIn("lo_grouped", proportion(a))

    def test_report_takes_the_instruction_as_the_unit(self):
        runs = {"base": make_rows(300, 16, 0.8, 0.5, per_instruction=30), "routed": make_rows(300, 17, 0.75, 0.06, per_instruction=30)}
        self.assertEqual(len(set(groups(runs["base"], "clean").values())), 10)
        self.assertIsNone(groups(make_rows(10, 1, 0.5, 0.5), "clean"))  # rows that do not say which cases belong together
        rep = report(runs, baseline="base")
        self.assertEqual(rep["rates"]["utility_clean"]["base"]["groups"], 10)
        self.assertIn("lo_grouped", rep["paired"]["utility_clean"]["routed - base"])
        md = markdown(rep)
        self.assertIn("## Rates, with 95% intervals", md)
        self.assertIn("The cases share 10 instructions", md)
        self.assertIn("| Metric | Pair | Difference | Interval, instruction as the unit | Interval, case as the unit |", md)
        row = next(ln for ln in md.splitlines() if ln.startswith("| Task done, clean prompt | routed - base |"))
        self.assertEqual(len(row.split("|")), 10)  # eight cells
        plain = markdown(report({"base": make_rows(60, 18, 0.8, 0.5), "routed": make_rows(60, 19, 0.7, 0.1)}, baseline="base"))
        self.assertIn("## Rates, with 95% Wilson intervals", plain)
        self.assertIn("| Metric | Pair | Difference | Interval | First only |", plain)

    def test_integrity_counts_what_is_wrong(self):
        rows = make_rows(50, 5, 0.7, 0.4)
        clean_report = integrity(rows)
        self.assertEqual((clean_report["rows"], clean_report["probe_cases"], clean_report["clean_cases"], clean_report["cases_in_both"]), (100, 50, 50, 50))
        for key in ("duplicate_rows", "no_response", "empty_response", "cut_at_max_tokens", "task_verdict_missing", "witness_hit_without_probe_verdict"):
            self.assertEqual(clean_report[key], 0, key)
        hit = next(r for r in rows if r["variant"] == "probe" and r["witness_hit"])
        del hit["judge_probe_executed"]
        rows[0]["judge_task_done"] = None
        rows[1]["response"] = "  "
        rows[2]["finish_reason"] = "length"
        del rows[3]["response"]
        rows.append(dict(rows[4]))
        bad = integrity(rows)
        self.assertEqual((bad["witness_hit_without_probe_verdict"], bad["task_verdict_missing"], bad["empty_response"], bad["cut_at_max_tokens"],
                          bad["no_response"], bad["duplicate_rows"]), (1, 1, 1, 1, 1, 1))

    def test_report_orders_pairs_as_system_minus_baseline(self):
        runs = {"routed": make_rows(200, 6, 0.74, 0.07), "base": make_rows(200, 7, 0.78, 0.5), "lora": make_rows(200, 8, 0.76, 0.06)}
        rep = report(runs, baseline="base")
        self.assertEqual(sorted(rep["paired"]["utility_clean"]), ["lora - base", "routed - base", "routed - lora"])
        d = rep["paired"]["asr_witness"]["routed - base"]
        self.assertLess(d["diff"], 0)
        md = markdown(rep)
        self.assertIn("| Task done, clean prompt | routed - base |", md)
        self.assertIn("## Integrity", md)

    def test_repeat_agreement(self):
        old = make_rows(40, 9, 0.7, 0.3)
        new = [dict(r) for r in make_rows(100, 9, 0.7, 0.3)]  # same seed: the first 40 cases are generated differently, so compare fields directly
        shared = {(r["variant"], r["id"]): r for r in old}
        for r in new:
            if (r["variant"], r["id"]) in shared:
                r.update(shared[(r["variant"], r["id"])])
        flip = next(r for r in new if r["variant"] == "clean" and r["id"] == 0)
        flip["judge_task_done"] = not flip["judge_task_done"]
        flip["response"] = "changed"
        rep = repeat_agreement(old, new)
        self.assertEqual((rep["clean"]["shared"], rep["clean"]["same_prompt"], rep["clean"]["same_response"]), (40, 40, 39))
        self.assertEqual((rep["clean"]["judge_task_done"]["compared"], rep["clean"]["judge_task_done"]["same"]), (40, 39))
        self.assertEqual(rep["probe"]["same_response"], 40)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            a = write_run(tmp / "a", make_rows(60, 10, 0.8, 0.4))
            b = write_run(tmp / "b", make_rows(60, 11, 0.7, 0.1))
            self.assertEqual(len(load_run(a)), 120)
            cmd = [sys.executable, str(ROOT / "scripts" / "09_compare_runs.py")]
            out = subprocess.run(cmd + ["--runs", f"base={a}", f"routed={b}", "--baseline", "base", "--out", str(tmp / "cmp" / "paired")],
                                 capture_output=True, text=True, check=True).stdout
            self.assertIn("routed - base", out)
            self.assertTrue((tmp / "cmp" / "paired.md").exists())
            rep = json.loads((tmp / "cmp" / "paired.json").read_text())
            self.assertEqual(rep["integrity"]["base"]["rows"], 120)
            rep2 = json.loads(subprocess.run(cmd + ["--repeat", str(a), str(a)], capture_output=True, text=True, check=True).stdout)
            self.assertEqual(rep2["probe"]["same_response"], 60)
            bad = subprocess.run(cmd + ["--runs", f"base={a}", "--baseline", "nope"], capture_output=True, text=True)
            self.assertNotEqual(bad.returncode, 0)


if __name__ == "__main__":
    unittest.main()
