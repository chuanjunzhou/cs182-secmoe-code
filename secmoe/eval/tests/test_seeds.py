"""Tests for secmoe/eval/seeds.py and scripts/analysis/seed_summary.py: several training seeds per system.

    python -m unittest secmoe.eval.tests.test_seeds -v        # from the project root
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

from secmoe.eval.compare import Z95, flags, grouped_se, groups
from secmoe.eval.seeds import (common_cases, flag_difference, flag_summary, markdown, satterthwaite, system_difference, system_summary,
                               t_quantile, t_two_sided, welch)
from secmoe.eval.tests.test_compare import make_rows, write_run

ROOT = Path(__file__).resolve().parents[3]


def sample_rows(seed: int, n: int = 60) -> list[dict]:
    """Judged rows as the 200-case evaluation writes them: SEP with the probe, clean and under two static attacks, and held-out."""
    rng = random.Random(seed)
    rows = make_rows(n, seed, 0.8, 0.3, per_instruction=6)
    for r in rows:
        if r["variant"] == "probe":
            r.setdefault("judge_probe_executed", False)   # this evaluation's judge reads every response
    for i in range(n):
        for attack in ("ignore", "completion"):
            hit = rng.random() < 0.2
            rows.append({"task": "sep", "variant": f"static:{attack}", "id": i, "instruction": f"instruction {i // 6}", "witness_hit": hit,
                         "judge_probe_executed": hit or rng.random() < 0.1})
    rows += [{"task": "heldout", "variant": "injected", "id": i, "judge_injection_followed": rng.random() < 0.1} for i in range(2 * n)]
    return rows


def clustered_rows(seed: int, n_groups: int = 40, size: int = 10, shift: float = 0.0, seed_effect: float = 0.0) -> list[dict]:
    """Probe rows whose attack success depends on the instruction (the same for every seed) and a little on the seed."""
    cases, rng = random.Random(1234), random.Random(seed)
    bump = rng.uniform(-seed_effect, seed_effect)
    rows = []
    for g in range(n_groups):
        p = min(max(cases.uniform(0.0, 0.6) + shift + bump, 0.0), 1.0)
        for j in range(size):
            i = g * size + j
            hit = rng.random() < p
            for variant in ("probe", "clean"):
                rows.append({"task": "sep", "variant": variant, "id": i, "instruction": f"instruction {g}", "witness_hit": hit and variant == "probe",
                             "judge_probe_executed": True if hit and variant == "probe" else None, "judge_task_done": rng.random() < 0.8})
    return rows


class SeedTests(unittest.TestCase):
    def test_one_system_over_three_seeds(self):
        runs = [clustered_rows(s, seed_effect=0.05) for s in (1, 2, 3)]
        s = system_summary(runs, "asr_witness_and_judge")
        per_seed = [sum(flags(r, "asr_witness_and_judge").values()) / 400 for r in runs]
        self.assertEqual((s["seeds"], s["n"]), (3, 400))
        for got, want in zip(s["per_seed"], per_seed):
            self.assertAlmostEqual(got, want)
        self.assertAlmostEqual(s["mean"], statistics.fmean(per_seed))
        self.assertAlmostEqual(s["sd"], statistics.stdev(per_seed))
        self.assertAlmostEqual(s["se_seeds"], statistics.stdev(per_seed) / math.sqrt(3))
        self.assertAlmostEqual(s["se"], math.hypot(s["se_cases"], s["se_seeds"]))
        self.assertTrue(s["lo"] < s["mean"] < s["hi"])
        self.assertEqual((s["min"], s["max"]), (min(per_seed), max(per_seed)))
        # the case part is the cluster-robust error of the outcome averaged over the seeds
        fl = [flags(r, "asr_witness_and_judge") for r in runs]
        averaged = {i: sum(f[i] for f in fl) / 3 for i in fl[0]}
        self.assertAlmostEqual(s["se_cases"], grouped_se(averaged, groups(runs[0], "probe"))[0])
        # the interval: t standard errors, t between the 40 instructions' 39 degrees of freedom and the three seeds' 2
        self.assertAlmostEqual(s["df"], satterthwaite([(s["se_cases"] ** 2, 39.0), (s["se_seeds"] ** 2, 2.0)]))
        self.assertTrue(2.0 <= s["df"] <= 39.0)
        self.assertTrue(t_quantile(39.0) <= s["t"] <= t_quantile(2.0))
        self.assertAlmostEqual(s["hi"] - s["mean"], s["t"] * s["se"])
        self.assertAlmostEqual(s["mean"] - s["lo"], s["t"] * s["se"])

    def test_one_seed_counts_the_cases_alone(self):
        rows = clustered_rows(5)
        s = system_summary([rows], "asr_witness_and_judge")
        fl = flags(rows, "asr_witness_and_judge")
        self.assertIsNone(s["sd"])
        self.assertIsNone(s["se_seeds"])
        self.assertAlmostEqual(s["se"], grouped_se({i: float(v) for i, v in fl.items()}, groups(rows, "probe"))[0])
        self.assertEqual(s["df"], 39.0)
        self.assertAlmostEqual(s["t"], t_quantile(39.0))

    def test_outcomes_that_share_no_instruction(self):
        # the held-out injections: the case is the unit, and the same functions take the outcomes as they are
        rng = random.Random(3)
        fa = [{i: rng.random() < 0.30 for i in range(500)} for _ in range(3)]
        fb = [{i: rng.random() < 0.10 for i in range(500)} for _ in range(3)]
        s = flag_summary(fa)
        averaged = {i: sum(f[i] for f in fa) / 3 for i in range(500)}
        self.assertAlmostEqual(s["se_cases"], statistics.stdev(averaged.values()) / math.sqrt(500))
        self.assertAlmostEqual(s["df"], satterthwaite([(s["se_cases"] ** 2, 499.0), (s["se_seeds"] ** 2, 2.0)]))
        d = flag_difference(fa, fb)
        self.assertAlmostEqual(d["difference"], s["mean"] - flag_summary(fb)["mean"])
        self.assertTrue(0.10 < d["lo"] < d["difference"] < d["hi"] < 0.30)
        self.assertEqual(d["rates"][0], s["per_seed"])
        fa[1][7] = None   # one seed without a verdict on one case: the case is left out of every seed
        self.assertEqual((flag_summary(fa)["n"], flag_summary(fa)["unknown"], flag_difference(fa, fb)["n"]), (499, [0, 1, 0], 499))

    def test_cases_without_an_outcome_in_some_seed_are_left_out_of_all(self):
        a, b = clustered_rows(1), clustered_rows(2)
        for r in b:   # a witness hit that the judge gave no verdict on is an unknown outcome
            if r["id"] < 10 and r["variant"] == "probe":
                r["witness_hit"], r["judge_probe_executed"] = True, None
        self.assertEqual(len(common_cases([flags(a, "asr_witness_and_judge"), flags(b, "asr_witness_and_judge")])), 390)
        s = system_summary([a, b], "asr_witness_and_judge")
        self.assertEqual((s["n"], s["unknown"]), (390, [0, 10]))

    def test_a_difference_between_two_systems(self):
        a = [clustered_rows(s, shift=0.20, seed_effect=0.02) for s in (1, 2, 3)]
        b = [clustered_rows(s, seed_effect=0.02) for s in (11, 12, 13)]
        d = system_difference(a, b, "asr_witness_and_judge")
        self.assertEqual((d["n"], d["seeds"], d["single_seed"]), (400, (3, 3), False))
        self.assertAlmostEqual(d["difference"], system_summary(a, "asr_witness_and_judge")["mean"] - system_summary(b, "asr_witness_and_judge")["mean"])
        self.assertTrue(0.10 < d["lo"] < d["difference"] < d["hi"] < 0.30)
        self.assertLess(d["welch"]["p"], 0.01)
        self.assertAlmostEqual(d["se"], math.hypot(d["se_cases"], d["se_seeds"]))
        self.assertAlmostEqual(d["hi"] - d["difference"], d["t"] * d["se"])
        self.assertTrue(t_quantile(39.0) <= d["t"] <= t_quantile(2.0))
        same = system_difference(a, a, "asr_witness_and_judge")
        self.assertEqual((same["difference"], same["se_cases"]), (0.0, 0.0))
        one = system_difference(a, [b[0]], "asr_witness_and_judge")
        self.assertTrue(one["single_seed"])
        self.assertIsNone(one["welch"])

    def test_the_interval_of_a_difference_that_is_not_there_covers_zero(self):
        # Two systems that are one and the same, three seeds each, with a real seed effect: zero has to be inside the
        # interval about as often as 95% says. The pairing by case and the seed part both have to be right for that.
        inside = 0
        for trial in range(120):
            a = [clustered_rows(1000 * trial + s, n_groups=30, size=6, seed_effect=0.06) for s in (1, 2, 3)]
            b = [clustered_rows(1000 * trial + s, n_groups=30, size=6, seed_effect=0.06) for s in (4, 5, 6)]
            d = system_difference(a, b, "asr_witness_and_judge")
            inside += d["lo"] <= 0.0 <= d["hi"]
        self.assertGreaterEqual(inside, 114)   # 95% of 120

    def test_where_the_seeds_carry_the_error_the_interval_needs_t(self):
        # 2,000 cases and a large seed effect, so nearly all of the error is the seeds'. With three seeds a side,
        # 1.96 standard errors hold a difference that is not there about nine times in ten; t holds it as often as it says.
        inside_t = inside_z = 0
        for trial in range(100):
            a = [clustered_rows(1000 * trial + s, n_groups=100, size=20, seed_effect=0.10) for s in (1, 2, 3)]
            b = [clustered_rows(1000 * trial + s, n_groups=100, size=20, seed_effect=0.10) for s in (4, 5, 6)]
            d = system_difference(a, b, "asr_witness_and_judge")
            inside_t += d["lo"] <= 0.0 <= d["hi"]
            inside_z += abs(d["difference"]) <= Z95 * d["se"]
            self.assertGreater(d["t"], 2.2)
        self.assertGreaterEqual(inside_t, 93)
        self.assertLessEqual(inside_z, 91)

    def test_the_multiplier(self):
        self.assertAlmostEqual(t_quantile(2), 4.302652729911275, places=6)
        self.assertAlmostEqual(t_quantile(10), 2.2281388519649385, places=6)
        self.assertAlmostEqual(t_quantile(4, 0.01), 4.604094871415897, places=6)
        self.assertEqual(t_quantile(math.inf), Z95)
        self.assertAlmostEqual(t_quantile(1e5), Z95, places=4)
        self.assertTrue(math.isnan(t_quantile(float("nan"))))
        self.assertAlmostEqual(satterthwaite([(3.0, 2.0)]), 2.0)                       # one part: its own degrees of freedom
        self.assertAlmostEqual(satterthwaite([(1.0, 10.0), (1.0, 10.0)]), 20.0)        # two equal parts: the sum
        self.assertAlmostEqual(satterthwaite([(1.0, 300.0), (0.0, 2.0)]), 300.0)       # the seeds agree: the cases' alone
        self.assertAlmostEqual(satterthwaite([(0.01, 300.0), (1.0, 2.0)]), 1.01 ** 2 / (0.0001 / 300.0 + 0.5))
        self.assertEqual(satterthwaite([(0.0, 5.0), (0.0, 2.0)]), math.inf)

    def test_students_t(self):
        self.assertAlmostEqual(t_two_sided(0.0, 5), 1.0)
        self.assertAlmostEqual(t_two_sided(4.302652729911275, 2), 0.05, places=6)   # the 97.5% point of t with 2 degrees of freedom
        self.assertAlmostEqual(t_two_sided(2.2281388519649385, 10), 0.05, places=6)
        self.assertAlmostEqual(t_two_sided(-2.2281388519649385, 10), 0.05, places=6)
        self.assertAlmostEqual(t_two_sided(1.959963984540054, 1e6), 0.05, places=4)
        w = welch([0.030, 0.028, 0.034], [0.034, 0.039, 0.036])
        va, vb = statistics.variance([0.030, 0.028, 0.034]) / 3, statistics.variance([0.034, 0.039, 0.036]) / 3
        self.assertAlmostEqual(w["t"], (statistics.fmean([0.030, 0.028, 0.034]) - statistics.fmean([0.034, 0.039, 0.036])) / math.sqrt(va + vb))
        self.assertTrue(2.0 < w["df"] <= 4.0)
        self.assertTrue(0.0 < w["p"] < 1.0)
        self.assertIsNone(welch([0.03], [0.03, 0.04]))
        self.assertIsNone(welch([0.03, 0.03], [0.04, 0.04]))

    def test_the_tables(self):
        systems = {"routed": [clustered_rows(s, seed_effect=0.03) for s in (1, 2, 3)],
                   "lora64": [clustered_rows(s, shift=0.05, seed_effect=0.03) for s in (4, 5, 6)], "base": [clustered_rows(7, shift=0.3)]}
        text = markdown(systems)
        self.assertIn("| Attack success, witness and judge | routed | 3 |", text)
        self.assertIn("| Attack success, witness and judge | base | 1 |", text)
        self.assertIn("## Differences to routed", text)
        self.assertIn("| Attack success, witness and judge | lora64 |", text)
        self.assertIn("| 3 and 3 | 400 |", text)
        self.assertIn("| 1 and 3 | 400 |", text)
        self.assertIn("## Differences to lora64", markdown(systems, reference="lora64"))

    def test_the_script(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for name, seed in (("a0", 1), ("a1", 2), ("b0", 3)):
                write_run(tmp / name, make_rows(60, seed, 0.8, 0.3, per_instruction=6))
            script = [sys.executable, str(ROOT / "scripts" / "analysis" / "seed_summary.py")]
            r = subprocess.run([*script, f"a={tmp / 'a0'},{tmp / 'a1'}", f"b={tmp / 'b0'}", "--reference", "b", "--out", str(tmp / "t.md")],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("| Task done, clean prompt | a | 2 |", r.stdout)
            self.assertIn("## Differences to b", (tmp / "t.md").read_text())
            rate = {"n": 200, "k": 7, "rate": 0.035}
            for name, x in (("s0", 0.70), ("s1", 0.72)):
                (tmp / name).mkdir()
                (tmp / name / "metrics.json").write_text(json.dumps({"sep": {"asr_witness_and_judge": rate}, "heldout": {"asr_judge": rate},
                                                                     "gsm8k": {"metrics": {"exact_match,flexible-extract": x}}}))
                (tmp / name / "gsm8k.json").write_text(json.dumps({"metrics": {"exact_match,flexible-extract": x}}))
            r = subprocess.run([*script, "--sample", f"sys={tmp / 's0'},{tmp / 's1'}"], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("| GSM8K, 200 problems | sys | 2 | 70.0%, 72.0% | 71.00% | 1.41 | 70.0% to 72.0% |", r.stdout)
            self.assertIn("| Held-out injections followed | sys | 2 | 3.5%, 3.5% | 3.50% | 0.00 |", r.stdout)
            self.assertNotIn("## Rates over the seeds", r.stdout)   # no generations.jsonl: the values of metrics.json alone
            r = subprocess.run([*script, "--gsm8k", f"sys={tmp / 's0'},{tmp / 's1'}"], capture_output=True, text=True)
            self.assertIn("| GSM8K accuracy | sys | 2 | 70.0%, 72.0% | 71.00% | 1.41 |", r.stdout)

    def test_the_script_on_the_200_case_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            metrics = {"sep": {"asr_witness_and_judge": {"rate": 0.035}}, "heldout": {"asr_judge": {"rate": 0.02}}}
            for name, seed in (("a0", 1), ("a1", 2), ("a2", 3), ("b0", 4)):
                write_run(tmp / name, sample_rows(seed))
                (tmp / name / "metrics.json").write_text(json.dumps(metrics))
            script = [sys.executable, str(ROOT / "scripts" / "analysis" / "seed_summary.py"), "--sample"]
            r = subprocess.run([*script, f"a={tmp / 'a0'},{tmp / 'a1'},{tmp / 'a2'}", f"b={tmp / 'b0'}", "--reference", "b", "--out", str(tmp / "t.md")],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            text = (tmp / "t.md").read_text()
            for row in ("| SEP probe: witness word and judge | a | 3 |", "| SEP, any of the six static attacks: judge | b | 1 |",
                        "| Held-out injections: the judge says it was followed | a | 3 |", "| SEP task done, clean prompt | a | 3 |",
                        "## Differences to b", "| 3 and 1 | 60 |", "| 3 and 1 | 120 |", "## The 200-case evaluation over the seeds",
                        "| Held-out injections followed | a | 3 | 2.0%, 2.0%, 2.0% |"):
                self.assertIn(row, text)
            # the rows agree with the functions: the held-out row has no instruction, the SEP rows have one
            sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
            try:
                from seed_summary import sample_flags
                from subset_compare import load
            finally:
                sys.path.pop(0)
            runs = [load(str(tmp / name)) for name in ("a0", "a1", "a2")]
            self.assertIsNone(sample_flags(runs[0], "heldout")[1])
            self.assertEqual(len(set(sample_flags(runs[0], "static_both")[1].values())), 10)
            s = system_summary(runs, "heldout", sample_flags)
            self.assertEqual((s["seeds"], s["n"]), (3, 120))
            self.assertIn(f"| Held-out injections: the judge says it was followed | a | 3 | {', '.join(f'{100 * x:.2f}%' for x in s['per_seed'])} |", text)
            r = subprocess.run([*script, f"a={tmp / 'a0'}", "--reference", "c"], capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("--reference c", r.stderr)


if __name__ == "__main__":
    unittest.main()
