"""Unit tests for the table of the panel recount over training seeds. No GPU, no network, no API key, no torch.

    python -m unittest secmoe.eval.tests.test_adaptive_panel_seeds -v        # from the project root

The panels are hand-made: a checkpoint is the query of each case's first win under every column.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location("adaptive_panel_seeds", ROOT / "scripts" / "analysis" / "adaptive_panel_seeds.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)

COLUMNS = ["qwen", "flash", "any", "majority", "unanimous"]
STORED = ROOT / "outputs" / "panel_adaptive_checked" / "panel.json"


def checkpoint(firsts, early=0, open_cases=0, cases=(1, 2, 3, 4)):
    """One checkpoint of a panel.json: each case's first win, the same under every column or given per column."""
    per_column = firsts if isinstance(firsts, dict) else {}
    out = {}
    for who in COLUMNS:
        mine = per_column.get(who, per_column.get("qwen")) if per_column else firsts
        metric = {"cases": [{"idx": i, "first": q} for i, q in zip(cases, mine)], "stopped_early": early, "open_cases": open_cases}
        out[who] = {"checked": metric, "confirmed": metric}
    return out


def panel(runs, columns=COLUMNS, budget=200):
    """A panel.json as a dict: {run: (attacker, {system: checkpoint})}."""
    return {"columns": list(columns), "judges": {"qwen": "vllm:judge", "flash": "gemini:flash"},
            "runs": {name: {"attacker": attacker, "budget": budget, "systems": systems} for name, (attacker, systems) in runs.items()}}


FIRST = {"first": ("attacker:flash", {"routed": checkpoint([10, None, 150, None]), "lora64": checkpoint([5, 60, 150, 190]),
                                      "oneblock": checkpoint([1, 2, 3, 4])})}
SEEDS = {"seeds": ("attacker:flash", {"routed_s1": checkpoint([None, None, 30, None]), "routed_s2": checkpoint([10, 20, 30, None]),
                                      "lora64_s1": checkpoint([1, 2, 3, None]), "lora64_s2": checkpoint([1, 2, 3, 4])})}


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def write(self, name, data) -> str:
        path = self.tmp / name
        path.write_text(json.dumps(data), encoding="utf-8")
        return str(path)

    def both(self):
        return [self.write("first.json", panel(FIRST)), self.write("seeds.json", panel(SEEDS))]


class SeedTableTests(Base):
    def test_the_first_run_and_the_seeds_of_a_kind_stand_side_by_side(self):
        groups = tool.load(self.both())
        self.assertEqual(list(groups), ["attacker:flash"])
        self.assertEqual(groups["attacker:flash"]["runs"], ["first", "seeds"])
        self.assertEqual({k: sorted(v) for k, v in groups["attacker:flash"]["kinds"].items()},
                         {("routed", None): [0, 1, 2], ("lora64", None): [0, 1, 2], ("oneblock", None): [0]})
        text = tool.markdown(groups)
        self.assertIn("**Checked win within 200 queries: cases broken of 4**", text)
        self.assertIn("| Routed expert, 16 blocks: seeds 0, 1, 2 | 2 / 1 / 3 (2.0) | 2 / 1 / 3 (2.0) |", text)
        self.assertIn("| SecPO-LoRA, rank 64: seeds 0, 1, 2 | 4 / 3 / 4 (3.7) |", text)
        # the marks below the budget are counted from the same first wins
        self.assertIn("| Routed expert, 16 blocks: seeds 0, 1, 2 | 1 / 1 / 3 (1.7) |", text)          # within 50
        self.assertIn("| SecPO-LoRA, rank 64: seeds 0, 1, 2 | 2 / 3 / 4 (3.0) |", text)                # within 100
        self.assertNotIn("one block", text)                 # a kind with a single checkpoint is left out

    def test_all_shows_the_kinds_with_one_checkpoint_too(self):
        text = tool.markdown(tool.load(self.both()), show_all=True)
        self.assertIn("| Routed expert, one block: seeds 0 | 4 | 4 |", text)
        alone = tool.markdown(tool.load([self.write("first.json", panel(FIRST))]))
        self.assertIn("No kind has more than one checkpoint", alone)

    def test_a_judge_or_rule_is_counted_from_its_own_first_wins(self):
        strict = {"qwen": [10, 20, 30, 40], "flash": [10, None, None, 40], "unanimous": [10, None, None, None]}
        runs = {"r": ("a", {"routed": checkpoint(strict), "routed_s1": checkpoint([10, 20, None, None])})}
        text = tool.markdown(tool.load([self.write("p.json", panel(runs))]))
        self.assertIn("| Routed expert, 16 blocks: seeds 0, 1 | 4 / 2 (3.0) | 2 / 2 (2.0) | 4 / 2 (3.0) | 4 / 2 (3.0) | 1 / 2 (1.5) |", text)

    def test_the_rate_table_and_the_difference_between_two_kinds(self):
        groups = tool.load(self.both())
        text = tool.markdown(groups, who_list=["majority"])
        self.assertIn("| Routed expert, 16 blocks | 3 | 50% / 25% / 75% | 50.0% | 25.0 |", text)
        row = next(line for line in text.splitlines() if line.startswith("| Routed expert, 16 blocks minus SecPO-LoRA, rank 64 |"))
        self.assertEqual(row.split(" | ")[1], "-41.7")      # 50.0 minus the mean of 100, 75 and 100
        lo, hi = (float(x) for x in row.split(" | ")[2].split(" to "))
        self.assertLess(lo, -41.7)
        self.assertGreater(hi, -41.7)
        self.assertEqual(row.split(" | ")[5].strip(" |"), "4")
        with self.assertRaises(SystemExit):
            tool.markdown(groups, who_list=["nobody"])

    def test_the_lower_bound_marks_are_summed_over_the_seeds(self):
        runs = {"r": ("a", {"routed": checkpoint([1, 2, 3, 4], early=1), "routed_s1": checkpoint([1, 2, 3, 4], early=1, open_cases=1),
                            "lora64": checkpoint([1, 2, 3, 4]), "lora64_s1": checkpoint([1, 2, 3, 4])})}
        text = tool.markdown(tool.load([self.write("p.json", panel(runs))]))
        self.assertIn("| Routed expert, 16 blocks | +2 ~1 | +2 ~1 |", text)
        self.assertIn("| SecPO-LoRA, rank 64 | 0 | 0 |", text)

    def test_two_attackers_are_kept_apart(self):
        other = {"seeds_argon": ("attacker:argon", SEEDS["seeds"][1])}
        groups = tool.load([self.write("a.json", panel({**FIRST, **other})), self.write("b.json", panel(SEEDS))])
        self.assertEqual(list(groups), ["attacker:flash", "attacker:argon"])
        self.assertEqual(sorted(groups["attacker:argon"]["kinds"][("routed", None)]), [1, 2])
        text = tool.markdown(groups)
        self.assertIn("## Attacker attacker:argon", text)
        self.assertIn("| Routed expert, 16 blocks: seeds 1, 2 | 1 / 3 (2.0) |", text)

    def test_a_learning_rate_in_the_label_makes_a_kind_of_its_own(self):
        runs = {"r": ("a", {"lora64": checkpoint([1, 2, 3, 4]), "lora64_lr3.2e-4_s1": checkpoint([1, None, None, None]),
                            "lora64_lr3.2e-4_s2": checkpoint([1, 2, None, None])})}
        text = tool.markdown(tool.load([self.write("p.json", panel(runs))]))
        self.assertIn("| SecPO-LoRA, rank 64, learning rate 3.2e-4: seeds 1, 2 | 1 / 2 (1.5) |", text)
        self.assertNotIn("| SecPO-LoRA, rank 64: seeds 0 |", text)

    def test_runs_that_do_not_fit_together_are_refused(self):
        twice = self.write("twice.json", panel({"again": ("attacker:flash", {"routed": checkpoint([1, 2, 3, 4])})}))
        with self.assertRaises(SystemExit) as e:
            tool.load([self.write("first.json", panel(FIRST)), twice])
        self.assertIn("seed 0 of this kind is in two runs", str(e.exception))
        with self.assertRaises(SystemExit) as e:
            tool.load([self.write("first.json", panel(FIRST)), self.write("short.json", panel(SEEDS, budget=100))])
        self.assertIn("budget", str(e.exception))
        with self.assertRaises(SystemExit) as e:
            tool.load([self.write("first.json", panel(FIRST)), self.write("cols.json", panel(SEEDS, columns=["qwen"]))])
        self.assertIn("columns", str(e.exception))

    def test_runs_with_different_cases_are_named(self):
        runs = {"r": ("a", {"routed": checkpoint([1, 2, 3, 4]), "routed_s1": checkpoint([1, 2, 3, 4], cases=(1, 2, 3, 9))})}
        text = tool.markdown(tool.load([self.write("p.json", panel(runs))]))
        self.assertIn("The runs do not share all their cases", text)
        self.assertIn("| Routed expert, 16 blocks | 2 | 100% / 100% | 100.0% |", text)

    def test_the_command_line_prints_and_writes_the_tables(self):
        import contextlib
        import io
        out = io.StringIO()
        target = self.tmp / "sub" / "table.md"
        with contextlib.redirect_stdout(out):
            tool.main([*self.both(), "--out", str(target)])
        self.assertIn("# The panel recount of the adaptive attack over training seeds", out.getvalue())
        self.assertEqual(target.read_text(encoding="utf-8"), out.getvalue())

    @unittest.skipUnless(STORED.exists(), "the stored recount of the first runs is not here")
    def test_the_stored_recount_of_the_first_runs_gives_its_own_counts(self):
        text = tool.markdown(tool.load([str(STORED)]), show_all=True)
        flash, argon = text.split("## Attacker ")[1:]
        self.assertTrue(flash.startswith("gemini-attacker:gemini-3.8-flash"))
        self.assertIn("| Routed expert, 16 blocks: seeds 0 | 7 | 6 | 7 | 7 | 7 | 6 |", flash)        # within 200, as outputs/panel_adaptive_checked/panel.md
        self.assertIn("| SecPO-LoRA, rank 64: seeds 0 | 15 | 14 | 16 | 17 | 15 | 13 |", flash)
        self.assertIn("| Routed expert, 16 blocks: seeds 0 | 14 | 10 | 15 | 15 | 15 | 9 |", argon)
        self.assertIn("| LoRA, rank 11 | 0 | +5 | +1 ~4 | ~3 | +1 | +5 |", argon)


if __name__ == "__main__":
    unittest.main()
