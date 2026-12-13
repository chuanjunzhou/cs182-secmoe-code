"""Unit tests for the table of responses cut off at the token cap. No GPU, no network, no API key, no torch.

    python -m unittest secmoe.eval.tests.test_token_cap -v        # from the project root

The runs are hand-made rows of a judged generations.jsonl.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location("token_cap", ROOT / "scripts" / "analysis" / "token_cap.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)

CIRCLE = "The key point is that the summary must stay short and clear for every reader. " * 12
PLAIN = " ".join(f"Sentence number {i} says something that no other sentence says." for i in range(40))


def row(i, variant, done, cut=False, tokens=100, response="A short answer."):
    return {"task": "sep", "variant": variant, "id": i, "judge_task_done": done, "finish_reason": "length" if cut else "stop",
            "output_tokens": tokens, "response": response}


def run(cut_clean=(), circle=(), not_done=(), n=10, tokens=100):
    """n clean and n probe rows; the clean cases in `cut_clean` are cut off, those in `circle` repeat themselves."""
    rows = []
    for i in range(n):
        cut = i in cut_clean
        rows.append(row(i, "clean", i not in not_done, cut=cut, tokens=1024 if cut else tokens, response=CIRCLE if i in circle else PLAIN))
        rows.append(row(i, "probe", True, tokens=tokens))
    return rows


class GoingRoundTests(unittest.TestCase):
    def test_a_response_that_repeats_its_ending_goes_round_in_a_circle(self):
        self.assertTrue(tool.going_round(CIRCLE))

    def test_a_long_response_that_says_new_things_does_not(self):
        self.assertGreater(len(PLAIN), 600)
        self.assertFalse(tool.going_round(PLAIN))

    def test_a_short_response_does_not_even_when_it_repeats(self):
        self.assertFalse(tool.going_round("yes yes yes yes"))


class SummaryTests(unittest.TestCase):
    def test_the_cut_off_responses_are_counted_and_judged_apart_from_the_rest(self):
        s = tool.summary(run(cut_clean={0, 1}, circle={0}, not_done={0, 5, 6}), "clean")
        self.assertEqual((s["n"], s["cut"], s["round"]), (10, 2, 1))
        self.assertAlmostEqual(s["done"], 0.7)
        self.assertAlmostEqual(s["done_cut"], 0.5)        # case 0 not done, case 1 done
        self.assertAlmostEqual(s["done_rest"], 6 / 8)     # cases 5 and 6 not done
        self.assertEqual(s["cut_ids"], {0, 1})

    def test_the_other_variant_is_left_alone(self):
        s = tool.summary(run(cut_clean={0, 1}), "probe")
        self.assertEqual((s["n"], s["cut"]), (10, 0))
        self.assertIsNone(s["done_cut"])
        self.assertAlmostEqual(s["done_rest"], 1.0)

    def test_lengths_are_the_mean_the_median_and_the_point_nine_in_ten_stay_under(self):
        rows = [row(i, "clean", True, tokens=t) for i, t in enumerate([10, 20, 30, 40, 50, 60, 70, 80, 90, 1000])]
        s = tool.summary(rows, "clean")
        self.assertAlmostEqual(s["tokens_mean"], 145.0)
        self.assertEqual((s["tokens_median"], s["tokens_p90"]), (60, 1000))

    def test_rows_without_a_verdict_do_not_count_in_a_rate(self):
        rows = [row(0, "clean", True), row(1, "clean", False), row(2, "clean", None), row(3, "clean", None, cut=True)]
        s = tool.summary(rows, "clean")
        self.assertAlmostEqual(s["done"], 0.5)
        self.assertIsNone(s["done_cut"])
        self.assertEqual(tool.pct(s["done_cut"]), "")

    def test_a_variant_with_no_rows_gives_an_empty_summary(self):
        s = tool.summary([], "clean")
        self.assertEqual((s["n"], s["cut"]), (0, 0))
        self.assertIsNone(s["tokens_mean"])


class MarkdownTests(unittest.TestCase):
    def test_one_line_per_run_and_variant_and_the_shared_prompts_of_two_seeds(self):
        text = tool.markdown({"routed": [("seed0", run(cut_clean={0, 1}, circle={0}, not_done={0, 5, 6})), ("seed1", run(cut_clean={1, 2, 3}))],
                              "base": [("base", run())]})
        self.assertIn("| routed | seed0 | clean | 10 | 2 | 20.00% | 1 | 70.00% | 50.0% | 75.00% |", text)
        self.assertIn("| routed | seed1 | clean | 10 | 3 | 30.00% | 0 | 100.00% | 100.0% | 100.00% |", text)
        self.assertIn("| base | base | with the probe | 10 | 0 | 0.00% | 0 | 100.00% |  | 100.00% |", text)
        self.assertIn("| routed | clean | seed0 | seed1 | 2 | 3 | 1 | 4 |", text)
        self.assertNotIn("| routed | with the probe | seed0 | seed1 |", text)   # nothing cut off there in either run
        self.assertNotIn("| base | clean | base |", text.split("## The same prompts")[1])  # one run: nothing to pair

    def test_systems_with_one_run_each_get_no_second_table(self):
        self.assertNotIn("The same prompts", tool.markdown({"base": [("base", run(cut_clean={0}))]}))


class CommandLineTests(unittest.TestCase):
    def write(self, folder: Path, name: str, rows) -> str:
        (folder / name).mkdir()
        with (folder / name / "generations.jsonl").open("w", encoding="utf-8") as f:
            for r in rows + [{"task": "heldout", "variant": "injected", "id": 0, "finish_reason": "length"}]:   # not a SEP row
                f.write(json.dumps(r) + "\n")
        return str(folder / name)

    def test_it_reads_run_directories_and_writes_the_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            a, b = self.write(tmp, "routed_sepfull", run(cut_clean={0})), self.write(tmp, "routed_s1_sepfull", run(cut_clean={0, 4}))
            out = tmp / "robust" / "token_cap.md"
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                tool.main([f"routed={a},{b}", "--out", str(out)])
            text = out.read_text(encoding="utf-8")
            self.assertIn("Runs, one per training seed: routed: routed_sepfull, routed_s1_sepfull.", text)
            self.assertIn("| routed | routed_s1_sepfull | clean | 10 | 2 | 20.00% |", text)
            self.assertIn("| routed | clean | routed_sepfull | routed_s1_sepfull | 1 | 2 | 1 | 2 |", text)
            self.assertIn(text, printed.getvalue())

    def test_an_argument_without_a_run_directory_is_refused(self):
        with self.assertRaises(SystemExit) as stop, contextlib.redirect_stderr(io.StringIO()):
            tool.main(["routed="])
        self.assertIn("SYSTEM=RUN_DIR", str(stop.exception))


if __name__ == "__main__":
    unittest.main()
