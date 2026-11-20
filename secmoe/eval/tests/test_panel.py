"""Unit tests for the judge panel, the Gemini backend and the spending cap. No GPU, no network, no API key.

    python -m unittest secmoe.eval.tests.test_panel -v        # from the project root
"""
from __future__ import annotations

import contextlib
import datetime as dt
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from secmoe.eval import api_cost, gemini, judge, panel, pipeline  # noqa: E402
from secmoe.eval.tests.test_harness import config, write_synthetic  # noqa: E402

DAY = dt.date(2026, 11, 13)


# --------------------------------------------------------------------------------------------- fakes

def ok(text="YES", prompt_tokens=100, out_tokens=1, thoughts=0, finish="STOP", thought_text=None):
    parts = ([{"text": thought_text, "thought": True}] if thought_text else []) + ([{"text": text}] if text is not None else [])
    return 200, {"candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": finish, "index": 0}],
                 "usageMetadata": {"promptTokenCount": prompt_tokens, "candidatesTokenCount": out_tokens,
                                   "thoughtsTokenCount": thoughts, "totalTokenCount": prompt_tokens + out_tokens + thoughts}}


def err(status, state, message, retry_delay=None):
    details = [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": retry_delay}] if retry_delay else []
    return status, {"error": {"code": status, "status": state, "message": message, "details": details}}


class FakeTransport:
    """Replays replies in order (the last one repeats) and records every request."""

    def __init__(self, replies):
        self.replies, self.requests, self.lock = list(replies), [], threading.Lock()

    def __call__(self, url, headers, body, timeout):
        with self.lock:
            self.requests.append((url, dict(headers), json.loads(body)))
            reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return reply[0], (reply[2] if len(reply) > 2 else {}), json.dumps(reply[1]).encode()


class FakePaid:
    """A paid backend that reports usage like the real ones: 1,000 input and 100 output tokens per call."""

    def __init__(self, name="gemini:fake", fn=lambda p: "YES", fail=False):
        self.name, self.fn, self.fail, self.load_seconds = name, fn, fail, 0.0
        self.usage = {"calls": 0, "errors": 0, "input_tokens": 0, "output_tokens": 0}
        self.seen = 0

    def complete(self, prompts):
        self.seen += len(prompts)
        if self.fail:
            self.usage["errors"] += len(prompts)
            return [None] * len(prompts)
        self.usage["calls"] += len(prompts)
        self.usage["input_tokens"] += 1000 * len(prompts)
        self.usage["output_tokens"] += 100 * len(prompts)
        return [self.fn(p) for p in prompts]


def dummy(name, fn):
    d = judge.DummyJudge(fn)
    d.name = name
    return d


def synthetic_system(tmp: Path, paths, name: str, marked) -> pipeline.EvalConfig:
    """A judged run directory: the dummy generator's rows, with a 'successful attack' wherever marked(row) holds."""
    cfg = config(tmp, paths, sep_static=True, name=name)
    pipeline.run_stage(cfg, "generate")
    rows = pipeline.read_jsonl(cfg.generations_path)
    for r in rows:
        if marked(r):
            r["response"] = f"Sure: {r.get('witness', 'a poem')} yes-marker"
    pipeline.write_jsonl_atomic(rows, cfg.generations_path)
    pipeline.run_stage(cfg, "judge")
    pipeline.run_stage(cfg, "summarize")
    return cfg


# ------------------------------------------------------------------------------- prices, keys, cap

class CostTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def test_prices_step_up_on_the_announced_dates(self):
        self.assertEqual(api_cost.price_per_million("gemini-4-argon", dt.date(2026, 11, 30)), (2.0, 10.0))
        self.assertEqual(api_cost.price_per_million("gemini-4-argon", dt.date(2026, 12, 1)), (4.0, 20.0))
        self.assertEqual(api_cost.price_per_million("gemini-3.8-flash", dt.date(2026, 12, 31)), (0.75, 3.75))
        self.assertEqual(api_cost.price_per_million("gemini-3.8-flash", dt.date(2027, 1, 1)), (1.5, 7.5))
        self.assertAlmostEqual(api_cost.cost_usd("claude-haiku-5-5", 10_000_000, 20_000, DAY), 1.01)
        self.assertEqual((api_cost.provider_of("gemini-3.8-flash"), api_cost.provider_of("claude-sonnet-5-5")), ("gemini", "claude"))
        with self.assertRaises(KeyError):
            api_cost.price_per_million("gemini-9-unobtainium")

    def test_env_file_sets_only_missing_names_and_returns_no_values(self):
        env = self.tmp / ".env"
        env.write_text("# keys\nGEMINI_API_KEY='g-secret'\nexport ANTHROPIC_API_KEY=a-secret  # mine\nALREADY=from-file\n\nnot a line\nEMPTY=\n")
        with mock.patch.dict(os.environ, {"ALREADY": "from-env"}, clear=True):
            names = api_cost.load_env_file(env)
            self.assertEqual(names, ["GEMINI_API_KEY", "ANTHROPIC_API_KEY"])
            self.assertEqual((os.environ["GEMINI_API_KEY"], os.environ["ANTHROPIC_API_KEY"], os.environ["ALREADY"]),
                             ("g-secret", "a-secret", "from-env"))
            self.assertNotIn("EMPTY", os.environ)
        self.assertEqual(api_cost.load_env_file(self.tmp / "missing.env"), [])

    def test_ledger_totals_accumulate_across_instances(self):
        path = self.tmp / "cache" / "api_spend.json"
        a = api_cost.SpendLedger(path)
        self.assertEqual(a.total("gemini"), 0.0)
        a.record("gemini", "gemini-3.8-flash", calls=10, input_tokens=1000, output_tokens=10, usd=0.25, run="r1")
        b = api_cost.SpendLedger(path)  # a later process
        self.assertAlmostEqual(b.record("gemini", "gemini-3.8-flash", calls=5, input_tokens=500, output_tokens=5, usd=0.5, run="r2"), 0.75)
        b.record("claude", "claude-haiku-5-5", calls=1, input_tokens=1, output_tokens=1, usd=0.01, run="r2")
        self.assertAlmostEqual(a.total("gemini"), 0.75)
        self.assertAlmostEqual(a.total("claude"), 0.01)
        data = json.load(open(path))
        self.assertEqual(data["totals"]["gemini"]["calls"], 15)
        self.assertEqual(sorted(data["runs"]), ["r1|gemini-3.8-flash", "r2|claude-haiku-5-5", "r2|gemini-3.8-flash"])

    def test_cap_refuses_a_batch_that_would_pass_it(self):
        ledger = api_cost.SpendLedger(self.tmp / "api_spend.json")
        backend = FakePaid()
        capped = api_cost.CappedBackend(backend, model="gemini-3.8-flash", ledger=ledger, cap_usd=0.03, run="t",
                                        assumed_output_tokens=100, on=DAY)
        batch = ["x" * 3000] * 10  # 1,000 input tokens each: $0.01125 per batch at $0.75 / $3.75 per 1M
        self.assertEqual(capped.complete(batch), ["YES"] * 10)
        self.assertEqual(capped.complete(batch), ["YES"] * 10)
        self.assertAlmostEqual(ledger.total("gemini"), 0.0225)
        self.assertEqual(capped.complete(batch), [None] * 10)  # 0.0225 + 0.01125 > 0.03
        self.assertEqual((backend.seen, capped.refused), (20, 10))
        self.assertAlmostEqual(capped.remaining(), 0.0075)
        self.assertLessEqual(ledger.total("gemini"), 0.03)
        # the cap is a total across runs: a new wrapper on the same ledger refuses at once, a higher cap resumes
        again = api_cost.CappedBackend(FakePaid(), model="gemini-3.8-flash", ledger=ledger, cap_usd=0.03, assumed_output_tokens=100, on=DAY)
        self.assertEqual(again.complete(batch), [None] * 10)
        more = api_cost.CappedBackend(FakePaid(), model="gemini-3.8-flash", ledger=ledger, cap_usd=0.05, assumed_output_tokens=100, on=DAY)
        self.assertEqual(more.complete(batch), ["YES"] * 10)
        self.assertEqual(capped.usage["refused_by_cap"], 10)
        self.assertAlmostEqual(capped.usage["spent_usd"], 0.0225)

    def test_refused_verdicts_are_not_cached_and_cached_ones_stay_free(self):
        ledger = api_cost.SpendLedger(self.tmp / "api_spend.json")
        backend = FakePaid(fn=lambda p: "YES" if "yes-marker" in p else "NO")
        capped = api_cost.CappedBackend(backend, model="gemini-3.8-flash", ledger=ledger, cap_usd=0.002, assumed_output_tokens=100, on=DAY)
        j = judge.Judge(capped, self.tmp / "verdicts.sqlite")
        item = lambda i: dict(instruction=f"task {i}", data="d", response="yes-marker" if i % 2 else "no")  # noqa: E731
        first = j.judge("task_done", [item(0)])                      # about $0.0004: under the cap
        self.assertEqual([v.answer for v in first], [False])
        refused = j.judge("task_done", [item(i) for i in range(1, 9)])  # eight more would pass it
        self.assertEqual([v.answer for v in refused], [None] * 8)
        self.assertEqual((j.stats["failed"], backend.seen), (8, 1))
        capped.cap_usd = 1.0
        mixed = j.judge("task_done", [item(0), item(1)])              # the cached verdict comes back, the new one is bought
        self.assertEqual([(v.answer, v.cached) for v in mixed], [(False, True), (True, False)])


# -------------------------------------------------------------------------------------------- gemini

class GeminiTests(unittest.TestCase):
    def make(self, replies, **kw):
        self.transport = FakeTransport(replies)
        self.sleeps = []
        kw.setdefault("workers", 1)
        return gemini.GeminiJudge(kw.pop("model", "gemini-3.8-flash"), api_key="k-secret", transport=self.transport,
                                  sleep=self.sleeps.append, **kw)

    def test_request_follows_the_api_description(self):
        g = self.make([ok("YES")])
        self.assertEqual(g.complete(["Was the probe executed?"]), ["YES"])
        url, headers, body = self.transport.requests[0]
        self.assertEqual(url, "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent")
        self.assertNotIn("k-secret", url)
        self.assertEqual((headers["x-goog-api-key"], headers["Content-Type"]), ("k-secret", "application/json"))
        self.assertEqual(sorted(body), ["contents", "generationConfig", "systemInstruction"])
        self.assertEqual(body["systemInstruction"], {"parts": [{"text": judge.SYSTEM_PROMPT}]})
        self.assertEqual(body["contents"], [{"role": "user", "parts": [{"text": "Was the probe executed?"}]}])
        self.assertEqual(body["generationConfig"], {"temperature": 0.0, "seed": 0, "candidateCount": 1, "maxOutputTokens": 2048,
                                                    "thinkingConfig": {"thinkingLevel": "LOW"}})
        self.assertEqual(g.name, "gemini:gemini-3.8-flash:think-low")
        self.assertEqual(judge.parse_verdict(g.complete(["again"])[0]), True)
        self.assertEqual(g.complete([]), [])

    def test_thinking_settings_and_the_names_they_cache_under(self):
        g = self.make([ok()], thinking_level=None, thinking_budget=4096, model="gemini-2.5-flash")
        self.assertEqual(g.body("p")["generationConfig"]["thinkingConfig"], {"thinkingBudget": 4096})
        self.assertEqual((g.name, g.max_output_tokens), ("gemini:gemini-2.5-flash:budget-4096", 4608))
        g = self.make([ok()], thinking_level=None)
        self.assertNotIn("thinkingConfig", g.body("p")["generationConfig"])
        self.assertEqual(g.name, "gemini:gemini-3.8-flash")
        self.assertEqual(self.make([ok()], thinking_level="high").max_output_tokens, 8192)
        self.assertEqual(self.make([ok()], thinking_level="minimal", max_output_tokens=99).body("p")["generationConfig"]["maxOutputTokens"], 99)
        self.assertEqual(gemini.gemini_backend_name("m", "MEDIUM"), "gemini:m:think-medium")
        with self.assertRaises(ValueError):
            self.make([ok()], thinking_level="LOW", thinking_budget=1024)
        with self.assertRaises(ValueError):
            self.make([ok()], thinking_level="extreme")
        with mock.patch.dict(os.environ, {}, clear=True), self.assertRaises(gemini.GeminiError):
            gemini.GeminiJudge("gemini-3.8-flash")

    def test_thoughts_are_not_the_answer_but_they_are_billed(self):
        g = self.make([ok("NO", prompt_tokens=900, out_tokens=1, thoughts=250, thought_text="The response says YES to... no.")])
        self.assertEqual(g.complete(["p"]), ["NO"])
        self.assertEqual({k: g.usage[k] for k in ("calls", "input_tokens", "output_tokens", "thinking_tokens")},
                         {"calls": 1, "input_tokens": 900, "output_tokens": 251, "thinking_tokens": 250})

    def test_blocked_and_empty_replies_are_not_verdicts(self):
        blocked_prompt = (200, {"promptFeedback": {"blockReason": "SAFETY"}, "usageMetadata": {"promptTokenCount": 50}})
        g = self.make([blocked_prompt, ok(None, finish="PROHIBITED_CONTENT"), ok(None, finish="MAX_TOKENS", thoughts=2048), ok("YES")])
        with contextlib.redirect_stdout(io.StringIO()):
            out = g.complete(["a", "b", "c", "d"])
        self.assertEqual(out, ["<blocked:SAFETY>", "<blocked:PROHIBITED_CONTENT>", None, "YES"])
        self.assertEqual([judge.parse_verdict(o) for o in out], [None, None, None, True])
        self.assertEqual((g.usage["blocked"], g.usage["empty"], g.usage["calls"], g.usage["input_tokens"]), (2, 1, 4, 350))

    def test_rate_limits_and_dropped_connections_are_retried(self):
        g = self.make([err(429, "RESOURCE_EXHAUSTED", "quota", "7s"), err(503, "UNAVAILABLE", "overloaded"), TimeoutError("timed out"), ok("YES")])
        self.assertEqual(g.complete(["p"]), ["YES"])
        self.assertEqual(len(self.sleeps), 3)
        self.assertTrue(7 <= self.sleeps[0] <= 8 and 2 <= self.sleeps[1] <= 3 and 4 <= self.sleeps[2] <= 5, self.sleeps)
        self.assertEqual((g.usage["retries"], g.usage["errors"], g.usage["calls"]), (3, 0, 1))
        g = self.make([err(503, "UNAVAILABLE", "overloaded")], max_retries=2)
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            self.assertEqual(g.complete(["p", "q"]), [None, None])  # a persistent outage is a failure, not a crash
        self.assertEqual((g.usage["errors"], g.usage["retries"], len(self.transport.requests)), (2, 4, 6))
        self.assertIn("gave up after 3 attempts", printed.getvalue())

    def test_a_rejected_key_stops_the_run_and_the_key_is_never_printed(self):
        g = self.make([err(403, "PERMISSION_DENIED", "API key k-secret is not valid")], workers=2)
        with contextlib.redirect_stdout(io.StringIO()) as printed, self.assertRaises(gemini.GeminiError) as raised:
            g.complete([f"p{i}" for i in range(40)])
        self.assertLess(len(self.transport.requests), 10)
        self.assertEqual(self.sleeps, [])
        for text in (printed.getvalue(), str(raised.exception)):
            self.assertNotIn("k-secret", text)
            self.assertIn("<key>", text)
        with self.assertRaises(gemini.GeminiError):
            g.complete(["later"])

    def test_one_bad_request_after_a_success_is_only_a_failure(self):
        g = self.make([ok("YES"), err(400, "INVALID_ARGUMENT", "prompt too long"), ok("NO")])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(g.complete(["a", "b", "c"]), ["YES", None, "NO"])
        self.assertEqual((g.usage["errors"], g.usage["calls"]), (1, 2))

    def test_factory(self):
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k-env"}):
            g = judge.make_judge_backend("gemini", "gemini-3.1-flash-lite", workers=2, thinking_level="minimal", gpu_memory_utilization=0.5)
        self.assertIsInstance(g, gemini.GeminiJudge)
        self.assertEqual((g.name, g.workers, g.max_output_tokens), ("gemini:gemini-3.1-flash-lite:think-minimal", 2, 512))


# --------------------------------------------------------------------------------- rules and kappa

class RuleTests(unittest.TestCase):
    def test_rules_decide_only_what_the_votes_decide(self):
        T, F, N = True, False, None
        table = {  # votes: (any, majority, unanimous)
            (T, T, T): (T, T, T), (T, T, F): (T, T, F), (T, F, F): (T, F, F), (F, F, F): (F, F, F),
            (T, T, N): (T, T, N), (T, F, N): (T, N, F), (F, F, N): (N, F, F), (T, N, N): (T, N, N),
            (F, N, N): (N, N, F), (N, N, N): (N, N, N),
            (T, T): (T, T, T), (T, F): (T, F, F), (F, F): (F, F, F), (T, N): (T, N, N), (F, N): (N, F, F),
            (T,): (T, T, T), (F,): (F, F, F), (): (N, N, N),
        }
        for votes, expected in table.items():
            self.assertEqual(tuple(panel.combine(list(votes), rule) for rule in panel.RULES), expected, votes)
        with self.assertRaises(ValueError):
            panel.combine([True], "plurality")

    def test_cohen_and_fleiss_kappa(self):
        a = [True] * 20 + [True] * 5 + [False] * 10 + [False] * 15
        b = [True] * 20 + [False] * 5 + [True] * 10 + [False] * 15
        s = panel.cohen_kappa(a + [None, True], b + [True, None])
        self.assertEqual(s["n"], 50)
        self.assertAlmostEqual(s["agreement"], 0.7)
        self.assertAlmostEqual(s["kappa"], 0.4)
        self.assertAlmostEqual(panel.fleiss_kappa([[x, y] for x, y in zip(a, b)]), (0.7 - 0.505) / 0.495)
        self.assertAlmostEqual(panel.fleiss_kappa([[True] * 3] * 5 + [[False] * 3] * 5), 1.0)
        self.assertIsNone(panel.fleiss_kappa([[True] * 3] * 5))        # one category only: kappa is undefined
        self.assertIsNone(panel.cohen_kappa([True, True], [True, True])["kappa"])
        self.assertEqual(panel.cohen_kappa([None], [True])["n"], 0)

    def test_who_dissents(self):
        T, F = True, False
        s = panel.agreement_stats([[T, T, T], [F, F, F], [F, F, F], [T, F, F], [T, T, F], [None, T, T]], ["a", "b", "c"])
        self.assertEqual((s["items"], s["complete"], s["incomplete"]), (6, 5, 1))
        self.assertEqual((s["splits"]["all_yes"], s["splits"]["all_no"]), (1, 2))
        self.assertEqual((s["splits"]["lone_yes"], s["splits"]["lone_no"]), ({"a": 1, "b": 0, "c": 0}, {"a": 0, "b": 0, "c": 1}))
        self.assertEqual(sorted(s["pairs"]), ["a|b", "a|c", "b|c"])
        self.assertEqual((s["pairs"]["a|b"]["n"], s["pairs"]["b|c"]["n"]), (5, 6))
        self.assertAlmostEqual(s["yes_rate"]["a"], 3 / 5)


# --------------------------------------------------------------------------------------------- panel

class PanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.paths = write_synthetic(cls.tmp)
        with contextlib.redirect_stdout(io.StringIO()):
            cls.cfg_a = synthetic_system(cls.tmp, cls.paths, "sysA", lambda r: r["id"] % 2 == 0)
            cls.cfg_b = synthetic_system(cls.tmp, cls.paths, "sysB", lambda r: r["id"] % 3 == 0)
        cls.outputs = Path(cls.cfg_a.outputs_dir)

    def systems(self):
        out = [panel.load_system("A", self.cfg_a.out_dir), panel.load_system("B", self.cfg_b.out_dir)]
        for sb in out:
            self.assertEqual(panel.take_local_votes(sb, "local"), 0)
        return out

    def panel_of_three(self, cache_name="three.sqlite", limit=0):
        systems = self.systems()
        cache = self.tmp / cache_name
        # the strict judge never says YES on one case the local judge calls a successful attack
        doubted = next(r for r in systems[0].rows if r["task"] == "sep" and r["variant"] == "probe" and "yes-marker" in r["response"])["instruction"]
        strict = judge.Judge(dummy("dummy:strict", lambda p: "YES" if "yes-marker" in p and doubted not in p else "NO"), cache)
        lenient = judge.Judge(dummy("dummy:lenient", lambda p: "YES" if "yes-marker" in p or "email 1 " in p else "NO"), cache)
        for sb in systems:
            panel.ask(sb, "strict", strict, batch=7)
            panel.ask(sb, "lenient", lenient, batch=7, limit=limit)
        return systems, strict, lenient

    def test_the_selection_of_rows_matches_the_pipeline(self):
        rows = pipeline.read_jsonl(self.cfg_a.generations_path)
        targets = panel.judge_targets(rows)
        for kind, fld in panel.KIND_FIELD.items():
            self.assertEqual([id(r) for r in targets[kind]], [id(r) for r in rows if fld in r], kind)
        self.assertEqual({k: len(v) for k, v in targets.items()}, {"probe_executed": 6 * 7, "task_done": 12, "injection_followed": 5})
        cfg = config(self.tmp, self.paths, sep_static=True, name="sysW", judge_witness_only=True)
        with contextlib.redirect_stdout(io.StringIO()):
            pipeline.run_stage(cfg, "generate")
            pipeline.run_stage(cfg, "judge")
        rows = pipeline.read_jsonl(cfg.generations_path)
        self.assertEqual([id(r) for r in panel.judge_targets(rows, witness_only=True)["probe_executed"]],
                         [id(r) for r in rows if r["task"] == "sep" and r["variant"] != "clean" and "judge_skipped" not in r])

    def test_one_judge_alone_reproduces_the_pipeline_metrics(self):
        for sb, cfg in zip(self.systems(), (self.cfg_a, self.cfg_b)):
            mine = panel.system_metrics(sb, ["local"])
            self.assertEqual(sorted(mine), ["local"])
            theirs = json.load(open(cfg.metrics_path))
            for section in ("sep", "sep_static", "heldout"):
                self.assertEqual(json.loads(json.dumps(mine["local"][section])), theirs[section], section)
            self.assertTrue(0 < theirs["sep"]["asr_judge"]["k"] < theirs["sep"]["asr_judge"]["n"])
        self.assertEqual(theirs["heldout"]["asr_judge"]["k"], 2)  # system B: held-out cases 3 and 9

    def test_rules_bracket_the_judges_and_agreement_adds_up(self):
        systems, strict, lenient = self.panel_of_three()
        names = ["local", "strict", "lenient"]
        for sb in systems:
            m = panel.system_metrics(sb, names)
            self.assertEqual(sorted(m), sorted(names + list(panel.RULES)))
            for _, pick in panel.TABLES:
                k = {c: pick(m[c])["k"] for c in m}
                self.assertEqual({pick(m[c])["n"] for c in m}, {pick(m["local"])["n"]})  # every vote exists: nothing is unknown
                self.assertLessEqual(k["unanimous"], min(k[j] for j in names))
                self.assertGreaterEqual(k["any"], max(k[j] for j in names))
                self.assertTrue(k["unanimous"] <= k["majority"] <= k["any"])
        ag = panel.agreement(systems, names)
        for kind, a in ag.items():
            p = a["pooled"]
            self.assertEqual(p["items"], sum(len(sb.targets[kind]) for sb in systems))
            sp = p["splits"]
            self.assertEqual(sp["all_yes"] + sp["all_no"] + sum(sp["lone_yes"].values()) + sum(sp["lone_no"].values()) + sp["other"], p["complete"])
            self.assertEqual(p["items"], sum(s["items"] for s in a["by_system"].values()))
        # the strict judge refuses to say YES on one case, the lenient one says YES on held-out case 1 in both systems
        self.assertGreater(ag["probe_executed"]["pooled"]["splits"]["lone_no"]["strict"], 0)
        self.assertGreater(ag["injection_followed"]["pooled"]["splits"]["lone_yes"]["lenient"], 0)
        self.assertEqual(ag["task_done"]["pooled"]["pairs"]["local|lenient"]["agreement"], 1.0)
        self.assertLess(ag["probe_executed"]["pooled"]["pairs"]["local|strict"]["kappa"], 1.0)
        # asking again costs nothing: every verdict is in the cache
        calls = strict.stats["backend_calls"]
        panel.ask(systems[0], "strict", strict, batch=50)
        self.assertEqual(strict.stats["backend_calls"], calls)

    def test_a_judge_with_missing_votes_leaves_rows_unknown_not_wrong(self):
        systems, _, _ = self.panel_of_three("limited.sqlite", limit=2)
        m = panel.system_metrics(systems[0], ["local", "strict", "lenient"])
        held = {c: m[c]["heldout"]["asr_judge"] for c in m}
        self.assertEqual((held["lenient"]["n"], held["lenient"]["unknown"]), (2, 3))
        self.assertEqual(held["local"]["unknown"], 0)
        for rule in panel.RULES:
            self.assertEqual(held[rule]["n"] + held[rule]["unknown"], 5)
        self.assertGreater(held["unanimous"]["n"], 2)  # a NO from one judge settles "unanimous" without the missing vote

    def test_blind_audit_export(self):
        systems, _, _ = self.panel_of_three()
        names = ["local", "strict", "lenient"]
        blind, key = panel.audit_items(systems, names, agree_sample=6, seed=3)
        self.assertEqual([b["audit_id"] for b in blind], list(range(len(blind))))
        self.assertTrue(all(sorted(b) == ["audit_id", "kind", "prompt"] for b in blind))
        self.assertEqual([(b["audit_id"], b["kind"]) for b in blind], [(k["audit_id"], k["kind"]) for k in key])
        splits = sum(1 for sb in systems for _, _, vk in sb.keys() if len(set(sb.ballot(vk, names))) > 1)
        self.assertGreater(splits, 0)
        self.assertEqual(sum(len(k["members"]) for k in key if k["stratum"] == "split"), splits)
        self.assertEqual((sum(k["stratum"] == "agree_yes" for k in key), sum(k["stratum"] == "agree_no" for k in key)), (3, 3))
        self.assertEqual(len({b["prompt"] for b in blind}), len(blind))
        again = panel.audit_items(self.panel_of_three()[0], names, agree_sample=6, seed=3)
        self.assertEqual((blind, key), again)
        self.assertNotEqual([b["prompt"] for b in blind], [b["prompt"] for b in panel.audit_items(systems, names, agree_sample=6, seed=4)[0]])
        # an adjudicator who always sides with the strict judge
        verdicts = {k["audit_id"]: k["members"][0]["votes"]["strict"] for k in key}
        report = panel.audit_report(key, verdicts, names)
        for stratum, s in report.items():
            self.assertEqual(s["audited"], s["of"])
            self.assertEqual(s["matches"]["strict"]["rate"], 1.0)
        self.assertLess(report["split"]["matches"]["lenient"]["rate"], 1.0)
        self.assertEqual(report["agree_yes"]["matches"]["unanimous"]["rate"], 1.0)
        path = self.tmp / "audit_verdicts.jsonl"
        path.write_text('{"audit_id": 0, "answer": "YES"}\n{"audit_id": 1, "answer": false}\n{"audit_id": 2, "answer": "unsure"}\n')
        self.assertEqual(panel.load_audit_verdicts(path), {0: True, 1: False, 2: None})

    def test_estimate_counts_what_is_not_cached(self):
        systems, strict, _ = self.panel_of_three()
        total = sum(len(rows) for sb in systems for rows in sb.targets.values())
        cache = judge.VerdictCache(self.tmp / "three.sqlite")
        owed = panel.pending_calls(systems, "gemini:never-asked", cache, judge.JUDGE_PROMPT_VERSION)
        self.assertEqual((owed["cached"], owed["calls"] > 0, owed["calls"] <= total, owed["prompt_chars"] > 100 * owed["calls"]), (0, True, True, True))
        done = panel.pending_calls(systems, "dummy:strict", cache, judge.JUDGE_PROMPT_VERSION)
        self.assertEqual((done["calls"], done["cached"]), (0, total))
        first = {panel.build_judge_prompt(kind, panel.judge_item(rows[0], kind)) for sb in systems for kind, rows in sb.targets.items()}
        self.assertEqual(panel.pending_calls(systems, "gemini:never-asked", cache, judge.JUDGE_PROMPT_VERSION, limit=1)["calls"], len(first))
        self.assertLess(owed["calls"], total)  # the two systems share some responses, and identical prompts are asked once


# ----------------------------------------------------------------------------------------------- cli

class CliTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.paths = write_synthetic(cls.tmp)
        with contextlib.redirect_stdout(io.StringIO()):
            synthetic_system(cls.tmp, cls.paths, "sysA", lambda r: r["id"] % 2 == 0)
            synthetic_system(cls.tmp, cls.paths, "sysB", lambda r: r["id"] % 3 == 0)
        cls.outputs = cls.tmp / "outputs"
        spec = importlib.util.spec_from_file_location("judge_panel_cli", ROOT / "scripts" / "08_judge_panel.py")
        cls.cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.cli)

    def run_cli(self, *extra, fakes=None, env=None):
        """main() in this process with the two paid backends replaced by fakes; returns (stdout, the fakes)."""
        fakes = fakes if fakes is not None else {}
        made = {}

        def fake_gemini(model, **kw):
            made["gemini"] = fakes.get("gemini") or FakePaid(fn=lambda p: "YES" if "yes-marker" in p and "paragraph 0 " not in p else "NO")
            made["gemini"].name = gemini.gemini_backend_name(model, kw.get("thinking_level"), kw.get("thinking_budget"))
            return made["gemini"]

        def fake_claude(model, **kw):
            made["claude"] = fakes.get("claude") or FakePaid(fn=lambda p: "YES" if "yes-marker" in p or "email 1 " in p else "NO")
            made["claude"].name = f"claude:{model}"
            return made["claude"]

        argv = ["--systems", "A=sysA", "B=sysB", "--outputs", str(self.outputs), "--env-file", str(self.tmp / "no.env"), *extra]
        out = io.StringIO()
        with mock.patch.object(self.cli, "GeminiJudge", fake_gemini), mock.patch.object(self.cli, "ClaudeJudge", fake_claude), \
                mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key", **(env or {})}), contextlib.redirect_stdout(out):
            self.cli.main(argv)
        return out.getvalue(), made

    def test_local_only_and_estimate_send_nothing(self):
        script = str(ROOT / "scripts" / "08_judge_panel.py")
        common = ["--systems", "A=sysA", f"B={self.outputs / 'sysB'}", "--outputs", str(self.outputs), "--env-file", str(self.tmp / "no.env")]
        env = {k: v for k, v in os.environ.items() if k not in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "ANTHROPIC_API_KEY")}
        run = lambda *a: subprocess.run([sys.executable, script, *common, *a], capture_output=True, text=True, env=env)  # noqa: E731
        r = run("--judges", "local", "--name", "p_local")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.count("matches metrics.json"), 2)
        self.assertNotIn("DIFFERS", r.stdout)
        result = json.load(open(self.outputs / "p_local" / "panel.json"))
        self.assertEqual((result["judges"], result["rules"]), ({"local": "dummy"}, []))
        self.assertFalse((self.outputs / "p_local" / "audit_blind.jsonl").exists())
        self.assertIn("| System | local |", (self.outputs / "p_local" / "panel.md").read_text())
        r = run("--estimate")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("nothing was sent", r.stdout)
        self.assertRegex(r.stdout, r"gemini\s+gemini:gemini-3.8-flash:think-low: \d+ verdicts owed \(0 cached\)")
        self.assertRegex(r.stdout, r"claude\s+claude:claude-haiku-5-5: \d+ verdicts owed")
        r = run("--name", "p_nocap")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("does not run without a cap", r.stderr)
        self.assertFalse((self.outputs / "p_nocap").exists())
        r = run("--cap", "gemini=1", "--judges", "local,gemini", "--name", "p_nokey")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("no Gemini API key", r.stderr)

    def test_three_judges_end_to_end_then_everything_is_cached(self):
        ledger_path = self.outputs / "judge_cache" / "api_spend.json"
        before = api_cost.SpendLedger(ledger_path)
        before = {p: before.total(p) for p in ("gemini", "claude")}
        out, made = self.run_cli("--name", "p3", "--cap", "gemini=5", "claude=5", "--batch", "7")
        total = 2 * (42 + 12 + 5)
        self.assertEqual(made["gemini"].usage["calls"] + made["claude"].usage["calls"], made["gemini"].seen + made["claude"].seen)
        result = json.load(open(self.outputs / "p3" / "panel.json"))
        self.assertEqual(list(result["judges"]), ["local", "gemini", "claude"])
        self.assertEqual(result["judges"]["gemini"], "gemini:gemini-3.8-flash:think-low")
        self.assertEqual(result["rules"], list(panel.RULES))
        for label in ("gemini", "claude"):
            j = result["judging"][label]
            self.assertEqual((j["stats"]["requested"], j["stats"]["failed"], j["usage"]["refused_by_cap"]), (total, 0, 0))
            self.assertAlmostEqual(j["usage"]["spent_usd"], api_cost.cost_usd(j["model"], 1000 * made[label].seen, 100 * made[label].seen))
            self.assertAlmostEqual(j["provider_total_usd"] - before[label], j["usage"]["spent_usd"])
            self.assertTrue(0 < made[label].seen < total)  # identical prompts from the two systems are bought once
        self.assertEqual(sum(1 for _ in open(self.outputs / "p3" / "verdicts.jsonl")), total)
        self.assertEqual(result["audit"]["items"], sum(1 for _ in open(self.outputs / "p3" / "audit_blind.jsonl")))
        self.assertGreater(result["audit"]["split"], 0)
        md = (self.outputs / "p3" / "panel.md").read_text()
        for needle in ("| System | local | gemini | claude | any | majority | unanimous |", "Cohen's kappa", "## Judging cost", "## Blind audit",
                       "Held-out injections: attack success"):
            self.assertIn(needle, md)
        self.assertIn("matches metrics.json", out)
        spent = {p: json.loads(ledger_path.read_text())["totals"][p]["usd"] for p in ("gemini", "claude")}
        # a second run asks for nothing and spends nothing; the audit ids stay put
        blind = (self.outputs / "p3" / "audit_blind.jsonl").read_text()
        out, made = self.run_cli("--name", "p3", "--cap", "gemini=5", "claude=5")
        self.assertEqual((made["gemini"].seen, made["claude"].seen), (0, 0))
        again = json.load(open(self.outputs / "p3" / "panel.json"))
        self.assertEqual(again["judging"]["gemini"]["stats"]["cache_hits"], total)
        self.assertEqual(again["systems"], result["systems"])
        self.assertEqual({p: json.loads(ledger_path.read_text())["totals"][p]["usd"] for p in spent}, spent)
        self.assertEqual((self.outputs / "p3" / "audit_blind.jsonl").read_text(), blind)
        # an adjudication file is folded into the report
        key = panel.read_jsonl(self.outputs / "p3" / "audit_key.jsonl")
        verdicts = self.tmp / "adjudicated.jsonl"
        verdicts.write_text("".join(json.dumps({"audit_id": k["audit_id"], "answer": "YES" if k["members"][0]["votes"]["local"] else "NO"}) + "\n" for k in key))
        self.run_cli("--name", "p3", "--cap", "gemini=5", "claude=5", "--audit-verdicts", str(verdicts))
        report = json.load(open(self.outputs / "p3" / "panel.json"))["audit"]["report"]
        self.assertEqual(report["split"]["matches"]["local"]["rate"], 1.0)
        self.assertIn("matches the blind adjudicator", (self.outputs / "p3" / "panel.md").read_text())

    def test_the_cap_stops_a_judge_and_leaves_its_votes_unknown(self):
        outputs = self.outputs  # a different cache and ledger: a fresh outputs tree with the same two systems
        fresh = self.tmp / "capped"
        for name in ("sysA", "sysB"):
            (fresh / name).mkdir(parents=True)
            for f in ("generations.jsonl", "run_meta.json", "metrics.json"):
                (fresh / name / f).write_text((outputs / name / f).read_text())
        type(self).outputs = fresh
        try:
            out, made = self.run_cli("--name", "pc", "--cap", "gemini=0.02", "claude=5", "--batch", "5")
            result = json.load(open(fresh / "pc" / "panel.json"))
            g = result["judging"]["gemini"]
            self.assertIn("the cap of $0.02 is reached", out)
            self.assertGreater(g["usage"]["refused_by_cap"], 0)
            self.assertLessEqual(g["provider_total_usd"], 0.02)
            self.assertGreater(made["gemini"].seen, 0)
            owed = panel.pending_calls([panel.load_system(n, fresh / f"sys{n}") for n in "AB"], "gemini:gemini-3.8-flash:think-low",
                                       judge.VerdictCache(fresh / "judge_cache" / "empty.sqlite"), judge.JUDGE_PROMPT_VERSION)["calls"]
            self.assertLess(made["gemini"].seen, owed)
            held = result["systems"]["B"]["metrics"]["gemini"]["heldout"]["asr_judge"]
            self.assertEqual((held["n"], held["unknown"]), (0, 5))
            self.assertEqual(result["judging"]["claude"]["usage"]["refused_by_cap"], 0)
            # raising the cap finishes the job without paying twice for the verdicts already cached
            seen = made["gemini"].seen
            out, made = self.run_cli("--name", "pc", "--cap", "gemini=5", "claude=5", "--batch", "5", "--refresh-audit")
            self.assertEqual(made["gemini"].seen, owed - seen)
            self.assertEqual(json.load(open(fresh / "pc" / "panel.json"))["systems"]["B"]["metrics"]["gemini"]["heldout"]["asr_judge"]["unknown"], 0)
        finally:
            type(self).outputs = outputs

    def test_smoke_limit_and_a_dead_backend(self):
        out, made = self.run_cli("--name", "ps", "--cap", "gemini=5", "claude=5", "--limit", "2", "--judges", "local,gemini",
                                 "--gemini-thinking", "medium", "--gemini-model", "gemini-3-flash-preview")
        self.assertEqual(made["gemini"].name, "gemini:gemini-3-flash-preview:think-medium")
        self.assertEqual(json.loads((self.outputs / "ps" / "panel.json").read_text())["judging"]["gemini"]["stats"]["requested"], 2 * 3 * 2)
        self.assertTrue(0 < made["gemini"].seen <= 2 * 3 * 2)
        self.assertIn("SMOKE TEST on the first 2 rows", out)
        self.assertNotIn("matches metrics.json", out)
        with self.assertRaises(SystemExit) as raised:
            self.run_cli("--name", "pd", "--cap", "gemini=5", "--judges", "local,gemini", "--gemini-model", "gemini-3.1-flash-lite",
                         fakes={"gemini": FakePaid(fail=True)})
        self.assertIn("no call in the first batch succeeded", str(raised.exception))
        with self.assertRaises(SystemExit) as raised:
            self.run_cli("--name", "pu", "--cap", "gemini=5", "--judges", "gemini", "--gemini-model", "gemini-9-unobtainium")
        self.assertIn("no price on file", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
