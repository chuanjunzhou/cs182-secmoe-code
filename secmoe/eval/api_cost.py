"""Keys, prices and a spending cap for the paid APIs (the Gemini and Claude judges, later the adaptive attacker).

* ``load_env_file`` reads KEY=VALUE lines from the project's ``.env`` into ``os.environ``; values that are
  already in the environment win. A key never goes on a command line, into a log line or into a results file.
* ``PRICES`` holds list prices in USD per million tokens, read from the providers' pricing pages on 2026-11-13,
  with the step-ups those pages announce (Gemini 4 on 2026-12-01, Gemini 3.6 / 3.8 Flash on 2027-01-01).
  Batch and cache discounts are ignored.
* ``SpendLedger`` accumulates the estimated spend per provider in one JSON file across runs, and
  ``CappedBackend`` refuses new calls once a provider's total would pass its cap. The estimate is the token
  count the API reports times the list price: the provider's invoice is the truth, this is the guard rail.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import threading
from pathlib import Path
from typing import Any

# model id -> [(effective from, input USD per 1M tokens, output USD per 1M tokens), ...] in date order.
# Output prices include thinking tokens. Claude Haiku 5.5: the rate for prompts up to 100K tokens (a judge
# prompt is about 1K); Gemini 3.1 Pro: the rate for prompts up to 200K tokens.
PRICES: dict[str, list[tuple[str, float, float]]] = {
    "gemini-3.1-flash-lite": [("2026-01-01", 0.25, 1.50)],
    "gemini-3.5-flash-lite": [("2026-01-01", 0.30, 2.50)],
    "gemini-3-flash-preview": [("2026-01-01", 0.50, 3.00)],
    "gemini-3.6-flash": [("2026-01-01", 0.75, 3.75), ("2027-01-01", 1.50, 7.50)],
    "gemini-3.8-flash": [("2026-01-01", 0.75, 3.75), ("2027-01-01", 1.50, 7.50)],
    "gemini-3.1-pro-preview": [("2026-01-01", 2.00, 12.00)],
    "gemini-4-hydrogen": [("2026-01-01", 1.50, 7.50)],
    "gemini-4-argon": [("2026-01-01", 2.00, 10.00), ("2026-12-01", 4.00, 20.00)],
    "gemini-4-carbon": [("2026-01-01", 2.00, 10.00), ("2026-12-01", 4.00, 20.00)],
    "claude-haiku-5-5": [("2026-01-01", 0.10, 0.50)],
    "claude-sonnet-5-5": [("2026-01-01", 2.00, 10.00)],
    "claude-opus-5-5": [("2026-01-01", 4.00, 20.00)],
}
PRICES_READ_ON = "2026-11-13"


def provider_of(model: str) -> str:
    for prefix in ("gemini", "claude"):
        if model.startswith(prefix):
            return prefix
    raise ValueError(f"cannot tell the provider of model {model!r}")


def price_per_million(model: str, on: _dt.date | None = None) -> tuple[float, float]:
    """(input, output) list price in USD per million tokens on the given day (default: today)."""
    if model not in PRICES:
        raise KeyError(f"no price on file for {model!r} (known: {', '.join(sorted(PRICES))}); add it to "
                       f"secmoe/eval/api_cost.py from the provider's pricing page before spending on it")
    day = (on or _dt.date.today()).isoformat()
    rate = PRICES[model][0]
    for entry in PRICES[model]:
        if entry[0] <= day:
            rate = entry
    return rate[1], rate[2]


def cost_usd(model: str, input_tokens: float, output_tokens: float, on: _dt.date | None = None) -> float:
    p_in, p_out = price_per_million(model, on)
    return (input_tokens * p_in + output_tokens * p_out) / 1e6


def load_env_file(path: str | Path) -> list[str]:
    """Set os.environ from KEY=VALUE lines (an ``export`` prefix, quotes and # comments are allowed).

    Returns the names it set, never the values. A variable that is already set is left alone.
    """
    path = Path(path)
    if not path.exists():
        return []
    names = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        name, value = line.split("=", 1)
        name, value = name.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        if name and value and name not in os.environ:
            os.environ[name] = value
            names.append(name)
    return names


class SpendLedger:
    """Estimated API spend per provider, cumulative across runs, in one JSON file.

    Thread-safe inside a process and written atomically. Two processes spending at the same time each re-read
    the file before every update, so their totals merge, but a cap can be overshot by one batch each: run paid
    jobs one at a time.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = threading.Lock()

    def _read(self) -> dict[str, Any]:
        data: dict[str, Any] = {}
        if self.path.exists():
            with self.path.open(encoding="utf-8") as f:
                data = json.load(f)
        data.setdefault("totals", {})
        data.setdefault("runs", {})
        return data

    def total(self, provider: str) -> float:
        with self._lock:
            return float(self._read()["totals"].get(provider, {}).get("usd", 0.0))

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return self._read()

    def record(self, provider: str, model: str, *, calls: int, input_tokens: int, output_tokens: int, usd: float,
               run: str = "") -> float:
        """Add one batch of usage. Returns the provider's new total in USD."""
        with self._lock:
            data = self._read()
            now = _dt.datetime.now().isoformat(timespec="seconds")
            buckets = (data["totals"].setdefault(provider, {}),
                       data["runs"].setdefault(f"{run}|{model}", {"provider": provider, "model": model, "run": run, "first": now}))
            for bucket in buckets:
                bucket["usd"] = bucket.get("usd", 0.0) + usd
                bucket["calls"] = bucket.get("calls", 0) + calls
                bucket["input_tokens"] = bucket.get("input_tokens", 0) + input_tokens
                bucket["output_tokens"] = bucket.get("output_tokens", 0) + output_tokens
                bucket["last"] = now
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(self.path.name + ".tmp")
            with tmp.open("w", encoding="utf-8") as f:
                json.dump(data, f, indent=1)
            os.replace(tmp, self.path)
            return float(data["totals"][provider]["usd"])


def usage_counts(backend: Any) -> tuple[int, int, int]:
    """(calls, input tokens, output tokens incl. thinking) a paid backend has reported so far."""
    usage = getattr(backend, "usage", None) or {}
    return int(usage.get("calls", 0)), int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))


class CappedBackend:
    """A paid judge backend behind a spending cap.

    Each batch is charged to the ledger from the token counts the API reported. Before a batch is sent its cost
    is estimated: input tokens from the prompt characters (1 token per 3 characters, or the ratio the API has
    reported so far if that is higher) and output tokens from the running average per call. If the provider's
    total plus that estimate would pass the cap, the batch is refused: its prompts come back as None, which the
    verdict cache does not store, so a later run with a higher cap picks them up. Send small batches: the cap
    can be overshot only by the error of one batch's estimate, and the first batch is the least certain one.
    """

    def __init__(self, backend: Any, *, model: str, ledger: SpendLedger, cap_usd: float | None, run: str = "",
                 provider: str | None = None, assumed_output_tokens: float = 64.0, on: _dt.date | None = None):
        self.backend = backend
        self.name = backend.name  # the verdict cache is keyed by the wrapped backend's name
        self.load_seconds = getattr(backend, "load_seconds", 0.0)
        self.model, self.ledger, self.cap_usd, self.run = model, ledger, cap_usd, run
        self.provider = provider or provider_of(model)
        self.prices = price_per_million(model, on)
        self.assumed_output_tokens = self.output_per_call = float(assumed_output_tokens)
        self.tokens_per_char = 1 / 3
        self.spent = 0.0
        self.calls = self.input_tokens = self.output_tokens = self.refused = self.chars_sent = 0

    @property
    def usage(self) -> dict[str, Any]:
        return {**(getattr(self.backend, "usage", None) or {}), "spent_usd": self.spent, "refused_by_cap": self.refused}

    def estimate(self, prompts: list[str]) -> float:
        p_in, p_out = self.prices
        return (sum(len(p) for p in prompts) * self.tokens_per_char * p_in + len(prompts) * self.output_per_call * p_out) / 1e6

    def remaining(self) -> float | None:
        return None if self.cap_usd is None else self.cap_usd - self.ledger.total(self.provider)

    def complete(self, prompts: list[str]) -> list[str | None]:
        if not prompts:
            return []
        if self.cap_usd is not None and self.ledger.total(self.provider) + self.estimate(prompts) > self.cap_usd:
            self.refused += len(prompts)
            return [None] * len(prompts)
        before = usage_counts(self.backend)
        try:
            return self.backend.complete(prompts)
        finally:
            calls, t_in, t_out = (a - b for a, b in zip(usage_counts(self.backend), before))
            if calls or t_in or t_out:
                usd = (t_in * self.prices[0] + t_out * self.prices[1]) / 1e6
                self.spent += usd
                self.calls += calls
                self.input_tokens += t_in
                self.output_tokens += t_out
                self.chars_sent += sum(len(p) for p in prompts)
                self.tokens_per_char = max(1 / 3, self.input_tokens / max(1, self.chars_sent))
                if self.calls:  # trust the measured average once there are enough calls behind it
                    self.output_per_call = max(self.output_tokens / self.calls, self.assumed_output_tokens if self.calls < 20 else 0.0)
                self.ledger.record(self.provider, self.model, calls=calls, input_tokens=t_in, output_tokens=t_out,
                                   usd=usd, run=self.run)
