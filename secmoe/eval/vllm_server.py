"""A vLLM OpenAI-compatible server for one checkpoint: start it, wait until it answers, stop it and everything
it started. Standard library only.

scripts/14_agentdojo.py uses it: AgentDojo lives in its own environment (.venv-agentdojo) and reaches the model
over HTTP, while the server runs from .venv-vllm with the settings the harness uses in process
(secmoe/eval/generate.py: bfloat16, 4,096-token window, 0.85 of the card, the built-in sampler).

What it guards against, all of which has happened on the 4090 box with in-process engines (stage_proc.py has
the history):
  * a server that outlives its client keeps about 20 GiB of a shared card. The server runs in its own process
    group, which `stop` clears (SIGTERM, then SIGKILL), and on Linux the kernel sends it SIGTERM when the client
    dies (PR_SET_PDEATHSIG), so a client that is killed does not leave it behind either;
  * a port that already answers is never reused: the answers would come from whatever model that server holds;
  * the card is shared with jobs started from Windows, which only nvidia-smi shows: `wait_for_gpu` holds a start
    back until the card is free.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Sequence

from secmoe.eval.generate import VLLM_ENV_DEFAULTS, resolve_tokenizer
from secmoe.eval.stage_proc import GRACE, KILL_WAIT, group_alive, group_members

NVSMI = ("/usr/lib/wsl/lib/nvidia-smi", "nvidia-smi")
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # a local server: never through a proxy


class ServerFailed(RuntimeError):
    """The server did not come up, or the address is not ours to use."""


def get_json(url: str, timeout: float = 5.0) -> dict:
    with _OPENER.open(url, timeout=timeout) as reply:
        body = reply.read().decode("utf-8", "replace")
    return json.loads(body) if body.strip() else {}


def answers(base_url: str, timeout: float = 3.0) -> bool:
    """True if anything answers HTTP at this address, with whatever status."""
    try:
        _OPENER.open(base_url.rstrip("/") + "/health", timeout=timeout).close()
    except urllib.error.HTTPError:
        return True
    except (OSError, ValueError):  # refused, unreachable, timed out (URLError is an OSError)
        return False
    return True


def served_models(base_url: str, timeout: float = 5.0) -> dict[str, str | None]:
    """{served name: the path or hub id the server loaded it from} of /v1/models."""
    listing = get_json(base_url.rstrip("/") + "/v1/models", timeout)
    return {str(card.get("id")): card.get("root") for card in listing.get("data") or []}


def gpu_used_mib() -> int | None:
    """Memory in use on the first GPU, in MiB, or None where nvidia-smi is missing or does not answer."""
    for tool in NVSMI:
        try:
            out = subprocess.run([tool, "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True,
                                 text=True, timeout=30, check=False)
        except (OSError, subprocess.SubprocessError):
            continue
        first = (out.stdout.strip().splitlines() or [""])[0].strip()
        if out.returncode == 0 and first.isdigit():
            return int(first)
    return None


def wait_for_gpu(free_below: int = 2500, wait: float = 1800.0, poll: float = 30.0, log: Callable[[str], None] = print,
                 used: Callable[[], int | None] = gpu_used_mib) -> bool:
    """True once less than `free_below` MiB are in use; False if that does not happen within `wait` seconds.
    Where the reading is not available (no nvidia-smi: not the box) there is nothing to wait for."""
    end, told = time.monotonic() + wait, False
    while True:
        now = used()
        if now is None or now < free_below:
            return True
        if time.monotonic() >= end:
            return False
        if not told:
            log(f"the GPU has {now} MiB in use; waiting up to {wait / 60:.0f} minutes for it to be free")
            told = True
        time.sleep(poll)


def _die_with_parent() -> None:  # runs in the child between fork and exec
    try:
        import ctypes

        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, int(signal.SIGTERM))  # 1 = PR_SET_PDEATHSIG
    except Exception:
        pass


class VllmServer:
    """`with VllmServer(model, log_path=...) as server:` serves `model` at `server.base_url` under the name
    `server.served_name`, and the server is gone when the block ends, however it ends."""

    def __init__(self, model: str, *, log_path: str | os.PathLike, python: str = ".venv-vllm/bin/python",
                 host: str = "127.0.0.1", port: int = 8011, served_name: str = "olmoe", tokenizer: str | None = None,
                 max_model_len: int = 4096, gpu_memory_utilization: float = 0.85, dtype: str = "bfloat16", seed: int = 0,
                 extra_args: Sequence[str] = (), command: Sequence[str] | None = None, ready_timeout: float = 900.0,
                 poll: float = 2.0, grace: float = GRACE, kill_wait: float = KILL_WAIT,
                 log: Callable[[str], None] = print) -> None:
        self.model, self.served_name = str(model), served_name
        self.base_url = f"http://{host}:{port}"
        self.log_path = Path(log_path)
        self.ready_timeout, self.poll, self.grace, self.kill_wait, self.log = ready_timeout, poll, grace, kill_wait, log
        if command is None:  # `command` replaces the server by something else: the tests' stand-in
            command = [python, "-m", "vllm.entrypoints.openai.api_server", "--model", self.model,
                       "--served-model-name", served_name, "--host", host, "--port", str(port), "--dtype", dtype,
                       "--max-model-len", str(max_model_len), "--gpu-memory-utilization", str(gpu_memory_utilization),
                       "--seed", str(seed)]
            tokenizer = resolve_tokenizer(self.model, tokenizer)  # a checkpoint saved without tokenizer files
            if tokenizer != self.model:
                command += ["--tokenizer", tokenizer]
            command += list(extra_args)
        self.command = list(command)
        self.proc: subprocess.Popen | None = None
        self.load_seconds: float | None = None
        self.root: str | None = None  # what the server says it loaded
        self._log_file = None

    def __enter__(self) -> "VllmServer":
        self.start()
        return self

    def __exit__(self, *_exc) -> bool:
        self.stop()
        return False

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _ready(self) -> bool:
        try:
            get_json(self.base_url + "/health", timeout=5.0)
            models = served_models(self.base_url)
        except (OSError, ValueError):
            return False
        if self.served_name not in models:
            return False
        self.root = models[self.served_name]
        if self.root is not None and self.root != self.model:
            raise ServerFailed(f"{self.base_url} serves {self.root!r} as {self.served_name!r}, not {self.model!r}")
        return True

    def start(self) -> None:
        if self.proc is not None:
            raise ServerFailed("this server was already started")
        if answers(self.base_url):
            raise ServerFailed(f"something already answers at {self.base_url}; not starting a second server there")
        env = dict(os.environ)
        for key, value in VLLM_ENV_DEFAULTS.items():
            env.setdefault(key, value)
        env.pop("PYTORCH_CUDA_ALLOC_CONF", None)  # expandable segments are for training; an engine fails to load with them
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = open(self.log_path, "ab")
        self._log_file.write(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} starting: {' '.join(self.command)}\n".encode())
        self._log_file.flush()
        started = time.monotonic()
        self.proc = subprocess.Popen(self.command, stdin=subprocess.DEVNULL, stdout=self._log_file, stderr=subprocess.STDOUT,
                                     env=env, start_new_session=True,
                                     preexec_fn=_die_with_parent if sys.platform.startswith("linux") else None)
        try:
            while True:
                code = self.proc.poll()
                if code is not None:
                    raise ServerFailed(f"the server ended with exit code {code} before it was ready; see {self.log_path}")
                if self._ready():
                    break
                if time.monotonic() - started >= self.ready_timeout:
                    raise ServerFailed(f"the server was not ready after {self.ready_timeout:g} s; see {self.log_path}")
                time.sleep(self.poll)
        except BaseException:
            self.stop()
            raise
        self.load_seconds = time.monotonic() - started

    def _gone(self, pgid: int, seconds: float) -> bool:
        end = time.monotonic() + seconds
        while True:
            if self.proc is not None:
                self.proc.poll()  # a server that ended but was not waited for keeps its group alive
            if not group_alive(pgid):
                return True
            if time.monotonic() >= end:
                return False
            time.sleep(0.25)

    def stop(self) -> str:
        """Stop the server and everything in its process group. Returns "not running", "gone" (it had ended by
        itself), "terminated" (after SIGTERM), "killed" (it needed SIGKILL) or "stuck" (still there)."""
        if self.proc is None:
            return "not running"
        pgid = self.proc.pid  # start_new_session: the server leads its own group
        outcome = "gone"
        if not self._gone(pgid, 0):
            outcome = "terminated"
            for signum, seconds in ((signal.SIGTERM, self.grace), (signal.SIGKILL, self.kill_wait)):
                try:
                    os.killpg(pgid, signum)
                except (ProcessLookupError, PermissionError):
                    pass
                if self._gone(pgid, seconds):
                    break
                outcome = "killed"
            else:
                outcome = "stuck"
                self.log(f"WARNING: cannot stop the server's processes ({', '.join(group_members(pgid)) or 'not listed'}); "
                         "the GPU may not be free")
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        self.proc = None
        if self._log_file is not None:
            self._log_file.write(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} stopped: {outcome}\n".encode())
            self._log_file.close()
            self._log_file = None
        return outcome
