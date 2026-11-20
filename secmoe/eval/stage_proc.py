"""Run one evaluation stage as a child process and leave nothing of it behind.

Why this exists. A vLLM stage is two processes: the stage's main Python process and the engine core it
spawns, which holds the GPU. On 2026-11-14 the main process of a generation stage died with SIGSEGV (inside
the tokenizer) and its engine core kept running with no parent. The driver did not report that memory
(nvidia-smi: 363 MiB used; a fresh process saw 22.45 of 23.99 GiB free), yet every later load of the 32B
judge failed with "No available memory for the cache blocks" (-1.06 GiB for the KV cache instead of
2.92 GiB), five retries for each of four systems, until the orphan was stopped by hand.

So the runner starts each stage in its own process group and, whenever the stage's main process ends,
whatever is still alive in that group is stopped before the next stage or retry starts: wait a moment for
it to leave by itself, then SIGTERM, then SIGKILL. A signal to the runner itself (SIGTERM, SIGINT, SIGHUP)
stops the stage and its group first, so stopping a chain does not leave an engine behind either.

A stage can also hang without failing. On 2026-11-15 the 32B judge loaded its weights and then never finished
starting: the engine core spun inside the WSL GPU driver (kernel log: `dxgkio_make_resident: Ioctl failed: -12`,
nvidia-smi pinned at 24.0 of 24.5 GB with nothing else on the card) and wrote nothing for 31 minutes, until it
was stopped by hand. Retries cannot help with that, so with `stall` set the runner watches the file its
standard output goes to and stops a stage that has written nothing for that long; the caller sees the exit
code STALLED and retries as after any other failure.

Two more guards live here because every chain of stages needs them on the WSL box and nowhere else (`on_wsl`).
`quiet_crashes` keeps a crashing process out of WSL's crash capture, which wrote 0.2 to 3 GB to the Windows disk
per crash. `keep_vm_busy` starts scripts/keep_busy.sh, so that the VM never looks idle to WSL during the pauses
between attempts: WSL then drops the page cache, and on 2026-11-15 that drop panicked the kernel twice.
"""
from __future__ import annotations

import os
import platform
import shutil
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Sequence

SETTLE = 5.0      # seconds a finished stage's helpers get to leave by themselves
GRACE = 90.0      # seconds after SIGTERM before SIGKILL (an engine core frees ~20 GiB through the WSL GPU driver)
KILL_WAIT = 30.0  # seconds after SIGKILL before giving up (a process wedged in D state cannot be killed)
STALLED = 124     # exit code of a stage that was stopped because it wrote nothing for `stall` seconds
STALL_GRACE = 30.0  # a hung engine ignored SIGTERM for the full 90 s and left at once on SIGKILL: do not wait that long
STOP_SIGNALS = tuple(getattr(signal, n) for n in ("SIGTERM", "SIGINT", "SIGHUP") if hasattr(signal, n))
KEEP_BUSY = Path(__file__).resolve().parents[2] / "scripts" / "keep_busy.sh"


def on_wsl(release: str | None = None, system: str | None = None) -> bool:
    """True inside a WSL2 VM: Linux, with a kernel release that names Microsoft."""
    release = platform.release() if release is None else release
    system = sys.platform if system is None else system
    return system.startswith("linux") and "microsoft" in release.lower()


def quiet_crashes() -> bool:
    """On WSL, set the core limit of this process (and so of every stage it starts) to exactly 1 byte.

    WSL pipes core dumps to its crash capture (kernel.core_pattern is a pipe), and for a pipe the kernel ignores a
    limit of 0; 1 byte is its "do not pipe" value (fs/coredump.c; the kernel log then says "Aborting core"). Returns
    whether the limit is now 1. It cannot be set once a shell has lowered the hard limit to 0 with `ulimit -c 0`.
    """
    if not on_wsl():
        return False
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_CORE, (1, 1))
    except (ImportError, OSError, ValueError):
        return False
    return True


def keep_vm_busy(pid: int | None = None) -> bool:
    """On WSL, start scripts/keep_busy.sh for `pid` (default: this process), or revive it. See that script for why.

    Call it before every pause between attempts: the faults that fail a stage can also kill the loops, and the pause
    is when they are needed. Starting it while it runs changes nothing. KEEP_BUSY=0 in the environment turns it off.
    Returns whether the script was started; it never raises.
    """
    if not on_wsl() or os.environ.get("KEEP_BUSY", "1") == "0" or not KEEP_BUSY.exists() or shutil.which("setsid") is None:
        return False
    try:
        subprocess.run(["setsid", "-f", str(KEEP_BUSY), str(pid or os.getpid())], stdin=subprocess.DEVNULL,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return False
    return True


class StageStopped(BaseException):
    """Raised inside the runner when it is told to stop while a stage is running."""

    def __init__(self, signum: int):
        super().__init__(signum)
        self.signum = signum


def group_alive(pgid: int) -> bool:
    """True while at least one process of the group exists."""
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # it exists but is not ours: still there
        return True
    return True


def group_members(pgid: int) -> list[str]:
    """`pid name(state)` for the group's processes, read from /proc/<pid>/status only (Linux; [] elsewhere).

    Never /proc/<pid>/cmdline: on the 4090 box that read blocks behind a wedged CUDA process.
    """
    try:
        pids = [p for p in os.listdir("/proc") if p.isdigit()]
    except OSError:
        return []
    out = []
    for pid in pids:
        fields = {}
        try:
            with open(f"/proc/{pid}/status", encoding="utf-8", errors="replace") as f:
                for line in f:
                    key, _, value = line.partition(":")
                    fields[key] = value.split()
        except OSError:
            continue
        if fields.get("NSpgid", [])[:1] == [str(pgid)]:
            name = " ".join(fields.get("Name", [])) or "?"
            state = (fields.get("State") or ["?"])[0]
            out.append(f"{pid} {name}({state})")
    return out


def _wait_gone(pgid: int, seconds: float, poll: float, reap: Callable[[], object] | None = None) -> bool:
    """Wait until the group is empty. `reap` is called on every round: a stage that has ended but has not been
    waited for is a zombie, and a zombie keeps its group alive until its parent collects it."""
    end = time.monotonic() + seconds
    while True:
        if reap is not None:
            reap()
        if not group_alive(pgid):
            return True
        if time.monotonic() >= end:
            return False
        time.sleep(poll)


def _signal_group(pgid: int, signum: int) -> None:
    try:
        os.killpg(pgid, signum)
    except (ProcessLookupError, PermissionError):
        pass


def sweep_group(pgid: int, *, settle: float = SETTLE, grace: float = GRACE, kill_wait: float = KILL_WAIT,
                poll: float = 0.25, log: Callable[[str], None] = print, reap: Callable[[], object] | None = None) -> str:
    """Stop every process still in group `pgid`.

    Returns "clean" (nothing was left), "left" (the rest went away by itself within `settle` seconds),
    "terminated" (gone after SIGTERM), "killed" (needed SIGKILL) or "stuck" (still there after SIGKILL).
    Pass `reap` (for example the stage's `Popen.poll`) when the stage itself may still be unwaited for.
    """
    if pgid <= 1 or pgid == os.getpgrp():
        raise ValueError(f"refusing to sweep process group {pgid}")
    if reap is not None:
        reap()
    if not group_alive(pgid):
        return "clean"
    if _wait_gone(pgid, settle, poll, reap):
        return "left"
    log(f"=== the stage left processes behind ({', '.join(group_members(pgid)) or 'not listed'}): sending SIGTERM")
    t0 = time.monotonic()
    _signal_group(pgid, signal.SIGTERM)
    if _wait_gone(pgid, grace, poll, reap):
        log(f"=== leftover processes stopped after {time.monotonic() - t0:.0f}s")
        return "terminated"
    log(f"=== still there after {grace:g}s ({', '.join(group_members(pgid)) or 'not listed'}): sending SIGKILL")
    _signal_group(pgid, signal.SIGKILL)
    if _wait_gone(pgid, kill_wait, poll, reap):
        log(f"=== leftover processes killed after {time.monotonic() - t0:.0f}s")
        return "killed"
    log(f"=== WARNING: cannot stop the leftover processes ({', '.join(group_members(pgid)) or 'not listed'}); "
        "the GPU may not be free for the next stage")
    return "stuck"


def _output_size(fd: int) -> int | None:
    """Size of the file behind `fd`, or None if it is not a regular file (a terminal, a pipe)."""
    try:
        st = os.fstat(fd)
    except OSError:
        return None
    return st.st_size if stat.S_ISREG(st.st_mode) else None


def _wait(proc: subprocess.Popen, stall: float, poll: float, fd: int) -> int | None:
    """The stage's exit code, or None once the file behind `fd` has not grown for `stall` seconds."""
    size = _output_size(fd) if stall and stall > 0 else None
    if size is None:  # no limit asked for, or the output is not a file: nothing to watch
        return proc.wait()
    since = time.monotonic()
    while True:
        try:
            return proc.wait(timeout=poll)
        except subprocess.TimeoutExpired:
            pass
        now = _output_size(fd)
        if now is None:
            return proc.wait()
        if now != size:
            size, since = now, time.monotonic()
        elif time.monotonic() - since >= stall:
            return None


def run_stage_process(cmd: Sequence[str], *, settle: float = SETTLE, grace: float = GRACE, kill_wait: float = KILL_WAIT,
                      log: Callable[[str], None] = print, stall: float = 0.0, stall_poll: float = 10.0,
                      stall_fd: int = 1) -> int:
    """Run `cmd` in its own process group, wait for it, sweep the group, return the exit code.

    If the runner gets SIGTERM, SIGINT or SIGHUP meanwhile, the stage and its group are stopped and the
    runner exits with 128 + the signal number.

    With `stall` > 0 and standard output (`stall_fd`) redirected to a file, which the stage inherits, a stage
    that writes nothing for `stall` seconds is stopped and STALLED is returned. Progress bars count as output.
    """
    def on_signal(signum, _frame):
        raise StageStopped(signum)

    old = {}
    for s in STOP_SIGNALS:
        try:
            old[s] = signal.signal(s, on_signal)
        except ValueError:  # not in the main thread: the caller handles signals
            pass
    proc = None
    try:
        try:
            proc = subprocess.Popen(list(cmd), start_new_session=True)
            rc = _wait(proc, stall, stall_poll, stall_fd)
            if rc is None:
                log(f"=== no output for {stall:g}s: the stage hangs. Stopping it and everything it started")
                sweep_group(proc.pid, settle=0, grace=min(grace, STALL_GRACE), kill_wait=kill_wait, log=log, reap=proc.poll)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
                return STALLED
            sweep_group(proc.pid, settle=settle, grace=grace, kill_wait=kill_wait, log=log)
            return rc
        except StageStopped as stop:
            for s in old:  # a second signal must not interrupt the clean-up
                signal.signal(s, signal.SIG_IGN)
            log(f"=== got {signal.Signals(stop.signum).name}: stopping the stage and everything it started")
            if proc is not None:
                sweep_group(proc.pid, settle=0, grace=grace, kill_wait=kill_wait, log=log, reap=proc.poll)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
            raise SystemExit(128 + stop.signum)
    finally:
        for s, handler in old.items():
            signal.signal(s, handler)
