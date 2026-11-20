"""Tests for secmoe/eval/stage_proc.py: nothing a stage started outlives the stage.

    python -m unittest secmoe.eval.tests.test_stage_proc -v        # from the project root

The stand-in stage below starts a helper process (the "engine core") and then ends in a chosen way. The case
that matters is `crash`: the main process dies without any clean-up, as it did on 2026-11-14 when a
generation stage segfaulted and its vLLM engine core kept the GPU for two hours.
"""
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from secmoe.eval import stage_proc
from secmoe.eval.stage_proc import STALLED, group_alive, run_stage_process, sweep_group

ROOT = Path(__file__).resolve().parents[3]

STAGE = r'''
import os, signal, subprocess, sys, time
pidfile, how = sys.argv[1], sys.argv[2].split(",")
helper_code = "import signal, time\n"
if "stubborn" in how:
    helper_code += "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
helper_code += "time.sleep(%s)\n" % (1 if "brief" in how else 300)
helper = subprocess.Popen([sys.executable, "-c", helper_code])
time.sleep(0.6)                                  # the helper has installed its handler by now
with open(pidfile + ".tmp", "w") as f:
    f.write("%d %d" % (os.getpid(), helper.pid))
os.replace(pidfile + ".tmp", pidfile)
if "crash" in how:
    os.kill(os.getpid(), signal.SIGKILL)         # dies with no clean-up, like a segfault
if "chatty" in how:                              # busy and saying so, like a progress bar
    for _ in range(8):
        print("working", flush=True)
        time.sleep(0.4)
if "hang" in how:
    time.sleep(300)
if "tidy" in how:
    helper.terminate()
    helper.wait()
sys.exit(3 if "fail" in how else 0)
'''


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def gone(pid: int, seconds: float = 5.0) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        if not alive(pid):
            return True
        time.sleep(0.05)
    return not alive(pid)


class StageProcTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.pidfile = str(Path(self.tmp.name) / "pids")
        self.lines = []
        self.pids = []

    def tearDown(self):
        for pid in self.pids:  # never leave a 300 s sleeper behind, whatever the test did
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        self.tmp.cleanup()

    def run_stage(self, how: str, **kw):
        kw.setdefault("settle", 0.3)
        kw.setdefault("grace", 5)
        kw.setdefault("kill_wait", 5)
        rc = run_stage_process([sys.executable, "-c", STAGE, self.pidfile, how], log=self.lines.append, **kw)
        main, helper = (int(x) for x in Path(self.pidfile).read_text().split())
        self.pids += [main, helper]
        return rc, main, helper

    def logged(self, text: str) -> bool:
        return any(text in line for line in self.lines)

    def test_a_tidy_stage_needs_no_sweep(self):
        rc, main, helper = self.run_stage("tidy")
        self.assertEqual(rc, 0)
        self.assertTrue(gone(helper))
        self.assertEqual(self.lines, [])

    def test_crashed_stage_leaves_no_helper(self):
        rc, main, helper = self.run_stage("crash")
        self.assertEqual(rc, -signal.SIGKILL)
        self.assertTrue(gone(main))
        self.assertTrue(gone(helper), "the helper of a crashed stage is still running")
        self.assertTrue(self.logged("left processes behind"))
        self.assertTrue(self.logged("leftover processes stopped"))
        self.assertFalse(self.logged("SIGKILL"))

    def test_helper_left_by_a_stage_that_exits_normally_is_stopped(self):
        for how, want in (("leak", 0), ("leak,fail", 3)):
            with self.subTest(how=how):
                rc, main, helper = self.run_stage(how)
                self.assertEqual(rc, want)
                self.assertTrue(gone(helper))
                self.assertTrue(self.logged("left processes behind"))

    def test_helper_that_ignores_sigterm_is_killed(self):
        t0 = time.time()
        rc, main, helper = self.run_stage("crash,stubborn", grace=1)
        self.assertEqual(rc, -signal.SIGKILL)
        self.assertTrue(gone(helper))
        self.assertTrue(self.logged("sending SIGKILL"))
        self.assertTrue(self.logged("leftover processes killed"))
        self.assertLess(time.time() - t0, 10)

    def test_helper_that_is_about_to_leave_is_left_alone(self):
        rc, main, helper = self.run_stage("leak,brief", settle=5)
        self.assertEqual(rc, 0)
        self.assertTrue(gone(helper))
        self.assertEqual(self.lines, [], "a helper that exits by itself within the settle time must not be signalled")

    def test_sweep_reports_what_it_did(self):
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"], start_new_session=True)
        self.pids.append(child.pid)
        self.assertTrue(group_alive(child.pid))
        import threading
        threading.Thread(target=child.wait, daemon=True).start()  # reap it, as init does for an orphan
        self.assertEqual(sweep_group(child.pid, settle=0.2, grace=5, kill_wait=5, log=self.lines.append), "terminated")
        self.assertFalse(group_alive(child.pid))
        self.assertEqual(sweep_group(child.pid, settle=0.2, log=self.lines.append), "clean")

    def test_sweep_refuses_its_own_group_and_init(self):
        for pgid in (0, 1, os.getpgrp()):
            with self.assertRaises(ValueError):
                sweep_group(pgid)

    def test_signal_to_the_runner_stops_the_stage_and_its_helper(self):
        runner_code = (
            "import sys\n"
            "from secmoe.eval.stage_proc import run_stage_process\n"
            "sys.exit(run_stage_process(sys.argv[1:], settle=0.3, grace=5, kill_wait=5, log=lambda m: print(m, flush=True)))\n"
        )
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            with self.subTest(sig=sig.name):
                pidfile = str(Path(self.tmp.name) / f"pids_{sig.name}")
                runner = subprocess.Popen(
                    [sys.executable, "-c", runner_code, sys.executable, "-c", STAGE, pidfile, "hang"],
                    cwd=ROOT, stdout=subprocess.PIPE, text=True, start_new_session=True,
                )
                end = time.time() + 20
                while not os.path.exists(pidfile) and time.time() < end:
                    time.sleep(0.05)
                main, helper = (int(x) for x in Path(pidfile).read_text().split())
                self.pids += [main, helper, runner.pid]
                self.assertTrue(alive(main) and alive(helper))
                runner.send_signal(sig)
                out, _ = runner.communicate(timeout=30)
                self.assertEqual(runner.returncode, 128 + sig)
                self.assertIn(f"got {sig.name}", out)
                self.assertTrue(gone(main), "the stage survived the runner")
                self.assertTrue(gone(helper), "the stage's helper survived the runner")

    def watched(self, how: str, **kw):
        """Run a stage with standard output on a file, as in a chain, so that `stall` has something to watch."""
        out = open(Path(self.tmp.name) / "stage.log", "w")
        sys.stdout.flush()
        saved = os.dup(1)
        os.dup2(out.fileno(), 1)
        try:
            return self.run_stage(how, **kw)
        finally:
            os.dup2(saved, 1)
            os.close(saved)
            out.close()

    def test_a_stage_that_writes_nothing_is_stopped(self):
        t0 = time.time()
        rc, main, helper = self.watched("hang", stall=1.5, stall_poll=0.2)
        self.assertEqual(rc, STALLED)
        self.assertLess(time.time() - t0, 20)
        self.assertTrue(gone(main), "the hung stage survived")
        self.assertTrue(gone(helper), "the hung stage's helper survived")
        self.assertTrue(self.logged("no output for 1.5s"))
        self.assertFalse(self.logged("WARNING"))  # the ended stage is collected, not reported as impossible to stop

    def test_a_stage_that_keeps_writing_is_left_alone(self):
        rc, main, helper = self.watched("chatty,tidy", stall=1.5, stall_poll=0.2)  # runs for 3.2 s, never silent for 1.5
        self.assertEqual(rc, 0)
        self.assertFalse(self.logged("no output"))

    def test_without_a_limit_or_without_a_file_nothing_is_watched(self):
        rc, main, helper = self.watched("chatty,tidy", stall=0)
        self.assertEqual(rc, 0)
        read_end, write_end = os.pipe()  # output on a pipe has no size to watch: the stage must simply run
        sys.stdout.flush()
        saved = os.dup(1)
        os.dup2(write_end, 1)
        try:
            rc, main, helper = self.run_stage("tidy", stall=0.2, stall_poll=0.1)
        finally:
            os.dup2(saved, 1)
            for fd in (saved, read_end, write_end):
                os.close(fd)
        self.assertEqual(rc, 0)
        self.assertFalse(self.logged("no output"))

    def test_evaluate_script_uses_the_runner(self):
        src = (ROOT / "scripts" / "03_evaluate.py").read_text()
        self.assertIn("run_stage_process(cmd", src)
        self.assertNotIn("subprocess.run(cmd)", src)


class WslGuardsTest(unittest.TestCase):
    """quiet_crashes and keep_vm_busy act on the WSL box and nowhere else."""

    def test_only_a_microsoft_linux_kernel_counts_as_wsl(self):
        self.assertTrue(stage_proc.on_wsl("6.6.114.1-microsoft-standard-WSL2", "linux"))
        self.assertFalse(stage_proc.on_wsl("6.8.0-45-generic", "linux"))
        self.assertFalse(stage_proc.on_wsl("27.2.0", "darwin"))

    def test_off_wsl_nothing_is_started_and_no_limit_is_touched(self):
        with mock.patch.object(stage_proc, "on_wsl", return_value=False), \
                mock.patch.object(stage_proc.subprocess, "run") as run, mock.patch("resource.setrlimit") as setrlimit:
            self.assertFalse(stage_proc.keep_vm_busy())
            self.assertFalse(stage_proc.quiet_crashes())
        run.assert_not_called()
        setrlimit.assert_not_called()

    def test_on_wsl_the_keep_busy_script_is_started_for_this_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "keep_busy.sh"
            script.write_text("#!/bin/bash\n")
            with mock.patch.object(stage_proc, "on_wsl", return_value=True), mock.patch.object(stage_proc, "KEEP_BUSY", script), \
                    mock.patch.object(stage_proc.shutil, "which", return_value="/usr/bin/setsid"), \
                    mock.patch.object(stage_proc.subprocess, "run") as run, mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("KEEP_BUSY", None)
                self.assertTrue(stage_proc.keep_vm_busy())
                self.assertEqual(run.call_args.args[0], ["setsid", "-f", str(script), str(os.getpid())])
                self.assertTrue(stage_proc.keep_vm_busy(4242))
                self.assertEqual(run.call_args.args[0][-1], "4242")
                run.reset_mock()
                os.environ["KEEP_BUSY"] = "0"                     # switched off
                self.assertFalse(stage_proc.keep_vm_busy())
                run.assert_not_called()
                os.environ.pop("KEEP_BUSY")
                run.side_effect = OSError("no such file")         # it never raises
                self.assertFalse(stage_proc.keep_vm_busy())
            with mock.patch.object(stage_proc, "on_wsl", return_value=True), \
                    mock.patch.object(stage_proc, "KEEP_BUSY", Path(tmp) / "missing.sh"), \
                    mock.patch.object(stage_proc.subprocess, "run") as run:
                self.assertFalse(stage_proc.keep_vm_busy())       # the script is not there: nothing to start
                run.assert_not_called()

    def test_on_wsl_the_core_limit_becomes_one_byte(self):
        import resource
        with mock.patch.object(stage_proc, "on_wsl", return_value=True), mock.patch("resource.setrlimit") as setrlimit:
            self.assertTrue(stage_proc.quiet_crashes())
            setrlimit.assert_called_once_with(resource.RLIMIT_CORE, (1, 1))
            setrlimit.side_effect = ValueError("current limit exceeds maximum limit")   # after `ulimit -c 0` in the shell
            self.assertFalse(stage_proc.quiet_crashes())

    def test_both_scripts_with_a_stage_loop_use_the_guards(self):
        for name in ("03_evaluate.py", "11_adaptive_attack.py"):
            src = (ROOT / "scripts" / name).read_text()
            self.assertIn("quiet_crashes()", src, name)
            self.assertRegex(src, r"keep_vm_busy\(\)[^\n]*\n\s*time\.sleep\(pause\)", name)   # before every pause

    def test_keep_busy_script_names_bash_directly(self):
        first = (ROOT / "scripts" / "keep_busy.sh").read_text().splitlines()[0]
        self.assertEqual(first, "#!/bin/bash")   # through env the process would be called bash, and the pair could not find each other


if __name__ == "__main__":
    unittest.main()
