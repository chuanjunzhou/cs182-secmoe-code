"""Unit tests for the vLLM server helper, with a small HTTP program standing in for the server. No GPU, no vLLM.

    python -m unittest secmoe.eval.tests.test_vllm_server -v        # from the project root
"""
from __future__ import annotations

import http.server
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from secmoe.eval.generate import BASE_MODEL  # noqa: E402
from secmoe.eval.stage_proc import group_alive  # noqa: E402
from secmoe.eval.vllm_server import ServerFailed, VllmServer, answers, served_models, wait_for_gpu  # noqa: E402

# argv: port, the model it claims to hold, seconds before it listens, [file to write a child's pid to]
STANDIN = r'''
import http.server, json, subprocess, sys, time
port, root, delay = int(sys.argv[1]), sys.argv[2], float(sys.argv[3])
if len(sys.argv) > 4:
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    open(sys.argv[4], "w").write(str(child.pid))
print("stand-in starting", flush=True)
time.sleep(delay)
class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def do_GET(self):
        body = json.dumps({"data": [{"id": "olmoe", "root": root}]}).encode() if self.path == "/v1/models" else b"{}"
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
http.server.HTTPServer(("127.0.0.1", port), Handler).serve_forever()
'''


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def process_gone(pid: int, seconds: float = 10.0) -> bool:
    """True once `pid` does not exist any more or is a zombie nobody has collected yet."""
    end = time.monotonic() + seconds
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            pass
        try:
            with open(f"/proc/{pid}/status", encoding="utf-8") as status:
                if any(line.startswith("State:") and "Z" in line.split()[1] for line in status):
                    return True
        except OSError:
            pass
        if time.monotonic() >= end:
            return False
        time.sleep(0.1)


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.tmp = Path(self.dir.name)
        self.script = self.tmp / "standin.py"
        self.script.write_text(STANDIN, encoding="utf-8")
        self.port = free_port()
        self.log: list[str] = []

    def server(self, root="the/model", delay=0.3, extra=(), **options) -> VllmServer:
        command = [sys.executable, str(self.script), str(self.port), root, str(delay), *extra]
        options = {"ready_timeout": 20.0, "poll": 0.1, "grace": 10.0, "kill_wait": 5.0, **options}
        server = VllmServer("the/model", log_path=self.tmp / "logs" / "server.log", port=self.port, command=command,
                            log=self.log.append, **options)
        self.addCleanup(server.stop)
        return server

    def test_it_waits_until_the_server_answers_and_stop_leaves_nothing_behind(self):
        server = self.server()
        self.assertFalse(answers(server.base_url))
        with server:
            pid = server.proc.pid
            self.assertTrue(server.alive() and answers(server.base_url))
            self.assertEqual(served_models(server.base_url), {"olmoe": "the/model"})
            self.assertEqual(server.root, "the/model")
            self.assertGreaterEqual(server.load_seconds, 0.3)
        self.assertFalse(server.alive() or answers(server.base_url) or group_alive(pid))
        self.assertEqual(server.stop(), "not running")
        text = (self.tmp / "logs" / "server.log").read_text()
        self.assertTrue("starting:" in text and "stand-in starting" in text and "stopped: terminated" in text)

    def test_what_the_server_started_is_stopped_with_it(self):
        pid_file = self.tmp / "child.pid"
        server = self.server(extra=[str(pid_file)])
        server.start()
        child = int(pid_file.read_text())
        os.kill(child, 0)  # alive
        self.assertEqual(server.stop(), "terminated")
        self.assertTrue(process_gone(child))

    def test_a_server_that_ignores_sigterm_is_killed(self):
        stubborn = self.tmp / "stubborn.py"
        stubborn.write_text("import signal\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\n" + STANDIN, encoding="utf-8")
        server = self.server(grace=0.5)
        server.command[1] = str(stubborn)
        server.start()
        pid = server.proc.pid
        self.assertEqual(server.stop(), "killed")
        self.assertFalse(group_alive(pid))

    def test_a_port_that_already_answers_is_not_used(self):
        class Quiet(http.server.BaseHTTPRequestHandler):  # answers every request with 501, without a line on stderr
            def log_message(self, *_args):
                pass

        other = http.server.HTTPServer(("127.0.0.1", self.port), Quiet)
        thread = threading.Thread(target=other.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(lambda: (other.shutdown(), other.server_close(), thread.join(timeout=5)))
        server = self.server()
        self.assertTrue(answers(server.base_url))  # a 501 is an answer too
        with self.assertRaisesRegex(ServerFailed, "already answers"):
            server.start()
        self.assertIsNone(server.proc)

    def test_a_server_that_ends_before_it_is_ready_fails(self):
        server = self.server()
        server.command = [sys.executable, "-c", "import sys; print('no memory'); sys.exit(7)"]
        with self.assertRaisesRegex(ServerFailed, "exit code 7"):
            server.start()
        self.assertIsNone(server.proc)
        self.assertIn("no memory", (self.tmp / "logs" / "server.log").read_text())

    def test_a_server_that_never_answers_is_stopped_after_the_time_limit(self):
        server = self.server(delay=60, ready_timeout=0.6)
        with self.assertRaisesRegex(ServerFailed, "not ready after"):
            server.start()
        self.assertIsNone(server.proc)
        self.assertFalse(answers(server.base_url))

    def test_a_server_that_holds_another_model_is_refused_and_stopped(self):
        server = self.server(root="some/other-model")
        with self.assertRaisesRegex(ServerFailed, "serves 'some/other-model'"):
            server.start()
        self.assertIsNone(server.proc)
        self.assertFalse(answers(server.base_url))

    def test_the_block_stops_the_server_when_the_work_inside_fails(self):
        server = self.server()
        with self.assertRaisesRegex(RuntimeError, "the run failed"):
            with server:
                pid = server.proc.pid
                raise RuntimeError("the run failed")
        self.assertFalse(group_alive(pid) or answers(server.base_url))

    @unittest.skipUnless(sys.platform.startswith("linux"), "the kernel's parent-death signal is Linux only")
    def test_the_server_ends_when_its_client_is_killed(self):
        pid_file = self.tmp / "server.pid"
        client = self.tmp / "client.py"
        client.write_text(
            "import sys, time\n"
            f"sys.path.insert(0, {str(ROOT)!r})\n"
            "from secmoe.eval.vllm_server import VllmServer\n"
            f"server = VllmServer('the/model', log_path={str(self.tmp / 'client_server.log')!r}, port={self.port},\n"
            f"                    command=[sys.executable, {str(self.script)!r}, '{self.port}', 'the/model', '0'], poll=0.1)\n"
            "server.start()\n"
            f"open({str(pid_file)!r}, 'w').write(str(server.proc.pid))\n"
            "time.sleep(120)\n", encoding="utf-8")
        proc = subprocess.Popen([sys.executable, str(client)])
        self.addCleanup(lambda: (proc.poll() is None and proc.kill(), proc.wait()))
        end = time.monotonic() + 20
        while not (pid_file.exists() and pid_file.read_text().strip()) and time.monotonic() < end:
            time.sleep(0.1)
        server_pid = int(pid_file.read_text())
        self.addCleanup(lambda: process_gone(server_pid, 0) or os.kill(server_pid, signal.SIGKILL))
        os.kill(server_pid, 0)  # alive
        proc.kill()  # the client gets no chance to clean up
        proc.wait()
        self.assertTrue(process_gone(server_pid))


class CommandTests(unittest.TestCase):
    def test_the_command_has_the_settings_of_the_harness(self):
        server = VllmServer(BASE_MODEL, log_path="x.log", python="/venv/bin/python")
        self.assertEqual(server.command, ["/venv/bin/python", "-m", "vllm.entrypoints.openai.api_server", "--model", BASE_MODEL,
                                          "--served-model-name", "olmoe", "--host", "127.0.0.1", "--port", "8011",
                                          "--dtype", "bfloat16", "--max-model-len", "4096", "--gpu-memory-utilization", "0.85",
                                          "--seed", "0"])
        self.assertEqual(server.base_url, "http://127.0.0.1:8011")

    def test_a_checkpoint_saved_without_tokenizer_files_gets_the_base_tokenizer(self):
        with tempfile.TemporaryDirectory() as merged:
            command = VllmServer(merged, log_path="x.log", port=8123, extra_args=["--enforce-eager"]).command
            self.assertEqual(command[-3:], ["--tokenizer", BASE_MODEL, "--enforce-eager"])
            self.assertIn("8123", command)
            Path(merged, "tokenizer.json").write_text("{}")
            self.assertNotIn("--tokenizer", VllmServer(merged, log_path="x.log").command)


class GpuWaitTests(unittest.TestCase):
    def test_a_free_card_or_no_reading_means_no_wait(self):
        said: list[str] = []
        self.assertTrue(wait_for_gpu(2500, wait=0, log=said.append, used=lambda: 363))
        self.assertTrue(wait_for_gpu(2500, wait=0, log=said.append, used=lambda: None))
        self.assertEqual(said, [])

    def test_a_card_in_use_is_waited_for_and_given_up_on(self):
        said: list[str] = []
        readings = iter([18000, 17000, 400])
        self.assertTrue(wait_for_gpu(2500, wait=30, poll=0.01, log=said.append, used=lambda: next(readings)))
        self.assertEqual(len(said), 1)
        self.assertIn("18000 MiB in use", said[0])
        self.assertFalse(wait_for_gpu(2500, wait=0.05, poll=0.01, log=said.append, used=lambda: 18000))


if __name__ == "__main__":
    unittest.main()
