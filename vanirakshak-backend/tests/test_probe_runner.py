"""The bounded probe runner must turn a hung probe into a fast, attributable
timeout (with stacks) and report server health separately (H-F6 triage)."""

from __future__ import annotations

import importlib.util
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

RUNNER = Path(__file__).resolve().parents[2] / "scripts" / "run_probe_bounded.py"
spec = importlib.util.spec_from_file_location("run_probe_bounded", RUNNER)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class _Health(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        self.send_response(200 if self.path == "/v1/health" else 404)
        self.end_headers()
        self.wfile.write(b"{}")

    def log_message(self, *a):
        pass


@pytest.fixture()
def fake_server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Health)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_hung_probe_times_out_with_stack_dump_and_server_still_ok(fake_server, tmp_path) -> None:
    probe = tmp_path / "hang_probe.py"
    probe.write_text("import sys, time\nprint('PASS - started', flush=True)\n"
                     "def wait_forever():\n    time.sleep(3600)\nwait_forever()\n")
    log = tmp_path / "out.log"
    t0 = time.monotonic()
    rc = runner.run(str(probe), [fake_server], timeout=8.0, log_path=str(log))
    assert rc == runner.TIMEOUT_EXIT and time.monotonic() - t0 < 30
    text = log.read_text()
    assert "PASS - started" in text                     # unbuffered: output visible, not 0 bytes
    assert "PROBE TIMEOUT" in text and "server health after: ok" in text
    stacks = (tmp_path / "out.log.stacks").read_text()
    assert "wait_forever" in stacks                      # where it blocked


def test_finished_probe_keeps_its_exit_code(fake_server, tmp_path) -> None:
    probe = tmp_path / "ok_probe.py"
    probe.write_text("import sys\nprint('PASS - x', flush=True)\nsys.exit(0)\n")
    assert runner.run(str(probe), [fake_server], timeout=20.0, log_path=str(tmp_path / "a.log")) == 0
    bad = tmp_path / "bad_probe.py"
    bad.write_text("import sys\nprint('FAIL - x', flush=True)\nsys.exit(1)\n")
    assert runner.run(str(bad), [fake_server], timeout=20.0, log_path=str(tmp_path / "b.log")) == 1


def test_dead_server_is_reported_as_server_down(tmp_path) -> None:
    probe = tmp_path / "ok_probe.py"
    probe.write_text("print('PASS')\n")
    assert runner.run(str(probe), ["127.0.0.1:9"], timeout=10.0,
                      log_path=str(tmp_path / "c.log")) == runner.SERVER_DOWN_EXIT
