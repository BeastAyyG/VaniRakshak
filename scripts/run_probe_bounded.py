"""Run a black-box probe (e.g. H's v2_probe.py / live_probe.py) with a hard overall
timeout, unbuffered output and a stack dump on timeout, so a hung probe can never
look like a dead server.

    python scripts/run_probe_bounded.py --timeout 150 --log out.log -- path/to/v2_probe.py 127.0.0.1:8000

Exit codes: the probe's own code; 124 = probe timed out (all-thread stack dump
appended to the log); 125 = target server not reachable before or after the run.
The server is checked with GET /v1/health before and after, and the result is
printed, which separates "probe hung" from "server died".
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import urllib.request

TIMEOUT_EXIT = 124
SERVER_DOWN_EXIT = 125
DUMP_GRACE_S = 5.0

# Runs inside the probe process: arm faulthandler to dump every thread's stack
# shortly before the hard deadline, then run the probe as __main__.
_BOOT = (
    "import faulthandler, runpy, sys\n"
    "f = open(sys.argv[1], 'a', buffering=1)\n"
    "faulthandler.dump_traceback_later(float(sys.argv[2]), exit=False, file=f)\n"
    "path = sys.argv[3]\n"
    "sys.argv = sys.argv[3:]\n"
    "runpy.run_path(path, run_name='__main__')\n"
)


def health(hostport: str, timeout: float = 3.0) -> bool:
    try:
        with urllib.request.urlopen(f"http://{hostport}/v1/health", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def run(probe: str, probe_args: list, timeout: float, log_path: str) -> int:
    hostport = next((a for a in probe_args if ":" in a), "127.0.0.1:8000")
    before = health(hostport)
    with open(log_path, "a", buffering=1) as log:
        log.write(f"# server health before: {'ok' if before else 'DOWN'} ({hostport})\n")
    if not before:
        print(f"server DOWN before run ({hostport})")
        return SERVER_DOWN_EXIT
    dump_at = max(1.0, timeout - DUMP_GRACE_S)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    with open(log_path, "a", buffering=1) as log:
        proc = subprocess.Popen([sys.executable, "-u", "-c", _BOOT, log_path + ".stacks", str(dump_at), probe,
                                 *probe_args], stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            rc = proc.wait(timeout)
            timed_out = False
        except subprocess.TimeoutExpired:
            timed_out = True
            proc.kill()
            proc.wait(10)
            rc = TIMEOUT_EXIT
    after = health(hostport)
    with open(log_path, "a", buffering=1) as log:
        if timed_out:
            log.write(f"# PROBE TIMEOUT after {timeout}s; stacks in {log_path}.stacks\n")
        log.write(f"# server health after: {'ok' if after else 'DOWN'}\n")
    print(f"probe rc={rc} timed_out={timed_out} server_before={'ok' if before else 'DOWN'} "
          f"server_after={'ok' if after else 'DOWN'}")
    if not after and not timed_out and rc == 0:
        return SERVER_DOWN_EXIT
    return rc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--timeout", type=float, default=150.0)
    ap.add_argument("--log", required=True)
    ap.add_argument("probe")
    ap.add_argument("probe_args", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    args = [x for x in a.probe_args if x != "--"]
    return run(a.probe, args, a.timeout, a.log)


if __name__ == "__main__":
    sys.exit(main())
