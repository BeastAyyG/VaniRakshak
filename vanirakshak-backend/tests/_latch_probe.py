"""Helper for test_latch_durable.py. Runs as its own process (``python -m tests._latch_probe``)
so a "server restart" is a real new interpreter with a fresh module state.

usage: _latch_probe.py <store_path|-> <establish|reconnect> <session_id> [clean|attack]
Prints one JSON line. ``-`` means no store (memory only).
"""

from __future__ import annotations

import json
import os
import sys

store, mode, sid = sys.argv[1], sys.argv[2], sys.argv[3]
os.environ["VR_LATCH_STORE_PATH"] = "off" if store == "-" else store
import tempfile  # noqa: E402

os.environ["VR_AUDIT_PATH"] = os.path.join(tempfile.mkdtemp(prefix="vr-probe-audit-"), "audit.jsonl")  # never the real chain

from fastapi.testclient import TestClient  # noqa: E402

from tests.test_verdict_v2_compat import first_verdict, v2_handshake  # noqa: E402
from tests.test_verdict_v2_fixtures import FakePipeline  # noqa: E402
import vanirakshak.server.app  # noqa: E402,F401

app_module = sys.modules["vanirakshak.server.app"]

pipe = FakePipeline()
pipe.enrolled = True
if mode == "establish":
    pipe.cm_llr, pipe.asv_score = -8.0, 0.02      # decisive impostor -> BLOCK
else:
    pipe.cm_llr, pipe.asv_score = 3.0, 0.9        # clean, matched -> would be ALLOW
app_module.PIPELINE = pipe

client = TestClient(app_module.app)
hs = v2_handshake(session_id=sid, target={"mode": "explicit", "user_id": "target-a"})
with client.websocket_connect("/ws/stream") as ws:
    ws.send_text(json.dumps(hs))
    ack = ws.receive_json()
    env = first_verdict(ws)
print(json.dumps({"ack_latch": ack["latch"], "ack_action": ack["policy"]["action"],
                  "action": env["policy"]["action"], "authorizes": env["policy"]["authorizes"]}))
