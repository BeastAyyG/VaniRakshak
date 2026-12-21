#!/usr/bin/env python3
"""Bind-address tests for the signaling server (no network needed).

Run: python -m unittest voip-signaling/test_bind_config.py   (or from this dir:
python -m unittest test_bind_config)
"""

import importlib.util
import os
import pathlib
import unittest

_SPEC = importlib.util.spec_from_file_location("signaling_server", pathlib.Path(__file__).with_name("server.py"))


def _load(env):
    """Import server.py under a controlled environment."""
    saved = {k: os.environ.get(k) for k in ("VR_SIGNALING_HOST", "VR_SIGNALING_PORT")}
    try:
        for k in saved:
            os.environ.pop(k, None)
        os.environ.update(env)
        mod = importlib.util.module_from_spec(_SPEC)
        _SPEC.loader.exec_module(mod)
        return mod
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v


class BindConfig(unittest.TestCase):
    def test_default_is_loopback_not_all_interfaces(self):
        m = _load({})
        self.assertEqual(m.HOST, "127.0.0.1")
        self.assertNotEqual(m.HOST, "0.0.0.0")
        self.assertEqual(m.PORT, 8001)
        self.assertTrue(m.is_loopback(m.HOST))

    def test_blank_override_cannot_widen_the_bind(self):
        for blank in ("", "   "):
            self.assertEqual(_load({"VR_SIGNALING_HOST": blank}).HOST, "127.0.0.1")

    def test_explicit_override_is_honoured_and_flagged_non_loopback(self):
        m = _load({"VR_SIGNALING_HOST": "0.0.0.0", "VR_SIGNALING_PORT": "9001"})
        self.assertEqual((m.HOST, m.PORT), ("0.0.0.0", 9001))
        self.assertFalse(m.is_loopback(m.HOST))
        self.assertFalse(m.is_loopback("192.168.1.5"))
        self.assertTrue(m.is_loopback("::1"))
        self.assertTrue(m.is_loopback("localhost"))

    def test_bad_port_is_rejected(self):
        m = _load({})
        for bad in ("0", "70000", "-1"):
            with self.assertRaises(ValueError):
                m.resolve_bind({"VR_SIGNALING_PORT": bad})
        with self.assertRaises(ValueError):
            m.resolve_bind({"VR_SIGNALING_PORT": "abc"})

    def test_source_has_no_hardcoded_wildcard_bind(self):
        src = pathlib.Path(__file__).with_name("server.py").read_text(encoding="utf-8")
        self.assertNotIn('HOST = "0.0.0.0"', src)


if __name__ == "__main__":
    unittest.main()
