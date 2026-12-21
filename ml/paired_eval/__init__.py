"""Shared pre-training paired evaluation harness (issue #32).

Protocol: docs/evaluation/paired-protocol-v1.md and paired-protocol-v1.json.
"""

from .protocol import Protocol, ProtocolError, load_protocol, validate_protocol  # noqa: F401

PAIRED_EVAL_VERSION = "1.0.0-draft"
