# Verdict contract v2, revision `verdict-v2.r1` (draft)

Owner: Agent A (issue #28). Spec: `docs/PROTOCOL.md` section 10.

| File | Purpose |
|---|---|
| `verdict.schema.json` | JSON Schema (2020-12) for one v2 verdict envelope. |
| `fixtures/A01.json` ... `A10.json` | Canonical shared fixtures. Hand-written expectations, not generated from the code. |

Consumers (B, D, H, E) should load the fixtures from their own tests and
implement the step kinds they need: `evidence`, `gate`, `handshake`,
`negotiate`, `legacy_tier`, `policy_sequence`, `client_parse`, `session`.
Expectation objects are subset matches; dotted keys (`policy.latch.active`)
address nested fields. The Python reference runner is
`vanirakshak-backend/tests/test_verdict_v2_fixtures.py`.

Any change to a field, enum or fixture bumps the revision suffix (`r2`, ...)
and must be announced on issue #28. All thresholds in this contract are
provisional and uncalibrated.
