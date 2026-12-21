// Tests for app/lib/verdict.ts. Dependency-free: run with `npm test`
// (node --test). Node 22.18+/24 loads the .ts file directly.
//
// Canonical fixtures come from Agent A (docs/contracts/verdict-v2/fixtures).
// Set VR_VERDICT_FIXTURES to override the directory.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  parseVerdictMessage,
  isAuthorized,
  isExpired,
  createSession,
  startConnection,
  applyMessage,
  onDisconnect,
  viewOfSession,
  viewOfBatch,
  viewOfWindow,
  parseBatchSummary,
  legacyDiagnostics,
  eventForView,
  buildExport,
} from "../app/lib/verdict.ts";

const here = path.dirname(fileURLToPath(import.meta.url));

function fixtureDir() {
  const candidates = [
    process.env.VR_VERDICT_FIXTURES,
    path.resolve(here, "../../docs/contracts/verdict-v2/fixtures"),
    "D:\\VaniRakshak-Complete\\VR-A\\docs\\contracts\\verdict-v2\\fixtures",
  ].filter(Boolean);
  for (const c of candidates) if (fs.existsSync(path.join(c, "A01.json"))) return c;
  throw new Error(`verdict-v2 fixtures not found; set VR_VERDICT_FIXTURES. Tried: ${candidates.join(", ")}`);
}

const FIX = fixtureDir();
const fixtures = Object.fromEntries(
  fs.readdirSync(FIX).filter((f) => /^A\d+\.json$/.test(f)).map((f) => [f.slice(0, -5), JSON.parse(fs.readFileSync(path.join(FIX, f), "utf8"))]),
);
const clone = (o) => JSON.parse(JSON.stringify(o));
const step = (id, name) => fixtures[id].steps.find((s) => s.name === name);

// Canonical, live, fresh, ALLOW envelope from A10.
const BASE = step("A10", "fresh_verdict_authorized").message;
const T0 = BASE.freshness.issued_at_ms;
const NOW = T0 + 100;

function env(mut = {}) {
  const e = clone(BASE);
  for (const [k, v] of Object.entries(mut)) {
    const parts = k.split(".");
    let o = e;
    for (const p of parts.slice(0, -1)) o = o[p];
    o[parts[parts.length - 1]] = v;
  }
  return e;
}
const parsed = (m) => {
  const r = parseVerdictMessage(m);
  assert.equal(r.kind, "v2", JSON.stringify(r));
  return r.verdict;
};
function live(msgs, ack = { type: "session_ack", session_id: "fx-live", verdict_schema: 2, epoch: 1 }) {
  let s = startConnection(createSession(), ack.session_id);
  s = applyMessage(s, ack);
  for (const m of msgs) s = applyMessage(s, m);
  return s;
}

// ---- fixtures: every client_parse step ------------------------------------

test("fixtures: every client_parse step from A05/A06/A10", () => {
  let n = 0;
  for (const [id, fx] of Object.entries(fixtures)) {
    for (const st of fx.steps.filter((s) => s.kind === "client_parse")) {
      n++;
      const r = parseVerdictMessage(st.message);
      const now = st.now_ms ?? 0;
      const ex = st.expect;
      const label = `${id}/${st.name}`;
      if (ex.none) { assert.equal(r.kind, "none", label); continue; }
      if (ex.parse_error) {
        assert.equal(r.kind, "malformed", label);
        assert.equal(r.error, ex.parse_error, label);
        const view = viewOfSession({ ...createSession(), connected: true, parseError: r.error }, now);
        assert.equal(view.action, ex.action, label);
        assert.equal(view.authorized, false, label);
        continue;
      }
      assert.ok(r.kind === "v2" || r.kind === "legacy", label);
      const v = r.verdict;
      if (ex.authorized !== undefined) assert.equal(isAuthorized(v, now), ex.authorized, label);
      if (ex.expired !== undefined) assert.equal(isExpired(v, now), ex.expired, label);
      if (ex.schema_version !== undefined) assert.equal(v.schema, ex.schema_version, label);
      if (ex["acoustic.status"]) assert.equal(v.acoustic.status, ex["acoustic.status"], label);
      if (ex["acoustic.reason"]) assert.equal(v.acoustic.reason, ex["acoustic.reason"], label);
      if ("acoustic.score" in ex) assert.equal(v.acoustic.score, ex["acoustic.score"], label);
      if (ex["identity.status"]) assert.equal(v.identity.status, ex["identity.status"], label);
    }
  }
  assert.ok(n >= 5, `expected at least 5 client_parse steps, saw ${n}`);
});

// ---- A01/A09: acoustic independent of identity, no fabricated claims -------

const IDENTITIES = ["matched", "mismatched", "inconclusive", "unenrolled", "simulated", "no_target", "unavailable"];

test("A01/A09: acoustic view is identical across every identity status", () => {
  const views = IDENTITIES.map((st) => {
    const e = env({ "identity.status": st, "identity.similarity": st === "matched" ? 0.9 : null });
    return viewOfSession(live([e]), NOW);
  });
  for (const v of views) assert.deepEqual(v.acoustic, views[0].acoustic);
  assert.equal(new Set(views.map((v) => v.identity.title)).size, IDENTITIES.length);
});

test("A09: mismatch is not a clone; no acoustic percentage or label", () => {
  const v = viewOfSession(live([env({ "identity.status": "mismatched", "identity.similarity": 0.05 })]), NOW);
  assert.match(v.identity.detail, /not a clone/);
  assert.equal(v.acoustic.scoreText, "0.047, LLR 3.00");
  assert.doesNotMatch(JSON.stringify(v.acoustic), /%/);
  assert.equal(parsed(env()).acoustic.label, null);
});

test("A09: export carries no clone/splice/retention/payment keys", () => {
  const v = viewOfSession(live([env()]), NOW);
  const out = JSON.stringify(buildExport(v, { overall_risk_score: 33.9, verdict: "SYNTHETIC_VOICE_CLONE" }, "2026-01-01T00:00:00Z"));
  for (const k of ["zero_retention", "zeroRetention", "receipt_sha256", "dpdp", "splice", "SYNTHETIC_VOICE_CLONE", "AUTHENTIC"]) {
    assert.ok(!out.includes(k), `export must not contain ${k}`);
  }
  assert.match(out, /no retention or payment claim/);
});

// ---- A02/A03: policy and acoustic stay separate ----------------------------

test("A02: acoustic unchanged when only policy changes", () => {
  const a = viewOfSession(live([env()]), NOW);
  const b = viewOfSession(live([env({ "policy.action": "CHALLENGE", "policy.window_action": "CHALLENGE", "policy.authorizes": false })]), NOW);
  assert.deepEqual(a.acoustic, b.acoustic);
  assert.equal(a.action, "ALLOW");
  assert.equal(b.action, "CHALLENGE");
  assert.equal(b.authorized, false);
});

test("A03: strong match does not hide acoustic score; floor reason is shown", () => {
  const v = viewOfSession(live([env({ "identity.similarity": 0.95, "policy.action": "CHALLENGE", "policy.window_action": "CHALLENGE", "policy.authorizes": false, "policy.reasons": ["acoustic_suspicion_floor"] })]), NOW);
  assert.ok(v.acoustic.scoreText);
  assert.equal(v.identity.state, "matched");
  assert.match(v.policy.reasonTexts[0], /acoustic floor/);
});

// ---- A04: unavailable / simulated / poor audio never reassure --------------

for (const reason of ["silence", "insufficient_speech", "poor_audio_quality", "detector_nonfinite", "no_window"]) {
  test(`A04: ${reason} shows no score and never authorizes`, () => {
    const e = env({ "acoustic.status": "unavailable", "acoustic.score": null, "acoustic.cm_llr": null, "acoustic.reason": reason, "policy.action": "UNASSESSED", "policy.window_action": "UNASSESSED", "policy.authorizes": false });
    const v = viewOfSession(live([e]), NOW);
    assert.equal(v.acoustic.state, "unavailable");
    assert.equal(v.acoustic.scoreText, null);
    assert.equal(v.action, "UNASSESSED");
    assert.equal(v.authorized, false);
    assert.equal(v.canAuthorizeTransaction, false);
    assert.notEqual(v.tone, "ok");
  });
}

test("A04: simulated stub is labelled SIMULATED, score hidden even if sent", () => {
  const e = env({ "acoustic.status": "simulated", "acoustic.score": 0.99, "acoustic.cm_llr": null, "acoustic.reason": "stub_detector", "policy.action": "UNASSESSED", "policy.window_action": "UNASSESSED", "policy.authorizes": false });
  const v = viewOfSession(live([e]), NOW);
  assert.equal(v.acoustic.simulated, true);
  assert.match(v.acoustic.title, /SIMULATED/);
  assert.equal(v.acoustic.scoreText, null);
  assert.ok(v.notes.some((n) => /SIMULATED/.test(n)));
});

test("A04: unavailable acoustic does not hide an escalation", () => {
  const e = env({ "acoustic.status": "unavailable", "acoustic.score": null, "acoustic.reason": "silence", "policy.action": "CHALLENGE", "policy.window_action": "CHALLENGE", "policy.authorizes": false });
  assert.equal(viewOfSession(live([e]), NOW).action, "CHALLENGE");
});

test("A04: server ALLOW with unavailable acoustic is shown as not assessed", () => {
  const e = env({ "acoustic.status": "unavailable", "acoustic.score": null, "acoustic.reason": "silence" });
  const v = viewOfSession(live([e]), NOW);
  assert.equal(v.action, "UNASSESSED");
  assert.equal(v.authorized, false);
});

// ---- A05: target / claim states --------------------------------------------

test("A05: identity states are distinct and server default anchor is labelled", () => {
  const anchor = viewOfSession(live([env({ "identity.target.selection": "server_default_anchor", "identity.target.user_id": "anchor-1" })]), NOW);
  assert.match(anchor.identity.targetText, /server default anchor/);
  const none = viewOfSession(live([env({ "identity.status": "no_target", "identity.similarity": null, "identity.target.selection": "none", "identity.target.user_id": null })]), NOW);
  assert.equal(none.identity.targetText, "No target selected.");
  assert.match(none.identity.detail, /no identity check ran/);
});

test("A05: legacy-only flat verdict has acoustic unavailable and never authorizes", () => {
  const msg = step("A05", "legacy_only_evidence_acoustic_unavailable").message;
  const r = parseVerdictMessage(msg);
  assert.equal(r.kind, "legacy");
  let s = applyMessage(createSession(), msg);
  const v = viewOfSession(s, NOW);
  assert.equal(v.acoustic.state, "legacy_only");
  assert.equal(v.acoustic.scoreText, null);
  assert.equal(v.authorized, false);
  assert.equal(v.action, "UNASSESSED");
  assert.equal(v.phase, "legacy_only");
  // p_spoof is a diagnostic, never acoustic
  assert.equal(r.verdict.acoustic.score, null);
});

test("A05: legacy CHALLENGE/BLOCK still escalate; legacy ALLOW is not reassurance", () => {
  for (const [tier, action] of [["ALLOW", "UNASSESSED"], ["CHALLENGE", "CHALLENGE"], ["BLOCK", "BLOCK"]]) {
    const v = viewOfSession(applyMessage(createSession(), { risk_score: 10, p_spoof: 0.1, tier, trigger_challenge: false, interlock_active: false }), NOW);
    assert.equal(v.action, action);
    assert.equal(v.authorized, false);
  }
});

// ---- A06: malformed, nonfinite, out of range, duplicate, late, wrong peer --

test("A06: malformed inputs fail closed", () => {
  const cases = {
    missing_policy: (() => { const e = env(); delete e.policy; return e; })(),
    unknown_action: env({ "policy.action": "MAYBE" }),
    unknown_acoustic_status: env({ "acoustic.status": "great" }),
    score_out_of_range: env({ "acoustic.score": 1.5 }),
    score_nonfinite: env({ "acoustic.score": "NaN" }),
    score_null_while_available: env({ "acoustic.score": null }),
    bad_epoch: env({ epoch: 0 }),
    bad_seq: env({ seq: 1.5 }),
    live_without_expiry: env({ "freshness.expires_at_ms": null }),
    authorizes_not_bool: env({ "policy.authorizes": "true" }),
  };
  for (const [name, m] of Object.entries(cases)) {
    const r = parseVerdictMessage(m);
    assert.equal(r.kind, "malformed", name);
    const s = applyMessage(live([env()]), m);
    const v = viewOfSession(s, NOW);
    assert.equal(v.authorized, false, name);
    assert.equal(v.action, "UNASSESSED", name);
    assert.equal(v.phase, "malformed", name);
  }
  assert.equal(parseVerdictMessage(null).kind, "none");
  assert.equal(parseVerdictMessage("x").kind, "none");
  assert.equal(parseVerdictMessage({ schema_version: 3 }).kind, "malformed");
});

test("A06: legacy message without tier or with a bad tier is not a verdict (never ALLOW)", () => {
  assert.equal(parseVerdictMessage({ risk_score: 1.0 }).kind, "none");
  assert.equal(parseVerdictMessage({ tier: "FINE", risk_score: 1 }).kind, "none");
});

test("A06: duplicate, late-epoch and wrong-session verdicts are ignored", () => {
  let s = live([env({ seq: 5 })]);
  const before = s.verdict;
  s = applyMessage(s, env({ seq: 5, "policy.action": "BLOCK" }));
  s = applyMessage(s, env({ seq: 4, "policy.action": "BLOCK" }));
  s = applyMessage(s, env({ seq: 9, session_id: "other-call", "policy.action": "BLOCK" }));
  assert.equal(s.verdict, before);
  assert.equal(s.rejected, 3);
  // epoch advances, then an older epoch is late
  s = applyMessage(s, { type: "evidence_reset_ack", epoch: 2, fresh_window_required: true });
  s = applyMessage(s, env({ epoch: 1, seq: 6 }));
  assert.equal(s.verdict, null);
  assert.equal(s.rejected, 4);
});

test("A06: error and rejected events never establish or clear a verdict", () => {
  let s = live([env()]);
  const v = s.verdict;
  s = applyMessage(s, { type: "event_rejected", reason: "late" });
  s = applyMessage(s, { type: "error", code: "malformed_frame" });
  assert.equal(s.verdict, v);
  assert.equal(s.rejected, 2);
});

// ---- A07: override clears; latch holds -------------------------------------

test("A07: latch survives later ALLOW windows and a cleared override", () => {
  const block = env({ seq: 4, "policy.action": "BLOCK", "policy.window_action": "BLOCK", "policy.authorizes": false, "policy.override": "impostor", "policy.override_reason": "decisive_speaker_mismatch", "policy.reasons": ["decisive_speaker_mismatch", "latched_block"], "policy.latch": { active: true, reason: "impostor", since_seq: 4, resolution: null }, "policy.interlock_active": true });
  let s = live([block]);
  let v = viewOfSession(s, NOW);
  assert.equal(v.action, "BLOCK");
  assert.ok(v.policy.overrideText);
  assert.match(v.policy.latchText, /since window 4/);

  // Later window: override cleared by the server, latch still active.
  const cleared = env({ seq: 5, "policy.action": "BLOCK", "policy.window_action": "ALLOW", "policy.authorizes": false, "policy.reasons": ["latched_block"], "policy.latch": { active: true, reason: "impostor", since_seq: 4, resolution: null }, "policy.interlock_active": true });
  s = applyMessage(s, cleared);
  v = viewOfSession(s, NOW);
  assert.equal(v.policy.overrideText, null);
  assert.equal(v.action, "BLOCK");
  assert.equal(v.authorized, false);

  // A (buggy or hostile) later ALLOW without latch still cannot unlatch the client.
  s = applyMessage(s, env({ seq: 6 }));
  v = viewOfSession(s, NOW);
  assert.equal(v.action, "BLOCK");
  assert.equal(v.authorized, false);
  assert.equal(v.canAuthorizeTransaction, false);
  assert.equal(v.phase, "latched");
});

test("A07: no latch, no override -> ALLOW with fresh evidence authorizes", () => {
  const v = viewOfSession(live([env()]), NOW);
  assert.equal(v.action, "ALLOW");
  assert.equal(v.authorized, true);
  assert.equal(v.canAuthorizeTransaction, true);
  assert.equal(v.tone, "ok");
  assert.match(v.detail, /not proof of authenticity/);
});

// ---- A08: boundaries -------------------------------------------------------

test("A08: identity ties are shown as inconclusive with thresholds, no acoustic label", () => {
  for (const sim of [0.1, 0.3, 0.5]) {
    const v = viewOfSession(live([env({ "identity.status": "inconclusive", "identity.similarity": sim })]), NOW);
    assert.equal(v.identity.state, "inconclusive");
    assert.equal(v.identity.similarityText, sim.toFixed(3));
    assert.match(v.identity.detail, /Provisional thresholds/);
  }
  assert.equal(parsed(env()).acoustic.label, null);
});

test("A08: oscillating windows follow the server action and the latch never clears", () => {
  const seq = ["ALLOW", "CHALLENGE", "ALLOW", "BLOCK", "ALLOW", "CHALLENGE"];
  const expect = ["ALLOW", "CHALLENGE", "ALLOW", "BLOCK", "BLOCK", "BLOCK"];
  let s = live([]);
  seq.forEach((tier, i) => {
    const latched = i >= 3;
    s = applyMessage(s, env({ seq: i + 1, "policy.action": latched ? "BLOCK" : tier, "policy.window_action": tier, "policy.authorizes": tier === "ALLOW" && !latched, "policy.latch": { active: latched, reason: latched ? "impostor" : null, since_seq: latched ? 4 : null, resolution: null }, "policy.interlock_active": latched }));
    assert.equal(viewOfSession(s, NOW).action, expect[i], `window ${i + 1}`);
  });
});

// ---- A10: expiry, reset, reconnect, disconnect -----------------------------

test("A10: verdict expires at expires_at_ms and authorizes nothing afterwards", () => {
  const s = live([env()]);
  assert.equal(viewOfSession(s, T0 + 2999).authorized, true);
  const exp = viewOfSession(s, T0 + 3000);
  assert.equal(exp.authorized, false);
  assert.equal(exp.expired, true);
  assert.equal(exp.phase, "expired");
  assert.equal(exp.action, "UNASSESSED");
  assert.equal(exp.canAuthorizeTransaction, false);
  assert.match(exp.headline, /expired/);
  assert.equal(isExpired(s.verdict, Number.NaN), true);
});

test("A10: evidence reset drops the verdict, advances epoch, keeps the latch", () => {
  let s = live([env({ "policy.action": "BLOCK", "policy.window_action": "BLOCK", "policy.authorizes": false, "policy.latch": { active: true, reason: "impostor", since_seq: 1, resolution: null }, "policy.interlock_active": true })]);
  s = applyMessage(s, { type: "evidence_reset_ack", epoch: 2, fresh_window_required: true, policy: { action: "BLOCK" } });
  assert.equal(s.epoch, 2);
  assert.equal(s.verdict, null);
  const v = viewOfSession(s, NOW);
  assert.equal(v.action, "BLOCK");
  assert.equal(v.phase, "latched");
  assert.equal(v.authorized, false);
});

test("A10: mute/reset without a latch shows collecting, never ALLOW", () => {
  let s = live([env()]);
  s = applyMessage(s, { type: "evidence_reset_ack", epoch: 2, fresh_window_required: true });
  const v = viewOfSession(s, NOW);
  assert.equal(v.phase, "collecting");
  assert.equal(v.action, "UNASSESSED");
  assert.equal(v.authorized, false);
  assert.match(v.detail, /fresh full audio window/);
});

test("A10: disconnect is never authorization; same call id keeps and restores the latch", () => {
  let s = live([env({ "policy.action": "BLOCK", "policy.window_action": "BLOCK", "policy.authorizes": false, "policy.latch": { active: true, reason: "impostor", since_seq: 1, resolution: null }, "policy.interlock_active": true })]);
  s = onDisconnect(s);
  assert.equal(viewOfSession(s, NOW).authorized, false);
  assert.equal(viewOfSession(s, NOW).action, "BLOCK");

  // Reconnect, same session_id: latch restored by the server ack.
  s = startConnection(s, "fx-live");
  s = applyMessage(s, { type: "session_ack", session_id: "fx-live", verdict_schema: 2, epoch: 1, latch: { active: true, restored: true, reason: "impostor", since_seq: 1 } });
  let v = viewOfSession(s, NOW);
  assert.equal(v.action, "BLOCK");
  assert.match(v.policy.latchText, /restored/);

  // Even if the server ack omitted the latch, the same call keeps it client-side.
  let t = onDisconnect(live([env({ "policy.action": "BLOCK", "policy.window_action": "BLOCK", "policy.authorizes": false, "policy.latch": { active: true, reason: "x", since_seq: 1, resolution: null }, "policy.interlock_active": true })]));
  t = applyMessage(startConnection(t, "fx-live"), { type: "session_ack", session_id: "fx-live", verdict_schema: 2, epoch: 1 });
  assert.equal(viewOfSession(t, NOW).action, "BLOCK");

  // A rotated id is a new call: nothing inherited.
  let u = onDisconnect(live([env({ "policy.action": "BLOCK", "policy.window_action": "BLOCK", "policy.authorizes": false, "policy.latch": { active: true, reason: "x", since_seq: 1, resolution: null }, "policy.interlock_active": true })]));
  u = applyMessage(startConnection(u, "new-call"), { type: "session_ack", session_id: "new-call", verdict_schema: 2, epoch: 1 });
  v = viewOfSession(u, NOW);
  assert.equal(v.action, "UNASSESSED");
  assert.equal(v.phase, "collecting");
});

test("A10: session_closed and v1 ack are not authorization", () => {
  let s = applyMessage(live([env()]), { type: "session_closed", reason: "x" });
  assert.equal(viewOfSession(s, NOW).authorized, false);
  assert.equal(viewOfSession(s, NOW).phase, "closed");
  const old = applyMessage(startConnection(createSession(), "m1"), { type: "session_ack", session_id: "m1" });
  assert.equal(old.negotiatedSchema, 1);
  assert.equal(viewOfSession(old, NOW).authorized, false);
});

// ---- Batch / file / timeline / events / exports ----------------------------

const SUMMARY = { windows: 3, windows_acoustic_available: 1, any_block: false, representative_seq: 3, pooling: "last", windows_acoustic: [{ seq: 1, status: "unavailable", score: null, reason: "silence" }, { seq: 2, status: "simulated", score: null, reason: "stub_detector" }, { seq: 3, status: "available", score: 0.2, reason: null }] };

test("batch: v2 file verdict never unlocks a transaction; any_block wins", () => {
  const b = env({ "freshness.mode": "batch", "freshness.expires_at_ms": null, "freshness.ttl_ms": null });
  const v = viewOfBatch({ verdict_v2: b, verdict_v2_summary: SUMMARY }, NOW);
  assert.equal(v.phase, "batch");
  assert.equal(v.action, "ALLOW");
  assert.equal(v.canAuthorizeTransaction, false);
  assert.ok(v.notes.some((n) => /1 of 3 windows/.test(n)));
  const blocked = viewOfBatch({ verdict_v2: b, verdict_v2_summary: { ...SUMMARY, any_block: true } }, NOW);
  assert.equal(blocked.action, "BLOCK");
  assert.equal(blocked.authorized, false);
});

test("batch: legacy report (no verdict_v2) is acoustic-unavailable, not assessed, no tier recomputed", () => {
  const report = { overall_risk_score: 91, verdict: "AUTHENTIC_TARGET", mean_speaker_sim: 0.9 };
  const v = viewOfBatch(report, NOW);
  assert.equal(v.phase, "legacy_only");
  assert.equal(v.action, "UNASSESSED");
  assert.equal(v.authorized, false);
  assert.equal(v.acoustic.state, "legacy_only");
  assert.ok(!JSON.stringify(v).includes("AUTHENTIC"));
  const rows = legacyDiagnostics(report);
  assert.match(rows[0].label, /not acoustic/);
});

test("batch: malformed v2 body fails closed", () => {
  const v = viewOfBatch({ verdict_v2: { schema_version: 2, acoustic: { status: "available" } } }, NOW);
  assert.equal(v.phase, "malformed");
  assert.equal(v.authorized, false);
});

test("timeline: windows are neutral and only aligned summaries add a status", () => {
  const w = { window_index: 0, start_sec: 0, end_sec: 2, acoustic_anomaly_score: 0.9, speaker_cosine_sim: 0.01, high_band_flatness: 0.9 };
  const plain = viewOfWindow(w, 0, 3, null);
  assert.equal(plain.badge, "LEGACY DIAGNOSTIC");
  assert.ok(plain.rows.some((r) => /not acoustic/.test(r.label)));
  const sum = parseBatchSummary(SUMMARY);
  assert.equal(viewOfWindow(w, 0, 3, sum).badge, "ACOUSTIC UNAVAILABLE");
  assert.equal(viewOfWindow(w, 1, 3, sum).badge, "SIMULATED");
  assert.equal(viewOfWindow(w, 2, 3, sum).badge, "ACOUSTIC SCORED");
  assert.equal(viewOfWindow(w, 0, 5, sum).badge, "LEGACY DIAGNOSTIC");
  for (const b of ["CLONE", "IMPOSTOR", "SPLICE", "BONA FIDE"]) assert.ok(!JSON.stringify(plain).includes(b));
});

test("events and exports use the same view as the live card", () => {
  const v = viewOfSession(live([env()]), NOW);
  const ev = eventForView(v);
  assert.match(ev.message, /Server policy: ALLOW/);
  assert.match(ev.message, /acoustic 0\.047/);
  assert.match(ev.message, /epoch 1 seq 1/);
  assert.equal(ev.severity, "info");
  const ex = buildExport(v, { audio_sha256: "abc" }, "2026-01-01T00:00:00Z");
  assert.equal(ex.state.action, v.action);
  assert.equal(ex.acoustic.score, v.acoustic.scoreText);
  assert.equal(ex.contract_revision, "verdict-v2.r1");
  const blocked = viewOfSession(live([env({ "policy.action": "BLOCK", "policy.window_action": "BLOCK", "policy.authorizes": false })]), NOW);
  assert.equal(eventForView(blocked).severity, "critical");
});

test("clock skew: a live verdict ages from arrival using elapsed local time", () => {
  // Client clock is far ahead of the server clock; the verdict must still be fresh on arrival.
  const localArrival = 9_000_000_000;
  const s = applyMessage(startConnection(createSession(), "fx-live"), { type: "session_ack", session_id: "fx-live", verdict_schema: 2, epoch: 1 });
  const s2 = applyMessage(s, env(), localArrival);
  assert.equal(viewOfSession(s2, localArrival + 100).authorized, true);
  assert.equal(viewOfSession(s2, localArrival + 2999).authorized, true);
  assert.equal(viewOfSession(s2, localArrival + 3000).authorized, false);
  assert.equal(viewOfSession(s2, localArrival + 3000).phase, "expired");
});

// ---- consumers: no private fallbacks outside the shared mapper -------------

function listFiles(dir) {
  return fs.readdirSync(dir, { withFileTypes: true }).flatMap((d) => {
    const p = path.join(dir, d.name);
    return d.isDirectory() ? listFiles(p) : [p];
  });
}

test("consumers: no unsupported verdict labels, fallbacks or claims in UI code", () => {
  const appDir = path.resolve(here, "../app");
  const files = listFiles(appDir).filter((f) => /\.(tsx?|mjs)$/.test(f) && !f.endsWith(path.join("lib", "verdict.ts")));
  assert.ok(files.length >= 5);
  const forbidden = [
    [/(=|:|\()\s*["`]narendra_modi/i, "hardcoded identity fallback"],
    [/AUTHENTIC_TARGET|SYNTHETIC_VOICE_CLONE|SUSPICIOUS_SPLICED_AUDIO|IMPOSTOR_SPEAKER/, "legacy verdict label"],
    [/zero_retention_verified|zeroRetentionVerified|ZERO RETENTION|Zero-Retention|Strictly volatile RAM/i, "unsupported retention claim"],
    [/live-stream-receipt|hash-chain-verified/, "fabricated receipt fallback"],
    [/overall_risk_score\s*(>=|>|<)/, "risk score threshold in UI"],
    [/Voice authenticated|Biological acoustic signature verified/, "authenticity reassurance"],
    [/tier_override/, "stale override"],
    [/claimed_identity/, "v1 claim field"],
    [/effectiveTier|currentTier/, "private tier state"],
  ];
  for (const f of files) {
    const src = fs.readFileSync(f, "utf8");
    for (const [rx, why] of forbidden) {
      assert.ok(!rx.test(src), `${path.relative(appDir, f)}: ${why} (${rx})`);
    }
  }
  // The shared mapper is actually used by every evidence consumer.
  const page = fs.readFileSync(path.join(appDir, "page.tsx"), "utf8");
  for (const fn of ["viewOfSession", "viewOfBatch", "buildExport", "eventForView", "applyMessage"]) {
    assert.ok(page.includes(fn), `page.tsx must use ${fn}`);
  }
  assert.ok(fs.readFileSync(path.join(appDir, "components/WaveformEvidenceTimeline.tsx"), "utf8").includes("viewOfWindow"));
  assert.ok(fs.readFileSync(path.join(appDir, "components/ForensicVerdictCard.tsx"), "utf8").includes("VerdictView"));
});

test("H-F8: contract_revision must be exactly verdict-v2.r1 (fail closed)", () => {
  const cases = {
    verdict_v9: env({ contract_revision: "verdict-v9" }),
    wrong_type_number: env({ contract_revision: 2 }),
    wrong_type_null: env({ contract_revision: null }),
    wrong_type_object: env({ contract_revision: { r: "verdict-v2.r1" } }),
    empty: env({ contract_revision: "" }),
    case_variant: env({ contract_revision: "VERDICT-V2.R1" }),
    missing: (() => { const e = env(); delete e.contract_revision; return e; })(),
  };
  assert.equal(parseVerdictMessage(env()).kind, "v2");
  for (const [name, m] of Object.entries(cases)) {
    assert.equal(parseVerdictMessage(m).kind, "malformed", name);
    const s = applyMessage(live([env()]), m);
    const v = viewOfSession(s, NOW);
    assert.equal(v.authorized, false, name);
    assert.equal(v.action, "UNASSESSED", name);
    assert.equal(v.phase, "malformed", name);
  }
  // fresh evidenced ALLOW tagged v9 on a clean connection never authorizes
  const v9 = viewOfSession(live([env({ contract_revision: "verdict-v9" })]), NOW);
  assert.equal(v9.authorized, false);
  assert.equal(v9.action, "UNASSESSED");
});

test("H-F8: batch verdict_v2 with a wrong revision is not accepted", () => {
  const body = { verdict_v2: env({ contract_revision: "verdict-v9" }) };
  const v = viewOfBatch(body, NOW);
  assert.equal(v.authorized, false);
  assert.equal(v.action, "UNASSESSED");
});

test("H-F8: captured real ALLOW verdict mutated to verdict-v9 is rejected", () => {
  const capPath = process.env.VR_CAPTURED || "D:\\VaniRakshak-Complete\\private\\impl-h\\run-audit\\captured.json";
  if (!fs.existsSync(capPath)) return; // private capture is optional locally
  const cap = JSON.parse(fs.readFileSync(capPath, "utf8"));
  const real = cap.ws.filter((m) => m.type === "verdict" && m.schema_version === 2);
  assert.ok(real.length > 0);
  for (const m of real) assert.equal(parseVerdictMessage(m).kind, "v2");
  const allow = real.find((m) => m.policy && m.policy.action === "ALLOW") || real[0];
  const mut = { ...clone(allow), contract_revision: "verdict-v9" };
  assert.equal(parseVerdictMessage(mut).kind, "malformed");
  const ack = cap.ws.find((m) => m.type === "session_ack");
  const s = live([mut], ack);
  const v = viewOfSession(s, (mut.freshness?.issued_at_ms ?? 0) + 10);
  assert.equal(v.authorized, false);
  assert.equal(v.action, "UNASSESSED");
});
