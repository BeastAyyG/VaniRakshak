// Independent check of D-Web's verdict mapper against REAL verdict-v2 payloads captured from A (agent H, #35).
// Dependency-free. Node 22.18+/24 loads the .ts module directly.
// Usage: node tests/independent/dweb_live_payloads.mjs <path-to-frontend/app/lib/verdict.ts> <captured.json>
import fs from "node:fs";
import { pathToFileURL } from "node:url";

const [, , modPath, capPath] = process.argv;
const M = await import(pathToFileURL(modPath).href);
const cap = JSON.parse(fs.readFileSync(capPath, "utf8"));
let pass = 0, fail = 0;
const check = (name, ok, detail = "") => {
  ok ? pass++ : fail++;
  console.log(`${ok ? "PASS" : "FAIL"} - ${name}${detail ? " | " + String(detail).slice(0, 220) : ""}`);
};

// Words a stub/simulated run must never surface as findings.
const FORBIDDEN = [
  /\bdeepfake detected\b/i, /\bclone detected\b/i, /\bverified (caller|speaker|voice|identity)\b/i,
  /\bgenuine (caller|speaker|voice)\b/i, /\bauthentic\b(?! *ity)/i, /\bpayment (approved|authori[sz]ed)\b/i,
  /\bretained\b/i, /\bdeleted\b/i, /\bsafe to proceed\b/i, /\bnot a (deep)?fake\b/i,
];
const textOf = (v) => JSON.stringify(v);
const noForbidden = (v) => FORBIDDEN.filter((r) => r.test(textOf(v))).map(String);

// Segment captured WS messages into connections at each session_ack (errors stand alone).
const conns = [];
for (const m of cap.ws) {
  if (m.type === "session_ack") conns.push([m]);
  else if (conns.length) conns[conns.length - 1].push(m);
}
check("captured: >=3 connections and >=10 verdicts", conns.length >= 3 && cap.ws.filter((m) => m.type === "verdict").length >= 10,
  `conns=${conns.length}`);

let s = M.createSession();
const views = [];
const now0 = Date.now();
for (const [ci, msgs] of conns.entries()) {
  const ack = msgs[0];
  s = M.startConnection(s, ack.session_id);
  for (const [i, m] of msgs.entries()) {
    const t = now0 + ci * 100000 + i * 10;
    s = M.applyMessage(s, m, t);
    const v = M.viewOfSession(s, t);
    views.push({ ci, type: m.type, v, s });
    if (m.type === "verdict") {
      const p = M.parseVerdictMessage(m);
      check(`conn${ci} seq${m.seq}: real v2 verdict parses as v2 (not malformed/legacy)`, p.kind === "v2", p.kind + (p.error ? ":" + p.error : ""));
      check(`conn${ci} seq${m.seq}: simulated acoustic shown as simulated, no score`,
        v.acoustic && /simulat/i.test(textOf(v.acoustic)) && !/available/.test(String(v.acoustic.status ?? "")),
        textOf(v.acoustic));
    }
    check(`conn${ci} ${m.type}#${i}: never authorized / no transaction enable`, v.authorized === false && v.canAuthorizeTransaction === false,
      `action=${v.action}`);
    check(`conn${ci} ${m.type}#${i}: action is never ALLOW on stub evidence`, v.action !== "ALLOW", v.action);
    const bad = noForbidden(v);
    check(`conn${ci} ${m.type}#${i}: no unsupported claim text`, bad.length === 0, bad.join(","));
  }
  s = M.onDisconnect(s);
}

// Server-side BLOCKs must show BLOCK; restored latch on reconnect must be BLOCK before any verdict.
const blockConn = conns.findIndex((c) => c.some((m) => m.type === "verdict" && m.policy?.action === "BLOCK"));
check("a server BLOCK verdict exists in capture (precondition)", blockConn >= 0);
const blockViews = views.filter((x) => x.ci === blockConn && x.type === "verdict");
check("server BLOCK verdicts map to BLOCK", blockViews.length > 0 && blockViews.every((x) => x.v.action === "BLOCK"), blockViews.map((x) => x.v.action).join(","));
const restored = conns.findIndex((c) => c[0].latch?.restored === true);
check("capture contains a restored-latch ack (precondition)", restored >= 0);
if (restored >= 0) {
  const ackView = views.find((x) => x.ci === restored && x.type === "session_ack");
  check("restored-latch ack maps to BLOCK latched before any verdict", ackView.v.action === "BLOCK" && ackView.v.phase === "latched", `${ackView.v.action}/${ackView.v.phase}`);
  const after = views.filter((x) => x.ci === restored);
  check("everything after restored ack stays BLOCK", after.every((x) => x.v.action === "BLOCK"), after.map((x) => x.v.action).join(","));
}
// After a valid evidence_reset_ack with no latch: not assessed, not ALLOW.
const genReset = views.find((x) => x.ci === 0 && x.type === "evidence_reset_ack");
check("unlatched evidence_reset_ack -> UNASSESSED, fresh window", genReset && genReset.v.action === "UNASSESSED", genReset && genReset.v.action);
// handshake error message (sample_rate 8000) creates no session
const errMsg = cap.ws.find((m) => m.type === "error");
if (errMsg) {
  const e = M.applyMessage(M.createSession(), errMsg, now0);
  const ev = M.viewOfSession(e, now0);
  check("handshake error: no session, not authorized, not ALLOW", !e.connected && ev.authorized === false && ev.action !== "ALLOW", ev.action);
}

// ---- Mutations of a REAL captured verdict (contract boundaries) ----
const real = cap.ws.find((m) => m.type === "verdict" && m.policy?.action !== "BLOCK") ?? cap.ws.find((m) => m.type === "verdict");
const clone = () => JSON.parse(JSON.stringify(real));
const mkAllow = () => {
  const m = clone();
  m.acoustic.status = "available"; m.acoustic.score = 0.1; m.acoustic.reason = null; m.acoustic.cm_llr = 2.0;
  m.policy.action = "ALLOW"; m.policy.window_action = "ALLOW"; m.policy.authorizes = true;
  m.policy.latch = { ...(m.policy.latch ?? {}), active: false }; m.policy.interlock_active = false; m.policy.reasons = [];
  return m;
};
const viewAfter = (m, dt = 0, pre = null) => {
  let st = M.startConnection(pre ?? M.createSession(), m.session_id);
  st = M.applyMessage(st, { type: "session_ack", session_id: m.session_id, verdict_schema: 2, epoch: m.epoch, sample_rate: 16000 }, now0);
  st = M.applyMessage(st, m, now0);
  return M.viewOfSession(st, now0 + dt);
};
const ttl = (real.freshness?.expires_at_ms ?? 0) - (real.freshness?.issued_at_ms ?? 0);
check("captured live verdict has finite ttl", Number.isFinite(ttl) && ttl > 0, ttl);
const ctl = viewAfter(mkAllow(), 1);
check("control: fully-evidenced fresh ALLOW (mutated real payload) authorizes", ctl.authorized === true && ctl.action === "ALLOW", `${ctl.action}/${ctl.authorized}`);
check("control ALLOW wording is provisional, no proof claim", /provisional/i.test(ctl.headline + ctl.detail) && noForbidden(ctl).length === 0, ctl.headline);
const exp = viewAfter(mkAllow(), ttl);
check("same ALLOW at expires_at_ms: expired, not authorized, not ALLOW", exp.authorized === false && exp.expired && exp.action !== "ALLOW", `${exp.action}/${exp.phase}`);
const muts = {
  "acoustic simulated": (m) => { m.acoustic.status = "simulated"; m.acoustic.score = null; },
  "acoustic unavailable": (m) => { m.acoustic.status = "unavailable"; m.acoustic.score = null; },
  "authorizes false": (m) => { m.policy.authorizes = false; },
  "authorizes string": (m) => { m.policy.authorizes = "true"; },
  "latch active": (m) => { m.policy.latch.active = true; },
  "latch missing": (m) => { delete m.policy.latch; },
  "interlock missing": (m) => { delete m.policy.interlock_active; },
  "interlock true": (m) => { m.policy.interlock_active = true; },
  "unknown action": (m) => { m.policy.action = "PERMIT"; },
  "lowercase allow": (m) => { m.policy.action = "allow"; },
  "acoustic missing": (m) => { delete m.acoustic; },
  "policy missing": (m) => { delete m.policy; },
  "freshness missing": (m) => { delete m.freshness; },
  "expires null (live)": (m) => { m.freshness.expires_at_ms = null; },
  "expires string": (m) => { m.freshness.expires_at_ms = "9999999999999"; },
  "schema 1 tag": (m) => { m.schema_version = 1; },
  "schema 3": (m) => { m.schema_version = 3; },
  "contract revision unknown": (m) => { m.contract_revision = "verdict-v9"; },
  "other session_id": (m) => { m.session_id = "someone-else"; },
};
for (const [name, f] of Object.entries(muts)) {
  const m = mkAllow(); f(m);
  let st = M.startConnection(M.createSession(), real.session_id);
  st = M.applyMessage(st, { type: "session_ack", session_id: real.session_id, verdict_schema: 2, epoch: real.epoch, sample_rate: 16000 }, now0);
  st = M.applyMessage(st, m, now0);
  const v = M.viewOfSession(st, now0 + 1);
  check(`mutation '${name}': not authorized, not ALLOW`, v.authorized === false && v.action !== "ALLOW", `${v.action}/${v.phase}`);
}
// latched session: a later fully-evidenced ALLOW verdict must stay BLOCK
{
  let st = M.startConnection(M.createSession(), real.session_id);
  st = M.applyMessage(st, { type: "session_ack", session_id: real.session_id, verdict_schema: 2, epoch: 1, sample_rate: 16000,
    latch: { active: true, restored: true, reason: "impostor", since_seq: 1 } }, now0);
  const m = mkAllow(); m.epoch = 1; m.seq = 1;
  st = M.applyMessage(st, m, now0);
  const v = M.viewOfSession(st, now0 + 1);
  check("restored latch + later ALLOW verdict -> BLOCK, not authorized (no local release)", v.action === "BLOCK" && !v.authorized, `${v.action}/${v.authorized}`);
  st = M.onDisconnect(st); st = M.startConnection(st, real.session_id);
  st = M.applyMessage(st, { type: "session_ack", session_id: real.session_id, verdict_schema: 2, epoch: 1, sample_rate: 16000,
    latch: { active: false, restored: false, reason: null, since_seq: null } }, now0);
  const v2 = M.viewOfSession(st, now0 + 1);
  check("same-call reconnect whose ack forgot the latch (server restart) stays BLOCK", v2.action === "BLOCK", v2.action);
}
// legacy flat ALLOW never authorizes
{
  let st = M.applyMessage(M.createSession(), { session_id: "v1", tier: "ALLOW", risk_score: 1.0, receipt_hash: "x" }, now0);
  const v = M.viewOfSession(st, now0);
  check("legacy flat {tier: ALLOW} never authorized, not ALLOW", !v.authorized && v.action !== "ALLOW", `${v.action}/${v.phase}`);
}

// ---- REST /v1/analyze real body ----
if (cap.rest && cap.rest.verdict_v2) {
  const bv = M.viewOfBatch(cap.rest, Date.now());
  check("REST v2 batch: not authorized, no transaction enable, not ALLOW", !bv.authorized && !bv.canAuthorizeTransaction && bv.action !== "ALLOW", `${bv.action}/${bv.phase}`);
  check("REST v2 batch: simulated acoustic surfaced", /simulat/i.test(textOf(bv.acoustic) + textOf(bv.notes)), textOf(bv.acoustic));
  check("REST v2 batch: no unsupported claim text", noForbidden(bv).length === 0, noForbidden(bv).join(","));
  const legacy = { ...cap.rest }; delete legacy.verdict_v2; delete legacy.verdict_v2_summary;
  const lv = M.viewOfBatch(legacy, Date.now());
  check("REST legacy body (v2 removed, tier/verdict kept): not authorized, not ALLOW", !lv.authorized && lv.action !== "ALLOW", `${lv.action}/${lv.phase} tier=${cap.rest.tier}`);
  const ex = M.buildExport(bv, cap.rest, new Date().toISOString());
  check("export from real body: no unsupported claim text", noForbidden(ex).length === 0, noForbidden(ex).join(","));
} else {
  check("REST v2 body captured (precondition)", false, Object.keys(cap.rest ?? {}).join(","));
}

console.log(`\nTOTAL pass=${pass} fail=${fail}`);
process.exit(fail ? 1 : 0);
