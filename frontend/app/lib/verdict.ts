// Shared verdict-v2 parser and state mapper for the VaniRakshak dashboard.
//
// Contract: docs/PROTOCOL.md section 10 and docs/contracts/verdict-v2/
// (revision verdict-v2.r1). Every consumer (live card, file/report view,
// timeline, event log, interlock, exports) must read evidence through this
// module and must not invent a fallback of its own.
//
// Rules enforced here:
//  * acoustic, identity and policy stay separate. No acoustic percentage and
//    no red/green label exists: acoustic.label is always null (no approved
//    boundary) and the uncalibrated score is shown as a plain number.
//  * a missing, malformed, simulated, legacy-only or expired verdict never
//    authorizes. A missing `tier` is never read as ALLOW.
//  * a mismatch is an identity result, not a clone finding. Low suspicion is
//    not proof of authenticity.
//  * epoch, seq, latch and interlock come from the server and are never
//    recomputed from scores. A latch is sticky on the client.
//
// This file must stay free of imports and of non-erasable TypeScript syntax
// so the node test runner can load it directly.

export const CONTRACT_REVISION = "verdict-v2.r1";

export type PolicyAction = "ALLOW" | "UNASSESSED" | "CHALLENGE" | "BLOCK";
export type AcousticStatus = "available" | "unavailable" | "simulated";
export type IdentityStatus =
  | "matched"
  | "mismatched"
  | "inconclusive"
  | "unenrolled"
  | "unavailable"
  | "simulated"
  | "no_target";
export type TargetSelection = "explicit" | "server_default_anchor" | "legacy_fallback" | "none";

const ACTION_SEVERITY: Record<PolicyAction, number> = { ALLOW: 0, UNASSESSED: 1, CHALLENGE: 2, BLOCK: 3 };
const ACTIONS: PolicyAction[] = ["ALLOW", "UNASSESSED", "CHALLENGE", "BLOCK"];
const ACOUSTIC_STATUSES: AcousticStatus[] = ["available", "unavailable", "simulated"];
const IDENTITY_STATUSES: IdentityStatus[] = [
  "matched",
  "mismatched",
  "inconclusive",
  "unenrolled",
  "unavailable",
  "simulated",
  "no_target",
];
const SELECTIONS: TargetSelection[] = ["explicit", "server_default_anchor", "legacy_fallback", "none"];

export interface Verdict {
  /** 2 = parsed v2 envelope, 1 = synthesized from a legacy flat verdict. */
  schema: 1 | 2;
  sessionId: string | null;
  seq: number;
  epoch: number;
  freshness: {
    mode: "live" | "batch";
    issuedAtMs: number;
    expiresAtMs: number | null;
    ttlMs: number | null;
    durationMs: number | null;
  };
  acoustic: {
    status: AcousticStatus;
    score: number | null;
    cmLlr: number | null;
    reason: string | null;
    detector: string | null;
    detectorKind: string | null;
    /** Always null: no acoustic boundary is approved. */
    label: null;
  };
  identity: {
    status: IdentityStatus;
    similarity: number | null;
    targetSelection: TargetSelection;
    targetUserId: string | null;
    backend: "real" | "synthetic" | null;
    reason: string | null;
    matchAbove: number | null;
    mismatchBelow: number | null;
  };
  policy: {
    action: PolicyAction;
    windowAction: PolicyAction;
    authorizes: boolean;
    override: string | null;
    overrideReason: string | null;
    reasons: string[];
    latchActive: boolean;
    latchReason: string | null;
    latchSinceSeq: number | null;
    interlockActive: boolean;
    challengeOpen: boolean;
  };
  /** Legacy fused numbers: diagnostics only, never acoustic evidence. */
  legacy: { riskScore: number | null; pSpoof: number | null; tier: string | null } | null;
  receiptHash: string | null;
}

export type ParseResult =
  | { kind: "v2"; verdict: Verdict }
  | { kind: "legacy"; verdict: Verdict }
  | { kind: "malformed"; error: string }
  | { kind: "none" };

type Obj = Record<string, unknown>;

function isObj(v: unknown): v is Obj {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}
function isNum(v: unknown): v is number {
  return typeof v === "number" && Number.isFinite(v);
}
function isInt(v: unknown): v is number {
  return isNum(v) && Number.isInteger(v);
}
function numOrNull(v: unknown): number | null {
  return isNum(v) ? v : null;
}
function strOrNull(v: unknown): string | null {
  return typeof v === "string" && v.length > 0 ? v : null;
}

class ParseFail extends Error {
  kind: "KeyError" | "ValueError";
  constructor(kind: "KeyError" | "ValueError", detail: string) {
    super(detail);
    this.kind = kind;
  }
}

function need(o: Obj, key: string, ctx: string): unknown {
  if (!(key in o)) throw new ParseFail("KeyError", `${ctx}.${key}`);
  return o[key];
}
function needObj(o: Obj, key: string, ctx: string): Obj {
  const v = need(o, key, ctx);
  if (!isObj(v)) throw new ParseFail("ValueError", `${ctx}.${key}`);
  return v;
}
function needEnum<T extends string>(o: Obj, key: string, allowed: T[], ctx: string): T {
  const v = need(o, key, ctx);
  if (typeof v !== "string" || !(allowed as string[]).includes(v)) {
    throw new ParseFail("ValueError", `${ctx}.${key}`);
  }
  return v as T;
}
function needBool(o: Obj, key: string, ctx: string): boolean {
  const v = need(o, key, ctx);
  if (typeof v !== "boolean") throw new ParseFail("ValueError", `${ctx}.${key}`);
  return v;
}

function parseV2(msg: Obj): Verdict {
  const sessionId = need(msg, "session_id", "verdict");
  if (typeof sessionId !== "string" || sessionId.length === 0) throw new ParseFail("ValueError", "verdict.session_id");
  const seq = need(msg, "seq", "verdict");
  const epoch = need(msg, "epoch", "verdict");
  if (!isInt(seq) || seq < 1) throw new ParseFail("ValueError", "verdict.seq");
  if (!isInt(epoch) || epoch < 1) throw new ParseFail("ValueError", "verdict.epoch");

  const f = needObj(msg, "freshness", "verdict");
  const mode = needEnum<"live" | "batch">(f, "mode", ["live", "batch"], "freshness");
  const issued = need(f, "issued_at_ms", "freshness");
  if (!isNum(issued)) throw new ParseFail("ValueError", "freshness.issued_at_ms");
  const expiresRaw = need(f, "expires_at_ms", "freshness");
  if (expiresRaw !== null && !isNum(expiresRaw)) throw new ParseFail("ValueError", "freshness.expires_at_ms");
  // A live verdict must expire; otherwise it could authorize forever.
  if (mode === "live" && expiresRaw === null) throw new ParseFail("ValueError", "freshness.expires_at_ms");
  const aw = isObj(f.audio_window) ? f.audio_window : null;

  const a = needObj(msg, "acoustic", "verdict");
  const aStatus = needEnum<AcousticStatus>(a, "status", ACOUSTIC_STATUSES, "acoustic");
  const aScoreRaw = need(a, "score", "acoustic");
  let aScore: number | null = null;
  let aLlr: number | null = null;
  if (aStatus === "available") {
    if (!isNum(aScoreRaw) || aScoreRaw < 0 || aScoreRaw > 1) throw new ParseFail("ValueError", "acoustic.score");
    aScore = aScoreRaw;
    aLlr = numOrNull(a.cm_llr);
  }
  // unavailable/simulated: any score present is ignored. It is never shown.
  const prov = isObj(a.provenance) ? a.provenance : null;

  const i = needObj(msg, "identity", "verdict");
  const iStatus = needEnum<IdentityStatus>(i, "status", IDENTITY_STATUSES, "identity");
  const t = isObj(i.target) ? i.target : {};
  const selection = SELECTIONS.includes(t.selection as TargetSelection) ? (t.selection as TargetSelection) : "none";
  const th = isObj(i.thresholds) ? i.thresholds : {};
  const showSim = iStatus === "matched" || iStatus === "mismatched" || iStatus === "inconclusive";

  const p = needObj(msg, "policy", "verdict");
  const action = needEnum<PolicyAction>(p, "action", ACTIONS, "policy");
  const windowAction = needEnum<PolicyAction>(p, "window_action", ACTIONS, "policy");
  const authorizes = needBool(p, "authorizes", "policy");
  const latch = needObj(p, "latch", "policy");
  const latchActive = needBool(latch, "active", "policy.latch");
  const interlock = needBool(p, "interlock_active", "policy");
  const reasonsRaw = need(p, "reasons", "policy");
  if (!Array.isArray(reasonsRaw)) throw new ParseFail("ValueError", "policy.reasons");

  const lg = isObj(msg.legacy) ? msg.legacy : null;

  return {
    schema: 2,
    sessionId,
    seq,
    epoch,
    freshness: {
      mode,
      issuedAtMs: issued,
      expiresAtMs: expiresRaw as number | null,
      ttlMs: numOrNull(f.ttl_ms),
      durationMs: aw ? numOrNull(aw.duration_ms) : null,
    },
    acoustic: {
      status: aStatus,
      score: aScore,
      cmLlr: aLlr,
      reason: strOrNull(a.reason),
      detector: prov ? strOrNull(prov.detector) : null,
      detectorKind: prov ? strOrNull(prov.kind) : null,
      label: null,
    },
    identity: {
      status: iStatus,
      similarity: showSim ? numOrNull(i.similarity) : null,
      targetSelection: selection,
      targetUserId: strOrNull(t.user_id),
      backend: i.backend === "real" || i.backend === "synthetic" ? i.backend : null,
      reason: strOrNull(i.reason),
      matchAbove: numOrNull(th.match_above),
      mismatchBelow: numOrNull(th.mismatch_below),
    },
    policy: {
      action,
      windowAction,
      authorizes,
      override: strOrNull(p.override),
      overrideReason: strOrNull(p.override_reason),
      reasons: reasonsRaw.filter((r): r is string => typeof r === "string"),
      latchActive,
      latchReason: strOrNull(latch.reason),
      latchSinceSeq: isInt(latch.since_seq) ? latch.since_seq : null,
      interlockActive: interlock,
      challengeOpen: p.challenge_open === true,
    },
    legacy: lg
      ? { riskScore: numOrNull(lg.risk_score), pSpoof: numOrNull(lg.p_spoof), tier: strOrNull(lg.tier) }
      : null,
    receiptHash: strOrNull(msg.receipt_hash),
  };
}

function legacyVerdict(msg: Obj, tier: "ALLOW" | "CHALLENGE" | "BLOCK"): Verdict {
  // A flat v1 verdict carries no acoustic evidence. p_spoof is the fused
  // posterior and is not copied into acoustic. The server tier can escalate
  // but a legacy ALLOW is never reassurance and never authorizes.
  const interlock = msg.interlock_active === true || tier === "BLOCK";
  return {
    schema: 1,
    sessionId: null,
    seq: 0,
    epoch: 0,
    freshness: {
      mode: "live",
      issuedAtMs: numOrNull(msg.timestamp_ms) ?? 0,
      expiresAtMs: null,
      ttlMs: null,
      durationMs: null,
    },
    acoustic: {
      status: "unavailable",
      score: null,
      cmLlr: null,
      reason: "legacy_only_evidence",
      detector: null,
      detectorKind: null,
      label: null,
    },
    identity: {
      status: "unavailable",
      similarity: null,
      targetSelection: "none",
      targetUserId: null,
      backend: null,
      reason: "legacy_only_evidence",
      matchAbove: null,
      mismatchBelow: null,
    },
    policy: {
      action: tier === "ALLOW" ? "UNASSESSED" : tier,
      windowAction: tier === "ALLOW" ? "UNASSESSED" : tier,
      authorizes: false,
      override: null,
      overrideReason: null,
      reasons: ["legacy_only_evidence"],
      latchActive: false,
      latchReason: null,
      latchSinceSeq: null,
      interlockActive: interlock,
      challengeOpen: msg.trigger_challenge === true,
    },
    legacy: {
      riskScore: numOrNull(msg.risk_score),
      pSpoof: numOrNull(msg.p_spoof),
      tier,
    },
    receiptHash: strOrNull(msg.receipt_hash),
  };
}

/** Parse one verdict-shaped message. Never throws. */
export function parseVerdictMessage(msg: unknown): ParseResult {
  if (!isObj(msg)) return { kind: "none" };
  if (msg.schema_version === 2) {
    try {
      // Structural errors keep their canonical names; then fail closed on any
      // revision other than the exact contract revision (H-F8).
      const verdict = parseV2(msg);
      if (msg.contract_revision !== CONTRACT_REVISION) throw new ParseFail(msg.contract_revision === undefined ? "KeyError" : "ValueError", "contract_revision");
      return { kind: "v2", verdict };
    } catch (e) {
      const kind = e instanceof ParseFail ? e.kind : "ValueError";
      return { kind: "malformed", error: `malformed_v2_verdict:${kind}` };
    }
  }
  if (msg.schema_version !== undefined) return { kind: "malformed", error: "malformed_v2_verdict:ValueError" };
  const tier = msg.tier;
  if (tier === "ALLOW" || tier === "CHALLENGE" || tier === "BLOCK") return { kind: "legacy", verdict: legacyVerdict(msg, tier) };
  return { kind: "none" };
}

export function isExpired(v: Verdict, nowMs: number): boolean {
  if (v.schema !== 2) return false;
  if (v.freshness.mode === "batch") return false;
  const exp = v.freshness.expiresAtMs;
  if (exp === null || !Number.isFinite(nowMs)) return true;
  return nowMs >= exp;
}

/** Contract fail-closed rule (PROTOCOL 10.5). */
export function isAuthorized(v: Verdict, nowMs: number, latchActive = false): boolean {
  return (
    v.schema === 2 &&
    v.policy.action === "ALLOW" &&
    v.policy.authorizes &&
    v.acoustic.status === "available" &&
    !v.policy.latchActive &&
    !v.policy.interlockActive &&
    !latchActive &&
    !isExpired(v, nowMs)
  );
}

export function maxAction(a: PolicyAction, b: PolicyAction): PolicyAction {
  return ACTION_SEVERITY[a] >= ACTION_SEVERITY[b] ? a : b;
}

// ---------------------------------------------------------------------------
// Session state machine (live stream)
// ---------------------------------------------------------------------------

export interface SessionState {
  connected: boolean;
  closed: boolean;
  negotiatedSchema: 0 | 1 | 2;
  sessionId: string | null;
  epoch: number;
  lastSeq: number;
  verdict: Verdict | null;
  /** Local clock when the current verdict arrived, or null if unknown. */
  verdictReceivedAtMs: number | null;
  freshWindowRequired: boolean;
  latch: { active: boolean; reason: string | null; sinceSeq: number | null; restored: boolean };
  parseError: string | null;
  rejected: number;
}

export function createSession(): SessionState {
  return {
    connected: false,
    closed: false,
    negotiatedSchema: 0,
    sessionId: null,
    epoch: 0,
    lastSeq: 0,
    verdict: null,
    verdictReceivedAtMs: null,
    freshWindowRequired: true,
    latch: { active: false, reason: null, sinceSeq: null, restored: false },
    parseError: null,
    rejected: 0,
  };
}

function withLatch(s: SessionState, src: unknown, restored: boolean): SessionState {
  if (!isObj(src) || src.active !== true) return s;
  return {
    ...s,
    latch: {
      active: true,
      reason: strOrNull(src.reason) ?? s.latch.reason,
      sinceSeq: isInt(src.since_seq) ? src.since_seq : s.latch.sinceSeq,
      restored: restored || s.latch.restored,
    },
  };
}

/** Pure reducer: apply one parsed JSON message from the socket. */
export function applyMessage(s: SessionState, msg: unknown, receivedAtMs?: number): SessionState {
  if (!isObj(msg)) return s;
  const type = msg.type;

  if (type === "session_ack") {
    const id = strOrNull(msg.session_id);
    const v2 = msg.verdict_schema === 2;
    // A different session id is a new call: nothing is inherited.
    const sameCall = id !== null && id === s.sessionId;
    let next: SessionState = {
      ...createSession(),
      connected: true,
      negotiatedSchema: v2 ? 2 : 1,
      sessionId: id ?? s.sessionId,
      epoch: v2 && isInt(msg.epoch) && msg.epoch >= 1 ? msg.epoch : v2 ? 1 : 0,
      lastSeq: 0,
      latch: sameCall ? s.latch : createSession().latch,
    };
    next = withLatch(next, msg.latch, msg.latch !== undefined && isObj(msg.latch) && msg.latch.restored === true);
    return next;
  }

  if (type === "verdict" || (type === undefined && "tier" in msg)) {
    const r = parseVerdictMessage(msg);
    if (r.kind === "none") return s;
    if (r.kind === "malformed") {
      // Fail closed: the current verdict is dropped, the latch is kept.
      return { ...s, verdict: null, parseError: r.error };
    }
    if (r.kind === "legacy") {
      return { ...s, verdict: r.verdict, parseError: null };
    }
    const v = r.verdict;
    if (s.sessionId !== null && v.sessionId !== s.sessionId) return { ...s, rejected: s.rejected + 1 };
    if (v.epoch < s.epoch) return { ...s, rejected: s.rejected + 1 };
    if (v.epoch === s.epoch && v.seq <= s.lastSeq) return { ...s, rejected: s.rejected + 1 };
    let next: SessionState = {
      ...s,
      sessionId: s.sessionId ?? v.sessionId,
      epoch: v.epoch,
      lastSeq: v.seq,
      verdict: v,
      verdictReceivedAtMs: receivedAtMs !== undefined && Number.isFinite(receivedAtMs) ? receivedAtMs : null,
      freshWindowRequired: false,
      parseError: null,
    };
    if (v.policy.latchActive) {
      next = {
        ...next,
        latch: {
          active: true,
          reason: v.policy.latchReason ?? next.latch.reason,
          sinceSeq: v.policy.latchSinceSeq ?? next.latch.sinceSeq,
          restored: next.latch.restored,
        },
      };
    }
    return next;
  }

  if (type === "evidence_reset_ack") {
    const ep = isInt(msg.epoch) ? msg.epoch : s.epoch;
    let next: SessionState = {
      ...s,
      epoch: Math.max(ep, s.epoch),
      verdict: null,
      freshWindowRequired: true,
      parseError: null,
    };
    if (isObj(msg.policy) && msg.policy.action === "BLOCK") {
      next = withLatch(next, { active: true, reason: next.latch.reason }, false);
    }
    return next;
  }

  if (type === "policy_state") {
    let next = s;
    if (isInt(msg.epoch) && msg.epoch >= s.epoch) next = { ...next, epoch: msg.epoch };
    if (isObj(msg.policy)) {
      const lt = isObj(msg.policy.latch) ? msg.policy.latch : null;
      if (lt && lt.active === true) next = withLatch(next, lt, false);
      else if (msg.policy.action === "BLOCK") next = withLatch(next, { active: true }, false);
    }
    return next;
  }

  if (type === "session_closed") return { ...s, closed: true, connected: false, verdict: null };
  if (type === "error" || type === "event_rejected") return { ...s, rejected: s.rejected + 1 };
  return s;
}

/** Begin (or resume) a call before the handshake. Reusing the id keeps the latch. */
export function startConnection(s: SessionState, sessionId: string): SessionState {
  const same = s.sessionId === sessionId;
  return { ...createSession(), sessionId, latch: same ? s.latch : createSession().latch };
}

/** Socket closed or lost: evidence is gone, the latch stays. */
export function onDisconnect(s: SessionState): SessionState {
  return { ...s, connected: false, verdict: null, freshWindowRequired: true };
}

/** Local evidence reset (mute, gap, stream replacement). Latch kept. */
export function onLocalReset(s: SessionState): SessionState {
  return { ...s, verdict: null, freshWindowRequired: true };
}

// ---------------------------------------------------------------------------
// View model: the only thing UI code renders
// ---------------------------------------------------------------------------

export type Phase =
  | "idle"
  | "collecting"
  | "live"
  | "expired"
  | "latched"
  | "batch"
  | "malformed"
  | "legacy_only"
  | "closed";
export type Tone = "neutral" | "caution" | "danger" | "ok";

export interface AcousticView {
  state: "available" | "unavailable" | "simulated" | "legacy_only" | "none";
  title: string;
  /** Plain uncalibrated number text, or null. Never a percentage. */
  scoreText: string | null;
  detail: string;
  simulated: boolean;
}
export interface IdentityView {
  state: IdentityStatus | "none";
  title: string;
  similarityText: string | null;
  targetText: string;
  detail: string;
  simulated: boolean;
}
export interface PolicyView {
  action: PolicyAction;
  windowAction: PolicyAction | null;
  title: string;
  detail: string;
  reasonTexts: string[];
  overrideText: string | null;
  latchText: string | null;
  interlockActive: boolean;
}
export interface VerdictView {
  phase: Phase;
  action: PolicyAction;
  /** Contract authorization: fresh, v2, ALLOW, available acoustic, no latch. */
  authorized: boolean;
  /** UI may enable a transaction button: authorized AND a live verdict. */
  canAuthorizeTransaction: boolean;
  expired: boolean;
  tone: Tone;
  headline: string;
  detail: string;
  acoustic: AcousticView;
  identity: IdentityView;
  policy: PolicyView;
  epoch: number | null;
  seq: number | null;
  receiptHash: string | null;
  notes: string[];
}

const ACOUSTIC_REASON_TEXT: Record<string, string> = {
  no_window: "No audio window has been scored yet.",
  silence: "The window is silent, so there is nothing to assess.",
  insufficient_speech: "Too little speech in the window to assess.",
  poor_audio_quality: "Audio quality is too poor to assess.",
  detector_nonfinite: "The detector returned an invalid value, so no score is shown.",
  stub_detector: "SIMULATED: the detector is a placeholder stub, not real acoustic evidence.",
  legacy_only_evidence: "The server sent no acoustic evidence (legacy v1 protocol).",
};

const POLICY_REASON_TEXT: Record<string, string> = {
  decisive_speaker_mismatch: "Speaker similarity was far below the provisional mismatch threshold.",
  clone_rule: "Server clone rule fired (provisional policy rule, not a verified clone finding).",
  latched_block: "An earlier BLOCK is latched for the rest of the call.",
  latch_restored: "A BLOCK latch from an earlier connection of this call was restored.",
  acoustic_suspicion_floor: "Optional provisional acoustic floor forced at least a challenge.",
  legacy_only_evidence: "No v2 evidence from the server.",
};

function fmt3(n: number): string {
  return n.toFixed(3);
}

export function describeAcoustic(v: Verdict | null): AcousticView {
  if (!v) {
    return { state: "none", title: "Acoustic: no evidence yet", scoreText: null, detail: "Waiting for a scored window.", simulated: false };
  }
  const a = v.acoustic;
  if (v.schema === 1 || a.reason === "legacy_only_evidence") {
    return {
      state: "legacy_only",
      title: "Acoustic: unavailable",
      scoreText: null,
      detail: ACOUSTIC_REASON_TEXT.legacy_only_evidence,
      simulated: false,
    };
  }
  if (a.status === "available" && a.score !== null) {
    const llr = a.cmLlr !== null ? `, LLR ${a.cmLlr.toFixed(2)}` : "";
    return {
      state: "available",
      title: "Acoustic: scored, no verdict",
      scoreText: `${fmt3(a.score)}${llr}`,
      detail:
        "Uncalibrated countermeasure score (higher is more spoof-like). Not a probability and no approved boundary exists, so it is shown as a number only. A low score is not proof of authenticity.",
      simulated: false,
    };
  }
  const why = (a.reason && ACOUSTIC_REASON_TEXT[a.reason]) || "Acoustic evidence is not available for this window.";
  if (a.status === "simulated") {
    return { state: "simulated", title: "Acoustic: SIMULATED", scoreText: null, detail: why, simulated: true };
  }
  return { state: "unavailable", title: "Acoustic: unavailable", scoreText: null, detail: why, simulated: false };
}

function targetText(v: Verdict): string {
  const id = v.identity.targetUserId;
  switch (v.identity.targetSelection) {
    case "explicit":
      return `Target: ${id ?? "unnamed"} (selected by the caller). Peer not verified.`;
    case "server_default_anchor":
      return `Target: ${id ?? "unnamed"} (server default anchor, not chosen by the caller). Peer not verified.`;
    case "legacy_fallback":
      return `Target: ${id ?? "unnamed"} (legacy fallback to the loaded anchor). Peer not verified.`;
    default:
      return "No target selected.";
  }
}

export function describeIdentity(v: Verdict | null): IdentityView {
  if (!v) {
    return { state: "none", title: "Identity: no evidence yet", similarityText: null, targetText: "", detail: "", simulated: false };
  }
  const i = v.identity;
  const sim = i.similarity !== null ? fmt3(i.similarity) : null;
  const tt = targetText(v);
  const thr =
    i.matchAbove !== null && i.mismatchBelow !== null
      ? ` Provisional thresholds: match above ${i.matchAbove}, mismatch below ${i.mismatchBelow}.`
      : "";
  switch (i.status) {
    case "matched":
      return {
        state: "matched",
        title: "Identity: similar to target",
        similarityText: sim,
        targetText: tt,
        detail: `Similarity to the selected target is above the match threshold.${thr} This is identity only, not proof the audio is genuine.`,
        simulated: false,
      };
    case "mismatched":
      return {
        state: "mismatched",
        title: "Identity: differs from target",
        similarityText: sim,
        targetText: tt,
        detail: `Similarity to the selected target is below the mismatch threshold.${thr} This is an identity result, not a clone or synthetic-voice finding.`,
        simulated: false,
      };
    case "inconclusive":
      return {
        state: "inconclusive",
        title: "Identity: inconclusive",
        similarityText: sim,
        targetText: tt,
        detail: `Similarity falls between the thresholds (ties resolve as inconclusive).${thr}`,
        simulated: false,
      };
    case "unenrolled":
      return { state: "unenrolled", title: "Identity: target not enrolled", similarityText: null, targetText: tt, detail: "The selected target has no enrolment, so no similarity was computed.", simulated: false };
    case "simulated":
      return { state: "simulated", title: "Identity: SIMULATED", similarityText: null, targetText: tt, detail: "SIMULATED: the speaker backend is a synthetic stub, so no similarity is shown.", simulated: true };
    case "no_target":
      return { state: "no_target", title: "Identity: no target", similarityText: null, targetText: tt, detail: "No target was selected, so no identity check ran.", simulated: false };
    default:
      return { state: "unavailable", title: "Identity: unavailable", similarityText: null, targetText: tt, detail: i.reason === "legacy_only_evidence" ? "The server sent no identity evidence (legacy v1 protocol)." : "No identity result for this window.", simulated: false };
  }
}

function describePolicy(v: Verdict | null, action: PolicyAction, latchText: string | null): PolicyView {
  const base = { windowAction: v ? v.policy.windowAction : null, interlockActive: v ? v.policy.interlockActive || latchText !== null : latchText !== null };
  const reasonTexts = v ? v.policy.reasons.map((r) => POLICY_REASON_TEXT[r] ?? r) : [];
  const overrideText = v && v.policy.override
    ? `Server override "${v.policy.override}"${v.policy.overrideReason ? ` (${v.policy.overrideReason})` : ""}. Provisional policy rule, not a forensic finding.`
    : null;
  const table: Record<PolicyAction, { title: string; detail: string }> = {
    ALLOW: { title: "Policy: ALLOW (provisional)", detail: "The server did not escalate this window. Thresholds are provisional and uncalibrated." },
    UNASSESSED: { title: "Policy: not assessed", detail: "No usable evidence. This is not a pass and nothing is authorized." },
    CHALLENGE: { title: "Policy: CHALLENGE", detail: "The server requests a live voice challenge before proceeding." },
    BLOCK: { title: "Policy: BLOCK", detail: "The server blocked this call." },
  };
  return { action, ...base, title: table[action].title, detail: table[action].detail, reasonTexts, overrideText, latchText };
}

function toneFor(action: PolicyAction, authorized: boolean): Tone {
  if (action === "BLOCK") return "danger";
  if (action === "CHALLENGE") return "caution";
  if (action === "ALLOW" && authorized) return "ok";
  return "neutral";
}

function latchTextOf(active: boolean, sinceSeq: number | null, restored: boolean): string | null {
  if (!active) return null;
  const since = sinceSeq !== null ? ` since window ${sinceSeq}` : "";
  return `BLOCK latched${since}${restored ? " (restored from an earlier connection)" : ""}. It holds for the rest of the call and no window can clear it.`;
}

function baseView(): VerdictView {
  return {
    phase: "idle",
    action: "UNASSESSED",
    authorized: false,
    canAuthorizeTransaction: false,
    expired: false,
    tone: "neutral",
    headline: "No evidence yet",
    detail: "Nothing has been assessed. Nothing is authorized.",
    acoustic: describeAcoustic(null),
    identity: describeIdentity(null),
    policy: describePolicy(null, "UNASSESSED", null),
    epoch: null,
    seq: null,
    receiptHash: null,
    notes: [],
  };
}

function simulatedNotes(acoustic: AcousticView, identity: IdentityView): string[] {
  const out: string[] = [];
  if (acoustic.simulated) out.push("Acoustic evidence is SIMULATED.");
  if (identity.simulated) out.push("Identity evidence is SIMULATED.");
  return out;
}

/** View of a live session at time nowMs. */
export function viewOfSession(s: SessionState, nowMs: number): VerdictView {
  const view = baseView();
  const latchText = latchTextOf(s.latch.active, s.latch.sinceSeq, s.latch.restored);
  const v = s.verdict;

  if (s.closed) {
    const action: PolicyAction = s.latch.active ? "BLOCK" : "UNASSESSED";
    return { ...view, phase: "closed", action, tone: toneFor(action, false), headline: "Call ended", detail: "The server closed the session. Nothing is authorized.", policy: describePolicy(null, action, latchText) };
  }
  if (s.parseError && !v) {
    const action: PolicyAction = s.latch.active ? "BLOCK" : "UNASSESSED";
    return { ...view, phase: "malformed", action, tone: toneFor(action, false), headline: "Verdict could not be read", detail: `The server message was rejected (${s.parseError}). Treated as not assessed, never as ALLOW.`, policy: describePolicy(null, action, latchText) };
  }
  if (!v) {
    const action: PolicyAction = s.latch.active ? "BLOCK" : "UNASSESSED";
    const waiting = s.connected;
    return {
      ...view,
      phase: s.latch.active ? "latched" : waiting ? "collecting" : "idle",
      action,
      tone: toneFor(action, false),
      headline: s.latch.active ? "BLOCK latched" : waiting ? "Collecting audio" : "No evidence yet",
      detail: waiting
        ? "A fresh full audio window (about 4 seconds) is needed before anything is assessed. Nothing is authorized."
        : "Not connected. Nothing is assessed or authorized.",
      policy: describePolicy(null, action, latchText),
      epoch: s.epoch || null,
    };
  }

  // Server and client clocks differ, so a live verdict ages from its issue
  // time by the time elapsed locally since it arrived.
  const effNow =
    v.schema === 2 && s.verdictReceivedAtMs !== null && Number.isFinite(nowMs)
      ? v.freshness.issuedAtMs + Math.max(0, nowMs - s.verdictReceivedAtMs)
      : nowMs;
  const expired = isExpired(v, effNow);
  const authorized = isAuthorized(v, effNow, s.latch.active);
  let action: PolicyAction = v.policy.action;
  if (s.latch.active) action = "BLOCK";
  if (action === "ALLOW" && !authorized) action = "UNASSESSED";
  const acoustic = describeAcoustic(v);
  const identity = describeIdentity(v);
  const legacyOnly = v.schema === 1;
  const phase: Phase = legacyOnly ? "legacy_only" : s.latch.active ? "latched" : expired ? "expired" : "live";
  const notes = simulatedNotes(acoustic, identity);
  if (expired) notes.push("This verdict has expired and authorizes nothing.");
  if (legacyOnly) notes.push("Legacy v1 verdict: no acoustic or identity evidence. Never authorizes.");

  const headline =
    phase === "latched" ? "BLOCK latched"
    : phase === "expired" ? "Last verdict expired"
    : action === "BLOCK" ? "Server policy: BLOCK"
    : action === "CHALLENGE" ? "Server policy: CHALLENGE"
    : action === "ALLOW" ? "Server policy: ALLOW (provisional)"
    : legacyOnly ? "Evidence unavailable (legacy server)"
    : "Not assessed";
  const detail =
    action === "ALLOW"
      ? "Fresh verdict, acoustic score present and no latch. Provisional thresholds, not proof of authenticity."
      : action === "UNASSESSED"
      ? "No usable evidence for this window. This is not a pass."
      : policyDetail(action);

  return {
    phase,
    action,
    authorized,
    canAuthorizeTransaction: authorized && v.freshness.mode === "live",
    expired,
    tone: toneFor(action, authorized),
    headline,
    detail,
    acoustic,
    identity,
    policy: describePolicy(v, action, latchText),
    epoch: v.schema === 2 ? v.epoch : null,
    seq: v.schema === 2 ? v.seq : null,
    receiptHash: v.receiptHash,
    notes,
  };
}

function policyDetail(action: PolicyAction): string {
  return action === "BLOCK" ? "The server blocked this call." : "The server requests a live voice challenge.";
}

// ---------------------------------------------------------------------------
// Batch (uploaded file) responses
// ---------------------------------------------------------------------------

export interface BatchSummary {
  windows: number | null;
  acousticAvailable: number | null;
  anyBlock: boolean;
  perWindow: { seq: number | null; status: string; reason: string | null }[];
}

export function parseBatchSummary(raw: unknown): BatchSummary | null {
  if (!isObj(raw)) return null;
  const per = Array.isArray(raw.windows_acoustic) ? raw.windows_acoustic : [];
  return {
    windows: isInt(raw.windows) ? raw.windows : null,
    acousticAvailable: isInt(raw.windows_acoustic_available) ? raw.windows_acoustic_available : null,
    anyBlock: raw.any_block === true,
    perWindow: per.filter(isObj).map((w) => ({
      seq: isInt(w.seq) ? w.seq : null,
      status: typeof w.status === "string" ? w.status : "unavailable",
      reason: strOrNull(w.reason),
    })),
  };
}

/** View of a file/REST analysis response (ForensicReportData + verdict_v2). */
export function viewOfBatch(body: unknown, nowMs: number): VerdictView {
  const view = baseView();
  const b = isObj(body) ? body : {};
  const summary = parseBatchSummary(b.verdict_v2_summary);

  if (b.verdict_v2 === undefined || b.verdict_v2 === null) {
    // Legacy report: fused numbers only. No tier is recomputed from them.
    return {
      ...view,
      phase: "legacy_only",
      headline: "Evidence unavailable (legacy report)",
      detail: "This report has no v2 evidence. Acoustic and identity evidence are unavailable and nothing is authorized. The legacy numbers below are diagnostics only.",
      acoustic: describeAcoustic(legacyVerdict({}, "ALLOW")),
      identity: describeIdentity(legacyVerdict({}, "ALLOW")),
      notes: ["Legacy fused numbers are not acoustic evidence."],
    };
  }

  const r = parseVerdictMessage(b.verdict_v2);
  if (r.kind !== "v2") {
    return {
      ...view,
      phase: "malformed",
      headline: "Verdict could not be read",
      detail: `The analysis response was rejected (${r.kind === "malformed" ? r.error : "not a v2 envelope"}). Treated as not assessed.`,
    };
  }
  const v = r.verdict;
  // The representative window is the last one. A BLOCK in any window counts.
  let action = v.policy.action;
  if (summary?.anyBlock) action = "BLOCK";
  if (v.policy.latchActive) action = "BLOCK";
  const authorized = isAuthorized(v, nowMs) && action === "ALLOW";
  if (action === "ALLOW" && !authorized) action = "UNASSESSED";
  const acoustic = describeAcoustic(v);
  const identity = describeIdentity(v);
  const notes = simulatedNotes(acoustic, identity);
  if (summary && summary.windows !== null && summary.acousticAvailable !== null) {
    notes.push(`Acoustic evidence was available in ${summary.acousticAvailable} of ${summary.windows} windows.`);
  }
  notes.push("File analysis: not a live call, so it never unlocks a transaction.");
  return {
    phase: "batch",
    action,
    authorized,
    canAuthorizeTransaction: false,
    expired: false,
    tone: toneFor(action, authorized),
    headline: action === "BLOCK" ? "Server policy: BLOCK" : action === "CHALLENGE" ? "Server policy: CHALLENGE" : action === "ALLOW" ? "Server policy: ALLOW (provisional)" : "Not assessed",
    detail: action === "ALLOW" ? "Provisional thresholds on a recorded file. Not proof of authenticity." : action === "UNASSESSED" ? "No usable evidence. This is not a pass." : policyDetail(action),
    acoustic,
    identity,
    policy: describePolicy(v, action, latchTextOf(v.policy.latchActive, v.policy.latchSinceSeq, false)),
    epoch: v.epoch,
    seq: v.seq,
    receiptHash: v.receiptHash,
    notes,
  };
}

// ---------------------------------------------------------------------------
// Legacy diagnostics, timeline windows, events and exports
// ---------------------------------------------------------------------------

export interface DiagnosticRow {
  label: string;
  value: string;
}

/** Genuine legacy numbers, labelled as diagnostics. p_spoof is not acoustic. */
export function legacyDiagnostics(report: unknown): DiagnosticRow[] {
  if (!isObj(report)) return [];
  const rows: DiagnosticRow[] = [];
  const risk = numOrNull(report.overall_risk_score);
  if (risk !== null) rows.push({ label: "Legacy fused risk (diagnostic, not acoustic)", value: `${risk.toFixed(1)} / 100` });
  const sim = numOrNull(report.mean_speaker_sim);
  if (report.asv_evaluated === false) rows.push({ label: "Speaker similarity", value: "not evaluated" });
  else if (sim !== null) rows.push({ label: report.asv_synthetic === true ? "Speaker similarity (SIMULATED backend)" : "Speaker similarity", value: sim.toFixed(3) });
  const flat = numOrNull(report.mean_high_band_flatness);
  if (flat !== null) rows.push({ label: "High-band spectral flatness (raw DSP)", value: flat.toFixed(4) });
  const tremor = numOrNull(report.mean_micro_tremor);
  if (tremor !== null) rows.push({ label: "8-14 Hz tremor ratio (raw DSP)", value: tremor.toFixed(4) });
  const jumps = numOrNull(report.vocoder_phase_discontinuities_detected);
  if (jumps !== null) rows.push({ label: "Phase-jump candidates (raw DSP, not a splice finding)", value: String(jumps) });
  return rows;
}

export interface WindowViewInput {
  window_index: number;
  start_sec: number;
  end_sec: number;
  speech_ratio?: number | null;
  acoustic_anomaly_score?: number | null;
  speaker_cosine_sim?: number | null;
  high_band_flatness?: number | null;
  inference_ms?: number | null;
}
export interface WindowView {
  badge: string;
  simulated: boolean;
  rows: DiagnosticRow[];
}

/**
 * Timeline cell for one window. Always neutral: no clone, splice, impostor or
 * bona fide label is derived from legacy numbers. A per-window acoustic status
 * is shown only when the batch summary lines up with the window list.
 */
export function viewOfWindow(w: WindowViewInput, index: number, total: number, summary: BatchSummary | null): WindowView {
  const aligned = summary && summary.perWindow.length === total ? summary.perWindow[index] : null;
  let badge = "LEGACY DIAGNOSTIC";
  let simulated = false;
  if (aligned) {
    if (aligned.status === "available") badge = "ACOUSTIC SCORED";
    else if (aligned.status === "simulated") { badge = "SIMULATED"; simulated = true; }
    else badge = "ACOUSTIC UNAVAILABLE";
  }
  const rows: DiagnosticRow[] = [];
  const sim = numOrNull(w.speaker_cosine_sim);
  rows.push({ label: "Speaker sim", value: sim !== null ? sim.toFixed(2) : "N/A" });
  const flat = numOrNull(w.high_band_flatness);
  rows.push({ label: "HF flatness", value: flat !== null ? flat.toFixed(3) : "N/A" });
  const fused = numOrNull(w.acoustic_anomaly_score);
  rows.push({ label: "Legacy fused (not acoustic)", value: fused !== null ? fused.toFixed(3) : "N/A" });
  return { badge, simulated, rows };
}

export function eventForView(view: VerdictView): { message: string; severity: "info" | "warning" | "critical" } {
  const sev = view.tone === "danger" ? "critical" : view.tone === "caution" || view.phase === "malformed" ? "warning" : "info";
  const parts = [view.headline];
  if (view.acoustic.scoreText) parts.push(`acoustic ${view.acoustic.scoreText} (uncalibrated)`);
  else parts.push(`acoustic ${view.acoustic.state}`);
  parts.push(`identity ${view.identity.state}${view.identity.similarityText ? ` ${view.identity.similarityText}` : ""}`);
  if (view.epoch !== null && view.seq !== null) parts.push(`epoch ${view.epoch} seq ${view.seq}`);
  return { message: parts.join(" | "), severity: sev };
}

/** Export payload. Makes no retention, payment or authenticity claim. */
export function buildExport(view: VerdictView, report: unknown, nowIso: string): Obj {
  const b = isObj(report) ? report : {};
  return {
    title: "VaniRakshak forensic evidence export",
    contract_revision: CONTRACT_REVISION,
    exported_at: nowIso,
    notice:
      "Thresholds are provisional and uncalibrated. Acoustic scores are not probabilities. Identity similarity is not proof of authenticity. This export makes no retention or payment claim.",
    state: {
      phase: view.phase,
      action: view.action,
      authorized: view.authorized,
      expired: view.expired,
      headline: view.headline,
      epoch: view.epoch,
      seq: view.seq,
      notes: view.notes,
    },
    acoustic: { state: view.acoustic.state, score: view.acoustic.scoreText, detail: view.acoustic.detail },
    identity: { state: view.identity.state, similarity: view.identity.similarityText, target: view.identity.targetText, detail: view.identity.detail },
    policy: { action: view.policy.action, window_action: view.policy.windowAction, reasons: view.policy.reasonTexts, override: view.policy.overrideText, latch: view.policy.latchText },
    receipt_hash: view.receiptHash,
    verdict_v2: b.verdict_v2 ?? null,
    verdict_v2_summary: b.verdict_v2_summary ?? null,
    legacy_diagnostics: legacyDiagnostics(report),
    audio_sha256: typeof b.audio_sha256 === "string" ? b.audio_sha256 : null,
  };
}
