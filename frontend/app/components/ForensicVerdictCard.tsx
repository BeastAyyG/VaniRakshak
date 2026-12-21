"use client";

import React from "react";
import { ShieldCheck, ShieldAlert, UserX, Download, Lock, Unlock, Cpu, MessageSquareWarning } from "lucide-react";
import { WindowResult } from "./WaveformEvidenceTimeline";
import type { VerdictView, DiagnosticRow, Tone } from "../lib/verdict";

export interface ForensicReportData {
  session_id: string;
  audio_sha256: string;
  duration_sec: number;
  device_used: string;
  windows_count: number;
  overall_risk_score: number;
  /** Legacy policy-derived label. Never rendered: use verdict_v2 via lib/verdict.ts. */
  verdict?: string;
  windows?: WindowResult[];
  mean_acoustic_anomaly?: number;
  max_acoustic_anomaly?: number;
  /**
   * Whether ASV actually ran a real biometric comparison this report (the
   * backend's `asv_evaluated` / `metrics.asv_evaluated`). When false,
   * `mean_speaker_sim` is the fusion-neutral 0.5 placeholder, not a
   * measured similarity — see vanirakshak/detectors/pipeline.py. Optional
   * so a report built before this field existed still renders (as
   * "evaluated", matching the old always-render-a-number behavior).
   */
  asv_evaluated?: boolean;
  /**
   * Whether the ASV backend behind `mean_speaker_sim` is the synthetic
   * random-projection stub rather than real speaker biometrics (the backend's
   * `asv_synthetic` / `models.asv_synthetic`, G7). When true the tile below is
   * relabelled "(SYNTHETIC)" with an amber "Demo projection — NOT a voiceprint"
   * note, so a number that carries no speaker-identity information cannot be
   * mistaken for a voiceprint. Optional so a report built before this field
   * existed still renders (unlabelled, matching the old behavior).
   */
  asv_synthetic?: boolean;
  mean_speaker_sim?: number | null;
  mean_micro_tremor?: number | null;
  mean_spectral_flatness?: number | null;
  mean_high_band_flatness?: number | null;
  mean_zcr_variance?: number | null;
  vocoder_phase_discontinuities_detected?: number;
  detected_boundary_timestamps?: number[];
  /**
   * Real (non-stub) signal from the trained ml/ model: an IDENTITY check
   * ("is this the enrolled voice?"). Deliberately kept separate from
   * `verdict` — it is NOT a clone/synthetic decision.
   */
  target_speaker?: {
    available: boolean;
    label: string;
    is_target: boolean;
    prob_target?: number | null;
    llr?: number | null;
    reason?: string | null;
  } | null;

  /**
   * Parallel ASR + scam-keyword context signal (vanirakshak/semantic/).
   * Advisory only — a small additive term in the acoustic risk fusion, never
   * the source of `verdict` itself. See docs/PROTOCOL.md §3.1.
   */
  semantic?: {
    available: boolean;
    transcript?: string;
    hinglish_text?: string;
    matches?: { category: string; term: string }[];
    categories_hit?: string[];
    semantic_risk?: number;
    /** Bag-of-words scam vocabulary score, before claim verification. */
    keyword_risk?: number;
    /** Max severity among fired policy-contradiction rules (claims.py). */
    claim_risk?: number;
    /** Specific verified contradictions, each citable to an authority. */
    claim_findings?: {
      rule_id: string;
      claim: string;
      finding: string;
      authority: string;
      severity: number;
      matched_terms?: string[];
    }[];
    reason?: string | null;
  } | null;
  /** v2 evidence envelope for the representative window (server-provided). */
  verdict_v2?: unknown;
  verdict_v2_summary?: unknown;
}

type Semantic = ForensicReportData["semantic"];
type TargetSpeaker = ForensicReportData["target_speaker"];

interface ForensicVerdictCardProps {
  view: VerdictView;
  /** Where the evidence came from, shown on the card. */
  sourceLabel: string;
  diagnostics: DiagnosticRow[];
  targetSpeaker?: TargetSpeaker;
  semantic?: Semantic;
  onDownloadReport: () => void;
}

const TONE_BADGE: Record<Tone, string> = {
  neutral: "border-white/[0.14] bg-[#171717] text-[#d4d4d4]",
  caution: "border-amber-500/30 bg-amber-500/10 text-amber-400",
  danger: "border-rose-500/30 bg-rose-500/10 text-rose-400",
  ok: "border-emerald-500/30 bg-emerald-500/10 text-emerald-400",
};

function gatewayText(view: VerdictView): string {
  if (view.canAuthorizeTransaction) return "AUTHORIZED (provisional, fresh verdict)";
  if (view.action === "BLOCK") return "LOCKED";
  if (view.action === "CHALLENGE") return "CHALLENGE REQUIRED";
  if (view.phase === "expired") return "NOT AUTHORIZED (verdict expired)";
  return "NOT AUTHORIZED";
}

function Panel({ label, title, children, tone }: { label: string; title: string; children: React.ReactNode; tone?: Tone }) {
  return (
    <div className="rounded-md border border-white/[0.06] bg-[#141414] p-3.5">
      <span className="font-mono text-[10px] uppercase tracking-wider text-[#888888] block">{label}</span>
      <span className={`mt-1 block text-sm font-semibold ${tone === "danger" ? "text-rose-300" : tone === "caution" ? "text-amber-300" : "text-white"}`}>{title}</span>
      <div className="mt-2 space-y-1.5 text-[11px] leading-relaxed text-[#a1a1a1]">{children}</div>
    </div>
  );
}

export default function ForensicVerdictCard({ view, sourceLabel, diagnostics, targetSpeaker, semantic, onDownloadReport }: ForensicVerdictCardProps) {
  const report = { target_speaker: targetSpeaker, semantic };
  const Icon = view.action === "BLOCK" ? ShieldAlert : view.tone === "ok" ? ShieldCheck : Cpu;
  return (
    <div className="rounded-xl border border-white/[0.08] bg-[#0c0c0c] p-6 shadow-sm">
      <div className="flex flex-col gap-4">
        <div className="flex items-start justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="p-2 rounded-md bg-[#171717] border border-white/[0.08]">
              <Icon className="h-5 w-5 text-[#d4d4d4]" />
            </div>
            <div>
              <h3 className="text-xl font-semibold tracking-[-0.96px] text-white">{view.headline}.</h3>
              <p className="font-mono text-xs text-[#a1a1a1]">
                {sourceLabel}
                {view.epoch !== null && view.seq !== null ? ` | epoch ${view.epoch}, window ${view.seq}` : ""}
              </p>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <span className={`inline-flex items-center rounded-full border px-3 py-0.5 font-mono text-[11px] font-medium tracking-wide uppercase ${TONE_BADGE[view.tone]}`}>
              {view.action}
            </span>
            <button
              type="button"
              onClick={onDownloadReport}
              className="hidden sm:flex items-center gap-1.5 rounded-full border border-white/[0.12] bg-white text-black px-4 py-1.5 text-xs font-medium hover:bg-neutral-200 transition cursor-pointer"
            >
              <Download className="h-3.5 w-3.5" />
              <span>Export evidence</span>
            </button>
          </div>
        </div>

        <p className="text-xs leading-relaxed text-[#a1a1a1] bg-[#121212] p-3.5 rounded-md border border-white/[0.06]">{view.detail}</p>

        {view.notes.length > 0 && (
          <ul className="space-y-1">
            {view.notes.map((n) => (
              <li key={n} className="rounded-md border border-amber-500/20 bg-amber-500/[0.06] px-3 py-1.5 text-[11px] text-amber-300/90">
                {n}
              </li>
            ))}
          </ul>
        )}

        {/* Three separate answers: audio, identity, server action. */}
        <div className="grid gap-2.5 md:grid-cols-3">
          <Panel label="Acoustic evidence" title={view.acoustic.title} tone={view.acoustic.simulated ? "caution" : undefined}>
            {view.acoustic.scoreText && (
              <div className="font-mono text-sm text-white">
                score {view.acoustic.scoreText}
              </div>
            )}
            <p>{view.acoustic.detail}</p>
          </Panel>

          <Panel label="Identity (selected target)" title={view.identity.title} tone={view.identity.simulated ? "caution" : undefined}>
            {view.identity.similarityText && (
              <div className="font-mono text-sm text-white">similarity {view.identity.similarityText}</div>
            )}
            {view.identity.targetText && <p>{view.identity.targetText}</p>}
            <p>{view.identity.detail}</p>
          </Panel>

          <Panel label="Server policy" title={view.policy.title} tone={view.tone === "danger" ? "danger" : view.tone === "caution" ? "caution" : undefined}>
            <p>{view.policy.detail}</p>
            {view.policy.windowAction && view.policy.windowAction !== view.policy.action && (
              <p>This window alone: {view.policy.windowAction}.</p>
            )}
            {view.policy.overrideText && <p className="text-rose-300">{view.policy.overrideText}</p>}
            {view.policy.latchText && <p className="text-rose-300">{view.policy.latchText}</p>}
            {view.policy.reasonTexts.map((r) => (
              <p key={r}>{r}</p>
            ))}
          </Panel>
        </div>

        {diagnostics.length > 0 && (
          <div className="rounded-md border border-white/[0.06] bg-[#121212] p-3">
            <span className="font-mono text-[10px] uppercase tracking-wider text-[#888888] block mb-1.5">
              Legacy diagnostics (not acoustic evidence, no labels)
            </span>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-x-6 gap-y-1 font-mono text-[11px]">
              {diagnostics.map((d) => (
                <div key={d.label} className="flex justify-between gap-3 border-b border-white/[0.04] pb-1">
                  <span className="text-[#888888]">{d.label}</span>
                  <span className="text-white">{d.value}</span>
                </div>
              ))}
            </div>
          </div>
        )}
          {/* Enrolled-voice identity check — the trained ml/ model.
              Reported separately from the risk tier on purpose: it answers
              "is this the enrolled speaker?", never "is this a clone?". */}
          {report.target_speaker && (
            <div className="mt-3 rounded-md border border-white/[0.06] bg-[#121212] p-3">
              <div className="flex items-center justify-between gap-3">
                <div className="flex items-center gap-2">
                  {report.target_speaker.available ? (
                    report.target_speaker.is_target ? (
                      <ShieldCheck className="h-4 w-4 text-emerald-400 shrink-0" />
                    ) : (
                      <UserX className="h-4 w-4 text-rose-400 shrink-0" />
                    )
                  ) : (
                    <Cpu className="h-4 w-4 text-[#888888] shrink-0" />
                  )}
                  <div>
                    <span className="text-[#a1a1a1]">Enrolled-voice identity check: </span>
                    <span
                      className={`font-mono font-medium ${
                        !report.target_speaker.available
                          ? "text-[#888888]"
                          : report.target_speaker.is_target
                          ? "text-emerald-400"
                          : "text-rose-400"
                      }`}
                    >
                      {report.target_speaker.available
                        ? report.target_speaker.is_target
                          ? "IDENTITY MATCH — not a clone check"
                          : "NO MATCH — not the enrolled voice"
                        : "UNAVAILABLE"}
                    </span>
                  </div>
                </div>

                {report.target_speaker.available && report.target_speaker.prob_target !== null && report.target_speaker.prob_target !== undefined && (
                  <div className="font-mono text-[10.5px] text-[#888888]">
                    P(target)=<span className="text-[#a1a1a1]">{(report.target_speaker.prob_target * 100).toFixed(1)}%</span>
                    {" · "}LLR=<span className="text-[#a1a1a1]">{report.target_speaker.llr?.toFixed(3)}</span>
                  </div>
                )}
              </div>

              <p className="mt-1.5 text-[10.5px] leading-relaxed text-[#666666]">
                {report.target_speaker.available
                  ? "Answers \"is this the enrolled person's voice?\" — NOT \"is this a clone of them?\". The model was trained on one speaker with zero cloned audio, so a good synthetic clone of the enrolled voice would also score IDENTITY MATCH. Clone detection is the separate CM layer; train it on a real spoof corpus (ml/dataset.py::ASVspoofDataset) before relying on it."
                  : (report.target_speaker.reason || "Trained identity model not loaded.")}
              </p>
            </div>
          )}

          {/* Live transcript + scam-keyword flags — the parallel ASR/keyword
              context signal (vanirakshak/semantic/). Advisory: it nudges the
              acoustic risk fusion by a small additive term, but the acoustic
              pipeline stays the sole source of `verdict` above. */}
          {report.semantic && (
            <div className="mt-3 rounded-md border border-white/[0.06] bg-[#121212] p-3">
              <div className="flex items-center gap-2">
                <MessageSquareWarning
                  className={`h-4 w-4 shrink-0 ${
                    report.semantic.available && (report.semantic.categories_hit?.length ?? 0) > 0
                      ? "text-amber-400"
                      : "text-[#888888]"
                  }`}
                />
                <span className="text-[#a1a1a1]">Live transcript &amp; claim check: </span>
                <span
                  className={`font-mono font-medium ${
                    !report.semantic.available
                      ? "text-[#888888]"
                      : (report.semantic.claim_findings?.length ?? 0) > 0
                      ? "text-rose-400"
                      : (report.semantic.categories_hit?.length ?? 0) > 0
                      ? "text-amber-400"
                      : "text-[#a1a1a1]"
                  }`}
                >
                  {!report.semantic.available
                    ? "UNAVAILABLE"
                    : (report.semantic.claim_findings?.length ?? 0) > 0
                    ? `${report.semantic.claim_findings!.length} false claim${report.semantic.claim_findings!.length === 1 ? "" : "s"} verified`
                    : (report.semantic.categories_hit?.length ?? 0) > 0
                    ? `${report.semantic.categories_hit!.length} scam-pattern categor${report.semantic.categories_hit!.length === 1 ? "y" : "ies"} flagged`
                    : "no scam vocabulary detected"}
                </span>
              </div>

              {report.semantic.available ? (
                <>
                  {(report.semantic.hinglish_text || report.semantic.transcript) && (
                    <p className="mt-1.5 text-[11px] leading-relaxed text-[#a1a1a1] bg-[#171717] p-2 rounded border border-white/[0.05] font-mono">
                      &ldquo;{report.semantic.hinglish_text || report.semantic.transcript}&rdquo;
                    </p>
                  )}
                  {(report.semantic.matches?.length ?? 0) > 0 && (
                    <div className="mt-1.5 flex flex-wrap gap-1.5">
                      {report.semantic.matches!.map((m, i) => (
                        <span
                          key={`${m.category}-${m.term}-${i}`}
                          className="rounded-full border border-amber-500/25 bg-amber-500/10 px-2 py-0.5 text-[10px] font-mono text-amber-400"
                          title={m.category.replace(/_/g, " ")}
                        >
                          {m.term}
                        </span>
                      ))}
                    </div>
                  )}

                  {/* Verified policy contradictions. Ranked above the keyword
                      chips on purpose: a chip means "this word occurred", a
                      finding means "the caller demanded something that
                      contradicts a published rule", and names the rule. */}
                  {(report.semantic.claim_findings?.length ?? 0) > 0 && (
                    <div className="mt-2.5 space-y-1.5">
                      <div className="flex items-center gap-1.5">
                        <ShieldAlert className="h-3.5 w-3.5 text-rose-400 shrink-0" />
                        <span className="font-mono text-[10px] uppercase tracking-wider text-rose-400">
                          Verified false claims ({report.semantic.claim_findings!.length})
                        </span>
                      </div>
                      {report.semantic.claim_findings!.map((f) => (
                        <div
                          key={f.rule_id}
                          className="rounded-md border border-rose-500/25 bg-rose-500/[0.07] p-2.5"
                        >
                          <div className="text-[11px] font-medium text-rose-300">{f.claim}</div>
                          <p className="mt-1 text-[10.5px] leading-relaxed text-[#a1a1a1]">{f.finding}</p>
                          <div className="mt-1 font-mono text-[9.5px] text-[#666666]">
                            Source: {f.authority}
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </>
              ) : (
                <p className="mt-1.5 text-[10.5px] leading-relaxed text-[#666666]">
                  {report.semantic.reason || "ASR/keyword signal not loaded."}
                </p>
              )}
              <p className="mt-1.5 text-[10.5px] leading-relaxed text-[#666666]">
                Context signal only — feeds a small term into the risk fusion, never the primary evidence.
                Claim checks verify demands against published policy (e.g. no bank ever asks for an OTP);
                they cannot verify case-specific facts like a balance or branch name.
              </p>
            </div>
          )}

        <div className="rounded-md border border-white/[0.06] bg-[#121212] p-3 flex flex-col sm:flex-row items-center justify-between gap-3 text-xs">
          <div className="flex items-center gap-2">
            {view.canAuthorizeTransaction ? (
              <Unlock className="h-4 w-4 text-emerald-400 shrink-0" />
            ) : (
              <Lock className="h-4 w-4 text-[#a1a1a1] shrink-0" />
            )}
            <div>
              <span className="text-[#a1a1a1]">Gateway: </span>
              <span className={`font-mono font-medium ${view.canAuthorizeTransaction ? "text-emerald-400" : view.action === "BLOCK" ? "text-rose-400" : "text-[#d4d4d4]"}`}>
                {gatewayText(view)}
              </span>
            </div>
          </div>
          <div className="text-[10.5px] font-mono text-[#888888]">
            Server receipt: <span className="text-[#a1a1a1]">{view.receiptHash ? `${view.receiptHash.slice(0, 16)}...` : "none"}</span>
          </div>
        </div>
      </div>
    </div>
  );
}