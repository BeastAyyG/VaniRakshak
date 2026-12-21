"use client";

import React from "react";
import { Play, CheckCircle2, FileAudio } from "lucide-react";

/**
 * Provenance of a demo clip: how the file was built. This is NOT a verdict.
 * What the server says about a clip is shown only after it is analysed, from
 * the shared verdict mapper, so no authentic/clone/splice label lives here.
 */
export interface BenchmarkItem {
  id: string;
  title: string;
  subtitle: string;
  fileName: string;
  audioUrl: string;
  badge: string;
  /** How the clip was constructed (data provenance only). */
  provenance: string;
  description: string;
  keyDetails: string[];
  /** Shown verbatim in the UI; anything a reader could otherwise over-read. */
  caveat?: string;
}

export const BENCHMARKS: BenchmarkItem[] = [
  {
    id: "demo_01",
    title: "Held-out target speech.",
    subtitle: "Reference target speaker",
    fileName: "demo_01_genuine.wav",
    audioUrl: "/demo/demo_01_genuine.wav",
    badge: "CLIP 1",
    provenance: "Recorded speech from the enrolled target, held out of enrolment.",
    description:
      "Speech from the enrolled target speaker, held out of anchor enrolment so the embedding has not seen these clips.",
    keyDetails: ["Held out of enrolment (3 clips)", "Result comes from the server when analysed"],
  },
  {
    id: "demo_02",
    title: "Distorted copy of target.",
    subtitle: "Signal distortion, not a synthetic voice",
    fileName: "demo_02_degraded_copy.wav",
    audioUrl: "/demo/demo_02_degraded_copy.wav",
    badge: "CLIP 2",
    provenance: "Target speech with tanh saturation and a 6% resample.",
    description: "The same target speech put through tanh saturation and a 6% resample. A distortion test, not an identity attack.",
    keyDetails: ["tanh saturation + 6% resample", "Result comes from the server when analysed"],
    caveat:
      "Not a neural voice clone. This file does not test clone detection, and a placeholder detector may report SIMULATED acoustic evidence.",
  },
  {
    id: "demo_03",
    title: "Partial speaker swap.",
    subtitle: "Target / non-target composite",
    fileName: "demo_03_partial_splice.wav",
    audioUrl: "/demo/demo_03_partial_splice.wav",
    badge: "CLIP 3",
    provenance: "Target speech with a different speaker inserted from 4.0 s to 8.0 s.",
    description:
      "Target speech with a different speaker inserted at 4.0 s; the target returns at 8.0 s. Per-window speaker similarity is shown as a diagnostic.",
    keyDetails: ["Construction points at 4.0 s and 8.0 s", "Result comes from the server when analysed"],
  },
  {
    id: "demo_04",
    title: "Different speaker.",
    subtitle: "Unenrolled voice",
    fileName: "demo_04_impostor.wav",
    audioUrl: "/demo/demo_04_impostor.wav",
    badge: "CLIP 4",
    provenance: "Speech from a speaker who is not enrolled.",
    description: "A different, unenrolled speaker. Expect an identity mismatch, which is an identity result and not a synthetic-voice finding.",
    keyDetails: ["Unenrolled speaker", "Result comes from the server when analysed"],
    caveat:
      "Speaker similarity depends on the server's speaker backend. If it is a stub, the result is labelled SIMULATED.",
  },
];

interface DemoQuickSelectorProps {
  selectedId: string | null;
  onSelect: (item: BenchmarkItem) => void;
  isAnalyzing: boolean;
}

export default function DemoQuickSelector({ selectedId, onSelect, isAnalyzing }: DemoQuickSelectorProps) {
  return (
    <div className="rounded-xl border border-white/[0.08] bg-[#0c0c0c] p-6 shadow-sm">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 mb-5 border-b border-white/[0.06] pb-4">
        <div>
          <span className="font-mono text-xs uppercase tracking-wider text-[#a1a1a1]">DEMO CLIPS</span>
          <h3 className="mt-1 text-lg font-semibold tracking-[-0.6px] text-white">Pre-configured evaluation files.</h3>
          <p className="mt-0.5 text-xs text-[#888888]">
            Each clip is described by how it was built. What the server concludes is shown after analysis, with acoustic, identity and policy kept separate.
          </p>
        </div>
        <span className="self-start sm:self-auto rounded-full border border-white/[0.08] bg-[#171717] px-3 py-1 font-mono text-[11px] text-[#a1a1a1]">
          16 kHz mono
        </span>
      </div>

      <div className="grid gap-3.5 sm:grid-cols-2 lg:grid-cols-4">
        {BENCHMARKS.map((item) => {
          const isSelected = selectedId === item.id;
          return (
            <div
              key={item.id}
              onClick={() => !isAnalyzing && onSelect(item)}
              className={`relative flex flex-col justify-between rounded-lg border p-4 transition-all duration-150 cursor-pointer bg-[#121212] ${
                isSelected ? "border-white/60 ring-1 ring-white/20" : "border-white/[0.08] hover:border-white/30"
              }`}
            >
              <div>
                <div className="flex items-center justify-between gap-2 mb-2.5">
                  <span className="rounded-full border border-white/[0.12] bg-white/[0.04] px-2 py-0.5 font-mono text-[9.5px] font-medium tracking-wider uppercase text-[#d4d4d4]">
                    {item.badge}
                  </span>
                  {isSelected && (
                    <span className="flex items-center gap-1 font-mono text-[10px] text-white">
                      <CheckCircle2 className="h-3 w-3 text-white" /> Active
                    </span>
                  )}
                </div>

                <div className="flex items-center gap-2 mb-2">
                  <div className="p-1 rounded bg-black/40 border border-white/[0.06]">
                    <FileAudio className="h-4 w-4 text-[#a1a1a1] shrink-0" />
                  </div>
                  <div>
                    <h4 className="font-semibold text-sm tracking-[-0.3px] text-white">{item.title}</h4>
                    <p className="font-mono text-[11px] text-[#888888]">{item.subtitle}</p>
                  </div>
                </div>

                <p className="text-xs leading-relaxed text-[#a1a1a1] mt-2.5">{item.description}</p>
                <p className="mt-2 font-mono text-[10.5px] text-[#888888]">Built as: {item.provenance}</p>

                {item.caveat && (
                  <p className="mt-2 rounded-md border border-amber-500/20 bg-amber-500/[0.06] px-2 py-1.5 text-[10.5px] leading-relaxed text-amber-300/90">
                    {item.caveat}
                  </p>
                )}

                <div className="mt-3 space-y-1 border-t border-white/[0.06] pt-2.5 font-mono text-[10.5px] text-[#888888]">
                  {item.keyDetails.map((detail, idx) => (
                    <div key={idx} className="flex items-center gap-1.5">
                      <span className="h-1 w-1 rounded-full bg-[#555]" />
                      <span>{detail}</span>
                    </div>
                  ))}
                </div>
              </div>

              <div className="mt-4 pt-1">
                <button
                  type="button"
                  disabled={isAnalyzing}
                  className={`w-full flex items-center justify-center gap-1.5 rounded-full py-1.5 px-3 text-xs font-medium transition shadow-sm ${
                    isSelected ? "bg-white text-black font-semibold" : "bg-white text-black hover:bg-neutral-200"
                  } disabled:opacity-40 cursor-pointer`}
                >
                  <Play className="h-3 w-3 fill-current" />
                  <span>{isSelected ? "Re-evaluate" : "Run evaluation"}</span>
                </button>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
