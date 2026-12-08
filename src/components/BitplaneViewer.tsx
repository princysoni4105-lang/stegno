import React, { useState } from "react";
import { BitplaneMetric } from "../types/stego";
import { Layers, AlertTriangle, Info, ZoomIn, Eye } from "lucide-react";

interface Props {
  planes: BitplaneMetric[];
  suspiciousPatterns: string[];
}

export const BitplaneViewer: React.FC<Props> = ({ planes, suspiciousPatterns }) => {
  const [selectedChannel, setSelectedChannel] = useState<"all" | "red" | "green" | "blue">("all");
  const [activeModalPlane, setActiveModalPlane] = useState<BitplaneMetric | null>(null);

  const filteredPlanes = planes.filter((p) => {
    if (selectedChannel === "all") return true;
    return p.channel === selectedChannel;
  });

  return (
    <div className="bg-slate-900 border border-slate-800 rounded-xl p-6 shadow-xl">
      <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 pb-4 border-b border-slate-800">
        <div className="flex items-center gap-3">
          <div className="p-2 bg-cyan-500/10 text-cyan-400 rounded-lg">
            <Layers className="w-6 h-6" />
          </div>
          <div>
            <h3 className="text-lg font-bold text-white flex items-center gap-2">
              Bit-Plane Decomposition Analysis
              <span className="text-xs px-2 py-0.5 rounded-full bg-slate-800 text-slate-300 font-mono">
                {planes.length} Planes (8 per RGB Channel)
              </span>
            </h3>
            <p className="text-xs text-slate-400">
              Visualizes spatial binary bitplanes from Bit 0 (LSB) to Bit 7 (MSB)
            </p>
          </div>
        </div>

        {/* Channel Filter */}
        <div className="flex items-center gap-1 bg-slate-950 p-1 rounded-lg border border-slate-800 text-xs">
          {(["all", "red", "green", "blue"] as const).map((ch) => (
            <button
              key={ch}
              onClick={() => setSelectedChannel(ch)}
              className={`px-3 py-1.5 rounded-md font-medium capitalize transition-all ${
                selectedChannel === ch
                  ? "bg-cyan-500 text-slate-950 shadow-sm"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              {ch}
            </button>
          ))}
        </div>
      </div>

      {/* Forensic Notice */}
      <div className="mt-4 p-3.5 bg-amber-500/10 border border-amber-500/20 rounded-lg flex items-start gap-3">
        <Info className="w-5 h-5 text-amber-400 shrink-0 mt-0.5" />
        <div className="text-xs text-amber-200/90 leading-relaxed">
          <span className="font-semibold text-amber-300">Scientific Forensic Rule: </span>
          Bit-plane slicing isolates each binary significance plane. Natural photos show structural contours in higher
          bits (Bits 3-7) and sensor noise in Bit 0.{" "}
          <strong>Unusual visual patterns or noisy bit planes alone DO NOT prove steganography</strong>, as high ISO noise
          and JPEG compression also alter bit planes.
        </div>
      </div>

      {/* Suspicious Patterns Alert if any */}
      {suspiciousPatterns.length > 0 && (
        <div className="mt-3 p-3 bg-rose-500/10 border border-rose-500/20 rounded-lg flex items-start gap-3">
          <AlertTriangle className="w-5 h-5 text-rose-400 shrink-0 mt-0.5" />
          <div>
            <span className="text-xs font-semibold text-rose-300">Detected Pattern Irregularities:</span>
            <ul className="text-xs text-rose-200/80 list-disc list-inside mt-1 space-y-0.5">
              {suspiciousPatterns.map((pat, idx) => (
                <li key={idx}>{pat}</li>
              ))}
            </ul>
          </div>
        </div>
      )}

      {/* Bitplane Grid */}
      <div className="mt-6 grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-8 gap-3">
        {filteredPlanes.map((plane) => (
          <div
            key={`${plane.channel}_bit_${plane.bit}`}
            className={`group relative bg-slate-950 border rounded-lg overflow-hidden transition-all hover:border-cyan-500/60 ${
              plane.isNoisy ? "border-amber-500/40" : "border-slate-800"
            }`}
          >
            <div className="p-2 border-b border-slate-800/80 flex items-center justify-between text-[11px]">
              <span
                className={`font-bold uppercase ${
                  plane.channel === "red"
                    ? "text-rose-400"
                    : plane.channel === "green"
                    ? "text-emerald-400"
                    : "text-blue-400"
                }`}
              >
                {plane.channel[0]} · {plane.planeName}
              </span>
              <span
                className={`font-mono px-1 py-0.2 rounded text-[10px] ${
                  plane.bit === 0 ? "bg-cyan-500/20 text-cyan-300" : "text-slate-400"
                }`}
              >
                B{plane.bit}
              </span>
            </div>

            <div
              className="relative aspect-square cursor-pointer overflow-hidden bg-black flex items-center justify-center"
              onClick={() => setActiveModalPlane(plane)}
            >
              <img
                src={plane.dataUrl}
                alt={`${plane.channel} Bit ${plane.bit}`}
                className="w-full h-full object-contain pixelated"
                style={{ imageRendering: "pixelated" }}
              />
              <div className="absolute inset-0 bg-slate-950/60 opacity-0 group-hover:opacity-100 flex items-center justify-center transition-opacity">
                <ZoomIn className="w-5 h-5 text-cyan-400" />
              </div>
            </div>

            <div className="p-2 text-[10px] bg-slate-900/60 space-y-0.5">
              <div className="flex justify-between text-slate-400">
                <span>1s Ratio:</span>
                <span className="font-mono text-slate-200">{(plane.oneRatio * 100).toFixed(1)}%</span>
              </div>
              <div className="flex justify-between text-slate-400">
                <span>Noise Idx:</span>
                <span className={`font-mono ${plane.isNoisy ? "text-amber-400 font-bold" : "text-slate-200"}`}>
                  {plane.noiseScore.toFixed(2)}
                </span>
              </div>
            </div>
          </div>
        ))}
      </div>

      {/* Plane Inspection Modal */}
      {activeModalPlane && (
        <div
          className="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-center justify-center p-4"
          onClick={() => setActiveModalPlane(null)}
        >
          <div
            className="bg-slate-900 border border-slate-700 rounded-2xl max-w-xl w-full p-6 shadow-2xl relative"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between pb-4 border-b border-slate-800">
              <h4 className="text-base font-bold text-white capitalize flex items-center gap-2">
                <Eye className="w-5 h-5 text-cyan-400" />
                {activeModalPlane.channel} Channel — {activeModalPlane.planeName} Slicing
              </h4>
              <button
                onClick={() => setActiveModalPlane(null)}
                className="text-slate-400 hover:text-white p-1 rounded-lg"
              >
                ✕
              </button>
            </div>

            <div className="mt-4 bg-black rounded-lg p-2 border border-slate-800 flex items-center justify-center max-h-[360px]">
              <img
                src={activeModalPlane.dataUrl}
                alt="Modal bitplane preview"
                className="max-h-[340px] w-auto object-contain pixelated"
                style={{ imageRendering: "pixelated" }}
              />
            </div>

            <div className="mt-4 grid grid-cols-2 gap-3 text-xs bg-slate-950 p-3.5 rounded-lg border border-slate-800">
              <div>
                <span className="text-slate-400 block">Bit Index:</span>
                <span className="font-mono font-semibold text-white">
                  Bit {activeModalPlane.bit} ({activeModalPlane.bit === 0 ? "LSB" : activeModalPlane.bit === 7 ? "MSB" : "Intermediate"})
                </span>
              </div>
              <div>
                <span className="text-slate-400 block">Random Noise Density:</span>
                <span className={`font-mono font-semibold ${activeModalPlane.isNoisy ? "text-amber-400" : "text-emerald-400"}`}>
                  {activeModalPlane.noiseScore.toFixed(4)}
                </span>
              </div>
              <div>
                <span className="text-slate-400 block">Horizontal Transition Rate:</span>
                <span className="font-mono text-slate-200">
                  {activeModalPlane.transitionDensity.toFixed(4)}
                </span>
              </div>
              <div>
                <span className="text-slate-400 block">Interpretation:</span>
                <span className="text-slate-300">{activeModalPlane.interpretation}</span>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
