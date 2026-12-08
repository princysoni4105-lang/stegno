import React, { useState, useMemo, useEffect, useRef } from "react";
import {
  AperiSolveReport,
  AperiSolveAnalyzerResult,
  CarvedFileArtifact,
  ZstegItem,
} from "../types/stego";
import {
  Shield,
  Layers,
  FileText,
  Binary,
  Download,
  Copy,
  Check,
  Search,
  Key,
  FolderArchive,
  Terminal,
  AlertTriangle,
  CheckCircle,
  XCircle,
  Eye,
  RefreshCw,
  Sliders,
  ExternalLink,
  Sparkles,
  Zap,
  Code,
  Tag,
  ChevronDown,
  ChevronUp,
  Image as ImageIcon,
  Unlock,
  Wrench,
  Maximize2,
} from "lucide-react";

interface Props {
  report: AperiSolveReport | null;
  onReRunPassphrase: (passphrase: string) => void;
  isRunning?: boolean;
  currentImageData?: ImageData | null;
  onApplyRepairedImage?: (dataUrl: string) => void;
  onPromotePayload?: (text: string) => void;
}

export const AperiSolveStudio: React.FC<Props> = ({
  report,
  onReRunPassphrase,
  isRunning = false,
  currentImageData,
  onApplyRepairedImage,
  onPromotePayload,
}) => {
  const [activeFilter, setActiveFilter] = useState<
    "all" | "found" | "carving" | "lsb" | "metadata" | "password" | "visual"
  >("all");
  const [searchQuery, setSearchQuery] = useState("");
  const [passphraseInput, setPassphraseInput] = useState("");
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [expandedAnalyzer, setExpandedAnalyzer] = useState<string | null>(null);

  // Visual Bit-Plane Generation State (AperiSolve's iconic feature)
  const [selectedVisualPlane, setSelectedVisualPlane] = useState<string>("r0");
  const [visualDataUrl, setVisualDataUrl] = useState<string | null>(null);
  const [isInverted, setIsInverted] = useState<boolean>(false);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const handleCopy = (text: string, id: string) => {
    navigator.clipboard.writeText(text);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 2000);
  };

  // Generate visual bit plane on selection change
  useEffect(() => {
    if (!currentImageData) return;
    const { width, height, data } = currentImageData;

    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const outData = ctx.createImageData(width, height);

    // Determine channel & bit index from selectedVisualPlane
    // e.g. "r0" .. "r7", "g0".."g7", "b0".."b7", "a0", "rgb0"
    let targetChannel = 0;
    let bitIndex = 0;
    let isCombinedRgb = false;

    if (selectedVisualPlane.startsWith("r")) {
      targetChannel = 0;
      bitIndex = parseInt(selectedVisualPlane.slice(1), 10) || 0;
    } else if (selectedVisualPlane.startsWith("g")) {
      targetChannel = 1;
      bitIndex = parseInt(selectedVisualPlane.slice(1), 10) || 0;
    } else if (selectedVisualPlane.startsWith("b")) {
      targetChannel = 2;
      bitIndex = parseInt(selectedVisualPlane.slice(1), 10) || 0;
    } else if (selectedVisualPlane.startsWith("a")) {
      targetChannel = 3;
      bitIndex = parseInt(selectedVisualPlane.slice(1), 10) || 0;
    } else if (selectedVisualPlane === "rgb0") {
      isCombinedRgb = true;
      bitIndex = 0;
    }

    for (let i = 0; i < data.length; i += 4) {
      if (isCombinedRgb) {
        let bitR = (data[i] >> 0) & 1;
        let bitG = (data[i + 1] >> 0) & 1;
        let bitB = (data[i + 2] >> 0) & 1;
        if (isInverted) {
          bitR ^= 1;
          bitG ^= 1;
          bitB ^= 1;
        }
        outData.data[i] = bitR * 255;
        outData.data[i + 1] = bitG * 255;
        outData.data[i + 2] = bitB * 255;
        outData.data[i + 3] = 255;
      } else {
        let bit = (data[i + targetChannel] >> bitIndex) & 1;
        if (isInverted) bit ^= 1;
        const val = bit * 255;
        outData.data[i] = val;
        outData.data[i + 1] = val;
        outData.data[i + 2] = val;
        outData.data[i + 3] = 255;
      }
    }

    ctx.putImageData(outData, 0, 0);
    setVisualDataUrl(canvas.toDataURL("image/png"));
  }, [currentImageData, selectedVisualPlane, isInverted]);

  const filteredAnalyzers = useMemo(() => {
    if (!report) return [];
    return report.analyzers.filter((a) => {
      if (activeFilter === "found" && a.status !== "FOUND") return false;
      if (activeFilter === "carving" && a.category !== "Carving") return false;
      if (activeFilter === "lsb" && a.category !== "LSB") return false;
      if (activeFilter === "metadata" && a.category !== "Metadata" && a.category !== "Integrity") return false;
      if (activeFilter === "password" && a.category !== "Password") return false;

      if (searchQuery.trim()) {
        const q = searchQuery.toLowerCase();
        return (
          a.name.toLowerCase().includes(q) ||
          a.toolEquivalent.toLowerCase().includes(q) ||
          a.summary.toLowerCase().includes(q) ||
          a.outputDetails.toLowerCase().includes(q)
        );
      }
      return true;
    });
  }, [report, activeFilter, searchQuery]);

  const foundCount = useMemo(() => {
    return report?.analyzers.filter((a) => a.status === "FOUND").length || 0;
  }, [report]);

  const embeddedCarvedCount = useMemo(() => {
    return report?.carvedFiles.filter((f) => !f.isPrimaryFile).length || 0;
  }, [report]);

  const bestPayload = report?.bestRecoveredPayload;

  return (
    <div className="space-y-6">
      {/* AperiSolve Header Banner */}
      <div className="bg-gradient-to-r from-slate-900 via-indigo-950 to-slate-900 border border-indigo-500/30 rounded-2xl p-6 shadow-2xl relative overflow-hidden">
        <div className="absolute right-0 top-0 bottom-0 w-96 bg-[radial-gradient(ellipse_at_top_right,_var(--tw-gradient-stops))] from-indigo-500/10 via-cyan-500/5 to-transparent pointer-events-none" />

        <div className="flex flex-col lg:flex-row items-start lg:items-center justify-between gap-6 relative z-10">
          <div className="space-y-2 max-w-2xl">
            <div className="flex items-center gap-2">
              <span className="px-2.5 py-0.5 rounded-full text-[10px] font-bold tracking-wider font-mono bg-indigo-500/20 text-indigo-300 border border-indigo-500/30 uppercase flex items-center gap-1">
                <Sparkles className="w-3 h-3 text-cyan-400" />
                Image Forensic
              </span>
              <span className="text-[10px] text-slate-400 font-mono">
                zsteg · binwalk · exiftool · pngcheck · pcrt · steghide · strings
              </span>
            </div>
            <h2 className="text-2xl font-black text-white tracking-tight flex items-center gap-2.5">
              Automated Forensic Steganalysis Engine
            </h2>
            <p className="text-xs text-slate-300 leading-relaxed">
              Complete implementation of the <strong>AperiSolve</strong> methodology: 16 parallel forensic analyzers,
              zlib stream decompression, 40+ zsteg channel matrices, embedded archive carving, Base64/Hex auto-decoders,
              and PCRT PNG height uncropping.
            </p>
          </div>

          {/* Quick Metrics Badges */}
          <div className="flex items-center gap-3">
            <div className="p-3 bg-slate-950/80 rounded-xl border border-slate-800 text-center min-w-[95px]">
              <span className="text-[10px] text-slate-400 block font-medium">Analyzers</span>
              <span className="text-lg font-black text-white font-mono">16</span>
            </div>
            <div className="p-3 bg-slate-950/80 rounded-xl border border-slate-800 text-center min-w-[95px]">
              <span className="text-[10px] text-slate-400 block font-medium">Data Found</span>
              <span className="text-lg font-black text-emerald-400 font-mono">{foundCount}</span>
            </div>
            <div className="p-3 bg-slate-950/80 rounded-xl border border-slate-800 text-center min-w-[95px]">
              <span className="text-[10px] text-slate-400 block font-medium">Carved Files</span>
              <span className="text-lg font-black text-cyan-400 font-mono">{embeddedCarvedCount}</span>
            </div>
          </div>
        </div>

        {/* Passphrase Testing Bar (Steghide / OpenStego) */}
        <div className="mt-6 pt-5 border-t border-slate-800/80 flex flex-col sm:flex-row items-stretch sm:items-center gap-3">
          <div className="flex items-center gap-2 text-xs text-slate-300 font-medium shrink-0">
            <Key className="w-4 h-4 text-cyan-400" />
            <span>Passphrase (Steghide / Keys):</span>
          </div>
          <div className="flex-1 flex gap-2">
            <input
              type="text"
              value={passphraseInput}
              onChange={(e) => setPassphraseInput(e.target.value)}
              placeholder="Enter custom passphrase or test wordlist..."
              className="flex-1 bg-slate-950 border border-slate-800 rounded-lg px-3 py-1.5 text-xs font-mono text-cyan-300 placeholder-slate-500 focus:outline-none focus:border-cyan-500"
            />
            <button
              onClick={() => onReRunPassphrase(passphraseInput)}
              disabled={isRunning}
              className="px-4 py-1.5 bg-indigo-500 hover:bg-indigo-400 text-slate-950 font-bold text-xs rounded-lg transition flex items-center gap-1.5 shrink-0 shadow"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${isRunning ? "animate-spin" : ""}`} />
              Test Passphrase
            </button>
          </div>
        </div>

        {/* Quick Dictionary Suggestions */}
        <div className="mt-2.5 flex items-center gap-1.5 flex-wrap text-[10px]">
          <span className="text-slate-500 font-mono">Quick dictionary:</span>
          {["", "password", "admin", "123456", "secret", "stego", "flag", "root", "hidden"].map((word) => (
            <button
              key={word || "empty"}
              onClick={() => {
                setPassphraseInput(word);
                onReRunPassphrase(word);
              }}
              className="px-2 py-0.5 rounded bg-slate-950/80 text-slate-400 hover:text-cyan-300 border border-slate-800 hover:border-cyan-500 font-mono transition"
            >
              {word === "" ? "<blank>" : word}
            </button>
          ))}
        </div>
      </div>

      {/* Hero Card: Best Recovered Payload (if detected) */}
      {bestPayload && (
        <div className="bg-gradient-to-r from-emerald-950/60 via-slate-900 to-emerald-950/60 border-2 border-emerald-500/60 rounded-xl p-5 shadow-2xl space-y-3">
          <div className="flex items-center justify-between pb-2 border-b border-emerald-500/30">
            <div className="flex items-center gap-2">
              <span className="px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300 text-[10px] font-bold font-mono uppercase tracking-wider flex items-center gap-1 border border-emerald-500/40">
                <CheckCircle className="w-3 h-3 text-emerald-400" />
                Hidden Payload Recovered
              </span>
              <span className="text-xs text-slate-300 font-medium">Source: {bestPayload.source}</span>
            </div>
            <span className="text-xs font-mono font-bold text-emerald-400">
              Confidence: {(bestPayload.confidence * 100).toFixed(0)}%
            </span>
          </div>

          <div className="p-3 bg-slate-950 rounded-lg border border-emerald-500/30 font-mono text-sm text-emerald-300 select-all whitespace-pre-wrap break-all shadow-inner">
            {bestPayload.text}
          </div>

          <div className="flex items-center justify-between pt-1 text-xs">
            <div className="flex items-center gap-2">
              {onPromotePayload && (
                <button
                  onClick={() => onPromotePayload(bestPayload.text)}
                  className="px-3 py-1.5 bg-slate-800 hover:bg-slate-700 text-cyan-300 rounded-lg font-semibold transition flex items-center gap-1.5"
                >
                  <Unlock className="w-3.5 h-3.5" />
                  Promote to Primary Verdict
                </button>
              )}
              <button
                onClick={() => handleCopy(bestPayload.text, "best-payload")}
                className="px-3 py-1.5 bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-bold rounded-lg transition flex items-center gap-1.5 shadow"
              >
                {copiedId === "best-payload" ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
                {copiedId === "best-payload" ? "Copied" : "Copy Recovered Message"}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* PCRT Height Tamper Repair Alert (if detected) */}
      {report?.fixedHeightDataUrl && (
        <div className="bg-amber-950/40 border border-amber-500/50 rounded-xl p-5 shadow-xl flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
          <div className="space-y-1">
            <div className="flex items-center gap-2">
              <Wrench className="w-4 h-4 text-amber-400" />
              <strong className="text-sm text-white font-bold">
                PCRT PNG Height Tampering Detected & Repaired!
              </strong>
            </div>
            <p className="text-xs text-amber-200/90 leading-relaxed">
              The IHDR chunk CRC was mismatched due to deliberate image height cropping. The engine has mathematically
              recovered the true uncropped height.
            </p>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            {onApplyRepairedImage && (
              <button
                onClick={() => onApplyRepairedImage(report.fixedHeightDataUrl!)}
                className="px-3.5 py-1.5 bg-amber-500 hover:bg-amber-400 text-slate-950 font-bold text-xs rounded-lg transition shadow"
              >
                Load Uncropped Image
              </button>
            )}
            <a
              href={report.fixedHeightDataUrl}
              download="repaired_pcrt_uncropped.png"
              className="px-3.5 py-1.5 bg-slate-800 hover:bg-slate-700 text-amber-300 font-semibold text-xs rounded-lg transition border border-amber-500/30 flex items-center gap-1.5"
            >
              <Download className="w-3.5 h-3.5" />
              Download PNG
            </a>
          </div>
        </div>
      )}

      {/* Filter Tabs & Search */}
      <div className="flex flex-col sm:flex-row items-stretch sm:items-center justify-between gap-3">
        <div className="flex items-center gap-1 p-1 bg-slate-900 rounded-xl border border-slate-800 text-xs overflow-x-auto">
          {[
            { id: "all", label: "All Analyzers (16)" },
            { id: "found", label: `Data Found (${foundCount})` },
            { id: "carving", label: "Binwalk / Carving" },
            { id: "lsb", label: "zsteg / LSB" },
            { id: "metadata", label: "ExifTool / PNG" },
            { id: "password", label: "Steghide / Keys" },
            { id: "visual", label: "Visual Bitplanes" },
          ].map((tab) => (
            <button
              key={tab.id}
              onClick={() => setActiveFilter(tab.id as any)}
              className={`px-3 py-1.5 rounded-lg font-semibold transition whitespace-nowrap ${
                activeFilter === tab.id ? "bg-cyan-500 text-slate-950 shadow" : "text-slate-400 hover:text-white"
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        <div className="relative min-w-[260px]">
          <Search className="w-3.5 h-3.5 absolute left-3 top-2.5 text-slate-400" />
          <input
            type="text"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Search analyzer output or tools..."
            className="w-full bg-slate-900 border border-slate-800 rounded-lg pl-8 pr-3 py-1.5 text-xs text-cyan-300 placeholder-slate-500 focus:outline-none focus:border-cyan-500 font-mono"
          />
        </div>
      </div>

      {/* AperiSolve Visual Bit-Plane Gallery (Tab or Feature) */}
      {(activeFilter === "all" || activeFilter === "visual") && currentImageData && (
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-xl space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-3 border-b border-slate-800">
            <div className="space-y-1">
              <h3 className="text-sm font-bold text-white flex items-center gap-2">
                <ImageIcon className="w-4 h-4 text-cyan-400" />
                Image Visual Steganalysis (Bit-Plane Decomposition)
              </h3>
              <p className="text-xs text-slate-400">
                Inspect binary decomposition of every bit layer. Visual patterns, text silhouettes, and watermarks
                become starkly visible in lower planes (Bit 0 & Bit 1).
              </p>
            </div>

            <div className="flex items-center gap-2">
              <button
                onClick={() => setIsInverted(!isInverted)}
                className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition border ${
                  isInverted
                    ? "bg-indigo-500/20 text-indigo-300 border-indigo-500/40"
                    : "bg-slate-950 text-slate-400 border-slate-800 hover:text-white"
                }`}
              >
                Invert Bits: {isInverted ? "ON" : "OFF"}
              </button>
              {visualDataUrl && (
                <a
                  href={visualDataUrl}
                  download={`imageforensic_${selectedVisualPlane}_${isInverted ? "inv" : "norm"}.png`}
                  className="px-3 py-1.5 bg-slate-800 hover:bg-slate-700 text-cyan-300 text-xs rounded-lg transition border border-slate-700 flex items-center gap-1.5"
                >
                  <Download className="w-3.5 h-3.5" />
                  Download Plane
                </a>
              )}
            </div>
          </div>

          {/* Plane Selector Tabs */}
          <div className="flex items-center gap-1.5 flex-wrap text-xs font-mono">
            <span className="text-[11px] text-slate-400 font-sans mr-1">Red:</span>
            {["r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7"].map((p) => (
              <button
                key={p}
                onClick={() => setSelectedVisualPlane(p)}
                className={`px-2 py-1 rounded transition text-xs font-bold ${
                  selectedVisualPlane === p
                    ? "bg-rose-500 text-white shadow"
                    : "bg-slate-950 text-rose-300/70 border border-slate-800 hover:border-rose-500/50"
                }`}
              >
                {p.toUpperCase()}
              </button>
            ))}

            <span className="text-[11px] text-slate-400 font-sans ml-3 mr-1">Green:</span>
            {["g0", "g1", "g2", "g3", "g4", "g5", "g6", "g7"].map((p) => (
              <button
                key={p}
                onClick={() => setSelectedVisualPlane(p)}
                className={`px-2 py-1 rounded transition text-xs font-bold ${
                  selectedVisualPlane === p
                    ? "bg-emerald-500 text-slate-950 shadow"
                    : "bg-slate-950 text-emerald-300/70 border border-slate-800 hover:border-emerald-500/50"
                }`}
              >
                {p.toUpperCase()}
              </button>
            ))}

            <span className="text-[11px] text-slate-400 font-sans ml-3 mr-1">Blue:</span>
            {["b0", "b1", "b2", "b3", "b4", "b5", "b6", "b7"].map((p) => (
              <button
                key={p}
                onClick={() => setSelectedVisualPlane(p)}
                className={`px-2 py-1 rounded transition text-xs font-bold ${
                  selectedVisualPlane === p
                    ? "bg-blue-500 text-white shadow"
                    : "bg-slate-950 text-blue-300/70 border border-slate-800 hover:border-blue-500/50"
                }`}
              >
                {p.toUpperCase()}
              </button>
            ))}

            <span className="text-[11px] text-slate-400 font-sans ml-3 mr-1">Combined:</span>
            <button
              onClick={() => setSelectedVisualPlane("rgb0")}
              className={`px-2.5 py-1 rounded transition text-xs font-bold ${
                selectedVisualPlane === "rgb0"
                  ? "bg-cyan-500 text-slate-950 shadow"
                  : "bg-slate-950 text-cyan-300 border border-slate-800 hover:border-cyan-500/50"
              }`}
            >
              RGB LSB (R0+G0+B0)
            </button>
            <button
              onClick={() => setSelectedVisualPlane("a0")}
              className={`px-2.5 py-1 rounded transition text-xs font-bold ${
                selectedVisualPlane === "a0"
                  ? "bg-purple-500 text-white shadow"
                  : "bg-slate-950 text-purple-300 border border-slate-800 hover:border-purple-500/50"
              }`}
            >
              Alpha 0
            </button>
          </div>

          {/* Visual Display */}
          <div className="bg-slate-950 p-4 rounded-xl border border-slate-800 flex flex-col items-center justify-center min-h-[220px]">
            {visualDataUrl ? (
              <img
                src={visualDataUrl}
                alt={`Bit plane ${selectedVisualPlane}`}
                className="max-h-72 object-contain rounded border border-slate-800 shadow-md image-pixelated"
                style={{ imageRendering: "pixelated" }}
              />
            ) : (
              <div className="text-slate-500 text-xs">Generating bit-plane layer...</div>
            )}
            <div className="mt-2 text-[11px] text-slate-400 font-mono">
              Rendering: {selectedVisualPlane.toUpperCase()} {isInverted ? "(Inverted)" : "(Direct)"} · {currentImageData.width}x{currentImageData.height} px
            </div>
          </div>
        </div>
      )}

      {/* Auto-Decoded Cryptographic Tokens (Base64, Hex, Rot13) */}
      {report?.decodedTokens && report.decodedTokens.length > 0 && (
        <div className="bg-slate-900 border border-indigo-500/40 rounded-xl p-5 shadow-xl space-y-3">
          <div className="flex items-center justify-between pb-2 border-b border-slate-800">
            <h3 className="text-sm font-bold text-white flex items-center gap-2">
              <Zap className="w-4 h-4 text-indigo-400" />
              Automated Cryptographic Decoders ({report.decodedTokens.length} Discovered)
            </h3>
            <span className="text-[10px] text-indigo-300 font-mono">Base64 / Hex / Rot13 / Reverse</span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {report.decodedTokens.map((tok, idx) => (
              <div key={idx} className="p-3 bg-slate-950 rounded-lg border border-slate-800 space-y-1.5 text-xs">
                <div className="flex items-center justify-between">
                  <span className="px-1.5 py-0.5 rounded text-[10px] font-bold uppercase bg-indigo-500/20 text-indigo-300 font-mono">
                    {tok.type} Decoded
                  </span>
                  <button
                    onClick={() => handleCopy(tok.decoded, `tok-${idx}`)}
                    className="text-slate-400 hover:text-white text-[11px] flex items-center gap-1 font-mono"
                  >
                    {copiedId === `tok-${idx}` ? (
                      <span className="text-emerald-400 flex items-center gap-1">
                        <Check className="w-3 h-3" /> Copied
                      </span>
                    ) : (
                      <span className="flex items-center gap-1">
                        <Copy className="w-3 h-3" /> Copy
                      </span>
                    )}
                  </button>
                </div>
                <div className="font-mono text-emerald-300 select-all font-semibold break-all">{tok.decoded}</div>
                <div className="text-[10px] text-slate-500 font-mono truncate" title={tok.original}>
                  Raw: {tok.original}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Embedded Files Section (Binwalk & Foremost Carved Artifacts) */}
      {embeddedCarvedCount > 0 && (
        <div className="bg-slate-900 border border-cyan-500/40 rounded-xl p-5 shadow-xl space-y-3">
          <div className="flex items-center justify-between pb-2 border-b border-slate-800">
            <h3 className="text-sm font-bold text-white flex items-center gap-2">
              <FolderArchive className="w-4 h-4 text-cyan-400" />
              Binwalk Carved Embedded Files ({embeddedCarvedCount})
            </h3>
            <span className="text-[10px] text-cyan-400 font-mono">Archive & Binary Extraction</span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {report?.carvedFiles
              .filter((f) => !f.isPrimaryFile)
              .map((file, idx) => (
                <div key={idx} className="p-3.5 bg-slate-950 rounded-lg border border-slate-800 space-y-2 text-xs">
                  <div className="flex items-center justify-between gap-3">
                    <div className="space-y-1 truncate">
                      <div className="flex items-center gap-2">
                        <span className="px-1.5 py-0.5 rounded text-[10px] font-bold bg-cyan-500/20 text-cyan-300 font-mono">
                          {file.format}
                        </span>
                        <strong className="text-white truncate">{file.name}</strong>
                      </div>
                      <div className="text-[11px] text-slate-400 font-mono flex items-center gap-3">
                        <span>Offset: {file.offsetHex}</span>
                        <span>Size: {file.sizeFormatted}</span>
                      </div>
                    </div>

                    {file.downloadBlobUrl && (
                      <a
                        href={file.downloadBlobUrl}
                        download={`carved_file_${file.offset}${
                          file.format.toLowerCase() === "zip"
                            ? ".zip"
                            : file.format.toLowerCase() === "pdf"
                            ? ".pdf"
                            : file.format.toLowerCase() === "png"
                            ? ".png"
                            : ".bin"
                        }`}
                        className="inline-flex items-center gap-1.5 px-3 py-1.5 bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-bold rounded-lg transition text-xs shadow shrink-0"
                      >
                        <Download className="w-3.5 h-3.5" />
                        Download
                      </a>
                    )}
                  </div>

                  {/* ZIP Internal Directory Contents */}
                  {file.internalFiles && file.internalFiles.length > 0 && (
                    <div className="pt-2 border-t border-slate-800/80 space-y-1.5">
                      <span className="text-[10px] text-slate-400 font-mono block">
                        ZIP Archive Contents ({file.internalFiles.length} file(s)):
                      </span>
                      {file.internalFiles.map((inf, iIdx) => (
                        <div
                          key={iIdx}
                          className="p-2 bg-slate-900 rounded border border-slate-800 text-[11px] space-y-1"
                        >
                          <div className="flex items-center justify-between font-mono">
                            <span className="text-cyan-300 font-bold">{inf.name}</span>
                            <span className="text-slate-400">{inf.size} B</span>
                          </div>
                          {inf.content && (
                            <div className="p-1.5 bg-slate-950 rounded font-mono text-[10px] text-emerald-300 select-all break-all flex items-center justify-between gap-2">
                              <span className="truncate">{inf.content}</span>
                              <button
                                onClick={() => handleCopy(inf.content!, `zip-file-${idx}-${iIdx}`)}
                                className="text-slate-400 hover:text-white shrink-0"
                              >
                                {copiedId === `zip-file-${idx}-${iIdx}` ? "Copied" : "Copy"}
                              </button>
                            </div>
                          )}
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              ))}
          </div>
        </div>
      )}

      {/* 16 Parallel Analyzers Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {filteredAnalyzers.map((analyzer) => {
          const isExpanded = expandedAnalyzer === analyzer.id;
          const isFound = analyzer.status === "FOUND";

          return (
            <div
              key={analyzer.id}
              className={`bg-slate-900 border rounded-xl p-5 shadow-lg space-y-3 transition-all ${
                isFound
                  ? "border-emerald-500/40 bg-gradient-to-br from-slate-900 via-emerald-950/10 to-slate-900"
                  : "border-slate-800"
              }`}
            >
              {/* Card Header */}
              <div className="flex items-start justify-between gap-3">
                <div className="space-y-1 flex-1">
                  <div className="flex items-center gap-2">
                    <h4 className="text-sm font-bold text-white flex items-center gap-1.5">{analyzer.name}</h4>
                    <span className="text-[10px] font-mono text-slate-400 bg-slate-950 px-2 py-0.5 rounded border border-slate-800">
                      {analyzer.toolEquivalent}
                    </span>
                  </div>
                  <p className="text-xs text-slate-300 leading-snug">{analyzer.summary}</p>
                </div>

                {/* Status Badge */}
                <span
                  className={`px-2.5 py-1 rounded-full text-[10px] font-bold font-mono tracking-wider shrink-0 flex items-center gap-1 ${
                    isFound
                      ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/30"
                      : "bg-slate-800 text-slate-400"
                  }`}
                >
                  {isFound ? (
                    <>
                      <CheckCircle className="w-3 h-3 text-emerald-400" />
                      FOUND
                    </>
                  ) : (
                    <>
                      <XCircle className="w-3 h-3 text-slate-500" />
                      NO RESULT
                    </>
                  )}
                </span>
              </div>

              {/* Direct Recovered Message in Card (if present) */}
              {analyzer.recoveredMessage && (
                <div className="p-2.5 bg-slate-950 rounded-lg border border-emerald-500/30 font-mono text-xs text-emerald-300 select-all break-all flex items-center justify-between gap-2">
                  <span className="truncate">{analyzer.recoveredMessage}</span>
                  <button
                    onClick={() => handleCopy(analyzer.recoveredMessage!, `card-rec-${analyzer.id}`)}
                    className="text-slate-400 hover:text-white shrink-0 text-[10px] font-sans"
                  >
                    {copiedId === `card-rec-${analyzer.id}` ? "Copied" : "Copy"}
                  </button>
                </div>
              )}

              {/* Collapsible Output Details */}
              <div className="pt-2 border-t border-slate-800/80 flex items-center justify-between text-xs">
                <button
                  onClick={() => setExpandedAnalyzer(isExpanded ? null : analyzer.id)}
                  className="text-cyan-400 hover:text-cyan-300 font-medium flex items-center gap-1 transition"
                >
                  <span>{isExpanded ? "Hide Details" : "View Raw Output"}</span>
                  {isExpanded ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
                </button>

                <button
                  onClick={() => handleCopy(analyzer.outputDetails, analyzer.id)}
                  className="text-slate-400 hover:text-white flex items-center gap-1 transition font-mono text-[11px]"
                >
                  {copiedId === analyzer.id ? (
                    <>
                      <Check className="w-3 h-3 text-emerald-400" />
                      <span className="text-emerald-400">Copied</span>
                    </>
                  ) : (
                    <>
                      <Copy className="w-3 h-3" />
                      <span>Copy Output</span>
                    </>
                  )}
                </button>
              </div>

              {isExpanded && (
                <div className="bg-slate-950 p-3 rounded-lg border border-slate-800 font-mono text-xs text-slate-300 select-all whitespace-pre-wrap break-all max-h-48 overflow-y-auto leading-relaxed shadow-inner">
                  {analyzer.outputDetails || "No raw console output available."}
                </div>
              )}
            </div>
          );
        })}
      </div>

      {/* zsteg Detailed Channel Matrix View */}
      {report?.zstegResults && report.zstegResults.length > 0 && (
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-xl space-y-3">
          <div className="flex items-center justify-between pb-2 border-b border-slate-800">
            <h3 className="text-sm font-bold text-white flex items-center gap-2">
              <Binary className="w-4 h-4 text-cyan-400" />
              zsteg Comprehensive Channel Matrix ({report.zstegResults.length} Permutations + zlib inflate)
            </h3>
            <span className="text-[10px] text-slate-400 font-mono">Row & Column Scanlines</span>
          </div>

          <div className="overflow-x-auto rounded-lg border border-slate-800">
            <table className="w-full text-xs text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-800 bg-slate-950 text-slate-400 font-semibold uppercase tracking-wider">
                  <th className="py-2.5 px-3">Pattern</th>
                  <th className="py-2.5 px-2">Type</th>
                  <th className="py-2.5 px-2">Confidence</th>
                  <th className="py-2.5 px-2">Printable %</th>
                  <th className="py-2.5 px-2">Extracted Text Preview</th>
                  <th className="py-2.5 px-2 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/80 bg-slate-950/60 font-mono">
                {report.zstegResults.map((item, idx) => (
                  <tr key={idx} className="hover:bg-slate-800/40 text-slate-300 transition-colors">
                    <td className="py-2.5 px-3 font-bold text-cyan-300">{item.channelPattern}</td>
                    <td className="py-2 px-2">
                      <span className="px-1.5 py-0.5 rounded text-[10px] bg-slate-800 text-slate-300 uppercase">
                        {item.payloadType}
                      </span>
                    </td>
                    <td className="py-2 px-2">
                      <span
                        className={`px-2 py-0.5 rounded text-[10px] font-bold ${
                          item.confidence >= 0.7
                            ? "bg-emerald-500/20 text-emerald-400 border border-emerald-500/30"
                            : item.confidence >= 0.4
                            ? "bg-amber-500/20 text-amber-400 border border-amber-500/30"
                            : "bg-slate-800 text-slate-400"
                        }`}
                      >
                        {(item.confidence * 100).toFixed(0)}%
                      </span>
                    </td>
                    <td className="py-2 px-2 text-slate-400">{(item.printableRatio * 100).toFixed(1)}%</td>
                    <td className="py-2 px-2 text-slate-200 max-w-sm truncate" title={item.previewText}>
                      {item.detectedFlag ? (
                        <span className="font-bold text-emerald-400 bg-emerald-500/10 px-1 py-0.5 rounded border border-emerald-500/20">
                          {item.detectedFlag}
                        </span>
                      ) : (
                        item.previewText || "<empty>"
                      )}
                    </td>
                    <td className="py-2 px-2 text-right">
                      {item.previewText && (
                        <button
                          onClick={() => handleCopy(item.detectedFlag || item.previewText, `zsteg-${idx}`)}
                          className="px-2 py-1 bg-slate-800 hover:bg-slate-700 text-cyan-400 text-[10px] rounded transition font-sans"
                        >
                          {copiedId === `zsteg-${idx}` ? "Copied" : "Copy"}
                        </button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* ExifTool Metadata & Comments Breakdown */}
      {report?.exifMetadata && Object.keys(report.exifMetadata).length > 0 && (
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-xl space-y-3">
          <div className="flex items-center justify-between pb-2 border-b border-slate-800">
            <h3 className="text-sm font-bold text-white flex items-center gap-2">
              <FileText className="w-4 h-4 text-cyan-400" />
              ExifTool Metadata & Headers ({Object.keys(report.exifMetadata).length} Tags)
            </h3>
            <span className="text-[10px] text-slate-400 font-mono">Structural Tag Inspection</span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-2.5 text-xs font-mono">
            {Object.entries(report.exifMetadata).map(([key, val], idx) => (
              <div key={idx} className="p-2.5 bg-slate-950 rounded-lg border border-slate-800 space-y-0.5">
                <span className="text-[10px] text-slate-500 font-sans block">{key}</span>
                <span className="text-cyan-300 font-semibold truncate block select-all" title={val}>
                  {val}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
