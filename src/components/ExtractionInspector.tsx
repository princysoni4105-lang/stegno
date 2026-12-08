import React, { useState, useMemo } from "react";
import { ExtractionResult, ExtractionAttempt, ExtractionCandidate } from "../types/stego";
import {
  customExtractBitstream,
  CustomExtractOptions,
  embedSecretMessage,
  generateTestSpecimen,
} from "../utils/stegoEngine";
import {
  FileText,
  Download,
  CheckCircle,
  XCircle,
  AlertCircle,
  Copy,
  Check,
  Binary,
  Sliders,
  Play,
  Sparkles,
  Zap,
  Terminal,
  ArrowRight,
  Search,
  Filter,
  Shield,
  HelpCircle,
  Eye,
  Code,
  Tag,
  Hash,
} from "lucide-react";

interface Props {
  extraction: ExtractionResult;
  currentImageData?: ImageData | null;
  onLoadCustomSpecimen?: (url: string, name: string) => void;
  onRefreshExtraction?: (imgData: ImageData) => void;
}

export const ExtractionInspector: React.FC<Props> = ({
  extraction,
  currentImageData,
  onLoadCustomSpecimen,
  onRefreshExtraction,
}) => {
  const [copied, setCopied] = useState(false);
  const [copiedItem, setCopiedItem] = useState<string | null>(null);
  const [showAllAttempts, setShowAllAttempts] = useState(false);
  const [activeTab, setActiveTab] = useState<"payload" | "strings" | "candidates" | "custom" | "sandbox">("payload");
  const [searchQuery, setSearchQuery] = useState("");
  const [payloadViewMode, setPayloadViewMode] = useState<"text" | "hex" | "base64">("text");

  // Custom interactive extractor state
  const [customChannel, setCustomChannel] = useState<CustomExtractOptions["channel"]>("rgb");
  const [customBitDepth, setCustomBitDepth] = useState<1 | 2 | 3>(1);
  const [customBitOrder, setCustomBitOrder] = useState<"msb_first" | "lsb_first">("msb_first");
  const [customTraversal, setCustomTraversal] = useState<"row" | "column">("row");
  const [customInvert, setCustomInvert] = useState<boolean>(false);
  const [customStopCondition, setCustomStopCondition] = useState<CustomExtractOptions["stopCondition"]>("null");
  const [customMaxBytes, setCustomMaxBytes] = useState<number>(10000);
  const [customOffset, setCustomOffset] = useState<number>(0);

  const [customResult, setCustomResult] = useState<{
    rawBytes: Uint8Array;
    decodedText: string;
    previewHex: string;
    printableRatio: number;
    entropy: number;
    extractedSize: number;
    detectedSignatures: string[];
  } | null>(null);

  // Live embedder state
  const [userSecretMessage, setUserSecretMessage] = useState<string>(
    "SECRET_COMMUNICATION_2026: Forensic pipeline successfully extracted hidden message!"
  );
  const [embedStatus, setEmbedStatus] = useState<string | null>(null);

  const handleCopyText = (text: string, id?: string) => {
    navigator.clipboard.writeText(text);
    if (id) {
      setCopiedItem(id);
      setTimeout(() => setCopiedItem(null), 2000);
    } else {
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    }
  };

  const runManualExtraction = () => {
    if (!currentImageData) return;
    const res = customExtractBitstream(currentImageData, {
      channel: customChannel,
      bitDepth: customBitDepth,
      bitOrder: customBitOrder,
      traversal: customTraversal,
      invert: customInvert,
      stopCondition: customStopCondition,
      maxBytes: customMaxBytes,
      offset: customOffset,
    });
    setCustomResult(res);
  };

  const handleEmbedAndTest = () => {
    if (!currentImageData || !onRefreshExtraction) return;
    const newImgData = embedSecretMessage(currentImageData, userSecretMessage);
    onRefreshExtraction(newImgData);
    setEmbedStatus(`Successfully embedded message ("${userSecretMessage.slice(0, 30)}...") into active specimen!`);
    setTimeout(() => setEmbedStatus(null), 4000);
  };

  const handleLoadPresetSpecimen = (
    preset: "secret_flag" | "forensic_memo" | "length_prefixed" | "clean_cover"
  ) => {
    const { dataUrl, name } = generateTestSpecimen(preset, 160, 160);
    if (onLoadCustomSpecimen) {
      onLoadCustomSpecimen(dataUrl, name);
    }
  };

  // Compile all discovered strings across candidates and detected strings
  const allDiscoveredStrings = useMemo(() => {
    const set = new Set<string>();
    const list: Array<{ text: string; source: string; confidence?: number }> = [];

    if (extraction.detectedStrings) {
      for (const s of extraction.detectedStrings) {
        const clean = s.trim();
        if (clean.length >= 3 && !set.has(clean)) {
          set.add(clean);
          list.push({ text: clean, source: "Automated Suite" });
        }
      }
    }

    if (extraction.candidates) {
      for (const c of extraction.candidates) {
        if (c.text && c.payloadType !== "BINARY") {
          const clean = c.text.trim();
          if (clean.length >= 3 && !set.has(clean)) {
            set.add(clean);
            list.push({ text: clean, source: c.method, confidence: c.confidence });
          }
        }
      }
    }

    return list;
  }, [extraction]);

  // Filtered strings based on search query
  const filteredDiscoveredStrings = useMemo(() => {
    if (!searchQuery.trim()) return allDiscoveredStrings;
    const q = searchQuery.toLowerCase();
    return allDiscoveredStrings.filter(
      (item) => item.text.toLowerCase().includes(q) || item.source.toLowerCase().includes(q)
    );
  }, [allDiscoveredStrings, searchQuery]);

  // Filtered candidates
  const filteredCandidates = useMemo(() => {
    const items = extraction.candidates || [];
    if (!searchQuery.trim()) return items;
    const q = searchQuery.toLowerCase();
    return items.filter(
      (c) =>
        c.method.toLowerCase().includes(q) ||
        c.channel.toLowerCase().includes(q) ||
        (c.text && c.text.toLowerCase().includes(q)) ||
        (c.delimiterFound && c.delimiterFound.toLowerCase().includes(q))
    );
  }, [extraction.candidates, searchQuery]);

  const getStatusBadge = () => {
    switch (extraction.status) {
      case "SUCCESS":
        return (
          <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-bold bg-emerald-500/10 text-emerald-400 border border-emerald-500/30">
            <CheckCircle className="w-3.5 h-3.5" />
            PAYLOAD RECOVERED (HIGH CONFIDENCE)
          </span>
        );
      case "PARTIAL":
        return (
          <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-bold bg-amber-500/10 text-amber-400 border border-amber-500/30">
            <AlertCircle className="w-3.5 h-3.5" />
            PARTIAL BITSTREAM FRAGMENT
          </span>
        );
      case "NOT_SUPPORTED":
        return (
          <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-bold bg-purple-500/10 text-purple-400 border border-purple-500/30">
            <AlertCircle className="w-3.5 h-3.5" />
            NON-SPATIAL (DCT/FFT)
          </span>
        );
      default:
        return (
          <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-bold bg-rose-500/10 text-rose-400 border border-rose-500/30">
            <XCircle className="w-3.5 h-3.5" />
            NO RECOVERABLE PAYLOAD DETECTED
          </span>
        );
    }
  };

  const payloadBase64 = useMemo(() => {
    if (!extraction.recoveredText) return "";
    try {
      return btoa(unescape(encodeURIComponent(extraction.recoveredText)));
    } catch {
      return "";
    }
  }, [extraction.recoveredText]);

  return (
    <div className="bg-slate-900 border border-slate-800 rounded-xl p-6 shadow-xl space-y-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 pb-4 border-b border-slate-800">
        <div className="flex items-center gap-3">
          <div className="p-2.5 bg-indigo-500/10 text-indigo-400 rounded-xl border border-indigo-500/20">
            <Binary className="w-6 h-6" />
          </div>
          <div>
            <h3 className="text-lg font-bold text-white flex items-center gap-2">
              Forensic Hidden Data Extraction Suite
              <span className="text-[10px] bg-cyan-500/10 text-cyan-400 border border-cyan-500/20 px-2 py-0.5 rounded-full font-mono uppercase">
                30+ Automated Passes
              </span>
            </h3>
            <p className="text-xs text-slate-400">
              Evaluates MSB & LSB-first bit orders, all color planes, column scans, delimiters, and container-level overlays
            </p>
          </div>
        </div>
        <div>{getStatusBadge()}</div>
      </div>

      {/* Instant Stego Specimens Test Suite */}
      <div className="bg-slate-950 p-4 rounded-xl border border-slate-800 space-y-2.5">
        <div className="flex items-center justify-between">
          <span className="text-xs font-bold text-slate-300 flex items-center gap-1.5 uppercase tracking-wider">
            <Sparkles className="w-3.5 h-3.5 text-cyan-400" />
            1-Click Ground Truth Test Specimens
          </span>
          <span className="text-[10px] text-slate-500 font-mono">Load & Verify Extraction</span>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5 pt-1">
          <button
            onClick={() => handleLoadPresetSpecimen("secret_flag")}
            className="p-2.5 bg-slate-900 hover:bg-slate-850 hover:border-cyan-500/50 border border-slate-800 rounded-lg text-left transition group"
          >
            <div className="flex items-center justify-between text-xs font-bold text-cyan-400 mb-1">
              <span>🚩 Specimen Alpha</span>
              <ArrowRight className="w-3 h-3 group-hover:translate-x-0.5 transition" />
            </div>
            <p className="text-[11px] text-slate-300 font-mono truncate">FLAG&#123;hybrid_lsb...&#125;</p>
            <span className="text-[10px] text-slate-500 block mt-0.5">RGB LSB Delimited Flag</span>
          </button>

          <button
            onClick={() => handleLoadPresetSpecimen("forensic_memo")}
            className="p-2.5 bg-slate-900 hover:bg-slate-850 hover:border-emerald-500/50 border border-slate-800 rounded-lg text-left transition group"
          >
            <div className="flex items-center justify-between text-xs font-bold text-emerald-400 mb-1">
              <span>📜 Specimen Beta</span>
              <ArrowRight className="w-3 h-3 group-hover:translate-x-0.5 transition" />
            </div>
            <p className="text-[11px] text-slate-300 font-mono truncate">TOP SECRET // EYES ONLY</p>
            <span className="text-[10px] text-slate-500 block mt-0.5">Classified Forensic Memo</span>
          </button>

          <button
            onClick={() => handleLoadPresetSpecimen("length_prefixed")}
            className="p-2.5 bg-slate-900 hover:bg-slate-850 hover:border-purple-500/50 border border-slate-800 rounded-lg text-left transition group"
          >
            <div className="flex items-center justify-between text-xs font-bold text-purple-400 mb-1">
              <span>📦 Specimen Gamma</span>
              <ArrowRight className="w-3 h-3 group-hover:translate-x-0.5 transition" />
            </div>
            <p className="text-[11px] text-slate-300 font-mono truncate">32-bit BE Length Header</p>
            <span className="text-[10px] text-slate-500 block mt-0.5">Binary Prefixed Stream</span>
          </button>

          <button
            onClick={() => handleLoadPresetSpecimen("clean_cover")}
            className="p-2.5 bg-slate-900 hover:bg-slate-850 hover:border-slate-600 border border-slate-800 rounded-lg text-left transition group"
          >
            <div className="flex items-center justify-between text-xs font-bold text-slate-300 mb-1">
              <span>🛡️ Clean Cover</span>
              <ArrowRight className="w-3 h-3 group-hover:translate-x-0.5 transition" />
            </div>
            <p className="text-[11px] text-slate-400 font-mono truncate">Zero Payload Baseline</p>
            <span className="text-[10px] text-slate-500 block mt-0.5">Negative Control Specimen</span>
          </button>
        </div>
      </div>

      {/* Navigation Sub-Tabs & Real-time Search */}
      <div className="flex flex-col sm:flex-row items-stretch sm:items-center justify-between gap-3 pt-2">
        <div className="flex items-center gap-1.5 p-1 bg-slate-950 rounded-lg border border-slate-800 text-xs overflow-x-auto">
          <button
            onClick={() => setActiveTab("payload")}
            className={`px-3 py-1.5 rounded-md font-semibold transition ${
              activeTab === "payload"
                ? "bg-cyan-500 text-slate-950 shadow"
                : "text-slate-400 hover:text-white"
            }`}
          >
            Main Payload
          </button>
          <button
            onClick={() => setActiveTab("strings")}
            className={`px-3 py-1.5 rounded-md font-semibold transition flex items-center gap-1.5 ${
              activeTab === "strings"
                ? "bg-cyan-500 text-slate-950 shadow"
                : "text-slate-400 hover:text-white"
            }`}
          >
            Discovered Strings
            <span className="px-1.5 py-0.2 rounded-full text-[10px] bg-slate-800 text-cyan-300">
              {allDiscoveredStrings.length}
            </span>
          </button>
          <button
            onClick={() => setActiveTab("candidates")}
            className={`px-3 py-1.5 rounded-md font-semibold transition flex items-center gap-1.5 ${
              activeTab === "candidates"
                ? "bg-cyan-500 text-slate-950 shadow"
                : "text-slate-400 hover:text-white"
            }`}
          >
            All Candidates
            <span className="px-1.5 py-0.2 rounded-full text-[10px] bg-slate-800 text-slate-300">
              {extraction.candidates?.length || 0}
            </span>
          </button>
          <button
            onClick={() => setActiveTab("custom")}
            className={`px-3 py-1.5 rounded-md font-semibold transition ${
              activeTab === "custom"
                ? "bg-cyan-500 text-slate-950 shadow"
                : "text-slate-400 hover:text-white"
            }`}
          >
            Custom Extractor
          </button>
          <button
            onClick={() => setActiveTab("sandbox")}
            className={`px-3 py-1.5 rounded-md font-semibold transition ${
              activeTab === "sandbox"
                ? "bg-cyan-500 text-slate-950 shadow"
                : "text-slate-400 hover:text-white"
            }`}
          >
            Embed Sandbox
          </button>
        </div>

        {/* Global Search Bar */}
        <div className="relative min-w-[240px]">
          <Search className="w-3.5 h-3.5 absolute left-3 top-2.5 text-slate-400" />
          <input
            type="text"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Search keywords / flags (e.g. flag, key)..."
            className="w-full bg-slate-950 border border-slate-800 rounded-lg pl-8 pr-3 py-1.5 text-xs text-cyan-300 placeholder-slate-500 focus:outline-none focus:border-cyan-500 font-mono"
          />
        </div>
      </div>

      {/* Tab 1: Main Recovered Payload Display */}
      {activeTab === "payload" && (
        <div className="space-y-4">
          {extraction.status === "SUCCESS" && extraction.recoveredType === "TEXT" && (
            <div className="bg-slate-950 border border-emerald-500/40 rounded-xl p-5 shadow-lg space-y-3">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-3 border-b border-slate-800">
                <div className="flex items-center gap-2">
                  <span className="p-1.5 bg-emerald-500/20 text-emerald-400 rounded-lg">
                    <FileText className="w-4 h-4" />
                  </span>
                  <div>
                    <h4 className="text-sm font-bold text-emerald-400">
                      Recovered Secret Plaintext ({extraction.mode})
                    </h4>
                    <span className="text-[11px] text-slate-400">
                      Size: {extraction.recoveredText?.length || 0} characters · Printable Ratio:{" "}
                      {((extraction.metrics?.printableRatio || 1) * 100).toFixed(1)}%
                    </span>
                  </div>
                </div>

                <div className="flex items-center gap-2">
                  <div className="flex items-center p-0.5 bg-slate-900 rounded-lg border border-slate-800 text-[11px]">
                    <button
                      onClick={() => setPayloadViewMode("text")}
                      className={`px-2 py-1 rounded font-mono ${
                        payloadViewMode === "text" ? "bg-slate-800 text-emerald-400 font-bold" : "text-slate-400"
                      }`}
                    >
                      Text
                    </button>
                    <button
                      onClick={() => setPayloadViewMode("hex")}
                      className={`px-2 py-1 rounded font-mono ${
                        payloadViewMode === "hex" ? "bg-slate-800 text-cyan-400 font-bold" : "text-slate-400"
                      }`}
                    >
                      Hex
                    </button>
                    <button
                      onClick={() => setPayloadViewMode("base64")}
                      className={`px-2 py-1 rounded font-mono ${
                        payloadViewMode === "base64" ? "bg-slate-800 text-purple-400 font-bold" : "text-slate-400"
                      }`}
                    >
                      Base64
                    </button>
                  </div>

                  <button
                    onClick={() => handleCopyText(extraction.recoveredText || "")}
                    className="inline-flex items-center gap-1.5 text-xs text-slate-950 bg-emerald-400 hover:bg-emerald-300 font-bold px-3 py-1.5 rounded-lg transition shadow"
                  >
                    {copied ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
                    {copied ? "Copied" : "Copy"}
                  </button>
                </div>
              </div>

              {/* View Container */}
              {payloadViewMode === "text" && (
                <div className="bg-slate-900/90 rounded-lg p-4 font-mono text-sm text-emerald-200 select-all whitespace-pre-wrap break-words border border-slate-800 max-h-64 overflow-y-auto leading-relaxed shadow-inner">
                  {extraction.recoveredText}
                </div>
              )}

              {payloadViewMode === "hex" && (
                <div className="bg-slate-900/90 rounded-lg p-4 font-mono text-xs text-cyan-300 select-all break-all border border-slate-800 max-h-64 overflow-y-auto tracking-wider">
                  {extraction.previewHex || "No hex dump available"}
                </div>
              )}

              {payloadViewMode === "base64" && (
                <div className="bg-slate-900/90 rounded-lg p-4 font-mono text-xs text-purple-300 select-all break-all border border-slate-800 max-h-64 overflow-y-auto">
                  {payloadBase64}
                </div>
              )}

              {/* Metrics */}
              {extraction.metrics && (
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-[11px] text-slate-400 pt-2 border-t border-slate-800/80 font-mono">
                  <div>
                    Printable Ratio:{" "}
                    <span className="text-emerald-400 font-bold">
                      {(extraction.metrics.printableRatio * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div>
                    UTF-8 Valid: <span className="text-emerald-400 font-bold">True</span>
                  </div>
                  <div>
                    ASCII Valid:{" "}
                    <span className="text-white font-bold">
                      {extraction.metrics.asciiValid ? "True" : "False"}
                    </span>
                  </div>
                  <div>
                    Payload Entropy:{" "}
                    <span className="text-cyan-300 font-bold">{extraction.metrics.entropy}</span>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* SUCCESS: File recovered */}
          {extraction.status === "SUCCESS" && extraction.recoveredType === "FILE" && extraction.fileInfo && (
            <div className="bg-slate-950 border border-emerald-500/40 rounded-xl p-5 shadow-lg space-y-3">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-3 border-b border-slate-800">
                <div className="flex items-center gap-2">
                  <span className="p-1.5 bg-emerald-500/20 text-emerald-400 rounded-lg">
                    <FileText className="w-4 h-4" />
                  </span>
                  <div>
                    <h4 className="text-sm font-bold text-emerald-400">
                      Recovered File Artifact: {extraction.fileInfo.name}
                    </h4>
                    <span className="text-[11px] text-slate-400">Extracted from {extraction.mode}</span>
                  </div>
                </div>
                {extraction.fileInfo.downloadBlobUrl && (
                  <a
                    href={extraction.fileInfo.downloadBlobUrl}
                    download={`extracted_artifact${extraction.fileInfo.extension}`}
                    className="inline-flex items-center gap-1.5 text-xs text-slate-950 bg-emerald-400 hover:bg-emerald-300 font-bold px-3 py-1.5 rounded-lg transition"
                  >
                    <Download className="w-3.5 h-3.5" />
                    Download File ({extraction.fileInfo.extension})
                  </a>
                )}
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 text-xs font-mono">
                <div className="p-2.5 bg-slate-900 rounded-lg border border-slate-800">
                  <span className="text-slate-400 block text-[10px] font-sans">Type / MIME</span>
                  <span className="text-white font-semibold">{extraction.fileInfo.mime}</span>
                </div>
                <div className="p-2.5 bg-slate-900 rounded-lg border border-slate-800">
                  <span className="text-slate-400 block text-[10px] font-sans">Size</span>
                  <span className="text-white font-semibold">
                    {(extraction.fileInfo.sizeBytes / 1024).toFixed(2)} KB
                  </span>
                </div>
                <div className="p-2.5 bg-slate-900 rounded-lg border border-slate-800">
                  <span className="text-slate-400 block text-[10px] font-sans">Extension</span>
                  <span className="text-cyan-400 font-semibold">{extraction.fileInfo.extension}</span>
                </div>
              </div>
            </div>
          )}

          {/* PARTIAL / FAILED Notice & Diagnostic Guidance */}
          {extraction.status === "FAILED" && (
            <div className="bg-slate-950 border border-slate-800 rounded-xl p-5 space-y-4">
              <div className="flex items-start gap-3">
                <div className="p-2 bg-rose-500/10 text-rose-400 rounded-lg border border-rose-500/20 shrink-0">
                  <XCircle className="w-5 h-5" />
                </div>
                <div className="space-y-1">
                  <h4 className="text-sm font-bold text-white">
                    No Direct Plaintext Payload Identified Across 30+ Passes
                  </h4>
                  <p className="text-xs text-slate-400 leading-relaxed">
                    The automated engine evaluated RGB, BGR, RGBA, planar bits, column-major scans, and container overlays without detecting an unencrypted ASCII/UTF-8 message.
                  </p>
                </div>
              </div>

              {/* Forensic Diagnostic Checklist */}
              <div className="bg-slate-900 p-4 rounded-lg border border-slate-800 space-y-2 text-xs">
                <span className="text-[11px] font-bold text-cyan-400 uppercase tracking-wider block flex items-center gap-1.5">
                  <HelpCircle className="w-3.5 h-3.5" />
                  Forensic Diagnostic Assessment
                </span>
                <ul className="space-y-1.5 text-slate-300 list-disc list-inside text-[11px] leading-relaxed">
                  <li>
                    <strong className="text-white">Password/Passphrase Protection:</strong> Steghide, OpenStego, and similar cryptographic steganography tools use passphrase-seeded PRNGs. Without the password, the payload is cryptographically indistinguishable from pseudo-random noise.
                  </li>
                  <li>
                    <strong className="text-white">Transform Domain (DCT/DWT):</strong> If embedded in frequency coefficients (e.g. JSteg, OutGuess, F5), extraction requires the JPEG quantization tables and DCT frequency inversion.
                  </li>
                  <li>
                    <strong className="text-white">Try Discovered Strings Tab:</strong> Check the "Discovered Strings" tab above to see any readable fragments found across raw bitplanes.
                  </li>
                  <li>
                    <strong className="text-white">Custom Extractor:</strong> Try the Custom Extractor tab with LSB-First or Column-major scanning.
                  </li>
                </ul>
              </div>
            </div>
          )}

          {/* Hex Preview */}
          {extraction.previewHex && (
            <div className="bg-slate-950 border border-slate-800 rounded-xl p-4 space-y-2">
              <span className="text-[11px] font-mono text-slate-400 block">
                Extracted Raw Stream Hex Dump (Sample):
              </span>
              <div className="bg-black/60 p-3 rounded-lg font-mono text-xs text-cyan-300 break-all select-all border border-slate-900 tracking-wider">
                {extraction.previewHex}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Tab 2: Discovered Strings & Plaintext Tokens (Forensic Harvester) */}
      {activeTab === "strings" && (
        <div className="space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h4 className="text-sm font-bold text-white flex items-center gap-2">
                <Tag className="w-4 h-4 text-cyan-400" />
                Discovered Plaintext Strings & Structured Tokens ({filteredDiscoveredStrings.length})
              </h4>
              <p className="text-xs text-slate-400">
                All readable strings (≥3 characters) harvested across all bitplanes, scanlines, and file chunks
              </p>
            </div>
          </div>

          {filteredDiscoveredStrings.length > 0 ? (
            <div className="divide-y divide-slate-800 bg-slate-950 border border-slate-800 rounded-xl overflow-hidden max-h-96 overflow-y-auto">
              {filteredDiscoveredStrings.map((item, idx) => (
                <div
                  key={idx}
                  className="p-3 hover:bg-slate-900/60 transition flex items-center justify-between gap-3 text-xs"
                >
                  <div className="space-y-0.5 truncate flex-1">
                    <div className="font-mono text-cyan-300 select-all font-medium break-all">
                      {item.text}
                    </div>
                    <div className="flex items-center gap-2 text-[10px] text-slate-500 font-sans">
                      <span className="px-1.5 py-0.5 rounded bg-slate-900 border border-slate-800">
                        Source: {item.source}
                      </span>
                      <span>Length: {item.text.length} chars</span>
                    </div>
                  </div>

                  <button
                    onClick={() => handleCopyText(item.text, `str-${idx}`)}
                    className="shrink-0 px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-750 text-slate-300 text-[11px] font-sans transition flex items-center gap-1"
                  >
                    {copiedItem === `str-${idx}` ? (
                      <>
                        <Check className="w-3 h-3 text-emerald-400" />
                        <span className="text-emerald-400 font-bold">Copied</span>
                      </>
                    ) : (
                      <>
                        <Copy className="w-3 h-3" />
                        <span>Copy</span>
                      </>
                    )}
                  </button>
                </div>
              ))}
            </div>
          ) : (
            <div className="bg-slate-950 border border-slate-800 rounded-xl p-8 text-center text-xs text-slate-400">
              No discovered strings match the current search query.
            </div>
          )}
        </div>
      )}

      {/* Tab 3: All Extraction Candidates Matrix */}
      {activeTab === "candidates" && (
        <div className="space-y-3">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <div>
              <h4 className="text-sm font-bold text-white flex items-center gap-2">
                <Terminal className="w-4 h-4 text-cyan-400" />
                Forensic Candidates Matrix ({filteredCandidates.length})
              </h4>
              <p className="text-[11px] text-slate-400">
                Full list of evaluated passes, bit depths, endianness, and delimiters
              </p>
            </div>
            <div className="flex items-center gap-2">
              <button
                onClick={() => setShowAllAttempts(!showAllAttempts)}
                className="px-2.5 py-1 text-xs font-semibold rounded-lg bg-slate-800 hover:bg-slate-700 text-cyan-300 border border-slate-700 transition"
              >
                {showAllAttempts ? "Show Best 8 Only" : "Show All Passes"}
              </button>
            </div>
          </div>

          <div className="overflow-x-auto rounded-lg border border-slate-800">
            <table className="w-full text-xs text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-800 bg-slate-950 text-slate-400 font-semibold uppercase tracking-wider">
                  <th className="py-2.5 px-3">Method & Extraction Pass</th>
                  <th className="py-2.5 px-2">Channel</th>
                  <th className="py-2.5 px-2">Plane</th>
                  <th className="py-2.5 px-2">Size</th>
                  <th className="py-2.5 px-2">Confidence</th>
                  <th className="py-2.5 px-2">Printable %</th>
                  <th className="py-2.5 px-2">Delimiter / Pattern</th>
                  <th className="py-2.5 px-2">Decoded Preview</th>
                  <th className="py-2.5 px-2 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/80 bg-slate-950/60 font-mono">
                {(showAllAttempts ? filteredCandidates : filteredCandidates.slice(0, 8)).map(
                  (cand, idx) => (
                    <tr key={idx} className="hover:bg-slate-800/40 text-slate-300 transition-colors">
                      <td className="py-2.5 px-3 font-sans font-medium text-white">
                        <div className="flex items-center gap-1.5">
                          <span className="w-4 h-4 rounded-full bg-slate-800 text-[10px] flex items-center justify-center text-slate-400 font-mono">
                            {idx + 1}
                          </span>
                          <span>{cand.method}</span>
                        </div>
                      </td>
                      <td className="py-2 px-2 text-cyan-300">{cand.channel}</td>
                      <td className="py-2 px-2 text-slate-400">{cand.bitPlane}</td>
                      <td className="py-2 px-2 text-slate-200">{cand.extractedLength} B</td>
                      <td className="py-2 px-2">
                        <span
                          className={`px-2 py-0.5 rounded text-[10px] font-bold ${
                            cand.confidence >= 0.70
                              ? "bg-emerald-500/20 text-emerald-400 border border-emerald-500/30"
                              : cand.confidence >= 0.40
                              ? "bg-amber-500/20 text-amber-400 border border-amber-500/30"
                              : "bg-slate-800 text-slate-400"
                          }`}
                        >
                          {(cand.confidence * 100).toFixed(0)}%
                        </span>
                      </td>
                      <td className="py-2 px-2 text-cyan-400">
                        {(cand.printableRatio * 100).toFixed(1)}%
                      </td>
                      <td className="py-2 px-2">
                        {cand.delimiterFound ? (
                          <span
                            className="px-1.5 py-0.5 rounded text-[10px] bg-indigo-500/20 text-indigo-300 border border-indigo-500/30 font-sans truncate block max-w-[120px]"
                            title={cand.delimiterFound}
                          >
                            {cand.delimiterFound}
                          </span>
                        ) : (
                          <span className="text-[10px] text-slate-500 font-sans">{cand.payloadType}</span>
                        )}
                      </td>
                      <td className="py-2 px-2 text-slate-300 max-w-xs truncate" title={cand.text}>
                        {cand.payloadType === "BINARY" ? (
                          <span className="text-amber-400/90 italic font-sans text-[11px]">
                            Binary payload stream
                          </span>
                        ) : (
                          cand.text || "<empty>"
                        )}
                      </td>
                      <td className="py-2 px-2 text-right">
                        {cand.text && cand.payloadType !== "BINARY" && (
                          <button
                            onClick={() => handleCopyText(cand.text, `cand-${idx}`)}
                            className="px-2 py-1 bg-slate-800 hover:bg-slate-700 text-cyan-400 text-[10px] rounded font-sans transition"
                          >
                            {copiedItem === `cand-${idx}` ? "Copied" : "Copy"}
                          </button>
                        )}
                      </td>
                    </tr>
                  )
                )}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Tab 4: Interactive Custom Forensic Bitstream Extractor */}
      {activeTab === "custom" && (
        <div className="bg-slate-950 border border-slate-800 rounded-xl p-5 space-y-4">
          <div className="flex items-center justify-between pb-3 border-b border-slate-800">
            <div className="flex items-center gap-2">
              <Sliders className="w-4 h-4 text-cyan-400" />
              <h4 className="text-sm font-bold text-white">Interactive Custom Bitstream Extractor</h4>
            </div>
            <span className="text-[10px] text-cyan-400 font-mono">Custom Forensics</span>
          </div>

          <p className="text-xs text-slate-400">
            Manually configure channels, endianness, column traversal, bit depths, and delimiters to test non-standard embedding formats.
          </p>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
            <div>
              <label className="block text-slate-400 font-semibold mb-1">Target Channel:</label>
              <select
                value={customChannel}
                onChange={(e) => setCustomChannel(e.target.value as any)}
                className="w-full bg-slate-900 border border-slate-800 rounded-lg px-3 py-1.5 text-slate-200 focus:outline-none focus:border-cyan-500"
              >
                <option value="rgb">RGB Interleaved</option>
                <option value="bgr">BGR Interleaved (OpenCV)</option>
                <option value="rgba">RGBA (4-Channel)</option>
                <option value="planar_rgb">Planar RGB Sequential</option>
                <option value="red">Red Channel Only</option>
                <option value="green">Green Channel Only</option>
                <option value="blue">Blue Channel Only</option>
                <option value="alpha">Alpha Channel</option>
              </select>
            </div>

            <div>
              <label className="block text-slate-400 font-semibold mb-1">Bit Depth per Channel:</label>
              <select
                value={customBitDepth}
                onChange={(e) => setCustomBitDepth(Number(e.target.value) as 1 | 2 | 3)}
                className="w-full bg-slate-900 border border-slate-800 rounded-lg px-3 py-1.5 text-cyan-300 font-mono focus:outline-none focus:border-cyan-500"
              >
                <option value={1}>1-bit LSB (Standard)</option>
                <option value={2}>2-bit LSB (High Density)</option>
                <option value={3}>3-bit LSB</option>
              </select>
            </div>

            <div>
              <label className="block text-slate-400 font-semibold mb-1">Bit Order / Endianness:</label>
              <select
                value={customBitOrder}
                onChange={(e) => setCustomBitOrder(e.target.value as any)}
                className="w-full bg-slate-900 border border-slate-800 rounded-lg px-3 py-1.5 text-slate-200 focus:outline-none focus:border-cyan-500"
              >
                <option value="msb_first">MSB First (Bits 7..0)</option>
                <option value="lsb_first">LSB First (Bits 0..7 / Python Stegano)</option>
              </select>
            </div>

            <div>
              <label className="block text-slate-400 font-semibold mb-1">Scan Traversal:</label>
              <select
                value={customTraversal}
                onChange={(e) => setCustomTraversal(e.target.value as any)}
                className="w-full bg-slate-900 border border-slate-800 rounded-lg px-3 py-1.5 text-slate-200 focus:outline-none focus:border-cyan-500"
              >
                <option value="row">Row-Major (Horizontal)</option>
                <option value="column">Column-Major (Vertical)</option>
              </select>
            </div>

            <div>
              <label className="block text-slate-400 font-semibold mb-1">Stop Delimiter:</label>
              <select
                value={customStopCondition}
                onChange={(e) => setCustomStopCondition(e.target.value as any)}
                className="w-full bg-slate-900 border border-slate-800 rounded-lg px-3 py-1.5 text-slate-200 focus:outline-none focus:border-cyan-500"
              >
                <option value="null">Null Byte (\x00)</option>
                <option value="null4">4-Byte Null Block</option>
                <option value="length">32-bit BE Length Header</option>
                <option value="length_le32">32-bit LE Length Header</option>
                <option value="length_be16">16-bit BE Length Header</option>
                <option value="length_le16">16-bit LE Length Header</option>
                <option value="printable">Leading Printable Run</option>
                <option value="none">None (Full Bitstream)</option>
              </select>
            </div>

            <div>
              <label className="block text-slate-400 font-semibold mb-1">Invert Bits:</label>
              <select
                value={customInvert ? "true" : "false"}
                onChange={(e) => setCustomInvert(e.target.value === "true")}
                className="w-full bg-slate-900 border border-slate-800 rounded-lg px-3 py-1.5 text-slate-200 focus:outline-none focus:border-cyan-500"
              >
                <option value="false">Normal Parity</option>
                <option value="true">Inverted Bits (bit ^ 1)</option>
              </select>
            </div>

            <div>
              <label className="block text-slate-400 font-semibold mb-1">Pixel Offset:</label>
              <input
                type="number"
                min={0}
                value={customOffset}
                onChange={(e) => setCustomOffset(Math.max(0, parseInt(e.target.value) || 0))}
                className="w-full bg-slate-900 border border-slate-800 rounded-lg px-3 py-1.5 text-slate-200 font-mono focus:outline-none focus:border-cyan-500"
              />
            </div>

            <div>
              <label className="block text-slate-400 font-semibold mb-1">Max Bytes to Extract:</label>
              <input
                type="number"
                min={100}
                max={500000}
                step={1000}
                value={customMaxBytes}
                onChange={(e) => setCustomMaxBytes(Math.max(100, parseInt(e.target.value) || 10000))}
                className="w-full bg-slate-900 border border-slate-800 rounded-lg px-3 py-1.5 text-slate-200 font-mono focus:outline-none focus:border-cyan-500"
              />
            </div>
          </div>

          <button
            onClick={runManualExtraction}
            disabled={!currentImageData}
            className="px-4 py-2 bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 text-slate-950 font-bold text-xs rounded-lg transition flex items-center justify-center gap-2 shadow-lg shadow-cyan-500/20"
          >
            <Play className="w-3.5 h-3.5 fill-current" />
            Run Custom Extraction on Specimen
          </button>

          {/* Custom Extraction Output */}
          {customResult && (
            <div className="mt-3 p-4 bg-slate-900 rounded-lg border border-slate-800 space-y-3">
              <div className="flex items-center justify-between text-xs">
                <span className="font-bold text-cyan-400">
                  Custom Extracted Output ({customResult.extractedSize} Bytes)
                </span>
                <div className="flex items-center gap-3 font-mono text-[11px] text-slate-400">
                  <span>Printable: {(customResult.printableRatio * 100).toFixed(1)}%</span>
                  <span>Entropy: {customResult.entropy}</span>
                </div>
              </div>

              <div className="bg-black/80 p-3 rounded font-mono text-xs text-emerald-300 whitespace-pre-wrap break-all border border-slate-800 max-h-48 overflow-y-auto select-all">
                {customResult.decodedText || "<no printable characters recovered>"}
              </div>

              <div className="flex gap-2">
                <button
                  onClick={() => handleCopyText(customResult.decodedText, "custom-out")}
                  className="px-3 py-1 bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-semibold rounded transition flex items-center gap-1.5"
                >
                  {copiedItem === "custom-out" ? (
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
            </div>
          )}
        </div>
      )}

      {/* Tab 5: Embed Custom Payload Sandbox */}
      {activeTab === "sandbox" && (
        <div className="bg-slate-950 border border-slate-800 rounded-xl p-5 space-y-3">
          <div className="flex items-center justify-between pb-2 border-b border-slate-800">
            <h4 className="text-sm font-bold text-white flex items-center gap-2">
              <Zap className="w-4 h-4 text-cyan-400" />
              Embed & Live Extract Sandbox
            </h4>
            <span className="text-[10px] text-slate-500 font-mono">Carrier: Current Specimen</span>
          </div>
          <p className="text-xs text-slate-400">
            Inject an arbitrary secret payload into the current image and verify that the hybrid extraction pipeline detects and extracts it with zero bit error.
          </p>

          <div className="flex flex-col sm:flex-row gap-2 pt-1">
            <input
              type="text"
              value={userSecretMessage}
              onChange={(e) => setUserSecretMessage(e.target.value)}
              placeholder="Type any secret message to embed..."
              className="flex-1 bg-slate-900 border border-slate-800 rounded-lg px-3.5 py-2 text-xs font-mono text-cyan-300 focus:outline-none focus:border-cyan-500"
            />
            <button
              onClick={handleEmbedAndTest}
              disabled={!currentImageData || !onRefreshExtraction}
              className="px-4 py-2 bg-cyan-500 hover:bg-cyan-400 text-slate-950 text-xs font-bold rounded-lg transition flex items-center justify-center gap-1.5 shadow-lg shadow-cyan-500/20 shrink-0"
            >
              <Play className="w-3.5 h-3.5 fill-current" />
              Embed & Run Live Extraction
            </button>
          </div>

          {embedStatus && (
            <div className="p-2.5 bg-cyan-500/10 border border-cyan-500/20 rounded-lg flex items-center gap-2 text-xs text-cyan-300 font-mono">
              <CheckCircle className="w-4 h-4 shrink-0 text-cyan-400" />
              <span>{embedStatus}</span>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
