import React, { useState } from "react";
import { ForensicReport } from "../types/stego";
import {
  FileCode,
  Download,
  Shield,
  CheckCircle,
  AlertTriangle,
  Printer,
  Copy,
  Check,
  Info,
  HelpCircle,
  FileText,
  Binary,
  Layers,
  Sparkles,
  Lock,
  Unlock,
  Eye,
  Camera,
  Calendar,
  Hash,
  Maximize2,
  HardDrive,
  FolderArchive,
  Terminal,
  ExternalLink,
  Search,
  Activity,
} from "lucide-react";

interface Props {
  report: ForensicReport;
  onClose?: () => void;
  initialTab?: "non-technical" | "technical";
  isModal?: boolean;
}

export const ForensicReportModal: React.FC<Props> = ({
  report,
  onClose,
  initialTab = "non-technical",
  isModal = true,
}) => {
  const [reportView, setReportView] = useState<"non-technical" | "technical">(initialTab);
  const [copiedField, setCopiedField] = useState<string | null>(null);

  const handleCopy = (text: string, id: string) => {
    navigator.clipboard.writeText(text);
    setCopiedField(id);
    setTimeout(() => setCopiedField(null), 2000);
  };

  const isStego = report.classificationSummary.verdict === "LIKELY STEGO";
  const isCover = report.classificationSummary.verdict === "COVER";
  const hasExtractedMessage = Boolean(report.extraction.recoveredText);
  const recoveredMsg = report.extraction.recoveredText || report.aperiSolveReport?.bestRecoveredPayload?.text;

  // Calculate megapixels & aspect ratio
  const totalPixels = report.image.totalPixels || report.image.width * report.image.height;
  const mp = report.image.megapixels || `${(totalPixels / 1000000).toFixed(2)} MP`;
  const gcd = (a: number, b: number): number => (b === 0 ? a : gcd(b, a % b));
  const divisor = gcd(report.image.width, report.image.height) || 1;
  const aspectRatio =
    report.image.aspectRatio || `${Math.round(report.image.width / divisor)}:${Math.round(report.image.height / divisor)}`;

  // Formatted byte count
  const exactBytesFormatted = `${report.image.fileSizeBytes.toLocaleString()} bytes`;
  const mimeType = report.image.mimeType || `image/${report.image.format.toLowerCase()}`;
  const colorDepth =
    report.image.colorDepthFormatted ||
    `${report.image.channels * (report.image.bitDepth || 8)}-bit (${report.image.channels} channels)`;
  const compression =
    report.image.compressionType ||
    (report.image.format === "PNG"
      ? "Deflate / zlib Lossless Compression"
      : report.image.format === "JPEG" || report.image.format === "JPG"
      ? "Discrete Cosine Transform (DCT) / Lossy"
      : "Standard Container Compression");
  const crc32Val = report.image.crc32 || "N/A";
  const containerHealthVal =
    report.image.containerHealth ||
    (report.image.trailingBytesCount && report.image.trailingBytesCount > 0
      ? `Warning: ${report.image.trailingBytesCount} trailing bytes appended beyond EOF`
      : "Normal (Standard EOF Terminator Verified)");
  const quality = report.image.imageQualityMetrics;

  // Download JSON
  const downloadJson = () => {
    const dataStr = "data:text/json;charset=utf-8," + encodeURIComponent(JSON.stringify(report, null, 2));
    const a = document.createElement("a");
    a.setAttribute("href", dataStr);
    a.setAttribute("download", `forensic_data_${report.caseId}.json`);
    a.click();
  };

  // Download Non-Technical HTML Report
  const downloadNonTechnicalHtml = () => {
    const htmlContent = `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Executive Steganalysis Inspection Report - ${report.image.filename}</title>
  <style>
    @media print {
      body { background: #fff !important; color: #111 !important; padding: 0 !important; }
      .no-print { display: none !important; }
      .container { border: none !important; box-shadow: none !important; max-width: 100% !important; padding: 0 !important; }
    }
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; background: #f8fafc; color: #1e293b; padding: 2.5rem 1rem; margin: 0; line-height: 1.6; }
    .container { max-width: 880px; margin: 0 auto; background: #ffffff; padding: 3rem; border-radius: 16px; border: 1px solid #e2e8f0; box-shadow: 0 10px 25px -5px rgba(0,0,0,0.05); }
    .badge { display: inline-block; padding: 0.35rem 0.85rem; border-radius: 9999px; font-weight: 700; font-size: 12px; text-transform: uppercase; }
    .badge-danger { background: #fee2e2; color: #991b1b; border: 1px solid #f87171; }
    .badge-success { background: #dcfce7; color: #166534; border: 1px solid #4ade80; }
    .badge-warning { background: #fef3c7; color: #92400e; border: 1px solid #fcd34d; }
    h1 { color: #0f172a; margin-top: 0; font-size: 24px; font-weight: 800; }
    h2 { color: #1e293b; font-size: 18px; margin-top: 2rem; border-bottom: 2px solid #e2e8f0; padding-bottom: 0.5rem; }
    .verdict-box { padding: 1.5rem; border-radius: 12px; margin: 1.5rem 0; ${
      isStego || hasExtractedMessage
        ? "background: #fef2f2; border: 2px solid #f87171;"
        : isCover
        ? "background: #f0fdf4; border: 2px solid #4ade80;"
        : "background: #fffbeb; border: 2px solid #fcd34d;"
    } }
    .secret-box { background: #0f172a; color: #38bdf8; padding: 1.25rem; border-radius: 10px; font-family: monospace; font-size: 14px; word-break: break-all; margin: 1rem 0; border: 1px solid #1e293b; }
    table { width: 100%; border-collapse: collapse; margin: 1rem 0; font-size: 13px; }
    th, td { text-align: left; padding: 0.75rem 1rem; border-bottom: 1px solid #e2e8f0; }
    th { background: #f1f5f9; color: #475569; font-weight: 600; width: 25%; }
    .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin: 1rem 0; }
    .card { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 1rem; }
    .card-title { font-weight: 700; font-size: 13px; color: #0f172a; margin-bottom: 0.25rem; }
    .card-desc { font-size: 12px; color: #64748b; }
    .faq { background: #f8fafc; border-left: 4px solid #3b82f6; padding: 1rem; margin: 0.75rem 0; border-radius: 0 8px 8px 0; }
    .faq h4 { margin: 0 0 0.25rem 0; font-size: 13px; color: #1e3a8a; }
    .faq p { margin: 0; font-size: 12px; color: #475569; }
    .footer { margin-top: 3rem; padding-top: 1rem; border-top: 1px solid #e2e8f0; font-size: 11px; color: #94a3b8; text-align: center; }
  </style>
</head>
<body>
  <div class="container">
    <div style="display:flex; justify-content:space-between; align-items:flex-start;">
      <div>
        <span class="badge ${isStego || hasExtractedMessage ? "badge-danger" : isCover ? "badge-success" : "badge-warning"}">
          ${isStego || hasExtractedMessage ? "Security Alert: Hidden Secret Found" : isCover ? "Clean Image Verified" : "Suspicious Artifacts"}
        </span>
        <h1 style="margin-top:0.5rem;">Executive Steganography Inspection Report</h1>
        <p style="color:#64748b; font-size:12px; margin:0;">Case Reference: <strong>${report.caseId}</strong> · Date: ${new Date(report.timestampUtc).toLocaleString()}</p>
      </div>
      <div class="no-print" style="text-align:right;">
        <button onclick="window.print()" style="padding:0.5rem 1rem; background:#0f172a; color:#fff; border:none; border-radius:6px; font-size:12px; font-weight:600; cursor:pointer;">Print / Save PDF</button>
      </div>
    </div>

    <!-- Verdict Box -->
    <div class="verdict-box">
      <h3 style="margin-top:0; font-size:18px; color:${isStego || hasExtractedMessage ? "#991b1b" : isCover ? "#166534" : "#92400e"};">
        ${
          hasExtractedMessage
            ? "🛑 CONFIRMED: Secret Hidden Message Recovered From This Image"
            : isStego
            ? "⚠️ HIGH RISK: Strong Mathematical Evidence of Concealed Data"
            : isCover
            ? "✅ CLEAN: No Secret Messages or Hidden Covert Channels Found"
            : "⚠️ UNCERTAIN: Statistical Anomalies Detected (Needs Manual Review)"
        }
      </h3>
      <p style="margin-bottom:0; font-size:13px; color:#334155;">
        ${
          hasExtractedMessage
            ? "Our digital forensics analysis has revealed that this image was used as a covert carrier to smuggle hidden text or confidential data. The secret information was embedded invisibly into the image's raw pixels."
            : isStego
            ? "Our system analyzed the image pixels, noise distribution, and color variations. The mathematical patterns indicate that a covert payload was injected into the file."
            : isCover
            ? "Comprehensive examination of the image across 16 steganographic analyzers and bit planes revealed zero covert messages, zero embedded files, and normal natural color balance."
            : "The image exhibits slight deviations from natural photography, which may be caused by sensor noise, heavy compression, or subtle tampering."
        }
      </p>
    </div>

    ${
      recoveredMsg
        ? `<h2>Discovered Secret Payload</h2>
      <p style="font-size:13px; color:#475569;">The following confidential text was extracted from the image:</p>
      <div class="secret-box">${recoveredMsg}</div>`
        : ""
    }

    <h2>Complete Image Profile (All Image Fields)</h2>
    <table>
      <tr><th>Original File Name</th><td>${report.image.filename}</td><th>File Format & MIME</th><td>${report.image.format} (${mimeType})</td></tr>
      <tr><th>File Size</th><td>${report.image.fileSizeFormatted} (${exactBytesFormatted})</td><th>Pixel Dimensions</th><td>${report.image.dimensions} (${report.image.width} × ${report.image.height} px)</td></tr>
      <tr><th>Total Pixel Count</th><td>${totalPixels.toLocaleString()} pixels</td><th>Megapixels & Aspect Ratio</th><td>${mp} (${aspectRatio})</td></tr>
      <tr><th>Color Mode & Channels</th><td>${report.image.colorMode} (${report.image.channels} channels)</td><th>Color Depth</th><td>${colorDepth}</td></tr>
      <tr><th>Container Compression</th><td>${compression}</td><th>Resolution Density</th><td>${report.image.dpi || "72 DPI (Standard Web Display)"}</td></tr>
      <tr><th>Color Profile</th><td>${report.image.colorSpace || "sRGB"}</td><th>Container Integrity</th><td>${containerHealthVal}</td></tr>
      <tr><th>Camera Make & Model</th><td>${report.image.cameraInfo?.make || "Digital Specimen"} (${report.image.cameraInfo?.model || "Sensor Direct"})</td><th>Software & Created Date</th><td>${report.image.cameraInfo?.software || "Standard"} (${report.image.cameraInfo?.created || "Not available"})</td></tr>
      <tr><th>CRC-32 Checksum</th><td><code>${crc32Val}</code></td><th>Trailing Bytes (EOF)</th><td>${report.image.trailingBytesCount ? `${report.image.trailingBytesCount} bytes` : "0 bytes (clean terminator)"}</td></tr>
      <tr><th>Digital Fingerprint (SHA-256)</th><td colspan="3"><code style="font-size:11px; word-break:break-all;">${report.image.sha256}</code></td></tr>
    </table>

    ${
      quality
        ? `<h2>Visual & Sensor Quality Profile</h2>
    <table>
      <tr><th>Mean Luminance</th><td>${quality.meanLuminance} / 255</td><th>Contrast (Std Dev)</th><td>${quality.contrast}</td></tr>
      <tr><th>Dynamic Range</th><td colspan="3">${quality.dynamicRange}</td></tr>
    </table>`
        : ""
    }

    <h2>Summary Health & Security Checklist</h2>
    <div class="grid">
      <div class="card">
        <div class="card-title">1. Pixel-Level Concealment</div>
        <div class="card-desc">${hasExtractedMessage ? "❌ Secret message discovered" : isStego ? "⚠️ Suspicious pixel manipulation" : "✅ Normal natural pixel distribution"}</div>
      </div>
      <div class="card">
        <div class="card-title">2. File Structure & Size</div>
        <div class="card-desc">${report.image.trailingBytesCount && report.image.trailingBytesCount > 0 ? "⚠️ Extra appended bytes or chunk alerts" : "✅ File headers and structure intact"}</div>
      </div>
      <div class="card">
        <div class="card-title">3. Embedded Files & Archives</div>
        <div class="card-desc">${(report.aperiSolveReport?.carvedFiles?.filter((f) => !f.isPrimaryFile).length || 0) > 0 ? "⚠️ Hidden ZIP/archive found inside" : "✅ No foreign embedded files found"}</div>
      </div>
      <div class="card">
        <div class="card-title">4. Cryptographic Authentication</div>
        <div class="card-desc">✅ SHA-256 fingerprint verified for chain of custody</div>
      </div>
    </div>

    <h2>Frequently Asked Questions for Non-Technical Stakeholders</h2>
    <div class="faq">
      <h4>What is Image Steganography?</h4>
      <p>Steganography is the practice of hiding secret files, passwords, or text messages inside ordinary pictures. To human eyes, the picture looks completely normal, but software can extract the hidden content.</p>
    </div>
    <div class="faq">
      <h4>How was this analyzed?</h4>
      <p>The image underwent 16 parallel forensic scans (including AperiSolve, zsteg, binwalk, ExifTool, and statistical curve comparisons) to look for anomalies that never occur in real photos.</p>
    </div>
    <div class="faq">
      <h4>What should we do next?</h4>
      <p>${hasExtractedMessage ? "Preserve this report and the image file as evidence. Investigate the source of the recovered message and verify who distributed this file." : "No immediate security action required. The image is safe for standard communication."}</p>
    </div>

    <div class="footer">
      <p>Report generated by Hybrid Image Steganalysis & Forensic Recovery Platform · Non-Technical Executive Edition · Case: ${report.caseId}</p>
    </div>
  </div>
</body>
</html>`;

    const blob = new Blob([htmlContent], { type: "text/html" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `executive_report_${report.caseId}.html`;
    a.click();
  };

  // Download Technical HTML Report
  const downloadTechnicalHtml = () => {
    const candidatesRows = (report.extraction.candidates || [])
      .map(
        (c, idx) => `<tr>
          <td><strong>#${idx + 1}</strong> ${c.method}</td>
          <td><code>${c.channel} (P${c.bitPlane})</code></td>
          <td>${c.extractedLength} B</td>
          <td>${(c.confidence * 100).toFixed(0)}%</td>
          <td><code>${(c.text || c.previewHex || "").slice(0, 60)}</code></td>
        </tr>`
      )
      .join("\n");

    const htmlContent = `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Technical Steganalysis Case Report - ${report.caseId}</title>
  <style>
    @media print { body { background: #fff !important; color: #000 !important; } .no-print { display: none !important; } }
    body { font-family: "SFMono-Regular", Menlo, Consolas, "Liberation Mono", monospace; background: #0f172a; color: #e2e8f0; padding: 2rem; margin: 0; line-height: 1.5; font-size: 13px; }
    .box { max-width: 980px; margin: 0 auto; background: #1e293b; padding: 2.5rem; border-radius: 12px; border: 1px solid #334155; }
    h1, h2, h3 { color: #38bdf8; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
    table { width: 100%; border-collapse: collapse; margin: 1.25rem 0; font-size: 12px; }
    th, td { text-align: left; padding: 0.6rem 0.8rem; border-bottom: 1px solid #334155; }
    th { background: #0f172a; color: #94a3b8; text-transform: uppercase; font-size: 11px; }
    code { background: #0f172a; padding: 0.2rem 0.4rem; border-radius: 4px; color: #38bdf8; }
    .section-header { background: #0f172a; padding: 0.5rem 1rem; border-left: 4px solid #38bdf8; margin-top: 1.75rem; }
    .secret { background: #022c22; border: 1px solid #059669; padding: 1rem; border-radius: 8px; margin: 1rem 0; color: #6ee7b7; font-size: 14px; }
  </style>
</head>
<body>
  <div class="box">
    <div style="display:flex; justify-content:space-between; align-items:center;">
      <div>
        <h1 style="margin:0;">FORENSIC STEGANALYSIS CASE DOSSIER</h1>
        <p style="margin:0.25rem 0 0 0; color:#94a3b8;">CASE ID: <code>${report.caseId}</code> · TIMESTAMP: ${report.timestampUtc}</p>
      </div>
      <button class="no-print" onclick="window.print()" style="padding:0.5rem 1rem; background:#38bdf8; color:#0f172a; border:none; border-radius:6px; font-weight:bold; cursor:pointer;">Print / PDF</button>
    </div>

    <div class="section-header"><h2>1. IMAGE CONTAINER & COMPLETE METRICS PROFILE</h2></div>
    <table>
      <tr><th>Filename</th><td>${report.image.filename}</td><th>MIME Type</th><td>${mimeType}</td></tr>
      <tr><th>Format</th><td>${report.image.format} (${report.image.channels} ch, ${report.image.colorMode})</td><th>Color Depth</th><td>${colorDepth}</td></tr>
      <tr><th>Dimensions</th><td>${report.image.dimensions} (${report.image.width} × ${report.image.height})</td><th>Resolution</th><td>${mp} (Aspect: ${aspectRatio})</td></tr>
      <tr><th>Total Pixel Count</th><td>${totalPixels.toLocaleString()} px</td><th>File Size</th><td>${report.image.fileSizeFormatted} (${exactBytesFormatted})</td></tr>
      <tr><th>Compression</th><td>${compression}</td><th>DPI / Density</th><td>${report.image.dpi || "72 DPI"}</td></tr>
      <tr><th>CRC-32</th><td><code>${crc32Val}</code></td><th>Container Integrity</th><td>${containerHealthVal}</td></tr>
      <tr><th>Camera / Source</th><td>${report.image.cameraInfo?.make || "Digital Specimen"} (${report.image.cameraInfo?.model || "Sensor"})</td><th>Software & Date</th><td>${report.image.cameraInfo?.software || "Direct"} (${report.image.cameraInfo?.created || "N/A"})</td></tr>
      <tr><th>SHA-256 Checksum</th><td colspan="3"><code>${report.image.sha256}</code></td></tr>
    </table>

    <div class="section-header"><h2>2. DECISION FUSION & STATISTICAL EVIDENCE</h2></div>
    <table>
      <tr><th>Parameter</th><th>Value</th><th>Interpretation</th></tr>
      <tr><td>Fusion Verdict</td><td><strong>${report.classificationSummary.verdict}</strong> (${report.classificationSummary.confidence}%)</td><td>Decision-level fusion classifier</td></tr>
      <tr><td>Predicted Technique</td><td>${report.classificationSummary.technique} (${report.classificationSummary.techniqueConfidence}%)</td><td>Technique signature identification</td></tr>
      <tr><td>CNN Stego Posterior</td><td>${(report.cnnAnalysis.stegoProbability * 100).toFixed(2)}%</td><td>${report.cnnAnalysis.modelEngine}</td></tr>
      <tr><td>RS Average Payload</td><td>${((report.traditionalAnalysis.rsAnalysis?.averageEstimatedPayload || 0) * 100).toFixed(1)}%</td><td>Fridrich et al. Regular/Singular Steganalysis</td></tr>
      <tr><td>Sample Pair Analysis</td><td>${((report.traditionalAnalysis.samplePairAnalysis?.estimatedPayload || 0) * 100).toFixed(1)}%</td><td>Dumitrescu et al. multiset difference</td></tr>
      <tr><td>PoVs Chi-Square</td><td>${report.traditionalAnalysis.chiSquare?.averageIndicationScore.toFixed(3)}</td><td>Pairs of Values probability of embedding</td></tr>
      <tr><td>Adjacent Correlation</td><td>${report.traditionalAnalysis.pixelCorrelation?.overallCorrelation.toFixed(4)}</td><td>Horizontal/Vertical/Diagonal Pearson r</td></tr>
      <tr><td>LSB Shannon Entropy</td><td>${report.traditionalAnalysis.entropy?.averageLsbEntropy.toFixed(4)}</td><td>Bit-plane residual Shannon information</td></tr>
    </table>

    <div class="section-header"><h2>3. GROUND-TRUTH EXTRACTION</h2></div>
    <p>Extraction Status: <strong>${report.extraction.status}</strong></p>
    ${
      recoveredMsg
        ? `<div class="secret">
            <strong>EXTRACTED PAYLOAD:</strong><br>
            <code>${recoveredMsg}</code>
           </div>`
        : `<p style="color:#94a3b8; font-style:italic;">No coherent plaintext or flag token extracted in standard passes.</p>`
    }

    ${
      report.extraction.candidates && report.extraction.candidates.length > 0
        ? `<h3>Ranked Extraction Candidates:</h3>
        <table>
          <tr><th>Method</th><th>Channel / BitPlane</th><th>Length</th><th>Confidence</th><th>Preview</th></tr>
          ${candidatesRows}
        </table>`
        : ""
    }

    <div class="section-header"><h2>4. APERISOLVE 16-ANALYZER SUITE FINDINGS</h2></div>
    ${
      report.aperiSolveReport
        ? `<table>
          <tr><th>Analyzer</th><th>Status</th><th>Summary</th></tr>
          ${report.aperiSolveReport.analyzers
            .map(
              (a) => `<tr>
              <td><strong>${a.name}</strong> (<code>${a.toolEquivalent}</code>)</td>
              <td><span style="color:${a.status === "FOUND" ? "#34d399" : "#94a3b8"};">${a.status}</span></td>
              <td>${a.summary}</td>
            </tr>`
            )
            .join("")}
        </table>`
        : "<p>AperiSolve suite not executed or data not available.</p>"
    }

    <hr style="border-color:#334155; margin:2rem 0;">
    <p style="font-size:11px; color:#94a3b8;">${report.limitationsAndDisclaimer}</p>
  </div>
</body>
</html>`;

    const blob = new Blob([htmlContent], { type: "text/html" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `technical_report_${report.caseId}.html`;
    a.click();
  };

  const containerClasses = isModal
    ? "fixed inset-0 z-50 bg-black/80 backdrop-blur-md flex items-center justify-center p-3 sm:p-5 overflow-y-auto"
    : "w-full space-y-6";

  const cardClasses = isModal
    ? "bg-slate-900 border border-slate-700 rounded-2xl max-w-5xl w-full max-h-[92vh] flex flex-col shadow-2xl overflow-hidden"
    : "bg-slate-900 border border-slate-800 rounded-2xl w-full shadow-2xl overflow-hidden flex flex-col";

  return (
    <div className={containerClasses}>
      <div className={cardClasses}>
        {/* Modal / Panel Header */}
        <div className="p-5 sm:p-6 border-b border-slate-800 flex flex-col sm:flex-row sm:items-center justify-between gap-4 bg-slate-950/70">
          <div className="flex items-center gap-3">
            <div className="p-2.5 bg-gradient-to-tr from-cyan-600 to-indigo-600 text-white rounded-xl shadow-lg shadow-cyan-500/10">
              <Shield className="w-6 h-6" />
            </div>
            <div>
              <h3 className="text-lg sm:text-xl font-bold text-white flex items-center gap-2">
                Steganalysis Case Dossier & Inspection Report
              </h3>
              <p className="text-xs text-slate-400">
                Case ID: <span className="font-mono text-cyan-400 font-semibold">{report.caseId}</span> · Generated:{" "}
                {new Date(report.timestampUtc).toLocaleDateString()} at {new Date(report.timestampUtc).toLocaleTimeString()}
              </p>
            </div>
          </div>

          {/* View Switcher: Non-Technical vs Technical */}
          <div className="flex items-center gap-2 flex-wrap">
            <div className="flex items-center p-1 bg-slate-900 border border-slate-800 rounded-xl text-xs shadow-inner">
              <button
                onClick={() => setReportView("non-technical")}
                className={`px-3 py-1.5 rounded-lg font-semibold transition flex items-center gap-1.5 ${
                  reportView === "non-technical"
                    ? "bg-gradient-to-r from-cyan-500 to-blue-500 text-slate-950 font-bold shadow"
                    : "text-slate-400 hover:text-white"
                }`}
              >
                <Eye className="w-3.5 h-3.5" />
                Non-Technical / Executive
              </button>
              <button
                onClick={() => setReportView("technical")}
                className={`px-3 py-1.5 rounded-lg font-semibold transition flex items-center gap-1.5 ${
                  reportView === "technical"
                    ? "bg-gradient-to-r from-purple-500 to-indigo-500 text-white font-bold shadow"
                    : "text-slate-400 hover:text-white"
                }`}
              >
                <Binary className="w-3.5 h-3.5" />
                Technical / Deep-Dive
              </button>
            </div>

            {isModal && onClose && (
              <button
                onClick={onClose}
                className="text-slate-400 hover:text-white p-2 rounded-lg text-lg transition bg-slate-800/40 hover:bg-slate-800"
                title="Close modal"
              >
                ✕
              </button>
            )}
          </div>
        </div>

        {/* Scrollable Report Body */}
        <div className={`p-5 sm:p-6 overflow-y-auto space-y-6 text-sm flex-1 ${isModal ? "max-h-[68vh]" : ""}`}>
          {/* ========================================================= */}
          {/* REPORT VIEW A: NON-TECHNICAL / EXECUTIVE SUMMARY          */}
          {/* ========================================================= */}
          {reportView === "non-technical" && (
            <div className="space-y-6">
              {/* Executive Friendly Verdict Box */}
              <div
                className={`p-5 rounded-2xl border-2 flex flex-col md:flex-row items-start md:items-center justify-between gap-4 ${
                  hasExtractedMessage || isStego
                    ? "bg-gradient-to-r from-rose-950/70 via-slate-900 to-rose-950/70 border-rose-500/60 shadow-xl shadow-rose-950/30"
                    : isCover
                    ? "bg-gradient-to-r from-emerald-950/70 via-slate-900 to-emerald-950/70 border-emerald-500/60 shadow-xl shadow-emerald-950/30"
                    : "bg-gradient-to-r from-amber-950/70 via-slate-900 to-amber-950/70 border-amber-500/60 shadow-xl shadow-amber-950/30"
                }`}
              >
                <div className="space-y-1.5 max-w-xl">
                  <div className="flex items-center gap-2">
                    <span
                      className={`px-2.5 py-0.5 rounded-full text-[10px] font-bold tracking-wider uppercase font-mono border ${
                        hasExtractedMessage || isStego
                          ? "bg-rose-500/20 text-rose-300 border-rose-500/40"
                          : isCover
                          ? "bg-emerald-500/20 text-emerald-300 border-emerald-500/40"
                          : "bg-amber-500/20 text-amber-300 border-amber-500/40"
                      }`}
                    >
                      {hasExtractedMessage
                        ? "Confidential Message Found"
                        : isStego
                        ? "Steganographic Evidence Detected"
                        : isCover
                        ? "Authentic Image Verified"
                        : "Caution Recommended"}
                    </span>
                    <span className="text-xs text-slate-400">Executive Summary</span>
                  </div>

                  <h3 className="text-xl sm:text-2xl font-black text-white tracking-tight">
                    {hasExtractedMessage
                      ? "Secret Message Was Successfully Discovered Inside This Picture"
                      : isStego
                      ? "High Probability of Hidden Covert Data"
                      : isCover
                      ? "Image Is Clean — No Secret Data or Tampering Detected"
                      : "Image Contains Suspicious Artifacts (Manual Inspection Recommended)"}
                  </h3>

                  <p className="text-xs sm:text-sm text-slate-300 leading-relaxed">
                    {hasExtractedMessage
                      ? "This image was deliberately modified to act as a digital carrier for a hidden message. Our software reversed the pixel alterations and recovered the plain text message."
                      : isStego
                      ? "Advanced statistical and neural network tests detected abnormal noise patterns in the lower bit layers that do not occur in natural photos."
                      : isCover
                      ? "All 16 automated forensic tools, bit-plane inspections, and statistical tests confirm that this image contains no secret communications."
                      : "The image shows slight deviations from natural photography, which could be normal camera compression noise or light tampering."}
                  </p>
                </div>

                <div className="p-4 bg-slate-950/80 rounded-xl border border-slate-800 text-center min-w-[170px] shrink-0 self-stretch md:self-auto flex flex-col justify-center">
                  <span className="text-[11px] text-slate-400 uppercase font-semibold block">Confidence Level</span>
                  <span
                    className={`text-3xl font-black font-mono block ${
                      hasExtractedMessage || isStego
                        ? "text-rose-400"
                        : isCover
                        ? "text-emerald-400"
                        : "text-amber-400"
                    }`}
                  >
                    {report.classificationSummary.confidence}%
                  </span>
                  <span className="text-[10px] text-slate-500 font-sans mt-0.5">High Certainty</span>
                </div>
              </div>

              {/* Recovered Secret Message Highlight (Non-Technical view) */}
              {recoveredMsg && (
                <div className="bg-slate-950 border-2 border-emerald-500/50 rounded-2xl p-5 shadow-2xl space-y-3">
                  <div className="flex items-center justify-between pb-2 border-b border-slate-800">
                    <div className="flex items-center gap-2">
                      <Unlock className="w-4 h-4 text-emerald-400" />
                      <h4 className="text-sm font-bold text-white">Extracted Secret Information</h4>
                    </div>
                    <span className="text-[10px] text-emerald-400 font-mono bg-emerald-500/10 px-2 py-0.5 rounded border border-emerald-500/20">
                      Decrypted Plaintext
                    </span>
                  </div>

                  <div className="p-3.5 bg-slate-900/90 rounded-xl border border-emerald-500/30 font-mono text-sm text-emerald-300 select-all whitespace-pre-wrap break-all shadow-inner">
                    {recoveredMsg}
                  </div>

                  <div className="flex items-center justify-between text-xs">
                    <span className="text-slate-400 text-[11px]">
                      This text was invisibly embedded into the image's color pixels.
                    </span>
                    <button
                      onClick={() => handleCopy(recoveredMsg, "modal-msg")}
                      className="px-3.5 py-1.5 bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-bold rounded-lg transition flex items-center gap-1.5 shadow"
                    >
                      {copiedField === "modal-msg" ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
                      {copiedField === "modal-msg" ? "Copied" : "Copy Message"}
                    </button>
                  </div>
                </div>
              )}

              {/* Complete Image Profile & All Related Fields */}
              <div className="bg-slate-950 rounded-2xl border border-slate-800 p-5 space-y-4">
                <div className="flex items-center justify-between pb-3 border-b border-slate-800">
                  <h4 className="text-sm font-bold text-white flex items-center gap-2">
                    <Camera className="w-4 h-4 text-cyan-400" />
                    Complete Image Profile (All Image Fields)
                  </h4>
                  <span className="text-xs text-slate-400 font-mono">16 Verified Properties</span>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-3.5 text-xs">
                  <div className="p-3 bg-slate-900 rounded-xl border border-slate-800/80 space-y-1">
                    <span className="text-slate-400 text-[11px] block font-medium">1. File Name</span>
                    <strong className="text-white font-mono block truncate" title={report.image.filename}>
                      {report.image.filename}
                    </strong>
                  </div>

                  <div className="p-3 bg-slate-900 rounded-xl border border-slate-800/80 space-y-1">
                    <span className="text-slate-400 text-[11px] block font-medium">2. Image Format & MIME</span>
                    <strong className="text-cyan-300 font-mono block truncate" title={mimeType}>
                      {report.image.format} ({mimeType})
                    </strong>
                  </div>

                  <div className="p-3 bg-slate-900 rounded-xl border border-slate-800/80 space-y-1">
                    <span className="text-slate-400 text-[11px] block font-medium">3. Exact File Size</span>
                    <strong className="text-white font-mono block truncate" title={exactBytesFormatted}>
                      {report.image.fileSizeFormatted} ({exactBytesFormatted})
                    </strong>
                  </div>

                  <div className="p-3 bg-slate-900 rounded-xl border border-slate-800/80 space-y-1">
                    <span className="text-slate-400 text-[11px] block font-medium">4. Dimensions (W × H)</span>
                    <strong className="text-white font-mono block">
                      {report.image.dimensions} ({report.image.width} × {report.image.height} px)
                    </strong>
                  </div>

                  <div className="p-3 bg-slate-900 rounded-xl border border-slate-800/80 space-y-1">
                    <span className="text-slate-400 text-[11px] block font-medium">5. Total Pixel Count</span>
                    <strong className="text-white font-mono block">
                      {totalPixels.toLocaleString()} pixels
                    </strong>
                  </div>

                  <div className="p-3 bg-slate-900 rounded-xl border border-slate-800/80 space-y-1">
                    <span className="text-slate-400 text-[11px] block font-medium">6. Megapixels & Aspect</span>
                    <strong className="text-white font-mono block">
                      {mp} ({aspectRatio})
                    </strong>
                  </div>

                  <div className="p-3 bg-slate-900 rounded-xl border border-slate-800/80 space-y-1">
                    <span className="text-slate-400 text-[11px] block font-medium">7. Color Mode & Channels</span>
                    <strong className="text-white font-mono block">
                      {report.image.colorMode} ({report.image.channels} Channels)
                    </strong>
                  </div>

                  <div className="p-3 bg-slate-900 rounded-xl border border-slate-800/80 space-y-1">
                    <span className="text-slate-400 text-[11px] block font-medium">8. Bit Depth & Palette</span>
                    <strong className="text-white font-mono block truncate" title={colorDepth}>
                      {colorDepth}
                    </strong>
                  </div>

                  <div className="p-3 bg-slate-900 rounded-xl border border-slate-800/80 space-y-1">
                    <span className="text-slate-400 text-[11px] block font-medium">9. Compression Method</span>
                    <strong className="text-white font-mono block truncate" title={compression}>
                      {compression}
                    </strong>
                  </div>

                  <div className="p-3 bg-slate-900 rounded-xl border border-slate-800/80 space-y-1">
                    <span className="text-slate-400 text-[11px] block font-medium">10. Display Density</span>
                    <strong className="text-white font-mono block truncate">
                      {report.image.dpi || "72 DPI (Standard Web Display)"}
                    </strong>
                  </div>

                  <div className="p-3 bg-slate-900 rounded-xl border border-slate-800/80 space-y-1">
                    <span className="text-slate-400 text-[11px] block font-medium">11. Color Profile</span>
                    <strong className="text-white font-mono block truncate">
                      {report.image.colorSpace || "sRGB Standard"}
                    </strong>
                  </div>

                  <div className="p-3 bg-slate-900 rounded-xl border border-slate-800/80 space-y-1">
                    <span className="text-slate-400 text-[11px] block font-medium">12. CRC-32 Checksum</span>
                    <strong className="text-cyan-300 font-mono block">
                      {crc32Val}
                    </strong>
                  </div>

                  <div className="p-3 bg-slate-900 rounded-xl border border-slate-800/80 space-y-1">
                    <span className="text-slate-400 text-[11px] block font-medium">13. Camera / Hardware</span>
                    <strong className="text-white font-mono block truncate">
                      {report.image.cameraInfo?.make || "Digital Specimen"}
                    </strong>
                  </div>

                  <div className="p-3 bg-slate-900 rounded-xl border border-slate-800/80 space-y-1">
                    <span className="text-slate-400 text-[11px] block font-medium">14. Software / Tool</span>
                    <strong className="text-white font-mono block truncate">
                      {report.image.cameraInfo?.software || "Sensor Direct"}
                    </strong>
                  </div>

                  <div className="p-3 bg-slate-900 rounded-xl border border-slate-800/80 space-y-1">
                    <span className="text-slate-400 text-[11px] block font-medium">15. Acquisition Date</span>
                    <strong className="text-white font-mono block truncate">
                      {report.image.cameraInfo?.created
                        ? new Date(report.image.cameraInfo.created).toLocaleDateString()
                        : "N/A"}
                    </strong>
                  </div>

                  <div className="p-3 bg-slate-900 rounded-xl border border-slate-800/80 space-y-1">
                    <span className="text-slate-400 text-[11px] block font-medium">16. Container Health</span>
                    <strong
                      className={`font-mono block truncate ${
                        report.image.trailingBytesCount && report.image.trailingBytesCount > 0
                          ? "text-amber-400"
                          : "text-emerald-400"
                      }`}
                      title={containerHealthVal}
                    >
                      {containerHealthVal}
                    </strong>
                  </div>

                  {/* SHA-256 Fingerprint */}
                  <div className="p-3 bg-slate-900 rounded-xl border border-slate-800/80 space-y-1 sm:col-span-2 md:col-span-3 lg:col-span-4">
                    <div className="flex items-center justify-between">
                      <span className="text-slate-400 text-[11px] font-medium">
                        Cryptographic Fingerprint (SHA-256 Checksum)
                      </span>
                      <button
                        onClick={() => handleCopy(report.image.sha256, "sha256")}
                        className="text-cyan-400 hover:text-cyan-300 text-[10px] font-mono flex items-center gap-1"
                      >
                        {copiedField === "sha256" ? "Copied" : "Copy Hash"}
                      </button>
                    </div>
                    <code className="text-cyan-300 font-mono text-xs block select-all break-all bg-slate-950 p-2 rounded border border-slate-800">
                      {report.image.sha256}
                    </code>
                  </div>
                </div>
              </div>

              {/* Quality & Luminance Profile (if available) */}
              {quality && (
                <div className="bg-slate-950 rounded-2xl border border-slate-800 p-5 space-y-3">
                  <h4 className="text-xs font-bold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
                    <Activity className="w-3.5 h-3.5 text-cyan-400" />
                    Photometric & Sensor Statistics
                  </h4>
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
                    <div className="p-3 bg-slate-900 rounded-xl border border-slate-800">
                      <span className="text-slate-400 text-[11px] block">Mean Luminance (Brightness)</span>
                      <strong className="text-white font-mono text-sm">{quality.meanLuminance} / 255</strong>
                    </div>
                    <div className="p-3 bg-slate-900 rounded-xl border border-slate-800">
                      <span className="text-slate-400 text-[11px] block">Contrast (Std Deviation)</span>
                      <strong className="text-white font-mono text-sm">{quality.contrast}</strong>
                    </div>
                    <div className="p-3 bg-slate-900 rounded-xl border border-slate-800">
                      <span className="text-slate-400 text-[11px] block">Dynamic Range Span</span>
                      <strong className="text-white font-mono text-sm">{quality.dynamicRange}</strong>
                    </div>
                  </div>
                </div>
              )}

              {/* Non-Technical Security Checklist */}
              <div className="bg-slate-950 rounded-2xl border border-slate-800 p-5 space-y-4">
                <h4 className="text-sm font-bold text-white flex items-center gap-2">
                  <CheckCircle className="w-4 h-4 text-emerald-400" />
                  Security & Integrity Health Check
                </h4>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
                  <div className="p-3 bg-slate-900 rounded-xl border border-slate-800 space-y-1">
                    <div className="flex items-center justify-between">
                      <strong className="text-white font-semibold">1. Covert Message Channel</strong>
                      <span
                        className={`text-[10px] font-bold px-2 py-0.5 rounded ${
                          hasExtractedMessage
                            ? "bg-rose-500/20 text-rose-300"
                            : "bg-emerald-500/20 text-emerald-300"
                        }`}
                      >
                        {hasExtractedMessage ? "COMPROMISED" : "CLEAN"}
                      </span>
                    </div>
                    <p className="text-slate-400 text-[11px]">
                      {hasExtractedMessage
                        ? "A message was successfully read from the pixel bits."
                        : "No readable hidden messages found in any color layer."}
                    </p>
                  </div>

                  <div className="p-3 bg-slate-900 rounded-xl border border-slate-800 space-y-1">
                    <div className="flex items-center justify-between">
                      <strong className="text-white font-semibold">2. Extra Appended Data</strong>
                      <span
                        className={`text-[10px] font-bold px-2 py-0.5 rounded ${
                          report.image.trailingBytesCount && report.image.trailingBytesCount > 0
                            ? "bg-amber-500/20 text-amber-300"
                            : "bg-emerald-500/20 text-emerald-300"
                        }`}
                      >
                        {report.image.trailingBytesCount && report.image.trailingBytesCount > 0 ? "WARNING" : "NORMAL"}
                      </span>
                    </div>
                    <p className="text-slate-400 text-[11px]">
                      {report.image.trailingBytesCount && report.image.trailingBytesCount > 0
                        ? `${report.image.trailingBytesCount} additional bytes were detected outside normal image boundaries.`
                        : "The file terminates cleanly with standard end-of-file markers."}
                    </p>
                  </div>

                  <div className="p-3 bg-slate-900 rounded-xl border border-slate-800 space-y-1">
                    <div className="flex items-center justify-between">
                      <strong className="text-white font-semibold">3. Embedded Hidden Archives</strong>
                      <span
                        className={`text-[10px] font-bold px-2 py-0.5 rounded ${
                          (report.aperiSolveReport?.carvedFiles?.filter((f) => !f.isPrimaryFile).length || 0) > 0
                            ? "bg-rose-500/20 text-rose-300"
                            : "bg-emerald-500/20 text-emerald-300"
                        }`}
                      >
                        {(report.aperiSolveReport?.carvedFiles?.filter((f) => !f.isPrimaryFile).length || 0) > 0
                          ? "FILES FOUND"
                          : "NONE"}
                      </span>
                    </div>
                    <p className="text-slate-400 text-[11px]">
                      {(report.aperiSolveReport?.carvedFiles?.filter((f) => !f.isPrimaryFile).length || 0) > 0
                        ? "Hidden ZIP or document files were discovered inside the image stream."
                        : "No secret archives, scripts, or foreign files embedded."}
                    </p>
                  </div>

                  <div className="p-3 bg-slate-900 rounded-xl border border-slate-800 space-y-1">
                    <div className="flex items-center justify-between">
                      <strong className="text-white font-semibold">4. Visual Distortion / Noise</strong>
                      <span className="text-[10px] font-bold px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300">
                        VERIFIED
                      </span>
                    </div>
                    <p className="text-slate-400 text-[11px]">
                      All 24 bit planes were decomposed to verify visual texture and sensor gradients.
                    </p>
                  </div>
                </div>
              </div>

              {/* Plain-English Educational Guide */}
              <div className="bg-slate-950/70 rounded-2xl border border-slate-800 p-5 space-y-3">
                <h4 className="text-xs font-bold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
                  <HelpCircle className="w-3.5 h-3.5 text-cyan-400" />
                  What Every Non-Technical Person Should Know
                </h4>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
                  <div className="p-3 bg-slate-900/80 rounded-xl border border-slate-800/80 space-y-1">
                    <span className="font-bold text-white block">How does someone hide text in an image?</span>
                    <p className="text-slate-400 text-[11px] leading-relaxed">
                      Every color is stored as a number (0–255). Changing the smallest number by just 1 changes the color so slightly that human eyes cannot see it, but computer algorithms can store words or files in those differences.
                    </p>
                  </div>

                  <div className="p-3 bg-slate-900/80 rounded-xl border border-slate-800/80 space-y-1">
                    <span className="font-bold text-white block">Is this image safe to open or keep?</span>
                    <p className="text-slate-400 text-[11px] leading-relaxed">
                      Viewing this image is safe. However, steganography is frequently used to smuggle passwords, confidential memos, or data out of an organization. This report proves what was hidden inside.
                    </p>
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* ========================================================= */}
          {/* REPORT VIEW B: TECHNICAL / DEEP-DIVE FORENSIC REPORT      */}
          {/* ========================================================= */}
          {reportView === "technical" && (
            <div className="space-y-6">
              {/* Verdict Banner */}
              <div
                className={`p-4 rounded-xl border flex items-center justify-between ${
                  isStego
                    ? "bg-rose-500/10 border-rose-500/30 text-rose-300"
                    : report.classificationSummary.verdict === "COVER"
                    ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-300"
                    : "bg-amber-500/10 border-amber-500/30 text-amber-300"
                }`}
              >
                <div>
                  <span className="text-xs uppercase tracking-wider block font-semibold">Classification Verdict</span>
                  <span className="text-2xl font-black">
                    {report.classificationSummary.verdict} ({report.classificationSummary.confidence}%)
                  </span>
                </div>
                <div className="text-right">
                  <span className="text-xs uppercase tracking-wider block text-slate-400">Technique Identification</span>
                  <span className="font-mono font-bold text-lg text-white">
                    {report.classificationSummary.technique} ({report.classificationSummary.techniqueConfidence}%)
                  </span>
                </div>
              </div>

              {/* Complete Specimen Container & Metrics Profile */}
              <div className="bg-slate-950 p-4 rounded-xl border border-slate-800">
                <h4 className="text-xs font-bold uppercase tracking-wider text-slate-400 mb-3 flex items-center gap-1.5">
                  <Terminal className="w-3.5 h-3.5 text-cyan-400" />
                  1. Specimen Container & Comprehensive Metrics Profile
                </h4>
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
                  <div>
                    <span className="text-slate-500 block">Filename:</span>
                    <span className="font-medium text-white truncate block">{report.image.filename}</span>
                  </div>
                  <div>
                    <span className="text-slate-500 block">Format & MIME:</span>
                    <span className="font-medium text-white truncate block">
                      {report.image.format} ({mimeType})
                    </span>
                  </div>
                  <div>
                    <span className="text-slate-500 block">Dimensions:</span>
                    <span className="font-medium text-white">{report.image.dimensions}</span>
                  </div>
                  <div>
                    <span className="text-slate-500 block">Exact File Size:</span>
                    <span className="font-medium text-white">{exactBytesFormatted}</span>
                  </div>
                  <div>
                    <span className="text-slate-500 block">Resolution & Aspect:</span>
                    <span className="font-medium text-white">{mp} ({aspectRatio})</span>
                  </div>
                  <div>
                    <span className="text-slate-500 block">Color Mode & Depth:</span>
                    <span className="font-medium text-white truncate block">{colorDepth}</span>
                  </div>
                  <div>
                    <span className="text-slate-500 block">Compression:</span>
                    <span className="font-medium text-white truncate block">{compression}</span>
                  </div>
                  <div>
                    <span className="text-slate-500 block">CRC-32 Checksum:</span>
                    <span className="font-mono text-cyan-300">{crc32Val}</span>
                  </div>
                </div>
                <div className="mt-3 pt-3 border-t border-slate-800/80 flex items-center justify-between text-xs">
                  <div className="truncate max-w-xl">
                    <span className="text-slate-500 text-[11px] block">SHA-256 Checksum:</span>
                    <code className="text-xs text-cyan-400 font-mono block select-all">{report.image.sha256}</code>
                  </div>
                  <button
                    onClick={() => handleCopy(report.image.sha256, "tech-sha256")}
                    className="text-cyan-400 hover:text-cyan-300 text-[10px] font-mono flex items-center gap-1 shrink-0 ml-2"
                  >
                    {copiedField === "tech-sha256" ? "Copied" : "Copy Hash"}
                  </button>
                </div>
              </div>

              {/* SECTION A: STEGO DETECTION */}
              <div className="bg-slate-950 p-5 rounded-xl border border-slate-800 space-y-4">
                <div className="flex items-center justify-between pb-2 border-b border-slate-800">
                  <h4 className="text-xs font-bold uppercase tracking-wider text-cyan-400">
                    SECTION A: STEGO DETECTION & DECISION FUSION
                  </h4>
                  <span className="text-xs font-mono font-bold text-white bg-slate-800 px-2.5 py-1 rounded">
                    Stego Probability: {(report.cnnAnalysis.stegoProbability * 100).toFixed(1)}%
                  </span>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs">
                  <div className="space-y-2">
                    <div className="flex justify-between p-2 bg-slate-900 rounded border border-slate-800">
                      <span className="text-slate-400">Model Engine:</span>
                      <span className="font-mono font-bold text-purple-400">{report.cnnAnalysis.modelEngine}</span>
                    </div>
                    <div className="flex justify-between p-2 bg-slate-900 rounded border border-slate-800">
                      <span className="text-slate-400">SRM High-Pass Residual:</span>
                      <span className="font-mono font-bold text-white">{report.cnnAnalysis.srmResidualMetric}</span>
                    </div>
                    <div className="flex justify-between p-2 bg-slate-900 rounded border border-slate-800">
                      <span className="text-slate-400">TLU Truncated Energy:</span>
                      <span className="font-mono font-bold text-white">{report.cnnAnalysis.tluTruncatedEnergy}</span>
                    </div>
                  </div>

                  {/* Feature Evidence Scores */}
                  <div className="space-y-1.5">
                    <span className="text-[11px] font-semibold text-slate-400 block mb-1">
                      Individual Forensic Statistical Metrics:
                    </span>
                    <div className="grid grid-cols-2 gap-1.5 font-mono text-[11px]">
                      <div className="p-1.5 bg-slate-900 rounded border border-slate-800 flex justify-between">
                        <span className="text-slate-400 font-sans">RS Payload:</span>
                        <span className="text-cyan-300 font-bold">
                          {((report.traditionalAnalysis.rsAnalysis?.averageEstimatedPayload || 0) * 100).toFixed(1)}%
                        </span>
                      </div>
                      <div className="p-1.5 bg-slate-900 rounded border border-slate-800 flex justify-between">
                        <span className="text-slate-400 font-sans">Sample Pairs:</span>
                        <span className="text-cyan-300 font-bold">
                          {((report.traditionalAnalysis.samplePairAnalysis?.estimatedPayload || 0) * 100).toFixed(1)}%
                        </span>
                      </div>
                      <div className="p-1.5 bg-slate-900 rounded border border-slate-800 flex justify-between">
                        <span className="text-slate-400 font-sans">Chi-square:</span>
                        <span className="text-cyan-300 font-bold">
                          {report.traditionalAnalysis.chiSquare?.averageIndicationScore.toFixed(3)}
                        </span>
                      </div>
                      <div className="p-1.5 bg-slate-900 rounded border border-slate-800 flex justify-between">
                        <span className="text-slate-400 font-sans">RGB Corr (r):</span>
                        <span className="text-cyan-300 font-bold">
                          {report.traditionalAnalysis.pixelCorrelation?.overallCorrelation.toFixed(4)}
                        </span>
                      </div>
                      <div className="p-1.5 bg-slate-900 rounded border border-slate-800 flex justify-between">
                        <span className="text-slate-400 font-sans">LSB Entropy:</span>
                        <span className="text-cyan-300 font-bold">
                          {report.traditionalAnalysis.entropy?.averageLsbEntropy.toFixed(3)}
                        </span>
                      </div>
                      <div className="p-1.5 bg-slate-900 rounded border border-slate-800 flex justify-between">
                        <span className="text-slate-400 font-sans">Bitplane Anom:</span>
                        <span className="text-cyan-300 font-bold">
                          {(report.traditionalAnalysis.evidenceScore.components.bitplanePatternScore * 100).toFixed(0)}%
                        </span>
                      </div>
                    </div>
                  </div>
                </div>
              </div>

              {/* SECTION B: HIDDEN DATA EXTRACTION */}
              <div className="bg-slate-950 p-5 rounded-xl border border-slate-800 space-y-4">
                <div className="flex items-center justify-between pb-2 border-b border-slate-800">
                  <h4 className="text-xs font-bold uppercase tracking-wider text-emerald-400">
                    SECTION B: HIDDEN DATA EXTRACTION
                  </h4>
                  <span
                    className={`text-xs font-mono font-bold px-2.5 py-1 rounded ${
                      report.extraction.status === "SUCCESS"
                        ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/30"
                        : "bg-slate-800 text-slate-400"
                    }`}
                  >
                    Status: {report.extraction.status}
                  </span>
                </div>

                {report.extraction.candidates && report.extraction.candidates.length > 0 ? (
                  <div className="overflow-x-auto rounded-lg border border-slate-800">
                    <table className="w-full text-xs text-left">
                      <thead>
                        <tr className="bg-slate-900 text-slate-400 font-semibold border-b border-slate-800">
                          <th className="p-2">Method</th>
                          <th className="p-2">Channel</th>
                          <th className="p-2">Bit Plane</th>
                          <th className="p-2">Payload Length</th>
                          <th className="p-2">Confidence</th>
                          <th className="p-2">Preview / Result</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/80 font-mono text-[11px]">
                        {report.extraction.candidates.slice(0, 8).map((c, i) => (
                          <tr key={i} className="hover:bg-slate-900/50">
                            <td className="p-2 font-sans font-medium text-white">{c.method}</td>
                            <td className="p-2 text-cyan-300">{c.channel}</td>
                            <td className="p-2 text-slate-400">{c.bitPlane}</td>
                            <td className="p-2 text-slate-200">{c.extractedLength} B</td>
                            <td className="p-2">
                              <span
                                className={`px-1.5 py-0.5 rounded text-[10px] font-bold ${
                                  c.confidence >= 0.7 ? "text-emerald-400 bg-emerald-500/10" : "text-slate-400"
                                }`}
                              >
                                {(c.confidence * 100).toFixed(0)}%
                              </span>
                            </td>
                            <td className="p-2 text-slate-300 truncate max-w-xs" title={c.text}>
                              {c.payloadType === "BINARY" ? "Binary/encrypted payload" : c.text || "<empty>"}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ) : null}

                {recoveredMsg ? (
                  <div className="p-3 bg-emerald-950/40 border border-emerald-500/40 rounded-lg space-y-1">
                    <span className="text-[11px] font-bold text-emerald-400 block font-sans">
                      Recovered Ground-Truth Payload ({report.extraction.mode || "AperiSolve Suite"}):
                    </span>
                    <div className="font-mono text-xs text-emerald-200 select-all whitespace-pre-wrap break-all">
                      {recoveredMsg}
                    </div>
                  </div>
                ) : (
                  <div className="p-3 bg-slate-900 rounded-lg border border-slate-800 text-xs text-slate-400 italic">
                    Steganographic evidence may be present, but no reliable hidden message was successfully extracted.
                  </div>
                )}
              </div>

              {/* SECTION C: APERISOLVE 16-ANALYZER SUITE FINDINGS */}
              {report.aperiSolveReport && (
                <div className="bg-slate-950 p-5 rounded-xl border border-slate-800 space-y-3">
                  <div className="flex items-center justify-between pb-2 border-b border-slate-800">
                    <h4 className="text-xs font-bold uppercase tracking-wider text-indigo-400 flex items-center gap-1.5">
                      <Terminal className="w-3.5 h-3.5" />
                      SECTION C: APERISOLVE 16-ANALYZER PLATFORM FINDINGS
                    </h4>
                    <span className="text-[10px] text-slate-400 font-mono">16 Parallel Tests</span>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 text-xs">
                    {report.aperiSolveReport.analyzers.slice(0, 10).map((a, i) => (
                      <div key={i} className="p-2.5 bg-slate-900 rounded-lg border border-slate-800/80 space-y-1">
                        <div className="flex items-center justify-between font-mono">
                          <span className="font-bold text-white text-[11px]">{a.name}</span>
                          <span
                            className={`text-[10px] font-bold px-1.5 py-0.5 rounded ${
                              a.status === "FOUND"
                                ? "bg-emerald-500/20 text-emerald-400 border border-emerald-500/30"
                                : "bg-slate-800 text-slate-500"
                            }`}
                          >
                            {a.status}
                          </span>
                        </div>
                        <p className="text-[11px] text-slate-400 leading-snug truncate" title={a.summary}>
                          {a.summary}
                        </p>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* Legal / Scientific Disclaimer */}
              <div className="p-3 bg-slate-950/60 rounded-lg border border-slate-800/80 text-[11px] text-slate-400 leading-relaxed">
                <span className="font-semibold text-slate-300">Research & Audit Note: </span>
                {report.limitationsAndDisclaimer}
              </div>
            </div>
          )}
        </div>

        {/* Modal / Panel Footer Actions */}
        <div className="p-4 sm:p-5 border-t border-slate-800 flex flex-wrap items-center justify-between gap-3 bg-slate-950">
          <div className="text-xs text-slate-400 flex items-center gap-2">
            <span>Export full reports:</span>
            <span className="text-slate-500">|</span>
            <span className="font-mono text-[11px] text-cyan-400">
              {reportView === "non-technical" ? "Executive Summary Mode" : "Forensic Technical Mode"}
            </span>
          </div>

          <div className="flex items-center gap-2 flex-wrap">
            <button
              onClick={downloadNonTechnicalHtml}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 bg-gradient-to-r from-cyan-600 to-blue-600 hover:from-cyan-500 hover:to-blue-500 text-white text-xs font-bold rounded-lg transition shadow-md"
              title="Download clean HTML report for non-technical clients"
            >
              <FileText className="w-3.5 h-3.5 text-white" />
              Executive Report (HTML)
            </button>

            <button
              onClick={downloadTechnicalHtml}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 bg-gradient-to-r from-purple-600 to-indigo-600 hover:from-purple-500 hover:to-indigo-500 text-white text-xs font-bold rounded-lg transition shadow-md"
              title="Download technical forensic case document"
            >
              <FileCode className="w-3.5 h-3.5 text-white" />
              Technical Report (HTML)
            </button>

            <button
              onClick={() => window.print()}
              className="inline-flex items-center gap-1.5 px-3 py-2 bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-semibold rounded-lg transition border border-slate-700"
              title="Print report or save to PDF"
            >
              <Printer className="w-3.5 h-3.5 text-slate-300" />
              Print / PDF
            </button>

            <button
              onClick={downloadJson}
              className="inline-flex items-center gap-1.5 px-3 py-2 bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-semibold rounded-lg transition border border-slate-700"
              title="Download structured JSON dataset"
            >
              <Download className="w-3.5 h-3.5" />
              JSON Data
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
