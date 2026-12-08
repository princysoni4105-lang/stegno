export interface ImageMetadata {
  filename: string;
  fileSizeBytes: number;
  fileSizeFormatted: string;
  format: string;
  width: number;
  height: number;
  dimensions: string;
  channels: number;
  colorMode: string;
  sha256: string;
  hasExif: boolean;
  cameraInfo: {
    make: string;
    model: string;
    software: string;
    created: string;
  };
  mimeType?: string;
  megapixels?: string;
  aspectRatio?: string;
  totalPixels?: number;
  bitDepth?: number;
  colorDepthFormatted?: string;
  compressionType?: string;
  crc32?: string;
  dpi?: string;
  colorSpace?: string;
  trailingBytesCount?: number;
  containerHealth?: string;
  imageQualityMetrics?: {
    meanLuminance: number;
    contrast: number;
    dynamicRange: string;
  };
  exifDetailed?: Record<string, string>;
}

export interface BitplaneMetric {
  bit: number;
  planeName: string;
  channel: "red" | "green" | "blue";
  dataUrl: string;
  oneRatio: number;
  transitionDensity: number;
  noiseScore: number;
  isNoisy: boolean;
  interpretation: string;
}

export interface LSBChannelStats {
  zeroPercentage: number;
  onePercentage: number;
  entropy: number;
  zeroCount: number;
  oneCount: number;
  balanceDeviation: number;
  transitionRate: number;
  histogram: { "0": number; "1": number };
}

export interface LSBAnalysis {
  red: LSBChannelStats;
  green: LSBChannelStats;
  blue: LSBChannelStats;
  summary: {
    averageLsbEntropy: number;
    averageTransitionRate: number;
    averageBalanceDeviation: number;
    lsbAnomalyScore: number;
    interpretation: string;
  };
  normalizedScore: number;
}

export interface EntropyAnalysis {
  overallEntropy: number;
  channels: {
    red: { entropy: number; lsbEntropy: number };
    green: { entropy: number; lsbEntropy: number };
    blue: { entropy: number; lsbEntropy: number };
  };
  averageLsbEntropy: number;
  theoreticalMax: number;
  interpretation: string;
  normalizedScore: number;
}

export interface ChiSquareChannelResult {
  chiSquareStatistic: number;
  degreesOfFreedom: number;
  pValue: number;
  chiToDfRatio: number;
  indicationScore: number;
}

export interface ChiSquareAnalysis {
  channels: {
    red: ChiSquareChannelResult;
    green: ChiSquareChannelResult;
    blue: ChiSquareChannelResult;
  };
  averageIndicationScore: number;
  interpretation: string;
  note: string;
  normalizedScore: number;
}

export interface RSChannelResult {
  r_m: number;
  s_m: number;
  r_neg_m: number;
  s_neg_m: number;
  estimatedPayload: number; // estimated p in [0.0, 1.0]
  isSymmetric: boolean;
  indicationScore: number;
}

export interface RSAnalysis {
  channels: {
    red: RSChannelResult;
    green: RSChannelResult;
    blue: RSChannelResult;
  };
  averageEstimatedPayload: number;
  indicationScore: number;
  interpretation: string;
  scientificReference: string;
}

export interface SamplePairAnalysis {
  estimatedPayload: number;
  indicationScore: number;
  interpretation: string;
  scientificReference: string;
}

export interface PixelCorrelationStats {
  channels: {
    red: { horizontal: number; vertical: number; diagonal: number; average: number };
    green: { horizontal: number; vertical: number; diagonal: number; average: number };
    blue: { horizontal: number; vertical: number; diagonal: number; average: number };
  };
  overallCorrelation: number;
  stegoIndicationScore: number;
  interpretation: string;
  normalizedScore: number;
}

export interface FeatureVector {
  features: Record<string, number>;
  featureCount: number;
  featureVectorArray: number[];
  featureNames: string[];
}

export interface PatchResult {
  x: number;
  y: number;
  width: number;
  height: number;
  stegoProbability: number;
  isSuspicious: boolean;
  technique?: string;
}

export interface PatchAnalysis {
  totalPatches: number;
  suspiciousPatches: number;
  percentageSuspiciousArea: number;
  highestRiskPatch?: PatchResult;
  patches: PatchResult[];
}

export interface CNNAnalysis {
  classification: "COVER" | "STEGO";
  stegoProbability: number;
  coverProbability: number;
  technique: "LSB" | "PVD" | "DCT" | "FFT" | "UNKNOWN" | "NONE";
  techniqueProbability: number;
  modelEngine: string;
  modelStatus?: string;
  srmResidualMetric: number;
  tluTruncatedEnergy: number;
  patchAnalysis?: PatchAnalysis;
}

export interface TraditionalEvidence {
  traditionalEvidenceScore: number;
  evidenceLevel: string;
  detectorsAgreementCount?: number;
  components: {
    rsEstimatedPayload: number;
    rsIndicationScore: number;
    spaEstimatedPayload: number;
    chiSquareScore: number;
    lsbAnomalyScore: number;
    pixelCorrelationDrop: number;
    lsbEntropyScore: number;
    bitplanePatternScore: number;
    textureSuppressorApplied: boolean;
  };
  scientificNote: string;
}

export interface FusionResult {
  classification: "COVER" | "LIKELY STEGO" | "UNCERTAIN";
  finalFusionScore: number;
  confidencePercentage: number;
  cnnWeight: number;
  traditionalWeight: number;
  stegoHighThreshold?: number;
  coverLowThreshold?: number;
  technique: "LSB" | "PVD" | "DCT" | "FFT" | "UNKNOWN" | "NONE";
  techniqueConfidence: number;
  explanation: string;
  detectionVsExtractionNote?: string;
  extractionOverrideApplied?: boolean;
}

export interface ModelStatus {
  status: "TRAINED MODEL READY" | "TRAINED MODEL NOT AVAILABLE" | "MODEL NOT TRAINED";
  isTrained: boolean;
  checkpointPath?: string;
  architecture?: string;
  trainingDate?: string;
  datasetSize?: number;
  sourceGroups?: number;
  splits?: { train: number; val: number; test: number };
  bestValLoss?: number;
  bestValAccuracy?: number;
  testMetrics?: Record<string, any>;
  message?: string;
}

export interface DatasetStatus {
  status: "DATASET_READY" | "DATASET_NOT_FOUND" | "ERROR";
  manifestExists: boolean;
  manifestPath?: string;
  totalImages?: number;
  sourceIdsCount?: number;
  techniques?: Record<string, number>;
  splits?: Record<string, number>;
  bppRates?: number[];
  message?: string;
}

export interface ExtractionAttempt {
  mode: string;
  bitDepth: number;
  bitOrder: "msb_first" | "lsb_first";
  channelDesc: string;
  printableRatio: number;
  entropy: number;
  previewText: string;
  previewHex: string;
  hasStructure: boolean;
}

export interface ExtractionCandidate {
  method: string;
  channel: string;
  bitPlane: number;
  extractedLength: number;
  printableRatio: number;
  confidence: number;
  text: string;
  previewHex: string;
  payloadType: "TEXT" | "BINARY" | "BASE64" | "HEX" | "FILE";
  entropy: number;
  delimiterFound?: string;
  fileSignature?: string;
  notes?: string;
  downloadBlobUrl?: string;
}

export interface StegoFeatures {
  lsb_anomaly: number;
  chi_square: number;
  entropy: number;
  rgb_correlation: number;
  bitplane_anomaly: number;
  histogram_anomaly: number;
  pixel_noise: number;
  cnn_probability?: number;
}

export interface HybridStegoProbability {
  stegoProbability: number;
  statisticalProbability: number;
  riskLevel: "Low evidence" | "Suspicious" | "Strong evidence";
  weights: {
    lsb: number;
    chiSquare: number;
    bitplane: number;
    rgbStats: number;
    entropy: number;
    histogramNoise: number;
  };
  features: StegoFeatures;
  explanation: string;
}

export interface PNGChunkInfo {
  type: string;
  size: number;
  isAnomalous: boolean;
  containsPrintable: boolean;
  previewHex: string;
  previewText?: string;
}

export interface JPEGAnalysisInfo {
  exifPresent: boolean;
  comPresent: boolean;
  appSegments: string[];
  hasAppendedPayload: boolean;
  appendedDataLength: number;
  appendedPreviewHex?: string;
}

export interface MetadataInspection {
  hasSuspiciousMetadata: boolean;
  suspiciousFields: Array<{ key: string; value: string }>;
  notes: string[];
  rawComments: string[];
}

export interface ImageStatistics {
  mean: { red: number; green: number; blue: number; overall: number };
  stdDev: { red: number; green: number; blue: number; overall: number };
  variance: { red: number; green: number; blue: number; overall: number };
  skewness: number;
  kurtosis: number;
  dynamicRange: { min: number; max: number };
}

export interface ExtractionResult {
  status: "SUCCESS" | "PARTIAL" | "FAILED" | "NOT_SUPPORTED";
  mode?: string;
  recoveredType?: "TEXT" | "FILE" | null;
  recoveredText?: string | null;
  fileInfo?: {
    name: string;
    extension: string;
    mime: string;
    sizeBytes: number;
    downloadBlobUrl?: string;
  } | null;
  sha256?: string | null;
  previewHex?: string;
  metrics?: {
    printableRatio: number;
    utf8Valid: boolean;
    asciiValid: boolean;
    entropy: number;
  };
  interpretation?: string;
  message?: string;
  attempts?: ExtractionAttempt[];
  candidates?: ExtractionCandidate[];
  detectedStrings?: string[];
  pngChunks?: PNGChunkInfo[];
  jpegAnalysis?: JPEGAnalysisInfo;
  metadataInspection?: MetadataInspection;
}

export interface ForensicReport {
  caseId: string;
  timestampUtc: string;
  image: ImageMetadata;
  classificationSummary: {
    verdict: string;
    confidence: number;
    technique: string;
    techniqueConfidence: number;
    cnnStegoProbability: number;
    traditionalEvidenceScore: number;
    extractionStatus: string;
  };
  traditionalAnalysis: {
    lsb: LSBAnalysis;
    entropy: EntropyAnalysis;
    chiSquare: ChiSquareAnalysis;
    rsAnalysis: RSAnalysis;
    samplePairAnalysis: SamplePairAnalysis;
    pixelCorrelation: PixelCorrelationStats;
    featureVector: FeatureVector;
    evidenceScore: TraditionalEvidence;
  };
  cnnAnalysis: CNNAnalysis;
  fusion: FusionResult;
  extraction: ExtractionResult;
  bitplanes: {
    analyzedCount: number;
    suspiciousPatterns: string[];
    planes: BitplaneMetric[];
  };
  aperiSolveReport?: AperiSolveReport | null;
  limitationsAndDisclaimer: string;
}

export interface BenchmarkItem {
  id: string;
  name: string;
  groundTruth: "COVER" | "STEGO";
  textureType: string;
  payloadRate: number;
  embeddingMethod: string;
  predictedVerdict: "COVER" | "LIKELY STEGO" | "UNCERTAIN";
  fusionScore: number;
  isCorrect: boolean;
  extractionSuccess: boolean;
  extractedTextPreview?: string;
  rsPayloadEstimate: number;
  spaPayloadEstimate: number;
}

export interface BenchmarkReport {
  totalSpecimens: number;
  totalCover: number;
  totalStego: number;
  truePositives: number;
  trueNegatives: number;
  falsePositives: number;
  falseNegatives: number;
  accuracy: number;
  precision: number;
  recall: number;
  specificity: number;
  f1Score: number;
  falsePositiveRate: number;
  falseNegativeRate: number;
  extractionSuccessRate: number;
  averageBitErrorRate: number;
  items: BenchmarkItem[];
  timestamp: string;
}

export interface CarvedFileArtifact {
  offset: number;
  offsetHex: string;
  name: string;
  format: string;
  sizeBytes: number;
  sizeFormatted: string;
  confidence: number;
  previewHex: string;
  previewText?: string;
  downloadBlobUrl?: string;
  sha256?: string;
  isPrimaryFile: boolean;
  internalFiles?: Array<{ name: string; size: number; content?: string }>;
}

export interface ZstegItem {
  channelPattern: string; // e.g. "b1,rgb,lsb,xy"
  payloadType: "text" | "file" | "zlib" | "binary";
  extractedSize: number;
  confidence: number;
  printableRatio: number;
  previewText: string;
  previewHex: string;
  detectedFlag?: string;
  downloadBlobUrl?: string;
  decompressedText?: string;
}

export interface AperiSolveAnalyzerResult {
  id: string;
  name: string;
  category: "LSB" | "Carving" | "Metadata" | "Password" | "Integrity" | "Strings";
  toolEquivalent: string; // e.g. "zsteg", "binwalk", "exiftool", "pngcheck", "steghide", "strings"
  status: "FOUND" | "NO_RESULT" | "RUNNING" | "ERROR";
  summary: string;
  outputDetails: string;
  extractedArtifacts?: CarvedFileArtifact[];
  detectedStrings?: string[];
  executionTimeMs?: number;
  recoveredMessage?: string;
}

export interface AperiSolveReport {
  filename: string;
  fileSizeBytes: number;
  fileFormat: string;
  analyzers: AperiSolveAnalyzerResult[];
  carvedFiles: CarvedFileArtifact[];
  zstegResults: ZstegItem[];
  allExtractedStrings: Array<{ string: string; encoding: string; offset: number }>;
  exifMetadata: Record<string, string>;
  pngCheckIssues: string[];
  passwordTesting: {
    testedPassphrases: string[];
    recoveredWithPassphrase?: string;
    decryptedMessage?: string;
  };
  decodedTokens?: Array<{ original: string; decoded: string; type: "base64" | "hex" | "rot13" | "reversed" }>;
  fixedHeightDataUrl?: string;
  bestRecoveredPayload?: {
    source: string;
    text: string;
    confidence: number;
  };
}
