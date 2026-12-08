# Research Notes: Hybrid Image Steganalysis and Hidden Data Extraction Framework

## 1. Problem Statement
Digital steganography allows malicious actors to hide unauthorized communication, exfiltrate confidential data, or embed Command and Control (C2) instructions within innocent digital image carriers. While modern steganalysis has developed both heuristic statistical tests and deep convolutional neural networks, existing tools typically operate in isolated silos:
1. Pure statistical detectors struggle when embedding rates are low or when steganography shifts from simple spatial LSB to transform domains (DCT, FFT).
2. Deep learning classifiers operate as black boxes, providing probability scores without human-auditable statistical evidence or bit-level justification.
3. Most steganalysis systems terminate at detection (binary stego vs. cover) without identifying the embedding technique or attempting forensic payload recovery.

## 2. Research Gap
Existing steganalysis approaches commonly focus on detecting or classifying steganographic content. This project proposes an integrated workflow that combines traditional image analysis with CNN-based detection and extends the analysis toward technique identification and controlled hidden-data extraction attempts.

## 3. Research Objectives
1. **Develop a Multi-Tier Steganalysis Architecture**: Combine bit-plane visual decomposition, Pairs of Values Chi-Square tests, Shannon entropy profiling, and neighbor pixel correlation with a deep convolutional neural network.
2. **Prevent Data Leakage**: Enforce rigorous sample grouping by `source_id` so that an unaltered cover image and its derived stego counterparts never span across training, validation, or test partitions.
3. **Calibrated Decision Fusion**: Design an empirical weighted fusion engine that combines statistical anomaly evidence with deep neural posteriors and incorporates an explicit `UNCERTAIN` classification region to avoid false high-confidence errors.
4. **Multi-Class Steganography Technique Identification**: Classify the underlying embedding mechanism (LSB, PVD, DCT, FFT, or UNKNOWN).
5. **Auditable Payload Recovery Pipeline**: Implement structured LSB extraction pipelines, character validity tests (printable ratio, ASCII/UTF-8), and file magic signature detection (PNG, JPEG, PDF, ZIP, GIF, WAV, MP3).
6. **Cross-Technique Generalization Testing**: Evaluate how well the model generalizes when encountering steganographic algorithms that were withheld during training.

---

## 4. Research Questions (RQs)

### RQ1: How accurately can the proposed system detect steganographic images?
- **Hypothesis**: By evaluating subtle statistical shifts and high-frequency spatial residuals, the system can reliably distinguish cover images from stego images across various embedding rates.
- **Evaluation**: Accuracy, Precision, Recall, F1-Score, ROC-AUC, FPR, FNR on unseen test sets.
- **Integrity Rule**: Target >= 90% accuracy; actual measured numbers will be reported without inflation or fabrication.

### RQ2: How does CNN-based detection compare with traditional steganalysis?
- **Hypothesis**: Traditional statistical tests (Chi-Square, LSB entropy) perform exceptionally well on sequential spatial LSB but suffer severe degradation on adaptive PVD and frequency-domain (DCT/FFT) embeddings. CNNs capture higher-order spatial correlations and provide superior overall classification across diverse algorithms.
- **Evaluation**: Head-to-head comparison of Traditional-only vs. CNN-only on identical test sets across individual techniques.

### RQ3: Does combining traditional analysis with CNN improve detection performance?
- **Hypothesis**: Fusing statistical evidence scores with CNN posteriors lowers false positive rates on complex natural textures and increases confidence on subtle spatial modifications.
- **Evaluation**: Comparison between Experiment 1 (Traditional), Experiment 2 (CNN), and Experiment 3 (Hybrid Fusion).

### RQ4: Can the system identify the likely steganography technique?
- **Hypothesis**: Different steganographic techniques alter distinct statistical domains (LSB modifies bit-plane noise and chi-square distribution; PVD modifies edge-pixel differences; DCT modifies frequency coefficient histograms). Combining these features allows multi-class technique identification.
- **Evaluation**: Technique confusion matrix and per-class precision/recall for LSB, PVD, DCT, FFT.

### RQ5: Can detected hidden data be successfully extracted?
- **Hypothesis**: For spatial LSB embeddings, structured bitstream extraction paired with UTF-8 character distribution heuristics and magic byte signatures can reconstruct hidden payloads without pre-shared markers. For encrypted or non-spatial algorithms, extraction will gracefully report `FAILED` or `NOT_SUPPORTED` without falsely claiming payload recovery.
- **Evaluation**: Extraction Success Rate (ESR), Bit Error Rate (BER), and Message Character Accuracy on controlled stego benchmarks.

### RQ6: How well does the model detect previously unseen steganography techniques?
- **Hypothesis**: Models trained strictly on spatial techniques (e.g., LSB, PVD) exhibit performance degradation when evaluated on transform-domain techniques (e.g., DCT, FFT), demonstrating the necessity of broad training distributions or unsupervised anomaly bounds.
- **Evaluation**: Leave-one-technique-out cross-validation:
  - Train on [LSB, PVD, DCT], Test on [FFT].
  - Train on [LSB, PVD, FFT], Test on [DCT].

---

## 5. Dataset Architecture & Leakage Prevention Protocol

Data splits are strictly partitioned by `source_id`:
- **Training**: 70% of unique source images
- **Validation**: 15% of unique source images
- **Testing**: 15% of unique source images

All stego derivatives (e.g., `cover_042.png` -> `lsb_042.png`, `pvd_042.png`, `dct_042.png`) share `source_id = "042"` and are kept exclusively within the same split partition.

```
dataset/
├── cover/       # Ground truth cover images (Label 0)
├── lsb/         # Least Significant Bit spatial steganograms (Label 1)
├── pvd/         # Pixel Value Differencing steganograms (Label 1)
├── dct/         # Discrete Cosine Transform steganograms (Label 1)
├── fft/         # Fast Fourier Transform steganograms (Label 1)
└── dataset.csv  # Metadata with columns: image_path, source_id, label, technique, width, height, format, payload_size, split
```

---

## 6. Mathematical Formulations

### 6.1 Shannon Entropy
$$H(X) = - \sum_{i=0}^{255} P(x_i) \log_2 P(x_i)$$
Where $P(x_i)$ is the empirical probability of pixel intensity $x_i$.

### 6.2 Pairs of Values Chi-Square Test (PoVs)
For pixel pairs $(2k, 2k+1)$, sequential LSB embedding equalizes the frequencies $n_{2k}$ and $n_{2k+1}$. The expected frequency is $n_k^* = \frac{n_{2k} + n_{2k+1}}{2}$.
$$\chi^2 = \sum_{k=1}^{m} \frac{(n_{2k} - n_k^*)^2}{n_k^*}$$
With degrees of freedom $k-1$. A p-value near 0 indicates strong statistical evidence of artificial pairing (LSB embedding).

### 6.3 Pearson Neighbor Pixel Correlation
For adjacent pixel pairs $(x_i, y_i)$ along horizontal, vertical, and diagonal orientations:
$$r_{xy} = \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum (x_i - \bar{x})^2 \sum (y_i - \bar{y})^2}}$$
Natural images exhibit $r_{xy} \approx 0.90 - 0.99$; steganographic modification degrades this correlation.

### 6.4 Hybrid Decision Fusion
$$\text{Score}_{\text{final}} = w_{\text{CNN}} \cdot P_{\text{CNN}}(\text{Stego}) + w_{\text{Trad}} \cdot S_{\text{Trad}}$$
Where $w_{\text{CNN}} + w_{\text{Trad}} = 1.0$ (calibrated via validation partition).
- If $\text{Score}_{\text{final}} \ge \tau_{\text{high}}$ (0.65): **LIKELY STEGO**
- If $\text{Score}_{\text{final}} < \tau_{\text{low}}$ (0.40): **COVER**
- Otherwise ($0.40 \le \text{Score} < 0.65$): **UNCERTAIN**

---

## 7. Limitations & Honest Assessment
1. **Extraction Boundaries**: Payload extraction is feasible for unencrypted, spatial embeddings. Encrypted payloads or frequency-domain embeddings cannot be retrieved without the cryptographic key or embedding stego-key.
2. **Compression Artifacts**: Aggressive JPEG recompression alters LSB planes, potentially inducing false positives in traditional statistical tests. The CNN component assists in mitigating this sensitivity.
3. **No Fabricated Metrics**: All metrics reported in experimental logs reflect actual code evaluation on the generated benchmarks.
