# Scientific Model & Pipeline Audit: Steganalysis & Hidden Data Extraction

**Case / Research Reference:** Hybrid Image Steganalysis and Hidden Data Extraction Framework  
**Date of Audit:** September 2026  
**Status:** Completed Comprehensive Audit & Redesign Specification  

---

## Executive Summary & Root Cause Analysis

A rigorous forensic audit of the initial steganalysis pipeline revealed fundamental scientific flaws that caused high rates of **False Negatives (STEGO → NORMAL)** and **False Positives (NORMAL → STEGO)**. Steganalysis differs fundamentally from conventional computer vision (e.g., object detection, classification):
- In conventional computer vision, semantic low-frequency content (shapes, edges, textures) is the target signal, while high-frequency noise is suppressed.
- In steganography, the secret payload is hidden as **microscopic high-frequency perturbations ($\pm 1$ spatial pixel adjustments)**, while the macroscopic semantic image is merely the carrier (cover).

Applying conventional computer vision preprocessing (such as bilinear resizing, ImageNet normalization, and max-pooling) actively **destroys** the steganographic signal while interpreting natural texture as steganographic noise.

---

## 1. Why STEGO Images Were Predicted as NORMAL/COVER (False Negatives)

### 1.1 Bilinear/Bicubic Image Resizing Destroys LSB Embeddings
* **Code Location:** `ml/dataset.py` (lines 34-37), `ml/predict.py` (line 26), `ml/train.py` (line 162):
  ```python
  transforms.Resize((224, 224))
  ```
* **Scientific Failure:** When an arbitrary-sized image (e.g., $512 \times 512$ or $128 \times 128$) is resized via bilinear interpolation, adjacent pixels are averaged:
  $$p_{\text{new}} = (1-\alpha)(1-\beta)p_{00} + \alpha(1-\beta)p_{10} + (1-\alpha)\beta p_{01} + \alpha\beta p_{11}$$
  Spatial LSB steganography embeds data strictly in the $0^{\text{th}}$ bit of un-interpolated integer pixels ($p \pmod 2$). The continuous linear averaging of interpolation recalculates every pixel value from surrounding neighbors, completely wiping out the embedded bit plane and restoring spatial gradient continuity. As a result, the CNN received an image where the steganographic payload had been mechanically erased by the dataloader!
* **Remedy:** **Never resize steganographic images with spatial interpolation.** Use un-interpolated $1:1$ pixel crops (e.g., center crop or non-overlapping random crops of $128 \times 128$ or $256 \times 256$) or compute global noise residuals at native resolution.

### 1.2 Inappropriate ImageNet Normalization
* **Code Location:** `ml/dataset.py` (line 36):
  ```python
  transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
  ```
* **Scientific Failure:** ImageNet mean and variance shifting is tailored for recognizing macro objects (dogs, vehicles) under varying illumination. For stego detection, it scales raw RGB intensity without isolating the noise residual, drowning out sub-intensity bit flips.
* **Remedy:** Pass high-pass spatial filter residuals (zero-mean) directly into the network with Truncated Linear Units (TLU) or standardized residual scaling.

### 1.3 Inability to Detect Low-Payload Embedding (5%–15% capacity)
* **Code Location:** `analysis/lsb_analysis.py` (lines 79–83):
  ```python
  entropy_score = max(0.0, (avg_entropy - 0.90) / 0.10)
  balance_score = max(0.0, 1.0 - (avg_dev / 5.0))
  ```
* **Scientific Failure:** The old heuristic checked whether the *entire image's* LSB entropy exceeded $0.90$ and balance deviation was below $5\%$. When a realistic payload is embedded (e.g., 5% capacity, embedding only 1,000 bytes into a $512 \times 512$ image), $95\%$ of the image pixels remain untouched cover. The global LSB entropy shift is less than $0.005$, completely bypassing the naive threshold and yielding `lsb_anomaly_score = 0.0`.
* **Remedy:** Implement **Regular/Singular (RS) Steganalysis** (Fridrich et al.) and **Sample Pair Analysis (SPA)** (Dumitrescu et al.), which solve analytical quadratic equations over local pixel groups to accurately estimate payload rates as low as $1\%–3\%$.

### 1.4 Flawed Fallback Predictor in Inference Engine
* **Code Location:** `ml/predict.py` (lines 80–93):
  ```python
  grad_x = np.abs(arr[:, :-1, :] - arr[:, 1:, :])
  noise_est = float(np.mean(grad_x)) / 255.0
  stego_prob = float(np.clip(noise_est * 2.0, 0.1, 0.9))
  ```
* **Scientific Failure:** When PyTorch was not loaded, the fallback computed simple horizontal pixel gradients! A smooth stego image (e.g., a sky, portrait studio background, or graphic with hidden data) has tiny gradient differences (`noise_est < 0.05`), which forced `stego_prob = 0.10` (COVER), causing a 100% false negative rate for smooth stego images.

---

## 2. Why NORMAL/COVER Images Were Predicted as STEGO (False Positives)

### 2.1 Natural Texture and High-ISO Sensor Noise Mistaken for Steganography
* **Code Location:** `analysis/lsb_analysis.py` & `src/utils/stegoEngine.ts` (lines 566–598):
  ```typescript
  const meanResidual = count > 0 ? residualSum / count : 0;
  const residualNoiseIndex = Math.min(1.0, meanResidual / 80.0);
  const logit = -1.2 + 2.5 * residualNoiseIndex + 2.2 * lsbAnom + 1.8 * chiAnom;
  ```
* **Scientific Failure:** In real-world digital photography, camera sensor shot noise, high ISO levels, and complex natural textures (foliage, fur, hair, gravel, fabric) naturally produce:
  1. An LSB plane with high Shannon entropy ($> 0.96$) and near 50/50 bit balance.
  2. High Laplacian edge residuals (`meanResidual > 40.0`).
  
  Because the previous model treated *any* high-frequency activity as steganographic noise, pristine cover photos with texture yielded `logit > 3.0` and `stegoProb > 0.95`!
* **Remedy:**
  1. **RS Analysis Symmetry:** RS analysis compares group smoothness under positive flipping ($F_1$) versus negative flipping ($F_{-1}$). In natural textured images, $R_M \approx R_{-M}$ and $S_M \approx S_{-M}$ regardless of texture intensity. Texture causes both to shift symmetrically without breaking parity!
  2. **Texture-Adaptive Normalization:** Normalize noise residuals by local image variance so that texture does not artificially inflate the stego score.

### 2.2 Chi-Square Pairs of Values (PoVs) Vulnerability on Flat / Quantized Regions
* **Code Location:** `analysis/chi_square.py` (lines 44–46):
  ```python
  ratio = chi_stat / df if df > 0 else 1.0
  stego_indication_score = float(np.clip(1.0 - (ratio / 3.0), 0.0, 1.0))
  ```
* **Scientific Failure:** In smooth or flat regions (skies, uniform backgrounds), many adjacent grayscale pairs $(2k, 2k+1)$ have zero or minimal variance, causing low chi-square values relative to degrees of freedom. This formula inverted the ratio, yielding an anomaly score $> 0.80$ on completely clean uniform images.

---

## 3. Data Leakage and Dataset Structure Audit

### 3.1 Source-Level Splitting Verification
* **Requirement:** No cover image or any of its stego variants may cross partition boundaries between Train, Validation, and Test.
* **Audit Result:** While `split_dataset_by_source` existed in `ml/dataset.py`, the training pipeline had fallback code that allowed random shuffling if `source_id` was absent, risking identical background images leaking into testing.
* **Standard Enforced:** A strict grouping split (`GroupKFold` / `source_id` partitioning) of:
  - **70% TRAIN**
  - **15% VALIDATION**
  - **15% TEST**
  Every source ID (`SRC_001`, `SRC_002`, etc.) and all of its associated variants (Cover, LSB 1%, LSB 5%, LSB 25%, LSB 100%, PVD, DCT, FFT) remain strictly within one partition.

### 3.2 Controlled Dataset Generation
* Cover and stego pairs must share identical format (PNG), dimensions, color mode (RGB), and compression history.
* Multiple payload rates must be evaluated: $1\%, 5\%, 10\%, 25\%, 50\%, 100\%$ embedding rates.
* Verified ground-truth labels: `0 = COVER`, `1 = STEGO`.

---

## 4. Architectural Redesign: Steganalysis-Specific Deep Learning

### 4.1 SRM High-Pass Filter Bank
Instead of passing raw RGB to standard convolutions, the input is pre-filtered with Spatial Rich Model (SRM) kernels:
1. $1^{\text{st}}$-order horizontal & vertical differences: $[-1, 1]$
2. $2^{\text{nd}}$-order differences: $[-1, 2, -1]$
3. $3 \times 3$ Laplacian:
   $$\begin{bmatrix} 0 & 1 & 0 \\ 1 & -4 & 1 \\ 0 & 1 & 0 \end{bmatrix}$$
4. $5 \times 5$ Edge & Corner residual kernels (KB filter, KV filter).

### 4.2 Truncated Linear Units (TLU)
Stego signals have small amplitudes ($\approx 1$). Large edges in images create large residual outliers that overwhelm the stego signal. A truncation threshold $T = 3$ is applied:
$$f_{\text{TLU}}(x) = \min(\max(x, -T), T)$$
This suppresses image semantic edges and magnifies micro-noise.

### 4.3 Average Pooling vs. Max Pooling
Max pooling is optimal for object detection because it extracts the strongest semantic edge. In steganalysis, max pooling discards statistical noise distributions. Average pooling preserves the spatial distribution of noise residuals.

---

## 5. Traditional Steganalysis Redesign: RS & Sample Pair Analysis

### 5.1 Regular/Singular (RS) Steganalysis Implementation
- Pixel grouping: Groups of $4$ adjacent pixels $G = (x_1, x_2, x_3, x_4)$ with mask $M = [0, 1, 1, 0]$.
- Flipping functions:
  - $F_1$: $0 \leftrightarrow 1, 2 \leftrightarrow 3, 4 \leftrightarrow 5, \dots$
  - $F_{-1}$: $-1 \leftrightarrow 0, 1 \leftrightarrow 2, 3 \leftrightarrow 4, \dots$
  - $F_0$: identity
- Smoothness measure: $f(G) = \sum_{i=1}^{n-1} |x_{i+1} - x_i|$
- Classify groups into Regular ($R$), Singular ($S$), and Unusable ($U$).
- Compute $(R_M, S_M)$ and $(R_{-M}, S_{-M})$, as well as for inverted mask $M' = 1 - M$.
- Quadratic equation intersection gives the exact estimated payload $p \in [0.0, 1.0]$.
- **Invariance:** Pristine natural images satisfy $R_M \approx R_{-M}$ and $S_M \approx S_{-M}$ even under high texture, eliminating texture-induced false positives!

### 5.2 Sample Pair Analysis (SPA)
- Evaluates multisets of adjacent pixel differences $(u, v)$ classified by parity $u \pmod 2, v \pmod 2$.
- Solves finite-state trace equation for $p$. Corroborates RS analysis.

---

## 6. Calibrated Decision Fusion Engine

```
                           ┌──────────────────────────┐
                           │    Uploaded Specimen     │
                           └─────────────┬────────────┘
                                         │
                 ┌───────────────────────┴───────────────────────┐
                 ▼                                               ▼
   ┌───────────────────────────┐                   ┌───────────────────────────┐
   │   Traditional Forensic    │                   │   SRM Residual Deep CNN   │
   │  - RS Analysis (p_RS)     │                   │  - SRM High-Pass Filter   │
   │  - Sample Pair Analysis   │                   │  - Native Crop (No Resize)│
   │  - Adaptive Chi-Square    │                   │  - TLU Edge Truncation    │
   │  - Texture Variance Norm  │                   │  - Average Pooling        │
   └─────────────┬─────────────┘                   └─────────────┬─────────────┘
                 │                                               │
                 │   Traditional Evidence Score                  │  CNN Stego Posterior
                 └───────────────────────┬───────────────────────┘
                                         ▼
                 ┌───────────────────────────────────────────────┐
                 │       Extraction Verification Override        │
                 │   - Magic bytes detected? (PNG, JPG, ZIP...)  │
                 │   - High-prob UTF-8 header + length match?    │
                 │   --> If YES: Stego Confirmed (1.0)           │
                 └───────────────────────┬───────────────────────┘
                                         ▼
                 ┌───────────────────────────────────────────────┐
                 │          Calibrated Bayesian Fusion           │
                 │  - Symmetric RS & SPA check: p < 0.02         │
                 │    --> Suppress texture false positives       │
                 │  - Linear/Logistic combination:               │
                 │    Score = 0.65 * CNN + 0.35 * Trad           │
                 │  - Margins: COVER < 0.38, LIKELY STEGO > 0.62 │
                 │             UNCERTAIN: [0.38, 0.62]           │
                 └───────────────────────┬───────────────────────┘
                                         ▼
                 ┌───────────────────────────────────────────────┐
                 │       Final Verdict & Forensic Report         │
                 └───────────────────────────────────────────────┘
```

---

## Summary of Completed Changes

| Component | Previous Flawed Implementation | Improved Scientific Implementation |
|---|---|---|
| **Image Preprocessing** | Bilinear interpolation resize to $224 \times 224$ (erased LSB data). | Un-interpolated native cropping ($128 \times 128 / 256 \times 256$) or full-res residual extraction. |
| **Normalization** | Macro ImageNet mean/std (buried noise signals). | Zero-mean residual normalization and $[-3, 3]$ clipping. |
| **CNN Pre-filter** | Single Laplacian layer mixed with RGB. | Multi-kernel SRM residual filter bank (1st order, 2nd order, 3x3 Laplacian, 5x5 KV). |
| **Pooling in CNN** | Max pooling (favored semantic edges). | Average pooling (preserves residual noise statistics). |
| **Traditional LSB** | Global Shannon entropy $> 0.90$ (failed on low payload, tripped on texture). | **RS Steganalysis** & **Sample Pair Analysis** with exact analytical payload rate estimation. |
| **Chi-Square** | Inverted ratio yielding false positives on flat images. | Degrees-of-freedom adjusted $p$-value with minimum bin thresholding. |
| **Texture Invariance** | None; any textured photo got classified as stego. | RS symmetry check ($R_M \approx R_{-M}$); texture shifts both groups identically. |
| **Payload Extraction** | Passive search without feedback. | Active verification: magic signatures and length-prefixed ASCII override stego to $1.0$. |
| **Dataset Splitting** | Vulnerable to cross-split leakage. | Strict source-level grouping ($70\%$ train, $15\%$ val, $15\%$ test). |
