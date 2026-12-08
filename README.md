# Hybrid Image Steganalysis and Hidden Data Extraction Framework

An end-to-end cybersecurity digital forensics and steganography detection system combining statistical pixel analysis, bit-plane decomposition, deep convolutional neural networks (CNN), decision-level fusion, technique identification, and structured payload extraction.

---

## 1. Project Overview

Digital steganography conceals sensitive or unauthorized payloads within innocent digital carriers such as digital images. Traditional steganalysis methods rely on statistical anomalies (e.g., pairs of values chi-square tests, sample variance, pixel correlation coefficients, and Shannon entropy), which perform well on specific spatial embeddings (like sequential LSB) but struggle with adaptive or frequency-domain embedding algorithms. Conversely, deep convolutional neural networks (CNNs) learn high-order residual patterns across spatial and transform domains but can act as opaque black boxes.

This project delivers a **hybrid framework** that combines:
1. **Traditional Statistical Steganalysis**: Bit-plane decomposition (8 planes × 3 color channels), Least Significant Bit (LSB) statistical variance, Shannon entropy analysis, Chi-Square goodness-of-fit testing, and horizontal/vertical/diagonal Pearson pixel correlation.
2. **Convolutional Neural Network (CNN)**: Deep residual feature extraction for binary cover-vs-stego discrimination and multi-class technique identification (LSB, PVD, DCT, FFT).
3. **Decision-Engine Fusion**: Validation-calibrated weighting between empirical statistical anomalies and CNN posterior probabilities with a dedicated `UNCERTAIN` classification boundary.
4. **Forensic Payload Extraction**: Multi-mode bit extraction (RGB sequential, channel-isolated, plane-targeted), character distribution tests (printable ratio, ASCII/UTF-8 validation), and magic file signature matching (PNG, JPEG, PDF, ZIP, GIF, WAV, MP3).
5. **Interactive Web Interface & Automated Forensic Reporting**: Comprehensive dashboard displaying visual bit-planes, statistical metrics, interactive extraction inspector, downloadable JSON, and audit-ready HTML forensic reports.

---

## 2. Quickstart & Localhost Execution

### Environment Setup:
```powershell
# Windows
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

```bash
# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run Web Application:
```bash
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```
Open **http://127.0.0.1:8000** in your web browser.

---

## 3. Command Reference

| Task | Command |
|---|---|
| Run Application | `python -m uvicorn app.main:app --reload` |
| Train Model | `python ml/train.py` |
| Evaluate Model | `python ml/evaluate.py` |
| Run Experiments | `python experiments/run_experiments.py` |
| Run Tests | `pytest tests/ -v` |
