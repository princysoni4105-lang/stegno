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

## 2. Framework Architecture

```
                 SUSPICIOUS IMAGE
                        |
                        v
              IMAGE VALIDATION & HASHING
          (MIME, Header, Integrity, SHA-256)
                        |
                        v
             PREPROCESSING & DECOMPOSITION
                        |
       +----------------+----------------+
       |                                 |
       v                                 v
TRADITIONAL FORENSIC ANALYSIS    DEEP LEARNING PIPELINE
 - Metadata & EXIF Audit          - PyTorch CNN Classifier
 - 24-Plane Bit Decomposition     - Cover vs. Stego Posterior
 - LSB 0/1 Distribution & Entropy - Technique Identification
 - Chi-Square Goodness-of-Fit       (LSB, PVD, DCT, FFT)
 - Neighbor Pixel Correlation
       |                                 |
       +----------------+----------------+
                        |
                        v
              HYBRID DECISION ENGINE
             (Score Fusion & Calibrated
                 Uncertainty Band)
                        |
                        v
         CLASSIFICATION & TECHNIQUE PREDICTION
            [COVER / LIKELY STEGO / UNCERTAIN]
                        |
                        v
            FORENSIC EXTRACTION ENGINE
        (Bitstream parsing, UTF-8 validity,
           Magic byte signature checks)
                        |
                        v
         AUDITABLE FORENSIC REPORTING
          (Interactive UI, HTML & JSON)
```

---

## 3. Technology Stack

- **Backend**: Python 3.10+ / 3.11+, FastAPI, Uvicorn, Python-Multipart
- **Computer Vision & Image Processing**: OpenCV (`opencv-python-headless`), Pillow (`PIL`), NumPy, SciPy, scikit-image
- **Machine Learning & Deep Learning**: PyTorch (`torch`, `torchvision`), scikit-learn
- **Data & Statistical Analysis**: Pandas, SciPy Stats
- **Visualization & Artifact Generation**: Matplotlib
- **Testing & Verification**: Pytest
- **Frontend**: Clean modern responsive web UI with real-time interactive bit-plane rendering, hex viewer, and forensic reports

---

## 4. Installation & Setup

### Windows Installation:
```powershell
# 1. Create a virtual environment
python -m venv .venv

# 2. Activate virtual environment
.venv\Scripts\activate

# 3. Upgrade pip and install dependencies
pip install -r requirements.txt
```

### Linux / macOS Installation:
```bash
# 1. Create a virtual environment
python3 -m venv .venv

# 2. Activate virtual environment
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 5. Running the Application

Start the FastAPI application with Uvicorn:

```bash
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Access the application in your browser:
**URL:** [http://127.0.0.1:8000](http://127.0.0.1:8000)

---

## 6. Project Directory Structure

```
stego-analysis-framework/
├── app/
│   ├── __init__.py
│   ├── main.py                     # FastAPI application setup & lifecycle
│   ├── routes.py                   # REST endpoints (POST /analyze, POST /extract, etc.)
│   └── services/
│       ├── analyzer.py             # Orchestrates traditional & bit-plane analysis
│       ├── predictor.py            # CNN inference service
│       ├── extraction_service.py   # Payload recovery service
│       └── report_service.py       # JSON & HTML forensic report builder
├── analysis/
│   ├── __init__.py
│   ├── metadata.py                 # EXIF & format metadata extractor
│   ├── image_statistics.py         # Summary statistics & feature vector builder
│   ├── lsb_analysis.py             # LSB 0/1 ratio, variance & LSB entropy
│   ├── bitplane_analysis.py        # 8-bit slice decomposition across RGB
│   ├── entropy.py                  # Shannon entropy calculation
│   ├── chi_square.py               # Pairs of Values Chi-Square attack
│   ├── pixel_correlation.py        # Horizontal, vertical, diagonal Pearson correlation
│   └── visualization.py            # Bitplane slicing & plot generators
├── extraction/
│   ├── __init__.py
│   ├── lsb_extractor.py            # Bit-to-byte extraction pipelines
│   ├── payload_detector.py         # Text entropy & UTF-8 character scoring
│   ├── file_signatures.py          # Magic bytes dictionary (PNG, JPG, PDF, ZIP, etc.)
│   └── extraction_manager.py       # Multi-strategy extraction controller
├── ml/
│   ├── __init__.py
│   ├── dataset.py                  # PyTorch Dataset loader with source-ID leakage protection
│   ├── model.py                    # StegoNet architecture & technique classifier
│   ├── train.py                    # Training script with early stopping & scheduler
│   ├── evaluate.py                 # Comprehensive metrics calculator
│   ├── predict.py                  # Standalone inference helper
│   └── checkpoints/                # Model weights storage
├── fusion/
│   ├── __init__.py
│   └── decision_engine.py          # Calibrated fusion of traditional & CNN scores
├── dataset/
│   ├── cover/                      # Unaltered baseline images
│   ├── lsb/                        # LSB steganograms
│   ├── pvd/                        # Pixel Value Differencing steganograms
│   ├── dct/                        # Frequency domain DCT steganograms
│   ├── fft/                        # FFT steganograms
│   └── dataset.csv                 # Source-tracked metadata index
├── uploads/                        # Isolated uploaded images
├── extracted/                      # Recovered forensic payload files
├── results/
│   ├── reports/                    # Generated JSON and HTML reports
│   ├── figures/                    # Confusion matrices and ROC curves
│   ├── metrics/                    # Training and validation history
│   └── bitplanes/                  # Rendered bitplane images
├── templates/
│   └── index.html                  # Jinja2 template for report/UI
├── static/
│   ├── css/style.css               # Styling
│   └── js/app.js                   # Client-side controller
├── tests/                          # Pytest test suite
├── experiments/                    # Experiment runners for RQ1-RQ6
├── requirements.txt
├── config.yaml
├── README.md
└── RESEARCH_NOTES.md
```

---

## 7. Model Training & Evaluation

### Training the Model:
```bash
python ml/train.py
```
Outputs:
- Checkpoints saved to `ml/checkpoints/best_model.pth`
- Loss curves saved to `results/metrics/training_loss.csv`
- Visual diagnostics saved to `results/figures/training_curve.png`

### Evaluating the Model:
```bash
python ml/evaluate.py
```
Computes and reports:
- Accuracy, Precision, Recall, F1-Score, Specificity
- Area Under ROC Curve (ROC-AUC)
- False Positive Rate (FPR), False Negative Rate (FNR)
- Generates `results/figures/confusion_matrix.png` and `results/figures/roc_curve.png`

### Running Experiments (RQ1 - RQ6):
```bash
python experiments/run_experiments.py
```

### Running the Test Suite:
```bash
pytest tests/ -v
```

---

## 8. Research Integrity & Limitations

- **No Results Fabrication**: All accuracy, ROC-AUC, and extraction metrics reported by this framework reflect real experimental execution.
- **Strict Leakage Prevention**: When cover and stego variants share the same parent image (`source_id`), all variants are strictly partitioned into the identical split (`train`, `val`, or `test`).
- **Extraction Scope**: Steganalysis detection does not guarantee payload decodability. If steganography uses high-order encryption, custom pseudorandom path keys, or non-LSB frequency algorithms, the system flags the presence of steganography while accurately declaring extraction `FAILED` or `NOT_SUPPORTED`.
