# WSP-OCR: Weight-Space Programmed & Compact OCR in Pure Rust

[![Sponsor](https://img.shields.io/github/sponsors/KotalaKishanReddy?label=Sponsor&logo=github&color=ea4aaa)](https://github.com/sponsors/KotalaKishanReddy)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-Pure%20std%20Inference-orange?logo=rust)](Cargo.toml)
[![Kaggle Models](https://img.shields.io/badge/Kaggle-wsp--ocr--3m-20BEFF?logo=kaggle)](https://www.kaggle.com/models/kotalakishanreddy/wsp-ocr-3m)
[![Parameters](https://img.shields.io/badge/Params-2.3M%20--%204.04M-blue)](#model-zoo)
[![Multi-Font OCR](https://img.shields.io/badge/Multi--Font%20OCR-100.0%25-brightgreen)](#top-11-open-source-ocr-benchmarks-wsp-rescrnn-4m-v3)
[![EMNIST Digits](https://img.shields.io/badge/EMNIST%20Digits-99.08%25-brightgreen)](#top-11-open-source-ocr-benchmarks-wsp-rescrnn-4m-v3)
[![ICDAR2013](https://img.shields.io/badge/ICDAR2013-81.97%25-blue)](#top-11-open-source-ocr-benchmarks-wsp-rescrnn-4m-v3)
[![IIIT5K 1-CER](https://img.shields.io/badge/IIIT5K%201--CER-90.80%25-brightgreen)](#top-11-open-source-ocr-benchmarks-wsp-rescrnn-4m-v3)

A compact `2.3M–4.04M` parameter OCR suite built in pure Rust (`std` inference, zero ML runtime dependencies), combining **analytical weight-space programming** (Gabor wavelets, topological motif filters, and Tikhonov/Ridge Gram-LDA constructed with zero training) with **Gabor-seeded ResCRNN, BatchNorm weight fusion, Weight-Space SWA, and `{-1, 0, +1}` ternary quantization**.

---

## Model Zoo

| Model | File | Params | Precision | Highlights |
| :--- | :--- | ---: | :--- | :--- |
| **`WSP-ResCRNN-4M v3`** | `ocr_rescrnn_4m.wsp` | `4,043,135` | `FP32` (BN-fused) | **100.0%** Multi-Font Printed, **98.89%–99.08%** EMNIST Digits, **81.97%** ICDAR2013, **76.83%** IIIT5K (**90.80%** 1-CER) |
| **`WSP-CRNN-2.3M`** | `ocr_ctc_2m.wsp` | `2,300,607` | `FP32` (BN-fused) | Gabor-init 5-Conv + 2-BiGRU + CTC + Weight-Space SWA (**70.50%** IIIT5K) |
| **`TernaryCRNN-2.3M`** | `ocr_ternary_2m.wsp` | `2,293,376` | **99.7% Ternary `{-1,0,+1}`** | BitNet b1.58 STE + Knowledge Distillation (**63.60%** IIIT5K Rust) |
| **`WSP-OCR-4M` (0-Train)** | `ocr_wsp_3m.wsp` | `3,996,383` | `FP32` (Analytical) | **Zero training, zero backprop, zero datasets** — **96.8%** `SourceCodePro-Bold`, **60.73%** EMNIST Digits, **15.43%** IIIT5K |

---

## Top 11 Open-Source OCR Benchmarks (`WSP-ResCRNN-4M v3`)

| # | Benchmark | Domain | Greedy | Beam + PolTTA | Metric |
| :-: | :--- | :--- | :---: | :---: | :--- |
| 1 | **Multi-Font Printed OCR** (310 chars, 5 fonts) | Printed Alnum | **100.00%** (`310/310`) | — | Char Acc CI (`99.03%` CS) |
| 2 | **EMNIST Digits** (10,000 test) | Handwritten Digits | **98.89%** (`9889/10000`) | — | Accuracy (`99.08%` in v13) |
| 3 | **MNIST** (10,000 test) | Handwritten Digits | **97.23%** (`9723/10000`) | — | Accuracy (`98.67%` in v13) |
| 4 | **ICDAR2013** (1,015 words) | Focused Scene Text | **80.59%** (`818/1015`) | **81.97%** (`832/1015`) | Word Acc CI (`93.71%` 1-CER) |
| 5 | **IIIT5K** (3,000 words) | Scene Text | **75.97%** (`2279/3000`) | **76.83%** (`2305/3000`) | Word Acc CI (`90.80%` 1-CER) |
| 6 | **SVT** (647 words) | Street View Text | **67.39%** (`436/647`) | **68.32%** (`442/647`) | Word Acc CI (`88.04%` 1-CER) |
| 7 | **SVTP** (645 words) | Perspective Scene | **50.54%** (`326/645`) | **49.92%** (`322/645`) | Word Acc CI (`78.14%` 1-CER) |
| 8 | **ICDAR2015** (2,077 words) | Incidental Scene | **44.97%** (`934/2077`) | **45.74%** (`950/2077`) | Word Acc CI (`74.69%` 1-CER) |
| 9 | **SVHN** (10,585 crops) | House Numbers | **38.49%** (`4074/10585`) | — | Word Acc CI (`54.69%` 1-CER) |
| 10 | **CTW1500** (2,685 alnum crops) | Curved Scene Text | **31.51%** (`846/2685`) | — | Word Acc CI (`61.14%` 1-CER) |
| 11 | **IAM Words** (4,352 alnum words) | Handwriting Words | **9.05%** (`394/4352`) | — | Word Acc CI (`45.32%` 1-CER) |

> **Decoding Modes:**  
> - **Greedy:** Takes the single highest-probability token at each of the `40` CTC time frames and collapses repeats/blanks.  
> - **Beam + PolTTA:** Runs **CTC Prefix Beam Search** (`beam=6`, summing probabilities over valid alignments) combined with **Polarity Test-Time Augmentation** (evaluating both normal and inverted-polarity inputs and selecting the higher-confidence prediction).

---

## Analytical Architecture (`WSP-OCR-4M`, `3,996,383` Params, 0 Training)

| Layer | Shape | Params | Analytical Weight-Space Construction |
| :--- | :--- | ---: | :--- |
| `Conv1` | `1 -> 64` (`5x5`, pad `2`) + ReLU | 1,664 | 32 oriented Gabor wavelets, 8 LoG blob/hole detectors, 16 L/T/X/arc junction filters, 8 Sobel-Scharr gradients |
| `Conv2` | `64 -> 128` (`3x3`, pad `1`) + ReLU | 73,856 | 32 collinear thinning filters, 32 curve/arc detectors, 32 topological motif detectors, 32 Gaussian shift-tolerance channels |
| `Pool1` | `MaxPool2d(2x2)` | 0 | `32x32 -> 16x16` |
| `Conv3` | `128 -> 256` (`3x3`, pad `1`) + ReLU | 295,168 | 64 regional part detectors, 64 curvature co-occurrence channels, 64 negative-space cavity detectors, 64 multi-scale channels |
| `Pool2` | `MaxPool2d(2x2)` | 0 | `16x16 -> 8x8` (`16,384`-D feature vector) |
| `FC4` | `16,384 -> 220` + ReLU | 3,604,700 | **Bank A (95)**: 94-class Tikhonov/Ridge Gram-LDA ($\lambda=2.5$)<br>**Bank B (62)**: 62-class Heavy-Bold Negative-Shear Gram-LDA<br>**Bank C (62)**: 62-class Heavy-Bold Positive-Shear Gram-LDA |
| `FC5` | `220 -> 95` | 20,995 | Calibrated 3-bank readout + Bayesian symbol log-priors |

---

## Version History (v1 – v14)

### IIIT5K Scene-Text OCR (3,000 real-world word images)

| Version | Configuration | Word Acc (CI Alnum) | Word Acc (Exact CS) | 1 - CER (NED) |
| :--- | :--- | :---: | :---: | :---: |
| **v1 (0-Train, 3.01M)** | Baseline (`lambda=0.65` Gram-LDA, global threshold) | 3.43% (103/3000) | 1.50% (45/3000) | 10.17% |
| **v2 (0-Train, 3.01M)** | Polarity + Otsu thresholding + recursive valley-split + `Conv1` noise-gating | 11.87% (356/3000) | 4.00% (120/3000) | 37.95% |
| **v3 (0-Train, 3.01M)** | Multi-thickness (`1.5..4.0px`) & bi-directional shear prototypes + edge-noise filter | 12.70% (381/3000) | 4.57% (137/3000) | 38.18% |
| **v4 (0-Train, 3.01M)** | 62-class alnum Gram-LDA + un-orthogonalized symbols | 3.43% (103/3000) | 1.50% (45/3000) | 19.85% |
| **v5 (0-Train, 3.01M)** | Unified 94-class `lambda=0.50` Gram-LDA + `-1.2` symbol log-prior | 12.60% (378/3000) | 4.50% (135/3000) | 38.03% |
| **v6 (0-Train, 3.996M)** | 3-Bank Gram-LDA (`lambda=2.5`) + 8-CCA + `typ_h * 1.40` valley split | 14.17% (425/3000) | 5.57% (167/3000) | 42.53% |
| **v7 (0-Train, 3.996M)** | Handwritten digit variants + min-max stretch + 2x small-crop upscale | 15.40% (462/3000) | **6.03%** (181/3000) | 43.13% |
| **v8 (0-Train, 3.996M)** | `±9°` rotation & `0.72×` condensed analytical prototypes + side-bar filter | **15.43%** (463/3000) | 5.93% (178/3000) | 43.20% |
| **v9 (0-Train, 3.996M)** | Illumination flattening + English Bigram Viterbi + Quadrature `Conv2` | 14.87% (446/3000) | 5.87% (176/3000) | **43.47%** |
| **v10 (`WSP-CRNN-2.3M`)** | Gabor-init 5-Conv + 2-BiGRU + CTC (`2,300,607` fused params, RTX 3050 + SWA) | **68.90%** Rust / **69.73%** PT | **38.43%** Rust / **39.13%** PT | **87.26%** |
| **v11 (`TernaryCRNN-2.3M`)** | **99.7% Ternary `{-1,0,+1}`** (`2,293,376` ternary params, STE + KD) | **63.60%** Rust / **63.77%** PT | **34.87%** Rust | **84.39%** |
| **v12 (`WSP-CRNN-2.3M`)** | Round 10 fine-tune (`lr=1e-4`) + Weight-Space SWA (3 ckpts) | **69.60%** Rust / **70.50%** PT | **38.63%** Rust / **39.30%** PT | **87.42%** |
| **v13 (`WSP-ResCRNN-4M`)** | Gabor-init ResNet (3 ResBlocks) + 2-BiGRU + CTC (`4,043,135` fused params, SWA) | **75.13%** Rust / **75.47%** PT | **40.17%** Rust / **40.63%** PT | **90.19%** Rust / **90.63%** PT |
| **v14 (`WSP-ResCRNN-4M v3`)** | Multi-task fine-tune + **CTC Prefix Beam Search + Polarity TTA** | **75.97%** greedy / **76.83%** Beam+PolTTA | **41.10%** / **41.77%** | **90.41%** / **90.80%** |

### EMNIST Digits & Multi-Font Printed OCR
- **EMNIST Digits:** `99.08%` (`v13`, 10k test) · `98.89%` (`v14`, 10k test) · `60.73%` (`v8` 0-training analytical, 40k test)
- **Multi-Font Printed Alnum (62 classes, 5 fonts):** `100.00%` CI / `99.03%` CS (`v14`) · `75.5%` Top-1 / `90.3%` `SourceCodePro-Bold` (`v1`, 0-training) · `96.8%` `SourceCodePro-Bold` (`v6`, 0-training)

---

## Quick Start

```bash
cargo build --release

# 1. Analytically construct & save zero-training weights (ocr_wsp_3m.wsp, 15.24 MB)
./target/release/ocr-weightspace build

# 2. Run OCR on a line/page image or single glyph
./target/release/ocr-weightspace predict path/to/image.png
./target/release/ocr-weightspace predict path/to/char.png --char

# 3. Evaluate benchmarks in pure Rust
./target/release/ocr-weightspace eval
./target/release/ocr-weightspace iiit5k /tmp/iiit5k_test 3000
./target/release/ocr-weightspace iiit5k-ctc /tmp/iiit5k_test 3000 --weights ocr_ctc_2m.wsp
./target/release/ocr-weightspace iiit5k-ctc /tmp/iiit5k_test 3000 --weights ocr_ternary_2m.wsp
./target/release/ocr-weightspace iiit5k-res
./target/release/ocr-weightspace emnist-digits /tmp/emnist_digits 40000
```

## License
MIT — see [LICENSE](LICENSE).
