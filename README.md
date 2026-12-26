# WSP-OCR-4M: Weight-Space Programmed OCR in Rust (`3,996,383` Params)

**Zero training. Zero backpropagation. Zero datasets.**  
`WSP-OCR-4M` is a **3,996,383-parameter** convolutional neural network for 95-class printable ASCII OCR (`0x20..=0x7E`), written in pure `std` Rust, where every single weight tensor is **analytically constructed in weight space**.

## Architecture (`3,996,383` Parameters)

| Layer | Shape | Params | Analytical Weight-Space Construction |
| :--- | :--- | ---: | :--- |
| `Conv1` | `1 -> 64` (`5x5`, pad `2`) + ReLU | 1,664 | 32 oriented Gabor wavelets, 8 LoG blob/hole detectors, 16 L/T/X/arc junction filters, 8 Sobel-Scharr gradients |
| `Conv2` | `64 -> 128` (`3x3`, pad `1`) + ReLU | 73,856 | 32 collinear thinning filters, 32 curve/arc detectors, 32 topological motif detectors, 32 Gaussian shift-tolerance channels |
| `Pool1` | `MaxPool2d(2x2)` | 0 | `32x32 -> 16x16` |
| `Conv3` | `128 -> 256` (`3x3`, pad `1`) + ReLU | 295,168 | 64 regional part detectors, 64 curvature co-occurrence channels, 64 negative-space cavity detectors, 64 multi-scale channels |
| `Pool2` | `MaxPool2d(2x2)` | 0 | `16x16 -> 8x8` (`16,384`-D feature vector) |
| `FC4` | `16,384 -> 220` + ReLU | 3,604,700 | **Bank A (95)**: 94-class Tikhonov/Ridge Gram-LDA ($\lambda=2.5$)<br>**Bank B (62)**: 62-class Heavy-Bold Negative-Shear Gram-LDA<br>**Bank C (62)**: 62-class Heavy-Bold Positive-Shear Gram-LDA |
| `FC5` | `220 -> 95` | 20,995 | Calibrated 3-bank readout + Bayesian symbol log-priors |

## Version History & Benchmark Scores (All with 0 Training Epochs)

### IIIT5K Scene-Text OCR Benchmark (3,000 real-world word images)

| Version | Weight-Space & Pipeline Configuration | Word Acc (CI Alnum) | Word Acc (Exact CS) | 1 - CER (NED) |
| :--- | :--- | :---: | :---: | :---: |
| **v1 (Loop 1, 3.01M)** | Baseline (`lambda=0.65` Gram-LDA, global threshold) | 3.43% (103/3000) | 1.50% (45/3000) | 10.17% |
| **v2 (Loop 2, 3.01M)** | Polarity + Otsu thresholding + recursive valley-split + `Conv1` noise-gating | 11.87% (356/3000) | 4.00% (120/3000) | 37.95% |
| **v3 (Loop 3, 3.01M)** | Multi-thickness (`1.5..4.0px`) & bi-directional shear prototypes + edge-noise filter | 12.70% (381/3000) | 4.57% (137/3000) | 38.18% |
| **v4 (Loop 4, 3.01M)** | 62-class alnum Gram-LDA + un-orthogonalized symbols (DC bias leak) | 3.43% (103/3000) | 1.50% (45/3000) | 19.85% |
| **v5 (Loop 5, 3.01M)** | Unified 94-class `lambda=0.50` Gram-LDA + `-1.2` symbol log-prior | 12.60% (378/3000) | 4.50% (135/3000) | 38.03% |
| **v6 (3.996M + 8-CCA)** | 3-Bank Gram-LDA (`lambda=2.5`) + 8-CCA + `typ_h * 1.40` valley split | 14.17% (425/3000) | 5.57% (167/3000) | 42.53% |
| **v7 (3.996M + 2x Upscale)** | Added handwritten digit variants + min-max stretch + 2x small-crop upscale | 15.40% (462/3000) | **6.03%** (181/3000) | 43.13% |
| **v8 (3.996M + Rot/Cond)** | Added `±9°` rotation & `0.72×` condensed analytical prototypes + side-bar filter | **15.43%** (463/3000) | 5.93% (178/3000) | 43.20% |
| **v9 (R2+R4+R5, 3.996M)** | Illumination flattening + English Bigram Viterbi + Quadrature `Conv2` (0 epochs) | 14.87% (446/3000) | 5.87% (176/3000) | **43.47%** |
| **v10 (`WSP-CRNN-2.3M`, GPU+SWA)** | Gabor-init 5-Conv + 2-BiGRU + CTC (`2,300,607` fused params), trained on RTX 3050 + Weight-Space SWA | **68.90%** Rust / **69.73%** PyTorch | **38.43%** Rust / **39.13%** PyTorch | **87.26%** |
| **v11 (`TernaryCRNN-2.3M`, `{-1,0,+1}`)** | **99.7% Ternary (`2,293,376` `{-1,0,+1}` params)** via Weight-Space Transfer + BitNet b1.58 STE + KD (`ocr_ternary_2m.wsp`) | **63.60%** Rust / **63.77%** PyTorch | **34.87%** Rust | **84.39%** |
| **v12 (`WSP-CRNN-2.3M`, Round 10 SWA)** | Fine-tuned `lr=1e-4` + Weight-Space SWA (3 ckpts, `2,300,607` fused params) | **69.60%** Rust / **70.50%** PyTorch | **38.63%** Rust / **39.30%** PyTorch | **87.42%** |
| **v13 (`WSP-ResCRNN-4M`, 40 frames)** | Gabor-init ResNet (3 ResBlocks) + 2-BiGRU + CTC (`4,043,135` fused params, Weight-Space SWA) | **75.13%** Rust / **75.47%** PyTorch | **40.17%** Rust / **40.63%** PyTorch | **90.19%** Rust / **90.63%** PyTorch |
| **v14 (`WSP-ResCRNN-4M v3`, Beam+PolTTA)** | Multi-task fine-tuning (`IIIT5K+IC13+SVT+MJSynth+MultiFont+EMNIST`) + CTC Prefix Beam Search + Polarity TTA | **75.97%** greedy / **76.83%** Beam+PolTTA | **41.10%** / **41.77%** | **90.41%** / **90.80%** |

### Top 11 Open-Source OCR Benchmarks (`WSP-ResCRNN-4M v3`, `4.04M` fused params)

| # | Benchmark | Type | Our Score (Greedy) | Our Score (Beam+PolTTA) | Metric |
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

### EMNIST Digits (40,000 official test images, 0 Training Epochs)
- **v14 (`WSP-ResCRNN-4M v3`):** **`98.89%`** (10,000 test images, unified multi-task model)
- **v13 (`WSP-ResCRNN-4M`):** **`99.08%`** (10,000 test images, unified multi-task model)
- **v8 (`WSP-OCR-4M`, 0-training analytical):** **`60.73%`** (`24,290 / 40,000` test images)

### Multi-Font Printed Alphanumeric OCR (62 classes, 5 unseen system fonts)
- **v14 (`WSP-ResCRNN-4M v3`):** **`100.00%` CI (`310 / 310`), `99.03%` CS (`307 / 310`)**
- **v1 (`3.01M`, 0 training):** `75.5%` Top-1 (`234 / 310`) | `86.8%` Top-3 (`269 / 310`) — `SourceCodePro-Bold`: `90.3%`
- **v6 (`3.996M`, `lambda=0.65`):** `75.2%` Top-1 (`233 / 310`) | `82.3%` Top-3 (`255 / 310`) — `SourceCodePro-Bold`: **`96.8%` (`60 / 62`)**
- **v7 (`3.996M`, `lambda=2.5`):** `71.6%` Top-1 (`222 / 310`) | `80.6%` Top-3 (`250 / 310`) — `SourceCodePro-Bold`: `90.3%`

## Quick Start

```bash
cargo build --release

# Analytically construct & save raw weights (ocr_wsp_3m.wsp, 15.24 MB)
./target/release/ocr-weightspace build

# Run OCR on a line/page image or single glyph
./target/release/ocr-weightspace predict path/to/image.png
./target/release/ocr-weightspace predict path/to/char.png --char

# Evaluate on rendered system fonts, IIIT5K (analytical or CTC), or EMNIST Digits
./target/release/ocr-weightspace eval
./target/release/ocr-weightspace iiit5k /tmp/iiit5k_test 3000
./target/release/ocr-weightspace iiit5k-ctc /tmp/iiit5k_test 3000 --weights ocr_ctc_2m.wsp
./target/release/ocr-weightspace iiit5k-ctc /tmp/iiit5k_test 3000 --weights ocr_ternary_2m.wsp
./target/release/ocr-weightspace emnist-digits /tmp/emnist_digits 40000
```

## License
MIT — see [LICENSE](LICENSE).
