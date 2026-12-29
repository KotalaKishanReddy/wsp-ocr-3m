# WSP-OCR: Compact OCR with Readable Pure-Rust Inference

[![Sponsor](https://img.shields.io/github/sponsors/KotalaKishanReddy?label=Sponsor&logo=github&color=ea4aaa)](https://github.com/sponsors/KotalaKishanReddy)
[![Rust CI](https://github.com/KotalaKishanReddy/wsp-ocr-3m/actions/workflows/ci.yml/badge.svg)](https://github.com/KotalaKishanReddy/wsp-ocr-3m/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-Pure%20std%20Inference-orange?logo=rust)](Cargo.toml)
[![Kaggle Models](https://img.shields.io/badge/Kaggle-wsp--ocr--3m-20BEFF?logo=kaggle)](https://www.kaggle.com/models/kotalakishanreddy/wsp-ocr-3m)
[![Parameters](https://img.shields.io/badge/Params-2.3M%20--%204.04M-blue)](#model-zoo)
[![ICDAR2013](https://img.shields.io/badge/ICDAR2013-81.97%25-blue)](#reproducible-benchmark-suite)

A compact **`2.3M–4.04M` parameter OCR suite** with readable, pure-Rust `std` inference (zero ML runtime dependencies), combining **Gabor-seeded convolutional stems**, **BatchNorm weight fusion**, **Weight-Space SWA**, and **CTC Prefix Beam Search + Polarity TTA**.

> **Honest Scope & Dependencies:**
> - **Pure-Rust inference:** All CNN, ResBlock, BiGRU, and CTC beam decoding run in pure `std` Rust (`src/`). Native `PGM` images require zero external tools; `PNG`/`JPG` inputs shell out to ImageMagick (`magick` or `convert`) in `src/image_io.rs`.
> - **Ternary weights (`ocr_ternary_2m.wsp`):** Weights are `99.7%` quantized to `{-1, 0, +1}` via BitNet b1.58 STE + knowledge distillation, but stored in `FP32` `WSPCTC01` format (`9.2 MB`) for unified `CtcNet` inference (2-bit packed kernels are not yet implemented).
> - **Zero-training analytical OCR (`ocr_wsp_3m.wsp`, `3,996,383` params):** Archived as an experiment in [experiments/](experiments/).

---

## Model Zoo

| Model | File | Params | Precision | Description |
| :--- | :--- | ---: | :--- | :--- |
| **`WSP-ResCRNN-4M v3`** *(Default)* | `ocr_rescrnn_4m.wsp` | `4,043,135` | `FP32` (BN-fused) | Gabor-init ResNet (3 ResBlocks) + 2-BiGRU + CTC (`32×160 → 40` frames) |
| **`WSP-CRNN-2.3M`** | `ocr_ctc_2m.wsp` | `2,300,607` | `FP32` (BN-fused) | Gabor-init 5-Conv + 2-BiGRU + CTC + Weight-Space SWA |
| **`TernaryResCRNN-8M`** *(Packed 2-bit)* | `ocr_ternary_8m.wsp` | `8,763,465` | **2-bit Packed `{-1,0,+1}` (`2.27 MB`)** | W1.58A8 QAT + KD from `15M` teacher (**74.17%** IIIT5K, **78.42%** IC13, **80.27%** SVHN, **53.75%** IAM) |
| **`TernaryCRNN-2.3M`** | `ocr_ternary_2m.wsp` | `2,293,376` | `{-1, 0, +1}` in `FP32` | BitNet b1.58 STE + KD (`99.7%` ternary values) |
| **`WSP-OCR-4M`** *(Experiment)* | `ocr_wsp_3m.wsp` | `3,996,383` | `FP32` (Analytical) | 0-training analytical Gabor/LoG + 3-Bank Gram-LDA (`15.43%` IIIT5K) |

---

## Quick Start

```bash
cargo test
cargo build --release

# Predict on any word/text image (defaults to ocr_rescrnn_4m.wsp)
./target/release/ocr-weightspace predict path/to/word.png
./target/release/ocr-weightspace predict path/to/word.png --beam

# Select any model explicitly (auto-detects WSPTRN01 / WSPRCTC1 / WSPCTC01 / WSPOCR01)
./target/release/ocr-weightspace predict path/to/word.png --weights ocr_ternary_8m.wsp --beam
./target/release/ocr-weightspace predict path/to/word.png --weights ocr_ctc_2m.wsp
./target/release/ocr-weightspace predict path/to/word.png --weights ocr_ternary_2m.wsp
./target/release/ocr-weightspace predict path/to/char.png --char --weights ocr_wsp_3m.wsp
```

---

## Reproducible Benchmark Suite

All evaluation and training code is in [`scripts/`](scripts/):
- [`scripts/reproduce_benchmarks.py`](scripts/reproduce_benchmarks.py) — downloads official HuggingFace test splits and reproduces the benchmark table.
- [`scripts/train_rescrnn.py`](scripts/train_rescrnn.py) — `WSP-ResCRNN-4M` training + Gabor initialization + Weight-Space SWA.
- [`scripts/train_ternary_w158a8.py`](scripts/train_ternary_w158a8.py) — `TernaryResCRNN-8M` (`W1.58A8` QAT + KD from `15M` teacher, exports 2-bit packed `WSPTRN01`).
- [`scripts/train_wsp_15m.py`](scripts/train_wsp_15m.py) — `WSP-ResSECRNN-15M` (`48×192`, Weight-Space Net2WiderNet transfer from `4M`) experimental script.

```bash
python3 scripts/reproduce_benchmarks.py --arch res4m --ckpt /path/to/rescrnn_v3_best.pt --beam
```

### Benchmark Results (`WSP-ResCRNN-4M v3`, `4.04M` params)

| # | Benchmark | Domain | Greedy | Beam + PolTTA | Metric |
| :-: | :--- | :--- | :---: | :---: | :--- |
| 1 | **EMNIST Digits** (10,000 test) | Handwritten Digits | **98.89%** (`99.08%` v13) | — | Accuracy |
| 2 | **MNIST** (10,000 test) | Handwritten Digits | **97.23%** (`98.67%` v13) | — | Accuracy |
| 3 | **ICDAR2013** (1,015 words) | Focused Scene Text | **80.59%** (`818/1015`) | **81.97%** (`832/1015`) | Word Acc CI (`93.71%` 1-CER) |
| 4 | **IIIT5K** (3,000 words) | Scene Text | **75.97%** (`2279/3000`) | **76.83%** (`2305/3000`) | Word Acc CI (`90.80%` 1-CER) |
| 5 | **SVT** (647 words) | Street View Text | **67.39%** (`436/647`) | **68.32%** (`442/647`) | Word Acc CI (`88.04%` 1-CER) |
| 6 | **SVTP** (645 words) | Perspective Scene | **50.54%** (`326/645`) | **49.92%** (`322/645`) | Word Acc CI (`78.14%` 1-CER) |
| 7 | **ICDAR2015** (2,077 words) | Incidental Scene | **44.97%** (`934/2077`) | **45.74%** (`950/2077`) | Word Acc CI (`74.69%` 1-CER) |
| 8 | **SVHN** (10,585 crops) | House Numbers | **38.49%** (`4074/10585`) | — | Word Acc CI (`54.69%` 1-CER) |
| 9 | **CTW1500** (2,685 alnum crops) | Curved Scene Text | **31.51%** (`846/2685`) | — | Word Acc CI (`61.14%` 1-CER) |
| 10 | **IAM Words** (4,352 alnum words) | Handwriting Words | **9.05%** (`394/4352`) | — | Word Acc CI (`45.32%` 1-CER) |
| 11 | **Multi-Font Printed** (310 chars, 5 fonts) | Printed Smoke Test | **100.00%** (`310/310`) | — | Char Acc CI (`99.03%` CS) |

> **Training Data Disclosure & Validation Note:**  
> `WSP-ResCRNN-4M v3` was trained on `Ransaka/MJSynth_small` (`val-00000` + `val-00001`), `MiXaiLL76/IIIT5K_OCR` (`train`), `MiXaiLL76/ICDAR2013_OCR` (`train`), `Bekhouche/SVT_STR` (`train`), `EMNIST Digits` (`train`), and synthetic rendered fonts. Earlier iterations (`v1–v13`) checked progress directly against the `IIIT5K` test split; for strict out-of-sample protocol, `scripts/train_wsp_15m.py` separates training splits from held-out test splits.

> **Decoding Modes:**  
> - **Greedy:** Argmax per frame across `40` CTC timesteps, collapsing repeats and blanks.  
> - **Beam + PolTTA:** CTC Prefix Beam Search (`beam=6`) summing alignment probabilities + Polarity Test-Time Augmentation (evaluating normal and inverted inputs and selecting higher frame confidence).

---

## License
MIT — see [LICENSE](LICENSE).
