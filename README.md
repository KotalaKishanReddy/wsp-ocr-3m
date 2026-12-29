# WSP-OCR: Compact & 2-Bit Ternary OCR with Pure-Rust Inference

[![Sponsor](https://img.shields.io/github/sponsors/KotalaKishanReddy?label=Sponsor&logo=github&color=ea4aaa)](https://github.com/sponsors/KotalaKishanReddy)
[![Rust CI](https://img.shields.io/github/actions/workflow/status/KotalaKishanReddy/wsp-ocr-3m/ci.yml?branch=main&label=Rust%20CI)](https://github.com/KotalaKishanReddy/wsp-ocr-3m/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-Pure%20std%20Inference-orange?logo=rust)](Cargo.toml)
[![Kaggle Models](https://img.shields.io/badge/Kaggle-wsp--ocr--3m-20BEFF?logo=kaggle)](https://www.kaggle.com/models/kotalakishanreddy/wsp-ocr-3m)
[![Parameters](https://img.shields.io/badge/Params-2.3M%20--%208.76M-blue)](#model-zoo)
[![2-Bit Ternary](https://img.shields.io/badge/2--Bit%20Ternary-2.27%20MB-purple)](#model-zoo)

A compact **`2.3M–8.76M` parameter OCR suite** with readable, pure-Rust `std` inference (zero ML runtime dependencies), combining **Gabor-seeded convolutional stems**, **BatchNorm weight fusion**, **2-bit packed `{-1, 0, +1}` ternary quantization (`WSPTRN01`)**, and **CTC Prefix Beam Search + Polarity TTA**.

> **Honest Scope & Dependencies:**
> - **Pure-Rust inference:** All CNN, ResBlock, 2-bit ternary unpacking, BiGRU, and CTC beam decoding run in pure `std` Rust (`src/`). Native `PGM` images require zero external tools; `PNG`/`JPG` inputs shell out to ImageMagick (`magick` with `convert` fallback) in `src/image_io.rs`.
> - **Ternary models:**
>   - `ocr_ternary_8m.wsp` (`WSPTRN01`) packs `8.76M` `{-1, 0, +1}` ternary weights (`conv2..res4, conv5, BiGRU, FC`) at **2 bits/weight (`2.27 MB` on disk)**, keeping the `conv1` input stem in `FP32` and unpacking to `i8` trits at load time.
>   - `ocr_ternary_2m.wsp` (`WSPCTC01`) stores `99.7%` ternary-quantized weights in `FP32` format (`9.2 MB`) for unified `CtcNet` inference.
> - **Zero-training analytical OCR (`ocr_wsp_3m.wsp`, `3,996,383` params):** Archived as an experiment in [experiments/](experiments/).

---

## Model Zoo

| Model | File | Params | Disk Size & Format | Role |
| :--- | :--- | ---: | :--- | :--- |
| **`WSP-ResCRNN-4M v3`** *(Default)* | `ocr_rescrnn_4m.wsp` | `4,043,135` | `16.2 MB` · `FP32` (`WSPRCTC1`) | Pure-Rust scene & printed text (`32×160 → 40` frames) |
| **`TernaryResCRNN-8M`** *(2-Bit Packed)* | `ocr_ternary_8m.wsp` | `8,763,465` | **`2.27 MB`** · **2-bit `{-1,0,+1}`** (`WSPTRN01`) | W1.58A8 QAT + KD (`48×192` aspect-preserving) |
| **`WSP-CRNN-2.3M`** | `ocr_ctc_2m.wsp` | `2,300,607` | `9.2 MB` · `FP32` (`WSPCTC01`) | Compact 5-Conv + 2-BiGRU + CTC (`32×128`) |
| **`TernaryCRNN-2.3M`** | `ocr_ternary_2m.wsp` | `2,293,376` | `9.2 MB` · `{-1,0,+1}` in `FP32` | BitNet b1.58 STE + KD (`32×128`) |
| **`WSP-OCR-4M`** *(Experiment)* | `ocr_wsp_3m.wsp` | `3,996,383` | `16.0 MB` · `FP32` (`WSPOCR01`) | 0-training analytical Gabor/LoG + Gram-LDA (`15.43%` IIIT5K) |
| **`WSP-ResSECRNN-15M`** *(PyTorch)* | `wsp_15m_best.pt` | `15,222,839` | `59 MB` · PyTorch Teacher | `48×192` ResSE + BiGRU teacher (`Net2WiderNet` from `4M`) |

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

All evaluation and training scripts live in [`scripts/`](scripts/):
- [`scripts/reproduce_benchmarks.py`](scripts/reproduce_benchmarks.py) — downloads official HuggingFace test splits and evaluates `--arch res4m`, `trn8m`, or `res15m`.
- [`scripts/train_rescrnn.py`](scripts/train_rescrnn.py) — `WSP-ResCRNN-4M` training + Gabor initialization + Weight-Space SWA.
- [`scripts/train_ternary_w158a8.py`](scripts/train_ternary_w158a8.py) — `TernaryResCRNN-8M` (`W1.58A8` QAT + KD from `15M` teacher, exports 2-bit packed `WSPTRN01`).
- [`scripts/train_wsp_15m.py`](scripts/train_wsp_15m.py) / [`scripts/train_wsp_18m.py`](scripts/train_wsp_18m.py) — `15.22M` teacher and experimental `STN + Transformer` scripts.

```bash
python3 scripts/reproduce_benchmarks.py --arch trn8m --ckpt /path/to/ternary_w158a8_best.pt --beam
```

### Benchmark Comparison (PyTorch Eval with `Beam + PolTTA`, Word Acc CI / 1-CER)

| # | Benchmark | `WSP-ResCRNN-4M v3` (`16.2 MB`) | `TernaryResCRNN-8M` (`2.27 MB`) | `WSP-ResSECRNN-15M` (Teacher) |
| :-: | :--- | :---: | :---: | :---: |
| 1 | **EMNIST Digits** (10,000) | **98.89%** (`99.08%` v13) | — | **99.02%** |
| 2 | **MNIST** (10,000) | **97.23%** (`98.67%` v13) | 61.89% *(low MNIST share)* | **97.19%** |
| 3 | **SVHN** (10,585) | 38.49% *(unseen in 4M)* | **80.27%** (`88.89%` 1-CER) | **86.54%** (`92.53%` 1-CER) |
| 4 | **ICDAR2013** (1,015) | **81.97%** (`93.71%` 1-CER) | **78.42%** (`91.93%` 1-CER) | **84.43%** (`94.49%` 1-CER) |
| 5 | **IIIT5K** (3,000) | **76.83%** (`90.80%` 1-CER) | **74.17%** (`89.87%` 1-CER) | **80.17%** (`92.55%` 1-CER) |
| 6 | **SVT** (647) | **68.32%** (`88.04%` 1-CER) | **62.60%** (`84.91%` 1-CER) | **71.56%** (`89.12%` 1-CER) |
| 7 | **IAM Words** (4,352 alnum) | 9.05% *(unseen in 4M)* | **53.75%** (`80.39%` 1-CER) | **65.65%** (`86.40%` 1-CER) |
| 8 | **ICDAR2015** (2,077) | **45.74%** (`74.69%` 1-CER) | **41.21%** (`70.89%` 1-CER) | **49.88%** (`75.46%` 1-CER) |
| 9 | **SVTP** (645) | **49.92%** (`78.14%` 1-CER) | **41.40%** (`72.54%` 1-CER) | **49.15%** (`77.55%` 1-CER) |
| 10 | **CTW1500** (2,685 alnum) | 31.51% *(unseen in 4M)* | **33.74%** (`66.18%` 1-CER) | **40.56%** (`70.62%` 1-CER) |
| 11 | **Multi-Font Printed** (310 chars) | **100.00%** *(smoke test)* | — | — |

> **Honest Training & Validation Disclosure:**
> - `WSP-ResCRNN-4M` and `WSP-ResSECRNN-15M` were trained on public `MJSynth_small` (`val-00000/00001`), `IIIT5K_OCR` (`train`), `ICDAR2013_OCR` (`train`), `SVT_STR` (`train`), `ICDAR2015_OCR` (`train`), `CTW1500_OCR` (`train`), `SVHN_OCR` (`train`), `IAM_words_text_recognition` (`train`), `EMNIST Digits` (`train`), and synthetic fonts. During development, `train_rescrnn.py` and `train_wsp_15m.py` checked checkpoint progress on `IIIT5K`/`IAM` test slices.
> - `scripts/train_ternary_w158a8.py` and `scripts/train_wsp_18m.py` use a held-out tail validation split (`IAM_train[-2000:]`) for checkpoint selection rather than the official test splits (note the `15M` teacher checkpoint used for KD saw `IAM_train`).
> - **Decoding Modes:** `Greedy` takes per-frame argmax across `40`/`48` CTC timesteps; `Beam + PolTTA` runs CTC Prefix Beam Search (`beam=6`) + Polarity Test-Time Augmentation (choosing normal vs. inverted input by non-blank frame confidence).

---

## License
MIT — see [LICENSE](LICENSE).
