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

## Benchmarks (All with 0 Training Epochs)

### 1. EMNIST Digits (40,000 official test images)
- **10-Class Digit Accuracy: `60.73%` (`24,290 / 40,000`)**
- **95-Class Full-ASCII Accuracy: `31.17%` (`12,469 / 40,000`)**

### 2. Multi-Font Printed Alphanumeric OCR (62 classes, 5 unseen system fonts)
- **Overall: `71.6%` Top-1 (`222 / 310`) | `80.6%` Top-3 (`250 / 310`)**
- `SourceCodePro-Bold.otf`: **90.3% Top-1** (96.8% Top-3)
- `FiraSans-SemiBoldItalic.ttf`: **74.2% Top-1** (87.1% Top-3)
- `NotoSerif-MediumItalic.ttf`: **67.7% Top-1** (72.6% Top-3)
- `JetBrainsMonoNL-Medium.ttf`: **64.5% Top-1** (75.8% Top-3)
- `zed-sans-bold.ttf`: **61.3% Top-1** (71.0% Top-3)

### 3. IIIT5K Scene-Text OCR Benchmark (3,000 real-world word images)
See [benchmark_log.md](benchmark_log.md) for the full progression:
- **Loop 1 (Baseline)**: `3.43%` Word Acc | `10.17%` 1-CER
- **Final (`3.996M` + 8-CCA)**: **`15.40%` Word Acc (`462 / 3,000`)** | **`43.13%` 1-CER**

## Quick Start

```bash
cargo build --release

# Analytically construct & save raw weights (ocr_wsp_3m.wsp, 15.24 MB)
./target/release/ocr-weightspace build

# Run OCR on a line/page image or single glyph
./target/release/ocr-weightspace predict path/to/image.png
./target/release/ocr-weightspace predict path/to/char.png --char

# Evaluate on rendered system fonts, IIIT5K, or EMNIST Digits
./target/release/ocr-weightspace eval
./target/release/ocr-weightspace iiit5k /tmp/iiit5k_test 3000
./target/release/ocr-weightspace emnist-digits /tmp/emnist_digits 40000
```

## License
MIT — see [LICENSE](LICENSE).
