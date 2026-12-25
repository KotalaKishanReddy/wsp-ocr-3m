# WSP-OCR-3M: Weight-Space Programmed 3M-Parameter OCR in Rust

**Zero training. Zero backpropagation. Zero datasets.**  
`WSP-OCR-3M` is a **3,007,583-parameter** convolutional neural network for 95-class printable ASCII OCR (`0x20..=0x7E`), written in pure `std` Rust, where every single weight tensor is **analytically constructed in weight space**.

## Architecture (`3,007,583` Parameters)

| Layer | Shape | Params | Analytical Weight-Space Construction |
| :--- | :--- | ---: | :--- |
| `Conv1` | `1 -> 64` (`5x5`, pad `2`) + ReLU | 1,664 | 32 oriented Gabor wavelets, 8 LoG blob/hole detectors, 16 L/T/X/arc junction filters, 8 Sobel-Scharr gradients |
| `Conv2` | `64 -> 128` (`3x3`, pad `1`) + ReLU | 73,856 | 32 collinear thinning filters, 32 curve/arc detectors, 32 topological motif detectors, 32 Gaussian shift-tolerance channels |
| `Pool1` | `MaxPool2d(2x2)` | 0 | `32x32 -> 16x16` |
| `Conv3` | `128 -> 256` (`3x3`, pad `1`) + ReLU | 295,168 | 64 regional part detectors, 64 curvature co-occurrence channels, 64 negative-space cavity detectors, 64 multi-scale channels |
| `Pool2` | `MaxPool2d(2x2)` | 0 | `16x16 -> 8x8` (`16,384`-D feature vector) |
| `FC4` | `16,384 -> 160` + ReLU | 2,621,600 | **Bank A (95)**: Closed-form Tikhonov/Ridge Gram-matrix orthogonalized prototypes $(\mathbf{P}\mathbf{P}^\top + \lambda\mathbf{I})^{-1}\mathbf{P}$<br>**Bank B (64)**: Mean-centered italic/alternate-topology prototypes |
| `FC5` | `160 -> 95` | 15,295 | Calibrated class readout + Bayesian symbol log-priors |

## Benchmarks

### 1. Multi-Font Printed Alphanumeric OCR (62 classes, 5 unseen system fonts)
- `SourceCodePro-Bold.otf`: **90.3% Top-1** (96.8% Top-3)
- `FiraSans-SemiBoldItalic.ttf`: **80.6% Top-1** (90.3% Top-3)
- `zed-sans-bold.ttf`: **71.0% Top-1** (80.6% Top-3)
- `NotoSerif-MediumItalic.ttf`: **69.4% Top-1** (83.9% Top-3)
- `JetBrainsMonoNL-Medium.ttf`: **66.1% Top-1** (82.3% Top-3)
- **Overall**: **75.5% Top-1** | **86.8% Top-3**

### 2. IIIT5K Scene-Text OCR Benchmark (3,000 real-world word images)
See [benchmark_log.md](benchmark_log.md) for the full 5-iteration improvement log:
- **Loop 1 (Baseline)**: `3.43%` Word Acc | `10.17%` 1-CER
- **Loop 3 (Peak)**: **`12.70%` Word Acc** | **`38.18%` 1-CER** (with 0 training samples)
- **Loop 5 (Final)**: `12.60%` Word Acc | `38.03%` 1-CER

## Quick Start

```bash
cargo build --release

# Analytically construct & save raw weights (ocr_wsp_3m.wsp, 11.47 MB)
./target/release/ocr-weightspace build

# Run OCR on a line/page image or single glyph
./target/release/ocr-weightspace predict path/to/image.png
./target/release/ocr-weightspace predict path/to/char.png --char

# Evaluate on rendered system fonts
./target/release/ocr-weightspace eval
```

## License
MIT — see [LICENSE](LICENSE).
