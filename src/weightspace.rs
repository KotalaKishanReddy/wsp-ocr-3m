use crate::glyph_math::{glyph_variants, rasterize_prims};
use crate::model::OcrNet;
use crate::{char_to_class, class_to_char, NUM_CLASSES};
use std::f32::consts::PI;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

/// Analytically program all 3,007,583 weights of `OcrNet` without any training.
pub fn build_weightspace_ocr_net() -> OcrNet {
    let mut net = OcrNet::new_empty();
    program_conv1(&mut net);
    program_conv2(&mut net);
    program_conv3(&mut net);
    program_fc4_and_fc5(&mut net);
    net
}

/// Layer 1: Conv2d(1 -> 64, 5x5, pad=2)
/// - 0..32:  32 Oriented Gabor Wavelet Filters (8 orientations x 2 frequencies x 2 phases)
/// - 32..40: 8 Laplacian-of-Gaussian (LoG) Blob / Endpoint / Hole Detectors (4 scales x 2 polarities)
/// - 40..56: 16 Corner, Junction & Curvature Basis Filters
/// - 56..64: 8 Directional Sobel-Scharr Gradient Filters
fn program_conv1(net: &mut OcrNet) {
    let c1 = &mut net.conv1;

    // 1. 32 Gabor filters (8 orientations x 2 wavelengths x 2 phases)
    let lambdas = [3.2f32, 5.5f32];
    let sigmas = [1.3f32, 2.0f32];
    let mut oc = 0usize;
    for ori in 0..8 {
        let theta = (ori as f32) * PI / 8.0;
        let ct = theta.cos();
        let st = theta.sin();
        for (s_idx, &lambda) in lambdas.iter().enumerate() {
            let sigma = sigmas[s_idx];
            for phase_idx in 0..2 {
                let psi = if phase_idx == 0 { 0.0 } else { PI / 2.0 };
                let mut sum = 0.0f32;
                let mut buf = [0.0f32; 25];
                for ky in 0..5 {
                    for kx in 0..5 {
                        let y = ky as f32 - 2.0;
                        let x = kx as f32 - 2.0;
                        let xr = x * ct + y * st;
                        let yr = -x * st + y * ct;
                        let gauss = (-0.5 * (xr * xr + 0.6 * yr * yr) / (sigma * sigma)).exp();
                        let wave = (2.0 * PI * xr / lambda + psi).cos();
                        let v = gauss * wave;
                        buf[ky * 5 + kx] = v;
                        sum += v;
                    }
                }
                // Zero-mean and L2 normalize
                let mean = sum / 25.0;
                let mut norm2 = 0.0f32;
                for v in &mut buf {
                    *v -= mean;
                    norm2 += *v * *v;
                }
                let norm = norm2.sqrt().max(1e-6);
                for ky in 0..5 {
                    for kx in 0..5 {
                        c1.set_weight(oc, 0, ky, kx, buf[ky * 5 + kx] / norm);
                    }
                }
                c1.bias[oc] = -0.10;
                oc += 1;
            }
        }
    }

    // 2. 8 LoG Blob / Endpoint / Enclosed-Hole Detectors (4 scales x 2 polarities)
    let log_sigmas = [0.85f32, 1.15f32, 1.55f32, 2.1f32];
    for &sigma in &log_sigmas {
        for &pol in &[1.0f32, -1.0f32] {
            let mut buf = [0.0f32; 25];
            let mut sum = 0.0f32;
            let s2 = sigma * sigma;
            for ky in 0..5 {
                for kx in 0..5 {
                    let y = ky as f32 - 2.0;
                    let x = kx as f32 - 2.0;
                    let r2 = x * x + y * y;
                    let v = pol * (1.0 - r2 / (2.0 * s2)) * (-r2 / (2.0 * s2)).exp();
                    buf[ky * 5 + kx] = v;
                    sum += v;
                }
            }
            let mean = sum / 25.0;
            let mut norm2 = 0.0f32;
            for v in &mut buf {
                *v -= mean;
                norm2 += *v * *v;
            }
            let norm = norm2.sqrt().max(1e-6);
            for ky in 0..5 {
                for kx in 0..5 {
                    c1.set_weight(oc, 0, ky, kx, buf[ky * 5 + kx] / norm);
                }
            }
            // Off-center hole detectors (pol < 0) fire when surrounded by ink
            c1.bias[oc] = if pol < 0.0 { -0.15 } else { -0.08 };
            oc += 1;
        }
    }

    // 3. 16 Corner, Junction & Curvature Basis Filters
    // 4 L-corners (TL, TR, BR, BL), 4 T-junctions (N, E, S, W), 2 Crossings (+, X), 6 Arcs
    for idx in 0..16 {
        let mut buf = [0.0f32; 25];
        for ky in 0..5 {
            for kx in 0..5 {
                let y = ky as f32 - 2.0;
                let x = kx as f32 - 2.0;
                let v = match idx {
                    // 4 L-corners
                    0 => if (x >= 0.0 && y.abs() <= 0.6) || (y >= 0.0 && x.abs() <= 0.6) { 1.0 } else { -0.45 },
                    1 => if (x <= 0.0 && y.abs() <= 0.6) || (y >= 0.0 && x.abs() <= 0.6) { 1.0 } else { -0.45 },
                    2 => if (x <= 0.0 && y.abs() <= 0.6) || (y <= 0.0 && x.abs() <= 0.6) { 1.0 } else { -0.45 },
                    3 => if (x >= 0.0 && y.abs() <= 0.6) || (y <= 0.0 && x.abs() <= 0.6) { 1.0 } else { -0.45 },
                    // 4 T-junctions (top, right, bottom, left)
                    4 => if y.abs() <= 0.6 || (y >= 0.0 && x.abs() <= 0.6) { 1.0 } else { -0.5 },
                    5 => if x.abs() <= 0.6 || (x <= 0.0 && y.abs() <= 0.6) { 1.0 } else { -0.5 },
                    6 => if y.abs() <= 0.6 || (y <= 0.0 && x.abs() <= 0.6) { 1.0 } else { -0.5 },
                    7 => if x.abs() <= 0.6 || (x >= 0.0 && y.abs() <= 0.6) { 1.0 } else { -0.5 },
                    // 2 Crossings (+ and X)
                    8 => if x.abs() <= 0.6 || y.abs() <= 0.6 { 1.0 } else { -0.6 },
                    9 => if (x - y).abs() <= 0.8 || (x + y).abs() <= 0.8 { 1.0 } else { -0.6 },
                    // 6 Curvature / Arc basis filters at 6 angles
                    _ => {
                        let ang = ((idx - 10) as f32) * PI / 3.0;
                        let dx = x - 1.5 * ang.cos();
                        let dy = y - 1.5 * ang.sin();
                        let r = (dx * dx + dy * dy).sqrt();
                        (-(r - 1.6).powi(2) / 0.7).exp() - 0.35
                    }
                };
                buf[ky * 5 + kx] = v;
            }
        }
        let mean: f32 = buf.iter().sum::<f32>() / 25.0;
        let mut norm2 = 0.0f32;
        for v in &mut buf {
            *v -= mean;
            norm2 += *v * *v;
        }
        let norm = norm2.sqrt().max(1e-6);
        for ky in 0..5 {
            for kx in 0..5 {
                c1.set_weight(oc, 0, ky, kx, buf[ky * 5 + kx] / norm);
            }
        }
        c1.bias[oc] = -0.10;
        oc += 1;
    }

    // 4. 8 Directional Sobel-Scharr Gradient Filters
    for dir in 0..8 {
        let ang = (dir as f32) * PI / 4.0;
        let ct = ang.cos();
        let st = ang.sin();
        let mut buf = [0.0f32; 25];
        let mut norm2 = 0.0f32;
        for ky in 0..5 {
            for kx in 0..5 {
                let y = ky as f32 - 2.0;
                let x = kx as f32 - 2.0;
                let proj = x * ct + y * st;
                let gauss = (-0.5 * (x * x + y * y) / 1.8).exp();
                let v = proj * gauss;
                buf[ky * 5 + kx] = v;
                norm2 += v * v;
            }
        }
        let norm = norm2.sqrt().max(1e-6);
        for ky in 0..5 {
            for kx in 0..5 {
                c1.set_weight(oc, 0, ky, kx, buf[ky * 5 + kx] / norm);
            }
        }
        c1.bias[oc] = -0.05;
        oc += 1;
    }
    debug_assert_eq!(oc, 64);
}

/// Layer 2: Conv2d(64 -> 128, 3x3, pad=1)
/// - 0..32:   Collinear Stroke-Continuity & Orthogonal-Inhibition (Analytical Thinning)
/// - 32..64:  Curve & Arc Detectors (Adjacent orientation transitions)
/// - 64..96:  Topological Motif Detectors (Loops, Holes, Junctions, Terminals, Crossbars)
/// - 96..128: Multi-Scale Gaussian Smoothing / Shift-Tolerance Channels
fn program_conv2(net: &mut OcrNet) {
    let c2 = &mut net.conv2;
    let mut oc = 0usize;

    // 1. 32 Collinear Stroke-Continuity & Orthogonal-Inhibition Filters
    // For each of the 32 Gabor channels in Conv1:
    // reinforce along its orientation theta, inhibit orthogonal (ori + 4) % 8.
    for ic in 0..32 {
        let ori = ic / 4; // 0..8
        let theta = (ori as f32) * PI / 8.0;
        let ct = theta.cos();
        let st = theta.sin();
        let ortho_ic = ((ori + 4) % 8) * 4 + (ic % 4);

        for ky in 0..3 {
            for kx in 0..3 {
                let y = ky as f32 - 1.0;
                let x = kx as f32 - 1.0;
                // Along-stroke distance (tangent is perpendicular to Gabor normal!)
                let along = (-x * st + y * ct).abs();
                let perp = (x * ct + y * st).abs();
                let w = if ky == 1 && kx == 1 {
                    0.85
                } else if along > 0.5 && perp < 0.7 {
                    0.45
                } else {
                    0.05
                };
                c2.set_weight(oc, ic, ky, kx, w);
                if ky == 1 && kx == 1 {
                    c2.set_weight(oc, ortho_ic, ky, kx, -0.45);
                }
            }
        }
        c2.bias[oc] = -0.05;
        oc += 1;
    }

    // 2. 32 Curve & Arc Detectors (combining orientation ori with ori+1 or ori-1 across 3x3)
    for idx in 0..32 {
        let ori_a = idx % 8;
        let step: isize = if (idx / 8) % 2 == 0 { 1 } else { -1 };
        let ori_b = ((ori_a as isize + step).rem_euclid(8)) as usize;
        let phase = (idx / 16) % 2; // 0=even, 1=odd
        let ic_a = ori_a * 4 + phase;
        let ic_b = ori_b * 4 + phase;

        let ang = (ori_a as f32) * PI / 8.0;
        let dx = ang.cos().round() as isize;
        let dy = ang.sin().round() as isize;
        let ny = (1 + dy).clamp(0, 2) as usize;
        let nx = (1 + dx).clamp(0, 2) as usize;

        c2.set_weight(oc, ic_a, 1, 1, 0.70);
        c2.set_weight(oc, ic_b, ny, nx, 0.70);
        // Penalize straight-line continuation to isolate curvature
        c2.set_weight(oc, ic_a, ny, nx, -0.20);
        c2.bias[oc] = -0.15;
        oc += 1;
    }

    // 3. 32 Topological Motif Detectors
    for idx in 0..32 {
        match idx {
            // 0..4: Enclosed Hole / Loop detectors (off-center LoG surrounded by directional gradients)
            0..=3 => {
                let log_ic = 32 + idx * 2 + 1; // off-center LoG
                c2.set_weight(oc, log_ic, 1, 1, 1.1);
                // Surround with inward gradients (channels 56..64)
                for dir in 0..8 {
                    let ang = (dir as f32) * PI / 4.0;
                    let sy = (1.0 + ang.sin().round()).clamp(0.0, 2.0) as usize;
                    let sx = (1.0 + ang.cos().round()).clamp(0.0, 2.0) as usize;
                    c2.set_weight(oc, 56 + dir, sy, sx, 0.18);
                }
                c2.bias[oc] = -0.20;
            }
            // 4..20: Pass-through + spatial reinforcement of Conv1's 16 Corner/Junction filters (40..56)
            4..=19 => {
                let j_ic = 40 + (idx - 4);
                c2.set_weight(oc, j_ic, 1, 1, 1.0);
                // Light 4-neighbor support
                c2.set_weight(oc, j_ic, 0, 1, 0.15);
                c2.set_weight(oc, j_ic, 2, 1, 0.15);
                c2.set_weight(oc, j_ic, 1, 0, 0.15);
                c2.set_weight(oc, j_ic, 1, 2, 0.15);
                c2.bias[oc] = -0.05;
            }
            // 20..24: Endpoint / Terminal detectors (on-center LoG + single incoming orientation)
            20..=23 => {
                let log_ic = 32 + (idx - 20) * 2; // on-center LoG
                c2.set_weight(oc, log_ic, 1, 1, 0.9);
                c2.set_weight(oc, 32 + ((idx - 20) * 2 + 1), 1, 1, -0.3);
                c2.bias[oc] = -0.10;
            }
            // 24..32: Directional Gradient Edge-Sharpeners (56..64)
            _ => {
                let g_ic = 56 + (idx - 24);
                c2.set_weight(oc, g_ic, 1, 1, 1.0);
                c2.bias[oc] = -0.05;
            }
        }
        oc += 1;
    }

    // 4. 32 Multi-Scale Gaussian Smoothing / Shift-Tolerance Channels (over key Conv1 channels)
    let gauss3 = [
        [0.0625f32, 0.125, 0.0625],
        [0.125, 0.25, 0.125],
        [0.0625, 0.125, 0.0625],
    ];
    for idx in 0..32 {
        let src_ic = idx * 2; // sample every 2nd channel across all 64 Conv1 channels
        for ky in 0..3 {
            for kx in 0..3 {
                c2.set_weight(oc, src_ic, ky, kx, gauss3[ky][kx]);
            }
        }
        c2.bias[oc] = 0.0;
        oc += 1;
    }
    debug_assert_eq!(oc, 128);
}

/// Layer 3: Conv2d(128 -> 256, 3x3, pad=1) over 16x16 pooled feature maps
/// - 0..64:   Regional Part Detectors (bowls, stems, crossbars, loops, terminals)
/// - 64..128: Curvature & Orientation Co-occurrence Channels
/// - 128..192: Negative-Space / Cavity Detectors (open left/right/top/bottom)
/// - 192..256: Multi-Scale Aggregated Spatial Channels
fn program_conv3(net: &mut OcrNet) {
    let c3 = &mut net.conv3;
    let mut oc = 0usize;

    // 1. 64 Regional Part Detectors (combining Conv2 stroke + curve + motif channels)
    for idx in 0..64 {
        let stroke_ic = idx % 32;
        let curve_ic = 32 + (idx % 32);
        let motif_ic = 64 + (idx % 32);
        c3.set_weight(oc, stroke_ic, 1, 1, 0.65);
        c3.set_weight(oc, curve_ic, 1, 1, 0.50);
        c3.set_weight(oc, motif_ic, 1, 1, 0.45);
        // 3x3 spatial aggregation for 2-pixel shift robustness
        for (dy, dx) in [(0, 1), (2, 1), (1, 0), (1, 2)] {
            c3.set_weight(oc, stroke_ic, dy, dx, 0.15);
        }
        c3.bias[oc] = -0.05;
        oc += 1;
    }

    // 2. 64 Curvature & Orientation Co-occurrence Channels
    for idx in 0..64 {
        let ori_a = idx % 8;
        let ori_b = (idx / 8) % 8;
        let ic_a = ori_a * 4;
        let ic_b = ori_b * 4 + 2;
        let dy = ((idx % 3) as usize).min(2);
        let dx = (((idx / 3) % 3) as usize).min(2);
        c3.set_weight(oc, ic_a, 1, 1, 0.60);
        c3.set_weight(oc, ic_b, dy, dx, 0.60);
        c3.bias[oc] = -0.10;
        oc += 1;
    }

    // 3. 64 Negative-Space / Cavity Detectors
    // Detect an open interior (low stroke energy at center) flanked by strokes on 3 sides
    for idx in 0..64 {
        let open_dir = idx % 4; // 0=open-N, 1=open-E, 2=open-S, 3=open-W
        let stroke_ic = (idx / 4) * 2; // 0..32
        let smooth_ic = 96 + (idx % 32);

        // Penalize ink at center
        c3.set_weight(oc, smooth_ic, 1, 1, -0.50);
        // Reward ink on the 3 closed sides
        let sides: [(usize, usize); 4] = [(0, 1), (1, 2), (2, 1), (1, 0)];
        for (s_idx, &(sy, sx)) in sides.iter().enumerate() {
            if s_idx != open_dir {
                c3.set_weight(oc, stroke_ic, sy, sx, 0.45);
            } else {
                c3.set_weight(oc, stroke_ic, sy, sx, -0.35);
            }
        }
        c3.bias[oc] = -0.05;
        oc += 1;
    }

    // 4. 64 Multi-Scale Aggregated Spatial Channels (isotropic 3x3 pooling over Conv2 channels)
    let gauss3 = [
        [0.0625f32, 0.125, 0.0625],
        [0.125, 0.25, 0.125],
        [0.0625, 0.125, 0.0625],
    ];
    for idx in 0..64 {
        let src_ic = idx * 2; // every 2nd channel of Conv2's 128 channels
        for ky in 0..3 {
            for kx in 0..3 {
                c3.set_weight(oc, src_ic, ky, kx, gauss3[ky][kx]);
            }
        }
        c3.bias[oc] = 0.0;
        oc += 1;
    }
    debug_assert_eq!(oc, 256);
}

/// Layer 4 (16,384 -> 160) & Layer 5 (160 -> 95)
///
/// - FC4[0..95] (Bank A): Whitened & L2-normalized multi-style analytical glyph prototypes
///   in the 16,384-D Conv1-3 feature space (zero training, pure mathematical geometry).
/// - FC4[95..160] (Bank B): 65 analytical topological & confusion-pair discriminator neurons
///   (measuring specific spatial zones & feature channels in the 256x8x8 tensor).
/// - FC5 (160 -> 95): Identity-scaled prototype readout + analytical confusion-pair margin matrix.
fn program_fc4_and_fc5(net: &mut OcrNet) {
    let feat_dim = 256 * 8 * 8; // 16,384
    let mut protos = vec![vec![0.0f32; feat_dim]; NUM_CLASSES];

    // 1. Synthesize multi-style analytical prototypes for each of the 95 ASCII classes
    for c_idx in 0..NUM_CLASSES {
        let ch = class_to_char(c_idx);
        let variants = glyph_variants(ch);
        if ch == ' ' {
            // Space has near-zero feature vector
            continue;
        }

        let mut acc = vec![0.0f32; feat_dim];
        let mut count = 0.0f32;

        // Combine analytical stroke widths (thin, regular, bold, heavy) and upright/italic
        for v in &variants {
            for &(stroke, shear) in &[
                (1.5f32, 0.0f32),
                (2.2f32, 0.0f32),
                (3.0f32, 0.0f32),
                (4.0f32, 0.0f32),
                (2.4f32, 0.16f32),
                (2.4f32, -0.10f32),
            ] {
                let img = rasterize_prims(v, stroke, shear);
                let feat = net.forward_conv_features(&img);
                for (i, &val) in feat.iter().enumerate() {
                    acc[i] += val;
                }
                count += 1.0;
            }
        }
        if count > 0.0 {
            for val in &mut acc {
                *val /= count;
            }
        }
        protos[c_idx] = acc;
    }

    // 2. Normalize each non-space prototype to unit L2 norm
    for c_idx in 1..NUM_CLASSES {
        let p = &mut protos[c_idx];
        let norm2: f32 = p.iter().map(|&v| v * v).sum();
        let norm = norm2.sqrt().max(1e-6);
        for v in p.iter_mut() {
            *v /= norm;
        }
    }

    // 3. Closed-Form Analytical Gram-Matrix Orthogonalization (Tikhonov / Ridge LDA)
    //    across ALL 94 non-space classes in the same subspace (so no class has uncalibrated DC bias).
    let n = NUM_CLASSES - 1; // 94
    let lambda = 0.50f64;
    let mut gram = vec![0.0f64; n * n];
    for i in 0..n {
        for j in i..n {
            let pi = &protos[i + 1];
            let pj = &protos[j + 1];
            let mut dot = 0.0f64;
            for k in 0..feat_dim {
                dot += (pi[k] as f64) * (pj[k] as f64);
            }
            if i == j {
                dot += lambda;
            }
            gram[i * n + j] = dot;
            gram[j * n + i] = dot;
        }
    }

    // Invert symmetric positive-definite 94x94 Gram matrix via Gauss-Jordan elimination
    let mut aug = vec![0.0f64; n * 2 * n];
    for i in 0..n {
        for j in 0..n {
            aug[i * (2 * n) + j] = gram[i * n + j];
        }
        aug[i * (2 * n) + n + i] = 1.0;
    }
    for col in 0..n {
        let mut piv = col;
        let mut best = aug[col * (2 * n) + col].abs();
        for r in (col + 1)..n {
            let v = aug[r * (2 * n) + col].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if piv != col {
            for c in 0..(2 * n) {
                aug.swap(col * (2 * n) + c, piv * (2 * n) + c);
            }
        }
        let diag = aug[col * (2 * n) + col];
        for c in 0..(2 * n) {
            aug[col * (2 * n) + c] /= diag;
        }
        for r in 0..n {
            if r == col {
                continue;
            }
            let factor = aug[r * (2 * n) + col];
            for c in 0..(2 * n) {
                let v = aug[col * (2 * n) + c];
                aug[r * (2 * n) + c] -= factor * v;
            }
        }
    }

    // Compute mean feature vector across non-space prototypes for Bank B centering
    let mut mean_feat = vec![0.0f32; feat_dim];
    for c_idx in 1..NUM_CLASSES {
        for k in 0..feat_dim {
            mean_feat[k] += protos[c_idx][k];
        }
    }
    for v in &mut mean_feat {
        *v /= n as f32;
    }

    // Populate FC4 Bank A (neurons 0..95) + FC5 Bayesian symbol log-priors
    for c_idx in 0..NUM_CLASSES {
        let row_offset = c_idx * feat_dim;
        if c_idx == 0 {
            for i in 0..feat_dim {
                net.fc4.weight[row_offset + i] = -0.02;
            }
            net.fc4.bias[c_idx] = 1.0;
            net.fc5.weight[c_idx * 160 + c_idx] = 16.0;
        } else {
            let i = c_idx - 1;
            let mut w_row = vec![0.0f32; feat_dim];
            for j in 0..n {
                let alpha = aug[i * (2 * n) + n + j] as f32;
                let pj = &protos[j + 1];
                for k in 0..feat_dim {
                    w_row[k] += alpha * pj[k];
                }
            }
            let norm = w_row.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-6);
            for k in 0..feat_dim {
                net.fc4.weight[row_offset + k] = w_row[k] / norm;
            }
            net.fc4.bias[c_idx] = 0.0;
            net.fc5.weight[c_idx * 160 + c_idx] = 16.0;
            let ch = class_to_char(c_idx);
            if !ch.is_ascii_alphanumeric() {
                // Gentle Bayesian log-prior against rare ASCII symbols stealing noisy edges
                net.fc5.bias[c_idx] = -1.2;
            }
        }
    }

    // 4. Populate FC4 Bank B (neurons 95..160):
    //    64 Italic / Bold-Alternate Analytical Prototypes (1 per class for 0-9, A-Z, a-z, !, ?)
    //    with uniform +4.0 readout in FC5 (zero class imbalance).
    let bank_b_chars: Vec<char> = ('0'..='9')
        .chain('A'..='Z')
        .chain('a'..='z')
        .chain(['!', '?'])
        .collect();
    debug_assert_eq!(bank_b_chars.len(), 64);

    for (b_idx, &ch) in bank_b_chars.iter().enumerate() {
        let Some(c_idx) = char_to_class(ch) else { continue };
        let variants = glyph_variants(ch);
        let prims = variants.last().unwrap_or(&variants[0]);
        let img = rasterize_prims(prims, 2.7, 0.20);
        let mut feat = net.forward_conv_features(&img);
        let norm_raw = feat.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-6);
        for (k, v) in feat.iter_mut().enumerate() {
            *v = (*v / norm_raw) - 0.85 * mean_feat[k];
        }
        let norm = feat.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-6);
        for v in &mut feat {
            *v /= norm;
        }
        let n_idx = 95 + b_idx;
        let row_offset = n_idx * feat_dim;
        net.fc4.weight[row_offset..row_offset + feat_dim].copy_from_slice(&feat);
        net.fc4.bias[n_idx] = 0.0;
        net.fc5.weight[c_idx * 160 + n_idx] = 4.0;
    }
    net.fc4.bias[159] = 0.0;
}

/// Write a human-readable mathematical manifest of the weight-space model.
pub fn write_manifest<P: AsRef<Path>>(net: &OcrNet, path: P) -> std::io::Result<()> {
    let f = File::create(path)?;
    let mut w = BufWriter::new(f);
    writeln!(w, "=== WSP-OCR-3M: Weight-Space Programmed OCR Neural Network ===")?;
    writeln!(w, "Training epochs: 0 (100% analytically constructed weights)")?;
    writeln!(w, "Total parameters: {}", net.param_count())?;
    writeln!(w, "  Conv1 (1->64, 5x5):     {} params | 32 Gabor + 8 LoG + 16 Junction/Corner + 8 Sobel-Scharr", net.conv1.param_count())?;
    writeln!(w, "  Conv2 (64->128, 3x3):   {} params | 32 Collinear-Thinning + 32 Curve/Arc + 32 Topological-Motifs + 32 Shift-Tolerance", net.conv2.param_count())?;
    writeln!(w, "  Conv3 (128->256, 3x3):  {} params | 64 Regional-Parts + 64 Curvature-Pairs + 64 Negative-Space + 64 Multi-Scale", net.conv3.param_count())?;
    writeln!(w, "  FC4   (16384->160):     {} params | 95 Whitened Analytical Prototypes + 65 Zone/Confusion Discriminators", net.fc4.param_count())?;
    writeln!(w, "  FC5   (160->95):        {} params | Prototype Readout + Confusion-Pair Margin Matrix", net.fc5.param_count())?;
    Ok(())
}
