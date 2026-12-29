use crate::ctc_net::GruDir;
use crate::tensor::{max_pool_2x2, read_f32_slice, Conv2d, Linear};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

const MAGIC: &[u8; 8] = b"WSPRCTC1";
const CTC_CHARS: &[u8] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

#[derive(Clone, Debug)]
pub struct ResBlock {
    pub c1: Conv2d,
    pub c2: Conv2d,
    pub skip: Option<Conv2d>,
}

impl ResBlock {
    fn load<R: Read>(r: &mut R, in_c: usize, out_c: usize) -> std::io::Result<Self> {
        let mut c1 = Conv2d::new(in_c, out_c, 3, 1);
        c1.weight = read_f32_slice(r, c1.weight.len())?;
        c1.bias = read_f32_slice(r, c1.bias.len())?;

        let mut c2 = Conv2d::new(out_c, out_c, 3, 1);
        c2.weight = read_f32_slice(r, c2.weight.len())?;
        c2.bias = read_f32_slice(r, c2.bias.len())?;

        let skip = if in_c != out_c {
            let mut s = Conv2d::new(in_c, out_c, 1, 0);
            s.weight = read_f32_slice(r, s.weight.len())?;
            s.bias = read_f32_slice(r, s.bias.len())?;
            Some(s)
        } else {
            None
        };
        Ok(Self { c1, c2, skip })
    }

    fn forward(&self, x: &[f32], h: usize, w: usize) -> Vec<f32> {
        let h1 = self.c1.forward_relu(x, h, w);
        // c2 linear (without ReLU first)
        let mut out = conv2d_linear(&self.c2, &h1, h, w);
        if let Some(ref s) = self.skip {
            let sk = conv2d_linear(s, x, h, w);
            for i in 0..out.len() {
                let v = out[i] + sk[i];
                out[i] = if v > 0.0 { v } else { 0.0 };
            }
        } else {
            for i in 0..out.len() {
                let v = out[i] + x[i];
                out[i] = if v > 0.0 { v } else { 0.0 };
            }
        }
        out
    }
}

fn conv2d_linear(c: &Conv2d, input: &[f32], h: usize, w: usize) -> Vec<f32> {
    let out_h = h + 2 * c.pad - c.k + 1;
    let out_w = w + 2 * c.pad - c.k + 1;
    let mut out = vec![0.0f32; c.out_c * out_h * out_w];
    let k2 = c.k * c.k;
    for oc in 0..c.out_c {
        let b = c.bias[oc];
        let out_base = oc * out_h * out_w;
        for i in 0..(out_h * out_w) {
            out[out_base + i] = b;
        }
        let w_oc_base = oc * c.in_c * k2;
        for ic in 0..c.in_c {
            let in_base = ic * h * w;
            let slice = &c.weight[w_oc_base + ic * k2..w_oc_base + (ic + 1) * k2];
            for oy in 0..out_h {
                let iy0 = oy as isize - c.pad as isize;
                for ox in 0..out_w {
                    let ix0 = ox as isize - c.pad as isize;
                    let mut acc = 0.0f32;
                    for ky in 0..c.k {
                        let iy = iy0 + ky as isize;
                        if iy < 0 || iy >= h as isize { continue; }
                        let row_in = in_base + (iy as usize) * w;
                        let row_w = ky * c.k;
                        for kx in 0..c.k {
                            let ix = ix0 + kx as isize;
                            if ix >= 0 && ix < w as isize {
                                acc += input[row_in + ix as usize] * slice[row_w + kx];
                            }
                        }
                    }
                    out[out_base + oy * out_w + ox] += acc;
                }
            }
        }
    }
    out
}

pub fn max_pool_2x1(input: &[f32], c: usize, h: usize, w: usize) -> Vec<f32> {
    let out_h = h / 2;
    let mut out = vec![0.0f32; c * out_h * w];
    for ch in 0..c {
        let in_b = ch * h * w;
        let out_b = ch * out_h * w;
        for oy in 0..out_h {
            let iy = oy * 2;
            for x in 0..w {
                out[out_b + oy * w + x] =
                    input[in_b + iy * w + x].max(input[in_b + (iy + 1) * w + x]);
            }
        }
    }
    out
}

/// 4,043,135-parameter Gabor-init ResNet + 2-Layer BiGRU + CTC Network (32x160 -> 40 frames).
#[derive(Clone, Debug)]
pub struct ResCtcNet {
    pub conv1: Conv2d,
    pub res1: ResBlock,
    pub res2: ResBlock,
    pub res3: ResBlock,
    pub conv5_w: Vec<f32>,
    pub conv5_b: Vec<f32>,
    pub gru1_fwd: GruDir,
    pub gru1_rev: GruDir,
    pub gru2_fwd: GruDir,
    pub gru2_rev: GruDir,
    pub fc: Linear,
}

impl ResCtcNet {
    pub fn load_weights<P: AsRef<Path>>(path: P) -> std::io::Result<Self> {
        let file = File::open(path)?;
        let mut r = BufReader::new(file);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Invalid WSPRCTC1 magic",
            ));
        }
        let mut tot_buf = [0u8; 8];
        r.read_exact(&mut tot_buf)?;
        let declared = u64::from_le_bytes(tot_buf);
        if declared != 4_043_135 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("Unexpected WSPRCTC1 param count: {declared}"),
            ));
        }

        let mut conv1 = Conv2d::new(1, 64, 5, 2);
        conv1.weight = read_f32_slice(&mut r, conv1.weight.len())?;
        conv1.bias = read_f32_slice(&mut r, conv1.bias.len())?;

        let res1 = ResBlock::load(&mut r, 64, 128)?;
        let res2 = ResBlock::load(&mut r, 128, 256)?;
        let res3 = ResBlock::load(&mut r, 256, 256)?;

        let conv5_w = read_f32_slice(&mut r, 256 * 256 * 2)?;
        let conv5_b = read_f32_slice(&mut r, 256)?;

        let gru1_fwd = GruDir::load_pub(&mut r, 256, 224)?;
        let gru1_rev = GruDir::load_pub(&mut r, 256, 224)?;
        let gru2_fwd = GruDir::load_pub(&mut r, 448, 224)?;
        let gru2_rev = GruDir::load_pub(&mut r, 448, 224)?;

        let mut fc = Linear::new(448, 63);
        fc.weight = read_f32_slice(&mut r, fc.weight.len())?;
        fc.bias = read_f32_slice(&mut r, fc.bias.len())?;

        Ok(Self {
            conv1,
            res1,
            res2,
            res3,
            conv5_w,
            conv5_b,
            gru1_fwd,
            gru1_rev,
            gru2_fwd,
            gru2_rev,
            fc,
        })
    }

    pub fn forward_log_probs(&self, img_32x160: &[f32]) -> Vec<[f32; 63]> {
        assert_eq!(img_32x160.len(), 32 * 160, "ResCtcNet expects 32x160 input");
        let x1 = max_pool_2x2(&self.conv1.forward_relu(img_32x160, 32, 160), 64, 32, 160);
        let x2 = max_pool_2x2(&self.res1.forward(&x1, 16, 80), 128, 16, 80);
        let x3 = max_pool_2x1(&self.res2.forward(&x2, 8, 40), 256, 8, 40);
        let x4 = max_pool_2x1(&self.res3.forward(&x3, 4, 40), 256, 4, 40);

        let t_len = 40usize;
        let mut seq = vec![0.0f32; t_len * 256];
        for t in 0..t_len {
            for oc in 0..256 {
                let mut sum = self.conv5_b[oc];
                let w_oc = oc * 256 * 2;
                for ic in 0..256 {
                    let v0 = x4[(ic * 2) * t_len + t];
                    let v1 = x4[(ic * 2 + 1) * t_len + t];
                    sum += v0 * self.conv5_w[w_oc + ic * 2] + v1 * self.conv5_w[w_oc + ic * 2 + 1];
                }
                seq[t * 256 + oc] = if sum > 0.0 { sum } else { 0.0 };
            }
        }

        let f1 = self.gru1_fwd.forward_pub(&seq, t_len, false);
        let r1 = self.gru1_rev.forward_pub(&seq, t_len, true);
        let mut h1 = vec![0.0f32; t_len * 448];
        for t in 0..t_len {
            h1[t * 448..t * 448 + 224].copy_from_slice(&f1[t * 224..(t + 1) * 224]);
            h1[t * 448 + 224..(t + 1) * 448].copy_from_slice(&r1[t * 224..(t + 1) * 224]);
        }

        let f2 = self.gru2_fwd.forward_pub(&h1, t_len, false);
        let r2 = self.gru2_rev.forward_pub(&h1, t_len, true);
        let mut h2 = vec![0.0f32; t_len * 448];
        for t in 0..t_len {
            h2[t * 448..t * 448 + 224].copy_from_slice(&f2[t * 224..(t + 1) * 224]);
            h2[t * 448 + 224..(t + 1) * 448].copy_from_slice(&r2[t * 224..(t + 1) * 224]);
        }

        let mut out = Vec::with_capacity(t_len);
        for t in 0..t_len {
            let logits = self.fc.forward(&h2[t * 448..(t + 1) * 448], false);
            let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum_exp: f32 = logits.iter().map(|&v| (v - max_v).exp()).sum();
            let log_z = max_v + sum_exp.ln();
            let mut lp = [0.0f32; 63];
            for c in 0..63 {
                lp[c] = logits[c] - log_z;
            }
            out.push(lp);
        }
        out
    }

    pub fn predict_word(&self, img_32x160: &[f32]) -> String {
        let lps = self.forward_log_probs(img_32x160);
        let mut out = String::new();
        let mut prev = 0usize;
        for lp in &lps {
            let (best, _) = lp
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap();
            if best != 0 && best != prev {
                out.push(CTC_CHARS[best - 1] as char);
            }
            prev = best;
        }
        out
    }

    pub fn predict_word_beam_poltta(&self, img_32x160: &[f32], beam_w: usize) -> String {
        let lp1 = self.forward_log_probs(img_32x160);
        let inv: Vec<f32> = img_32x160.iter().map(|&v| -v).collect();
        let lp2 = self.forward_log_probs(&inv);
        let conf = |lps: &[[f32; 63]]| -> f32 {
            // Score non-blank peak log-probs so blank-dominated noisy crops do not win
            let mut sum = 0.0f32;
            let mut cnt = 0usize;
            for row in lps {
                let (best, &val) = row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap();
                if best != 0 && val.is_finite() {
                    sum += val;
                    cnt += 1;
                }
            }
            if cnt == 0 { f32::NEG_INFINITY } else { sum / cnt as f32 }
        };
        let chosen = if conf(&lp1) >= conf(&lp2) { &lp1 } else { &lp2 };
        ctc_beam_decode(chosen, beam_w)
    }
}

fn logaddexp(a: f32, b: f32) -> f32 {
    if a <= -1e8 { return b; }
    if b <= -1e8 { return a; }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

pub fn ctc_beam_decode(log_probs: &[[f32; 63]], beam_w: usize) -> String {
    use std::collections::HashMap;
    let mut beam: HashMap<Vec<u8>, (f32, f32)> = HashMap::new();
    beam.insert(Vec::new(), (0.0, -1e9));

    for lp in log_probs {
        let mut idx_vals: Vec<(usize, f32)> = lp.iter().copied().enumerate().collect();
        idx_vals.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut top_c: Vec<usize> = idx_vals.iter().take(6).map(|x| x.0).collect();
        if !top_c.contains(&0) {
            top_c.push(0);
        }

        let mut new_beam: HashMap<Vec<u8>, (f32, f32)> = HashMap::new();
        let mut add = |pref: Vec<u8>, pb_add: f32, pnb_add: f32| {
            let entry = new_beam.entry(pref).or_insert((-1e9, -1e9));
            if pb_add > -1e8 {
                entry.0 = logaddexp(entry.0, pb_add);
            }
            if pnb_add > -1e8 {
                entry.1 = logaddexp(entry.1, pnb_add);
            }
        };

        for (pref, (pb, pnb)) in &beam {
            let p_tot = logaddexp(*pb, *pnb);
            for &c in &top_c {
                let p_c = lp[c];
                if c == 0 {
                    add(pref.clone(), p_tot + p_c, -1e9);
                } else {
                    let end_c = pref.last().copied().unwrap_or(0);
                    let mut npref = pref.clone();
                    npref.push(c as u8);
                    if c as u8 == end_c {
                        add(pref.clone(), -1e9, *pnb + p_c);
                        add(npref, -1e9, *pb + p_c);
                    } else {
                        add(npref, -1e9, p_tot + p_c);
                    }
                }
            }
        }

        let mut scored: Vec<(Vec<u8>, (f32, f32))> = new_beam.into_iter().collect();
        scored.sort_by(|a, b| {
            logaddexp(b.1 .0, b.1 .1).total_cmp(&logaddexp(a.1 .0, a.1 .1))
        });
        scored.truncate(beam_w.max(1));
        beam = scored.into_iter().collect();
    }

    let best = beam
        .into_iter()
        .max_by(|a, b| {
            logaddexp(a.1 .0, a.1 .1).total_cmp(&logaddexp(b.1 .0, b.1 .1))
        })
        .map(|x| x.0)
        .unwrap_or_default();

    best.into_iter().map(|c| CTC_CHARS[(c - 1) as usize] as char).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ctc_beam_decode_basic() {
        let mut lps = vec![[-10.0f32; 63]; 5];
        // Frame 0: 'H' (index 18 => 10 + 7 = 17 => 1-indexed 18)
        lps[0][18] = -0.01;
        lps[1][18] = -0.01; // duplicate H
        lps[2][0] = -0.01;  // blank
        lps[3][45] = -0.01; // 'i' (10 + 26 + 8 = 44 => 1-indexed 45)
        lps[4][0] = -0.01;
        assert_eq!(ctc_beam_decode(&lps, 6), "Hi");
    }

    #[test]
    fn test_invalid_magic_returns_err() {
        let dir = std::env::temp_dir().join(format!("wsp_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let bad_path = dir.join("bad.wsp");
        std::fs::write(&bad_path, b"BADMAGIC12345678").unwrap();
        let res = ResCtcNet::load_weights(&bad_path);
        let _ = std::fs::remove_file(&bad_path);
        let _ = std::fs::remove_dir(&dir);
        assert!(res.is_err());
        assert_eq!(res.unwrap_err().kind(), std::io::ErrorKind::InvalidData);
    }

    #[test]
    fn test_pgm_malformed_dimensions_rejected() {
        use crate::image_io::GrayImage;
        assert!(GrayImage::from_pgm_bytes(b"P5\n0 1\n255\n").is_err());
        assert!(GrayImage::from_pgm_bytes(b"P5\n1 0\n255\n").is_err());
        assert!(GrayImage::from_pgm_bytes(b"P5\n4294967296 4294967296\n255\n").is_err());
        assert!(GrayImage::from_pgm_bytes(b"P5\n1000000 1000000\n255\n").is_err());
        assert!(GrayImage::from_pgm_bytes_32xw_raw(b"P5\n0 1\n255\n", 160).is_err());
    }

    #[test]
    fn test_f32_slice_roundtrip_and_nan_rejection() {
        use crate::tensor::{read_f32_slice, write_f32_slice};
        let mut buf = Vec::new();
        let vals = [1.5f32, -2.25, 0.0, 42.0];
        write_f32_slice(&mut buf, &vals).unwrap();
        let mut cur = std::io::Cursor::new(&buf);
        let got = read_f32_slice(&mut cur, 4).unwrap();
        assert_eq!(got, vals);

        let mut nan_buf = Vec::new();
        write_f32_slice(&mut nan_buf, &[f32::NAN]).unwrap();
        let mut nan_cur = std::io::Cursor::new(&nan_buf);
        assert!(read_f32_slice(&mut nan_cur, 1).is_err());
    }
}
