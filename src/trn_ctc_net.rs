use crate::res_ctc_net::{ctc_beam_decode, max_pool_2x1};
use crate::tensor::{max_pool_2x2, read_f32_slice, Conv2d};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

const MAGIC: &[u8; 8] = b"WSPTRN01";
const CTC_CHARS: &[u8] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

fn read_u32_le<R: Read>(r: &mut R) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn unpack_2bit_trits(packed: &[u8], count: usize) -> Vec<i8> {
    let mut out = Vec::with_capacity(count);
    for &byte in packed {
        for shift in (0..8).step_by(2) {
            if out.len() == count {
                return out;
            }
            let code = (byte >> shift) & 0b11;
            let val = match code {
                1 => 1i8,
                3 => -1i8,
                _ => 0i8,
            };
            out.push(val);
        }
    }
    out
}

#[derive(Debug, Clone)]
pub struct TernaryConvLayer {
    pub in_c: usize,
    pub out_c: usize,
    pub kh: usize,
    pub kw: usize,
    pub pad: usize,
    pub scale: Vec<f32>,
    pub bias: Vec<f32>,
    pub trits: Vec<i8>,
}

impl TernaryConvLayer {
    fn load<R: Read>(
        r: &mut R,
        in_c: usize,
        out_c: usize,
        kh: usize,
        kw: usize,
        pad: usize,
    ) -> std::io::Result<Self> {
        let count = out_c * in_c * kh * kw;
        let packed_len = read_u32_le(r)? as usize;
        let expected_packed = count.div_ceil(4);
        if packed_len != expected_packed {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("WSPTRN01 packed_len mismatch: got {packed_len}, expected {expected_packed}"),
            ));
        }
        let scale = read_f32_slice(r, out_c)?;
        let bias = read_f32_slice(r, out_c)?;
        let mut packed = vec![0u8; packed_len];
        r.read_exact(&mut packed)?;
        let trits = unpack_2bit_trits(&packed, count);
        Ok(Self {
            in_c,
            out_c,
            kh,
            kw,
            pad,
            scale,
            bias,
            trits,
        })
    }

    fn forward_linear(&self, input: &[f32], h: usize, w: usize) -> Vec<f32> {
        let out_h = h + 2 * self.pad - self.kh + 1;
        let out_w = w + 2 * self.pad - self.kw + 1;
        let mut out = vec![0.0f32; self.out_c * out_h * out_w];
        let k2 = self.kh * self.kw;

        for oc in 0..self.out_c {
            let s = self.scale[oc];
            let b = self.bias[oc];
            let out_base = oc * out_h * out_w;
            out[out_base..out_base + out_h * out_w].fill(0.0);
            let w_oc = oc * self.in_c * k2;
            for ic in 0..self.in_c {
                let in_base = ic * h * w;
                let slice = &self.trits[w_oc + ic * k2..w_oc + (ic + 1) * k2];
                for oy in 0..out_h {
                    let iy0 = oy as isize - self.pad as isize;
                    for ox in 0..out_w {
                        let ix0 = ox as isize - self.pad as isize;
                        let mut acc = 0.0f32;
                        for ky in 0..self.kh {
                            let iy = iy0 + ky as isize;
                            if iy < 0 || iy >= h as isize {
                                continue;
                            }
                            let row_in = in_base + (iy as usize) * w;
                            let row_w = ky * self.kw;
                            for kx in 0..self.kw {
                                let ix = ix0 + kx as isize;
                                if ix >= 0 && ix < w as isize {
                                    let t = slice[row_w + kx];
                                    if t == 1 {
                                        acc += input[row_in + ix as usize];
                                    } else if t == -1 {
                                        acc -= input[row_in + ix as usize];
                                    }
                                }
                            }
                        }
                        out[out_base + oy * out_w + ox] += acc;
                    }
                }
            }
            for i in 0..(out_h * out_w) {
                out[out_base + i] = out[out_base + i] * s + b;
            }
        }
        out
    }

    fn forward_relu(&self, input: &[f32], h: usize, w: usize) -> Vec<f32> {
        let mut out = self.forward_linear(input, h, w);
        for v in &mut out {
            if *v < 0.0 {
                *v = 0.0;
            }
        }
        out
    }
}

#[derive(Debug, Clone)]
pub struct TernaryResBlock {
    pub c1: TernaryConvLayer,
    pub c2: TernaryConvLayer,
    pub skip: Option<TernaryConvLayer>,
}

impl TernaryResBlock {
    fn load<R: Read>(r: &mut R, in_c: usize, out_c: usize) -> std::io::Result<Self> {
        let c1 = TernaryConvLayer::load(r, in_c, out_c, 3, 3, 1)?;
        let c2 = TernaryConvLayer::load(r, out_c, out_c, 3, 3, 1)?;
        let skip = if in_c != out_c {
            Some(TernaryConvLayer::load(r, in_c, out_c, 1, 1, 0)?)
        } else {
            None
        };
        Ok(Self { c1, c2, skip })
    }

    fn forward(&self, x: &[f32], h: usize, w: usize) -> Vec<f32> {
        let h1 = self.c1.forward_relu(x, h, w);
        let mut out = self.c2.forward_linear(&h1, h, w);
        if let Some(ref sk) = self.skip {
            let s_out = sk.forward_linear(x, h, w);
            for i in 0..out.len() {
                let v = out[i] + s_out[i];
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

#[derive(Debug, Clone)]
pub struct TernaryMat {
    pub rows: usize,
    pub cols: usize,
    pub scale: Vec<f32>,
    pub bias: Vec<f32>,
    pub trits: Vec<i8>,
}

impl TernaryMat {
    fn load<R: Read>(r: &mut R, rows: usize, cols: usize) -> std::io::Result<Self> {
        let count = rows * cols;
        let packed_len = read_u32_le(r)? as usize;
        if packed_len != count.div_ceil(4) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "WSPTRN01 matrix packed_len mismatch",
            ));
        }
        let scale = read_f32_slice(r, rows)?;
        let bias = read_f32_slice(r, rows)?;
        let mut packed = vec![0u8; packed_len];
        r.read_exact(&mut packed)?;
        let trits = unpack_2bit_trits(&packed, count);
        Ok(Self {
            rows,
            cols,
            scale,
            bias,
            trits,
        })
    }

    fn forward(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.rows];
        for r in 0..self.rows {
            let row = &self.trits[r * self.cols..(r + 1) * self.cols];
            let mut acc = 0.0f32;
            for c in 0..self.cols {
                let t = row[c];
                if t == 1 {
                    acc += x[c];
                } else if t == -1 {
                    acc -= x[c];
                }
            }
            out[r] = acc * self.scale[r] + self.bias[r];
        }
        out
    }
}

#[derive(Debug, Clone)]
pub struct TernaryGruDir {
    pub in_dim: usize,
    pub hid: usize,
    pub w_ih: TernaryMat,
    pub w_hh: TernaryMat,
}

impl TernaryGruDir {
    fn load<R: Read>(r: &mut R, in_dim: usize, hid: usize) -> std::io::Result<Self> {
        let w_ih = TernaryMat::load(r, 3 * hid, in_dim)?;
        let w_hh = TernaryMat::load(r, 3 * hid, hid)?;
        Ok(Self {
            in_dim,
            hid,
            w_ih,
            w_hh,
        })
    }

    fn forward(&self, seq: &[f32], t_len: usize, reverse: bool) -> Vec<f32> {
        let mut out = vec![0.0f32; t_len * self.hid];
        let mut h = vec![0.0f32; self.hid];
        let sigmoid = |v: f32| 1.0 / (1.0 + (-v).exp());

        for step in 0..t_len {
            let t = if reverse { t_len - 1 - step } else { step };
            let xt = &seq[t * self.in_dim..(t + 1) * self.in_dim];
            let gi = self.w_ih.forward(xt);
            let gh = self.w_hh.forward(&h);
            let mut h_next = vec![0.0f32; self.hid];
            for j in 0..self.hid {
                let r = sigmoid(gi[j] + gh[j]);
                let z = sigmoid(gi[self.hid + j] + gh[self.hid + j]);
                let n = (gi[2 * self.hid + j] + r * gh[2 * self.hid + j]).tanh();
                h_next[j] = (1.0 - z) * n + z * h[j];
            }
            h = h_next;
            out[t * self.hid..(t + 1) * self.hid].copy_from_slice(&h);
        }
        out
    }
}

/// 2-bit packed Ternary ResCRNN-8M (`WSPTRN01`, `48x192 -> 48` frames).
#[derive(Debug, Clone)]
pub struct TrnCtcNet {
    pub conv1: Conv2d,
    pub res1: TernaryResBlock,
    pub res2: TernaryResBlock,
    pub res3: TernaryResBlock,
    pub res4: TernaryResBlock,
    pub conv5: TernaryConvLayer,
    pub gru1_f: TernaryGruDir,
    pub gru1_r: TernaryGruDir,
    pub gru2_f: TernaryGruDir,
    pub gru2_r: TernaryGruDir,
    pub fc: TernaryMat,
}

impl TrnCtcNet {
    pub fn load_weights<P: AsRef<Path>>(path: P) -> std::io::Result<Self> {
        let file = File::open(path)?;
        let mut r = BufReader::new(file);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Invalid WSPTRN01 magic",
            ));
        }

        let mut conv1 = Conv2d::new(1, 64, 5, 2);
        conv1.weight = read_f32_slice(&mut r, conv1.weight.len())?;
        conv1.bias = read_f32_slice(&mut r, conv1.bias.len())?;

        let res1 = TernaryResBlock::load(&mut r, 64, 128)?;
        let res2 = TernaryResBlock::load(&mut r, 128, 256)?;
        let res3 = TernaryResBlock::load(&mut r, 256, 384)?;
        let res4 = TernaryResBlock::load(&mut r, 384, 384)?;
        let conv5 = TernaryConvLayer::load(&mut r, 384, 384, 3, 1, 0)?;

        let gru1_f = TernaryGruDir::load(&mut r, 384, 256)?;
        let gru1_r = TernaryGruDir::load(&mut r, 384, 256)?;
        let gru2_f = TernaryGruDir::load(&mut r, 512, 256)?;
        let gru2_r = TernaryGruDir::load(&mut r, 512, 256)?;
        let fc = TernaryMat::load(&mut r, 63, 512)?;

        Ok(Self {
            conv1,
            res1,
            res2,
            res3,
            res4,
            conv5,
            gru1_f,
            gru1_r,
            gru2_f,
            gru2_r,
            fc,
        })
    }

    pub fn forward_log_probs(&self, img_48x192: &[f32]) -> Vec<[f32; 63]> {
        assert_eq!(img_48x192.len(), 48 * 192, "TrnCtcNet expects 48x192 input");
        let x1 = max_pool_2x2(&self.conv1.forward_relu(img_48x192, 48, 192), 64, 48, 192); // 64x24x96
        let x2 = max_pool_2x2(&self.res1.forward(&x1, 24, 96), 128, 24, 96); // 128x12x48
        let x3 = max_pool_2x1(&self.res2.forward(&x2, 12, 48), 256, 12, 48); // 256x6x48
        let x4 = max_pool_2x1(&self.res3.forward(&x3, 6, 48), 384, 6, 48); // 384x3x48
        let x5 = self.res4.forward(&x4, 3, 48); // 384x3x48
        let x6 = self.conv5.forward_relu(&x5, 3, 48); // 384x1x48

        let t_len = 48usize;
        let mut seq = vec![0.0f32; t_len * 384];
        for t in 0..t_len {
            for c in 0..384 {
                seq[t * 384 + c] = x6[c * t_len + t];
            }
        }

        let f1 = self.gru1_f.forward(&seq, t_len, false);
        let r1 = self.gru1_r.forward(&seq, t_len, true);
        let mut h1 = vec![0.0f32; t_len * 512];
        for t in 0..t_len {
            h1[t * 512..t * 512 + 256].copy_from_slice(&f1[t * 256..(t + 1) * 256]);
            h1[t * 512 + 256..(t + 1) * 512].copy_from_slice(&r1[t * 256..(t + 1) * 256]);
        }

        let f2 = self.gru2_f.forward(&h1, t_len, false);
        let r2 = self.gru2_r.forward(&h1, t_len, true);
        let mut h2 = vec![0.0f32; t_len * 512];
        for t in 0..t_len {
            h2[t * 512..t * 512 + 256].copy_from_slice(&f2[t * 256..(t + 1) * 256]);
            h2[t * 512 + 256..(t + 1) * 512].copy_from_slice(&r2[t * 256..(t + 1) * 256]);
        }

        let mut out = Vec::with_capacity(t_len);
        for t in 0..t_len {
            let logits = self.fc.forward(&h2[t * 512..(t + 1) * 512]);
            let max_v = logits
                .iter()
                .copied()
                .filter(|v| v.is_finite())
                .fold(f32::NEG_INFINITY, f32::max);
            let sum_exp: f32 = logits
                .iter()
                .map(|&v| if v.is_finite() { (v - max_v).exp() } else { 0.0 })
                .sum();
            let log_z = max_v + sum_exp.max(1e-12).ln();
            let mut lp = [0.0f32; 63];
            for c in 0..63 {
                lp[c] = logits[c] - log_z;
            }
            out.push(lp);
        }
        out
    }

    pub fn predict_word(&self, img_48x192: &[f32]) -> String {
        let lps = self.forward_log_probs(img_48x192);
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

    pub fn predict_word_beam_poltta(&self, img_48x192: &[f32], beam_w: usize) -> String {
        let lp1 = self.forward_log_probs(img_48x192);
        let inv: Vec<f32> = img_48x192.iter().map(|&v| -v).collect();
        let lp2 = self.forward_log_probs(&inv);
        let conf = |lps: &[[f32; 63]]| -> f32 {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_unpack_2bit_trits() {
        // codes: [0=0, 1=+1, 3=-1, 1=+1] -> 0b01_11_01_00 = 0x74
        let trits = unpack_2bit_trits(&[0x74], 4);
        assert_eq!(trits, vec![0, 1, -1, 1]);
    }

    #[test]
    fn test_wsptrn01_bad_magic_rejected() {
        let dir = std::env::temp_dir().join(format!("wsp_trn_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let p = dir.join("bad.wsp");
        std::fs::write(&p, b"BADMAGIC12345678").unwrap();
        let res = TrnCtcNet::load_weights(&p);
        let _ = std::fs::remove_file(&p);
        let _ = std::fs::remove_dir(&dir);
        assert!(res.is_err());
        assert_eq!(res.unwrap_err().kind(), std::io::ErrorKind::InvalidData);
    }
}
