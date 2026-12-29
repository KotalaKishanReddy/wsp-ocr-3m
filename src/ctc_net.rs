use crate::tensor::{max_pool_2x2, read_f32_slice, Conv2d, Linear};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

const CTC_MAGIC: &[u8; 8] = b"WSPCTC01";
const CTC_CHARS: &[u8] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

/// 1-layer unidirectional GRU cell weights (PyTorch GRU parameter layout).
#[derive(Clone, Debug)]
pub struct GruDir {
    pub in_size: usize,
    pub hid_size: usize,
    /// [3*hid, in]
    pub w_ih: Vec<f32>,
    /// [3*hid, hid]
    pub w_hh: Vec<f32>,
    /// [3*hid]
    pub b_ih: Vec<f32>,
    /// [3*hid]
    pub b_hh: Vec<f32>,
}

impl GruDir {
    fn new(in_size: usize, hid_size: usize) -> Self {
        Self {
            in_size,
            hid_size,
            w_ih: vec![0.0; 3 * hid_size * in_size],
            w_hh: vec![0.0; 3 * hid_size * hid_size],
            b_ih: vec![0.0; 3 * hid_size],
            b_hh: vec![0.0; 3 * hid_size],
        }
    }

    fn load<R: Read>(r: &mut R, in_size: usize, hid_size: usize) -> std::io::Result<Self> {
        let mut g = Self::new(in_size, hid_size);
        g.w_ih = read_f32_slice(r, g.w_ih.len())?;
        g.w_hh = read_f32_slice(r, g.w_hh.len())?;
        g.b_ih = read_f32_slice(r, g.b_ih.len())?;
        g.b_hh = read_f32_slice(r, g.b_hh.len())?;
        Ok(g)
    }

    pub fn load_pub<R: Read>(r: &mut R, in_size: usize, hid_size: usize) -> std::io::Result<Self> {
        Self::load(r, in_size, hid_size)
    }

    /// Run GRU over sequence `[T, in_size]`, returning `[T, hid_size]`.
    pub fn forward_pub(&self, seq: &[f32], t_len: usize, reverse: bool) -> Vec<f32> {
        self.forward(seq, t_len, reverse)
    }

    fn forward(&self, seq: &[f32], t_len: usize, reverse: bool) -> Vec<f32> {
        let h_sz = self.hid_size;
        let i_sz = self.in_size;
        let mut out = vec![0.0f32; t_len * h_sz];
        let mut h = vec![0.0f32; h_sz];
        let mut gi = vec![0.0f32; 3 * h_sz];
        let mut gh = vec![0.0f32; 3 * h_sz];

        for step in 0..t_len {
            let t = if reverse { t_len - 1 - step } else { step };
            let x = &seq[t * i_sz..(t + 1) * i_sz];

            for row in 0..(3 * h_sz) {
                let w_row = &self.w_ih[row * i_sz..(row + 1) * i_sz];
                let mut s = self.b_ih[row];
                for k in 0..i_sz {
                    s += w_row[k] * x[k];
                }
                gi[row] = s;

                let wh_row = &self.w_hh[row * h_sz..(row + 1) * h_sz];
                let mut sh = self.b_hh[row];
                for k in 0..h_sz {
                    sh += wh_row[k] * h[k];
                }
                gh[row] = sh;
            }

            // PyTorch GRU gate order: r (0..h), z (h..2h), n (2h..3h)
            for j in 0..h_sz {
                let r = 1.0 / (1.0 + (-(gi[j] + gh[j])).exp());
                let z = 1.0 / (1.0 + (-(gi[h_sz + j] + gh[h_sz + j])).exp());
                let n = (gi[2 * h_sz + j] + r * gh[2 * h_sz + j]).tanh();
                h[j] = (1.0 - z) * n + z * h[j];
            }
            out[t * h_sz..(t + 1) * h_sz].copy_from_slice(&h);
        }
        out
    }
}

/// 2,300,671-parameter Gabor-initialized CNN + 2-Layer BiGRU + CTC Network (pure `std` Rust).
#[derive(Clone, Debug)]
pub struct CtcNet {
    pub conv1: Conv2d,
    pub conv2: Conv2d,
    pub conv3: Conv2d,
    pub conv4: Conv2d,
    pub conv5: Conv2d, // kernel (2, 1) -> handled via manual conv
    pub gru1_fwd: GruDir,
    pub gru1_rev: GruDir,
    pub gru2_fwd: GruDir,
    pub gru2_rev: GruDir,
    pub fc: Linear,
}

impl CtcNet {
    pub fn load_weights<P: AsRef<Path>>(path: P) -> std::io::Result<Self> {
        let file = File::open(path)?;
        let mut r = BufReader::new(file);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != CTC_MAGIC {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Invalid WSPCTC01 magic header",
            ));
        }
        let mut tot_buf = [0u8; 8];
        r.read_exact(&mut tot_buf)?;
        let declared = u64::from_le_bytes(tot_buf);
        if declared != 2_300_607 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("Unexpected WSPCTC01 param count: {declared}"),
            ));
        }

        let mut load_conv = |in_c, out_c, k, pad| -> std::io::Result<Conv2d> {
            let mut c = Conv2d::new(in_c, out_c, k, pad);
            c.weight = read_f32_slice(&mut r, c.weight.len())?;
            c.bias = read_f32_slice(&mut r, c.bias.len())?;
            Ok(c)
        };

        let conv1 = load_conv(1, 64, 5, 2)?;
        let conv2 = load_conv(64, 128, 3, 1)?;
        let conv3 = load_conv(128, 256, 3, 1)?;
        let conv4 = load_conv(256, 256, 3, 1)?;
        // conv5 is 256 -> 256 with kernel 2x1
        let mut conv5 = Conv2d::new(256, 256, 2, 0);
        conv5.weight = read_f32_slice(&mut r, 256 * 256 * 2)?;
        conv5.bias = read_f32_slice(&mut r, 256)?;

        // PyTorch 2-layer BiGRU parameter order:
        // l0_fwd, l0_rev, l1_fwd, l1_rev (each has w_ih, w_hh, b_ih, b_hh)
        let gru1_fwd = GruDir::load(&mut r, 256, 192)?;
        let gru1_rev = GruDir::load(&mut r, 256, 192)?;
        let gru2_fwd = GruDir::load(&mut r, 384, 192)?;
        let gru2_rev = GruDir::load(&mut r, 384, 192)?;

        let mut fc = Linear::new(384, 63);
        fc.weight = read_f32_slice(&mut r, fc.weight.len())?;
        fc.bias = read_f32_slice(&mut r, fc.bias.len())?;

        Ok(Self {
            conv1,
            conv2,
            conv3,
            conv4,
            conv5,
            gru1_fwd,
            gru1_rev,
            gru2_fwd,
            gru2_rev,
            fc,
        })
    }

    /// Forward pass on a `32 x 128` grayscale image normalized in `[-1.0, 1.0]`.
    pub fn predict_word(&self, img_32x128: &[f32]) -> String {
        assert_eq!(img_32x128.len(), 32 * 128, "CtcNet expects 32x128 input");
        let x1 = max_pool_2x2(&self.conv1.forward_relu(img_32x128, 32, 128), 64, 32, 128); // 64x16x64
        let x2 = max_pool_2x2(&self.conv2.forward_relu(&x1, 16, 64), 128, 16, 64); // 128x8x32
        let x3 = max_pool_2x1(&self.conv3.forward_relu(&x2, 8, 32), 256, 8, 32); // 256x4x32
        let x4 = max_pool_2x1(&self.conv4.forward_relu(&x3, 4, 32), 256, 4, 32); // 256x2x32

        // Conv5: 256 -> 256 with kernel (2, 1) -> [T=32, 256]
        let t_len = 32usize;
        let mut seq = vec![0.0f32; t_len * 256];
        for t in 0..t_len {
            for oc in 0..256 {
                let mut sum = self.conv5.bias[oc];
                let w_oc = oc * 256 * 2;
                for ic in 0..256 {
                    let v0 = x4[(ic * 2) * t_len + t];
                    let v1 = x4[(ic * 2 + 1) * t_len + t];
                    sum += v0 * self.conv5.weight[w_oc + ic * 2]
                        + v1 * self.conv5.weight[w_oc + ic * 2 + 1];
                }
                seq[t * 256 + oc] = if sum > 0.0 { sum } else { 0.0 };
            }
        }

        // BiGRU Layer 1
        let f1 = self.gru1_fwd.forward(&seq, t_len, false);
        let r1 = self.gru1_rev.forward(&seq, t_len, true);
        let mut h1 = vec![0.0f32; t_len * 384];
        for t in 0..t_len {
            h1[t * 384..t * 384 + 192].copy_from_slice(&f1[t * 192..(t + 1) * 192]);
            h1[t * 384 + 192..(t + 1) * 384].copy_from_slice(&r1[t * 192..(t + 1) * 192]);
        }

        // BiGRU Layer 2
        let f2 = self.gru2_fwd.forward(&h1, t_len, false);
        let r2 = self.gru2_rev.forward(&h1, t_len, true);
        let mut h2 = vec![0.0f32; t_len * 384];
        for t in 0..t_len {
            h2[t * 384..t * 384 + 192].copy_from_slice(&f2[t * 192..(t + 1) * 192]);
            h2[t * 384 + 192..(t + 1) * 384].copy_from_slice(&r2[t * 192..(t + 1) * 192]);
        }

        // CTC linear readout + greedy decode
        let mut out = String::new();
        let mut prev = 0usize;
        for t in 0..t_len {
            let logits = self.fc.forward(&h2[t * 384..(t + 1) * 384], false);
            let (best, _) = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .unwrap();
            if best != 0 && best != prev {
                out.push(CTC_CHARS[best - 1] as char);
            }
            prev = best;
        }
        out
    }
}

fn max_pool_2x1(input: &[f32], c: usize, h: usize, w: usize) -> Vec<f32> {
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
