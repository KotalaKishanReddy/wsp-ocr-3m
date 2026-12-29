use std::io::{Read, Write};

/// Dense 2D Convolution layer (NCHW layout for single sample: C x H x W).
#[derive(Clone, Debug)]
pub struct Conv2d {
    pub in_c: usize,
    pub out_c: usize,
    pub k: usize,
    pub pad: usize,
    /// Weight shape: [out_c, in_c, k, k]
    pub weight: Vec<f32>,
    /// Bias shape: [out_c]
    pub bias: Vec<f32>,
}

impl Conv2d {
    pub fn new(in_c: usize, out_c: usize, k: usize, pad: usize) -> Self {
        Self {
            in_c,
            out_c,
            k,
            pad,
            weight: vec![0.0; out_c * in_c * k * k],
            bias: vec![0.0; out_c],
        }
    }

    pub fn param_count(&self) -> usize {
        self.weight.len() + self.bias.len()
    }

    #[inline]
    pub fn set_weight(&mut self, oc: usize, ic: usize, ky: usize, kx: usize, val: f32) {
        let idx = ((oc * self.in_c + ic) * self.k + ky) * self.k + kx;
        self.weight[idx] = val;
    }

    #[inline]
    pub fn get_weight(&self, oc: usize, ic: usize, ky: usize, kx: usize) -> f32 {
        let idx = ((oc * self.in_c + ic) * self.k + ky) * self.k + kx;
        self.weight[idx]
    }

    /// Forward pass with fused ReLU activation.
    pub fn forward_relu(&self, input: &[f32], h: usize, w: usize) -> Vec<f32> {
        assert_eq!(input.len(), self.in_c * h * w, "Conv2d input length mismatch");
        assert!(h + 2 * self.pad + 1 >= self.k && w + 2 * self.pad + 1 >= self.k, "Conv2d input smaller than kernel");
        let out_h = h + 2 * self.pad - self.k + 1;
        let out_w = w + 2 * self.pad - self.k + 1;
        let mut out = vec![0.0f32; self.out_c * out_h * out_w];
        let k2 = self.k * self.k;

        for oc in 0..self.out_c {
            let b = self.bias[oc];
            let out_base = oc * out_h * out_w;
            let w_oc_base = oc * self.in_c * k2;

            // Initialize with bias
            out[out_base..out_base + out_h * out_w].fill(b);

            // Accumulate per input channel for cache locality
            for ic in 0..self.in_c {
                let in_base = ic * h * w;
                let w_ic_base = w_oc_base + ic * k2;
                let slice = &self.weight[w_ic_base..w_ic_base + k2];

                for oy in 0..out_h {
                    let iy0 = oy as isize - self.pad as isize;
                    for ox in 0..out_w {
                        let ix0 = ox as isize - self.pad as isize;
                        let mut acc = 0.0f32;
                        for ky in 0..self.k {
                            let iy = iy0 + ky as isize;
                            if iy < 0 || iy >= h as isize {
                                continue;
                            }
                            let row_in = in_base + (iy as usize) * w;
                            let row_w = ky * self.k;
                            for kx in 0..self.k {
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

            // Fused ReLU
            for i in 0..(out_h * out_w) {
                let v = out[out_base + i];
                if v < 0.0 {
                    out[out_base + i] = 0.0;
                }
            }
        }
        out
    }
}

/// 2x2 MaxPool with stride 2.
pub fn max_pool_2x2(input: &[f32], c: usize, h: usize, w: usize) -> Vec<f32> {
    let out_h = h / 2;
    let out_w = w / 2;
    let mut out = vec![0.0f32; c * out_h * out_w];
    for ch in 0..c {
        let in_base = ch * h * w;
        let out_base = ch * out_h * out_w;
        for oy in 0..out_h {
            let iy = oy * 2;
            for ox in 0..out_w {
                let ix = ox * 2;
                let a = input[in_base + iy * w + ix];
                let b = input[in_base + iy * w + ix + 1];
                let c1 = input[in_base + (iy + 1) * w + ix];
                let d = input[in_base + (iy + 1) * w + ix + 1];
                out[out_base + oy * out_w + ox] = a.max(b).max(c1).max(d);
            }
        }
    }
    out
}

/// Dense Linear layer: y = W * x + b
#[derive(Clone, Debug)]
pub struct Linear {
    pub in_f: usize,
    pub out_f: usize,
    /// Weight shape: [out_f, in_f]
    pub weight: Vec<f32>,
    /// Bias shape: [out_f]
    pub bias: Vec<f32>,
}

impl Linear {
    pub fn new(in_f: usize, out_f: usize) -> Self {
        Self {
            in_f,
            out_f,
            weight: vec![0.0; out_f * in_f],
            bias: vec![0.0; out_f],
        }
    }

    pub fn param_count(&self) -> usize {
        self.weight.len() + self.bias.len()
    }

    pub fn forward(&self, input: &[f32], relu: bool) -> Vec<f32> {
        debug_assert_eq!(input.len(), self.in_f);
        let mut out = vec![0.0f32; self.out_f];
        for o in 0..self.out_f {
            let row = &self.weight[o * self.in_f..(o + 1) * self.in_f];
            let mut sum = self.bias[o];
            // Unrolled dot product for auto-vectorization
            let mut i = 0;
            let n = self.in_f;
            while i + 4 <= n {
                sum += row[i] * input[i]
                    + row[i + 1] * input[i + 1]
                    + row[i + 2] * input[i + 2]
                    + row[i + 3] * input[i + 3];
                i += 4;
            }
            while i < n {
                sum += row[i] * input[i];
                i += 1;
            }
            out[o] = if relu && sum < 0.0 { 0.0 } else { sum };
        }
        out
    }
}

pub fn softmax(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max_v = logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    if !max_v.is_finite() {
        return vec![0.0; logits.len()];
    }
    let mut exps: Vec<f32> = logits
        .iter()
        .map(|&x| if x.is_finite() { (x - max_v).exp() } else { 0.0 })
        .collect();
    let sum: f32 = exps.iter().sum();
    if sum > 0.0 && sum.is_finite() {
        for v in &mut exps {
            *v /= sum;
        }
    }
    exps
}

pub fn write_f32_slice<W: Write>(w: &mut W, data: &[f32]) -> std::io::Result<()> {
    let mut buf = [0u8; 4096];
    for chunk in data.chunks(buf.len() / 4) {
        let mut n = 0;
        for &v in chunk {
            buf[n..n + 4].copy_from_slice(&v.to_le_bytes());
            n += 4;
        }
        w.write_all(&buf[..n])?;
    }
    Ok(())
}

pub fn read_f32_slice<R: Read>(r: &mut R, len: usize) -> std::io::Result<Vec<f32>> {
    let _total_bytes = len.checked_mul(4).ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "tensor byte size overflow")
    })?;
    let mut out = Vec::with_capacity(len);
    let mut buf = [0u8; 4096];
    let mut rem = len;
    while rem > 0 {
        let take = rem.min(buf.len() / 4);
        let nbytes = take * 4;
        r.read_exact(&mut buf[..nbytes])?;
        for chunk in buf[..nbytes].chunks_exact(4) {
            let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if !v.is_finite() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "non-finite float in weights",
                ));
            }
            out.push(v);
        }
        rem -= take;
    }
    Ok(out)
}
