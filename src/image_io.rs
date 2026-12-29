use crate::IMG_SIZE;
use std::fs;
use std::path::Path;
use std::process::Command;

pub struct GrayImage {
    pub width: usize,
    pub height: usize,
    /// Normalized ink intensity in [0.0, 1.0] where 1.0 = ink, 0.0 = background.
    pub pixels: Vec<f32>,
}

impl GrayImage {
    /// Load a raw PGM resized bilinearly to `128 x 32` and normalized to `[-1.0, 1.0]` (for `CtcNet`).
    pub fn load_32x128_raw<P: AsRef<Path>>(path: P) -> Result<Vec<f32>, String> {
        Self::load_32xw_raw(path, 128)
    }

    /// Load a raw PGM resized bilinearly to `160 x 32` and normalized to `[-1.0, 1.0]` (for `ResCtcNet`).
    pub fn load_32x160_raw<P: AsRef<Path>>(path: P) -> Result<Vec<f32>, String> {
        Self::load_32xw_raw(path, 160)
    }

    fn load_32xw_raw<P: AsRef<Path>>(path: P, target_w: usize) -> Result<Vec<f32>, String> {
        let p = path.as_ref();
        let data = fs::read(p).map_err(|e| format!("read {}: {e}", p.display()))?;
        Self::from_pgm_bytes_32xw_raw(&data, target_w)
    }

    pub fn from_pgm_bytes_32xw_raw(data: &[u8], target_w: usize) -> Result<Vec<f32>, String> {
        if target_w == 0 {
            return Err("target_w must be > 0".into());
        }
        let mut idx = 0usize;
        let next_tok = |i: &mut usize| -> Option<String> {
            while *i < data.len() {
                let b = data[*i];
                if b.is_ascii_whitespace() {
                    *i += 1;
                } else if b == b'#' {
                    while *i < data.len() && data[*i] != b'\n' {
                        *i += 1;
                    }
                } else {
                    break;
                }
            }
            if *i >= data.len() { return None; }
            let s = *i;
            while *i < data.len() && !data[*i].is_ascii_whitespace() {
                *i += 1;
            }
            Some(String::from_utf8_lossy(&data[s..*i]).into_owned())
        };
        let magic = next_tok(&mut idx).ok_or("empty")?;
        if magic != "P5" {
            return Err("expected P5".into());
        }
        let w: usize = next_tok(&mut idx).ok_or("w")?.parse().map_err(|_| "w")?;
        let h: usize = next_tok(&mut idx).ok_or("h")?.parse().map_err(|_| "h")?;
        let maxv: f32 = next_tok(&mut idx).ok_or("maxv")?.parse().map_err(|_| "maxv")?;
        if w == 0 || h == 0 || w > 16384 || h > 16384 {
            return Err(format!("invalid PGM dimensions: {w}x{h}"));
        }
        let npix = w.checked_mul(h).filter(|&n| n <= 64 * 1024 * 1024).ok_or("PGM dimensions out of bounds")?;
        if !maxv.is_finite() || maxv <= 0.0 || maxv > 255.0 {
            return Err(format!("invalid 8-bit P5 maxval: {maxv}"));
        }
        if idx < data.len() && data[idx].is_ascii_whitespace() {
            idx += 1;
        }
        let end = idx.checked_add(npix).ok_or("PGM size overflow")?;
        let pix = data.get(idx..end).ok_or("truncated P5 pixel data")?;
        let mut out = vec![0.0f32; 32 * target_w];
        for oy in 0..32 {
            let sy = (oy as f32 + 0.5) * (h as f32 / 32.0) - 0.5;
            let y0 = (sy.floor().clamp(0.0, (h - 1) as f32) as usize).min(h - 1);
            let y1 = (y0 + 1).min(h - 1);
            let fy = (sy - y0 as f32).clamp(0.0, 1.0);
            for ox in 0..target_w {
                let sx = (ox as f32 + 0.5) * (w as f32 / target_w as f32) - 0.5;
                let x0 = (sx.floor().clamp(0.0, (w - 1) as f32) as usize).min(w - 1);
                let x1 = (x0 + 1).min(w - 1);
                let fx = (sx - x0 as f32).clamp(0.0, 1.0);
                let v00 = pix[y0 * w + x0] as f32 / maxv;
                let v10 = pix[y0 * w + x1] as f32 / maxv;
                let v01 = pix[y1 * w + x0] as f32 / maxv;
                let v11 = pix[y1 * w + x1] as f32 / maxv;
                let v = (v00 * (1.0 - fx) + v10 * fx) * (1.0 - fy)
                    + (v01 * (1.0 - fx) + v11 * fx) * fy;
                out[oy * target_w + ox] = (v - 0.5) * 2.0;
            }
        }
        Ok(out)
    }

    /// Read PGM or convert PNG/JPG via ImageMagick (`magick` with `convert` fallback) to raw PGM bytes.
    fn read_pgm_bytes<P: AsRef<Path>>(path: P) -> Result<Vec<u8>, String> {
        let p = path.as_ref();
        let ext = p
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        if ext == "pgm" {
            return fs::read(p).map_err(|e| format!("Failed to read {}: {e}", p.display()));
        }
        let abs = fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
        let run_tool = |bin: &str| {
            Command::new(bin)
                .arg(&abs)
                .arg("-colorspace")
                .arg("Gray")
                .arg("-depth")
                .arg("8")
                .arg("pgm:-")
                .output()
        };
        let out = match run_tool("magick") {
            Ok(o) => o,
            Err(_) => run_tool("convert")
                .map_err(|e| format!("Failed to run ImageMagick magick/convert: {e}"))?,
        };
        if !out.status.success() {
            return Err(format!(
                "ImageMagick failed: {}",
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        Ok(out.stdout)
    }

    /// Load raw grayscale image resized to 32 x `target_w` in [-1.0, 1.0] (for CTC models).
    pub fn load_raw_32xw<P: AsRef<Path>>(path: P, target_w: usize) -> Result<Vec<f32>, String> {
        let bytes = Self::read_pgm_bytes(path)?;
        Self::from_pgm_bytes_32xw_raw(&bytes, target_w)
    }

    /// Load raw grayscale image with aspect-preserving resize & border-median pad to 48x192 (for WSPTRN01).
    pub fn load_raw_48x192_aspect<P: AsRef<Path>>(path: P) -> Result<Vec<f32>, String> {
        let data = Self::read_pgm_bytes(path)?;
        let mut idx = 0usize;
        let next_tok = |i: &mut usize| -> Option<String> {
            while *i < data.len() {
                let b = data[*i];
                if b.is_ascii_whitespace() { *i += 1; }
                else if b == b'#' { while *i < data.len() && data[*i] != b'\n' { *i += 1; } }
                else { break; }
            }
            if *i >= data.len() { return None; }
            let s = *i;
            while *i < data.len() && !data[*i].is_ascii_whitespace() { *i += 1; }
            Some(String::from_utf8_lossy(&data[s..*i]).into_owned())
        };
        let magic = next_tok(&mut idx).ok_or("empty")?;
        if magic != "P5" { return Err("expected P5".into()); }
        let w: usize = next_tok(&mut idx).ok_or("w")?.parse().map_err(|_| "w")?;
        let h: usize = next_tok(&mut idx).ok_or("h")?.parse().map_err(|_| "h")?;
        let maxv: f32 = next_tok(&mut idx).ok_or("maxv")?.parse().map_err(|_| "maxv")?;
        if w == 0 || h == 0 || w > 16384 || h > 16384 { return Err("invalid PGM dims".into()); }
        let npix = w.checked_mul(h).filter(|&n| n <= 64 * 1024 * 1024).ok_or("PGM overflow")?;
        if !maxv.is_finite() || maxv <= 0.0 || maxv > 255.0 { return Err("invalid maxval".into()); }
        if idx < data.len() && data[idx].is_ascii_whitespace() { idx += 1; }
        let pix = data.get(idx..idx.checked_add(npix).ok_or("overflow")?).ok_or("truncated P5")?;

        let new_w = ((w as f32 * 48.0 / h as f32).round() as usize).clamp(16, 192);
        let mut res = vec![0.0f32; 48 * new_w];
        for oy in 0..48 {
            let sy = (oy as f32 + 0.5) * (h as f32 / 48.0) - 0.5;
            let y0 = (sy.floor().clamp(0.0, (h - 1) as f32) as usize).min(h - 1);
            let y1 = (y0 + 1).min(h - 1);
            let fy = (sy - y0 as f32).clamp(0.0, 1.0);
            for ox in 0..new_w {
                let sx = (ox as f32 + 0.5) * (w as f32 / new_w as f32) - 0.5;
                let x0 = (sx.floor().clamp(0.0, (w - 1) as f32) as usize).min(w - 1);
                let x1 = (x0 + 1).min(w - 1);
                let fx = (sx - x0 as f32).clamp(0.0, 1.0);
                let v00 = pix[y0 * w + x0] as f32 / maxv;
                let v10 = pix[y0 * w + x1] as f32 / maxv;
                let v01 = pix[y1 * w + x0] as f32 / maxv;
                let v11 = pix[y1 * w + x1] as f32 / maxv;
                res[oy * new_w + ox] = (v00 * (1.0 - fx) + v10 * fx) * (1.0 - fy)
                    + (v01 * (1.0 - fx) + v11 * fx) * fy;
            }
        }
        if new_w >= 192 {
            return Ok(res.into_iter().map(|v| (v - 0.5) * 2.0).collect());
        }
        let mut border = Vec::with_capacity(2 * new_w + 96);
        border.extend_from_slice(&res[0..new_w]);
        border.extend_from_slice(&res[47 * new_w..48 * new_w]);
        for y in 0..48 {
            border.push(res[y * new_w]);
            border.push(res[y * new_w + new_w - 1]);
        }
        border.sort_by(|a, b| a.total_cmp(b));
        let pad_val = border[border.len() / 2];
        let mut canvas = vec![(pad_val - 0.5) * 2.0; 48 * 192];
        let x0 = (192 - new_w) / 2;
        for y in 0..48 {
            for x in 0..new_w {
                canvas[y * 192 + x0 + x] = (res[y * new_w + x] - 0.5) * 2.0;
            }
        }
        Ok(canvas)
    }

    /// Load PGM natively or convert PNG/JPG/etc. via ImageMagick `magick` / `convert`.
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        Self::load_with_polarity(path, None)
    }

    /// Load image with optional forced polarity (`Some(true)` = invert, `Some(false)` = normal, `None` = auto).
    pub fn load_with_polarity<P: AsRef<Path>>(path: P, force_invert: Option<bool>) -> Result<Self, String> {
        let bytes = Self::read_pgm_bytes(path)?;
        Self::from_pgm_bytes_polarity(&bytes, force_invert)
    }

    pub fn from_pgm_bytes(data: &[u8]) -> Result<Self, String> {
        Self::from_pgm_bytes_polarity(data, None)
    }

    pub fn from_pgm_bytes_polarity(data: &[u8], force_invert: Option<bool>) -> Result<Self, String> {
        let mut idx = 0usize;
        let next_token = |i: &mut usize| -> Option<String> {
            while *i < data.len() {
                let b = data[*i];
                if b.is_ascii_whitespace() {
                    *i += 1;
                } else if b == b'#' {
                    while *i < data.len() && data[*i] != b'\n' {
                        *i += 1;
                    }
                } else {
                    break;
                }
            }
            if *i >= data.len() {
                return None;
            }
            let start = *i;
            while *i < data.len() && !data[*i].is_ascii_whitespace() {
                *i += 1;
            }
            Some(String::from_utf8_lossy(&data[start..*i]).into_owned())
        };

        let magic = next_token(&mut idx).ok_or("Empty PGM")?;
        let w: usize = next_token(&mut idx)
            .ok_or("Missing width")?
            .parse()
            .map_err(|_| "Invalid width")?;
        let h: usize = next_token(&mut idx)
            .ok_or("Missing height")?
            .parse()
            .map_err(|_| "Invalid height")?;
        let maxval: f32 = next_token(&mut idx)
            .ok_or("Missing maxval")?
            .parse()
            .map_err(|_| "Invalid maxval")?;

        if w == 0 || h == 0 || w > 16384 || h > 16384 {
            return Err(format!("Invalid PGM dimensions: {w}x{h}"));
        }
        let npix = w
            .checked_mul(h)
            .filter(|&n| n <= 64 * 1024 * 1024)
            .ok_or("PGM dimensions exceed bounds")?;
        if !maxval.is_finite() || maxval <= 0.0 || maxval > 65535.0 {
            return Err(format!("Invalid PGM maxval: {maxval}"));
        }

        let mut raw = if magic == "P5" {
            // Skip single whitespace byte after maxval
            if idx < data.len() && data[idx].is_ascii_whitespace() {
                idx += 1;
            }
            let end = idx.checked_add(npix).ok_or("PGM size overflow")?;
            let pix = data.get(idx..end).ok_or("Truncated P5 pixel data")?;
            pix.iter().map(|&b| b as f32 / maxval).collect()
        } else if magic == "P2" {
            let mut vbuf = vec![0.0f32; npix];
            for item in &mut vbuf {
                let tok = next_token(&mut idx).ok_or("Truncated P2 pixel data")?;
                let v: f32 = tok.parse().map_err(|_| "Invalid P2 pixel")?;
                if !v.is_finite() {
                    return Err("Non-finite P2 pixel".into());
                }
                *item = v / maxval;
            }
            vbuf
        } else {
            return Err(format!("Unsupported PGM magic: {magic}"));
        };

        // 1. Min-max contrast stretch [min..max] -> [0..1]
        let min_v = raw.iter().copied().fold(f32::INFINITY, f32::min);
        let max_v = raw.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let span = (max_v - min_v).max(1e-4);
        for v in &mut raw {
            *v = ((*v - min_v) / span).clamp(0.0, 1.0);
        }

        // 2. 2x bilinear upscale if height < 48 so small scene crops have smooth strokes & valleys
        let (mut w, mut h) = (w, h);
        if h < 48 && w >= 2 && h >= 2 {
            let nw = w * 2;
            let nh = h * 2;
            let mut up = vec![0.0f32; nw * nh];
            for oy in 0..nh {
                let sy = (oy as f32 + 0.5) * 0.5 - 0.5;
                let y0 = sy.floor().clamp(0.0, (h - 1) as f32) as usize;
                let y1 = (y0 + 1).min(h - 1);
                let fy = (sy - y0 as f32).clamp(0.0, 1.0);
                for ox in 0..nw {
                    let sx = (ox as f32 + 0.5) * 0.5 - 0.5;
                    let x0 = sx.floor().clamp(0.0, (w - 1) as f32) as usize;
                    let x1 = (x0 + 1).min(w - 1);
                    let fx = (sx - x0 as f32).clamp(0.0, 1.0);
                    let v00 = raw[y0 * w + x0];
                    let v10 = raw[y0 * w + x1];
                    let v01 = raw[y1 * w + x0];
                    let v11 = raw[y1 * w + x1];
                    up[oy * nw + ox] = (v00 * (1.0 - fx) + v10 * fx) * (1.0 - fy)
                        + (v01 * (1.0 - fx) + v11 * fx) * fy;
                }
            }
            raw = up;
            w = nw;
            h = nh;
        }

        // 3. Polarity selection
        let should_invert = match force_invert {
            Some(inv) => inv,
            None => {
                let mut border_sum = 0.0f32;
                let mut border_cnt = 0usize;
                for x in 0..w {
                    border_sum += raw[x] + raw[(h - 1) * w + x];
                    border_cnt += 2;
                }
                for y in 0..h {
                    border_sum += raw[y * w] + raw[y * w + (w - 1)];
                    border_cnt += 2;
                }
                let bg = border_sum / (border_cnt.max(1) as f32);

                let mut inner_sum = 0.0f32;
                let mut inner_cnt = 0usize;
                for y in (h / 4)..((3 * h / 4).max(h / 4 + 1)) {
                    for x in (w / 4)..((3 * w / 4).max(w / 4 + 1)) {
                        inner_sum += raw[y * w + x];
                        inner_cnt += 1;
                    }
                }
                let inner = inner_sum / (inner_cnt.max(1) as f32);
                bg > inner + 0.02 || ((bg - inner).abs() <= 0.02 && bg > 0.5)
            }
        };

        if should_invert {
            for v in &mut raw {
                *v = 1.0 - *v;
            }
        }

        // Otsu's threshold on [0, 1] to suppress scene background clutter
        let compute_otsu = |buf: &[f32]| -> f32 {
            let mut hist = [0usize; 256];
            for &v in buf {
                let b = (v * 255.0).clamp(0.0, 255.0) as usize;
                hist[b] += 1;
            }
            let total_px = buf.len() as f64;
            let mut sum_all = 0.0f64;
            for (i, &c) in hist.iter().enumerate() {
                sum_all += (i as f64) * (c as f64);
            }
            let mut sum_b = 0.0f64;
            let mut w_b = 0.0f64;
            let mut max_var = -1.0f64;
            let mut best_t = 128usize;
            for (t, &c) in hist.iter().enumerate() {
                w_b += c as f64;
                if w_b == 0.0 {
                    continue;
                }
                let w_f = total_px - w_b;
                if w_f == 0.0 {
                    break;
                }
                sum_b += (t as f64) * (c as f64);
                let m_b = sum_b / w_b;
                let m_f = (sum_all - sum_b) / w_f;
                let var_between = w_b * w_f * (m_b - m_f) * (m_b - m_f);
                if var_between > max_var {
                    max_var = var_between;
                    best_t = t;
                }
            }
            (best_t as f32 / 255.0).clamp(0.15, 0.85)
        };

        // 4. Slow-gradient illumination flattening (2D Integral Image) before Otsu
        //    Subtracts 60% of local-vs-global background drift without amplifying flat noise.
        let mut integ = vec![0.0f64; (w + 1) * (h + 1)];
        let stride = w + 1;
        for y in 0..h {
            let mut row_s = 0.0f64;
            for x in 0..w {
                row_s += raw[y * w + x] as f64;
                integ[(y + 1) * stride + (x + 1)] = integ[y * stride + (x + 1)] + row_s;
            }
        }
        let g_mean = (integ[h * stride + w] / (w * h).max(1) as f64) as f32;
        let rad = (h / 2).clamp(8, 28);
        let mut flat = vec![0.0f32; w * h];
        for y in 0..h {
            let y0 = y.saturating_sub(rad);
            let y1 = (y + rad + 1).min(h);
            for x in 0..w {
                let x0 = x.saturating_sub(rad);
                let x1 = (x + rad + 1).min(w);
                let area = ((y1 - y0) * (x1 - x0)).max(1) as f64;
                let s = integ[y1 * stride + x1] - integ[y0 * stride + x1]
                    - integ[y1 * stride + x0]
                    + integ[y0 * stride + x0];
                let lmean = (s / area) as f32;
                flat[y * w + x] = (raw[y * w + x] - 0.60 * (lmean - g_mean)).clamp(0.0, 1.0);
            }
        }
        raw = flat;

        let otsu = compute_otsu(&raw);
        let denom = (1.0 - otsu).max(0.15);
        for v in &mut raw {
            *v = ((*v - otsu * 0.88).max(0.0) / denom).clamp(0.0, 1.0);
        }

        Ok(Self {
            width: w,
            height: h,
            pixels: raw,
        })
    }
}

/// Normalize a glyph crop into a 32x32 tensor (aspect-preserving fit into 26x26, centered).
pub fn normalize_glyph_32x32(buf: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut min_x = w;
    let mut max_x = 0usize;
    let mut min_y = h;
    let mut max_y = 0usize;
    let mut found = false;

    for y in 0..h {
        for x in 0..w {
            if buf[y * w + x] > 0.08 {
                found = true;
                if x < min_x {
                    min_x = x;
                }
                if x > max_x {
                    max_x = x;
                }
                if y < min_y {
                    min_y = y;
                }
                if y > max_y {
                    max_y = y;
                }
            }
        }
    }

    if !found {
        return vec![0.0; IMG_SIZE * IMG_SIZE];
    }

    let bw = (max_x - min_x + 1) as f32;
    let bh = (max_y - min_y + 1) as f32;
    let target_box = 26.0f32;
    let scale = target_box / bw.max(bh);
    let dst_w = bw * scale;
    let dst_h = bh * scale;
    let off_x = (IMG_SIZE as f32 - dst_w) * 0.5;
    let off_y = (IMG_SIZE as f32 - dst_h) * 0.5;

    let mut out = vec![0.0f32; IMG_SIZE * IMG_SIZE];
    let mut max_v = 0.0f32;

    for oy in 0..IMG_SIZE {
        for ox in 0..IMG_SIZE {
            let sx = (ox as f32 + 0.5 - off_x) / scale + (min_x as f32) - 0.5;
            let sy = (oy as f32 + 0.5 - off_y) / scale + (min_y as f32) - 0.5;

            if sx >= -0.5 && sx <= (w as f32 - 0.5) && sy >= -0.5 && sy <= (h as f32 - 0.5) {
                let x0 = sx.floor().clamp(0.0, (w - 1) as f32) as usize;
                let y0 = sy.floor().clamp(0.0, (h - 1) as f32) as usize;
                let x1 = (x0 + 1).min(w - 1);
                let y1 = (y0 + 1).min(h - 1);
                let fx = (sx - x0 as f32).clamp(0.0, 1.0);
                let fy = (sy - y0 as f32).clamp(0.0, 1.0);

                let v00 = buf[y0 * w + x0];
                let v10 = buf[y0 * w + x1];
                let v01 = buf[y1 * w + x0];
                let v11 = buf[y1 * w + x1];
                let v = (v00 * (1.0 - fx) + v10 * fx) * (1.0 - fy)
                    + (v01 * (1.0 - fx) + v11 * fx) * fy;
                out[oy * IMG_SIZE + ox] = v;
                if v > max_v {
                    max_v = v;
                }
            }
        }
    }

    if max_v > 1e-4 {
        for v in &mut out {
            *v = (*v / max_v).clamp(0.0, 1.0);
        }
    }
    out
}

/// A segmented character patch or space marker in a text line.
pub enum LineToken {
    Space,
    Glyph(Vec<f32>), // 32x32 normalized
}

/// Over-segment a single-line word image into candidate cut positions (for DP Viterbi decoding).
/// Returns `(ly0, ly1, typ_h, cuts)` where `cuts` are sorted x-coordinates `[0 <= c0 < c1 < ... <= w]`.
pub fn word_oversegment_cuts(img: &GrayImage) -> Option<(usize, usize, f32, Vec<usize>)> {
    let w = img.width;
    let h = img.height;
    if w < 4 || h < 4 {
        return None;
    }

    // Find vertical ink band [ly0, ly1)
    let mut row_ink = vec![0.0f32; h];
    for y in 0..h {
        let mut s = 0.0f32;
        for x in 0..w {
            let v = img.pixels[y * w + x];
            if v > 0.14 {
                s += v;
            }
        }
        row_ink[y] = s;
    }
    let max_r = row_ink.iter().copied().fold(0.0f32, f32::max);
    if max_r < 0.5 {
        return None;
    }
    let mut ly0 = 0usize;
    while ly0 < h && row_ink[ly0] <= max_r * 0.05 {
        ly0 += 1;
    }
    let mut ly1 = h;
    while ly1 > ly0 + 1 && row_ink[ly1 - 1] <= max_r * 0.05 {
        ly1 -= 1;
    }
    let lh = (ly1 - ly0).max(4);
    let typ_h = lh as f32;

    // Column ink profile within [ly0, ly1)
    let mut col_ink = vec![0.0f32; w];
    for x in 0..w {
        let mut s = 0.0f32;
        for y in ly0..ly1 {
            s += img.pixels[y * w + x];
        }
        col_ink[x] = s;
    }

    // Collect cut points: start/end of ink + all local valleys spaced >= max(2, lh/6)
    let min_step = (lh / 6).max(2);
    let mut x_start = 0usize;
    while x_start < w && col_ink[x_start] <= 0.25 {
        x_start += 1;
    }
    let mut x_end = w;
    while x_end > x_start + 1 && col_ink[x_end - 1] <= 0.25 {
        x_end -= 1;
    }
    if x_end <= x_start + 1 {
        return None;
    }

    let mut cuts = vec![x_start];
    let mut x = x_start + min_step;
    while x + min_step <= x_end {
        // Find local minimum in [x - min_step/2, x + min_step/2]
        let lo = x.saturating_sub(min_step / 2).max(cuts.last().copied().unwrap_or(0) + 2);
        let hi = (x + min_step / 2 + 1).min(x_end);
        if lo < hi {
            let mut best_x = lo;
            let mut best_v = col_ink[lo];
            for xx in (lo + 1)..hi {
                if col_ink[xx] < best_v {
                    best_v = col_ink[xx];
                    best_x = xx;
                }
            }
            if best_x >= cuts.last().copied().unwrap_or(0) + min_step {
                cuts.push(best_x);
                x = best_x + min_step;
                continue;
            }
        }
        x += min_step;
    }
    if *cuts.last().unwrap() + 2 < x_end {
        cuts.push(x_end);
    } else if cuts.len() >= 2 {
        *cuts.last_mut().unwrap() = x_end;
    } else {
        cuts.push(x_end);
    }

    Some((ly0, ly1, typ_h, cuts))
}

/// Crop `[x0..x1, ly0..ly1)` tightly vertically and normalize to 32x32.
pub fn crop_span_32x32(img: &GrayImage, x0: usize, x1: usize, ly0: usize, ly1: usize) -> Option<Vec<f32>> {
    let cw = x1.saturating_sub(x0);
    let ch = ly1.saturating_sub(ly0);
    if cw == 0 || ch == 0 {
        return None;
    }
    let mut crop = vec![0.0f32; cw * ch];
    let mut ink_sum = 0.0f32;
    for y in 0..ch {
        for x in 0..cw {
            let v = img.pixels[(ly0 + y) * img.width + (x0 + x)];
            crop[y * cw + x] = v;
            ink_sum += v;
        }
    }
    if ink_sum < 1.5 {
        return None;
    }
    Some(normalize_glyph_32x32(&crop, cw, ch))
}

/// Segment a grayscale image into lines of `LineToken`s using 8-connected component analysis.
pub fn segment_lines(img: &GrayImage) -> Vec<Vec<LineToken>> {
    let w = img.width;
    let h = img.height;
    if w == 0 || h == 0 {
        return Vec::new();
    }

    // 1. Horizontal projection to find text lines
    let mut row_ink = vec![0.0f32; h];
    for y in 0..h {
        let mut s = 0.0f32;
        for x in 0..w {
            let v = img.pixels[y * w + x];
            if v > 0.14 {
                s += v;
            }
        }
        row_ink[y] = s;
    }

    let mut lines_y: Vec<(usize, usize)> = Vec::new();
    let mut in_line = false;
    let mut start_y = 0usize;
    for y in 0..h {
        if row_ink[y] > 0.4 && !in_line {
            in_line = true;
            start_y = y;
        } else if row_ink[y] <= 0.4 && in_line {
            in_line = false;
            if y - start_y >= 4 {
                lines_y.push((start_y, y));
            }
        }
    }
    if in_line && h - start_y >= 4 {
        lines_y.push((start_y, h));
    }

    #[derive(Clone, Copy)]
    struct Comp {
        x0: usize,
        x1: usize, // inclusive
        y0: usize,
        y1: usize, // inclusive
        area: usize,
    }

    let mut result = Vec::new();
    for (ly0, ly1) in lines_y {
        let lh = ly1 - ly0;
        let mut visited = vec![false; lh * w];
        let mut comps: Vec<Comp> = Vec::new();
        let mut queue: Vec<(usize, usize)> = Vec::new();

        for y in 0..lh {
            for x in 0..w {
                if visited[y * w + x] || img.pixels[(ly0 + y) * w + x] <= 0.14 {
                    continue;
                }
                visited[y * w + x] = true;
                queue.clear();
                queue.push((y, x));
                let mut head = 0usize;
                let mut c = Comp {
                    x0: x,
                    x1: x,
                    y0: y,
                    y1: y,
                    area: 0,
                };
                while head < queue.len() {
                    let (cy, cx) = queue[head];
                    head += 1;
                    c.area += 1;
                    if cx < c.x0 { c.x0 = cx; }
                    if cx > c.x1 { c.x1 = cx; }
                    if cy < c.y0 { c.y0 = cy; }
                    if cy > c.y1 { c.y1 = cy; }

                    for dy in -1isize..=1 {
                        let ny = cy as isize + dy;
                        if ny < 0 || ny >= lh as isize { continue; }
                        let nyu = ny as usize;
                        for dx in -1isize..=1 {
                            if dy == 0 && dx == 0 { continue; }
                            let nx = cx as isize + dx;
                            if nx < 0 || nx >= w as isize { continue; }
                            let nxu = nx as usize;
                            if !visited[nyu * w + nxu] && img.pixels[(ly0 + nyu) * w + nxu] > 0.14 {
                                visited[nyu * w + nxu] = true;
                                queue.push((nyu, nxu));
                            }
                        }
                    }
                }
                let cw = c.x1 - c.x0 + 1;
                let ch = c.y1 - c.y0 + 1;
                // Filter tiny specks, full-image border frames, and thin crop-edge vertical bars
                let is_frame = cw > (w * 85 / 100) && ch > (lh * 85 / 100);
                let is_edge_bar = (c.y0 == 0 || c.y1 + 1 == lh) && ch <= 2 && cw > w / 2;
                let is_side_bar = (c.x0 <= 1 || c.x1 + 2 >= w) && cw <= 3 && ch > lh / 2;
                if c.area >= 4 && !is_frame && !is_edge_bar && !is_side_bar {
                    comps.push(c);
                }
            }
        }

        if comps.is_empty() {
            continue;
        }

        // Estimate typical character height (70th percentile of component heights)
        let mut heights: Vec<usize> = comps.iter().map(|c| c.y1 - c.y0 + 1).collect();
        heights.sort_unstable();
        let typ_h = heights[(heights.len() * 70 / 100).min(heights.len() - 1)].max(4) as f32;

        // Filter out tiny background texture specks (< 32% of typical char height in both dims)
        comps.retain(|c| {
            let cw = (c.x1 - c.x0 + 1) as f32;
            let ch = (c.y1 - c.y0 + 1) as f32;
            (ch >= typ_h * 0.32 || cw >= typ_h * 0.35) && (c.area as f32) >= (typ_h * 0.35).max(6.0)
        });
        if comps.is_empty() {
            continue;
        }

        // Find dominant vertical center band from tall components, drop outlier top/bottom clutter
        let mut centers_y: Vec<f32> = comps
            .iter()
            .filter(|c| (c.y1 - c.y0 + 1) as f32 >= typ_h * 0.5)
            .map(|c| 0.5 * (c.y0 + c.y1) as f32)
            .collect();
        if !centers_y.is_empty() {
            centers_y.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med_cy = centers_y[centers_y.len() / 2];
            comps.retain(|c| {
                let cy = 0.5 * (c.y0 + c.y1) as f32;
                (cy - med_cy).abs() <= typ_h * 0.65
            });
        }
        if comps.is_empty() {
            continue;
        }

        // Sort left-to-right and merge vertically stacked parts (e.g. dot of i/j)
        comps.sort_by_key(|c| (c.x0, c.y0));
        let mut merged: Vec<Comp> = Vec::new();
        for c in comps {
            if let Some(prev) = merged.last_mut() {
                let ov_x0 = prev.x0.max(c.x0);
                let ov_x1 = prev.x1.min(c.x1);
                if ov_x1 >= ov_x0 {
                    let ov = (ov_x1 - ov_x0 + 1) as f32;
                    let min_w = ((prev.x1 - prev.x0 + 1).min(c.x1 - c.x0 + 1)) as f32;
                    let comb_h = (prev.y1.max(c.y1) - prev.y0.min(c.y0) + 1) as f32;
                    if ov / min_w >= 0.40 && comb_h <= typ_h * 1.35 {
                        prev.x0 = prev.x0.min(c.x0);
                        prev.x1 = prev.x1.max(c.x1);
                        prev.y0 = prev.y0.min(c.y0);
                        prev.y1 = prev.y1.max(c.y1);
                        prev.area += c.area;
                        continue;
                    }
                }
            }
            merged.push(c);
        }

        // Split wide touching-letter components at their deepest vertical ink valley
        let mut final_boxes: Vec<(usize, usize, usize, usize)> = Vec::new();
        for c in merged {
            let mut stack = vec![(c.x0, c.x1 + 1)];
            while let Some((a, b)) = stack.pop() {
                let cw = b - a;
                if (cw as f32) > typ_h * 1.40 && cw >= 8 {
                    let margin = (cw / 5).max(2);
                    let mut best_x = a + cw / 2;
                    let mut best_v = f32::INFINITY;
                    for x in (a + margin)..(b - margin) {
                        let col_s: f32 = (c.y0..=c.y1)
                            .map(|y| img.pixels[(ly0 + y) * w + x])
                            .sum();
                        if col_s < best_v {
                            best_v = col_s;
                            best_x = x;
                        }
                    }
                    if best_x > a + 1 && b > best_x + 1 {
                        stack.push((best_x, b));
                        stack.push((a, best_x));
                        continue;
                    }
                }
                final_boxes.push((a, b, c.y0, c.y1 + 1));
            }
        }
        final_boxes.sort_by_key(|b| b.0);

        if final_boxes.is_empty() {
            continue;
        }
        let mut widths: Vec<usize> = final_boxes.iter().map(|b| b.1 - b.0).collect();
        widths.sort_unstable();
        let median_w = widths[widths.len() / 2] as f32;
        let space_thresh = (median_w * 0.50).max(typ_h * 0.25);

        let mut tokens = Vec::new();
        for (i, &(x0, x1, y0, y1)) in final_boxes.iter().enumerate() {
            if i > 0 && x0 > final_boxes[i - 1].1 {
                let gap = (x0 - final_boxes[i - 1].1) as f32;
                if gap > space_thresh {
                    tokens.push(LineToken::Space);
                }
            }
            let cw = x1 - x0;
            let ch = y1 - y0;
            let mut crop = vec![0.0f32; cw * ch];
            for y in 0..ch {
                for x in 0..cw {
                    crop[y * cw + x] = img.pixels[(ly0 + y0 + y) * w + (x0 + x)];
                }
            }
            tokens.push(LineToken::Glyph(normalize_glyph_32x32(&crop, cw, ch)));
        }
        result.push(tokens);
    }
    result
}
