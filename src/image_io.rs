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
    /// Load PGM natively or convert PNG/JPG/etc. via ImageMagick `convert`.
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let p = path.as_ref();
        let ext = p
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        let bytes = if ext == "pgm" {
            fs::read(p).map_err(|e| format!("Failed to read {}: {e}", p.display()))?
        } else {
            let out = Command::new("magick")
                .arg(p)
                .arg("-colorspace")
                .arg("Gray")
                .arg("-depth")
                .arg("8")
                .arg("pgm:-")
                .output()
                .map_err(|e| format!("Failed to run ImageMagick convert: {e}"))?;
            if !out.status.success() {
                return Err(format!(
                    "convert failed: {}",
                    String::from_utf8_lossy(&out.stderr)
                ));
            }
            out.stdout
        };

        Self::from_pgm_bytes(&bytes)
    }

    pub fn from_pgm_bytes(data: &[u8]) -> Result<Self, String> {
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

        let mut raw = vec![0.0f32; w * h];
        if magic == "P5" {
            // Skip single whitespace byte after maxval
            if idx < data.len() && data[idx].is_ascii_whitespace() {
                idx += 1;
            }
            if data.len() - idx < w * h {
                return Err("Truncated P5 pixel data".into());
            }
            for i in 0..(w * h) {
                raw[i] = data[idx + i] as f32 / maxval;
            }
        } else if magic == "P2" {
            for i in 0..(w * h) {
                let tok = next_token(&mut idx).ok_or("Truncated P2 pixel data")?;
                let v: f32 = tok.parse().map_err(|_| "Invalid P2 pixel")?;
                raw[i] = v / maxval;
            }
        } else {
            return Err(format!("Unsupported PGM magic: {magic}"));
        }

        // Determine polarity: compare inner 50% vs outer border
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

        // If background is brighter than foreground (or bg > 0.5 when uniform), invert so ink is bright
        if bg > inner + 0.02 || ( (bg - inner).abs() <= 0.02 && bg > 0.5 ) {
            for v in &mut raw {
                *v = 1.0 - *v;
            }
        }

        // Otsu's threshold on [0, 1] to suppress scene background clutter
        let mut hist = [0usize; 256];
        for &v in &raw {
            let b = (v * 255.0).clamp(0.0, 255.0) as usize;
            hist[b] += 1;
        }
        let total_px = raw.len() as f64;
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
        let otsu = (best_t as f32 / 255.0).clamp(0.15, 0.85);
        let denom = (1.0 - otsu).max(0.15);
        for v in &mut raw {
            *v = ((*v - otsu * 0.85).max(0.0) / denom).clamp(0.0, 1.0);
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

/// Segment a multi-line grayscale image into lines of `LineToken`s.
pub fn segment_lines(img: &GrayImage) -> Vec<Vec<LineToken>> {
    let w = img.width;
    let h = img.height;

    // 1. Horizontal projection to find text lines
    let mut row_ink = vec![0.0f32; h];
    for y in 0..h {
        let mut s = 0.0f32;
        for x in 0..w {
            if img.pixels[y * w + x] > 0.12 {
                s += img.pixels[y * w + x];
            }
        }
        row_ink[y] = s;
    }

    let mut lines_y: Vec<(usize, usize)> = Vec::new();
    let mut in_line = false;
    let mut start_y = 0usize;
    for y in 0..h {
        if row_ink[y] > 0.5 && !in_line {
            in_line = true;
            start_y = y;
        } else if row_ink[y] <= 0.5 && in_line {
            in_line = false;
            if y - start_y >= 4 {
                lines_y.push((start_y, y));
            }
        }
    }
    if in_line && h - start_y >= 4 {
        lines_y.push((start_y, h));
    }

    let mut result = Vec::new();
    for (ly0, ly1) in lines_y {
        let lh = ly1 - ly0;
        // 2. Vertical projection within line [ly0, ly1)
        let mut col_ink = vec![0.0f32; w];
        for x in 0..w {
            let mut s = 0.0f32;
            for y in ly0..ly1 {
                if img.pixels[y * w + x] > 0.12 {
                    s += img.pixels[y * w + x];
                }
            }
            col_ink[x] = s;
        }

        let mut spans: Vec<(usize, usize)> = Vec::new();
        let mut in_ch = false;
        let mut start_x = 0usize;
        let col_thresh = (lh as f32 * 0.04).max(0.25);
        for x in 0..w {
            if col_ink[x] > col_thresh && !in_ch {
                in_ch = true;
                start_x = x;
            } else if col_ink[x] <= col_thresh && in_ch {
                in_ch = false;
                if x - start_x >= 1 {
                    spans.push((start_x, x));
                }
            }
        }
        if in_ch && w - start_x >= 1 {
            spans.push((start_x, w));
        }

        // Recursively split overly wide merged spans (cw > 1.35 * lh) at their deepest vertical valley
        let mut split_spans: Vec<(usize, usize)> = Vec::new();
        let mut stack: Vec<(usize, usize)> = spans.into_iter().rev().collect();
        while let Some((a, b)) = stack.pop() {
            let cw = b - a;
            if cw as f32 > lh as f32 * 1.35 && cw >= 6 {
                let margin = (cw / 5).max(2);
                let mut best_x = a + cw / 2;
                let mut best_v = f32::INFINITY;
                for x in (a + margin)..(b - margin) {
                    if col_ink[x] < best_v {
                        best_v = col_ink[x];
                        best_x = x;
                    }
                }
                if best_x > a + 1 && b > best_x + 1 {
                    stack.push((best_x, b));
                    stack.push((a, best_x));
                    continue;
                }
            }
            split_spans.push((a, b));
        }
        // Filter out tiny border noise spans (e.g. < 5% of line height in total ink)
        let min_span_ink = (lh as f32 * 0.12).max(1.0);
        let spans: Vec<(usize, usize)> = split_spans
            .into_iter()
            .filter(|&(a, b)| {
                let ink: f32 = (a..b).map(|x| col_ink[x]).sum();
                ink >= min_span_ink
            })
            .collect();

        if spans.is_empty() {
            continue;
        }

        // Estimate space threshold from median character width & line height
        let mut widths: Vec<usize> = spans.iter().map(|&(a, b)| b - a).collect();
        widths.sort_unstable();
        let median_w = widths[widths.len() / 2] as f32;
        let space_thresh = (median_w * 0.45).max(lh as f32 * 0.22);

        let mut tokens = Vec::new();
        for (i, &(x0, x1)) in spans.iter().enumerate() {
            if i > 0 {
                let gap = (x0 - spans[i - 1].1) as f32;
                if gap > space_thresh {
                    tokens.push(LineToken::Space);
                }
            }
            let cw = x1 - x0;
            let mut crop = vec![0.0f32; cw * lh];
            for y in 0..lh {
                for x in 0..cw {
                    crop[y * cw + x] = img.pixels[(ly0 + y) * w + (x0 + x)];
                }
            }
            tokens.push(LineToken::Glyph(normalize_glyph_32x32(&crop, cw, lh)));
        }
        result.push(tokens);
    }
    result
}
