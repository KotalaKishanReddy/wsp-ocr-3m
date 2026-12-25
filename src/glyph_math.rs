use crate::IMG_SIZE;
use std::f32::consts::PI;

#[derive(Clone, Debug)]
pub enum Prim {
    Seg(f32, f32, f32, f32),
    Arc(f32, f32, f32, f32, f32, f32), // cx, cy, rx, ry, start_deg, end_deg
    Dot(f32, f32, f32),                // cx, cy, radius_scale
    Quad(f32, f32, f32, f32, f32, f32), // x0, y0, cx, cy, x1, y1
}

/// Compute minimum Euclidean distance from point (px, py) to segment (x0, y0)-(x1, y1).
#[inline]
fn dist_seg(px: f32, py: f32, x0: f32, y0: f32, x1: f32, y1: f32) -> f32 {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let len2 = dx * dx + dy * dy;
    if len2 < 1e-8 {
        return ((px - x0).powi(2) + (py - y0).powi(2)).sqrt();
    }
    let t = (((px - x0) * dx + (py - y0) * dy) / len2).clamp(0.0, 1.0);
    let proj_x = x0 + t * dx;
    let proj_y = y0 + t * dy;
    ((px - proj_x).powi(2) + (py - proj_y).powi(2)).sqrt()
}

/// Rasterize a list of geometric primitives onto a 32x32 grayscale canvas [0.0, 1.0]
/// using exact signed-distance anti-aliasing, then aspect-preserve normalize into 26x26 centered in 32x32.
pub fn rasterize_prims(prims: &[Prim], stroke_px: f32, italic_shear: f32) -> Vec<f32> {
    rasterize_prims_xf(prims, stroke_px, italic_shear, 0.0, 1.0)
}

/// Rasterize with optional rotation (degrees) and horizontal aspect scaling (`scale_x`).
pub fn rasterize_prims_xf(
    prims: &[Prim],
    stroke_px: f32,
    italic_shear: f32,
    rot_deg: f32,
    scale_x: f32,
) -> Vec<f32> {
    if prims.is_empty() {
        return vec![0.0; IMG_SIZE * IMG_SIZE];
    }

    // Expand arcs and quadratic Beziers into polyline segments in [0, 1] x [0, 1]
    let mut segs: Vec<(f32, f32, f32, f32)> = Vec::new();
    let mut dots: Vec<(f32, f32, f32)> = Vec::new();

    for p in prims {
        match *p {
            Prim::Seg(x0, y0, x1, y1) => segs.push((x0, y0, x1, y1)),
            Prim::Dot(cx, cy, r) => dots.push((cx, cy, r)),
            Prim::Arc(cx, cy, rx, ry, a0, a1) => {
                let steps = 24;
                let rad0 = a0 * PI / 180.0;
                let rad1 = a1 * PI / 180.0;
                for i in 0..steps {
                    let t0 = rad0 + (rad1 - rad0) * (i as f32 / steps as f32);
                    let t1 = rad0 + (rad1 - rad0) * ((i + 1) as f32 / steps as f32);
                    segs.push((
                        cx + rx * t0.cos(),
                        cy + ry * t0.sin(),
                        cx + rx * t1.cos(),
                        cy + ry * t1.sin(),
                    ));
                }
            }
            Prim::Quad(x0, y0, cx, cy, x1, y1) => {
                let steps = 16;
                for i in 0..steps {
                    let t0 = i as f32 / steps as f32;
                    let t1 = (i + 1) as f32 / steps as f32;
                    let u0 = 1.0 - t0;
                    let u1 = 1.0 - t1;
                    let px0 = u0 * u0 * x0 + 2.0 * u0 * t0 * cx + t0 * t0 * x1;
                    let py0 = u0 * u0 * y0 + 2.0 * u0 * t0 * cy + t0 * t0 * y1;
                    let px1 = u1 * u1 * x0 + 2.0 * u1 * t1 * cx + t1 * t1 * x1;
                    let py1 = u1 * u1 * y0 + 2.0 * u1 * t1 * cy + t1 * t1 * y1;
                    segs.push((px0, py0, px1, py1));
                }
            }
        }
    }

    // Apply optional italic shear, horizontal scale, and 2D rotation around (0.5, 0.5)
    let rad = rot_deg * PI / 180.0;
    let cr = rad.cos();
    let sr = rad.sin();
    let xf = |x: f32, y: f32| -> (f32, f32) {
        let mut sx = 0.5 + (x - 0.5) * scale_x + italic_shear * (0.5 - y);
        let mut sy = y;
        if rot_deg.abs() > 1e-4 {
            let dx = sx - 0.5;
            let dy = sy - 0.5;
            sx = 0.5 + dx * cr - dy * sr;
            sy = 0.5 + dx * sr + dy * cr;
        }
        (sx, sy)
    };
    if italic_shear.abs() > 1e-5 || rot_deg.abs() > 1e-4 || (scale_x - 1.0).abs() > 1e-4 {
        for s in &mut segs {
            let (x0, y0) = xf(s.0, s.1);
            let (x1, y1) = xf(s.2, s.3);
            *s = (x0, y0, x1, y1);
        }
        for d in &mut dots {
            let (cx, cy) = xf(d.0, d.1);
            d.0 = cx;
            d.1 = cy;
        }
    }

    // Render onto a 48x48 hi-res canvas first, then bounding-box normalize to 32x32
    // so it matches the exact preprocessing pipeline used at inference time.
    let hi = 48usize;
    let mut hi_buf = vec![0.0f32; hi * hi];
    let margin = 8.0f32;
    let span = (hi as f32) - 2.0 * margin;
    let half_w = stroke_px * 0.75; // scaled for 48x48

    for y in 0..hi {
        for x in 0..hi {
            let px = (x as f32 + 0.5 - margin) / span;
            let py = (y as f32 + 0.5 - margin) / span;
            let mut min_d = 1e9f32;

            for &(x0, y0, x1, y1) in &segs {
                let d = dist_seg(px, py, x0, y0, x1, y1) * span;
                if d < min_d {
                    min_d = d;
                }
            }
            for &(cx, cy, r_scale) in &dots {
                let d = (((px - cx).powi(2) + (py - cy).powi(2)).sqrt() * span) - r_scale * half_w;
                let d_eff = (d + half_w).max(0.0);
                if d_eff < min_d {
                    min_d = d_eff;
                }
            }

            // Smooth anti-aliased SDF coverage
            let cov = (half_w + 0.65 - min_d).clamp(0.0, 1.0);
            hi_buf[y * hi + x] = cov;
        }
    }

    crate::image_io::normalize_glyph_32x32(&hi_buf, hi, hi)
}

/// Returns 1 or more analytical geometric primitive definitions for ASCII char `ch`.
/// Multiple variants capture typographic diversity (sans vs serif, open/closed 4, etc.).
pub fn glyph_variants(ch: char) -> Vec<Vec<Prim>> {
    match ch {
        ' ' => vec![vec![]],
        '!' => vec![vec![Prim::Seg(0.5, 0.08, 0.5, 0.68), Prim::Dot(0.5, 0.88, 1.4)]],
        '"' => vec![vec![
            Prim::Seg(0.35, 0.10, 0.35, 0.34),
            Prim::Seg(0.65, 0.10, 0.65, 0.34),
        ]],
        '#' => vec![vec![
            Prim::Seg(0.36, 0.12, 0.28, 0.88),
            Prim::Seg(0.68, 0.12, 0.60, 0.88),
            Prim::Seg(0.14, 0.36, 0.84, 0.36),
            Prim::Seg(0.10, 0.64, 0.80, 0.64),
        ]],
        '$' => vec![vec![
            Prim::Arc(0.5, 0.33, 0.24, 0.18, 175.0, 345.0),
            Prim::Arc(0.5, 0.33, 0.24, 0.18, 90.0, 175.0),
            Prim::Arc(0.5, 0.67, 0.24, 0.18, -90.0, 165.0),
            Prim::Seg(0.5, 0.05, 0.5, 0.95),
        ]],
        '%' => vec![vec![
            Prim::Seg(0.80, 0.12, 0.20, 0.88),
            Prim::Arc(0.28, 0.24, 0.14, 0.14, 0.0, 360.0),
            Prim::Arc(0.72, 0.76, 0.14, 0.14, 0.0, 360.0),
        ]],
        '&' => vec![vec![
            Prim::Arc(0.46, 0.25, 0.16, 0.15, 0.0, 360.0),
            Prim::Arc(0.44, 0.68, 0.24, 0.20, 45.0, 315.0),
            Prim::Seg(0.34, 0.38, 0.78, 0.86),
        ]],
        '\'' => vec![vec![Prim::Seg(0.5, 0.10, 0.46, 0.34)]],
        '(' => vec![vec![Prim::Quad(0.65, 0.08, 0.25, 0.50, 0.65, 0.92)]],
        ')' => vec![vec![Prim::Quad(0.35, 0.08, 0.75, 0.50, 0.35, 0.92)]],
        '*' => vec![vec![
            Prim::Seg(0.50, 0.16, 0.50, 0.60),
            Prim::Seg(0.28, 0.27, 0.72, 0.49),
            Prim::Seg(0.72, 0.27, 0.28, 0.49),
        ]],
        '+' => vec![vec![
            Prim::Seg(0.50, 0.22, 0.50, 0.78),
            Prim::Seg(0.20, 0.50, 0.80, 0.50),
        ]],
        ',' => vec![vec![
            Prim::Dot(0.52, 0.72, 1.3),
            Prim::Quad(0.54, 0.72, 0.56, 0.86, 0.42, 0.95),
        ]],
        '-' => vec![vec![Prim::Seg(0.20, 0.50, 0.80, 0.50)]],
        '.' => vec![vec![Prim::Dot(0.50, 0.82, 1.5)]],
        '/' => vec![vec![Prim::Seg(0.75, 0.08, 0.25, 0.92)]],
        '0' => vec![
            vec![Prim::Arc(0.50, 0.50, 0.27, 0.40, 0.0, 360.0)],
            vec![
                Prim::Arc(0.50, 0.50, 0.27, 0.40, 0.0, 360.0),
                Prim::Seg(0.68, 0.22, 0.32, 0.78),
            ],
        ],
        '1' => vec![
            vec![
                Prim::Seg(0.54, 0.10, 0.54, 0.90),
                Prim::Seg(0.32, 0.24, 0.54, 0.10),
                Prim::Seg(0.30, 0.90, 0.76, 0.90),
            ],
            vec![
                Prim::Seg(0.52, 0.10, 0.52, 0.90),
                Prim::Seg(0.32, 0.22, 0.52, 0.10),
            ],
            vec![Prim::Seg(0.50, 0.10, 0.50, 0.90)],
        ],
        '2' => vec![
            vec![
                Prim::Arc(0.50, 0.30, 0.24, 0.20, 175.0, 375.0),
                Prim::Seg(0.73, 0.34, 0.24, 0.90),
                Prim::Seg(0.24, 0.90, 0.78, 0.90),
            ],
            vec![
                Prim::Arc(0.48, 0.30, 0.24, 0.20, 180.0, 385.0),
                Prim::Quad(0.71, 0.36, 0.55, 0.65, 0.22, 0.88),
                Prim::Seg(0.22, 0.88, 0.80, 0.88),
            ],
        ],
        '3' => vec![
            vec![
                Prim::Arc(0.48, 0.30, 0.24, 0.20, -145.0, 90.0),
                Prim::Arc(0.48, 0.70, 0.26, 0.20, -90.0, 150.0),
            ],
            vec![
                Prim::Seg(0.24, 0.12, 0.74, 0.12),
                Prim::Seg(0.74, 0.12, 0.46, 0.46),
                Prim::Arc(0.48, 0.68, 0.26, 0.22, -90.0, 155.0),
            ],
        ],
        '4' => vec![
            vec![
                Prim::Seg(0.64, 0.10, 0.20, 0.66),
                Prim::Seg(0.20, 0.66, 0.80, 0.66),
                Prim::Seg(0.64, 0.10, 0.64, 0.90),
            ],
            vec![
                Prim::Seg(0.24, 0.10, 0.24, 0.58),
                Prim::Seg(0.24, 0.58, 0.78, 0.58),
                Prim::Seg(0.68, 0.10, 0.68, 0.90),
            ],
        ],
        '5' => vec![
            vec![
                Prim::Seg(0.72, 0.10, 0.28, 0.10),
                Prim::Seg(0.28, 0.10, 0.26, 0.46),
                Prim::Arc(0.50, 0.66, 0.25, 0.24, -120.0, 155.0),
            ],
            vec![
                Prim::Seg(0.74, 0.12, 0.30, 0.14),
                Prim::Seg(0.30, 0.14, 0.26, 0.48),
                Prim::Arc(0.48, 0.68, 0.25, 0.22, -100.0, 160.0),
            ],
        ],
        '6' => vec![vec![
            Prim::Arc(0.54, 0.48, 0.28, 0.38, 120.0, 315.0),
            Prim::Arc(0.50, 0.68, 0.24, 0.22, 0.0, 360.0),
        ]],
        '7' => vec![
            vec![
                Prim::Seg(0.22, 0.10, 0.78, 0.10),
                Prim::Seg(0.78, 0.10, 0.38, 0.90),
            ],
            vec![
                Prim::Seg(0.22, 0.12, 0.78, 0.12),
                Prim::Quad(0.78, 0.12, 0.55, 0.50, 0.42, 0.90),
            ],
        ],
        '8' => vec![vec![
            Prim::Arc(0.50, 0.30, 0.22, 0.20, 0.0, 360.0),
            Prim::Arc(0.50, 0.70, 0.25, 0.20, 0.0, 360.0),
        ]],
        '9' => vec![
            vec![
                Prim::Arc(0.50, 0.32, 0.24, 0.22, 0.0, 360.0),
                Prim::Arc(0.46, 0.52, 0.28, 0.38, -60.0, 135.0),
            ],
            vec![
                Prim::Arc(0.48, 0.32, 0.24, 0.22, 0.0, 360.0),
                Prim::Seg(0.72, 0.32, 0.56, 0.90),
            ],
        ],
        ':' => vec![vec![Prim::Dot(0.50, 0.36, 1.4), Prim::Dot(0.50, 0.80, 1.4)]],
        ';' => vec![vec![
            Prim::Dot(0.50, 0.36, 1.4),
            Prim::Dot(0.50, 0.76, 1.3),
            Prim::Quad(0.52, 0.76, 0.54, 0.88, 0.42, 0.95),
        ]],
        '<' => vec![vec![
            Prim::Seg(0.76, 0.24, 0.24, 0.50),
            Prim::Seg(0.24, 0.50, 0.76, 0.76),
        ]],
        '=' => vec![vec![
            Prim::Seg(0.20, 0.38, 0.80, 0.38),
            Prim::Seg(0.20, 0.62, 0.80, 0.62),
        ]],
        '>' => vec![vec![
            Prim::Seg(0.24, 0.24, 0.76, 0.50),
            Prim::Seg(0.76, 0.50, 0.24, 0.76),
        ]],
        '?' => vec![vec![
            Prim::Arc(0.50, 0.28, 0.24, 0.18, 175.0, 385.0),
            Prim::Quad(0.72, 0.34, 0.52, 0.50, 0.50, 0.66),
            Prim::Dot(0.50, 0.86, 1.4),
        ]],
        '@' => vec![vec![
            Prim::Arc(0.50, 0.52, 0.18, 0.18, 0.0, 360.0),
            Prim::Seg(0.68, 0.34, 0.68, 0.66),
            Prim::Arc(0.50, 0.50, 0.38, 0.38, 50.0, 360.0),
        ]],
        'A' => vec![vec![
            Prim::Seg(0.50, 0.10, 0.18, 0.90),
            Prim::Seg(0.50, 0.10, 0.82, 0.90),
            Prim::Seg(0.29, 0.62, 0.71, 0.62),
        ]],
        'B' => vec![vec![
            Prim::Seg(0.24, 0.10, 0.24, 0.90),
            Prim::Seg(0.24, 0.10, 0.54, 0.10),
            Prim::Arc(0.54, 0.30, 0.22, 0.20, -90.0, 90.0),
            Prim::Seg(0.24, 0.50, 0.56, 0.50),
            Prim::Arc(0.56, 0.70, 0.24, 0.20, -90.0, 90.0),
            Prim::Seg(0.24, 0.90, 0.56, 0.90),
        ]],
        'C' => vec![vec![Prim::Arc(0.54, 0.50, 0.30, 0.40, 40.0, 320.0)]],
        'D' => vec![vec![
            Prim::Seg(0.24, 0.10, 0.24, 0.90),
            Prim::Seg(0.24, 0.10, 0.48, 0.10),
            Prim::Arc(0.48, 0.50, 0.32, 0.40, -90.0, 90.0),
            Prim::Seg(0.24, 0.90, 0.48, 0.90),
        ]],
        'E' => vec![vec![
            Prim::Seg(0.26, 0.10, 0.26, 0.90),
            Prim::Seg(0.26, 0.10, 0.78, 0.10),
            Prim::Seg(0.26, 0.48, 0.70, 0.48),
            Prim::Seg(0.26, 0.90, 0.78, 0.90),
        ]],
        'F' => vec![vec![
            Prim::Seg(0.26, 0.10, 0.26, 0.90),
            Prim::Seg(0.26, 0.10, 0.78, 0.10),
            Prim::Seg(0.26, 0.50, 0.70, 0.50),
        ]],
        'G' => vec![vec![
            Prim::Arc(0.54, 0.50, 0.30, 0.40, 35.0, 325.0),
            Prim::Seg(0.84, 0.52, 0.84, 0.82),
            Prim::Seg(0.56, 0.52, 0.84, 0.52),
        ]],
        'H' => vec![vec![
            Prim::Seg(0.22, 0.10, 0.22, 0.90),
            Prim::Seg(0.78, 0.10, 0.78, 0.90),
            Prim::Seg(0.22, 0.50, 0.78, 0.50),
        ]],
        'I' => vec![
            vec![
                Prim::Seg(0.50, 0.10, 0.50, 0.90),
                Prim::Seg(0.30, 0.10, 0.70, 0.10),
                Prim::Seg(0.30, 0.90, 0.70, 0.90),
            ],
            vec![Prim::Seg(0.50, 0.10, 0.50, 0.90)],
        ],
        'J' => vec![vec![
            Prim::Seg(0.68, 0.10, 0.68, 0.68),
            Prim::Arc(0.46, 0.68, 0.22, 0.22, 0.0, 165.0),
        ]],
        'K' => vec![vec![
            Prim::Seg(0.24, 0.10, 0.24, 0.90),
            Prim::Seg(0.78, 0.10, 0.24, 0.54),
            Prim::Seg(0.42, 0.40, 0.80, 0.90),
        ]],
        'L' => vec![vec![
            Prim::Seg(0.26, 0.10, 0.26, 0.90),
            Prim::Seg(0.26, 0.90, 0.78, 0.90),
        ]],
        'M' => vec![vec![
            Prim::Seg(0.16, 0.90, 0.16, 0.10),
            Prim::Seg(0.16, 0.10, 0.50, 0.68),
            Prim::Seg(0.50, 0.68, 0.84, 0.10),
            Prim::Seg(0.84, 0.10, 0.84, 0.90),
        ]],
        'N' => vec![vec![
            Prim::Seg(0.22, 0.90, 0.22, 0.10),
            Prim::Seg(0.22, 0.10, 0.78, 0.90),
            Prim::Seg(0.78, 0.90, 0.78, 0.10),
        ]],
        'O' => vec![vec![Prim::Arc(0.50, 0.50, 0.32, 0.40, 0.0, 360.0)]],
        'P' => vec![vec![
            Prim::Seg(0.24, 0.10, 0.24, 0.90),
            Prim::Seg(0.24, 0.10, 0.54, 0.10),
            Prim::Arc(0.54, 0.31, 0.24, 0.21, -90.0, 90.0),
            Prim::Seg(0.24, 0.52, 0.54, 0.52),
        ]],
        'Q' => vec![vec![
            Prim::Arc(0.50, 0.46, 0.31, 0.36, 0.0, 360.0),
            Prim::Seg(0.56, 0.68, 0.82, 0.92),
        ]],
        'R' => vec![vec![
            Prim::Seg(0.24, 0.10, 0.24, 0.90),
            Prim::Seg(0.24, 0.10, 0.54, 0.10),
            Prim::Arc(0.54, 0.30, 0.23, 0.20, -90.0, 90.0),
            Prim::Seg(0.24, 0.50, 0.54, 0.50),
            Prim::Seg(0.52, 0.50, 0.80, 0.90),
        ]],
        'S' => vec![vec![
            Prim::Arc(0.50, 0.30, 0.24, 0.20, 175.0, 345.0),
            Prim::Arc(0.50, 0.30, 0.24, 0.20, 90.0, 175.0),
            Prim::Arc(0.50, 0.70, 0.26, 0.20, -90.0, 165.0),
        ]],
        'T' => vec![vec![
            Prim::Seg(0.16, 0.10, 0.84, 0.10),
            Prim::Seg(0.50, 0.10, 0.50, 0.90),
        ]],
        'U' => vec![vec![
            Prim::Seg(0.22, 0.10, 0.22, 0.62),
            Prim::Arc(0.50, 0.62, 0.28, 0.28, 0.0, 180.0),
            Prim::Seg(0.78, 0.62, 0.78, 0.10),
        ]],
        'V' => vec![vec![
            Prim::Seg(0.18, 0.10, 0.50, 0.90),
            Prim::Seg(0.82, 0.10, 0.50, 0.90),
        ]],
        'W' => vec![vec![
            Prim::Seg(0.12, 0.10, 0.30, 0.90),
            Prim::Seg(0.30, 0.90, 0.50, 0.32),
            Prim::Seg(0.50, 0.32, 0.70, 0.90),
            Prim::Seg(0.70, 0.90, 0.88, 0.10),
        ]],
        'X' => vec![vec![
            Prim::Seg(0.20, 0.10, 0.80, 0.90),
            Prim::Seg(0.80, 0.10, 0.20, 0.90),
        ]],
        'Y' => vec![vec![
            Prim::Seg(0.18, 0.10, 0.50, 0.52),
            Prim::Seg(0.82, 0.10, 0.50, 0.52),
            Prim::Seg(0.50, 0.52, 0.50, 0.90),
        ]],
        'Z' => vec![vec![
            Prim::Seg(0.20, 0.10, 0.80, 0.10),
            Prim::Seg(0.80, 0.10, 0.20, 0.90),
            Prim::Seg(0.20, 0.90, 0.80, 0.90),
        ]],
        '[' => vec![vec![
            Prim::Seg(0.62, 0.08, 0.38, 0.08),
            Prim::Seg(0.38, 0.08, 0.38, 0.92),
            Prim::Seg(0.38, 0.92, 0.62, 0.92),
        ]],
        '\\' => vec![vec![Prim::Seg(0.25, 0.08, 0.75, 0.92)]],
        ']' => vec![vec![
            Prim::Seg(0.38, 0.08, 0.62, 0.08),
            Prim::Seg(0.62, 0.08, 0.62, 0.92),
            Prim::Seg(0.62, 0.92, 0.38, 0.92),
        ]],
        '^' => vec![vec![
            Prim::Seg(0.22, 0.45, 0.50, 0.14),
            Prim::Seg(0.50, 0.14, 0.78, 0.45),
        ]],
        '_' => vec![vec![Prim::Seg(0.12, 0.88, 0.88, 0.88)]],
        '`' => vec![vec![Prim::Seg(0.40, 0.12, 0.60, 0.32)]],
        'a' => vec![
            // Double-story 'a' (most common in printed/sans/serif)
            vec![
                Prim::Arc(0.50, 0.38, 0.22, 0.16, 195.0, 360.0),
                Prim::Seg(0.72, 0.38, 0.72, 0.88),
                Prim::Arc(0.48, 0.70, 0.24, 0.18, 0.0, 360.0),
            ],
            // Single-story 'a'
            vec![
                Prim::Arc(0.46, 0.60, 0.24, 0.26, 0.0, 360.0),
                Prim::Seg(0.70, 0.34, 0.70, 0.86),
            ],
        ],
        'b' => vec![vec![
            Prim::Seg(0.26, 0.10, 0.26, 0.90),
            Prim::Arc(0.52, 0.66, 0.26, 0.24, 0.0, 360.0),
        ]],
        'c' => vec![vec![Prim::Arc(0.54, 0.58, 0.28, 0.28, 40.0, 320.0)]],
        'd' => vec![vec![
            Prim::Seg(0.74, 0.10, 0.74, 0.90),
            Prim::Arc(0.48, 0.66, 0.26, 0.24, 0.0, 360.0),
        ]],
        'e' => vec![vec![
            Prim::Arc(0.50, 0.58, 0.28, 0.28, 35.0, 355.0),
            Prim::Seg(0.22, 0.56, 0.78, 0.56),
        ]],
        'f' => vec![vec![
            Prim::Arc(0.62, 0.22, 0.16, 0.12, 180.0, 340.0),
            Prim::Seg(0.46, 0.22, 0.46, 0.90),
            Prim::Seg(0.26, 0.42, 0.70, 0.42),
        ]],
        'g' => vec![
            // Single-story 'g' (common in sans-serif)
            vec![
                Prim::Arc(0.48, 0.42, 0.24, 0.22, 0.0, 360.0),
                Prim::Seg(0.72, 0.20, 0.72, 0.76),
                Prim::Arc(0.48, 0.76, 0.24, 0.16, 0.0, 165.0),
            ],
            // Double-story 'g' (serif)
            vec![
                Prim::Arc(0.48, 0.34, 0.22, 0.18, 0.0, 360.0),
                Prim::Arc(0.48, 0.74, 0.26, 0.16, 0.0, 360.0),
                Prim::Seg(0.70, 0.18, 0.78, 0.18),
            ],
        ],
        'h' => vec![vec![
            Prim::Seg(0.26, 0.10, 0.26, 0.90),
            Prim::Arc(0.50, 0.56, 0.24, 0.18, 180.0, 360.0),
            Prim::Seg(0.74, 0.56, 0.74, 0.90),
        ]],
        'i' => vec![vec![
            Prim::Dot(0.50, 0.18, 1.4),
            Prim::Seg(0.50, 0.36, 0.50, 0.88),
        ]],
        'j' => vec![vec![
            Prim::Dot(0.60, 0.18, 1.4),
            Prim::Seg(0.60, 0.36, 0.60, 0.76),
            Prim::Arc(0.42, 0.76, 0.18, 0.14, 0.0, 160.0),
        ]],
        'k' => vec![vec![
            Prim::Seg(0.26, 0.10, 0.26, 0.90),
            Prim::Seg(0.74, 0.38, 0.26, 0.66),
            Prim::Seg(0.42, 0.56, 0.76, 0.90),
        ]],
        'l' => vec![
            vec![Prim::Seg(0.50, 0.10, 0.50, 0.90)],
            vec![
                Prim::Seg(0.50, 0.10, 0.50, 0.88),
                Prim::Seg(0.36, 0.12, 0.50, 0.12),
                Prim::Seg(0.36, 0.88, 0.66, 0.88),
            ],
        ],
        'm' => vec![vec![
            Prim::Seg(0.14, 0.34, 0.14, 0.88),
            Prim::Arc(0.32, 0.50, 0.18, 0.16, 180.0, 360.0),
            Prim::Seg(0.50, 0.50, 0.50, 0.88),
            Prim::Arc(0.68, 0.50, 0.18, 0.16, 180.0, 360.0),
            Prim::Seg(0.86, 0.50, 0.86, 0.88),
        ]],
        'n' => vec![vec![
            Prim::Seg(0.26, 0.34, 0.26, 0.88),
            Prim::Arc(0.50, 0.52, 0.24, 0.18, 180.0, 360.0),
            Prim::Seg(0.74, 0.52, 0.74, 0.88),
        ]],
        'o' => vec![vec![Prim::Arc(0.50, 0.60, 0.28, 0.28, 0.0, 360.0)]],
        'p' => vec![vec![
            Prim::Seg(0.26, 0.20, 0.26, 0.94),
            Prim::Arc(0.52, 0.44, 0.26, 0.24, 0.0, 360.0),
        ]],
        'q' => vec![vec![
            Prim::Seg(0.74, 0.20, 0.74, 0.94),
            Prim::Arc(0.48, 0.44, 0.26, 0.24, 0.0, 360.0),
        ]],
        'r' => vec![vec![
            Prim::Seg(0.30, 0.34, 0.30, 0.88),
            Prim::Arc(0.54, 0.50, 0.24, 0.16, 180.0, 340.0),
        ]],
        's' => vec![vec![
            Prim::Arc(0.50, 0.44, 0.22, 0.14, 175.0, 345.0),
            Prim::Arc(0.50, 0.44, 0.22, 0.14, 90.0, 175.0),
            Prim::Arc(0.50, 0.74, 0.24, 0.14, -90.0, 165.0),
        ]],
        't' => vec![vec![
            Prim::Seg(0.46, 0.14, 0.46, 0.78),
            Prim::Arc(0.60, 0.78, 0.14, 0.12, 30.0, 180.0),
            Prim::Seg(0.26, 0.38, 0.70, 0.38),
        ]],
        'u' => vec![vec![
            Prim::Seg(0.26, 0.34, 0.26, 0.68),
            Prim::Arc(0.50, 0.68, 0.24, 0.20, 0.0, 180.0),
            Prim::Seg(0.74, 0.34, 0.74, 0.88),
        ]],
        'v' => vec![vec![
            Prim::Seg(0.22, 0.34, 0.50, 0.88),
            Prim::Seg(0.78, 0.34, 0.50, 0.88),
        ]],
        'w' => vec![vec![
            Prim::Seg(0.14, 0.34, 0.32, 0.88),
            Prim::Seg(0.32, 0.88, 0.50, 0.44),
            Prim::Seg(0.50, 0.44, 0.68, 0.88),
            Prim::Seg(0.68, 0.88, 0.86, 0.34),
        ]],
        'x' => vec![vec![
            Prim::Seg(0.22, 0.34, 0.78, 0.88),
            Prim::Seg(0.78, 0.34, 0.22, 0.88),
        ]],
        'y' => vec![vec![
            Prim::Seg(0.22, 0.26, 0.50, 0.68),
            Prim::Seg(0.78, 0.26, 0.36, 0.94),
        ]],
        'z' => vec![vec![
            Prim::Seg(0.22, 0.34, 0.78, 0.34),
            Prim::Seg(0.78, 0.34, 0.22, 0.88),
            Prim::Seg(0.22, 0.88, 0.78, 0.88),
        ]],
        '{' => vec![vec![
            Prim::Quad(0.66, 0.08, 0.46, 0.10, 0.48, 0.38),
            Prim::Quad(0.48, 0.38, 0.48, 0.48, 0.32, 0.50),
            Prim::Quad(0.32, 0.50, 0.48, 0.52, 0.48, 0.62),
            Prim::Quad(0.48, 0.62, 0.46, 0.90, 0.66, 0.92),
        ]],
        '|' => vec![vec![Prim::Seg(0.50, 0.06, 0.50, 0.94)]],
        '}' => vec![vec![
            Prim::Quad(0.34, 0.08, 0.54, 0.10, 0.52, 0.38),
            Prim::Quad(0.52, 0.38, 0.52, 0.48, 0.68, 0.50),
            Prim::Quad(0.68, 0.50, 0.52, 0.52, 0.52, 0.62),
            Prim::Quad(0.52, 0.62, 0.54, 0.90, 0.34, 0.92),
        ]],
        '~' => vec![vec![
            Prim::Quad(0.16, 0.54, 0.34, 0.36, 0.50, 0.50),
            Prim::Quad(0.50, 0.50, 0.66, 0.64, 0.84, 0.46),
        ]],
        _ => vec![vec![]],
    }
}
