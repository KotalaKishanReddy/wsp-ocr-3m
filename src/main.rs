use ocr_weightspace::ctc_net::CtcNet;
use ocr_weightspace::image_io::{normalize_glyph_32x32, segment_lines, GrayImage, LineToken};
use ocr_weightspace::model::OcrNet;
use ocr_weightspace::res_ctc_net::ResCtcNet;
use ocr_weightspace::trn_ctc_net::TrnCtcNet;
use ocr_weightspace::weightspace::{build_weightspace_ocr_net, write_manifest};
use std::env;
use std::fs;
use std::path::Path;
use std::process::Command;

const DEFAULT_RES_WEIGHTS: &str = "ocr_rescrnn_4m.wsp";
const DEFAULT_WEIGHTS: &str = "ocr_wsp_3m.wsp";
const DEFAULT_MANIFEST: &str = "experiments/ocr_wsp_3m.manifest.txt";

fn read_magic(path: &str) -> std::io::Result<[u8; 8]> {
    use std::io::Read;
    let mut f = fs::File::open(path)?;
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic)?;
    Ok(magic)
}

fn image_to_32x160(img: &GrayImage, single_char: bool) -> Vec<f32> {
    if single_char {
        let norm32 = normalize_glyph_32x32(&img.pixels, img.width, img.height);
        let mut canvas = vec![1.0f32; 32 * 160];
        for y in 0..32 {
            for x in 0..32 {
                let v = 1.0 - norm32[y * 32 + x];
                canvas[y * 160 + (64 + x)] = (v - 0.5) * 2.0;
            }
        }
        return canvas;
    }
    let mut out = vec![0.0f32; 32 * 160];
    for oy in 0..32 {
        let sy = (oy as f32 + 0.5) * (img.height as f32 / 32.0) - 0.5;
        let iy0 = (sy.floor() as isize).clamp(0, img.height as isize - 1) as usize;
        let iy1 = (iy0 + 1).min(img.height - 1);
        let fy = (sy - sy.floor()).clamp(0.0, 1.0);
        for ox in 0..160 {
            let sx = (ox as f32 + 0.5) * (img.width as f32 / 160.0) - 0.5;
            let ix0 = (sx.floor() as isize).clamp(0, img.width as isize - 1) as usize;
            let ix1 = (ix0 + 1).min(img.width - 1);
            let fx = (sx - sx.floor()).clamp(0.0, 1.0);
            let v00 = img.pixels[iy0 * img.width + ix0];
            let v01 = img.pixels[iy0 * img.width + ix1];
            let v10 = img.pixels[iy1 * img.width + ix0];
            let v11 = img.pixels[iy1 * img.width + ix1];
            let v = (1.0 - fy) * ((1.0 - fx) * v00 + fx * v01) + fy * ((1.0 - fx) * v10 + fx * v11);
            // GrayImage::load stores ink=1.0, paper=0.0 -> invert to raw grayscale and scale to [-1, 1]
            let raw = 1.0 - v;
            out[oy * 160 + ox] = (raw - 0.5) * 2.0;
        }
    }
    out
}

fn discover_fonts() -> Vec<String> {
    let preferred = [
        "/usr/share/fonts/TTF/FiraSans-SemiBoldItalic.ttf",
        "/usr/share/fonts/TTF/JetBrainsMonoNL-Medium.ttf",
        "/usr/share/fonts/adobe-source-code-pro/SourceCodePro-Bold.otf",
        "/usr/share/fonts/noto/NotoSerif-MediumItalic.ttf",
    ];
    let mut found: Vec<String> = preferred
        .iter()
        .filter(|p| Path::new(p).exists())
        .map(|s| s.to_string())
        .collect();
    if found.is_empty() {
        if let Ok(out) = Command::new("fc-list").args(["--format=%{file}\n"]).output() {
            let txt = String::from_utf8_lossy(&out.stdout);
            for line in txt.lines() {
                let p = line.trim();
                if (p.ends_with(".ttf") || p.ends_with(".otf")) && Path::new(p).exists() {
                    found.push(p.to_string());
                    if found.len() >= 5 {
                        break;
                    }
                }
            }
        }
    }
    found
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        return;
    }

    match args[1].as_str() {
        "build" => {
            let out_path = args.get(2).map(|s| s.as_str()).unwrap_or(DEFAULT_WEIGHTS);
            println!("Programming {} weights analytically (0 training epochs)...", ocr_weightspace::model::OcrNet::new_empty().param_count());
            let net = build_weightspace_ocr_net();
            net.save_weights(out_path)
                .expect("Failed to save weights file");
            write_manifest(&net, DEFAULT_MANIFEST).expect("Failed to write manifest");
            println!(
                "Saved {} parameters ({:.2} MB) to {} and {}",
                net.param_count(),
                (net.param_count() * 4) as f64 / (1024.0 * 1024.0),
                out_path,
                DEFAULT_MANIFEST
            );
        }
        "predict" => {
            if args.len() < 3 {
                eprintln!("Usage: ocr-weightspace predict <image_path> [--char] [--beam] [--weights <path>]");
                std::process::exit(1);
            }
            let img_path = &args[2];
            let single_char = args.iter().any(|a| a == "--char");
            let use_beam = args.iter().any(|a| a == "--beam");
            let weights_path = args
                .windows(2)
                .find(|w| w[0] == "--weights")
                .map(|w| w[1].as_str())
                .unwrap_or(if Path::new(DEFAULT_RES_WEIGHTS).exists() {
                    DEFAULT_RES_WEIGHTS
                } else {
                    DEFAULT_WEIGHTS
                });

            let magic = match read_magic(weights_path) {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("Error reading weights '{}': {}", weights_path, e);
                    std::process::exit(1);
                }
            };
            match &magic {
                b"WSPTRN01" => {
                    let net = TrnCtcNet::load_weights(weights_path).unwrap_or_else(|e| {
                        eprintln!("Failed to load WSPTRN01 weights: {}", e);
                        std::process::exit(1);
                    });
                    let x = GrayImage::load_raw_48x192_aspect(img_path).unwrap_or_else(|e| {
                        eprintln!("Error loading image '{}': {}", img_path, e);
                        std::process::exit(1);
                    });
                    let word = if use_beam {
                        net.predict_word_beam_poltta(&x, 6)
                    } else {
                        net.predict_word(&x)
                    };
                    println!("{word}");
                }
                b"WSPRCTC1" => {
                    let net = ResCtcNet::load_weights(weights_path).unwrap_or_else(|e| {
                        eprintln!("Failed to load WSPRCTC1 weights: {}", e);
                        std::process::exit(1);
                    });
                    let x = if single_char {
                        let img = GrayImage::load(img_path).unwrap_or_else(|e| {
                            eprintln!("Error loading image '{}': {}", img_path, e);
                            std::process::exit(1);
                        });
                        image_to_32x160(&img, true)
                    } else {
                        GrayImage::load_raw_32xw(img_path, 160).unwrap_or_else(|e| {
                            eprintln!("Error loading image '{}': {}", img_path, e);
                            std::process::exit(1);
                        })
                    };
                    let word = if use_beam {
                        net.predict_word_beam_poltta(&x, 6)
                    } else {
                        net.predict_word(&x)
                    };
                    println!("{word}");
                }
                b"WSPCTC01" => {
                    let net = CtcNet::load_weights(weights_path).unwrap_or_else(|e| {
                        eprintln!("Failed to load WSPCTC01 weights: {}", e);
                        std::process::exit(1);
                    });
                    let x = GrayImage::load_raw_32xw(img_path, 128).unwrap_or_else(|e| {
                        eprintln!("Error loading image '{}': {}", img_path, e);
                        std::process::exit(1);
                    });
                    println!("{}", net.predict_word(&x));
                }
                b"WSPOCR01" => {
                    let img = GrayImage::load(img_path).unwrap_or_else(|e| {
                        eprintln!("Error loading image '{}': {}", img_path, e);
                        std::process::exit(1);
                    });
                    let net = load_or_build(weights_path);
                    if single_char {
                        let norm = normalize_glyph_32x32(&img.pixels, img.width, img.height);
                        let top5 = net.predict_topk(&norm, 5);
                        println!("Top-5 predictions:");
                        for (ch, p) in top5 {
                            println!("  '{}'  ({:.2}%)", ch, p * 100.0);
                        }
                    } else {
                        let lines = segment_lines(&img);
                        for line in lines {
                            let mut out = String::new();
                            for tok in line {
                                match tok {
                                    LineToken::Space => out.push(' '),
                                    LineToken::Glyph(g) => {
                                        let top = net.predict_topk(&g, 1);
                                        out.push(top[0].0);
                                    }
                                }
                            }
                            println!("{out}");
                        }
                    }
                }
                _ => {
                    eprintln!("Unknown weights magic header in '{}': {:?}", weights_path, magic);
                    std::process::exit(1);
                }
            }
        }
        "eval" => {
            let weights_path = args
                .windows(2)
                .find(|w| w[0] == "--weights")
                .map(|w| w[1].as_str())
                .unwrap_or(DEFAULT_WEIGHTS);
            let net = load_or_build(weights_path);
            run_eval(&net);
        }
        "iiit5k" => {
            let dir = args.get(2).map(|s| s.as_str()).unwrap_or("/tmp/iiit5k_test");
            let limit: usize = args
                .get(3)
                .and_then(|s| s.parse().ok())
                .unwrap_or(3000);
            let weights_path = args
                .windows(2)
                .find(|w| w[0] == "--weights")
                .map(|w| w[1].as_str())
                .unwrap_or(DEFAULT_WEIGHTS);
            let net = load_or_build(weights_path);
            run_iiit5k(&net, dir, limit);
        }
        "emnist-digits" => {
            let dir = args.get(2).map(|s| s.as_str()).unwrap_or("/tmp/emnist_digits");
            let limit: usize = args
                .get(3)
                .and_then(|s| s.parse().ok())
                .unwrap_or(40000);
            let weights_path = args
                .windows(2)
                .find(|w| w[0] == "--weights")
                .map(|w| w[1].as_str())
                .unwrap_or(DEFAULT_WEIGHTS);
            let net = load_or_build(weights_path);
            run_emnist_digits(&net, dir, limit);
        }
        "iiit5k-ctc" => {
            let dir = args.get(2).map(|s| s.as_str()).unwrap_or("/tmp/iiit5k_test");
            let limit: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(3000);
            let weights_path = args
                .windows(2)
                .find(|w| w[0] == "--weights")
                .map(|w| w[1].as_str())
                .unwrap_or("ocr_ctc_2m.wsp");
            let net = CtcNet::load_weights(weights_path).expect("Failed to load CTC weights");
            run_iiit5k_ctc(&net, dir, limit);
        }
        "iiit5k-res" => {
            let dir = args.get(2).map(|s| s.as_str()).unwrap_or("/tmp/iiit5k_test");
            let limit: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(3000);
            let weights_path = args
                .windows(2)
                .find(|w| w[0] == "--weights")
                .map(|w| w[1].as_str())
                .unwrap_or("ocr_rescrnn_4m.wsp");
            let net = ResCtcNet::load_weights(weights_path).expect("Failed to load ResCTC weights");
            run_iiit5k_res(&net, dir, limit);
        }
        "eval-res" => {
            let weights_path = args
                .windows(2)
                .find(|w| w[0] == "--weights")
                .map(|w| w[1].as_str())
                .unwrap_or("ocr_rescrnn_4m.wsp");
            let net = ResCtcNet::load_weights(weights_path).expect("Failed to load ResCTC weights");
            run_eval_res(&net);
        }
        _ => print_usage(),
    }
}

fn load_or_build(path: &str) -> OcrNet {
    if Path::new(path).exists() {
        OcrNet::load_weights(path).expect("Failed to load weights")
    } else {
        eprintln!("Weights file '{path}' not found; building analytically in memory...");
        build_weightspace_ocr_net()
    }
}

fn print_usage() {
    println!("ocr-weightspace (WSP-OCR-3M: 3,007,583 analytically programmed parameters)");
    println!("Commands:");
    println!("  build [out.wsp]                      Build & save raw weights + math manifest");
    println!("  predict <image> [--char] [--weights] Run OCR on an image (PGM/PNG/JPG)");
    println!("  eval [--weights]                     Evaluate on rendered real system fonts");
}

fn render_text_pgm(font: &str, pointsize: usize, text: &str, out_pgm: &str) -> bool {
    let status = Command::new("magick")
        .arg("-background")
        .arg("white")
        .arg("-fill")
        .arg("black")
        .arg("-font")
        .arg(font)
        .arg("-pointsize")
        .arg(pointsize.to_string())
        .arg(format!("label:{text}"))
        .arg("-bordercolor")
        .arg("white")
        .arg("-border")
        .arg("12x12")
        .arg("-colorspace")
        .arg("Gray")
        .arg("-depth")
        .arg("8")
        .arg(out_pgm)
        .status();
    matches!(status, Ok(s) if s.success())
}

fn norm_alnum_lower(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

fn edit_distance(a: &str, b: &str) -> usize {
    let va: Vec<char> = a.chars().collect();
    let vb: Vec<char> = b.chars().collect();
    let (n, m) = (va.len(), vb.len());
    let mut dp = vec![vec![0usize; m + 1]; n + 1];
    for i in 0..=n {
        dp[i][0] = i;
    }
    for j in 0..=m {
        dp[0][j] = j;
    }
    for i in 1..=n {
        for j in 1..=m {
            let cost = if va[i - 1] == vb[j - 1] { 0 } else { 1 };
            dp[i][j] = (dp[i - 1][j] + 1)
                .min(dp[i][j - 1] + 1)
                .min(dp[i - 1][j - 1] + cost);
        }
    }
    dp[n][m]
}

/// Static English character bigram bonus (Mishra et al. BMVC 2012 / PhotoOCR prior, 0 image training).
fn bigram_bonus(prev: char, cur: char) -> f32 {
    let p = prev.to_ascii_uppercase();
    let c = cur.to_ascii_uppercase();
    // Case-consistency bonus (words in scene text rarely toggle case mid-word after char 0)
    let case_bonus = if prev.is_ascii_alphabetic() && cur.is_ascii_alphabetic() {
        if prev.is_ascii_uppercase() == cur.is_ascii_uppercase() {
            0.25
        } else if prev.is_ascii_uppercase() && cur.is_ascii_lowercase() {
            0.05 // TitleCase transition
        } else {
            -0.35 // lower -> UPPER mid-word is rare
        }
    } else if prev.is_ascii_digit() && cur.is_ascii_digit() {
        0.30 // digit-runs stay digits (fixes 17335 -> 1I115)
    } else {
        0.0
    };

    let pair = [p as u8, c as u8];
    let ling = match &pair {
        b"TH" | b"HE" | b"IN" | b"ER" | b"AN" | b"RE" | b"ON" | b"AT" | b"EN" | b"ND"
        | b"TI" | b"ES" | b"OR" | b"TE" | b"OF" | b"ED" | b"IS" | b"IT" | b"AL" | b"AR"
        | b"ST" | b"TO" | b"NT" | b"NG" | b"SE" | b"HA" | b"AS" | b"OU" | b"IO" | b"LE"
        | b"VE" | b"CO" | b"ME" | b"DE" | b"HI" | b"RI" | b"RO" | b"IC" | b"NE" | b"EA"
        | b"RA" | b"CE" | b"LI" | b"CH" | b"LL" | b"BE" | b"MA" | b"SI" | b"OM" | b"UR"
        | b"PR" | b"PA" | b"LA" | b"CA" | b"TA" | b"SA" | b"WA" | b"BA" | b"UN" | b"OO" => 0.45,
        b"QU" | b"SH" | b"PH" | b"WH" | b"CK" | b"NK" | b"EE" | b"SS" | b"TT" | b"FF" => 0.40,
        _ => 0.0,
    };
    case_bonus + ling
}

fn decode_cca_viterbi(net: &OcrNet, img: &GrayImage) -> String {
    let lines = segment_lines(img);
    let mut out = String::new();
    for (li, line) in lines.iter().enumerate() {
        if li > 0 {
            out.push(' ');
        }
        // Collect top-5 candidates for each glyph in this line
        let mut word_cands: Vec<Vec<(char, f32)>> = Vec::new();
        let flush_word = |cands: &mut Vec<Vec<(char, f32)>>, dst: &mut String| {
            if cands.is_empty() {
                return;
            }
            let n = cands.len();
            let mut dp = vec![vec![f32::NEG_INFINITY; 5]; n];
            let mut back = vec![vec![0usize; 5]; n];
            for k in 0..cands[0].len() {
                dp[0][k] = cands[0][k].1.max(1e-6).ln();
            }
            for t in 1..n {
                for k in 0..cands[t].len() {
                    let (cur_ch, cur_p) = cands[t][k];
                    let emit = cur_p.max(1e-6).ln();
                    for pk in 0..cands[t - 1].len() {
                        let prev_ch = cands[t - 1][pk].0;
                        let score = dp[t - 1][pk] + emit + bigram_bonus(prev_ch, cur_ch);
                        if score > dp[t][k] {
                            dp[t][k] = score;
                            back[t][k] = pk;
                        }
                    }
                }
            }
            let mut best_k = 0usize;
            for k in 1..cands[n - 1].len() {
                if dp[n - 1][k] > dp[n - 1][best_k] {
                    best_k = k;
                }
            }
            let mut rev = Vec::with_capacity(n);
            let mut cur_k = best_k;
            for t in (0..n).rev() {
                rev.push(cands[t][cur_k].0);
                cur_k = back[t][cur_k];
            }
            rev.reverse();
            for ch in rev {
                dst.push(ch);
            }
            cands.clear();
        };

        for tok in line {
            match tok {
                LineToken::Space => {
                    flush_word(&mut word_cands, &mut out);
                    out.push(' ');
                }
                LineToken::Glyph(g) => {
                    word_cands.push(net.predict_topk(g, 5));
                }
            }
        }
        flush_word(&mut word_cands, &mut out);
    }
    out
}

fn resolve_dataset_image(base_canon: &Path, fname: &str) -> Option<std::path::PathBuf> {
    let rel = Path::new(fname);
    if rel.is_absolute() {
        return None;
    }
    for comp in rel.components() {
        if !matches!(comp, std::path::Component::Normal(_)) {
            return None;
        }
    }
    let joined = base_canon.join(rel);
    let canon = fs::canonicalize(&joined).ok()?;
    if canon.starts_with(base_canon) {
        Some(canon)
    } else {
        None
    }
}

fn create_private_temp_dir(prefix: &str) -> std::io::Result<std::path::PathBuf> {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!("{prefix}_{}_{nanos}", std::process::id()));
    let mut b = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        b.mode(0o700);
    }
    b.create(&dir)?;
    Ok(dir)
}

fn run_iiit5k_res(net: &ResCtcNet, dir: &str, limit: usize) {
    let base_canon = fs::canonicalize(dir).unwrap_or_else(|e| {
        eprintln!("Invalid dataset dir '{dir}': {e}");
        std::process::exit(1);
    });
    let labels_path = base_canon.join("labels.tsv");
    let content = fs::read_to_string(&labels_path).expect("Failed to read labels.tsv");
    let entries: Vec<(String, String)> = content
        .lines()
        .take(limit)
        .filter_map(|line| {
            let (a, b) = line.split_once('\t')?;
            Some((a.to_string(), b.to_string()))
        })
        .collect();

    let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let chunk_size = entries.len().div_ceil(n_threads);
    let base_ref = &base_canon;
    let results: Vec<(usize, usize, usize, f64)> = std::thread::scope(|s| {
        let mut handles = Vec::new();
        for chunk in entries.chunks(chunk_size.max(1)) {
            handles.push(s.spawn(move || {
                let (mut total, mut ci, mut cs, mut ned) = (0usize, 0usize, 0usize, 0.0f64);
                for (fname, gt) in chunk {
                    let Some(img_path) = resolve_dataset_image(base_ref, fname) else {
                        continue;
                    };
                    let Ok(img) = GrayImage::load_32x160_raw(&img_path) else {
                        continue;
                    };
                    let pred = net.predict_word(&img);
                    let gt_n = norm_alnum_lower(gt);
                    let pr_n = norm_alnum_lower(&pred);
                    total += 1;
                    if gt_n == pr_n { ci += 1; }
                    if gt.trim() == pred.trim() { cs += 1; }
                    let max_len = gt_n.len().max(pr_n.len()).max(1);
                    ned += 1.0 - (edit_distance(&gt_n, &pr_n) as f64 / max_len as f64);
                }
                (total, ci, cs, ned)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let (mut total, mut ci, mut cs, mut ned) = (0usize, 0usize, 0usize, 0.0f64);
    for (t, c1, c2, n) in results {
        total += t; ci += c1; cs += c2; ned += n;
    }
    println!("=== IIIT5K ResCRNN Benchmark ({total} images, pure Rust inference) ===");
    println!("Word Accuracy (case-insensitive alnum): {}/{} ({:.2}%)", ci, total, 100.0 * ci as f64 / total.max(1) as f64);
    println!("Word Accuracy (case-sensitive):         {}/{} ({:.2}%)", cs, total, 100.0 * cs as f64 / total.max(1) as f64);
    println!("Normalized Edit Distance (1 - CER):     {:.2}%", 100.0 * ned / total.max(1) as f64);
}

fn run_iiit5k_ctc(net: &CtcNet, dir: &str, limit: usize) {
    let base_canon = fs::canonicalize(dir).unwrap_or_else(|e| {
        eprintln!("Invalid dataset dir '{dir}': {e}");
        std::process::exit(1);
    });
    let labels_path = base_canon.join("labels.tsv");
    let content = fs::read_to_string(&labels_path).expect("Failed to read labels.tsv");
    let entries: Vec<(String, String)> = content
        .lines()
        .take(limit)
        .filter_map(|line| {
            let (a, b) = line.split_once('\t')?;
            Some((a.to_string(), b.to_string()))
        })
        .collect();

    let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let chunk_size = entries.len().div_ceil(n_threads);
    let base_ref = &base_canon;
    let results: Vec<(usize, usize, usize, f64, Vec<String>)> = std::thread::scope(|s| {
        let mut handles = Vec::new();
        for chunk in entries.chunks(chunk_size.max(1)) {
            handles.push(s.spawn(move || {
                let mut total = 0usize;
                let mut ci = 0usize;
                let mut cs = 0usize;
                let mut ned = 0.0f64;
                let mut smps = Vec::new();
                for (fname, gt) in chunk {
                    let Some(img_path) = resolve_dataset_image(base_ref, fname) else {
                        continue;
                    };
                    let Ok(img) = GrayImage::load_32x128_raw(&img_path) else {
                        continue;
                    };
                    let pred = net.predict_word(&img);
                    let gt_n = norm_alnum_lower(gt);
                    let pr_n = norm_alnum_lower(&pred);
                    total += 1;
                    if gt_n == pr_n { ci += 1; }
                    if gt.trim() == pred.trim() { cs += 1; }
                    let max_len = gt_n.len().max(pr_n.len()).max(1);
                    ned += 1.0 - (edit_distance(&gt_n, &pr_n) as f64 / max_len as f64);
                    if smps.len() < 3 {
                        smps.push(format!("  [{fname}] GT='{gt}' | PRED='{pred}'"));
                    }
                }
                (total, ci, cs, ned, smps)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let (mut total, mut ci, mut cs, mut ned) = (0usize, 0usize, 0usize, 0.0f64);
    let mut smps = Vec::new();
    for (t, c1, c2, n, s) in results {
        total += t; ci += c1; cs += c2; ned += n;
        for x in s { if smps.len() < 15 { smps.push(x); } }
    }
    println!("=== IIIT5K CTC Benchmark ({total} images, pure Rust inference) ===");
    println!("Word Accuracy (case-insensitive alnum): {}/{} ({:.2}%)", ci, total, 100.0 * ci as f64 / total.max(1) as f64);
    println!("Word Accuracy (case-sensitive):         {}/{} ({:.2}%)", cs, total, 100.0 * cs as f64 / total.max(1) as f64);
    println!("Normalized Edit Distance (1 - CER):     {:.2}%", 100.0 * ned / total.max(1) as f64);
    for s in smps { println!("{s}"); }
}

fn run_iiit5k(net: &OcrNet, dir: &str, limit: usize) {
    let base_canon = fs::canonicalize(dir).unwrap_or_else(|e| {
        eprintln!("Invalid dataset dir '{dir}': {e}");
        std::process::exit(1);
    });
    let labels_path = base_canon.join("labels.tsv");
    let content = fs::read_to_string(&labels_path).expect("Failed to read labels.tsv");
    let entries: Vec<(String, String)> = content
        .lines()
        .take(limit)
        .filter_map(|line| {
            let (a, b) = line.split_once('\t')?;
            Some((a.to_string(), b.to_string()))
        })
        .collect();

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let chunk_size = entries.len().div_ceil(n_threads);
    let base_ref = &base_canon;

    let results: Vec<(usize, usize, usize, f64, Vec<String>)> = std::thread::scope(|s| {
        let mut handles = Vec::new();
        for chunk in entries.chunks(chunk_size.max(1)) {
            handles.push(s.spawn(move || {
                let mut total = 0usize;
                let mut word_exact_ci = 0usize;
                let mut word_exact_cs = 0usize;
                let mut ned_sum = 0.0f64;
                let mut samples = Vec::new();

                for (fname, gt) in chunk {
                    let Some(img_path) = resolve_dataset_image(base_ref, fname) else {
                        continue;
                    };
                    let Ok(img) = GrayImage::load(&img_path) else {
                        continue;
                    };
                    let pred = decode_cca_viterbi(net, &img);

                    let gt_norm = norm_alnum_lower(gt);
                    let pred_norm = norm_alnum_lower(&pred);
                    total += 1;
                    if gt_norm == pred_norm {
                        word_exact_ci += 1;
                    }
                    if gt.trim() == pred.trim() {
                        word_exact_cs += 1;
                    }
                    let max_len = gt_norm.len().max(pred_norm.len()).max(1);
                    let dist = edit_distance(&gt_norm, &pred_norm);
                    ned_sum += 1.0 - (dist as f64 / max_len as f64);

                    if samples.len() < 3 {
                        samples.push(format!("  [{fname}] GT='{gt}' | PRED='{pred}'"));
                    }
                }
                (total, word_exact_ci, word_exact_cs, ned_sum, samples)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut total = 0usize;
    let mut word_exact_ci = 0usize;
    let mut word_exact_cs = 0usize;
    let mut ned_sum = 0.0f64;
    let mut samples = Vec::new();
    for (t, ci, cs, ned, smps) in results {
        total += t;
        word_exact_ci += ci;
        word_exact_cs += cs;
        ned_sum += ned;
        for s in smps {
            if samples.len() < 15 {
                samples.push(s);
            }
        }
    }

    println!("=== IIIT5K Benchmark ({total} images) ===");
    println!(
        "Word Accuracy (case-insensitive alnum): {}/{} ({:.2}%)",
        word_exact_ci,
        total,
        100.0 * word_exact_ci as f64 / total.max(1) as f64
    );
    println!(
        "Word Accuracy (case-sensitive):         {}/{} ({:.2}%)",
        word_exact_cs,
        total,
        100.0 * word_exact_cs as f64 / total.max(1) as f64
    );
    println!(
        "Normalized Edit Distance (1 - CER):     {:.2}%",
        100.0 * ned_sum / total.max(1) as f64
    );
    println!("Sample predictions:");
    for s in samples {
        println!("{s}");
    }
}

fn run_emnist_digits(net: &OcrNet, dir: &str, limit: usize) {
    let img_bytes = fs::read(Path::new(dir).join("emnist-digits-test-images-idx3-ubyte"))
        .expect("Failed to read EMNIST images");
    let lbl_bytes = fs::read(Path::new(dir).join("emnist-digits-test-labels-idx1-ubyte"))
        .expect("Failed to read EMNIST labels");

    if lbl_bytes.len() < 8 || img_bytes.len() < 16 {
        eprintln!("Invalid or truncated EMNIST IDX files");
        std::process::exit(1);
    }
    let n_total = ((lbl_bytes.len() - 8).min((img_bytes.len() - 16) / 784)).min(limit);
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let chunk_size = n_total.div_ceil(n_threads);
    let indices: Vec<usize> = (0..n_total).collect();

    let img_ref = &img_bytes;
    let lbl_ref = &lbl_bytes;
    let results: Vec<(usize, usize, usize)> = std::thread::scope(|s| {
        let mut handles = Vec::new();
        for chunk in indices.chunks(chunk_size.max(1)) {
            handles.push(s.spawn(move || {
                let mut tot = 0usize;
                let mut cor_10 = 0usize;
                let mut cor_95 = 0usize;
                let mut buf = vec![0.0f32; 784];
                for &idx in chunk {
                    let gt_digit = lbl_ref[8 + idx];
                    let gt_ch = (b'0' + gt_digit) as char;
                    let off = 16 + idx * 784;
                    // EMNIST IDX images are stored transposed (col, row) -> transpose back to (row, col)
                    for r in 0..28 {
                        for c in 0..28 {
                            buf[r * 28 + c] = img_ref[off + c * 28 + r] as f32 / 255.0;
                        }
                    }
                    let norm = normalize_glyph_32x32(&buf, 28, 28);
                    let logits = net.forward_logits(&norm);

                    // 95-class argmax
                    let (best_95, _) = logits
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                        .unwrap();
                    if ocr_weightspace::class_to_char(best_95) == gt_ch {
                        cor_95 += 1;
                    }

                    // 10-class digit subspace argmax ('0'..='9' = classes 16..=25)
                    let (best_10, _) = (16usize..=25)
                        .map(|c| (c, logits[c]))
                        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
                        .unwrap();
                    if ocr_weightspace::class_to_char(best_10) == gt_ch {
                        cor_10 += 1;
                    }
                    tot += 1;
                }
                (tot, cor_10, cor_95)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut tot = 0usize;
    let mut cor_10 = 0usize;
    let mut cor_95 = 0usize;
    for (t, c10, c95) in results {
        tot += t;
        cor_10 += c10;
        cor_95 += c95;
    }
    println!("=== EMNIST Digits Benchmark ({tot} images) ===");
    println!(
        "10-Class Digit Accuracy:     {}/{} ({:.2}%)",
        cor_10,
        tot,
        100.0 * cor_10 as f64 / tot.max(1) as f64
    );
    println!(
        "95-Class Full-ASCII Accuracy: {}/{} ({:.2}%)",
        cor_95,
        tot,
        100.0 * cor_95 as f64 / tot.max(1) as f64
    );
}

fn run_eval_res(net: &ResCtcNet) {
    let tmp_dir_path = create_private_temp_dir("wsp_ocr_eval_res").unwrap_or_else(|e| {
        eprintln!("Failed to create private temp dir: {e}");
        std::process::exit(1);
    });
    let tmp_dir = tmp_dir_path.to_string_lossy().into_owned();
    let fonts = discover_fonts();
    if fonts.is_empty() {
        eprintln!("No TrueType/OpenType fonts found via fc-list; skipping font eval.");
        let _ = fs::remove_dir_all(&tmp_dir_path);
        return;
    }
    let charset: Vec<char> = ('0'..='9').chain('A'..='Z').chain('a'..='z').collect();
    let (mut total, mut cor_ci, mut cor_cs) = (0usize, 0usize, 0usize);
    for font in &fonts {
        if !Path::new(font).exists() { continue; }
        let (mut ft, mut fci, mut fcs) = (0usize, 0usize, 0usize);
        for &ch in &charset {
            let pgm_path = format!("{tmp_dir}/glyph_res.pgm");
            if !render_text_pgm(font, 48, &ch.to_string(), &pgm_path) { continue; }
            if let Ok(img) = GrayImage::load(&pgm_path) {
                let norm32 = normalize_glyph_32x32(&img.pixels, img.width, img.height);
                // Center the 32x32 glyph into 32x160 (cols 64..96) with white background (-1.0)
                // and black ink (+1.0 -> inverted to match raw printed black-on-white)
                let mut canvas = vec![1.0f32; 32 * 160];
                for y in 0..32 {
                    for x in 0..32 {
                        let v = 1.0 - norm32[y * 32 + x]; // 1.0=white, 0.0=black
                        canvas[y * 160 + (64 + x)] = (v - 0.5) * 2.0;
                    }
                }
                let pred = net.predict_word(&canvas);
                ft += 1;
                if pred.eq_ignore_ascii_case(&ch.to_string()) { fci += 1; }
                if pred == ch.to_string() { fcs += 1; }
            }
        }
        total += ft; cor_ci += fci; cor_cs += fcs;
        let fname = Path::new(font).file_name().and_then(|s| s.to_str()).unwrap_or(font);
        println!("Font {fname:<36} | CI: {fci}/{ft} ({:.1}%) | CS: {fcs}/{ft} ({:.1}%)", 100.0*fci as f64/ft.max(1) as f64, 100.0*fcs as f64/ft.max(1) as f64);
    }
    println!("OVERALL Multi-Font Printed (62 classes): CI {cor_ci}/{total} ({:.1}%) | CS {cor_cs}/{total} ({:.1}%)", 100.0*cor_ci as f64/total.max(1) as f64, 100.0*cor_cs as f64/total.max(1) as f64);
    let _ = fs::remove_dir_all(&tmp_dir_path);
}

fn run_eval(net: &OcrNet) {
    let tmp_dir_path = create_private_temp_dir("wsp_ocr_eval").unwrap_or_else(|e| {
        eprintln!("Failed to create private temp dir: {e}");
        std::process::exit(1);
    });
    let tmp_dir = tmp_dir_path.to_string_lossy().into_owned();

    let fonts = discover_fonts();
    if fonts.is_empty() {
        eprintln!("No TrueType/OpenType fonts found via fc-list; skipping font eval.");
        return;
    }

    let charset: Vec<char> = ('0'..='9')
        .chain('A'..='Z')
        .chain('a'..='z')
        .collect();

    let mut total = 0usize;
    let mut correct = 0usize;
    let mut top3_correct = 0usize;

    for font in &fonts {
        if !Path::new(font).exists() {
            continue;
        }
        let mut f_tot = 0usize;
        let mut f_cor = 0usize;
        let mut f_top3 = 0usize;
        let mut misses = Vec::new();

        for &ch in &charset {
            let pgm_path = format!("{tmp_dir}/glyph.pgm");
            if !render_text_pgm(font, 48, &ch.to_string(), &pgm_path) {
                continue;
            }
            if let Ok(img) = GrayImage::load(&pgm_path) {
                let norm = normalize_glyph_32x32(&img.pixels, img.width, img.height);
                let top3 = net.predict_topk(&norm, 3);
                f_tot += 1;
                if top3[0].0 == ch {
                    f_cor += 1;
                } else {
                    misses.push(format!("{ch}->{}", top3[0].0));
                }
                if top3.iter().any(|&(c, _)| c == ch) {
                    f_top3 += 1;
                }
            }
        }
        total += f_tot;
        correct += f_cor;
        top3_correct += f_top3;
        let font_name = Path::new(font)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(font);
        println!(
            "Font {:<36} | Top-1: {}/{} ({:.1}%) | Top-3: {}/{} ({:.1}%)",
            font_name,
            f_cor,
            f_tot,
            100.0 * f_cor as f64 / f_tot.max(1) as f64,
            f_top3,
            f_tot,
            100.0 * f_top3 as f64 / f_tot.max(1) as f64,
        );
        if !misses.is_empty() {
            println!("  Misses: {}", misses.join(", "));
        }
    }

    if total > 0 {
        println!(
            "\nOVERALL Alphanumeric (62 classes): Top-1 {}/{} ({:.1}%) | Top-3 {}/{} ({:.1}%)",
            correct,
            total,
            100.0 * correct as f64 / total as f64,
            top3_correct,
            total,
            100.0 * top3_correct as f64 / total as f64
        );
    }

    // Full-line OCR test
    let line_font = "/usr/share/fonts/TTF/JetBrainsMonoNL-Medium.ttf";
    if Path::new(line_font).exists() {
        let test_lines = [
            "HELLO WORLD 2026",
            "Weight Space Programming in Rust",
            "0123456789 ABCDEFG abcdefg",
        ];
        println!("\nFull-Line OCR Test ({line_font}):");
        for (i, &txt) in test_lines.iter().enumerate() {
            let pgm_path = format!("{tmp_dir}/line_{i}.pgm");
            if render_text_pgm(line_font, 42, txt, &pgm_path) {
                if let Ok(img) = GrayImage::load(&pgm_path) {
                    let lines = segment_lines(&img);
                    let mut pred = String::new();
                    for line in lines {
                        for tok in line {
                            match tok {
                                LineToken::Space => pred.push(' '),
                                LineToken::Glyph(g) => {
                                    pred.push(net.predict_topk(&g, 1)[0].0);
                                }
                            }
                        }
                    }
                    println!("  GT  : {txt}");
                    println!("  PRED: {pred}");
                }
            }
        }
    }
    let _ = fs::remove_dir_all(&tmp_dir_path);
}
