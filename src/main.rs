use ocr_weightspace::ctc_net::CtcNet;
use ocr_weightspace::image_io::{normalize_glyph_32x32, segment_lines, GrayImage, LineToken};
use ocr_weightspace::model::OcrNet;
use ocr_weightspace::res_ctc_net::ResCtcNet;
use ocr_weightspace::weightspace::{build_weightspace_ocr_net, write_manifest};
use std::env;
use std::fs;
use std::path::Path;
use std::process::Command;

const DEFAULT_WEIGHTS: &str = "ocr_wsp_3m.wsp";
const DEFAULT_MANIFEST: &str = "ocr_wsp_3m.manifest.txt";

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
                eprintln!("Usage: ocr-weightspace predict <image_path> [--char] [--weights <path>]");
                std::process::exit(1);
            }
            let img_path = &args[2];
            let single_char = args.iter().any(|a| a == "--char");
            let weights_path = args
                .windows(2)
                .find(|w| w[0] == "--weights")
                .map(|w| w[1].as_str())
                .unwrap_or(DEFAULT_WEIGHTS);

            let net = load_or_build(weights_path);
            let img = GrayImage::load(img_path).expect("Failed to load image");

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

fn run_iiit5k_res(net: &ResCtcNet, dir: &str, limit: usize) {
    let labels_path = Path::new(dir).join("labels.tsv");
    let content = fs::read_to_string(&labels_path).expect("Failed to read labels.tsv");
    let entries: Vec<(String, String)> = content
        .lines()
        .take(limit)
        .filter_map(|line| {
            let mut parts = line.splitn(2, '\t');
            Some((parts.next()?.to_string(), parts.next()?.to_string()))
        })
        .collect();

    let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let chunk_size = (entries.len() + n_threads - 1) / n_threads;
    let results: Vec<(usize, usize, usize, f64)> = std::thread::scope(|s| {
        let mut handles = Vec::new();
        for chunk in entries.chunks(chunk_size.max(1)) {
            handles.push(s.spawn(move || {
                let (mut total, mut ci, mut cs, mut ned) = (0usize, 0usize, 0usize, 0.0f64);
                for (fname, gt) in chunk {
                    let Ok(img) = GrayImage::load_32x160_raw(Path::new(dir).join(fname)) else {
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
    let labels_path = Path::new(dir).join("labels.tsv");
    let content = fs::read_to_string(&labels_path).expect("Failed to read labels.tsv");
    let entries: Vec<(String, String)> = content
        .lines()
        .take(limit)
        .filter_map(|line| {
            let mut parts = line.splitn(2, '\t');
            Some((parts.next()?.to_string(), parts.next()?.to_string()))
        })
        .collect();

    let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let chunk_size = (entries.len() + n_threads - 1) / n_threads;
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
                    let Ok(img) = GrayImage::load_32x128_raw(Path::new(dir).join(fname)) else {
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
    let labels_path = Path::new(dir).join("labels.tsv");
    let content = fs::read_to_string(&labels_path).expect("Failed to read labels.tsv");
    let entries: Vec<(String, String)> = content
        .lines()
        .take(limit)
        .filter_map(|line| {
            let mut parts = line.splitn(2, '\t');
            Some((parts.next()?.to_string(), parts.next()?.to_string()))
        })
        .collect();

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let chunk_size = (entries.len() + n_threads - 1) / n_threads;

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
                    let img_path = Path::new(dir).join(fname);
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

    let n_total = ((lbl_bytes.len() - 8).min((img_bytes.len() - 16) / 784)).min(limit);
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let chunk_size = (n_total + n_threads - 1) / n_threads;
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

fn run_eval(net: &OcrNet) {
    let tmp_dir = "/tmp/wsp_ocr_eval";
    let _ = fs::create_dir_all(tmp_dir);

    // Discover a few real installed fonts via fc-list or fallback to standard names
    let fonts = [
        "/usr/share/fonts/TTF/FiraSans-SemiBoldItalic.ttf",
        "/usr/share/fonts/TTF/JetBrainsMonoNL-Medium.ttf",
        "/usr/share/fonts/adobe-source-code-pro/SourceCodePro-Bold.otf",
        "/home/kotalakishanreddy/.fonts/zed-sans/zed-sans-bold.ttf",
        "/usr/share/fonts/noto/NotoSerif-MediumItalic.ttf",
    ];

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
}
