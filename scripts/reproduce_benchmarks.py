"""Reproduce all 11 open-source OCR benchmarks for WSP-OCR models.

Downloads public test splits from HuggingFace Hub (caching under ~/.cache/huggingface)
and evaluates either the 4.04M ResCRNN (`32x160`) or 15.22M ResSECRNN (`48x192`).
"""

import argparse
import io
import os
import sys
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from huggingface_hub import hf_hub_download
import torch
import torch.nn.functional as F

CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"

def norm_alnum(s: str) -> str:
    return "".join(c.lower() for c in str(s) if c.isalnum())

def lev_dist(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        cur = [i + 1]
        for j, cb in enumerate(b):
            cur.append(min(prev[j + 1] + 1, cur[j] + 1, prev[j] + (ca != cb)))
        prev = cur
    return prev[-1]

def ctc_greedy_decode(logits: np.ndarray) -> str:
    preds = logits.argmax(axis=-1)
    out, prev = [], 0
    for p in preds:
        if p != 0 and p != prev:
            out.append(CHARS[p - 1])
        prev = p
    return "".join(out)

def ctc_beam_decode(log_probs: np.ndarray, beam_w: int = 6) -> str:
    T, _ = log_probs.shape
    beam = {(): (0.0, -1e9)}
    for t in range(T):
        lp = log_probs[t]
        top_c = np.argpartition(lp, -6)[-6:]
        if 0 not in top_c:
            top_c = np.append(top_c, 0)
        new_beam = {}
        def add(pref, pb_add, pnb_add):
            pb, pnb = new_beam.get(pref, (-1e9, -1e9))
            new_beam[pref] = (
                np.logaddexp(pb, pb_add) if pb_add > -1e8 else pb,
                np.logaddexp(pnb, pnb_add) if pnb_add > -1e8 else pnb,
            )
        for pref, (pb, pnb) in beam.items():
            p_tot = np.logaddexp(pb, pnb)
            for c in top_c:
                p_c = float(lp[c])
                if c == 0:
                    add(pref, p_tot + p_c, -1e9)
                else:
                    end_c = pref[-1] if pref else -1
                    npref = pref + (int(c),)
                    if c == end_c:
                        add(pref, -1e9, pnb + p_c)
                        add(npref, -1e9, pb + p_c)
                    else:
                        add(npref, -1e9, p_tot + p_c)
        scored = sorted(new_beam.items(), key=lambda kv: np.logaddexp(kv[1][0], kv[1][1]), reverse=True)
        beam = dict(scored[:beam_w])
    best = max(beam.items(), key=lambda kv: np.logaddexp(kv[1][0], kv[1][1]))[0]
    return "".join(CHARS[c - 1] for c in best)

def img_resize(im: Image.Image, h: int, w: int, keep_aspect: bool) -> np.ndarray:
    g = im.convert("L")
    if not keep_aspect:
        arr = np.array(g.resize((w, h), Image.BILINEAR), dtype=np.float32) / 255.0
        return (arr - 0.5) * 2.0
    ow, oh = g.size
    new_w = max(16, int(round(ow * float(h) / max(1, oh))))
    if new_w >= w:
        arr = np.array(g.resize((w, h), Image.BILINEAR), dtype=np.float32) / 255.0
        return (arr - 0.5) * 2.0
    res = np.array(g.resize((new_w, h), Image.BILINEAR), dtype=np.float32) / 255.0
    border = np.concatenate([res[0, :], res[-1, :], res[:, 0], res[:, -1]])
    canvas = np.full((h, w), float(np.median(border)), dtype=np.float32)
    x0 = (w - new_w) // 2
    canvas[:, x0:x0 + new_w] = res
    return (canvas - 0.5) * 2.0

@torch.no_grad()
def eval_batch(model, device, imgs_np, gts, use_beam=False, use_pol_tta=False):
    model.eval()
    n = len(gts)
    ci_ok, cs_ok, total_chars, total_ed = 0, 0, 0, 0
    x = torch.from_numpy(np.stack(imgs_np)).unsqueeze(1)
    for i in range(0, n, 192):
        xb = x[i:i+192].to(device, dtype=torch.float32)
        lp = F.log_softmax(model(xb).permute(1, 0, 2), dim=-1).cpu().numpy()
        if use_pol_tta:
            lp_inv = F.log_softmax(model(-xb).permute(1, 0, 2), dim=-1).cpu().numpy()
        for j, gt in enumerate(gts[i:i+192]):
            if use_pol_tta:
                chosen = lp[j] if lp[j].max(axis=-1).mean() >= lp_inv[j].max(axis=-1).mean() else lp_inv[j]
            else:
                chosen = lp[j]
            pred = ctc_beam_decode(chosen, 6) if use_beam else ctc_greedy_decode(chosen)
            gt_s, pred_s = str(gt).strip(), pred.strip()
            if gt_s == pred_s:
                cs_ok += 1
            ga, pa = norm_alnum(gt_s), norm_alnum(pred_s)
            if ga == pa:
                ci_ok += 1
            total_chars += max(1, len(ga))
            total_ed += lev_dist(ga, pa)
    return 100.0 * ci_ok / n, 100.0 * cs_ok / n, 100.0 * max(0.0, 1.0 - total_ed / max(1, total_chars)), ci_ok, n

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["res4m", "res15m", "trn8m"], default="res15m")
    ap.add_argument("--ckpt", required=True, help="Path to PyTorch .pt checkpoint")
    ap.add_argument("--beam", action="store_true", help="Enable CTC Prefix Beam Search + Polarity TTA")
    args = ap.parse_args()

    sys.path.insert(0, os.path.dirname(__file__))
    if args.arch == "res4m":
        from train_rescrnn import WspResCrnnNet
        model = WspResCrnnNet()
        H, W, keep_aspect = 32, 160, False
    elif args.arch == "trn8m":
        from train_ternary_w158a8 import TernaryResCrnn8M
        model = TernaryResCrnn8M()
        H, W, keep_aspect = 48, 192, True
    else:
        from train_wsp_15m import WspResSeCrnn15M
        model = WspResSeCrnn15M()
        H, W, keep_aspect = 48, 192, True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device, weights_only=True))
    model.eval()
    print(f"Loaded {args.ckpt} ({sum(p.numel() for p in model.parameters()):,} params) on {device}")

    datasets = [
        ("IIIT5K", "MiXaiLL76/IIIT5K_OCR", "data/test-00000-of-00001.parquet", 0),
        ("ICDAR2013", "MiXaiLL76/ICDAR2013_OCR", "data/test-00000-of-00001.parquet", 0),
        ("ICDAR2015", "MiXaiLL76/ICDAR2015_OCR", "data/test-00000-of-00001.parquet", 0),
        ("SVT", "Bekhouche/SVT_STR", "data/test-00000-of-00001-6be831af3395fbf6.parquet", 0),
        ("SVTP", "Bekhouche/SVTP_STR", "data/test-00000-of-00001.parquet", 0),
        ("CTW1500", "MiXaiLL76/CTW1500_OCR", "data/test-00000-of-00001.parquet", 0),
        ("SVHN", "MiXaiLL76/SVHN_OCR", "data/test-00000-of-00001.parquet", 0),
        ("IAM Words", "priyank-m/IAM_words_text_recognition", "data/test-00000-of-00001-4cae70e6a03872e2.parquet", 5000),
    ]
    for name, repo, fn, lim in datasets:
        pq_path = hf_hub_download(repo, fn, repo_type="dataset")
        df = pd.read_parquet(pq_path)
        if lim > 0 and len(df) > lim:
            df = df.iloc[:lim]
        imgs, gts = [], []
        for _, r in df.iterrows():
            gt = str(r["text"])
            if not norm_alnum(gt):
                continue
            b = r["image"]["bytes"] if isinstance(r["image"], dict) else r["image"]
            imgs.append(img_resize(Image.open(io.BytesIO(b)), H, W, keep_aspect))
            gts.append(gt)
        ci, cs, cer1, ok, n = eval_batch(model, device, imgs, gts, use_beam=args.beam, use_pol_tta=args.beam)
        print(f"{name:14s} ({n:5d}) | Word CI: {ci:6.2f}% ({ok}/{n}) | CS: {cs:6.2f}% | 1-CER: {cer1:6.2f}%")

    # MNIST
    mnist_pq = hf_hub_download("ylecun/mnist", "mnist/test-00000-of-00001.parquet", repo_type="dataset")
    df_m = pd.read_parquet(mnist_pq)
    imgs_m, gts_m = [], []
    for _, r in df_m.iterrows():
        b = r["image"]["bytes"] if isinstance(r["image"], dict) else r["image"]
        im = Image.open(io.BytesIO(b)).convert("L").resize((H, H), Image.BILINEAR)
        c = np.zeros((H, W), dtype=np.float32)
        x0 = (W - H) // 2
        c[:, x0:x0 + H] = np.array(im, dtype=np.float32) / 255.0
        imgs_m.append((c - 0.5) * 2.0)
        gts_m.append(str(r["label"]))
    ci, cs, cer1, ok, n = eval_batch(model, device, imgs_m, gts_m)
    print(f"{'MNIST':14s} ({n:5d}) | Acc:     {ci:6.2f}% ({ok}/{n})")

if __name__ == "__main__":
    main()
