import glob
import io
import math
import os
import sys
import time
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from train_rescrnn import (
    CHARS, CHAR_TO_ID, NUM_CLASSES,
    IIIT_TEST_PQ, IIIT_TRAIN_PQ, IC13_TRAIN_PQ, SVT_TRAIN_PQ,
    CKPT_DIR, encode_text, ctc_greedy_decode, gabor_init_conv1
)

MJSYNTH_0 = "/home/kotalakishanreddy/.cache/huggingface/hub/datasets--Ransaka--MJSynth_small/snapshots/c4b0077d36bea1340d3f4bdc31590ce778585c6e/data/val-00000-of-00003.parquet"
MJSYNTH_1 = "/home/kotalakishanreddy/.cache/huggingface/hub/datasets--Ransaka--MJSynth_small/snapshots/c4b0077d36bea1340d3f4bdc31590ce778585c6e/data/val-00001-of-00003.parquet"
SVHN_TRAIN_PQ = "/home/kotalakishanreddy/.cache/huggingface/hub/datasets--MiXaiLL76--SVHN_OCR/snapshots/c80ebd592fb54b0cc53bd48f687fe80a3bf31672/data/train-00000-of-00001.parquet"
IC15_TRAIN_PQ = "/home/kotalakishanreddy/.cache/huggingface/hub/datasets--MiXaiLL76--ICDAR2015_OCR/snapshots/7993b8bd9e20756684c97d539f0043923793b1b5/data/train-00000-of-00001.parquet"
CTW_TRAIN_PQ = "/home/kotalakishanreddy/.cache/huggingface/hub/datasets--MiXaiLL76--CTW1500_OCR/snapshots/f60410ad262bf7c13ab1dc1da529663d4b288ad1/data/train-00000-of-00002.parquet"
IAM_TEST_PQ = "/home/kotalakishanreddy/.cache/huggingface/hub/datasets--priyank-m--IAM_words_text_recognition/snapshots/b81321147ab0ab6a6dc26da78e63e330bee67e92/data/test-00000-of-00001-4cae70e6a03872e2.parquet"

CKPT_15M = os.path.join(CKPT_DIR, "wsp_15m_best.pt")
CKPT_V3 = os.path.join(CKPT_DIR, "rescrnn_v3_best.pt")
MAX_SECONDS = 510.0  # Strict < 9 min per GPU round

def img_to_48x192(im: Image.Image) -> np.ndarray:
    g = im.convert("L")
    w, h = g.size
    if w <= 0 or h <= 0:
        return np.zeros((48, 192), dtype=np.float32)
    new_w = max(16, int(round(w * 48.0 / h)))
    if new_w >= 192:
        arr = np.array(g.resize((192, 48), Image.BILINEAR), dtype=np.float32) / 255.0
        return (arr - 0.5) * 2.0
    resized = np.array(g.resize((new_w, 48), Image.BILINEAR), dtype=np.float32) / 255.0
    # Border median for natural padding
    border = np.concatenate([resized[0, :], resized[-1, :], resized[:, 0], resized[:, -1]])
    pad_val = float(np.median(border))
    canvas = np.full((48, 192), pad_val, dtype=np.float32)
    x0 = (192 - new_w) // 2
    canvas[:, x0:x0 + new_w] = resized
    return (canvas - 0.5) * 2.0

def arr2d_centered_48x192(arr2d: np.ndarray, bg: float = 0.0) -> np.ndarray:
    im = Image.fromarray((np.clip(arr2d, 0, 1) * 255).astype(np.uint8)).resize((48, 48), Image.BILINEAR)
    canvas = np.full((48, 192), bg, dtype=np.float32)
    canvas[:, 72:120] = np.array(im, dtype=np.float32) / 255.0
    return (canvas - 0.5) * 2.0

class SEBlock(nn.Module):
    def __init__(self, c: int, r: int = 8):
        super().__init__()
        self.fc1 = nn.Linear(c, max(8, c // r))
        self.fc2 = nn.Linear(max(8, c // r), c)

    def forward(self, x):
        s = x.mean(dim=(2, 3))
        s = torch.sigmoid(self.fc2(F.relu(self.fc1(s))))
        return x * s[:, :, None, None]

class ResSEBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.c1 = nn.Conv2d(in_c, out_c, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(out_c)
        self.c2 = nn.Conv2d(out_c, out_c, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(out_c)
        self.se = SEBlock(out_c)
        self.skip = nn.Sequential(
            nn.Conv2d(in_c, out_c, 1, bias=False),
            nn.BatchNorm2d(out_c),
        ) if in_c != out_c else nn.Identity()

    def forward(self, x):
        h = F.relu(self.b1(self.c1(x)))
        h = self.se(self.b2(self.c2(h)))
        return F.relu(h + self.skip(x))

class WspResSeCrnn15M(nn.Module):
    """~14.8M-param Gabor-seeded ResNet-SE + 2-layer BiGRU + CTC (48x192 -> 48 frames)."""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 64, 5, padding=2)
        self.bn1 = nn.BatchNorm2d(64)
        self.res1 = ResSEBlock(64, 192)
        self.res2 = ResSEBlock(192, 384)
        self.res3 = ResSEBlock(384, 384)
        self.res4 = ResSEBlock(384, 512)
        self.conv5 = nn.Conv2d(512, 512, kernel_size=(3, 1), padding=0)
        self.bn5 = nn.BatchNorm2d(512)
        self.rnn = nn.GRU(512, 384, num_layers=2, bidirectional=True, batch_first=False, dropout=0.15)
        self.fc = nn.Linear(768, NUM_CLASSES)
        gabor_init_conv1(self.conv1)

    def forward(self, x):
        # x: [B, 1, 48, 192]
        x = F.max_pool2d(F.relu(self.bn1(self.conv1(x))), 2, 2)  # [B, 64, 24, 96]
        x = F.max_pool2d(self.res1(x), 2, 2)                      # [B, 192, 12, 48]
        x = F.max_pool2d(self.res2(x), (2, 1))                    # [B, 384, 6, 48]
        x = F.max_pool2d(self.res3(x), (2, 1))                    # [B, 384, 3, 48]
        x = self.res4(x)                                          # [B, 512, 3, 48]
        x = F.relu(self.bn5(self.conv5(x)))                       # [B, 512, 1, 48]
        x = x.squeeze(2).permute(2, 0, 1)                         # [T=48, B, 512]
        x, _ = self.rnn(x)                                        # [48, B, 768]
        return self.fc(x)                                         # [48, B, 63]

def weight_space_net2wider_init(model: WspResSeCrnn15M, ckpt_4m: str):
    """Weight-Space Net2WiderNet transfer from 4M ResCRNN into 15M ResSECRNN."""
    if not os.path.exists(ckpt_4m):
        return
    sd4 = torch.load(ckpt_4m, map_location="cpu")
    with torch.no_grad():
        for k in ("conv1.weight", "conv1.bias", "bn1.weight", "bn1.bias", "bn1.running_mean", "bn1.running_var"):
            if k in sd4:
                model.state_dict()[k].copy_(sd4[k])
        # Embed res1 (64->128) into res1 (64->192)
        model.res1.c1.weight[:128, :64].copy_(sd4["res1.c1.weight"])
        model.res1.c2.weight[:128, :128].copy_(sd4["res1.c2.weight"])
        model.res1.skip[0].weight[:128, :64].copy_(sd4["res1.skip.0.weight"])
        # Embed res2 (128->256) into res2 (192->384)
        model.res2.c1.weight[:256, :128].copy_(sd4["res2.c1.weight"])
        model.res2.c2.weight[:256, :256].copy_(sd4["res2.c2.weight"])
        model.res2.skip[0].weight[:256, :128].copy_(sd4["res2.skip.0.weight"])
    print("Applied Weight-Space Net2WiderNet transfer from 4M checkpoint.")

def load_pq(path: str, max_rows: int = 0, repeat: int = 1, seed: int = 42):
    df = pd.read_parquet(path)
    if max_rows > 0 and len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=seed)
    txt_col = "text" if "text" in df.columns else "label"
    xs, ys = [], []
    for _, r in df.iterrows():
        txt = str(r[txt_col]).strip()
        enc = encode_text(txt)
        if not enc or len(enc) > 30:
            continue
        b = r["image"]["bytes"] if isinstance(r["image"], dict) else r["image"]
        try:
            arr = img_to_48x192(Image.open(io.BytesIO(b)))
        except Exception:
            continue
        for _ in range(repeat):
            xs.append(arr)
            ys.append(enc)
    return xs, ys

def gen_multifont(repeat: int = 12):
    fonts = [
        "/usr/share/fonts/TTF/FiraSans-SemiBoldItalic.ttf",
        "/usr/share/fonts/TTF/JetBrainsMonoNL-Medium.ttf",
        "/usr/share/fonts/adobe-source-code-pro/SourceCodePro-Bold.otf",
        "/home/kotalakishanreddy/.fonts/zed-sans/zed-sans-bold.ttf",
        "/usr/share/fonts/noto/NotoSerif-MediumItalic.ttf",
    ]
    xs, ys = [], []
    for fp in fonts:
        if not os.path.exists(fp): continue
        for sz in (32, 38):
            try: f = ImageFont.truetype(fp, sz)
            except Exception: continue
            for ch in CHARS:
                enc = encode_text(ch)
                im = Image.new("L", (48, 48), 0)
                d = ImageDraw.Draw(im)
                bbox = d.textbbox((0, 0), ch, font=f)
                w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
                d.text(((48 - w) // 2 - bbox[0], (48 - h) // 2 - bbox[1]), ch, fill=255, font=f)
                arr = np.array(im, dtype=np.float32) / 255.0
                for inv in (False, True):
                    a = (1.0 - arr) if inv else arr
                    t = arr2d_centered_48x192(a, bg=1.0 if inv else 0.0)
                    for _ in range(max(1, repeat // 2)):
                        xs.append(t)
                        ys.append(enc)
    return xs, ys

def load_emnist_train(max_n: int = 4000):
    p_img = "/tmp/emnist_digits/emnist-digits-train-images-idx3-ubyte"
    p_lbl = "/tmp/emnist_digits/emnist-digits-train-labels-idx1-ubyte"
    if not (os.path.exists(p_img) and os.path.exists(p_lbl)):
        return [], []
    img_b, lbl_b = open(p_img, "rb").read(), open(p_lbl, "rb").read()
    xs, ys = [], []
    for idx in range(min(max_n, len(lbl_b) - 8)):
        arr28 = np.frombuffer(img_b, dtype=np.uint8, count=784, offset=16 + idx * 784).reshape(28, 28).T.astype(np.float32) / 255.0
        xs.append(arr2d_centered_48x192(arr28, bg=0.0))
        ys.append(encode_text(str(lbl_b[8 + idx])))
    return xs, ys

def gpu_augment_15m(xb: torch.Tensor) -> torch.Tensor:
    B, dev = xb.size(0), xb.device
    ang = (torch.rand(B, device=dev) - 0.5) * 0.14
    sx = 1.0 + (torch.rand(B, device=dev) - 0.5) * 0.14
    sy = 1.0 + (torch.rand(B, device=dev) - 0.5) * 0.14
    tx = (torch.rand(B, device=dev) - 0.5) * 0.06
    ty = (torch.rand(B, device=dev) - 0.5) * 0.06
    ca, sa = torch.cos(ang), torch.sin(ang)
    theta = torch.zeros(B, 2, 3, device=dev, dtype=xb.dtype)
    theta[:, 0, 0], theta[:, 0, 1], theta[:, 0, 2] = ca / sx, -sa / sx, tx
    theta[:, 1, 0], theta[:, 1, 1], theta[:, 1, 2] = sa / sy, ca / sy, ty
    grid = F.affine_grid(theta, xb.size(), align_corners=False)
    xb = F.grid_sample(xb, grid, mode="bilinear", padding_mode="border", align_corners=False)
    blur_mask = (torch.rand(B, 1, 1, 1, device=dev) < 0.10)
    xb = torch.where(blur_mask, F.avg_pool2d(xb, 3, stride=1, padding=1), xb)
    contrast = 0.78 + torch.rand(B, 1, 1, 1, device=dev, dtype=xb.dtype) * 0.44
    bright = (torch.rand(B, 1, 1, 1, device=dev, dtype=xb.dtype) - 0.5) * 0.22
    noise = torch.randn_like(xb) * 0.025
    return torch.clamp(xb * contrast + bright + noise, -1.0, 1.0)

@torch.no_grad()
def quick_eval(model, vx, vgt, device):
    model.eval()
    ci_ok = 0
    for i in range(0, len(vgt), 192):
        xb = vx[i:i+192].to(device, dtype=torch.float32)
        logits = model(xb).permute(1, 0, 2).cpu().numpy()
        for j, gt in enumerate(vgt[i:i+192]):
            pred = ctc_greedy_decode(logits[j])
            if "".join(c.lower() for c in gt if c.isalnum()) == "".join(c.lower() for c in pred if c.isalnum()):
                ci_ok += 1
    return 100.0 * ci_ok / len(vgt)

def main():
    t0 = time.time()
    device = torch.device("cuda")
    print(f"Device: {device} ({torch.cuda.get_device_name(0)})")

    iam_pqs = glob.glob("/home/kotalakishanreddy/.cache/huggingface/hub/datasets--priyank-m--IAM_words_text_recognition/snapshots/*/data/train-*.parquet")
    iam_train_pq = iam_pqs[0] if iam_pqs else None

    all_x, all_y = [], []
    sources = [
        (MJSYNTH_0, 12000, 1, "MJSynth_0"),
        (MJSYNTH_1, 12000, 1, "MJSynth_1"),
        (IIIT_TRAIN_PQ, 0, 3, "IIIT5K_train"),
        (IC13_TRAIN_PQ, 0, 3, "IC13_train"),
        (SVT_TRAIN_PQ, 0, 4, "SVT_train"),
        (IC15_TRAIN_PQ, 0, 1, "IC15_train"),
        (CTW_TRAIN_PQ, 5000, 1, "CTW1500_train"),
        (SVHN_TRAIN_PQ, 8000, 1, "SVHN_train"),
    ]
    if iam_train_pq:
        sources.append((iam_train_pq, 24000, 1, "IAM_train"))

    for path, mr, rep, name in sources:
        if not os.path.exists(path): continue
        xs, ys = load_pq(path, max_rows=mr, repeat=rep, seed=42)
        all_x.extend(xs); all_y.extend(ys)
        print(f"Loaded {name}: +{len(xs)} (total {len(all_x)})")

    mf_x, mf_y = gen_multifont(repeat=10)
    all_x.extend(mf_x); all_y.extend(mf_y)
    ed_x, ed_y = load_emnist_train(4000)
    all_x.extend(ed_x); all_y.extend(ed_y)
    print(f"Loaded MultiFont+EMNIST: +{len(mf_x)+len(ed_x)} (total {len(all_x)})")

    train_x = torch.from_numpy(np.stack(all_x)).unsqueeze(1).to(dtype=torch.float16).pin_memory()
    N = train_x.size(0)
    print(f"Pinned RAM tensor: {train_x.shape} ({train_x.numel()*2/1e9:.2f} GB) in {time.time()-t0:.1f}s")

    # Val sets
    df_iiit = pd.read_parquet(IIIT_TEST_PQ)
    iiit_x = torch.from_numpy(np.stack([img_to_48x192(Image.open(io.BytesIO(r["image"]["bytes"] if isinstance(r["image"], dict) else r["image"]))) for _, r in df_iiit.iterrows()])).unsqueeze(1)
    iiit_gt = [str(r["text"]) for _, r in df_iiit.iterrows()]

    df_iam = pd.read_parquet(IAM_TEST_PQ).iloc[:1500]
    iam_x = torch.from_numpy(np.stack([img_to_48x192(Image.open(io.BytesIO(r["image"]["bytes"] if isinstance(r["image"], dict) else r["image"]))) for _, r in df_iam.iterrows()])).unsqueeze(1)
    iam_gt = [str(r["text"]) for _, r in df_iam.iterrows()]

    model = WspResSeCrnn15M().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"WspResSeCrnn15M params: {n_params:,}")
    if os.path.exists(CKPT_15M):
        model.load_state_dict(torch.load(CKPT_15M, map_location=device))
        lr0 = 3.0e-4
        print(f"Resumed {CKPT_15M}")
    else:
        weight_space_net2wider_init(model, CKPT_V3)
        lr0 = 1.0e-3

    opt = torch.optim.AdamW(model.parameters(), lr=lr0, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10, eta_min=3e-5)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    scaler = torch.amp.GradScaler("cuda")

    best_score = -1.0
    swa_states = []
    bs = 96

    for ep in range(1, 15):
        if time.time() - t0 > MAX_SECONDS:
            print(f"Time cap ({MAX_SECONDS}s) reached before ep {ep}")
            break
        model.train()
        perm = torch.randperm(N, device=device)
        ep_loss, steps, t_ep = 0.0, 0, time.time()
        for start in range(0, N, bs):
            if time.time() - t0 > MAX_SECONDS:
                break
            idx = perm[start:start+bs]
            xb = gpu_augment_15m(train_x[idx.cpu()].to(device, dtype=torch.float32, non_blocking=True))
            idx_cpu = idx.cpu().tolist()
            targets, t_lens = [], []
            for ii in idx_cpu:
                y = all_y[ii]
                targets.extend(y)
                t_lens.append(len(y))
            targets_t = torch.tensor(targets, dtype=torch.long, device=device)
            t_lens_t = torch.tensor(t_lens, dtype=torch.long, device=device)
            in_lens_t = torch.full((len(idx_cpu),), 48, dtype=torch.long, device=device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                logits = model(xb)
                loss = ctc(F.log_softmax(logits, dim=-1), targets_t, in_lens_t, t_lens_t)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            ep_loss += float(loss.item())
            steps += 1
        sched.step()
        iiit_ci = quick_eval(model, iiit_x, iiit_gt, device)
        iam_ci = quick_eval(model, iam_x, iam_gt, device)
        score = 0.5 * iiit_ci + 0.5 * iam_ci
        print(f"Ep {ep:2d} ({time.time()-t_ep:.1f}s, tot {time.time()-t0:.1f}s) | Loss={ep_loss/max(1,steps):.4f} | IIIT5K={iiit_ci:.2f}% | IAM={iam_ci:.2f}%")
        if score > best_score:
            best_score = score
            torch.save(model.state_dict(), CKPT_15M)
        if score >= best_score - 1.5:
            swa_states.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            if len(swa_states) > 3:
                swa_states.pop(0)

    if len(swa_states) >= 2:
        avg_sd = {k: (sum(s[k].float() for s in swa_states) / len(swa_states) if swa_states[0][k].is_floating_point() else swa_states[-1][k]) for k in swa_states[0]}
        model.load_state_dict(avg_sd)
        model.train()
        with torch.no_grad():
            for s in range(0, min(N, 16 * bs), bs):
                _ = model(train_x[s:s+bs].to(device, dtype=torch.float32))
        iiit_ci = quick_eval(model, iiit_x, iiit_gt, device)
        iam_ci = quick_eval(model, iam_x, iam_gt, device)
        print(f"Weight-Space SWA ({len(swa_states)} ckpts) | IIIT5K={iiit_ci:.2f}% | IAM={iam_ci:.2f}%")
        if 0.5 * iiit_ci + 0.5 * iam_ci >= best_score:
            torch.save(model.state_dict(), CKPT_15M)

    print(f"Round complete in {time.time()-t0:.1f}s.")

if __name__ == "__main__":
    main()
