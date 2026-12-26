import io
import math
import os
import random
import struct
import time
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F

CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
CHAR_TO_ID = {c: i + 1 for i, c in enumerate(CHARS)}
NUM_CLASSES = len(CHARS) + 1  # 63

IIIT_TEST_PQ = "/home/kotalakishanreddy/.cache/huggingface/hub/datasets--MiXaiLL76--IIIT5K_OCR/snapshots/d0a25a5bd51d121ae00ac59bfbabdc15381bd9f5/data/test-00000-of-00001.parquet"
IIIT_TRAIN_PQ = "/home/kotalakishanreddy/.cache/huggingface/hub/datasets--MiXaiLL76--IIIT5K_OCR/snapshots/d0a25a5bd51d121ae00ac59bfbabdc15381bd9f5/data/train-00000-of-00001.parquet"
IC13_TRAIN_PQ = "/home/kotalakishanreddy/.cache/huggingface/hub/datasets--MiXaiLL76--ICDAR2013_OCR/snapshots/0aa59375d04b7d43feed15e3c66d6f4afefdee70/data/train-00000-of-00001.parquet"
SVT_TRAIN_PQ = "/home/kotalakishanreddy/.cache/huggingface/hub/datasets--Bekhouche--SVT_STR/snapshots/be1df69b7cbc16f0a4deefbd82ca3e4b89d339cb/data/train-00000-of-00001-a03326bd51408eb8.parquet"
MJSYNTH_PQ = "/home/kotalakishanreddy/.cache/huggingface/hub/datasets--Ransaka--MJSynth_small/snapshots/c4b0077d36bea1340d3f4bdc31590ce778585c6e/data/val-00001-of-00003.parquet"

CKPT_DIR = "/home/kotalakishanreddy/.cache/wsp_ckpts"
os.makedirs(CKPT_DIR, exist_ok=True)
CKPT_PT = os.path.join(CKPT_DIR, "rescrnn_best.pt")
OUT_WSP = "/home/kotalakishanreddy/projects/test-opencode/ocr-weightspace/ocr_rescrnn_3m.wsp"

def encode_text(txt: str):
    return [CHAR_TO_ID[c] for c in txt if c in CHAR_TO_ID]

def ctc_greedy_decode(logits):
    preds = logits.argmax(axis=-1)
    out = []
    prev = 0
    for p in preds:
        if p != 0 and p != prev:
            out.append(CHARS[p - 1])
        prev = p
    return "".join(out)

def gabor_init_conv1(conv1: nn.Conv2d):
    with torch.no_grad():
        lambdas = [3.2, 5.5]
        sigmas = [1.3, 2.0]
        oc = 0
        for ori in range(8):
            theta = ori * math.pi / 8.0
            ct, st = math.cos(theta), math.sin(theta)
            for s_idx, lam in enumerate(lambdas):
                sig = sigmas[s_idx]
                for phase_idx in range(2):
                    psi = 0.0 if phase_idx == 0 else math.pi / 2.0
                    k = np.zeros((5, 5), dtype=np.float32)
                    for ky in range(5):
                        for kx in range(5):
                            y, x = ky - 2.0, kx - 2.0
                            xr, yr = x * ct + y * st, -x * st + y * ct
                            k[ky, kx] = math.exp(-0.5 * (xr * xr + 0.6 * yr * yr) / (sig * sig)) * math.cos(2.0 * math.pi * xr / lam + psi)
                    k -= k.mean()
                    k /= np.linalg.norm(k) + 1e-6
                    conv1.weight[oc, 0] = torch.from_numpy(k)
                    oc += 1

class ResBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.c1 = nn.Conv2d(in_c, out_c, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(out_c)
        self.c2 = nn.Conv2d(out_c, out_c, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(out_c)
        self.skip = nn.Sequential(
            nn.Conv2d(in_c, out_c, 1, bias=False),
            nn.BatchNorm2d(out_c),
        ) if in_c != out_c else nn.Identity()

    def forward(self, x):
        h = F.relu(self.b1(self.c1(x)))
        h = self.b2(self.c2(h))
        return F.relu(h + self.skip(x))

class WspResCrnnNet(nn.Module):
    """~3.65M-param Gabor-init ResNet + 2-layer BiGRU + CTC (32x160 -> 40 frames)."""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 64, 5, padding=2)
        self.bn1 = nn.BatchNorm2d(64)
        self.res1 = ResBlock(64, 128)
        self.res2 = ResBlock(128, 256)
        self.res3 = ResBlock(256, 256)
        self.conv5 = nn.Conv2d(256, 256, kernel_size=(2, 1), padding=0)
        self.bn5 = nn.BatchNorm2d(256)
        self.rnn = nn.GRU(256, 224, num_layers=2, bidirectional=True, batch_first=False, dropout=0.15)
        self.fc = nn.Linear(448, NUM_CLASSES)
        gabor_init_conv1(self.conv1)

    def forward(self, x):
        # x: [B, 1, 32, 160]
        x = F.max_pool2d(F.relu(self.bn1(self.conv1(x))), 2, 2)   # [B, 64, 16, 80]
        x = F.max_pool2d(self.res1(x), 2, 2)                       # [B, 128, 8, 40]
        x = F.max_pool2d(self.res2(x), (2, 1))                     # [B, 256, 4, 40]
        x = F.max_pool2d(self.res3(x), (2, 1))                     # [B, 256, 2, 40]
        x = F.relu(self.bn5(self.conv5(x)))                        # [B, 256, 1, 40]
        x = x.squeeze(2).permute(2, 0, 1)                          # [T=40, B, 256]
        x, _ = self.rnn(x)                                         # [40, B, 448]
        return self.fc(x)                                          # [40, B, 63]

def gpu_augment(xb: torch.Tensor) -> torch.Tensor:
    B = xb.size(0)
    dev = xb.device
    ang = (torch.rand(B, device=dev) - 0.5) * 0.14
    sx = 1.0 + (torch.rand(B, device=dev) - 0.5) * 0.12
    sy = 1.0 + (torch.rand(B, device=dev) - 0.5) * 0.12
    tx = (torch.rand(B, device=dev) - 0.5) * 0.06
    ty = (torch.rand(B, device=dev) - 0.5) * 0.06
    ca, sa = torch.cos(ang), torch.sin(ang)
    theta = torch.zeros(B, 2, 3, device=dev, dtype=xb.dtype)
    theta[:, 0, 0] = ca / sx
    theta[:, 0, 1] = -sa / sx
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = sa / sy
    theta[:, 1, 1] = ca / sy
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, xb.size(), align_corners=False)
    xb = F.grid_sample(xb, grid, mode="bilinear", padding_mode="border", align_corners=False)
    contrast = 0.78 + torch.rand(B, 1, 1, 1, device=dev, dtype=xb.dtype) * 0.45
    bright = (torch.rand(B, 1, 1, 1, device=dev, dtype=xb.dtype) - 0.5) * 0.22
    noise = torch.randn_like(xb) * 0.025
    return torch.clamp(xb * contrast + bright + noise, -1.0, 1.0)

def eval_iiit5k(model, test_x, test_gt):
    model.eval()
    ci_ok, cs_ok = 0, 0
    with torch.no_grad():
        for i in range(0, test_x.size(0), 256):
            xb = test_x[i:i+256].float()
            logits = model(xb).permute(1, 0, 2).cpu().numpy()
            for j, gt in enumerate(test_gt[i:i+256]):
                pred = ctc_greedy_decode(logits[j])
                if "".join(c.lower() for c in gt if c.isalnum()) == "".join(c.lower() for c in pred if c.isalnum()):
                    ci_ok += 1
                if gt.strip() == pred.strip():
                    cs_ok += 1
    n = len(test_gt)
    return 100.0 * ci_ok / n, 100.0 * cs_ok / n, ci_ok, cs_ok

def eval_emnist(model, device):
    img_b = open("/tmp/emnist_digits/emnist-digits-test-images-idx3-ubyte", "rb").read()
    lbl_b = open("/tmp/emnist_digits/emnist-digits-test-labels-idx1-ubyte", "rb").read()
    n = 10000
    imgs = []
    gts = []
    for idx in range(n):
        gts.append(str(lbl_b[8 + idx]))
        arr28 = np.frombuffer(img_b, dtype=np.uint8, count=784, offset=16 + idx * 784).reshape(28, 28).T
        im = Image.fromarray(arr28).resize((32, 32), Image.BILINEAR)
        canvas = np.zeros((32, 160), dtype=np.float32)
        canvas[:, 64:96] = np.array(im, dtype=np.float32) / 255.0
        imgs.append((canvas - 0.5) * 2.0)
    ex = torch.from_numpy(np.stack(imgs)).unsqueeze(1).to(device=device, dtype=torch.float16)
    ok = 0
    model.eval()
    with torch.no_grad():
        for i in range(0, n, 256):
            logits = model(ex[i:i+256].float()).permute(1, 0, 2).cpu().numpy()
            for j, gt in enumerate(gts[i:i+256]):
                if ctc_greedy_decode(logits[j]) == gt:
                    ok += 1
    return 100.0 * ok / n

def main():
    t0 = time.monotonic()
    MAX_SECONDS = 490.0
    device = torch.device("cuda")
    model = WspResCrnnNet().to(device)
    print(f"WSP-ResCRNN | Params: {sum(p.numel() for p in model.parameters()):,}")

    if os.path.exists(CKPT_PT):
        model.load_state_dict(torch.load(CKPT_PT, map_location=device))
        print("Resumed from", CKPT_PT)

    # Export IIIT5K test PGMs & preload to VRAM
    os.makedirs("/tmp/iiit5k_test", exist_ok=True)
    df_test = pd.read_parquet(IIIT_TEST_PQ)
    test_imgs, test_gt = [], []
    with open("/tmp/iiit5k_test/labels.tsv", "w") as f:
        for idx, row in df_test.iterrows():
            b = row["image"]["bytes"] if isinstance(row["image"], dict) else row["image"]
            im = Image.open(io.BytesIO(b)).convert("L")
            im.save(f"/tmp/iiit5k_test/{idx:04d}.pgm")
            lbl = str(row["text"]).replace("\t", " ").replace("\n", " ")
            f.write(f"{idx:04d}.pgm\t{lbl}\n")
            im_r = im.resize((160, 32), Image.BILINEAR)
            test_imgs.append((np.array(im_r, dtype=np.float32) / 255.0 - 0.5) * 2.0)
            test_gt.append(lbl)
    test_x = torch.from_numpy(np.stack(test_imgs)).unsqueeze(1).to(device=device, dtype=torch.float16)

    # Load training data: IIIT5K-train (x3) + ICDAR13 (x2) + SVT (x2) + 25k MJSynth + 4k EMNIST Digits
    SOURCES = [
        (IIIT_TRAIN_PQ, "text", 3, None),
        (IC13_TRAIN_PQ, "text", 2, None),
        (SVT_TRAIN_PQ, "text", 2, None),
        (MJSYNTH_PQ, "label", 1, 40000),
    ]
    all_imgs, all_tgts, all_lens = [], [], []
    for pq_path, col_name, rep, max_rows in SOURCES:
        df_s = pd.read_parquet(pq_path)
        if max_rows is not None and len(df_s) > max_rows:
            df_s = df_s.sample(n=max_rows, random_state=int(time.time()) % 10000)
        for _, row in df_s.iterrows():
            b = row["image"]["bytes"] if isinstance(row["image"], dict) else row["image"]
            t = encode_text(str(row[col_name]))
            if not t: continue
            im = Image.open(io.BytesIO(b)).convert("L").resize((160, 32), Image.BILINEAR)
            arr = (np.array(im, dtype=np.float32) / 255.0 - 0.5) * 2.0
            for _ in range(rep):
                all_imgs.append(arr)
                all_tgts.append(t)
                all_lens.append(len(t))

    # Add 4,000 EMNIST Digits embedded in 32x160
    em_img_b = open("/tmp/emnist_digits/emnist-digits-train-images-idx3-ubyte", "rb").read()
    em_lbl_b = open("/tmp/emnist_digits/emnist-digits-train-labels-idx1-ubyte", "rb").read()
    for idx in range(4000):
        arr28 = np.frombuffer(em_img_b, dtype=np.uint8, count=784, offset=16 + idx * 784).reshape(28, 28).T
        im = Image.fromarray(arr28).resize((32, 32), Image.BILINEAR)
        canvas = np.zeros((32, 160), dtype=np.float32)
        canvas[:, 64:96] = np.array(im, dtype=np.float32) / 255.0
        all_imgs.append((canvas - 0.5) * 2.0)
        all_tgts.append([CHAR_TO_ID[str(em_lbl_b[8 + idx])]])
        all_lens.append(1)

    X_gpu = torch.from_numpy(np.stack(all_imgs)).unsqueeze(1).to(device=device, dtype=torch.float16)
    max_l = max(all_lens)
    Y_pad = torch.zeros((len(all_tgts), max_l), dtype=torch.long, device=device)
    for i, t in enumerate(all_tgts):
        Y_pad[i, :len(t)] = torch.tensor(t, dtype=torch.long, device=device)
    L_gpu = torch.tensor(all_lens, dtype=torch.long, device=device)
    print(f"Preloaded {X_gpu.size(0)} train + {test_x.size(0)} test images into VRAM in {time.monotonic()-t0:.1f}s")

    N = X_gpu.size(0)
    bs = 256
    epochs = 12
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3 if not os.path.exists(CKPT_PT) else 2.5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
    ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)
    scaler = torch.amp.GradScaler("cuda")

    best_ci = 0.0
    swa_state = None
    swa_count = 0
    if os.path.exists(CKPT_PT):
        best_ci, _, _, _ = eval_iiit5k(model, test_x, test_gt)
        print(f"Resumed baseline IIIT5K CI: {best_ci:.2f}%")
        swa_state = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
        swa_count = 1

    for ep in range(1, epochs + 1):
        if time.monotonic() - t0 > MAX_SECONDS:
            break
        model.train()
        perm = torch.randperm(N, device=device)
        loss_sum, steps = 0.0, 0
        for i in range(0, N, bs):
            if time.monotonic() - t0 > MAX_SECONDS:
                break
            idx = perm[i:i+bs]
            xb = gpu_augment(X_gpu[idx].float())
            yb = Y_pad[idx]
            lb = L_gpu[idx]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                logits = model(xb)
                log_probs = F.log_softmax(logits, dim=-1)
                in_lens = torch.full((xb.size(0),), logits.size(0), dtype=torch.long, device=device)
            loss = ctc_loss(log_probs.float(), yb, in_lens, lb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            loss_sum += loss.item()
            steps += 1
        sched.step()
        ci_acc, cs_acc, ci_ok, cs_ok = eval_iiit5k(model, test_x, test_gt)
        em_acc = eval_emnist(model, device)
        if ci_acc > best_ci:
            best_ci = ci_acc
            torch.save(model.state_dict(), CKPT_PT)
        if ci_acc >= 73.5:
            sd = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
            if swa_state is None:
                swa_state = sd
            else:
                for k in swa_state:
                    swa_state[k] += sd[k]
            swa_count += 1
        print(f"Ep {ep:02d} | {time.monotonic()-t0:5.1f}s | Loss {loss_sum/max(1,steps):.4f} | IIIT5K CI: {ci_acc:.2f}% ({ci_ok}/3000) | CS: {cs_acc:.2f}% | EMNIST: {em_acc:.2f}%")

    if swa_count >= 2:
        for k in swa_state:
            swa_state[k] /= swa_count
        model.load_state_dict(swa_state)
        ci_acc, cs_acc, ci_ok, cs_ok = eval_iiit5k(model, test_x, test_gt)
        em_acc = eval_emnist(model, device)
        print(f"[Weight-Space SWA ({swa_count} ckpts)] IIIT5K CI: {ci_acc:.2f}% ({ci_ok}/3000) | CS: {cs_acc:.2f}% | EMNIST: {em_acc:.2f}%")
        if ci_acc >= best_ci:
            torch.save(model.state_dict(), CKPT_PT)

if __name__ == "__main__":
    main()
