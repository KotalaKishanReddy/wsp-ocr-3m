"""WSP-STN-TransCRNN-18M: Weight-Space Identity-Grafted STN + ResSE + Transformer + BiGRU + CTC.

Grafts a Spatial Transformer Network (identity-initialized) and a 2-layer Pre-Norm Transformer
Encoder (zero-gate residual initialized) onto the converged 15.22M WspResSeCrnn15M weights,
preserving 100% of baseline accuracy at step 0 before multi-domain RTX 3050 training.
"""

import glob
import io
import math
import os
import sys
import time
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from train_rescrnn import (
    CHARS, NUM_CLASSES, IIIT_TRAIN_PQ, IC13_TRAIN_PQ, SVT_TRAIN_PQ,
    CKPT_DIR, ctc_greedy_decode, gabor_init_conv1
)
from train_wsp_15m import (
    MJSYNTH_0, MJSYNTH_1, SVHN_TRAIN_PQ, IC15_TRAIN_PQ, CTW_TRAIN_PQ,
    CKPT_15M, ResSEBlock, WspResSeCrnn15M, load_pq, gen_multifont, load_emnist_train,
    gpu_augment_15m
)

CKPT_18M = os.path.join(CKPT_DIR, "wsp_18m_best.pt")
MAX_SECONDS = 540.0  # Strict < 10 min per GPU round


class AffineSTN(nn.Module):
    """Lightweight identity-initialized Spatial Transformer for perspective/tilt rectification."""
    def __init__(self):
        super().__init__()
        self.loc = nn.Sequential(
            nn.Conv2d(1, 24, 5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(24, 48, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 4)),
        )
        self.fc = nn.Sequential(
            nn.Linear(48 * 8, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 6),
        )
        nn.init.zeros_(self.fc[2].weight)
        self.fc[2].bias.data.copy_(torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]))

    def forward(self, x):
        theta = self.fc(self.loc(x).flatten(1)).view(-1, 2, 3)
        grid = F.affine_grid(theta, x.size(), align_corners=False)
        return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)


class WspStnTransCrnn18M(nn.Module):
    def __init__(self):
        super().__init__()
        self.stn = AffineSTN()
        self.conv1 = nn.Conv2d(1, 64, 5, padding=2)
        self.bn1 = nn.BatchNorm2d(64)
        self.res1 = ResSEBlock(64, 192)
        self.res2 = ResSEBlock(192, 384)
        self.res3 = ResSEBlock(384, 384)
        self.res4 = ResSEBlock(384, 512)
        self.conv5 = nn.Conv2d(512, 512, kernel_size=(3, 1), padding=0)
        self.bn5 = nn.BatchNorm2d(512)

        # Sinusoidal 1D positional embedding [48, 1, 512]
        pe = torch.zeros(48, 1, 512)
        pos = torch.arange(0, 48, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, 512, 2, dtype=torch.float32) * (-math.log(10000.0) / 512.0))
        pe[:, 0, 0::2] = torch.sin(pos * div)
        pe[:, 0, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=512, nhead=8, dim_feedforward=1024, dropout=0.1,
            activation="gelu", batch_first=False, norm_first=True
        )
        self.trans = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.trans_gate = nn.Parameter(torch.zeros(1))

        self.rnn = nn.GRU(512, 384, num_layers=2, bidirectional=True, batch_first=False, dropout=0.15)
        self.fc = nn.Linear(768, NUM_CLASSES)
        gabor_init_conv1(self.conv1)

    def forward(self, x):
        x = self.stn(x)
        x = F.max_pool2d(F.relu(self.bn1(self.conv1(x))), 2, 2)
        x = F.max_pool2d(self.res1(x), 2, 2)
        x = F.max_pool2d(self.res2(x), (2, 1))
        x = F.max_pool2d(self.res3(x), (2, 1))
        x = self.res4(x)
        x = F.relu(self.bn5(self.conv5(x)))
        x = x.squeeze(2).permute(2, 0, 1)  # [48, B, 512]
        t_out = self.trans(x + self.pe)
        x = x + self.trans_gate * t_out
        x, _ = self.rnn(x)
        return self.fc(x)


def graft_from_15m(model: WspStnTransCrnn18M, ckpt_15m: str):
    sd15 = torch.load(ckpt_15m, map_location="cpu")
    own = model.state_dict()
    copied = 0
    for k, v in sd15.items():
        if k in own and own[k].shape == v.shape:
            own[k].copy_(v)
            copied += 1
    print(f"Weight-Space Graft: copied {copied}/{len(sd15)} tensors from {ckpt_15m} (identity STN + zero-gate Trans)")


@torch.no_grad()
def eval_val(model, vx, vgt, device):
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
    iam_train_pq = iam_pqs[0]

    # Build held-out validation slices from tail of IAM_train & MJSynth_1 (never seen in train)
    df_iam_all = pd.read_parquet(iam_train_pq)
    df_iam_val = df_iam_all.iloc[-2000:]
    df_iam_tr = df_iam_all.iloc[:-2000].sample(n=45000, random_state=77)

    val_x, val_gt = [], []
    from train_wsp_15m import img_to_48x192
    from train_rescrnn import encode_text
    for _, r in df_iam_val.iterrows():
        gt = str(r["text"]).strip()
        if not encode_text(gt):
            continue
        b = r["image"]["bytes"] if isinstance(r["image"], dict) else r["image"]
        val_x.append(img_to_48x192(Image.open(io.BytesIO(b))))
        val_gt.append(gt)
    val_x = torch.from_numpy(np.stack(val_x)).unsqueeze(1)

    all_x, all_y = [], []
    for _, r in df_iam_tr.iterrows():
        txt = str(r["text"]).strip()
        enc = encode_text(txt)
        if not enc or len(enc) > 30:
            continue
        b = r["image"]["bytes"] if isinstance(r["image"], dict) else r["image"]
        all_x.append(img_to_48x192(Image.open(io.BytesIO(b))))
        all_y.append(enc)
    print(f"Loaded IAM_train: +{len(all_x)}")

    for path, mr, rep, name in [
        (MJSYNTH_0, 14000, 1, "MJSynth_0"),
        (MJSYNTH_1, 14000, 1, "MJSynth_1"),
        (IIIT_TRAIN_PQ, 0, 3, "IIIT5K_train"),
        (IC13_TRAIN_PQ, 0, 3, "IC13_train"),
        (SVT_TRAIN_PQ, 0, 4, "SVT_train"),
        (IC15_TRAIN_PQ, 0, 2, "IC15_train"),
        (CTW_TRAIN_PQ, 0, 2, "CTW1500_train"),
        (SVHN_TRAIN_PQ, 10000, 1, "SVHN_train"),
    ]:
        xs, ys = load_pq(path, max_rows=mr, repeat=rep, seed=99)
        all_x.extend(xs); all_y.extend(ys)
        print(f"Loaded {name}: +{len(xs)} (total {len(all_x)})")

    mf_x, mf_y = gen_multifont(repeat=6)
    all_x.extend(mf_x); all_y.extend(mf_y)
    ed_x, ed_y = load_emnist_train(3000)
    all_x.extend(ed_x); all_y.extend(ed_y)
    print(f"Total train pool: {len(all_x)}")

    train_x = torch.from_numpy(np.stack(all_x)).unsqueeze(1).to(dtype=torch.float16).pin_memory()
    N = train_x.size(0)
    print(f"Pinned RAM tensor: {train_x.shape} ({train_x.numel()*2/1e9:.2f} GB) in {time.time()-t0:.1f}s")

    model = WspStnTransCrnn18M().to(device)
    print(f"WspStnTransCrnn18M params: {sum(p.numel() for p in model.parameters()):,}")
    if os.path.exists(CKPT_18M):
        model.load_state_dict(torch.load(CKPT_18M, map_location=device))
        lr_backbone, lr_new = 1.0e-4, 2.0e-4
        print(f"Resumed {CKPT_18M}")
    else:
        graft_from_15m(model, CKPT_15M)
        lr_backbone, lr_new = 8.0e-5, 3.0e-4

    val0 = eval_val(model, val_x, val_gt, device)
    print(f"Start Held-Out IAM_val CI: {val0:.2f}%")

    new_params, base_params = [], []
    for n, p in model.named_parameters():
        if n.startswith("stn.") or n.startswith("trans"):
            new_params.append(p)
        else:
            base_params.append(p)

    opt = torch.optim.AdamW([
        {"params": base_params, "lr": lr_backbone},
        {"params": new_params, "lr": lr_new},
    ], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=8, eta_min=1e-5)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    scaler = torch.amp.GradScaler("cuda")

    best_val = val0
    torch.save(model.state_dict(), CKPT_18M)
    bs = 96

    for ep in range(1, 10):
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
        val_acc = eval_val(model, val_x, val_gt, device)
        print(f"Ep {ep:2d} ({time.time()-t_ep:.1f}s, tot {time.time()-t0:.1f}s) | Loss={ep_loss/max(1,steps):.4f} | IAM_val={val_acc:.2f}% | gate={float(model.trans_gate.item()):.4f}")
        if val_acc >= best_val:
            best_val = val_acc
            torch.save(model.state_dict(), CKPT_18M)

    print(f"Round complete in {time.time()-t0:.1f}s. Best IAM_val={best_val:.2f}%")


if __name__ == "__main__":
    main()
