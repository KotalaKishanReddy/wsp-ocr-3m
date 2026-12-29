"""TernaryResCRNN-8M (W1.58A8): BitNet b1.58 Ternary OCR distilled from WspResSeCrnn15M.

- Per-output-channel symmetric ternary weights {-1, 0, +1} with STE (conv2..res4, conv5, BiGRU, FC).
- Learnable PACT u8 activation fake-quantization for W1.58A8 parity with Rust AVX2 vpmaddubsw.
- Distilled from frozen WspResSeCrnn15M teacher (CTC + frame-level KL divergence).
- Exports 2-bit packed binary weights (`WSPTRN01` magic) for pure-Rust SIMD inference.
"""

from __future__ import annotations

import glob
import io
import os
import random
import struct
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_rescrnn import (
    CHARS,
    CKPT_DIR,
    IC13_TRAIN_PQ,
    IIIT_TRAIN_PQ,
    NUM_CLASSES,
    SVT_TRAIN_PQ,
    ctc_greedy_decode,
    encode_text,
    gabor_init_conv1,
)
from train_wsp_15m import (
    CKPT_15M,
    CTW_TRAIN_PQ,
    IC15_TRAIN_PQ,
    MJSYNTH_0,
    MJSYNTH_1,
    SVHN_TRAIN_PQ,
    WspResSeCrnn15M,
    gen_multifont,
    gpu_augment_15m,
    img_to_48x192,
    load_emnist_train,
    load_pq,
)

CKPT_TERNARY = Path(CKPT_DIR) / "ternary_w158a8_best.pt"
OUT_TRN_WSP = Path(__file__).resolve().parent.parent / "ocr_ternary_8m.wsp"
MAX_SECONDS = 510.0


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_torch_save(obj: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    os.close(fd)
    try:
        torch.save(obj, tmp_name)
        os.replace(tmp_name, str(path))
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def quantize_ternary_per_row(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-output-channel/row ternary quantization {-1, 0, +1} * s_oc with STE."""
    flat = w.view(w.size(0), -1)
    scale = flat.abs().mean(dim=1, keepdim=True).clamp(min=1e-5)
    shape = [w.size(0)] + [1] * (w.dim() - 1)
    s = scale.view(*shape)
    q = torch.clamp(torch.round(w / s), -1.0, 1.0)
    w_ste = w + (q * s - w).detach()
    return w_ste, q.detach()


class PactActU8(nn.Module):
    """Learnable-clip u8 fake quantization for post-ReLU activations (W1.58A8 parity)."""

    def __init__(self, init_alpha: float = 6.0) -> None:
        super().__init__()
        self.raw_alpha = nn.Parameter(torch.tensor(float(init_alpha)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = F.softplus(self.raw_alpha).clamp(min=0.5)
        xc = torch.clamp(x, min=0.0).minimum(alpha)
        step = alpha / 255.0
        xq = torch.round(xc / step) * step
        return xc + (xq - xc).detach()


class TernaryConv2d(nn.Module):
    def __init__(self, in_c: int, out_c: int, k: int | tuple[int, int], pad: int = 0, bias: bool = False) -> None:
        super().__init__()
        kh, kw = (k, k) if isinstance(k, int) else k
        self.weight = nn.Parameter(torch.empty(out_c, in_c, kh, kw))
        nn.init.kaiming_normal_(self.weight, nonlinearity="relu")
        self.bias = nn.Parameter(torch.zeros(out_c)) if bias else None
        self.pad = pad

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_q, _ = quantize_ternary_per_row(self.weight)
        return F.conv2d(x, w_q, self.bias, padding=self.pad)


class TernaryLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, bias: bool = True) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5) if "math" in globals() else 2.236)
        self.bias = nn.Parameter(torch.zeros(out_f)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_q, _ = quantize_ternary_per_row(self.weight)
        return F.linear(x, w_q, self.bias)


class TernaryGruCell(nn.Module):
    def __init__(self, in_f: int, hid: int) -> None:
        super().__init__()
        self.w_ih = nn.Parameter(torch.empty(3 * hid, in_f))
        self.w_hh = nn.Parameter(torch.empty(3 * hid, hid))
        self.b_ih = nn.Parameter(torch.zeros(3 * hid))
        self.b_hh = nn.Parameter(torch.zeros(3 * hid))
        nn.init.xavier_uniform_(self.w_ih)
        nn.init.orthogonal_(self.w_hh)
        self.hid = hid

    def forward_seq(self, x: torch.Tensor, reverse: bool = False) -> torch.Tensor:
        # x: [T, B, in_f]
        w_ih_q, _ = quantize_ternary_per_row(self.w_ih)
        w_hh_q, _ = quantize_ternary_per_row(self.w_hh)
        gi_all = F.linear(x, w_ih_q, self.b_ih)  # [T, B, 3H]
        T, B, _ = x.shape
        h = torch.zeros(B, self.hid, device=x.device, dtype=x.dtype)
        outs = []
        steps = range(T - 1, -1, -1) if reverse else range(T)
        for t in steps:
            gi = gi_all[t]
            gh = F.linear(h, w_hh_q, self.b_hh)
            r_i, z_i, n_i = gi.chunk(3, dim=-1)
            r_h, z_h, n_h = gh.chunk(3, dim=-1)
            r = torch.sigmoid(r_i + r_h)
            z = torch.sigmoid(z_i + z_h)
            n = torch.tanh(n_i + r * n_h)
            h = (1.0 - z) * n + z * h
            outs.append(h)
        if reverse:
            outs.reverse()
        return torch.stack(outs, dim=0)


class TernaryResBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int) -> None:
        super().__init__()
        self.c1 = TernaryConv2d(in_c, out_c, 3, pad=1, bias=False)
        self.b1 = nn.BatchNorm2d(out_c)
        self.a1 = PactActU8()
        self.c2 = TernaryConv2d(out_c, out_c, 3, pad=1, bias=False)
        self.b2 = nn.BatchNorm2d(out_c)
        self.skip_conv = TernaryConv2d(in_c, out_c, 1, pad=0, bias=False) if in_c != out_c else None
        self.skip_bn = nn.BatchNorm2d(out_c) if in_c != out_c else None
        self.a_out = PactActU8()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.a1(F.relu(self.b1(self.c1(x))))
        h = self.b2(self.c2(h))
        sk = self.skip_bn(self.skip_conv(x)) if self.skip_conv is not None else x
        return self.a_out(F.relu(h + sk))


class TernaryResCrnn8M(nn.Module):
    """~7.7M-param W1.58A8 Ternary ResCRNN (48x192 -> 48 frames)."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 64, 5, padding=2)  # FP32 input stem
        self.bn1 = nn.BatchNorm2d(64)
        self.a1 = PactActU8()
        self.res1 = TernaryResBlock(64, 128)
        self.res2 = TernaryResBlock(128, 256)
        self.res3 = TernaryResBlock(256, 384)
        self.res4 = TernaryResBlock(384, 384)
        self.conv5 = TernaryConv2d(384, 384, (3, 1), pad=0, bias=False)
        self.bn5 = nn.BatchNorm2d(384)
        self.a5 = PactActU8()
        self.gru1_f = TernaryGruCell(384, 256)
        self.gru1_r = TernaryGruCell(384, 256)
        self.gru2_f = TernaryGruCell(512, 256)
        self.gru2_r = TernaryGruCell(512, 256)
        self.fc = TernaryLinear(512, NUM_CLASSES, bias=True)
        gabor_init_conv1(self.conv1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.a1(F.max_pool2d(F.relu(self.bn1(self.conv1(x))), 2, 2))
        x = F.max_pool2d(self.res1(x), 2, 2)
        x = F.max_pool2d(self.res2(x), (2, 1))
        x = F.max_pool2d(self.res3(x), (2, 1))
        x = self.res4(x)
        x = self.a5(F.relu(self.bn5(self.conv5(x))))
        if x.size(2) != 1:
            raise ValueError(f"Expected height=1 before squeeze, got {x.size(2)}")
        seq = x.squeeze(2).permute(2, 0, 1)  # [48, B, 384]
        h1 = torch.cat([self.gru1_f.forward_seq(seq, False), self.gru1_r.forward_seq(seq, True)], dim=-1)
        h2 = torch.cat([self.gru2_f.forward_seq(h1, False), self.gru2_r.forward_seq(h1, True)], dim=-1)
        return self.fc(h2)


def pack_trits_2bit(q_int8: np.ndarray) -> bytes:
    """Pack {-1, 0, +1} int8 array (row-major) as 2 bits/weight (00=0, 01=+1, 11=-1)."""
    flat = q_int8.ravel().astype(np.int8)
    pad = (-len(flat)) % 4
    if pad:
        flat = np.pad(flat, (0, pad), constant_values=0)
    codes = np.zeros_like(flat, dtype=np.uint8)
    codes[flat == 1] = 1
    codes[flat == -1] = 3
    codes = codes.reshape(-1, 4)
    packed = codes[:, 0] | (codes[:, 1] << 2) | (codes[:, 2] << 4) | (codes[:, 3] << 6)
    return packed.tobytes()


def export_wsptrn01(model: TernaryResCrnn8M, out_path: Path) -> None:
    """Export BN-fused FP32 conv1 + 2-bit packed ternary layers (`WSPTRN01`)."""
    model.eval()
    chunks: list[bytes] = [b"WSPTRN01"]

    def fuse_bn_conv1(cw: np.ndarray, cb: np.ndarray, bn: nn.BatchNorm2d) -> tuple[np.ndarray, np.ndarray]:
        bw = bn.weight.detach().cpu().numpy().astype(np.float32)
        bb = bn.bias.detach().cpu().numpy().astype(np.float32)
        bm = bn.running_mean.detach().cpu().numpy().astype(np.float32)
        bv = bn.running_var.detach().cpu().numpy().astype(np.float32)
        scale = bw / np.sqrt(bv + 1e-5)
        return (cw * scale[:, None, None, None]).astype(np.float32), ((cb - bm) * scale + bb).astype(np.float32)

    cw1 = model.conv1.weight.detach().cpu().numpy().astype(np.float32)
    cb1 = model.conv1.bias.detach().cpu().numpy().astype(np.float32)
    w1, b1 = fuse_bn_conv1(cw1, cb1, model.bn1)
    chunks.append(w1.ravel().tobytes())
    chunks.append(b1.ravel().tobytes())

    def pack_ternary_conv(tc: TernaryConv2d, bn: nn.BatchNorm2d) -> bytes:
        w = tc.weight.detach().cpu().float()
        _, q = quantize_ternary_per_row(w)
        s = w.view(w.size(0), -1).abs().mean(dim=1).clamp(min=1e-5).numpy().astype(np.float32)
        bw = bn.weight.detach().cpu().numpy().astype(np.float32)
        bb = bn.bias.detach().cpu().numpy().astype(np.float32)
        bm = bn.running_mean.detach().cpu().numpy().astype(np.float32)
        bv = bn.running_var.detach().cpu().numpy().astype(np.float32)
        bn_scale = bw / np.sqrt(bv + 1e-5)
        fused_scale = (s * bn_scale).astype(np.float32)
        fused_bias = (bb - bm * bn_scale).astype(np.float32)
        q_np = q.numpy().astype(np.int8)
        packed = pack_trits_2bit(q_np)
        return struct.pack("<I", len(packed)) + fused_scale.tobytes() + fused_bias.tobytes() + packed

    for res in (model.res1, model.res2, model.res3, model.res4):
        chunks.append(pack_ternary_conv(res.c1, res.b1))
        chunks.append(pack_ternary_conv(res.c2, res.b2))
        if res.skip_conv is not None and res.skip_bn is not None:
            chunks.append(pack_ternary_conv(res.skip_conv, res.skip_bn))

    chunks.append(pack_ternary_conv(model.conv5, model.bn5))

    def pack_ternary_mat(w: torch.Tensor, bias: torch.Tensor | None) -> bytes:
        wf = w.detach().cpu().float()
        _, q = quantize_ternary_per_row(wf)
        s = wf.view(wf.size(0), -1).abs().mean(dim=1).clamp(min=1e-5).numpy().astype(np.float32)
        packed = pack_trits_2bit(q.numpy().astype(np.int8))
        b_bytes = bias.detach().cpu().numpy().astype(np.float32).tobytes() if bias is not None else b""
        return struct.pack("<I", len(packed)) + s.tobytes() + b_bytes + packed

    for gru in (model.gru1_f, model.gru1_r, model.gru2_f, model.gru2_r):
        chunks.append(pack_ternary_mat(gru.w_ih, gru.b_ih))
        chunks.append(pack_ternary_mat(gru.w_hh, gru.b_hh))

    chunks.append(pack_ternary_mat(model.fc.weight, model.fc.bias))

    fd, tmp = tempfile.mkstemp(dir=str(out_path.parent), suffix=".tmp")
    os.close(fd)
    with open(tmp, "wb") as f:
        for ch in chunks:
            f.write(ch)
    os.replace(tmp, str(out_path))
    print(f"Exported packed 2-bit ternary {out_path} ({os.path.getsize(out_path) / 1e6:.2f} MB)")


@torch.no_grad()
def eval_val(model: nn.Module, vx: torch.Tensor, vgt: list[str], device: torch.device) -> float:
    model.eval()
    ci_ok = 0
    for i in range(0, len(vgt), 160):
        xb = vx[i : i + 160].to(device, dtype=torch.float32)
        logits = model(xb).permute(1, 0, 2).cpu().numpy()
        for j, gt in enumerate(vgt[i : i + 160]):
            pred = ctc_greedy_decode(logits[j])
            ga = "".join(c.lower() for c in gt if c.isascii() and c.isalnum())
            pa = "".join(c.lower() for c in pred if c.isascii() and c.isalnum())
            if ga == pa:
                ci_ok += 1
    return 100.0 * ci_ok / max(1, len(vgt))


def main() -> None:
    t0 = time.monotonic()
    seed_everything(44)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    iam_pqs = sorted(glob.glob("/home/kotalakishanreddy/.cache/huggingface/hub/datasets--priyank-m--IAM_words_text_recognition/snapshots/*/data/train-*.parquet"))
    if not iam_pqs:
        raise FileNotFoundError("IAM_train parquet not found in local cache")
    df_iam_all = pd.read_parquet(iam_pqs[0])
    df_iam_val = df_iam_all.iloc[-2000:]
    df_iam_tr = df_iam_all.iloc[:-2000].sample(n=16000, random_state=44)

    val_x_list, val_gt = [], []
    for _, r in df_iam_val.iterrows():
        gt = str(r["text"]).strip()
        if not encode_text(gt):
            continue
        b = r["image"]["bytes"] if isinstance(r["image"], dict) else r["image"]
        with Image.open(io.BytesIO(b)) as im:
            val_x_list.append(img_to_48x192(im))
        val_gt.append(gt)
    val_x = torch.from_numpy(np.stack(val_x_list)).unsqueeze(1)

    all_x: list[np.ndarray] = []
    all_y: list[list[int]] = []
    for _, r in df_iam_tr.iterrows():
        txt = str(r["text"]).strip()
        enc = encode_text(txt)
        if not enc or len(enc) > 30:
            continue
        b = r["image"]["bytes"] if isinstance(r["image"], dict) else r["image"]
        with Image.open(io.BytesIO(b)) as im:
            all_x.append(img_to_48x192(im))
        all_y.append(enc)
    print(f"Loaded IAM_train: +{len(all_x)}")

    for path, mr, rep, name in [
        (MJSYNTH_0, 5000, 1, "MJSynth_0"),
        (MJSYNTH_1, 5000, 1, "MJSynth_1"),
        (IIIT_TRAIN_PQ, 0, 2, "IIIT5K_train"),
        (IC13_TRAIN_PQ, 0, 2, "IC13_train"),
        (SVT_TRAIN_PQ, 0, 3, "SVT_train"),
        (IC15_TRAIN_PQ, 2500, 1, "IC15_train"),
        (CTW_TRAIN_PQ, 2000, 1, "CTW1500_train"),
        (SVHN_TRAIN_PQ, 4000, 1, "SVHN_train"),
    ]:
        xs, ys = load_pq(path, max_rows=mr, repeat=rep, seed=42)
        all_x.extend(xs)
        all_y.extend(ys)
        print(f"Loaded {name}: +{len(xs)} (total {len(all_x)})")

    mf_x, mf_y = gen_multifont(repeat=6)
    all_x.extend(mf_x)
    all_y.extend(mf_y)
    ed_x, ed_y = load_emnist_train(8000)
    all_x.extend(ed_x)
    all_y.extend(ed_y)
    print(f"Total train pool: {len(all_x)}")

    train_x = torch.from_numpy(np.stack(all_x)).unsqueeze(1).to(dtype=torch.float16)
    N = train_x.size(0)

    teacher = WspResSeCrnn15M().to(device)
    teacher.load_state_dict(torch.load(CKPT_15M, map_location=device, weights_only=True))
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    model = TernaryResCrnn8M().to(device)
    print(f"TernaryResCrnn8M params: {sum(p.numel() for p in model.parameters()):,}")
    best_val = -1.0
    if CKPT_TERNARY.exists():
        model.load_state_dict(torch.load(str(CKPT_TERNARY), map_location=device, weights_only=True))
        best_val = eval_val(model, val_x, val_gt, device)
        lr0 = 2.0e-4
        print(f"Resumed {CKPT_TERNARY} | IAM_val={best_val:.2f}%")
    else:
        lr0 = 1.5e-3

    num_epochs = 8
    opt = torch.optim.AdamW(model.parameters(), lr=lr0, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=num_epochs, eta_min=5e-5)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    scaler = torch.amp.GradScaler("cuda")
    bs = 128

    for ep in range(1, num_epochs + 1):
        if time.monotonic() - t0 > MAX_SECONDS:
            print(f"Time cap ({MAX_SECONDS}s) reached before ep {ep}")
            break
        model.train()
        perm = torch.randperm(N)
        ep_loss, steps, t_ep = 0.0, 0, time.monotonic()
        for start in range(0, N, bs):
            if time.monotonic() - t0 > MAX_SECONDS:
                break
            idx_cpu = perm[start : start + bs].tolist()
            xb = gpu_augment_15m(train_x[idx_cpu].to(device, dtype=torch.float32))
            targets, t_lens = [], []
            for ii in idx_cpu:
                y = all_y[ii]
                targets.extend(y)
                t_lens.append(len(y))
            targets_t = torch.tensor(targets, dtype=torch.long, device=device)
            t_lens_t = torch.tensor(t_lens, dtype=torch.long, device=device)

            with torch.no_grad(), torch.amp.autocast("cuda"):
                t_logits = teacher(xb)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                s_logits = model(xb)

            in_lens_t = torch.full((len(idx_cpu),), s_logits.size(0), dtype=torch.long, device=device)
            s_lp = F.log_softmax(s_logits.float(), dim=-1)
            loss_ctc = ctc(s_lp, targets_t, in_lens_t, t_lens_t)
            temp = 2.0
            t_p = F.softmax(t_logits.float() / temp, dim=-1)
            s_lp_t = F.log_softmax(s_logits.float() / temp, dim=-1)
            loss_kd = F.kl_div(s_lp_t, t_p, reduction="batchmean") * (temp * temp)
            loss = 0.65 * loss_ctc + 0.35 * loss_kd

            if torch.isfinite(loss):
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(opt)
                scaler.update()
                ep_loss += float(loss.item())
                steps += 1
        sched.step()
        val_acc = eval_val(model, val_x, val_gt, device)
        print(f"Ep {ep:2d} ({time.monotonic()-t_ep:.1f}s, tot {time.monotonic()-t0:.1f}s) | Loss={ep_loss/max(1,steps):.4f} | IAM_val={val_acc:.2f}%")
        if val_acc > best_val:
            best_val = val_acc
            atomic_torch_save(model.state_dict(), CKPT_TERNARY)

    if CKPT_TERNARY.exists():
        model.load_state_dict(torch.load(str(CKPT_TERNARY), map_location=device, weights_only=True))
    export_wsptrn01(model, OUT_TRN_WSP)
    print(f"Finished in {time.monotonic()-t0:.1f}s. Best IAM_val={best_val:.2f}%")


if __name__ == "__main__":
    main()
