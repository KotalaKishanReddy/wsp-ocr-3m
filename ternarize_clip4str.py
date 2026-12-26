#!/usr/bin/env python3
"""Build a ternary-weight alias of a CLIP4STR checkpoint by post-training quantization.

Rule (per output row of each 2D transformer matrix):
    delta = 0.7 * mean(|w|);  q = sign(w) if |w| > delta else 0;  alpha = mean(|w| where q != 0)
    dequantized w' = alpha * q,  q in {-1, 0, +1}

Kept float32: embeddings/token tables, output heads, alignment projections,
positional embeddings, norms, biases, conv patch-embed, scalars.
Default scope is text+decoders only: ternarizing the ViT visual tower collapses
recognition (full-scope measured 'S' vs original 'Chickes' on misc/test_image;
see verify output in repo history). Use --scope full to override.
Outputs: packed 2-bit .wspt alias + dequantized drop-in checkpoint + manifest.
"""
import argparse, hashlib, json, sys
from collections import OrderedDict

import torch

EXCLUDE_SUBSTR = ("token_embedding", "text_embed", "embedding.weight",
                  "head.weight", "cls.weight", "positional_embedding",
                  "visual.proj", "text_projection", "logit_scale")
INCLUDE_HINTS = ("in_proj_weight", "out_proj.weight", "c_fc.weight", "c_proj.weight",
                 "fc1.weight", "fc2.weight", "linear1.weight", "linear2.weight",
                 ".attn.", ".mlp.")


def is_target(name, t):
    if t.ndim != 2 or not t.is_floating_point() or t.numel() < 4096:
        return False
    if any(s in name for s in EXCLUDE_SUBSTR):
        return False
    return any(h in name for h in INCLUDE_HINTS)


def in_scope(name, scope):
    if scope == "full":
        return True
    return name.startswith(("clip_model.transformer.", "visual_decoder.", "cross_decoder."))


def ternarize_rowwise(w, factor=0.7):
    aw = w.abs()
    delta = factor * aw.mean(dim=1, keepdim=True)
    q = torch.where(aw > delta, torch.sign(w), torch.zeros_like(w))
    mask = q != 0
    denom = mask.sum(dim=1, keepdim=True).clamp(min=1)
    alpha = (aw * mask).sum(dim=1, keepdim=True) / denom
    return q.to(torch.int8), alpha.to(torch.float32)


def pack2bit(q):
    v = (q.flatten().to(torch.int32) + 1).clamp(0, 3)  # -1,0,+1 -> 0,1,2
    pad = (-v.numel()) % 4
    if pad:
        v = torch.cat([v, torch.zeros(pad, dtype=torch.int32)])
    v = v.view(-1, 4)
    byte = v[:, 0] | (v[:, 1] << 2) | (v[:, 2] << 4) | (v[:, 3] << 6)
    return byte.to(torch.uint8)


def unpack2bit(packed, numel):
    b = packed.to(torch.int32)
    v = torch.stack([b & 3, (b >> 2) & 3, (b >> 4) & 3, (b >> 6) & 3], dim=1).flatten()
    return (v[:numel] - 1).to(torch.int8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--packed-out", default="ocr_ternary_clip4str_l.wspt")
    ap.add_argument("--dequant-out", default="clip4str_large_ternary_dequant.pt")
    ap.add_argument("--manifest", default="ocr_ternary_clip4str_l.manifest.txt")
    ap.add_argument("--threshold-factor", type=float, default=0.7)
    ap.add_argument("--scope", choices=["textdec", "full"], default="textdec")
    args = ap.parse_args()

    digest = hashlib.sha256()
    with open(args.checkpoint, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            digest.update(chunk)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        sd, container = ckpt["state_dict"], "lightning"
    else:
        sd, container = ckpt, "plain_state_dict"
    print(f"container={container} tensors={len(sd)}")

    packed, scales, shapes, kept = {}, {}, {}, OrderedDict()
    dequant_sd = OrderedDict()
    stats, tot_params, tot_q, tot_sparse = [], 0, 0, 0

    for name, t in sd.items():
        tot_params += t.numel()
        if is_target(name, t) and in_scope(name, args.scope):
            q, alpha = ternarize_rowwise(t.float(), args.threshold_factor)
            dq = alpha * q.float()
            packed[name] = pack2bit(q)
            scales[name], shapes[name] = alpha, tuple(t.shape)
            dequant_sd[name] = dq
            cos = torch.nn.functional.cosine_similarity(t.float().flatten(), dq.flatten(), dim=0).item()
            rel = ((t.float() - dq) ** 2).mean().item() / max((t.float() ** 2).mean().item(), 1e-30)
            nz = int((q != 0).sum())
            stats.append((name, t.numel(), nz / q.numel(), cos, rel))
            tot_q += t.numel(); tot_sparse += int((q == 0).sum())
            # round-trip self-check on first tensor only (cheap, catches pack bugs)
            if len(packed) == 1 and not torch.equal(unpack2bit(packed[name], t.numel()), q.flatten()):
                sys.exit("pack2bit round-trip FAILED")
        else:
            kept[name] = t
            dequant_sd[name] = t

    alias = {"format": "ternary-packing-v2", "container": container,
             "source_sha256": digest.hexdigest(), "scope": args.scope,
             "threshold_factor": args.threshold_factor,
             "packed": packed, "scales": scales, "shapes": shapes,
             "float_tensors": kept}
    torch.save(alias, args.packed_out)

    if container == "lightning":
        out = dict(ckpt); out["state_dict"] = dequant_sd
    else:
        out = dequant_sd
    torch.save(out, args.dequant_out)

    packed_bytes = sum(v.numel() for v in packed.values())
    kept_bytes = sum(v.numel() * v.element_size() for v in kept.values() if hasattr(v, "element_size"))
    lines = [f"source: {args.checkpoint} sha256={digest.hexdigest()}",
             f"container: {container}  scope={args.scope}  threshold_factor={args.threshold_factor}",
             f"total_params: {tot_params}  ternarized: {tot_q} ({tot_q/tot_params:.1%})  "
             f"zero_fraction_of_ternarized: {tot_sparse/max(tot_q,1):.1%}",
             f"packed_bytes(2bit): {packed_bytes}  kept_float_bytes: {kept_bytes}",
             "", "name numel nonzero_frac cos rel_mse"]
    lines += [f"{n} {c} {z:.3f} {cos:.4f} {rel:.4f}" for n, c, z, cos, rel in stats]
    with open(args.manifest, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"ternarized {len(stats)} tensors, {tot_q} params, zero={tot_sparse/max(tot_q,1):.1%}")
    print("\n".join(lines[:6]))


if __name__ == "__main__":
    main()
