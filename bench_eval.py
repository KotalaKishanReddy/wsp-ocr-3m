#!/usr/bin/env python3
"""Evaluate CLIP4STR-L original vs ternary alias on STR benchmarks (PARSeq lmdb).

Protocol follows VamosC/CLIP4STR _eval_step: Resize 224x224 bicubic, CLIP
mean/std normalize, tok.decode, CharsetAdapter (lowercase 36-char) applied to
both prediction and GT, word accuracy + 1-NED on adapted text.
"""
import sys, types, importlib.util, argparse, io, json, time
sys.path.insert(0, "/tmp/opencode/pylibs")
import torch
import torch.nn as nn
from PIL import Image
import numpy as np
import lmdb
from nltk import edit_distance

ROOT = "/tmp/opencode/CLIP4STR-src"
WSP = "/home/kotalakishanreddy/projects/test-opencode/ocr-weightspace"
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
BENCH = ["IIIT5k", "IC13_1015", "SVT", "IC15_1811", "SVTP", "CUTE80"]


def load_spec(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod)
    return mod


timm = types.ModuleType("timm"); timm_models = types.ModuleType("timm.models")
helpers = types.ModuleType("timm.models.helpers")
def named_apply(fn, module, name=""):
    for cn, child in module.named_children():
        named_apply(fn, child, f"{name}.{cn}" if name else cn)
    fn(module, name); return module
helpers.named_apply = named_apply
sys.modules.update({"timm": timm, "timm.models": timm_models, "timm.models.helpers": helpers})
utils_stub = types.ModuleType("strhub.models.utils")
def init_weights(module, name="", exclude=()):
    if any(map(name.startswith, exclude)): return
    if isinstance(module, nn.Linear):
        nn.init.trunc_normal_(module.weight, std=.02)
        if module.bias is not None: nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.trunc_normal_(module.weight, std=.02)
utils_stub.init_weights = init_weights
for n in ["strhub", "strhub.models"]:
    m = types.ModuleType(n); m.__path__ = []; sys.modules[n] = m
sys.modules["strhub.models.utils"] = utils_stub

modules = load_spec("strhub.models.vl_str.modules", f"{ROOT}/strhub/models/vl_str/modules.py")
clipmodel = load_spec("clipmodel", f"{ROOT}/strhub/clip/model.py")
data_utils = load_spec("data_utils", f"{ROOT}/strhub/data/utils.py")
simple_tok = load_spec("simple_tokenizer", f"{ROOT}/strhub/clip/simple_tokenizer.py")

CHARSET = '0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~'
tok = data_utils.Tokenizer(CHARSET)
adapter = data_utils.CharsetAdapter('0123456789abcdefghijklmnopqrstuvwxyz')
bpe = simple_tok.SimpleTokenizer()


def clip_tokenize(texts, context_length=16):
    if isinstance(texts, str): texts = [texts]
    sot = bpe.encoder["<|startoftext|>"]; eot = bpe.encoder["<|endoftext|>"]
    out = []
    for t in texts:
        ids = [sot] + bpe.encode(t)[:context_length - 2] + [eot]
        out.append(ids + [0] * (context_length - len(ids)))
    return torch.tensor(out)


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def build(sd):
    clip_sd = {k[len("clip_model."):]: v for k, v in sd.items() if k.startswith("clip_model.")}
    clip_m = clipmodel.build_model(dict(clip_sd)).float().eval().to(DEVICE)
    def _trunc(m):
        if hasattr(m, "attn_mask") and m.attn_mask is not None:
            m.attn_mask = m.attn_mask[:16, :16]
    clip_m.transformer.apply(_trunc)
    def mk(prefix):
        dec = modules.Decoder(modules.DecoderLayer(768, 8, 3072, 0.0), 1, norm=nn.LayerNorm(768),
                              embed_dim=768, dropout=0.0, num_classes=95, charset_size=97, max_label_length=26)
        dec.load_state_dict({k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}); dec.eval()
        return dec.to(DEVICE)
    return clip_m, mk("visual_decoder."), mk("cross_decoder.")


def full_forward(clip_m, vis, crs, img):
    bs = img.shape[0]
    with torch.inference_mode():
        memory = clip_m.encode_image(img, cls=False, projection=True)
        num_steps = 26
        vis_pos = vis.pos_queries[:, :num_steps].expand(bs, -1, -1)
        crs_pos = crs.pos_queries[:, :num_steps].expand(bs, -1, -1)
        content_mask = query_mask = torch.triu(torch.full((num_steps, num_steps), float("-inf"), device=DEVICE), 1)
        bos = torch.full((bs, 1), tok.bos_id, dtype=torch.long, device=DEVICE)
        tgt_in = torch.full((bs, num_steps), tok.pad_id, dtype=torch.long, device=DEVICE); tgt_in[:, 0] = tok.bos_id
        logits = []
        for i in range(num_steps):
            j = i + 1
            p_i, _ = vis(tgt_in[:, :j], memory, tgt_query=vis_pos[:, i:j],
                         tgt_query_mask=query_mask[i:j, :j], content_mask=content_mask[:j, :j])
            logits.append(p_i)
            if j < num_steps:
                tgt_in[:, j] = p_i.squeeze().argmax(-1)
                if (tgt_in == tok.eos_id).any(dim=-1).all(): break
        logits = torch.cat(logits, dim=1)
        probs = logits.softmax(-1)
        captions, _ = tok.decode_fast(probs, charset_adapter=adapter)
        text_feat = clip_m.encode_text(clip_tokenize(captions, 16).to(DEVICE), eot=False)
        cmem = torch.cat([memory, text_feat], dim=1)
        crs_num = logits.shape[1]
        cross_logits = []
        for i in range(crs_num):
            j = i + 1
            p_i, _ = crs(tgt_in[:, :j], cmem, tgt_query=crs_pos[:, i:j],
                         tgt_query_mask=query_mask[i:j, :j], content_mask=content_mask[:j, :j])
            cross_logits.append(p_i)
            if j < crs_num: tgt_in[:, j] = p_i.squeeze().argmax(-1)
        cross_logits = torch.cat(cross_logits, dim=1)
        query_mask[torch.triu(torch.ones(num_steps, num_steps, dtype=torch.bool, device=DEVICE), 2)] = 0
        tgt_in = torch.cat([bos, logits[:, :-1].argmax(-1)], dim=1)
        tgt_pad = ((tgt_in == tok.eos_id).cumsum(-1) > 0)
        logits, _ = vis(tgt_in, memory, tgt_query=vis_pos, tgt_query_mask=query_mask[:, :tgt_in.shape[1]],
                        content_mask=content_mask, content_key_padding_mask=tgt_pad)
        tgt_in = torch.cat([bos, cross_logits[:, :-1].argmax(-1)], dim=1)
        tgt_pad = ((tgt_in == tok.eos_id).cumsum(-1) > 0)
        cross_logits, _ = crs(tgt_in, cmem, tgt_query=crs_pos, tgt_query_mask=query_mask[:, :tgt_in.shape[1]],
                              content_mask=content_mask, content_key_padding_mask=tgt_pad)
    texts, _ = tok.decode(cross_logits.softmax(-1))
    return texts


def load_bench(name, data_root):
    env = lmdb.open(f"{data_root}/{name}", readonly=True, lock=False, readahead=False, meminit=False)
    items = []
    with env.begin(write=False) as txn:
        n = int(txn.get(b"num-samples").decode())
        for i in range(1, n + 1):
            items.append((txn.get(f"image-{i:09d}".encode()), txn.get(f"label-{i:09d}".encode()).decode()))
    env.close()
    return items


def prep_batch(raw_imgs):
    xs = []
    for b in raw_imgs:
        im = Image.open(io.BytesIO(b)).convert("RGB").resize((224, 224), Image.BICUBIC)
        xs.append(torch.from_numpy(np.asarray(im, dtype="float32") / 255.0).permute(2, 0, 1))
    x = torch.stack(xs).to(DEVICE)
    return (x - MEAN.to(DEVICE)) / STD.to(DEVICE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/tmp/opencode/str_bench")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--benchmarks", default=",".join(BENCH))
    ap.add_argument("--out", default=f"{WSP}/ocr_ternary_clip4str_l.bench.json")
    args = ap.parse_args()
    if DEVICE == "cpu":
        torch.set_num_threads(16)
    print("device:", DEVICE, flush=True)

    _spec = importlib.util.spec_from_file_location("tz", f"{WSP}/ternarize_clip4str.py")
    tz = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(tz)
    orig_sd = torch.load(f"{WSP}/clip4str_large_3c9d881b88.pt", map_location="cpu", weights_only=False)["state_dict"]

    def ternary_sd(sd):
        out = dict(sd)
        for k, v in sd.items():
            if tz.is_target(k, v) and tz.in_scope(k, "textdec"):
                q, alpha = tz.ternarize_rowwise(v.float(), 0.7)
                out[k] = alpha * q.float()
        return out

    models = [("ORIGINAL", orig_sd), ("TERNARY", ternary_sd(orig_sd))]
    del orig_sd
    results = {}
    if True:
        try:
            with open(args.out) as f: results = json.load(f)
        except Exception: results = {}

    for bench in args.benchmarks.split(","):
        items = load_bench(bench, args.data_root)
        if args.limit: items = items[:args.limit]
        print(f"{bench}: n={len(items)}", flush=True)
        for label, path in models:
            t0 = time.time()
            clip_m, vis, crs = build(path)
            correct = 0; ned_sum = 0.0
            for s in range(0, len(items), args.batch):
                chunk = items[s:s + args.batch]
                preds = full_forward(clip_m, vis, crs, prep_batch([c[0] for c in chunk]))
                for pred_raw, (_, gt_raw) in zip(preds, chunk):
                    pred = adapter(pred_raw); gt = adapter(gt_raw)
                    correct += int(pred == gt)
                    ned_sum += edit_distance(pred, gt) / max(len(pred), len(gt), 1)
            acc = correct / len(items); ned = 1 - ned_sum / len(items)
            dt = time.time() - t0
            results.setdefault(bench, {})[label] = {"n": len(items), "correct": correct,
                "word_acc": acc, "one_minus_ned": ned, "seconds": round(dt, 1)}
            print(f"  {label}: acc={acc*100:.2f}% 1-NED={ned*100:.2f}% ({correct}/{len(items)}) {dt:.0f}s", flush=True)
            with open(args.out, "w") as f: json.dump(results, f, indent=1)
            del clip_m, vis, crs
    print("saved", args.out)


if __name__ == "__main__":
    main()
