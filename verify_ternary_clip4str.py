#!/usr/bin/env python3
"""Full CLIP4STR-L forward (visual AR + cross-modal AR + 1 refine), original vs ternary."""
import sys, types, importlib.util
sys.path.insert(0, "/tmp/opencode/pylibs")
import torch
import torch.nn as nn
from PIL import Image
import numpy as np

ROOT = "/tmp/opencode/CLIP4STR-src"
WSP = "/home/kotalakishanreddy/projects/test-opencode/ocr-weightspace"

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

def build(sd):
    clip_sd = {k[len("clip_model."):]: v for k, v in sd.items() if k.startswith("clip_model.")}
    clip_m = clipmodel.build_model(dict(clip_sd)).float().eval()
    def _trunc(m):
        if hasattr(m, "attn_mask") and m.attn_mask is not None:
            m.attn_mask = m.attn_mask[:16, :16]
    clip_m.transformer.apply(_trunc)
    def mk(prefix):
        dec = modules.Decoder(modules.DecoderLayer(768, 8, 3072, 0.0), 1, norm=nn.LayerNorm(768),
                              embed_dim=768, dropout=0.0, num_classes=95, charset_size=97, max_label_length=26)
        dec.load_state_dict({k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}); dec.eval()
        return dec
    return clip_m, mk("visual_decoder."), mk("cross_decoder.")

def cross_memory(clip_m, prev_logits, memory):
    probs = prev_logits.softmax(-1)
    captions, _ = tok.decode_fast(probs, charset_adapter=adapter)
    text_ids = clip_tokenize(captions, context_length=16)
    with torch.inference_mode():
        text_feat = clip_m.encode_text(text_ids, eot=False)
    return torch.cat([memory, text_feat], dim=1), captions

def full_forward(clip_m, vis, crs, img):
    with torch.inference_mode():
        memory = clip_m.encode_image(img, cls=False, projection=True)
        bs, num_steps = 1, 26
        vis_pos = vis.pos_queries[:, :num_steps].expand(bs, -1, -1)
        crs_pos = crs.pos_queries[:, :num_steps].expand(bs, -1, -1)
        content_mask = query_mask = torch.triu(torch.full((num_steps, num_steps), float("-inf")), 1)
        bos = torch.full((bs, 1), tok.bos_id, dtype=torch.long)
        tgt_in = torch.full((bs, num_steps), tok.pad_id, dtype=torch.long); tgt_in[:, 0] = tok.bos_id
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
        cmem, captions = cross_memory(clip_m, logits, memory)
        crs_num = logits.shape[1]
        cross_logits = []
        for i in range(crs_num):
            j = i + 1
            p_i, _ = crs(tgt_in[:, :j], cmem, tgt_query=crs_pos[:, i:j],
                         tgt_query_mask=query_mask[i:j, :j], content_mask=content_mask[:j, :j])
            cross_logits.append(p_i)
            if j < crs_num: tgt_in[:, j] = p_i.squeeze().argmax(-1)
        cross_logits = torch.cat(cross_logits, dim=1)
        # refine_iters=1 (cloze)
        query_mask[torch.triu(torch.ones(num_steps, num_steps, dtype=torch.bool), 2)] = 0
        tgt_in = torch.cat([bos, logits[:, :-1].argmax(-1)], dim=1)
        tgt_pad = ((tgt_in == tok.eos_id).cumsum(-1) > 0)
        logits, _ = vis(tgt_in, memory, tgt_query=vis_pos, tgt_query_mask=query_mask[:, :tgt_in.shape[1]],
                        content_mask=content_mask, content_key_padding_mask=tgt_pad)
        tgt_in = torch.cat([bos, cross_logits[:, :-1].argmax(-1)], dim=1)
        tgt_pad = ((tgt_in == tok.eos_id).cumsum(-1) > 0)
        cross_logits, _ = crs(tgt_in, cmem, tgt_query=crs_pos, tgt_query_mask=query_mask[:, :tgt_in.shape[1]],
                              content_mask=content_mask, content_key_padding_mask=tgt_pad)
    text, _ = tok.decode(cross_logits.softmax(-1))
    return text[0], captions[0], cross_logits

img = Image.open(f"{ROOT}/misc/test_image/image_1576.jpeg").convert("RGB").resize((224, 224), Image.BICUBIC)
x = torch.from_numpy(np.asarray(img, dtype="float32") / 255.0).permute(2, 0, 1).unsqueeze(0)
x = (x - 0.5) / 0.5

res = {}
for label, path in [("ORIGINAL", f"{WSP}/clip4str_large_3c9d881b88.pt"),
                    ("TERNARY", f"{WSP}/clip4str_large_ternary_dequant.pt")]:
    sd = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    clip_m, vis, crs = build(sd)
    text, caption, logits = full_forward(clip_m, vis, crs, x)
    res[label] = (text, logits)
    print(f"{label}: final={text!r} visual_caption_for_cross={caption!r}")
    del sd, clip_m, vis, crs

o_text, o_log = res["ORIGINAL"]; t_text, t_log = res["TERNARY"]
n = min(o_log.shape[1], t_log.shape[1])
cos = torch.nn.functional.cosine_similarity(o_log[:, :n].flatten(), t_log[:, :n].flatten(), dim=0)
agree = (o_log[:, :n].argmax(-1) == t_log[:, :n].argmax(-1)).float().mean()
print(f"final-logit cosine (first {n} steps): {cos:.4f}  argmax agreement: {agree:.2f}")
print("expected (repo README): 'Chicken'")
