"""Export a TinyGPT2 / TinyGPT2.1 weights file to ONNX.

Writes two files:
1. <out>.onnx      input_ids [B,T] -> logits [B,T,V]. No cache. Simple to use.
2. <out>_web.onnx  KV-cache layout for fast generation (same interface as tinygpt2_web.onnx):
     inputs:  input_ids [B,Tn] int64, cos/sin [Tn,32] float (RoPE for the new positions),
              attn_mask [B,1,Tn,Ttot] additive float (0 = keep, -inf = mask),
              past_key_i / past_value_i [B,Tp,4,64] for each layer i (Tp = 0 on the first call)
     outputs: logits [B,Tn,V], present_key_i / present_value_i [B,Ttot,4,64]

ONNX has no complex type, so RoPE is computed here with real cos/sin instead of the model's complex buffer.

Example:
    python scripts/export_onnx.py --weights tinygpt/weights/tinygpt2_1_chat.pth --out tinygpt/weights/tinygpt2_1_chat
"""
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tinygpt import TinyGPT2, TinyGPT2Config


def rope_real(x, cos, sin):
    """Same rotation as layers.apply_rotary_emb: pairs (x[2i], x[2i+1]) rotated as complex numbers."""
    x = x.reshape(*x.shape[:-1], -1, 2)
    a, b = x[..., 0], x[..., 1]
    c, s = cos[None, :, None, :], sin[None, :, None, :]
    return torch.stack([a * c - b * s, a * s + b * c], dim=-1).flatten(-2)


class WebWrapper(nn.Module):
    """KV-cache forward pass with explicit RoPE tables and attention mask."""

    def __init__(self, model):
        super().__init__()
        self.m = model
        cfg = model.config
        self.H, self.G, self.D = cfg.n_head, cfg.gqa_kv_head, cfg.n_embd // cfg.n_head

    def forward(self, input_ids, cos, sin, attn_mask, *past):
        H, G, D = self.H, self.G, self.D
        x = self.m.token_embedding(input_ids)
        B, T, C = x.shape
        presents = []
        for i, blk in enumerate(self.m.blocks):
            attn = blk.attn
            h = blk.ln1(x)
            q = rope_real(attn.q_proj(h).view(B, T, H, D), cos, sin)
            k = rope_real(attn.k_proj(h).view(B, T, G, D), cos, sin)
            v = attn.v_proj(h).view(B, T, G, D)
            k = torch.cat([past[2 * i], k], dim=1)
            v = torch.cat([past[2 * i + 1], v], dim=1)
            presents += [k, v]
            kk = k.repeat_interleave(H // G, dim=2).transpose(1, 2)
            vv = v.repeat_interleave(H // G, dim=2).transpose(1, 2)
            o = F.scaled_dot_product_attention(q.transpose(1, 2), kk, vv, attn_mask=attn_mask)
            x = x + attn.out_proj(o.transpose(1, 2).reshape(B, T, C))
            x = x + blk.ffwd(blk.ln2(x))
        return (self.m.lm_head(self.m.ln_f(x)), *presents)


class SimpleWrapper(nn.Module):
    """No cache: RoPE tables and the causal mask are built inside the graph."""

    def __init__(self, model):
        super().__init__()
        self.web = WebWrapper(model)
        self.n_layer = model.config.n_layer
        self.register_buffer("cos_t", model.freqs_cis.real.contiguous())
        self.register_buffer("sin_t", model.freqs_cis.imag.contiguous())

    def forward(self, input_ids):
        B, T = input_ids.shape
        mask = torch.full((T, T), float("-inf")).triu(1)[None, None]
        empty = torch.zeros(B, 0, self.web.G, self.web.D)
        return self.web(input_ids, self.cos_t[:T], self.sin_t[:T], mask, *([empty] * (2 * self.n_layer)))[0]


def load_tinygpt2(path):
    model = TinyGPT2(TinyGPT2Config())
    sd = torch.load(path, map_location="cpu", weights_only=False)
    sd = sd.get("model_state_dict", sd)
    model.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in sd.items()})
    return model.eval().float()


def export(model, out):
    cfg = model.config
    L, G, D = cfg.n_layer, cfg.gqa_kv_head, cfg.n_embd // cfg.n_head
    # New wrappers start in training mode, and torch.onnx.export restores that mode on the whole module tree
    # after exporting. Keep them in eval mode, or the model is left with dropout switched on.
    with torch.no_grad():
        ids = torch.randint(0, 50000, (1, 5))
        torch.onnx.export(SimpleWrapper(model).eval(), (ids,), out + ".onnx", opset_version=17, dynamo=False,
                          input_names=["input_ids"], output_names=["logits"],
                          dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "logits": {0: "batch", 1: "seq"}})
        print("Wrote", out + ".onnx")

        # Trace with a non-empty cache so every axis is traced as dynamic.
        Tp, Tn = 3, 5
        fc = model.freqs_cis[Tp:Tp + Tn]
        mask = torch.zeros(1, 1, Tn, Tp + Tn)
        past = [torch.zeros(1, Tp, G, D) for _ in range(2 * L)]
        names_in = ["input_ids", "cos", "sin", "attn_mask"] + [f"past_{kv}_{i}" for i in range(L) for kv in ("key", "value")]
        names_out = ["logits"] + [f"present_{kv}_{i}" for i in range(L) for kv in ("key", "value")]
        dyn = {"input_ids": {0: "batch", 1: "seq_new"}, "cos": {0: "seq_new"}, "sin": {0: "seq_new"},
               "attn_mask": {0: "batch", 2: "seq_new", 3: "seq_total"}, "logits": {0: "batch", 1: "seq_new"}}
        dyn.update({n: {0: "batch", 1: "seq_past"} for n in names_in[4:]})
        dyn.update({n: {0: "batch", 1: "seq_total"} for n in names_out[1:]})
        torch.onnx.export(WebWrapper(model).eval(), (ids, fc.real.contiguous(), fc.imag.contiguous(), mask, *past),
                          out + "_web.onnx", opset_version=17, dynamo=False,
                          input_names=names_in, output_names=names_out, dynamic_axes=dyn)
        print("Wrote", out + "_web.onnx")


def verify(model, out):
    """Check both files against PyTorch with onnxruntime."""
    import onnxruntime as ort

    ids = list(range(100, 120))
    model.eval()
    with torch.no_grad():
        ref = model(torch.tensor([ids]))[0].numpy()

    simple = ort.InferenceSession(out + ".onnx", providers=["CPUExecutionProvider"])
    diff = np.abs(simple.run(None, {"input_ids": np.array([ids], np.int64)})[0] - ref).max()
    print(f"{out}.onnx: max logit difference vs PyTorch = {diff:.2e}")

    # Web model: prefill the first half, then feed the rest one token at a time through the cache.
    web = ort.InferenceSession(out + "_web.onnx", providers=["CPUExecutionProvider"])
    fc = model.freqs_cis.numpy()
    cos, sin = fc.real.astype(np.float32), fc.imag.astype(np.float32)
    L = model.config.n_layer
    past = {f"past_{kv}_{i}": np.zeros((1, 0, model.config.gqa_kv_head, 64), np.float32)
            for i in range(L) for kv in ("key", "value")}
    pos, logits = 0, []
    for chunk in [ids[:10]] + [[t] for t in ids[10:]]:
        Tn, Tt = len(chunk), pos + len(chunk)
        mask = np.triu(np.full((Tn, Tt), -np.inf, np.float32), k=pos + 1)[None, None]
        res = web.run(None, {"input_ids": np.array([chunk], np.int64), "cos": cos[pos:Tt], "sin": sin[pos:Tt],
                             "attn_mask": mask, **past})
        past = {f"past_{kv}_{i}": res[1 + 2 * i + j] for i in range(L) for j, kv in enumerate(("key", "value"))}
        logits.append(res[0])
        pos = Tt
    diff = np.abs(np.concatenate(logits, axis=1) - ref).max()
    print(f"{out}_web.onnx: max logit difference vs PyTorch (with KV cache) = {diff:.2e}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Export TinyGPT2 / TinyGPT2.1 weights to ONNX")
    ap.add_argument("--weights", required=True, help="Path to a .pth weights file or training checkpoint")
    ap.add_argument("--out", required=True, help="Output path without extension")
    ap.add_argument("--no_verify", action="store_true", help="Skip the onnxruntime check")
    args = ap.parse_args()

    model = load_tinygpt2(args.weights)
    export(model, args.out)
    if not args.no_verify:
        verify(model, args.out)
