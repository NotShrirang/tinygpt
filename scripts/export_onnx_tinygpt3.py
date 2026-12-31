"""Export TinyGPT3 release weights to ONNX for the browser (onnxruntime-web) and CPU.

Writes:
1. <out>_fp32.onnx  full precision (about 1.5 GB). Used to check the export.
2. <out>.onnx       4-bit weights (MatMulNBits) and an 8-bit embedding table. This is the web file.

Interface (batch 1). Feed the prompt in pieces of at most 32 tokens, then one token at a time:
  inputs:  input_ids [1, T] int64, T <= 32
           cos, sin [T, 32] float           RoPE tables for the new positions (rotate the first 64 dims)
           attn_mask [1, 1, T, P + T] float additive mask (0 = keep, -1e4 = mask), P = tokens seen so far
           for each attention layer i:  past_key_i, past_value_i  [1, 2, P, 256]
           for each DeltaNet layer i:   past_conv_i [1, 4608, 3], past_state_i [1, 12, 128, 128]
  outputs: logits [1, V] for the last new token, then present_* with the same layout as the past_* inputs.
On the first call P = 0 and the conv and state inputs are zeros.

The Gated DeltaNet piece of up to 32 tokens is solved in closed form. The inverse of (I + M), with M
strictly lower triangular, is the product (I - M)(I + M^2)(I + M^4)(I + M^8)(I + M^16). That is exact
for 32 tokens or fewer and needs only matrix products, which every ONNX runtime has.

Example:
    python scripts/export_onnx_tinygpt3.py --weights tinygpt/weights/tinygpt3_369m_dpo.pt --out tinygpt/weights/tinygpt3_369m_dpo
"""
import argparse
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tinygpt.tinygpt3 import TinyGPT3, rope_cos_sin

PIECE = 32  # max tokens per call


def rms(x, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def zc_norm(norm, x):
    """ZeroCenteredRMSNorm written out, because opset 17 has no RMSNorm op."""
    return rms(x, norm.eps) * (1.0 + norm.weight)


def l2norm(x, eps=1e-6):
    return x / x.pow(2).sum(-1, keepdim=True).sqrt().clamp_min(eps)


def partial_rope(x, cos, sin, r):
    """x: (B, H, T, D). NeoX half rotation of the first r dims, cos/sin: (T, r/2)."""
    xr, xp = x[..., :r], x[..., r:]
    x1, x2 = xr[..., : r // 2], xr[..., r // 2:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos, xp], dim=-1)


class Web3Wrapper(nn.Module):
    """One call of the model with explicit caches. Same math as TinyGPT3 with the torch backend."""

    def __init__(self, model, int8_embedding=True):
        super().__init__()
        cfg = model.config
        self.cfg, self.kinds = cfg, cfg.layer_types()
        self.blocks = model.blocks
        self.norm_f = model.norm_f
        w = model.tok_emb.weight.detach().float()
        if int8_embedding:  # per-row symmetric int8: 4x smaller, error well below the 4-bit matmuls
            scale = w.abs().amax(1, keepdim=True).clamp_min(1e-8) / 127
            self.register_buffer("emb_q", torch.round(w / scale).to(torch.int8))
            self.register_buffer("emb_s", scale)
        else:
            self.register_buffer("emb_f", w)
        self.int8_embedding = int8_embedding
        self.register_buffer("lm_w", w.t().contiguous())  # its own copy so it can be quantized as a matmul
        # Fuse the DeltaNet input projections and the three convolutions into one each.
        for blk in self.blocks:
            if blk.kind == "attn":
                continue
            m = blk.mixer
            blk.register_buffer("w_in", torch.cat([m.q_proj.weight, m.k_proj.weight, m.v_proj.weight,
                                                   m.g_proj.weight, m.a_proj.weight, m.b_proj.weight]).detach().float())
            blk.register_buffer("w_conv", torch.cat([m.q_conv1d.weight, m.k_conv1d.weight,
                                                     m.v_conv1d.weight]).detach().float())

    def embed(self, ids):
        if self.int8_embedding:
            return self.emb_q[ids].float() * self.emb_s[ids]
        return self.emb_f[ids]

    def attn(self, blk, h, cos, sin, mask, pk, pv):
        m, cfg = blk.mixer, self.cfg
        B, T, _ = h.shape
        H, G, D = cfg.n_head, cfg.n_kv_head, cfg.head_dim
        q, gate, k, v = m.qkv(h).split([H * D, H * D, G * D, G * D], dim=-1)
        q = rms(q.view(B, T, H, D), m.q_norm.eps) * m.q_norm.weight
        k = rms(k.view(B, T, G, D), m.k_norm.eps) * m.k_norm.weight
        q = partial_rope(q.transpose(1, 2), cos, sin, cfg.rope_dim)
        k = torch.cat([pk, partial_rope(k.transpose(1, 2), cos, sin, cfg.rope_dim)], dim=2)
        v = torch.cat([pv, v.view(B, T, G, D).transpose(1, 2)], dim=2)
        kk, vv = k.repeat_interleave(H // G, dim=1), v.repeat_interleave(H // G, dim=1)
        att = torch.softmax(q @ kk.transpose(-1, -2) * D ** -0.5 + mask, dim=-1)
        y = (att @ vv).transpose(1, 2).reshape(B, T, H * D) * torch.sigmoid(gate)
        return m.o_proj(y), k, v

    def gdn(self, blk, h, conv, S):
        m = blk.mixer
        B, T, _ = h.shape
        H, K, Vd = m.num_heads, m.head_k_dim, m.head_v_dim
        kd, vd = m.key_dim, m.value_dim
        q, k, v, gt, a, b = (h @ blk.w_in.t()).split([kd, kd, vd, vd, H, H], dim=-1)
        x = torch.cat([conv, torch.cat([q, k, v], dim=-1).transpose(1, 2)], dim=2)  # (B, 2kd+vd, 3+T)
        new_conv = x[:, :, -(m.conv_size - 1):]
        y = F.silu(F.conv1d(x, blk.w_conv, groups=x.size(1))).transpose(1, 2)
        q, k, v = y.split([kd, kd, vd], dim=-1)
        q = l2norm(q.reshape(B, T, H, K)).transpose(1, 2) * K ** -0.5               # (B, H, T, K)
        k = l2norm(k.reshape(B, T, H, K)).transpose(1, 2)
        v = v.reshape(B, T, H, Vd).transpose(1, 2)
        beta = torch.sigmoid(b).transpose(1, 2)                                    # (B, H, T)
        g = (-m.A_log.exp() * F.softplus(a + m.dt_bias)).transpose(1, 2)

        gc = g.cumsum(-1)
        ones = torch.ones_like(gc[0, 0])[:, None] * torch.ones_like(gc[0, 0])[None, :]  # (T, T)
        causal, lower = ones.tril(), ones.tril(-1)
        eye = causal - lower
        diff = gc[..., :, None] - gc[..., None, :]
        decay = torch.exp(diff * causal - (1 - causal) * 1e4) * causal  # exp(gc_i - gc_j) for j <= i, else 0
        k_beta, v_beta = k * beta[..., None], v * beta[..., None]
        X = -(k_beta @ k.transpose(-1, -2)) * decay * lower
        Tm, P = eye + X, X
        for _ in range(4):  # (I + X)(I + X^2)(I + X^4)(I + X^8)(I + X^16) = (I + M)^-1 when T <= 32
            P = P @ P
            Tm = Tm @ (eye + P)
        u = Tm @ v_beta
        w = Tm @ (k_beta * gc.exp()[..., None])
        v_new = u - w @ S
        o = (q * gc.exp()[..., None]) @ S + ((q @ k.transpose(-1, -2)) * decay) @ v_new
        last = gc[..., -1:]
        S = S * last.exp()[..., None] + (k * (last - gc).exp()[..., None]).transpose(-1, -2) @ v_new
        o = o.transpose(1, 2)                                                       # (B, T, H, V)
        o = m.o_norm(o, gt.view(B, T, H, Vd))
        return m.o_proj(o.reshape(B, T, H * Vd)), new_conv, S

    def forward(self, input_ids, cos, sin, attn_mask, *past):
        x = self.embed(input_ids)
        presents, j = [], 0
        for blk in self.blocks:
            h = zc_norm(blk.norm1, x)
            if blk.kind == "attn":
                h, a, b = self.attn(blk, h, cos, sin, attn_mask, past[j], past[j + 1])
            else:
                h, a, b = self.gdn(blk, h, past[j], past[j + 1])
            presents += [a, b]
            j += 2
            x = x + h
            x = x + blk.mlp(zc_norm(blk.norm2, x))
        logits = zc_norm(self.norm_f, x[:, -1]) @ self.lm_w
        return (logits, *presents)


def io_names(kinds):
    ins, outs = ["input_ids", "cos", "sin", "attn_mask"], ["logits"]
    for i, kind in enumerate(kinds):
        parts = ("key", "value") if kind == "attn" else ("conv", "state")
        ins += [f"past_{p}_{i}" for p in parts]
        outs += [f"present_{p}_{i}" for p in parts]
    return ins, outs


def empty_past(cfg, P=0, kinds=None):
    past = []
    for kind in kinds or cfg.layer_types():
        if kind == "attn":
            past += [torch.zeros(1, cfg.n_kv_head, P, cfg.head_dim)] * 2
        else:
            d = cfg.gdn_heads * cfg.gdn_head_dim
            past += [torch.zeros(1, 3 * d, 3), torch.zeros(1, cfg.gdn_heads, cfg.gdn_head_dim, cfg.gdn_head_dim)]
    return past


def call_inputs(cfg, ids, pos):
    """cos, sin and mask for new tokens `ids` at positions pos .. pos + len(ids) - 1."""
    T = len(ids)
    cos, sin = rope_cos_sin(torch.arange(pos, pos + T), cfg.rope_dim, cfg.rope_theta)
    mask = torch.triu(torch.full((T, pos + T), -1e4), diagonal=pos + 1)[None, None]
    return torch.tensor([ids]), cos, sin, mask


def export(wrapper, path):
    cfg = wrapper.cfg
    ins, outs = io_names(wrapper.kinds)
    ids, cos, sin, mask = call_inputs(cfg, list(range(100, 105)), 3)
    past = empty_past(cfg, P=3)
    dyn = {"input_ids": {1: "T"}, "cos": {0: "T"}, "sin": {0: "T"}, "attn_mask": {2: "T", 3: "P_plus_T"}}
    for n in ins[4:]:
        if "key" in n or "value" in n:
            dyn[n] = {2: "P"}
    for n in outs[1:]:
        if "key" in n or "value" in n:
            dyn[n] = {2: "P_plus_T"}
    with torch.no_grad():
        torch.onnx.export(wrapper.eval(), (ids, cos, sin, mask, *past), path, opset_version=17, dynamo=False,
                          input_names=ins, output_names=outs, dynamic_axes=dyn)
    print(f"Wrote {path} ({os.path.getsize(path) / 1e6:.0f} MB)")


def quantize(src, dst, block_size=32):
    import onnx
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer, DefaultWeightOnlyQuantConfig

    cfg = DefaultWeightOnlyQuantConfig(block_size=block_size, is_symmetric=True)
    q = MatMulNBitsQuantizer(onnx.load(src), block_size=block_size, is_symmetric=True, algo_config=cfg)
    q.process()
    onnx.save(q.model.model, dst)
    print(f"Wrote {dst} ({os.path.getsize(dst) / 1e6:.0f} MB)")


def run_pieces(step, cfg, ids, kinds, n_single=0):
    """Feed ids in pieces of PIECE tokens; returns the last logits of each call and the final past.
    step(ids, cos, sin, mask, past) -> (logits, past) works on torch tensors."""
    past, pos, logits = empty_past(cfg, kinds=kinds), 0, []
    head, tail = ids[:len(ids) - n_single], ids[len(ids) - n_single:]
    pieces = [head[i:i + PIECE] for i in range(0, len(head), PIECE)] + [[t] for t in tail]
    for piece in pieces:
        a = call_inputs(cfg, piece, pos)
        lg, past = step(*a, past)
        logits.append(lg)
        pos += len(piece)
    return logits, past, pos


def torch_step(wrapper):
    def step(ids, cos, sin, mask, past):
        with torch.no_grad():
            out = wrapper(ids, cos, sin, mask, *past)
        return out[0], list(out[1:])
    return step


def ort_step(path, kinds, threads=8):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    ins, _ = io_names(kinds)

    def step(ids, cos, sin, mask, past):
        feed = {n: t.numpy() for n, t in zip(ins, [ids, cos, sin, mask, *past])}
        out = sess.run(None, feed)
        return torch.from_numpy(out[0]), [torch.from_numpy(o) for o in out[1:]]
    return step


def verify(model, wrapper, paths):
    """Compare the wrapper with the model, and each ONNX file with the wrapper."""
    cfg, kinds = model.config, wrapper.kinds
    ids = torch.randint(0, cfg.vocab_size, (90,), generator=torch.Generator().manual_seed(0)).tolist()
    n_single = 10
    with torch.no_grad():
        ref = model.all_logits(torch.tensor([ids]))[0]              # (T, V), whole sequence at once
    ends = [min(i + PIECE, len(ids) - n_single) - 1 for i in range(0, len(ids) - n_single, PIECE)]
    ends += list(range(len(ids) - n_single, len(ids)))
    ref = ref[ends]

    def report(name, logits):
        lg = torch.cat(logits)
        d = (lg - ref).abs()
        top1 = (lg.argmax(-1) == ref.argmax(-1)).float().mean().item()
        print(f"{name}: max logit diff {d.max():.4f}, mean {d.mean():.4f}, top-1 match {top1 * 100:.0f}%")

    report("PyTorch wrapper", run_pieces(torch_step(wrapper), cfg, ids, kinds, n_single)[0])
    for p in paths:
        report(os.path.basename(p), run_pieces(ort_step(p, kinds), cfg, ids, kinds, n_single)[0])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Export TinyGPT3 weights to ONNX (fp32 and 4-bit web file)")
    ap.add_argument("--weights", required=True, help="TinyGPT3 release weights or training checkpoint")
    ap.add_argument("--out", required=True, help="Output path without extension")
    ap.add_argument("--block_size", type=int, default=32, help="4-bit quantization block size")
    ap.add_argument("--no_verify", action="store_true", help="Skip the onnxruntime check")
    args = ap.parse_args()

    model = TinyGPT3.from_checkpoint(args.weights, device="cpu", gdn_backend="torch").eval()
    wrapper = Web3Wrapper(model).eval()
    export(wrapper, args.out + "_fp32.onnx")
    quantize(args.out + "_fp32.onnx", args.out + ".onnx", args.block_size)
    if not args.no_verify:
        verify(model, wrapper, [args.out + "_fp32.onnx", args.out + ".onnx"])
