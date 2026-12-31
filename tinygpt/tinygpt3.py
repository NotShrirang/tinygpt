"""
TinyGPT3: a small hybrid language model with the Qwen3.5 layer layout.

Layout: groups of (attn_every - 1) Gated DeltaNet layers followed by one gated
attention layer, each followed by a SwiGLU FFN. With n_layer=24 and
attn_every=4 this is Qwen3.5's 6 x (3 x GDN + 1 x attention). attn_every=1
gives an all-attention model with the same width (the pilot baseline).

What is in it:
  - Gated DeltaNet (flash-linear-attention kernels): linear-time mixer with a
    fixed-size state and its own output gate.
  - Gated attention: GQA, QK-norm, partial RoPE (only the first rope_dim dims
    of each head are rotated) and a sigmoid output gate before o_proj.
  - Zero-centred RMSNorm on the residual stream (weight stored as w, applied
    as 1 + w), SwiGLU FFN, no biases, tied embeddings.
  - Multi-token prediction: mtp_depth extra small heads predict t+2, t+3, ...
    They only add a training loss. Generation uses the main head.
  - Packed training with document masking. Pass doc_ids and attention never
    crosses a document boundary, the Gated DeltaNet state is reset at each
    document start, and RoPE positions restart at 0 in every document.

Caching for generation:
  - attention layers keep a normal KV cache,
  - Gated DeltaNet layers keep a fixed-size recurrent state plus a short
    convolution state, so their memory does not grow with the context.

RoPE is computed in fp32 on the fly instead of being stored as a complex
buffer (a complex buffer loses its imaginary part when the model is cast to
bf16, the bug that broke DPO for TinyGPT2).

Gated DeltaNet backends:
  - "fla": the flash-linear-attention Triton kernels (import name `fla`). Needed
    for training. CUDA only.
  - "torch": a plain PyTorch version of the same layer, with the same weights.
    Inference only (one sequence at a time, no packing). Runs anywhere,
    including CPU, so the Streamlit app and CPU inference do not need `fla`.
  "auto" picks "fla" when it is installed and "torch" otherwise.
"""
import math
from dataclasses import dataclass, asdict, fields

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.nn.attention.flex_attention import flex_attention, create_block_mask

try:
    from fla.layers import GatedDeltaNet
except ImportError:  # CPU-only installs: use the "torch" backend below
    GatedDeltaNet = None


@dataclass
class TinyGPT3Config:
    vocab_size: int = 49152          # SmolLM2 tokenizer
    n_embd: int = 1024
    n_layer: int = 24
    attn_every: int = 4              # every Nth layer is attention; 1 = all attention
    # Gated attention
    n_head: int = 8
    n_kv_head: int = 2
    head_dim: int = 256
    rope_dim: int = 64               # rotated dims per head (partial RoPE)
    rope_theta: float = 10000.0
    # Gated DeltaNet
    gdn_heads: int = 12
    gdn_head_dim: int = 128
    gdn_expand_v: float = 1.0
    # FFN and the rest
    ffn_hidden: int = 1792
    mtp_depth: int = 2               # extra heads predicting t+2 ... t+1+mtp_depth
    norm_eps: float = 1e-6
    block_size: int = 2048           # training context length
    eos_id: int = 0                  # <|endoftext|> in the SmolLM2 tokenizer

    def layer_types(self):
        if self.attn_every <= 1:
            return ["attn"] * self.n_layer
        return ["attn" if i % self.attn_every == self.attn_every - 1 else "gdn" for i in range(self.n_layer)]

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


# ----------------------------------------------------------------------------
# Cache for generation
# ----------------------------------------------------------------------------
class HybridCache:
    """Per-layer generation state.

    Gated DeltaNet layers read and write their state through the interface the
    fla layers expect (len, indexing and update(layer_idx=...)). Attention
    layers use `kv[layer_idx]`, a dict holding the "k" and "v" tensors.
    """

    def __init__(self, n_layer):
        self.layers = [None] * n_layer
        self.kv = [dict() for _ in range(n_layer)]
        self.seen = 0  # tokens already processed, used as the RoPE offset

    def __len__(self):
        return len(self.layers)

    def __getitem__(self, i):
        return self.layers[i]

    def update(self, layer_idx, recurrent_state=None, conv_state=None, offset=1, **_):
        state = self.layers[layer_idx] or {}
        if recurrent_state is not None:
            state["recurrent_state"] = recurrent_state
        if conv_state is not None:
            state["conv_state"] = conv_state
        self.layers[layer_idx] = state
        return state


# ----------------------------------------------------------------------------
# Packing helpers (computed once per batch, outside the model's compiled parts)
# ----------------------------------------------------------------------------
@dataclass
class PackInfo:
    positions: torch.Tensor      # (B, T) position inside the document
    cu_seqlens: torch.Tensor     # (n_docs + 1,) int32, document starts over the flattened B*T tokens
    block_mask: object           # flex attention mask: causal and same document


# Ampere has ~100 KB shared memory per SM. Flex attention's default tiles need
# more than that for 256-dim heads, so use smaller tiles.
FLEX_KERNEL_OPTIONS = {"BLOCK_M": 32, "BLOCK_N": 32, "BLOCK_M1": 32, "BLOCK_N1": 32, "BLOCK_M2": 32, "BLOCK_N2": 32}


def make_pack_info(doc_ids):
    """doc_ids: (B, T) int, constant within a document, changes at each new document."""
    B, T = doc_ids.shape
    device = doc_ids.device
    new_doc = torch.ones_like(doc_ids, dtype=torch.bool)
    new_doc[:, 1:] = doc_ids[:, 1:] != doc_ids[:, :-1]
    idx = torch.arange(T, device=device).expand(B, T)
    start = torch.where(new_doc, idx, torch.zeros_like(idx)).cummax(dim=1).values
    positions = idx - start
    starts = new_doc.reshape(-1).nonzero().squeeze(1)
    cu_seqlens = torch.cat([starts, torch.tensor([B * T], device=device)]).to(torch.int32)

    def mask_mod(b, h, q, k):
        return (q >= k) & (doc_ids[b, q] == doc_ids[b, k])

    block_mask = create_block_mask(mask_mod, B, None, T, T, device=device)
    return PackInfo(positions, cu_seqlens, block_mask)


# ----------------------------------------------------------------------------
# Layers
# ----------------------------------------------------------------------------
class ZeroCenteredRMSNorm(nn.Module):
    """RMSNorm with the scale stored as w and applied as (1 + w), as in Qwen3-Next.

    The stored weight starts at 0 and weight decay pulls it towards a scale of 1,
    which keeps the norm scales from growing without bound.
    """

    def __init__(self, dim, eps):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        y = F.rms_norm(x.float(), (x.size(-1),), eps=self.eps)
        return (y * (1.0 + self.weight.float())).type_as(x)


def rope_cos_sin(positions, rope_dim, theta):
    """positions: (B, T) or (T,). Returns cos, sin of shape (..., T, rope_dim // 2) in fp32."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, rope_dim, 2, device=positions.device, dtype=torch.float32) / rope_dim))
    freqs = positions.float()[..., None] * inv_freq
    return freqs.cos(), freqs.sin()


def apply_partial_rope(x, cos, sin, rope_dim):
    """x: (B, T, H, D). Rotates the first rope_dim dims of each head (GPT-NeoX half rotation)."""
    xr, xp = x[..., :rope_dim].float(), x[..., rope_dim:]
    x1, x2 = xr.chunk(2, dim=-1)
    if cos.dim() == 2:          # (T, r/2)
        c, s = cos[None, :, None, :], sin[None, :, None, :]
    else:                       # (B, T, r/2)
        c, s = cos[:, :, None, :], sin[:, :, None, :]
    rotated = torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).type_as(x)
    return torch.cat([rotated, xp], dim=-1)


class GatedAttention(nn.Module):
    def __init__(self, cfg: TinyGPT3Config):
        super().__init__()
        assert cfg.n_head % cfg.n_kv_head == 0 and cfg.rope_dim <= cfg.head_dim and cfg.rope_dim % 2 == 0
        self.n_head, self.n_kv, self.d = cfg.n_head, cfg.n_kv_head, cfg.head_dim
        self.rope_dim = cfg.rope_dim
        q_out = 2 * self.n_head * self.d          # queries and the output gate
        self.qkv = nn.Linear(cfg.n_embd, q_out + 2 * self.n_kv * self.d, bias=False)
        self.o_proj = nn.Linear(self.n_head * self.d, cfg.n_embd, bias=False)
        self.q_norm = nn.RMSNorm(self.d, eps=cfg.norm_eps)
        self.k_norm = nn.RMSNorm(self.d, eps=cfg.norm_eps)

    def forward(self, x, cos, sin, block_mask=None, kv=None):
        B, T, _ = x.shape
        H, G, D = self.n_head, self.n_kv, self.d
        q, gate, k, v = self.qkv(x).split([H * D, H * D, G * D, G * D], dim=-1)
        q = apply_partial_rope(self.q_norm(q.view(B, T, H, D)), cos, sin, self.rope_dim)
        k = apply_partial_rope(self.k_norm(k.view(B, T, G, D)), cos, sin, self.rope_dim)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.view(B, T, G, D).transpose(1, 2)

        if kv is not None:  # generation
            if "k" in kv:
                k = torch.cat([kv["k"], k], dim=2)
                v = torch.cat([kv["v"], v], dim=2)
            kv["k"], kv["v"] = k, v
            is_causal = T > 1
            if is_causal and k.shape[2] != T:
                raise ValueError("Multi-token input after a prefill is not supported. Feed one token at a time.")
            y = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal, enable_gqa=True)
        elif block_mask is not None:  # packed training
            y = flex_attention(q, k, v, block_mask=block_mask, enable_gqa=True, kernel_options=FLEX_KERNEL_OPTIONS)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)

        y = y.transpose(1, 2).reshape(B, T, H * D) * torch.sigmoid(gate)
        return self.o_proj(y)


class _GatedRMSNorm(nn.Module):
    """RMSNorm of the Gated DeltaNet output, times SiLU(gate). Same math as fla's FusedRMSNormGated."""

    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x, g):
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight.float()
        return x * F.silu(g.float())


def _chunked_delta_rule(q, k, v, g, beta, S, chunk=32):  # 32: the triangular solve is much slower at 64 on CPU
    """The gated delta rule over a whole prompt, in chunks of `chunk` tokens.

    Gives the same result as running the recurrence token by token, but needs only
    one Python step per chunk. Inside a chunk the updates are solved together with
    a triangular solve (the "WY" form, as in fla's chunked reference code).
    q, k: (B, T, H, K) normalized (q also scaled), v: (B, T, H, V), g (log decay)
    and beta: (B, T, H), S: (B, H, K, V). Returns o (B, T, H, V) and the new S.
    """
    B, T, H, _ = q.shape
    V = v.shape[-1]
    pad = (chunk - T % chunk) % chunk  # padded tokens have k = 0 and g = 0, so they change nothing
    q, k, v = (F.pad(t, (0, 0, 0, 0, 0, pad)) for t in (q, k, v))
    g, beta = (F.pad(t, (0, 0, 0, pad)) for t in (g, beta))
    n = (T + pad) // chunk
    q, k, v = (t.view(B, n, chunk, H, -1).permute(0, 3, 1, 2, 4) for t in (q, k, v))  # (B, H, n, C, d)
    g, beta = (t.view(B, n, chunk, H).permute(0, 3, 1, 2) for t in (g, beta))          # (B, H, n, C)

    gc = g.cumsum(-1)                                                    # decay from the chunk start
    decay = (gc[..., :, None] - gc[..., None, :]).tril().exp().tril()   # decay from token j to token i
    k_beta, v_beta = k * beta[..., None], v * beta[..., None]
    lower = torch.tril(torch.ones(chunk, chunk, dtype=torch.bool, device=q.device), -1)
    causal = torch.tril(torch.ones(chunk, chunk, dtype=torch.bool, device=q.device))
    M = (k_beta @ k.transpose(-1, -2)) * decay * lower
    eye = torch.eye(chunk, device=q.device).expand_as(M)
    Tm = torch.linalg.solve_triangular(eye + M, eye, upper=False, unitriangular=True)
    u = Tm @ v_beta                                   # values after the in-chunk updates
    w = Tm @ (k_beta * gc.exp()[..., None])           # how much each token reads from the start state

    o = torch.empty_like(u)
    for i in range(n):
        qi, ki, gi = q[:, :, i], k[:, :, i], gc[:, :, i]
        v_new = u[:, :, i] - w[:, :, i] @ S
        attn = (qi @ ki.transpose(-1, -2)) * decay[:, :, i] * causal
        o[:, :, i] = (qi * gi.exp()[..., None]) @ S + attn @ v_new
        last = gi[..., -1]
        S = S * last.exp()[..., None, None] + (ki * (last[..., None] - gi).exp()[..., None]).transpose(-1, -2) @ v_new
    o = o.permute(0, 2, 3, 1, 4).reshape(B, n * chunk, H, V)[:, :T]
    return o, S


class TorchGatedDeltaNet(nn.Module):
    """Gated DeltaNet in plain PyTorch, for inference on any device (including CPU).

    Same parameter names and shapes as fla's GatedDeltaNet, so the same state dict
    loads into either one. The recurrence, per token:
        S = exp(g) * S                    (decay, g = -exp(A_log) * softplus(a + dt_bias))
        S = S + k (beta * (v - k S))^T    (delta rule update)
        o = q S
    with L2-normalized q and k, q scaled by 1/sqrt(head_dim), and beta = sigmoid(b).
    The state per layer is (heads, head_dim, head_v_dim), so memory does not grow
    with the context.
    """

    def __init__(self, hidden_size, expand_v, head_dim, num_heads, layer_idx, norm_eps, conv_size=4):
        super().__init__()
        self.layer_idx, self.num_heads = layer_idx, num_heads
        self.head_k_dim, self.head_v_dim = head_dim, int(head_dim * expand_v)
        self.key_dim, self.value_dim = num_heads * self.head_k_dim, num_heads * self.head_v_dim
        self.conv_size = conv_size
        self.q_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.value_dim, bias=False)
        self.a_proj = nn.Linear(hidden_size, num_heads, bias=False)
        self.b_proj = nn.Linear(hidden_size, num_heads, bias=False)
        self.A_log = nn.Parameter(torch.zeros(num_heads))
        self.dt_bias = nn.Parameter(torch.zeros(num_heads))
        self.q_conv1d = nn.Conv1d(self.key_dim, self.key_dim, conv_size, groups=self.key_dim, bias=False)
        self.k_conv1d = nn.Conv1d(self.key_dim, self.key_dim, conv_size, groups=self.key_dim, bias=False)
        self.v_conv1d = nn.Conv1d(self.value_dim, self.value_dim, conv_size, groups=self.value_dim, bias=False)
        self.g_proj = nn.Linear(hidden_size, self.value_dim, bias=False)
        self.o_norm = _GatedRMSNorm(self.head_v_dim, norm_eps)
        self.o_proj = nn.Linear(self.value_dim, hidden_size, bias=False)

    def _conv(self, conv, x, state):
        """Causal depthwise conv + SiLU over (B, T, D), continuing from state (B, D, conv_size - 1)."""
        x = x.transpose(1, 2)
        if state is None:
            state = x.new_zeros(x.size(0), x.size(1), self.conv_size - 1)
        x = torch.cat([state.to(x.dtype), x], dim=2)
        y = F.conv1d(x, conv.weight.to(x.dtype), groups=x.size(1))
        return F.silu(y).transpose(1, 2), x[:, :, -(self.conv_size - 1):]

    def forward(self, x, cache=None):
        B, T, _ = x.shape
        H, K, V = self.num_heads, self.head_k_dim, self.head_v_dim
        last = cache.layers[self.layer_idx] if cache is not None else None
        conv_q, conv_k, conv_v = last["conv"] if last else (None, None, None)
        q, conv_q = self._conv(self.q_conv1d, self.q_proj(x), conv_q)
        k, conv_k = self._conv(self.k_conv1d, self.k_proj(x), conv_k)
        v, conv_v = self._conv(self.v_conv1d, self.v_proj(x), conv_v)

        q = F.normalize(q.float().view(B, T, H, K), dim=-1, eps=1e-6) * K ** -0.5
        k = F.normalize(k.float().view(B, T, H, K), dim=-1, eps=1e-6)
        v = v.float().view(B, T, H, V)
        beta = torch.sigmoid(self.b_proj(x).float())                                        # (B, T, H)
        g = -self.A_log.float().exp() * F.softplus(self.a_proj(x).float() + self.dt_bias.float())  # log decay

        S = last["state"] if last else x.new_zeros(B, H, K, V, dtype=torch.float32)
        if T == 1:  # generation step
            S = S * g[:, 0].exp()[..., None, None]
            delta = beta[:, 0, :, None] * (v[:, 0] - torch.einsum("bhk,bhkv->bhv", k[:, 0], S))
            S = S + k[:, 0, :, :, None] * delta[:, :, None, :]
            o = torch.einsum("bhk,bhkv->bhv", q[:, 0], S)[:, None]                          # (B, 1, H, V)
        else:  # prompt: same result, computed in chunks
            o, S = _chunked_delta_rule(q, k, v, g, beta, S)

        if cache is not None:
            cache.layers[self.layer_idx] = {"conv": (conv_q, conv_k, conv_v), "state": S}
        o = self.o_norm(o, self.g_proj(x).view(B, T, H, V)).to(x.dtype)
        return self.o_proj(o.reshape(B, T, H * V))


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.gate_up = nn.Linear(dim, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        g, u = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(g) * u)


class Block(nn.Module):
    def __init__(self, cfg: TinyGPT3Config, idx: int, kind: str, gdn_backend: str = "fla"):
        super().__init__()
        self.idx, self.kind = idx, kind
        self.norm1 = ZeroCenteredRMSNorm(cfg.n_embd, cfg.norm_eps)
        self.norm2 = ZeroCenteredRMSNorm(cfg.n_embd, cfg.norm_eps)
        if kind == "attn":
            self.mixer = GatedAttention(cfg)
        elif gdn_backend == "torch":
            self.mixer = TorchGatedDeltaNet(cfg.n_embd, cfg.gdn_expand_v, cfg.gdn_head_dim, cfg.gdn_heads,
                                            layer_idx=idx, norm_eps=cfg.norm_eps)
        else:
            self.mixer = GatedDeltaNet(
                hidden_size=cfg.n_embd, expand_v=cfg.gdn_expand_v, head_dim=cfg.gdn_head_dim,
                num_heads=cfg.gdn_heads, mode="chunk", layer_idx=idx, norm_eps=cfg.norm_eps,
            )
        self.mlp = SwiGLU(cfg.n_embd, cfg.ffn_hidden)

    def forward(self, x, cos, sin, pack=None, cache=None):
        h = self.norm1(x)
        if self.kind == "attn":
            h = self.mixer(h, cos, sin, block_mask=None if pack is None else pack.block_mask,
                           kv=None if cache is None else cache.kv[self.idx])
        elif isinstance(self.mixer, TorchGatedDeltaNet):
            if pack is not None:
                raise NotImplementedError("Packed training needs the fla backend.")
            h = self.mixer(h, cache=cache)
        elif pack is not None:
            # fla's varlen path: one flattened sequence, the state restarts at every cu_seqlens entry.
            B, T, C = h.shape
            h = self.mixer(h.reshape(1, B * T, C), cu_seqlens=pack.cu_seqlens)[0].reshape(B, T, C)
        else:
            h = self.mixer(h, past_key_values=cache, use_cache=cache is not None)[0]
        x = x + h
        return x + self.mlp(self.norm2(x))

    def out_projections(self):
        """Residual output projections, for the scaled init."""
        return [self.mixer.o_proj.weight, self.mlp.down.weight]


class MTPHead(nn.Module):
    """One multi-token prediction step (DeepSeek-V3 style, with an FFN instead of a full layer).

    Combines the previous step's hidden state at position i with the embedding of
    token i+k, then predicts token i+k+1 with the shared output head.
    """

    def __init__(self, cfg: TinyGPT3Config):
        super().__init__()
        self.norm_h = ZeroCenteredRMSNorm(cfg.n_embd, cfg.norm_eps)
        self.norm_e = ZeroCenteredRMSNorm(cfg.n_embd, cfg.norm_eps)
        self.proj = nn.Linear(2 * cfg.n_embd, cfg.n_embd, bias=False)
        self.norm_mlp = ZeroCenteredRMSNorm(cfg.n_embd, cfg.norm_eps)
        self.mlp = SwiGLU(cfg.n_embd, cfg.ffn_hidden)
        self.norm_out = ZeroCenteredRMSNorm(cfg.n_embd, cfg.norm_eps)

    def forward(self, h, e):
        h = self.proj(torch.cat([self.norm_h(h), self.norm_e(e)], dim=-1))
        return h + self.mlp(self.norm_mlp(h))


# ----------------------------------------------------------------------------
# Losses
# ----------------------------------------------------------------------------
def _ce_chunk(h, weight, targets):
    logits = F.linear(h, weight).float()
    return F.cross_entropy(logits, targets, ignore_index=-100, reduction="sum")


def chunked_cross_entropy(h, weight, targets, chunk=4096):
    """Mean cross-entropy without keeping the full logits.

    Each chunk's logits are recomputed in the backward pass, so peak memory
    holds one chunk of logits instead of all of them.
    """
    h = h.reshape(-1, h.size(-1))
    targets = targets.reshape(-1)
    total = h.new_zeros((), dtype=torch.float32)
    for i in range(0, h.size(0), chunk):
        total = total + checkpoint(_ce_chunk, h[i:i + chunk], weight, targets[i:i + chunk], use_reentrant=False)
    return total / (targets != -100).sum().clamp(min=1)


def _kd_chunk(h, weight, t_logits, mask, temperature):
    s = F.log_softmax(F.linear(h, weight).float() / temperature, dim=-1)
    t = F.log_softmax(t_logits.float() / temperature, dim=-1)
    kl = (t.exp() * (t - s)).sum(-1)
    return (kl * mask).sum()


def chunked_kd_loss(h, weight, teacher_logits, mask, temperature=1.0, chunk=4096):
    """Mean KL(teacher || student) over positions where mask is 1, without keeping the full student logits."""
    h = h.reshape(-1, h.size(-1))
    teacher_logits = teacher_logits.reshape(-1, teacher_logits.size(-1))
    mask = mask.reshape(-1).float()
    total = h.new_zeros((), dtype=torch.float32)
    for i in range(0, h.size(0), chunk):
        total = total + checkpoint(_kd_chunk, h[i:i + chunk], weight, teacher_logits[i:i + chunk],
                                   mask[i:i + chunk], temperature, use_reentrant=False)
    return total * temperature ** 2 / mask.sum().clamp(min=1)


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
class TinyGPT3(nn.Module):
    def __init__(self, cfg: TinyGPT3Config, gdn_backend: str = "auto"):
        super().__init__()
        if gdn_backend == "auto":
            gdn_backend = "fla" if GatedDeltaNet is not None else "torch"
        if gdn_backend == "fla" and GatedDeltaNet is None:
            raise ImportError("gdn_backend='fla' needs flash-linear-attention (pip install flash-linear-attention).")
        self.config, self.gdn_backend = cfg, gdn_backend
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.blocks = nn.ModuleList([Block(cfg, i, kind, gdn_backend) for i, kind in enumerate(cfg.layer_types())])
        self.norm_f = ZeroCenteredRMSNorm(cfg.n_embd, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # tied
        self.mtp = nn.ModuleList([MTPHead(cfg) for _ in range(cfg.mtp_depth)])
        # Training options (set by the training script).
        self.grad_checkpoint = False   # recompute block activations in backward
        self.loss_chunk = 4096         # tokens per chunk in the chunked losses
        self._init_weights()

    def _init_weights(self):
        # Only plain Linear and Embedding layers. The Gated DeltaNet decay and
        # convolution parameters keep the init from the fla library.
        for m in self.modules():
            if type(m) is nn.Linear:
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
        std = 0.02 / math.sqrt(2 * self.config.n_layer)
        for block in self.blocks:
            for w in block.out_projections():
                nn.init.normal_(w, mean=0.0, std=std)

    def num_params(self, include_mtp=True):
        n = sum(p.numel() for p in self.parameters())
        if not include_mtp:
            n -= sum(p.numel() for p in self.mtp.parameters())
        return n

    def trunk(self, idx, pack=None, cache=None):
        """Token embeddings through all blocks. Returns the hidden states before the final norm."""
        cfg = self.config
        B, T = idx.shape
        if pack is not None:
            positions = pack.positions
        else:
            offset = cache.seen if cache is not None else 0
            positions = torch.arange(offset, offset + T, device=idx.device)
        cos, sin = rope_cos_sin(positions, cfg.rope_dim, cfg.rope_theta)

        x = self.tok_emb(idx)
        for block in self.blocks:
            if self.grad_checkpoint and self.training and cache is None:
                x = checkpoint(block, x, cos, sin, pack, None, use_reentrant=False)
            else:
                x = block(x, cos, sin, pack, cache)
        if cache is not None:
            cache.seen += T
        return x

    def forward(self, idx, targets=None, doc_ids=None, target_doc_ids=None, pack=None,
                teacher_logits=None, kd_alpha=0.0, kd_temperature=1.0, mtp_weight=0.3, cache=None):
        """
        Training: pass targets (B, T), with -100 where there is no target. For packed
        data also pass doc_ids (document id of each input token) and target_doc_ids
        (document id of each target token); targets that start a new document and
        MTP targets that cross a document are then ignored.

        Returns (logits or None, loss, parts) where parts is a dict of loss terms.
        Without targets returns the last position's logits for generation.
        """
        if targets is None:
            x = self.trunk(idx, cache=cache)
            return self.lm_head(self.norm_f(x[:, -1:])).float(), None, {}

        if doc_ids is not None and pack is None:
            pack = make_pack_info(doc_ids)
        if doc_ids is not None and target_doc_ids is not None:
            targets = targets.masked_fill(target_doc_ids != doc_ids, -100)

        x = self.trunk(idx, pack=pack)
        h = self.norm_f(x)
        W = self.lm_head.weight
        parts = {}
        ce = chunked_cross_entropy(h, W, targets, self.loss_chunk)
        parts["ce"] = ce
        loss = ce
        if teacher_logits is not None and kd_alpha > 0:
            kd = chunked_kd_loss(h, W, teacher_logits, targets != -100, kd_temperature, self.loss_chunk)
            parts["kd"] = kd
            loss = (1 - kd_alpha) * ce + kd_alpha * kd

        if len(self.mtp) and mtp_weight > 0:
            B, T = targets.shape
            prev = x
            mtp_total = 0.0
            for k, head in enumerate(self.mtp, start=1):
                # Input token at position i is token i+k (= targets[i+k-1]); the target is token i+k+1 (= targets[i+k]).
                tok_in = F.pad(targets[:, k - 1:], (0, k - 1), value=0).clamp(min=0)
                tgt = F.pad(targets[:, k:], (0, k), value=-100)
                if doc_ids is not None and target_doc_ids is not None:
                    same = F.pad(target_doc_ids[:, k:], (0, k), value=-1) == doc_ids
                    tgt = tgt.masked_fill(~same, -100)
                prev = head(prev, self.tok_emb(tok_in))
                lk = chunked_cross_entropy(head.norm_out(prev), W, tgt, self.loss_chunk)
                parts[f"mtp{k}"] = lk
                mtp_total = mtp_total + lk
            loss = loss + mtp_weight * mtp_total / len(self.mtp)
        return None, loss, parts

    def all_logits(self, idx):
        """Logits for every position (B, T, V), for scoring. No packing, no cache."""
        return self.lm_head(self.norm_f(self.trunk(idx))).float()

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None,
                 presence_penalty=0.0, repetition_penalty=1.0, eos_id=None, use_cache=True):
        """Sample tokens. With use_cache the prompt is processed once and each new
        token costs one step through the cached state.

        presence_penalty subtracts a fixed amount from the logit of every token that
        already appeared in the output (Qwen recommends 1.5-2.0 against loops).
        """
        out = [idx]
        for nxt in self.generate_stream(idx, max_new_tokens, temperature, top_k, top_p, presence_penalty,
                                        repetition_penalty, eos_id, use_cache):
            out.append(nxt)
        return torch.cat(out, dim=1)

    @torch.no_grad()
    def generate_stream(self, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None,
                        presence_penalty=0.0, repetition_penalty=1.0, eos_id=None, use_cache=True):
        """Same as generate, but yields each new token as a (B, 1) tensor as soon as it is sampled.
        The eos token is yielded too, then the stream ends."""
        was_training = self.training
        self.eval()
        cache = HybridCache(self.config.n_layer) if use_cache else None
        logits, _, _ = self(idx, cache=cache)
        generated = torch.zeros(idx.size(0), self.config.vocab_size, dtype=torch.bool, device=idx.device)
        for _ in range(max_new_tokens):
            logits = logits[:, -1, :].clone()
            if presence_penalty:
                logits = logits - presence_penalty * generated.float()
            if repetition_penalty != 1.0:
                pen = torch.where(logits > 0, logits / repetition_penalty, logits * repetition_penalty)
                logits = torch.where(generated, pen, logits)
            if temperature <= 0:
                nxt = logits.argmax(-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float("inf")
                probs = F.softmax(logits, dim=-1)
                if top_p is not None and top_p < 1.0:
                    sp, si = probs.sort(dim=-1, descending=True)
                    drop = sp.cumsum(-1) - sp > top_p
                    sp[drop] = 0
                    probs = torch.zeros_like(probs).scatter(-1, si, sp)
                nxt = torch.multinomial(probs, 1)
            generated.scatter_(1, nxt, True)
            idx = torch.cat([idx, nxt], dim=1)
            yield nxt
            if eos_id is not None and (nxt == eos_id).all():
                break
            if use_cache:
                logits, _, _ = self(nxt, cache=cache)
            else:
                logits, _, _ = self(idx)
        self.train(was_training)

    @classmethod
    def from_checkpoint(cls, path, device="cpu", gdn_backend=None, dtype=None):
        """Load a checkpoint (training checkpoint or release weights).

        gdn_backend defaults to "torch" on CPU and "auto" elsewhere. The MTP heads are
        dropped (they are only used in training). dtype defaults to float32 on CPU.
        """
        ckpt = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        cfg = TinyGPT3Config.from_dict({**ckpt["config"], "mtp_depth": 0})
        if gdn_backend is None:
            gdn_backend = "torch" if torch.device(device).type == "cpu" else "auto"
        model = cls(cfg, gdn_backend=gdn_backend)
        sd = ckpt.get("model_state_dict", ckpt)
        sd = {k.removeprefix("_orig_mod.").removeprefix("module."): v for k, v in sd.items()}
        model.load_state_dict({k: v for k, v in sd.items() if not k.startswith("mtp.")})
        if dtype is None and torch.device(device).type == "cpu":
            dtype = torch.float32
        return model.to(device=device, dtype=dtype)
