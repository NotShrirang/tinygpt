"""Pretrain TinyGPT3 on a tokenized multi-source mix (made by prepare_mix.py).

Runs on one GPU or many. For several GPUs use torchrun, for example:
    torchrun --standalone --nproc_per_node <number of GPUs> scripts/train_tinygpt3.py \
        --data_dir data/mix --out_dir runs/tinygpt3 --max_tokens 10B

Main features:
  1. Weighted mix of sources (--mix), and a separate mix for the final LR decay (--anneal_mix).
  2. Packed sequences with document masking (see tinygpt/tinygpt3.py).
  3. Muon for weight matrices, AdamW for embeddings and 1D parameters.
     Warmup-stable-decay LR schedule.
  4. Multi-token prediction loss (--mtp_weight) and optional distillation from a
     Hugging Face teacher with the same tokenizer (--teacher, --kd_alpha).
  5. Long-context phase: --min_doc_len only starts windows at documents at least
     that long, and --init_from starts from a pretrained checkpoint.
  6. Checkpoints in <out_dir>/models every --save_every_min minutes, --resume
     continues from the newest one. Metrics go to <out_dir>/metrics.csv.

Data loading is deterministic per (seed, rank, step), so a resumed run sees the
same batches it would have seen without the interruption.
"""
import argparse
import csv
import glob
import json
import math
import os
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from tinygpt.tinygpt3 import TinyGPT3, TinyGPT3Config, ZeroCenteredRMSNorm, make_pack_info

DEFAULT_SAMPLE_PROMPTS = [
    "The theory of evolution explains",
    "The capital of France is Paris. The capital of Japan is",
    "Water boils at 100 degrees Celsius at sea level. At higher altitudes, water boils at a lower temperature because",
    "Question: A train travels 60 km in 1.5 hours. What is its average speed?\nAnswer:",
    "def fibonacci(n):",
    "def is_prime(n):\n    \"\"\"Return True if n is a prime number.\"\"\"\n",
    "In this lesson, we will learn how photosynthesis works. First,",
    "<|im_start|>user\nWhat are three tips for staying focused while studying?<|im_end|>\n<|im_start|>assistant\n",
]

PRESETS = {
    # ~369M (+15M MTP heads). Qwen3.5-0.8B layout and widths, smaller vocab and FFN.
    "full": dict(),
    # ~139M pilot models with the same layout ideas.
    "pilot": dict(n_embd=768, n_layer=16, n_head=6, n_kv_head=2, head_dim=128, rope_dim=32,
                  gdn_heads=6, gdn_head_dim=128, ffn_hidden=1536),
    # All-attention pilot baseline, FFN widened to match the hybrid's size.
    "pilot_attn": dict(n_embd=768, n_layer=16, n_head=6, n_kv_head=2, head_dim=128, rope_dim=32,
                       gdn_heads=6, gdn_head_dim=128, ffn_hidden=1792, attn_every=1),
    # Tiny model for smoke tests.
    "tiny": dict(n_embd=256, n_layer=4, n_head=4, n_kv_head=2, head_dim=64, rope_dim=32,
                 gdn_heads=4, gdn_head_dim=64, ffn_hidden=512),
}


def parse_tokens(s):
    s = str(s).strip().upper()
    mult = {"K": 1e3, "M": 1e6, "B": 1e9}.get(s[-1])
    return int(float(s[:-1]) * mult) if mult else int(float(s))


def parse_mix(s):
    out = {}
    for part in s.split(","):
        k, v = part.split("=")
        out[k.strip()] = float(v)
    total = sum(out.values())
    return {k: v / total for k, v in out.items()}


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
class Source:
    """All training shards of one source, memory-mapped."""

    def __init__(self, path, eos_id, min_doc_len=0, window=0):
        files = sorted(f for f in glob.glob(os.path.join(path, "*.bin")) if not os.path.basename(f).startswith("val"))
        if not files:
            raise FileNotFoundError(f"No shards in {path}")
        self.shards = [np.memmap(f, dtype=np.uint16, mode="r") for f in files]
        self.eos_id = eos_id
        sizes = np.array([len(s) for s in self.shards], dtype=np.float64)
        self.tokens = int(sizes.sum())
        self.starts = None
        if min_doc_len:
            # Window starts at the beginning of every document that is long enough.
            self.starts = []
            for f in files:
                lens = np.load(f[:-4] + ".len.npy").astype(np.int64)
                offs = np.concatenate([[0], np.cumsum(lens)[:-1]])
                keep = offs[lens >= min_doc_len]
                self.starts.append(keep[keep + window + 1 <= len(np.memmap(f, dtype=np.uint16, mode="r"))])
            counts = np.array([len(s) for s in self.starts], dtype=np.float64)
            if counts.sum() == 0:
                raise ValueError(f"No documents of at least {min_doc_len} tokens in {path}")
            self.shard_p = counts / counts.sum()
            self.long_docs = int(counts.sum())
        else:
            self.shard_p = sizes / sizes.sum()

    def window(self, rng, n):
        si = rng.choice(len(self.shards), p=self.shard_p)
        shard = self.shards[si]
        if self.starts is not None:
            start = int(rng.choice(self.starts[si]))
        else:
            start = int(rng.integers(0, len(shard) - n))
        return np.asarray(shard[start:start + n], dtype=np.int64)


class MixLoader:
    def __init__(self, data_dir, names, eos_id, seq_len, min_doc_len=0):
        self.seq_len, self.eos_id = seq_len, eos_id
        self.sources = {n: Source(os.path.join(data_dir, n), eos_id, min_doc_len, seq_len) for n in names}

    def batch(self, mix, batch_size, seed, rank, step, micro):
        rng = np.random.default_rng([seed, rank, step, micro])
        names = list(mix)
        p = np.array([mix[n] for n in names])
        rows = [self.sources[names[rng.choice(len(names), p=p)]].window(rng, self.seq_len + 1) for _ in range(batch_size)]
        return to_tensors(np.stack(rows), self.eos_id)


def to_tensors(w, eos_id):
    """w: (B, T+1) token windows -> inputs, targets, doc ids of inputs and targets.

    A token's doc id is the number of EOS tokens before it, so an EOS belongs to
    the document it ends and the next token starts a new document.
    """
    w = torch.from_numpy(w)
    is_eos = (w == eos_id).long()
    doc = torch.cumsum(is_eos, dim=1) - is_eos
    return w[:, :-1], w[:, 1:], doc[:, :-1], doc[:, 1:]


def val_batches(data_dir, names, eos_id, seq_len, batch_size, tokens_per_source):
    """Fixed held-out batches per source from the val.bin files."""
    out = {}
    for n in names:
        path = os.path.join(data_dir, n, "val.bin")
        if not os.path.exists(path):
            continue
        a = np.fromfile(path, dtype=np.uint16).astype(np.int64)
        n_rows = min(len(a) // (seq_len + 1), max(1, tokens_per_source // seq_len))
        rows = a[: n_rows * (seq_len + 1)].reshape(n_rows, seq_len + 1)
        out[n] = [to_tensors(rows[i:i + batch_size], eos_id) for i in range(0, n_rows, batch_size)]
    return out


# ----------------------------------------------------------------------------
# Optimizers and schedule
# ----------------------------------------------------------------------------
def build_optimizers(model, args):
    """Muon for 2D weights in the blocks and MTP heads. AdamW for the rest.

    Zero-centred RMSNorm weights get weight decay (it pulls their scale towards 1).
    Other 1D parameters (QK-norm, Gated DeltaNet decay terms) and the conv filters get none.
    """
    zc = {id(m.weight) for m in model.modules() if isinstance(m, ZeroCenteredRMSNorm)}
    muon, adam_decay, adam_no_decay = [], [], []
    seen = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim == 2 and (name.startswith("blocks.") or name.startswith("mtp.")):
            muon.append(p)
        elif p.ndim == 2 or id(p) in zc:
            adam_decay.append(p)        # token embedding (tied with lm_head) and zero-centred norms
        else:
            adam_no_decay.append(p)
    adam = torch.optim.AdamW(
        [{"params": adam_decay, "weight_decay": args.weight_decay},
         {"params": adam_no_decay, "weight_decay": 0.0}],
        lr=args.adam_lr, betas=(0.9, 0.95), eps=1e-8, fused=True)
    opts = [adam]
    if muon:
        opts.append(torch.optim.Muon(muon, lr=args.muon_lr, momentum=0.95, nesterov=True,
                                     weight_decay=args.weight_decay, adjust_lr_fn="match_rms_adamw"))
    for opt in opts:
        for g in opt.param_groups:
            g["base_lr"] = g["lr"]
    return opts, len(muon)


def lr_multiplier(step, total_steps, warmup_steps, decay_frac):
    """Warmup-stable-decay: linear warmup, flat, then linear decay to 0."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    decay_start = int(total_steps * (1 - decay_frac))
    if step < decay_start:
        return 1.0
    return max(0.0, (total_steps - step) / max(1, total_steps - decay_start))


# ----------------------------------------------------------------------------
# Checkpoints
# ----------------------------------------------------------------------------
def save_checkpoint(path, raw_model, opts, step, tokens, args, keep_last):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ckpt = dict(model_state_dict=raw_model.state_dict(), config=raw_model.config.to_dict(),
                optimizers=[o.state_dict() for o in opts], step=step, tokens=tokens, args=vars(args))
    tmp = path + ".tmp"
    torch.save(ckpt, tmp)
    os.replace(tmp, path)
    old = sorted(glob.glob(os.path.join(os.path.dirname(path), "ckpt_step*.pt")), key=os.path.getmtime)
    for f in old[:-keep_last]:
        os.remove(f)


def latest_checkpoint(models_dir):
    files = glob.glob(os.path.join(models_dir, "ckpt_step*.pt"))
    return max(files, key=os.path.getmtime) if files else None


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Pretrain TinyGPT3")
    # Data and output
    ap.add_argument("--data_dir", required=True, help="Folder made by prepare_mix.py")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--mix", default="fineweb_edu=0.5,dclm=0.15,finemath=0.1,code=0.1,cosmopedia=0.1,smoltalk=0.05")
    ap.add_argument("--anneal_mix", default="fineweb_edu=0.35,dclm=0.05,finemath=0.2,code=0.1,cosmopedia=0.2,smoltalk=0.1",
                    help="Mix used during the final LR decay. Empty string keeps --mix")
    ap.add_argument("--min_doc_len", type=int, default=0, help="Only start windows at documents at least this long")
    # Model
    ap.add_argument("--preset", default="full", choices=sorted(PRESETS))
    ap.add_argument("--model_json", default="", help='JSON overrides for TinyGPT3Config, e.g. \'{"ffn_hidden": 2048}\'')
    ap.add_argument("--init_from", default="", help="Start from these model weights (e.g. for the long-context phase)")
    ap.add_argument("--rope_theta", type=float, default=0, help="Override RoPE base (e.g. larger for long context)")
    # Batch and length
    ap.add_argument("--seq_len", type=int, default=2048)
    ap.add_argument("--micro_batch", type=int, default=8, help="Sequences per GPU per micro step")
    ap.add_argument("--batch_tokens", type=parse_tokens, default=524288,
                    help="Tokens per optimizer step over all GPUs (K/M/B mean 1e3/1e6/1e9, rounded down to whole micro batches)")
    ap.add_argument("--max_tokens", type=parse_tokens, default=parse_tokens("10B"))
    # Optimizer
    ap.add_argument("--muon_lr", type=float, default=3e-3)
    ap.add_argument("--adam_lr", type=float, default=2e-3)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--warmup_steps", type=int, default=300)
    ap.add_argument("--decay_frac", type=float, default=0.2, help="Fraction of steps for the final LR decay")
    ap.add_argument("--grad_clip", type=float, default=1.0)
    # Losses
    ap.add_argument("--mtp_weight", type=float, default=0.3, help="Weight of the multi-token prediction loss (0 = off)")
    ap.add_argument("--teacher", default="", help="Hugging Face model id for distillation (same tokenizer)")
    ap.add_argument("--kd_alpha", type=float, default=0.5, help="Share of the KD loss when --teacher is set")
    ap.add_argument("--kd_temperature", type=float, default=1.0)
    # Speed and memory
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--grad_checkpoint", type=int, default=0)
    ap.add_argument("--loss_chunk", type=int, default=4096)
    # Logging, eval, checkpoints
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--eval_tokens", type=parse_tokens, default=parse_tokens("1M"), help="Val tokens per source")
    ap.add_argument("--sample_every", type=int, default=1000)
    ap.add_argument("--sample_prompts", default="",
                    help="Text file with one prompt per line (write \\n for a newline inside a prompt). "
                         "Default: a built-in set covering facts, reasoning, math, code and chat")
    ap.add_argument("--sample_tokens", type=int, default=80, help="New tokens per sample")
    ap.add_argument("--save_every_min", type=float, default=30)
    ap.add_argument("--keep_last", type=int, default=3)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max_hours", type=float, default=0, help="Stop (with a checkpoint) after this many hours")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    # Distributed setup
    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if ddp:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        local = int(os.environ["LOCAL_RANK"])
    else:
        rank, world, local = 0, 1, 0
    device = f"cuda:{local}"
    torch.cuda.set_device(device)
    master = rank == 0
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed + rank)

    def log(*a):
        if master:
            print(*a, flush=True)

    meta = json.load(open(os.path.join(args.data_dir, "meta.json")))
    eos_id = meta["eos_id"]
    mix = parse_mix(args.mix)
    anneal_mix = parse_mix(args.anneal_mix) if args.anneal_mix else mix
    names = sorted(set(mix) | set(anneal_mix))

    # Model
    models_dir = os.path.join(args.out_dir, "models")
    resume_path = latest_checkpoint(models_dir) if args.resume else None
    if resume_path:
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        cfg = TinyGPT3Config.from_dict(ckpt["config"])
    elif args.init_from:
        ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
        cfg = TinyGPT3Config.from_dict(ckpt["config"])
    else:
        ckpt = None
        cfg = TinyGPT3Config(**{**PRESETS[args.preset], **(json.loads(args.model_json) if args.model_json else {})})
    cfg.block_size = args.seq_len
    cfg.eos_id = eos_id
    cfg.vocab_size = meta["vocab_size"]
    if args.rope_theta:
        cfg.rope_theta = args.rope_theta
    model = TinyGPT3(cfg)
    if ckpt is not None:
        sd = {k.removeprefix("_orig_mod.").removeprefix("module."): v for k, v in ckpt["model_state_dict"].items()}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing or unexpected:
            log(f"Loaded weights with missing={missing} unexpected={unexpected}")
    model.to(device)
    model.grad_checkpoint = bool(args.grad_checkpoint)
    model.loss_chunk = args.loss_chunk
    if args.compile:
        # Compile the attention mixers (flex attention needs it) and every FFN.
        # The Gated DeltaNet layers already run fused Triton kernels and stay eager.
        for block in model.blocks:
            if block.kind == "attn":
                block.mixer.compile()
            block.mlp.compile()
        for head in model.mtp:
            head.compile()
    raw_model = model
    if ddp:
        model = DDP(model, device_ids=[local])

    opts, n_muon = build_optimizers(raw_model, args)
    step, tokens_done = 0, 0
    if resume_path:
        for o, s in zip(opts, ckpt["optimizers"]):
            o.load_state_dict(s)
        step, tokens_done = ckpt["step"], ckpt["tokens"]
        log(f"Resumed from {resume_path} at step {step} ({tokens_done/1e9:.3f}B tokens)")
    del ckpt

    teacher = None
    if args.teacher:
        from transformers import AutoModelForCausalLM
        teacher = AutoModelForCausalLM.from_pretrained(args.teacher, torch_dtype=torch.bfloat16).to(device).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        if teacher.config.vocab_size != cfg.vocab_size:
            raise ValueError(f"Teacher vocab {teacher.config.vocab_size} != student vocab {cfg.vocab_size}")

    # Batch geometry
    tokens_per_micro = args.micro_batch * args.seq_len * world
    accum = max(1, args.batch_tokens // tokens_per_micro)
    step_tokens = accum * tokens_per_micro
    total_steps = max(1, args.max_tokens // step_tokens)
    warmup = min(args.warmup_steps, max(1, total_steps // 10))
    decay_start = int(total_steps * (1 - args.decay_frac))

    loader = MixLoader(args.data_dir, names, eos_id, args.seq_len, args.min_doc_len)
    vals = val_batches(args.data_dir, names, eos_id, args.seq_len, args.micro_batch, args.eval_tokens)

    log("=" * 70)
    log(f"TinyGPT3: {raw_model.num_params(False)/1e6:.1f}M params (+{(raw_model.num_params()-raw_model.num_params(False))/1e6:.1f}M MTP)")
    log(f"  config: {json.dumps(cfg.to_dict())}")
    log(f"  GPUs {world} | micro {args.micro_batch} x {args.seq_len} | accum {accum} | {step_tokens/1e3:.0f}K tokens/step")
    log(f"  steps {total_steps} ({total_steps*step_tokens/1e9:.2f}B tokens) | warmup {warmup} | decay from step {decay_start}")
    log(f"  Muon matrices {n_muon} | muon_lr {args.muon_lr} adam_lr {args.adam_lr} wd {args.weight_decay}")
    log(f"  mix {mix}")
    log(f"  anneal mix {anneal_mix}")
    for n, s in loader.sources.items():
        extra = f", {s.long_docs} docs >= {args.min_doc_len}" if s.starts is not None else ""
        log(f"  source {n}: {s.tokens/1e9:.2f}B tokens{extra}")
    if teacher is not None:
        log(f"  teacher {args.teacher} | kd_alpha {args.kd_alpha} | T {args.kd_temperature}")
    log("=" * 70)

    metrics_path = os.path.join(args.out_dir, "metrics.csv")
    if master:
        os.makedirs(args.out_dir, exist_ok=True)
        with open(os.path.join(args.out_dir, "args.json"), "w") as f:
            json.dump(vars(args), f, indent=2)
    metric_keys = ["step", "tokens", "lr_mult", "loss", "ce", "kd", "mtp", "grad_norm", "tok_per_sec", "elapsed_h"]
    val_keys = [f"val_{n}" for n in names]

    def write_metrics(row):
        if not master:
            return
        new = not os.path.exists(metrics_path)
        with open(metrics_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=metric_keys + val_keys + ["val_avg"], extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)

    @torch.no_grad()
    def evaluate():
        raw_model.eval()
        res = {}
        for n, batches in vals.items():
            tot = cnt = 0.0
            for x, y, d, td in batches:
                x, y, d, td = (t.to(device, non_blocking=True) for t in (x, y, d, td))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, _, parts = raw_model(x, y, doc_ids=d, target_doc_ids=td, mtp_weight=0.0)
                tot += parts["ce"].item() * x.size(0)
                cnt += x.size(0)
            res[f"val_{n}"] = tot / cnt
        raw_model.train()
        if res:
            res["val_avg"] = sum(res.values()) / len(res)
        return res

    if args.sample_prompts:
        with open(args.sample_prompts) as f:
            sample_prompts = [l.rstrip("\n").replace("\\n", "\n") for l in f if l.strip()]
    else:
        sample_prompts = DEFAULT_SAMPLE_PROMPTS
    samples_path = os.path.join(args.out_dir, "samples.jsonl")

    def sample():
        """Generate from each sample prompt. Logged, and appended to <out_dir>/samples.jsonl."""
        if not master:
            return
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(meta["tokenizer"])
            raw_model.eval()
            with open(samples_path, "a") as fh:
                for prompt in sample_prompts:
                    ids = torch.tensor([tok.encode(prompt, add_special_tokens=False)], device=device)
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        out = raw_model.generate(ids, args.sample_tokens, temperature=0.8, top_k=20,
                                                 presence_penalty=1.0, eos_id=eos_id)
                    completion = tok.decode(out[0, ids.shape[1]:].tolist())
                    log(f"  sample: {prompt + completion!r}")
                    fh.write(json.dumps(dict(step=step, tokens=step * args.batch_tokens,
                                             prompt=prompt, completion=completion)) + "\n")
        except Exception as e:  # never kill training for a sample
            log(f"  sample failed: {e}")
        finally:
            raw_model.train()

    # Training loop
    model.train()
    t_start = time.time()
    t_last_save = time.time()
    t_log, tok_log = time.time(), 0
    while step < total_steps:
        cur_mix = anneal_mix if step >= decay_start else mix
        mult = lr_multiplier(step, total_steps, warmup, args.decay_frac)
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["base_lr"] * mult
                if isinstance(o, torch.optim.Muon):
                    g["momentum"] = 0.85 + 0.10 * min(1.0, step / 300)

        sums = {"loss": 0.0, "ce": 0.0, "kd": 0.0, "mtp": 0.0}
        for micro in range(accum):
            x, y, d, td = loader.batch(cur_mix, args.micro_batch, args.seed, rank, step, micro)
            x, y, d, td = (t.to(device, non_blocking=True) for t in (x, y, d, td))
            teacher_logits = None
            if teacher is not None:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    teacher_logits = teacher(input_ids=x).logits
            sync = (micro == accum - 1) or not ddp
            with (nullcontext() if sync else model.no_sync()):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, loss, parts = model(x, y, doc_ids=d, target_doc_ids=td, teacher_logits=teacher_logits,
                                           kd_alpha=args.kd_alpha, kd_temperature=args.kd_temperature,
                                           mtp_weight=args.mtp_weight)
                (loss / accum).backward()
            sums["loss"] += loss.item() / accum
            sums["ce"] += parts["ce"].item() / accum
            if "kd" in parts:
                sums["kd"] += parts["kd"].item() / accum
            mtp_parts = [v.item() for k, v in parts.items() if k.startswith("mtp")]
            if mtp_parts:
                sums["mtp"] += sum(mtp_parts) / len(mtp_parts) / accum
            del teacher_logits

        gn = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip) if args.grad_clip > 0 else torch.tensor(0.0)
        for o in opts:
            o.step()
        for o in opts:
            o.zero_grad(set_to_none=True)
        step += 1
        tokens_done += step_tokens
        tok_log += step_tokens

        # Decisions that end in a collective (save barrier, stop) must be the same on every rank, or DDP hangs.
        # Rank 0 decides the clock-based ones, any rank can report a bad loss, and one all_reduce shares them.
        want_save = master and ((time.time() - t_last_save) / 60 >= args.save_every_min or step == total_steps)
        time_up = master and bool(args.max_hours) and (time.time() - t_start) / 3600 >= args.max_hours
        bad_loss = not math.isfinite(sums["loss"])
        if ddp:
            flags = torch.tensor([want_save, time_up, bad_loss], dtype=torch.int32, device=device)
            dist.all_reduce(flags, op=dist.ReduceOp.MAX)
            want_save, time_up, bad_loss = (bool(x) for x in flags.tolist())

        if bad_loss:
            log(f"Loss is not finite at step {step}. Stopping. Resume from the last checkpoint with a lower LR.")
            break

        if step % args.log_every == 0 or step == 1:
            if ddp:
                t = torch.tensor([sums["loss"], sums["ce"], sums["kd"], sums["mtp"]], device=device)
                dist.all_reduce(t, op=dist.ReduceOp.AVG)
                sums["loss"], sums["ce"], sums["kd"], sums["mtp"] = t.tolist()
            dt = time.time() - t_log
            tps = tok_log / max(dt, 1e-9)
            t_log, tok_log = time.time(), 0
            elapsed_h = (time.time() - t_start) / 3600
            eta_h = (total_steps - step) * step_tokens / max(tps, 1) / 3600
            log(f"step {step}/{total_steps} | loss {sums['loss']:.4f} ce {sums['ce']:.4f}"
                f"{' kd %.4f' % sums['kd'] if teacher is not None else ''} mtp {sums['mtp']:.4f} | "
                f"lr x{mult:.3f} | gnorm {float(gn):.2f} | {tps/1e3:.1f}K tok/s | "
                f"{tokens_done/1e9:.3f}B tok | {elapsed_h:.2f}h, eta {eta_h:.1f}h")
            row = dict(step=step, tokens=tokens_done, lr_mult=round(mult, 5), loss=sums["loss"], ce=sums["ce"],
                       kd=sums["kd"], mtp=sums["mtp"], grad_norm=float(gn), tok_per_sec=round(tps), elapsed_h=round(elapsed_h, 4))
            if step % args.eval_every == 0 or step == total_steps:
                v = evaluate()
                row.update(v)
                log("  val " + " ".join(f"{k[4:]} {val:.4f}" for k, val in v.items()))
            write_metrics(row)
        elif step % args.eval_every == 0 or step == total_steps:
            v = evaluate()
            log("  val " + " ".join(f"{k[4:]} {val:.4f}" for k, val in v.items()))
            write_metrics(dict(step=step, tokens=tokens_done, **v))

        if args.sample_every and step % args.sample_every == 0:
            sample()

        if want_save or time_up:
            if master:
                save_checkpoint(os.path.join(models_dir, f"ckpt_step{step}.pt"), raw_model, opts, step,
                                tokens_done, args, args.keep_last)
                log(f"  saved checkpoint at step {step}")
            t_last_save = time.time()
            if ddp:
                dist.barrier()
        if time_up:
            log(f"Reached --max_hours {args.max_hours}. Stopping.")
            break

    if master and step == total_steps:
        final = os.path.join(models_dir, "final_model.pt")
        torch.save(dict(model_state_dict=raw_model.state_dict(), config=cfg.to_dict(), step=step, tokens=tokens_done), final)
        log(f"Training done. Final weights: {final}")
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
