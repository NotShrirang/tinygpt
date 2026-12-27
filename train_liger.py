"""
TinyGPT2 pretraining on pre-tokenized FineWeb-Edu.

Run prepare_data.py first. Then:
    python train_liger.py                       # TinyGPT2 (95M), all prepared tokens
    python train_liger.py --tokens 2e9          # stop after 2B tokens
    python train_liger.py --model v2.1          # TinyGPT2.1 (183M)
    python train_liger.py --resume              # continue the latest checkpoint

What makes it fast and good (vs. the old script):
  1. Packed sequences from uint16 shards. No padding, no truncated documents,
     no tokenization during training.
  2. Whole-model torch.compile with plain cross-entropy. On this GPU this is
     ~1.6x faster than Liger fused loss under compile, and uses less memory.
  3. Muon for hidden weight matrices, AdamW for embeddings, norms and biases.
     Muon reaches the same loss with fewer tokens than AdamW.
  4. Warmup-stable-decay LR schedule (linear decay to 0 at the end).
  5. No dropout during pretraining (single pass over the data, so no overfitting).
  6. GPT-2 style scaled init for residual projections.

The architecture is unchanged, so checkpoints still work with sft.py, dpo.py,
inference.py, main.py, app.py and convert_to_hf.py.
"""
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import csv
import glob
import json
import math
import time
import random
import argparse
import threading
import queue
from dataclasses import asdict

import numpy as np
import torch
import torch.nn as nn
import tqdm

from tinygpt import TinyGPT2, TinyGPT2Config, TinyGPT2_1Config, Tokenizer

torch.set_float32_matmul_precision("high")
torch.backends.cudnn.benchmark = True

EVAL_PROMPTS = [
    "The meaning of life is",
    "In the year 2050, technology will",
    "The most important scientific discovery was",
    "The history of mathematics begins with",
    "Climate change is caused by",
    "The best way to learn programming is",
    "Artificial intelligence will transform",
    "The theory of relativity explains",
    "The human brain is capable of",
    "Democracy is a system of government where",
    "Photosynthesis is the process by which",
    "The first computer was invented",
]

# Per-model defaults. Tuned for an 8 GB RTX 3070 Ti Laptop GPU.
MODEL_PRESETS = {
    "v2": dict(config=TinyGPT2Config, micro_batch=16, out_dir="runs/tinygpt2_fineweb_edu"),
    "v2.1": dict(config=TinyGPT2_1Config, micro_batch=8, out_dir="runs/tinygpt2_1_fineweb_edu"),
}

class LossDiverged(RuntimeError):
    pass


ARCH_KEYS = ["vocab_size", "block_size", "n_embd", "n_head", "n_layer", "gqa_kv_head", "hidden_size"]


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
class TokenShards:
    """Random-order, non-overlapping windows of (block_size + 1) tokens over uint16 shards.

    The order is a fixed permutation, so resuming only needs the number of
    windows already consumed.
    """

    def __init__(self, paths, block_size, seed=1337):
        self.block_size = block_size
        self.shards = [np.memmap(p, dtype=np.uint16, mode="r") for p in paths]
        counts = [(len(s) - 1) // block_size for s in self.shards]
        shard_ids = np.concatenate([np.full(c, i, dtype=np.int32) for i, c in enumerate(counts)])
        offsets = np.concatenate([np.arange(c, dtype=np.int64) * block_size for c in counts])
        perm = np.random.default_rng(seed).permutation(len(shard_ids))
        self.shard_ids = shard_ids[perm]
        self.offsets = offsets[perm]
        self.num_windows = len(perm)
        self.num_tokens = self.num_windows * block_size

    def window(self, i):
        i %= self.num_windows
        s, o = self.shard_ids[i], self.offsets[i]
        return self.shards[s][o:o + self.block_size + 1]

    def batch(self, start, batch_size):
        arr = np.stack([self.window(start + j) for j in range(batch_size)]).astype(np.int64)
        t = torch.from_numpy(arr)
        return t[:, :-1].contiguous(), t[:, 1:].contiguous()


class Prefetcher:
    """Builds pinned CPU batches in a background thread so the GPU never waits."""

    def __init__(self, data, batch_size, start_window, depth=8):
        self.data, self.batch_size, self.next_window = data, batch_size, start_window
        self.q = queue.Queue(maxsize=depth)
        self.stop = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while not self.stop:
            x, y = self.data.batch(self.next_window, self.batch_size)
            self.next_window += self.batch_size
            self.q.put((x.pin_memory(), y.pin_memory()))

    def next(self, device):
        x, y = self.q.get()
        return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


# ----------------------------------------------------------------------------
# Model and optimizer
# ----------------------------------------------------------------------------
def build_model(model_config, pad_id, device):
    model = TinyGPT2(model_config, pad_id=pad_id)

    # Plain CE: fastest under full torch.compile on this GPU (Liger fused loss
    # inside a compiled graph used ~2.5x more memory and was slower).
    model.use_fused_loss = False
    model.loss_fn = nn.CrossEntropyLoss(ignore_index=pad_id)

    # GPT-2 style init: shrink residual output projections by 1/sqrt(2 * n_layer).
    std = 0.02 / math.sqrt(2 * model_config.n_layer)
    for block in model.blocks:
        nn.init.normal_(block.attn.out_proj.weight, mean=0.0, std=std)
        nn.init.normal_(block.ffwd[2].weight, mean=0.0, std=std)

    return model.to(device)


def build_optimizers(model, args):
    """Muon for 2D weights inside the blocks. AdamW for everything else."""
    muon_params, adam_decay, adam_no_decay = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if args.optimizer == "muon" and name.startswith("blocks.") and p.ndim == 2:
            muon_params.append(p)
        elif p.ndim >= 2:
            adam_decay.append(p)       # token embedding (tied with lm_head), or all matrices for adamw
        else:
            adam_no_decay.append(p)    # norms, biases

    adam = torch.optim.AdamW(
        [
            {"params": adam_decay, "weight_decay": args.weight_decay},
            {"params": adam_no_decay, "weight_decay": 0.0},
        ],
        lr=args.adam_lr, betas=(0.9, 0.95), eps=1e-8, fused=True,
    )
    optimizers = [adam]
    if muon_params:
        muon = torch.optim.Muon(
            muon_params, lr=args.muon_lr, momentum=0.95, nesterov=True,
            weight_decay=args.weight_decay, adjust_lr_fn="match_rms_adamw",
        )
        optimizers.append(muon)
    for opt in optimizers:
        for g in opt.param_groups:
            g["base_lr"] = g["lr"]
    return optimizers, len(muon_params)


def lr_multiplier(step, total_steps, warmup_steps, cooldown_frac):
    """Warmup-stable-decay: linear warmup, flat, then linear decay to 0."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    cooldown_start = int(total_steps * (1 - cooldown_frac))
    if step < cooldown_start:
        return 1.0
    return max(0.0, (total_steps - step) / max(1, total_steps - cooldown_start))


# ----------------------------------------------------------------------------
# Eval and checkpoints
# ----------------------------------------------------------------------------
@torch.no_grad()
def evaluate(cmodel, val_data, args, device):
    cmodel.eval()
    total = torch.zeros((), device=device)
    for i in range(args.eval_batches):
        x, y = val_data.batch(i * args.micro_batch, args.micro_batch)
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss, _ = cmodel(x, y)
        total += loss
    cmodel.train()
    return (total / args.eval_batches).item()


def sample_text(model, tokenizer, device):
    prompt = random.choice(EVAL_PROMPTS)
    idx = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        out = model.generate(idx, max_new_tokens=60, temperature=0.8, top_k=40)
    model.train()
    return tokenizer.decode(out[0].tolist())


def save_checkpoint(path, model, optimizers, step, windows_seen, tokens_seen, args, model_config, extra=None):
    ckpt = {
        "opt_step": step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dicts": [o.state_dict() for o in optimizers],
        "windows_seen": windows_seen,
        "total_tokens_processed": tokens_seen,
        # Architecture only, so sft.py keeps its own dropout setting.
        "config": {k: getattr(model_config, k) for k in ARCH_KEYS},
        "train_args": vars(args),
    }
    if extra:
        ckpt.update(extra)
    tmp = path + ".tmp"
    torch.save(ckpt, tmp)
    os.replace(tmp, path)


def step_checkpoints(models_dir):
    paths = glob.glob(os.path.join(models_dir, "ckpt_step*.pth"))
    return sorted(paths, key=lambda p: int(os.path.basename(p)[len("ckpt_step"):-len(".pth")]))


def latest_checkpoint(models_dir):
    candidates = step_checkpoints(models_dir)
    emergency = os.path.join(models_dir, "ckpt_emergency.pth")
    if os.path.exists(emergency):
        candidates.append(emergency)
    if not candidates:
        return None
    return max(candidates, key=lambda p: torch.load(p, map_location="cpu", weights_only=False, mmap=True)["opt_step"])


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="TinyGPT2 pretraining on FineWeb-Edu")
    parser.add_argument("--model", default="v2", choices=list(MODEL_PRESETS))
    parser.add_argument("--data_dir", default="data/fineweb_edu")
    parser.add_argument("--out_dir", default=None, help="Default depends on --model")
    parser.add_argument("--tokens", type=float, default=None, help="Tokens to train on (default: one pass over the train shards)")
    parser.add_argument("--batch_tokens", type=int, default=262_144, help="Tokens per optimizer step")
    parser.add_argument("--micro_batch", type=int, default=None, help="Sequences per forward pass (default depends on --model)")
    parser.add_argument("--optimizer", default="muon", choices=["muon", "adamw"])
    # Short test (8M tokens, 95M model): Muon 2e-3 -> val 5.53, 4e-3 -> 5.42, AdamW 2e-3 -> 6.49.
    parser.add_argument("--muon_lr", type=float, default=3e-3, help="Muon LR (AdamW-matched scale)")
    parser.add_argument("--adam_lr", type=float, default=2e-3, help="AdamW LR for embeddings, norms, biases")
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--warmup_steps", type=int, default=200)
    parser.add_argument("--cooldown_frac", type=float, default=0.3, help="Fraction of steps for the final LR decay")
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--eval_interval", type=int, default=250)
    parser.add_argument("--eval_batches", type=int, default=40)
    parser.add_argument("--save_interval", type=int, default=1000)
    parser.add_argument("--keep_checkpoints", type=int, default=3)
    parser.add_argument("--no_compile", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    preset = MODEL_PRESETS[args.model]
    args.micro_batch = args.micro_batch or preset["micro_batch"]
    args.out_dir = args.out_dir or preset["out_dir"]

    assert torch.cuda.is_available(), "This script needs a CUDA GPU."
    device = "cuda"
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    # Dropout off for pretraining: we see each token once, so it only slows learning.
    model_config = preset["config"](dropout=0.0)
    T = model_config.block_size
    tokens_per_micro = args.micro_batch * T
    assert args.batch_tokens % tokens_per_micro == 0, \
        f"--batch_tokens must be a multiple of micro_batch * block_size = {tokens_per_micro}"
    grad_accum = args.batch_tokens // tokens_per_micro

    # --- Data ---
    meta_path = os.path.join(args.data_dir, "meta.json")
    assert os.path.exists(meta_path), f"No data at {args.data_dir}. Run prepare_data.py first."
    with open(meta_path) as f:
        meta = json.load(f)
    train_data = TokenShards([os.path.join(args.data_dir, p) for p in meta["train_shards"]], T, seed=args.seed)
    val_data = TokenShards([os.path.join(args.data_dir, p) for p in meta["val_shards"]], T, seed=0)
    args.eval_batches = min(args.eval_batches, val_data.num_windows // args.micro_batch)

    train_tokens = int(args.tokens) if args.tokens else train_data.num_tokens
    total_steps = max(1, train_tokens // args.batch_tokens)
    if train_tokens > train_data.num_tokens:
        print(f"Warning: asked for {train_tokens:,} tokens but only {train_data.num_tokens:,} are prepared. "
              f"Data will repeat ({train_tokens / train_data.num_tokens:.2f} epochs).")

    # --- Output dirs ---
    models_dir = os.path.join(args.out_dir, "models")
    os.makedirs(models_dir, exist_ok=True)
    resume_path = latest_checkpoint(models_dir) if args.resume else None
    if not args.resume and step_checkpoints(models_dir):
        raise SystemExit(f"Checkpoints already exist in {models_dir}. Use --resume or a new --out_dir.")

    # --- Model, optimizers ---
    tokenizer = Tokenizer()
    model = build_model(model_config, tokenizer.pad_id, device)
    optimizers, n_muon = build_optimizers(model, args)
    n_params = sum(p.numel() for p in model.parameters())

    step, windows_seen, tokens_seen = 0, 0, 0
    if resume_path:
        print(f"Resuming from {resume_path}")
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        for opt, sd in zip(optimizers, ckpt["optimizer_state_dicts"]):
            opt.load_state_dict(sd)
        step, windows_seen, tokens_seen = ckpt["opt_step"], ckpt["windows_seen"], ckpt["total_tokens_processed"]
        del ckpt
    elif args.resume:
        print("--resume passed but no checkpoint found. Starting from scratch.")

    cmodel = model if args.no_compile else torch.compile(model)

    # --- Banner ---
    gpu = torch.cuda.get_device_name(0)
    vram = torch.cuda.get_device_properties(0).total_memory / 2**30
    print("=" * 64)
    print(f"  TinyGPT2 pretraining | model {args.model} ({n_params / 1e6:.1f}M params)")
    print("=" * 64)
    print(f"  GPU:            {gpu} ({vram:.1f} GB)")
    print(f"  Data:           {meta['dataset']} / {meta['name']}")
    print(f"                  {train_data.num_tokens / 1e9:.2f}B train tokens, {val_data.num_tokens / 1e6:.1f}M val tokens")
    print(f"  Model:          {model_config.n_layer} layers, {model_config.n_embd} dim, "
          f"{model_config.n_head} heads ({model_config.gqa_kv_head} KV), ctx {T}")
    print(f"  Batch:          {args.micro_batch} x {T} x {grad_accum} accum = {args.batch_tokens:,} tokens/step")
    print(f"  Steps:          {total_steps:,} ({total_steps * args.batch_tokens / 1e9:.2f}B tokens)")
    print(f"  Optimizer:      {args.optimizer} ({n_muon} Muon matrices), "
          f"muon_lr {args.muon_lr}, adam_lr {args.adam_lr}, wd {args.weight_decay}")
    print(f"  Schedule:       warmup {args.warmup_steps}, decay over last {args.cooldown_frac:.0%}")
    print(f"  Output:         {args.out_dir}")
    print("=" * 64)

    # --- Logging ---
    csv_path = os.path.join(args.out_dir, "training_metrics.csv")
    new_csv = not (resume_path and os.path.exists(csv_path))
    csv_file = open(csv_path, "w" if new_csv else "a", newline="")
    csv_writer = csv.writer(csv_file, quoting=csv.QUOTE_NONNUMERIC)
    if new_csv:
        csv_writer.writerow(["opt_step", "train_loss", "val_loss", "val_perplexity", "lr_mult",
                             "tokens_per_sec", "total_tokens_processed", "elapsed_time", "generated_text"])

    prefetch = Prefetcher(train_data, args.micro_batch, windows_seen)
    model.train()
    pbar = tqdm.tqdm(total=total_steps, initial=step, desc="Training", dynamic_ncols=True)
    run_start = time.time()
    best_val = float("inf")

    def checkpoint(tag, val_loss=None):
        path = os.path.join(models_dir, f"ckpt_{tag}.pth")
        save_checkpoint(path, model, optimizers, step, windows_seen, tokens_seen, args, model_config,
                        extra={"val_loss": val_loss})
        old = step_checkpoints(models_dir)[:-args.keep_checkpoints]
        for p in old:
            os.remove(p)
        return path

    try:
        while step < total_steps:
            t0 = time.time()

            # LR schedule and Muon momentum warmup (0.85 -> 0.95 over the first 300 steps).
            mult = lr_multiplier(step, total_steps, args.warmup_steps, args.cooldown_frac)
            for opt in optimizers:
                for g in opt.param_groups:
                    g["lr"] = g["base_lr"] * mult
                    if isinstance(opt, torch.optim.Muon):
                        g["momentum"] = 0.85 + 0.10 * min(1.0, step / 300)

            loss_sum = torch.zeros((), device=device)
            for _ in range(grad_accum):
                x, y = prefetch.next(device)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _, loss, _ = cmodel(x, y)
                loss_sum += loss.detach()
                (loss / grad_accum).backward()

            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            for opt in optimizers:
                opt.step()
            for opt in optimizers:
                opt.zero_grad(set_to_none=True)

            step += 1
            windows_seen += grad_accum * args.micro_batch
            tokens_seen += args.batch_tokens
            train_loss = (loss_sum / grad_accum).item()  # one GPU sync per step
            if not math.isfinite(train_loss):
                raise LossDiverged(f"Loss became {train_loss} at step {step}. Resume from the last good "
                                   f"checkpoint with lower --muon_lr / --adam_lr.")
            tok_s = args.batch_tokens / (time.time() - t0)
            pbar.update(1)
            pbar.set_description(f"loss {train_loss:.4f} | {tok_s / 1000:.1f}k tok/s")

            if step % args.eval_interval == 0 or step == total_steps:
                val_loss = evaluate(cmodel, val_data, args, device)
                text = sample_text(model, tokenizer, device)
                elapsed = time.time() - run_start
                tqdm.tqdm.write(f"\n[step {step}] train {train_loss:.4f} | val {val_loss:.4f} "
                                f"(ppl {math.exp(val_loss):.1f}) | {tokens_seen / 1e9:.3f}B tokens | "
                                f"{elapsed / 3600:.2f} h\n  > {text!r}\n")
                csv_writer.writerow([step, train_loss, val_loss, math.exp(val_loss), mult, tok_s,
                                     tokens_seen, elapsed, text])
                csv_file.flush()
                if val_loss < best_val:
                    best_val = val_loss

            if step % args.save_interval == 0 and step < total_steps:
                checkpoint(f"step{step}")

    except KeyboardInterrupt:
        tqdm.tqdm.write("\nInterrupted. Saving emergency checkpoint...")
        tqdm.tqdm.write(f"Saved {checkpoint('emergency')}. Resume with --resume.")
        return
    except LossDiverged:
        raise  # weights are already bad, so do not save them
    except Exception:
        tqdm.tqdm.write("\nTraining crashed. Saving emergency checkpoint...")
        checkpoint("emergency")
        raise
    finally:
        prefetch.stop = True
        pbar.close()
        csv_file.close()

    # Final weights: full checkpoint (works with sft.py / convert_to_hf.py) plus
    # a weights-only state_dict (works with TinyGPT2.from_pretrained / main.py).
    final_ckpt = checkpoint(f"step{step}")
    final_weights = os.path.join(models_dir, "final_model.pth")
    torch.save(model.state_dict(), final_weights)
    print(f"\nDone. {tokens_seen / 1e9:.2f}B tokens in {(time.time() - run_start) / 3600:.2f} h. Best val loss {best_val:.4f}")
    print(f"Checkpoint:    {final_ckpt}")
    print(f"Final weights: {final_weights}")
    print(f"Metrics:       {csv_path}")


if __name__ == "__main__":
    main()
