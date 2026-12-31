"""DPO (direct preference optimization) for TinyGPT3 after SFT, on one GPU.

1. Data: UltraFeedback preference pairs (a prompt, a better answer and a worse answer), or a
   --pairs_file from build_chat_data.py (multi-turn chats), in the <|im_start|> chat format.
   Pairs with a small score gap or that are too long are dropped. Only the last answer is
   scored, because the earlier turns are the same in both.
2. The starting (SFT) model is the reference. Its log-probs for every pair are computed once and
   cached, so only one model sits in GPU memory during training.
3. Loss: -log sigmoid(beta * (policy-vs-reference gain on the better answer minus the gain on the
   worse one)). --sft_alpha adds a little next-token loss on the better answer, which keeps a
   small model from drifting.
4. Checkpoints to <out_dir>/models every --save_every_min minutes. Ctrl-C saves one and exits,
   --resume continues. Final weights: <out_dir>/models/tinygpt3_dpo_final.pt.

Example:
    python scripts/dpo_tinygpt3.py --init_from runs/tinygpt3_sft/models/tinygpt3_sft_final.pt \
        --out_dir runs/tinygpt3_dpo --pairs 20000
"""
import argparse
import csv
import glob
import json
import os
import random
import signal
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from tinygpt.tinygpt3 import TinyGPT3, TinyGPT3Config
from train_tinygpt3 import build_optimizers, lr_multiplier
from sft_tinygpt3 import FIXED_PROMPTS, MEMORY_PROBE, TOKENIZER, log, samples, save, tokenize

DATASET = "HuggingFaceH4/ultrafeedback_binarized"


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def last_turn_only(ids, mask):
    """Keep the loss mask on the last assistant reply only (earlier turns are the same in both answers)."""
    mask = list(mask)
    end = max((i for i, m in enumerate(mask) if m), default=-1)
    start = end
    while start > 0 and mask[start - 1]:
        start -= 1
    return ids, [start <= i <= end for i in range(len(mask))]


def build_pairs(args, tok):
    """List of (chosen_ids, chosen_mask, rejected_ids, rejected_mask). Cached in <out_dir>/data."""
    path = os.path.join(args.out_dir, "data", "pairs.jsonl")
    settings = dict(pairs=args.pairs, val_pairs=args.val_pairs, max_len=args.max_len,
                    min_gap=args.min_gap, seed=args.seed, version=1)
    if args.pairs_file:
        settings["pairs_file"] = os.path.abspath(args.pairs_file)
    if os.path.exists(path):
        with open(path) as f:
            if json.loads(f.readline()) == settings:
                rows = [json.loads(line) for line in f]
                log(f"Loaded {len(rows):,} cached pairs from {path}")
                return rows[:-args.val_pairs], rows[-args.val_pairs:]

    if args.pairs_file:  # already filtered by build_chat_data.py: no scores here
        with open(args.pairs_file) as f:
            ds = [json.loads(line) for line in f]
    else:
        from datasets import load_dataset
        ds = load_dataset(DATASET, split="train_prefs")
    order = np.random.default_rng(args.seed).permutation(len(ds))
    rows, stats = [], {"small gap": 0, "too long": 0, "same answer": 0}
    for i in order:
        r = ds[int(i)]
        if "score_chosen" in r and r["score_chosen"] - r["score_rejected"] < args.min_gap:
            stats["small gap"] += 1
            continue
        if r["chosen"][-1]["content"].strip() == r["rejected"][-1]["content"].strip():
            stats["same answer"] += 1
            continue
        c, cm = last_turn_only(*tokenize(tok, r["chosen"]))
        j, jm = last_turn_only(*tokenize(tok, r["rejected"]))
        if max(len(c), len(j)) > args.max_len + 1:
            stats["too long"] += 1
            continue
        rows.append((c, cm, j, jm))
        if len(rows) >= args.pairs + args.val_pairs:
            break
    log(f"Pairs: {len(rows):,} kept, dropped {stats}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(json.dumps(settings) + "\n")
        for row in rows:
            f.write(json.dumps(row) + "\n")
    return rows[:-args.val_pairs], rows[-args.val_pairs:]


def pair_batch(row, eos_id, device):
    """Chosen and rejected as a batch of 2, right-padded. Returns inputs x and targets y (-100 = no loss)."""
    c, cm, j, jm = row
    T = max(len(c), len(j)) - 1
    x = torch.full((2, T), eos_id, dtype=torch.long)
    y = torch.full((2, T), -100, dtype=torch.long)
    for b, (ids, mask) in enumerate(((c, cm), (j, jm))):
        ids_t = torch.tensor(ids)
        n = len(ids) - 1
        x[b, :n] = ids_t[:-1]
        y[b, :n] = ids_t[1:].masked_fill(~torch.tensor(mask[1:]), -100)
    return x.to(device), y.to(device)


# ----------------------------------------------------------------------------
# Log-probs
# ----------------------------------------------------------------------------
def _logp_chunk(h, W, y):
    """Sum of target log-probs over a chunk of positions, in fp32 (bf16 logits are too coarse for DPO)."""
    with torch.autocast("cuda", enabled=False):
        logits = h.float() @ W.float().t()
        lp = logits.log_softmax(-1).gather(-1, y.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (lp * (y != -100)).sum(-1)


def seq_logps(model, x, y, chunk=512):
    """Total log-prob of the target tokens of each sequence (B,), and the token count (B,)."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = model.norm_f(model.trunk(x))
    W = model.lm_head.weight
    total = torch.zeros(x.size(0), device=x.device)
    for i in range(0, x.size(1), chunk):
        if torch.is_grad_enabled():
            total = total + checkpoint(_logp_chunk, h[:, i:i + chunk], W, y[:, i:i + chunk], use_reentrant=False)
        else:
            total = total + _logp_chunk(h[:, i:i + chunk], W, y[:, i:i + chunk])
    return total, (y != -100).sum(-1)


@torch.no_grad()
def reference_logps(model, rows, eos_id, device, cache_path, init_from):
    """Log-probs of the starting model for every pair. Cached, and reused only for the same
    starting checkpoint (path and file time) and the same number of pairs."""
    key = dict(init_from=os.path.abspath(init_from), mtime=os.path.getmtime(init_from), n=len(rows))
    key_path = cache_path + ".json"
    if os.path.exists(cache_path) and os.path.exists(key_path) and json.load(open(key_path)) == key:
        ref = np.load(cache_path)
        if len(ref) == len(rows):
            log(f"Loaded reference log-probs from {cache_path}")
            return ref
    model.eval()
    ref = np.zeros((len(rows), 2), dtype=np.float64)
    t0 = time.time()
    for i, row in enumerate(rows):
        x, y = pair_batch(row, eos_id, device)
        lp, _ = seq_logps(model, x, y)
        ref[i] = lp.double().cpu().numpy()
        if (i + 1) % 2000 == 0:
            log(f"  reference log-probs {i+1:,}/{len(rows):,} ({(time.time()-t0)/60:.1f} min)")
    np.save(cache_path, ref)
    json.dump(key, open(key_path, "w"))
    model.train()
    return ref


@torch.no_grad()
def evaluate(model, rows, ref, eos_id, device, beta):
    """Reward accuracy (better answer gets the higher reward) and mean reward margin."""
    model.eval()
    acc, margins = [], []
    for row, (rc, rj) in zip(rows, ref):
        x, y = pair_batch(row, eos_id, device)
        lp, _ = seq_logps(model, x, y)
        m = beta * ((lp[0].item() - rc) - (lp[1].item() - rj))
        margins.append(m)
        acc.append(m > 0)
    model.train()
    return float(np.mean(acc)), float(np.mean(margins))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init_from", required=True, help="SFT checkpoint (also the reference model)")
    ap.add_argument("--out_dir", default="runs/tinygpt3_dpo")
    ap.add_argument("--pairs_file", default=None,
                    help="JSONL of {'chosen': [...], 'rejected': [...]} chats (from build_chat_data.py) "
                         "instead of UltraFeedback")
    ap.add_argument("--pairs", type=int, default=20000)
    ap.add_argument("--val_pairs", type=int, default=300)
    ap.add_argument("--max_len", type=int, default=1024, help="Max tokens of prompt + answer")
    ap.add_argument("--min_gap", type=float, default=1.0, help="Min score gap between the two answers")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--sft_alpha", type=float, default=0.2, help="Weight of next-token loss on the better answer")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch_pairs", type=int, default=32, help="Pairs per optimizer step")
    ap.add_argument("--muon_lr", type=float, default=1e-5)
    ap.add_argument("--adam_lr", type=float, default=5e-6)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--warmup_steps", type=int, default=20)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--eval_every", type=int, default=50)
    ap.add_argument("--save_every_min", type=float, default=20)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max_steps", type=int, default=0, help="Stop after this many steps (0 = all; for tests)")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = False   # full fp32 for the log-prob matmuls
    models_dir = os.path.join(args.out_dir, "models")
    os.makedirs(models_dir, exist_ok=True)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")

    ck = torch.load(args.init_from, map_location="cpu", weights_only=False, mmap=True)
    cfg = TinyGPT3Config.from_dict({**ck["config"], "mtp_depth": 0})
    model = TinyGPT3(cfg)
    sd = {k.removeprefix("_orig_mod.").removeprefix("module."): v for k, v in ck["model_state_dict"].items()}
    model.load_state_dict({k: v for k, v in sd.items() if not k.startswith("mtp.")})
    del ck, sd
    model.to(device)
    model.grad_checkpoint = True

    train, val = build_pairs(args, tok)
    data_dir = os.path.join(args.out_dir, "data")
    ref_train = reference_logps(model, train, cfg.eos_id, device, os.path.join(data_dir, "ref_train.npy"), args.init_from)
    ref_val = reference_logps(model, val, cfg.eos_id, device, os.path.join(data_dir, "ref_val.npy"), args.init_from)

    opts, _ = build_optimizers(model, args)
    total_steps = len(train) * args.epochs // args.batch_pairs
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    rng = np.random.default_rng(args.seed)
    order = np.concatenate([rng.permutation(len(train)) for _ in range(args.epochs)])

    step = 0
    if args.resume:
        files = glob.glob(os.path.join(models_dir, "dpo_step*.pt"))
        if files:
            path = max(files, key=os.path.getmtime)
            ck = torch.load(path, map_location="cpu", weights_only=False)
            model.load_state_dict(ck["model_state_dict"])
            for o, s in zip(opts, ck["optimizers"]):
                o.load_state_dict(s)
            step = ck["step"]
            del ck
            log(f"Resumed from {path} at step {step}")

    log(f"DPO: {len(train):,} pairs, {total_steps:,} steps of {args.batch_pairs} pairs | beta {args.beta} | "
        f"sft_alpha {args.sft_alpha} | lr muon {args.muon_lr} adam {args.adam_lr}")

    stop = {"flag": False}

    def on_sigint(sig, frame):
        if stop["flag"]:
            raise KeyboardInterrupt
        stop["flag"] = True
        log("Ctrl-C: saving a checkpoint after this step (press again to quit without saving)")
    signal.signal(signal.SIGINT, on_sigint)

    metrics_path = os.path.join(args.out_dir, "metrics.csv")
    new_file = not os.path.exists(metrics_path)
    mf = open(metrics_path, "a", newline="")
    mw = csv.writer(mf)
    if new_file:
        mw.writerow(["step", "loss", "reward_acc", "margin", "val_acc", "val_margin", "lr_mult", "grad_norm", "time"])
    sample_path = os.path.join(args.out_dir, "samples.jsonl")

    if step == 0:
        a, m = evaluate(model, val, ref_val, cfg.eos_id, device, args.beta)
        log(f"step 0 | val reward acc {a:.3f} | margin {m:.3f}")
        mw.writerow([0, "", "", "", f"{a:.4f}", f"{m:.4f}", 0, "", time.strftime("%F %T")]); mf.flush()

    model.train()
    t_save, t_log = time.time(), time.time()
    sample_rng = random.Random(args.seed)
    while step < total_steps and not stop["flag"]:
        mult = lr_multiplier(step, total_steps, args.warmup_steps, 1.0)
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["base_lr"] * mult
        loss_sum, accs, margins = 0.0, [], []
        for k in range(args.batch_pairs):
            idx = int(order[step * args.batch_pairs + k])
            x, y = pair_batch(train[idx], cfg.eos_id, device)
            lp, n = seq_logps(model, x, y)
            rc, rj = (torch.tensor(v, device=device, dtype=torch.float32) for v in ref_train[idx])
            logits = args.beta * ((lp[0] - rc) - (lp[1] - rj))
            loss = -F.logsigmoid(logits)
            if args.sft_alpha > 0:
                loss = loss + args.sft_alpha * (-lp[0] / n[0].clamp(min=1))
            (loss / args.batch_pairs).backward()
            loss_sum += loss.item() / args.batch_pairs
            accs.append(logits.item() > 0)
            margins.append(logits.item())
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        step += 1

        if step % 5 == 0 or step == total_steps:
            dt = (time.time() - t_log) / 5
            log(f"step {step}/{total_steps} | loss {loss_sum:.4f} | reward acc {np.mean(accs):.2f} | "
                f"margin {np.mean(margins):.3f} | gnorm {gn:.2f} | {dt:.1f}s/step | eta {(total_steps-step)*dt/3600:.1f}h")
            mw.writerow([step, f"{loss_sum:.4f}", f"{np.mean(accs):.3f}", f"{np.mean(margins):.4f}", "", "",
                         f"{mult:.4f}", f"{gn:.3f}", time.strftime("%F %T")]); mf.flush()
            t_log = time.time()

        if step % args.eval_every == 0 or step == total_steps:
            a, m = evaluate(model, val, ref_val, cfg.eos_id, device, args.beta)
            log(f"step {step} | val reward acc {a:.3f} | margin {m:.3f}")
            mw.writerow([step, "", "", "", f"{a:.4f}", f"{m:.4f}", "", "", time.strftime("%F %T")]); mf.flush()
            outs = samples(model, tok, FIXED_PROMPTS[:2] + [MEMORY_PROBE] + sample_rng.sample(FIXED_PROMPTS[2:], 1),
                           device, im_end)
            with open(sample_path, "a") as f:
                for p, o in outs:
                    f.write(json.dumps(dict(step=step, prompt=p, output=o)) + "\n")
            for p, o in outs:
                log(f"  Q: {p[:100]!r}\n             A: {o[:300]!r}")
            t_log = time.time()

        if time.time() - t_save > args.save_every_min * 60 or stop["flag"]:
            save(os.path.join(models_dir, f"dpo_step{step}.pt"), model, opts, step, args, prefix="dpo_step")
            log(f"Saved checkpoint at step {step}")
            t_save = time.time()

    if step >= total_steps:
        final = os.path.join(models_dir, "tinygpt3_dpo_final.pt")
        torch.save(dict(model_state_dict=model.state_dict(), config=cfg.to_dict(), step=step,
                        base=args.init_from), final)
        log(f"DPO done. Final weights: {final}")
    else:
        log(f"Stopped at step {step}/{total_steps}. Continue with the same command plus --resume.")


if __name__ == "__main__":
    main()
