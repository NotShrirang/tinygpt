"""Supervised fine-tuning (SFT) of TinyGPT3 on chat data, on one GPU.

1. Data: smol-smoltalk conversations (or a --data_file from build_chat_data.py) plus short
   small-talk examples, in the <|im_start|> chat format that inference.py uses. Only assistant
   turns (and their <|im_end|>) are trained.
2. --max_tokens picks a random subset of conversations up to that many tokens.
3. Whole conversations are packed into --seq_len windows (never cut). Attention and the
   Gated DeltaNet state do not cross conversations.
4. Muon + AdamW like pretraining, lower learning rates, short warmup, then linear decay to 0.
5. Checkpoints go to <out_dir>/models every --save_every_min minutes. Ctrl-C saves one and
   exits. --resume continues from the newest one with the same data order.
6. Final weights: <out_dir>/models/tinygpt3_sft_final.pt (loads in inference.py with --checkpoint).

Example:
    python scripts/sft_tinygpt3.py --init_from runs/tinygpt3/models/ckpt_step11565.pt \
        --out_dir runs/tinygpt3_sft --max_tokens 100M
"""
import argparse
import csv
import glob
import json
import math
import os
import random
import signal
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # less fragmentation on 8 GB GPUs

import numpy as np
import torch

from tinygpt.tinygpt3 import TinyGPT3, TinyGPT3Config
from train_tinygpt3 import build_optimizers, lr_multiplier, parse_tokens

TOKENIZER = "HuggingFaceTB/SmolLM2-360M"
DATASET = "HuggingFaceTB/smol-smoltalk"
FIXED_PROMPTS = [
    "Hi",
    "Write a haiku about rain.",
    "Explain how vaccines work to a 10 year old.",
    "What is 15% of 80? Show your steps.",
    "Give me three tips to sleep better.",
]
# A short chat that ends in a question about the chat itself (memory across turns).
MEMORY_PROBE = [
    dict(role="user", content="Hi, I'm Priya. What is photosynthesis?"),
    dict(role="assistant", content="Photosynthesis is how plants use sunlight, water and carbon dioxide "
                                   "to make sugar and oxygen."),
    dict(role="user", content="Which gas do plants give off?"),
    dict(role="assistant", content="Plants give off oxygen."),
    dict(role="user", content="What's my name, and what did I ask first?"),
]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def chatml(messages):
    """Full conversation text and the character spans that are trained (assistant replies)."""
    text, spans = "", []
    for m in messages:
        head = f"<|im_start|>{m['role']}\n"
        body = f"{m['content']}<|im_end|>"
        if m["role"] == "assistant":
            spans.append((len(text) + len(head), len(text) + len(head) + len(body)))
        text += head + body + "\n"
    return text, spans


def tokenize(tok, messages):
    """Token ids and a loss mask (True = train on this token)."""
    text, spans = chatml(messages)
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    ids, mask = enc["input_ids"], []
    for s, e in enc["offset_mapping"]:
        mask.append(any(a <= s and e <= b and e > s for a, b in spans))
    return ids, mask


def small_talk(rng, n):
    """Short greetings and replies, so the model answers 'Hi' like an assistant."""
    from sft import small_talk_variants
    return [[dict(role="user", content=u), dict(role="assistant", content=r)]
            for u, r in small_talk_variants(rng, n)]


def pack(convs, seq_len, eos_id):
    """Best-fit packing of (ids, mask) conversations into windows of seq_len + 1 tokens.
    Returns tokens (N, L), mask (N, L) and doc ids (N, L) with L = seq_len + 1."""
    import bisect
    L = seq_len + 1
    convs = sorted(convs, key=lambda c: -len(c[0]))
    bins, free = [], []          # free: sorted list of (space left, bin index)
    for ids, mask in convs:
        n = len(ids)
        i = bisect.bisect_left(free, (n, -1))
        if i < len(free):
            space, b = free.pop(i)
            bins[b].append((ids, mask))
            if space - n > 0:
                bisect.insort(free, (space - n, b))
        else:
            bins.append([(ids, mask)])
            if L - n > 0:
                bisect.insort(free, (L - n, len(bins) - 1))
    toks = np.full((len(bins), L), eos_id, dtype=np.int32)
    msk = np.zeros((len(bins), L), dtype=bool)
    docs = np.zeros((len(bins), L), dtype=np.int16)
    for b, items in enumerate(bins):
        pos = 0
        for d, (ids, mask) in enumerate(items):
            toks[b, pos:pos + len(ids)] = ids
            msk[b, pos:pos + len(ids)] = mask
            docs[b, pos:pos + len(ids)] = d
            pos += len(ids)
        docs[b, pos:] = len(items)   # padding is its own document
    return toks, msk, docs


def build_data(args, tok, eos_id):
    """Tokenize and pack once, then cache in <out_dir>/data."""
    data_dir = os.path.join(args.out_dir, "data")
    settings = dict(max_tokens=args.max_tokens, seq_len=args.seq_len, small_talk=args.small_talk,
                    val_convs=args.val_convs, seed=args.seed, version=1)
    if args.data_file:
        settings["data_file"] = os.path.abspath(args.data_file)
    meta_path = os.path.join(data_dir, "meta.json")
    if os.path.exists(meta_path) and json.load(open(meta_path))["settings"] == settings:
        log(f"Loading cached SFT data from {data_dir}")
        load = lambda n: np.load(os.path.join(data_dir, n))
        meta = json.load(open(meta_path))
        return [load(f"train_{k}.npy") for k in ("tok", "mask", "doc")], \
               [load(f"val_{k}.npy") for k in ("tok", "mask", "doc")], meta["val_prompts"]

    from datasets import load_dataset
    if args.data_file:  # JSONL with a "messages" list per line (build_chat_data.py)
        ds = load_dataset("json", data_files=args.data_file, split="train").select_columns(["messages"])
    else:
        ds = load_dataset(DATASET, split="train")
    order = np.random.default_rng(args.seed).permutation(len(ds))
    rng = random.Random(args.seed)

    val_rows = [ds[int(i)]["messages"] for i in order[:args.val_convs]]
    val_prompts = [m[1]["content"] if m[0]["role"] == "system" else m[0]["content"]
                   for m in val_rows if len(m) >= 2]

    # Take ~15% more rows than the budget needs (mean ~900 tokens each), then stop at the budget.
    # A --data_file is already sized, so all of it is read.
    n_rows = len(ds) - args.val_convs
    if not args.data_file:
        n_rows = min(n_rows, int(args.max_tokens / 900 * 1.15) + 1000)
    sel = ds.select(order[args.val_convs:args.val_convs + n_rows].tolist())

    def enc(batch):
        out = {"ids": [], "mask": []}
        for msgs in batch["messages"]:
            ids, mask = tokenize(tok, msgs)
            out["ids"].append(ids)
            out["mask"].append(mask)
        return out

    log(f"Tokenizing {n_rows:,} conversations")
    sel = sel.map(enc, batched=True, batch_size=256, num_proc=max(1, (os.cpu_count() or 2) // 2),
                  remove_columns=sel.column_names)
    train, total, skipped = [], 0, 0
    for row in sel:
        ids, mask = row["ids"], row["mask"]
        if len(ids) > args.seq_len + 1 or not any(mask):
            skipped += 1
            continue
        train.append((ids, mask))
        total += len(ids)
        if total >= args.max_tokens:
            break
    for msgs in small_talk(rng, args.small_talk):
        train.append(tokenize(tok, msgs))
    val = [tokenize(tok, m) for m in val_rows]
    val = [(i, m) for i, m in val if len(i) <= args.seq_len + 1]
    log(f"Conversations: {len(train):,} train ({total/1e6:.1f}M tokens, {skipped:,} too long skipped), "
        f"{len(val):,} val")

    tr, va = pack(train, args.seq_len, eos_id), pack(val, args.seq_len, eos_id)
    os.makedirs(data_dir, exist_ok=True)
    for prefix, arrs in (("train", tr), ("val", va)):
        for k, a in zip(("tok", "mask", "doc"), arrs):
            np.save(os.path.join(data_dir, f"{prefix}_{k}.npy"), a)
    fill = sum(len(i) for i, _ in train) / tr[0].size
    json.dump(dict(settings=settings, val_prompts=val_prompts, train_windows=len(tr[0]),
                   val_windows=len(va[0]), fill=float(fill)), open(meta_path, "w"))
    log(f"Packed into {len(tr[0]):,} train windows ({fill:.1%} filled), {len(va[0]):,} val windows")
    return list(tr), list(va), val_prompts


def get_batch(arrs, rows, device):
    tok, mask, doc = (torch.from_numpy(a[rows]) for a in arrs)
    x, y = tok[:, :-1].long(), tok[:, 1:].long()
    y = y.masked_fill(~mask[:, 1:], -100)
    d, td = doc[:, :-1].long(), doc[:, 1:].long()
    return [t.to(device, non_blocking=True) for t in (x, y, d, td)]


# ----------------------------------------------------------------------------
# Eval
# ----------------------------------------------------------------------------
@torch.no_grad()
def val_loss(model, val, micro_batch, device):
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(val[0]), micro_batch):
        x, y, d, td = get_batch(val, np.arange(i, min(i + micro_batch, len(val[0]))), device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss, _ = model(x, y, doc_ids=d, target_doc_ids=td, mtp_weight=0.0)
        k = int((y != -100).sum())
        tot, n = tot + loss.item() * k, n + k
    model.train()
    return tot / max(1, n)


@torch.no_grad()
def samples(model, tok, prompts, device, im_end, max_new=160):
    """Answers to prompts. A prompt is a user message, or a list of chat messages ending with a user turn."""
    out = []
    for p in prompts:
        msgs = p if isinstance(p, list) else [dict(role="user", content=p)]
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs)
        ids = tok(text + "<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
        x = torch.tensor([ids], device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = model.generate(x, max_new, temperature=0.7, top_k=20, top_p=0.8, presence_penalty=1.5,
                               eos_id=im_end)
        out.append((msgs[-1]["content"], tok.decode(y[0, len(ids):].tolist(), skip_special_tokens=True).strip()))
    return out


# ----------------------------------------------------------------------------
# Checkpoints
# ----------------------------------------------------------------------------
def save(path, model, opts, step, args, keep_last=2, prefix="sft_step"):
    """Full checkpoint (weights, optimizers, step). Keeps the newest keep_last <prefix>*.pt files."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(dict(model_state_dict=model.state_dict(), config=model.config.to_dict(),
                    optimizers=[o.state_dict() for o in opts], step=step, args=vars(args)), tmp)
    os.replace(tmp, path)
    old = sorted(glob.glob(os.path.join(os.path.dirname(path), f"{prefix}*.pt")), key=os.path.getmtime)
    for f in old[:-keep_last]:
        os.remove(f)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init_from", required=True, help="Pretrained TinyGPT3 checkpoint")
    ap.add_argument("--out_dir", default="runs/tinygpt3_sft")
    ap.add_argument("--max_tokens", type=parse_tokens, default=100_000_000,
                    help="Tokens of smol-smoltalk to use, e.g. 100M (the full set is ~418M)")
    ap.add_argument("--data_file", default=None,
                    help="JSONL of {'messages': [...]} chats (from build_chat_data.py) instead of smol-smoltalk")
    ap.add_argument("--small_talk", type=int, default=6000, help="Extra greeting examples")
    ap.add_argument("--val_convs", type=int, default=500)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--seq_len", type=int, default=2048)
    ap.add_argument("--micro_batch", type=int, default=2)
    ap.add_argument("--batch_tokens", type=parse_tokens, default=65536, help="Tokens per optimizer step")
    ap.add_argument("--muon_lr", type=float, default=6e-4)
    ap.add_argument("--adam_lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--warmup_steps", type=int, default=50)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--grad_checkpoint", type=int, default=1)
    ap.add_argument("--loss_chunk", type=int, default=1024, help="Tokens per logits chunk in the loss (memory)")
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--save_every_min", type=float, default=20)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max_steps", type=int, default=0, help="Stop after this many steps (0 = all; for tests)")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    models_dir = os.path.join(args.out_dir, "models")
    os.makedirs(models_dir, exist_ok=True)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")

    # Model: pretrained weights without the MTP heads (not needed for SFT or chat).
    ck = torch.load(args.init_from, map_location="cpu", weights_only=False, mmap=True)
    cfg = TinyGPT3Config.from_dict({**ck["config"], "mtp_depth": 0})
    model = TinyGPT3(cfg)
    sd = {k.removeprefix("_orig_mod.").removeprefix("module."): v for k, v in ck["model_state_dict"].items()}
    sd = {k: v for k, v in sd.items() if not k.startswith("mtp.")}
    model.load_state_dict(sd)
    base_step = ck.get("step")
    del ck, sd
    train, val, val_prompts = build_data(args, tok, cfg.eos_id)

    model.to(device)
    model.grad_checkpoint = bool(args.grad_checkpoint)
    model.loss_chunk = args.loss_chunk
    if args.compile:
        for block in model.blocks:
            if block.kind == "attn":
                block.mixer.compile()
            block.mlp.compile()
    opts, _ = build_optimizers(model, args)

    accum = max(1, args.batch_tokens // (args.micro_batch * args.seq_len))
    per_step = accum * args.micro_batch
    n_win = len(train[0])
    total_steps = max(1, int(n_win * args.epochs) // per_step)
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    rng = np.random.default_rng(args.seed)
    order = np.concatenate([rng.permutation(n_win) for _ in range(math.ceil(args.epochs) + 1)])

    step = 0
    if args.resume:
        files = glob.glob(os.path.join(models_dir, "sft_step*.pt"))
        if files:
            path = max(files, key=os.path.getmtime)
            ck = torch.load(path, map_location="cpu", weights_only=False)
            model.load_state_dict(ck["model_state_dict"])
            for o, s in zip(opts, ck["optimizers"]):
                o.load_state_dict(s)
            step = ck["step"]
            del ck
            log(f"Resumed from {path} at step {step}")
        else:
            log("No SFT checkpoint to resume from, starting fresh")

    loss_tokens = int(train[1][:, 1:].sum())
    log(f"Base: {args.init_from} (pretrain step {base_step}) | {model.num_params()/1e6:.0f}M params")
    log(f"Data: {n_win:,} windows x {args.seq_len} | {loss_tokens/1e6:.1f}M trained tokens per epoch")
    log(f"Steps: {total_steps:,} | micro {args.micro_batch} x accum {accum} = {per_step} windows "
        f"({per_step*args.seq_len/1e3:.0f}K tokens) per step | lr muon {args.muon_lr} adam {args.adam_lr}")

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
        mw.writerow(["step", "loss", "val_loss", "lr_mult", "grad_norm", "tok_per_s", "time"])
    sample_path = os.path.join(args.out_dir, "samples.jsonl")

    if step == 0:
        v = val_loss(model, val, args.micro_batch, device)
        log(f"step 0 | val loss {v:.4f}")
        mw.writerow([0, "", f"{v:.4f}", 0, "", "", time.strftime("%F %T")]); mf.flush()

    model.train()
    t_save, t_log, tok_log = time.time(), time.time(), 0
    sample_rng = random.Random(args.seed)
    while step < total_steps and not stop["flag"]:
        mult = lr_multiplier(step, total_steps, args.warmup_steps, 1.0)
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["base_lr"] * mult
        loss_sum = 0.0
        for micro in range(accum):
            rows = order[(step * per_step + micro * args.micro_batch):(step * per_step + (micro + 1) * args.micro_batch)]
            x, y, d, td = get_batch(train, np.sort(rows), device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss, _ = model(x, y, doc_ids=d, target_doc_ids=td, mtp_weight=0.0)
            (loss / accum).backward()
            loss_sum += loss.item() / accum
            tok_log += x.numel()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        step += 1

        if step % 10 == 0 or step == total_steps:
            dt = time.time() - t_log
            tps = tok_log / dt
            eta = (total_steps - step) * per_step * args.seq_len / tps / 3600
            log(f"step {step}/{total_steps} | loss {loss_sum:.4f} | lr x{mult:.3f} | gnorm {gn:.2f} | "
                f"{tps/1e3:.1f}K tok/s | eta {eta:.1f}h")
            mw.writerow([step, f"{loss_sum:.4f}", "", f"{mult:.4f}", f"{gn:.3f}", f"{tps:.0f}", time.strftime("%F %T")])
            mf.flush()
            t_log, tok_log = time.time(), 0

        if step % args.eval_every == 0 or step == total_steps:
            v = val_loss(model, val, args.micro_batch, device)
            log(f"step {step} | val loss {v:.4f}")
            mw.writerow([step, "", f"{v:.4f}", "", "", "", time.strftime("%F %T")]); mf.flush()
            prompts = FIXED_PROMPTS[:2] + [MEMORY_PROBE] + sample_rng.sample(val_prompts, 1)
            outs = samples(model, tok, prompts, device, im_end)
            with open(sample_path, "a") as f:
                for p, o in outs:
                    f.write(json.dumps(dict(step=step, prompt=p, output=o)) + "\n")
            for p, o in outs:
                log(f"  Q: {p[:100]!r}\n             A: {o[:300]!r}")
            t_log, tok_log = time.time(), 0

        if time.time() - t_save > args.save_every_min * 60 or stop["flag"]:
            save(os.path.join(models_dir, f"sft_step{step}.pt"), model, opts, step, args)
            log(f"Saved checkpoint at step {step}")
            t_save = time.time()

    if step >= total_steps:
        final = os.path.join(models_dir, "tinygpt3_sft_final.pt")
        torch.save(dict(model_state_dict=model.state_dict(), config=cfg.to_dict(), step=step,
                        base=args.init_from, base_step=base_step), final)
        log(f"SFT done. Final weights: {final}")
    else:
        log(f"Stopped at step {step}/{total_steps}. Continue with the same command plus --resume.")


if __name__ == "__main__":
    main()
