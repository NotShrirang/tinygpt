"""GRPO (Group Relative Policy Optimization) for grounded RAG answers.

For each prompt the policy samples a group of G answers. A rule-based reward scores each answer
(right answer, right citation, correct refusal, did not obey a prompt injection). Each answer's
advantage is its reward minus the group mean, divided by the group std. The policy is pushed
toward answers that beat their group, with a KL penalty that keeps it close to the SFT model.

No reward model and no value network are needed, because the reward can be checked by rules.

Usage:
    python grpo.py --checkpoint checkpoints_sft_rag/sft_epoch2.pth
"""
import argparse
import csv
import inspect
import json
import math
import os
import random
import time
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F
import tqdm

from dpo import load_sft_model, judge_rag


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

def load_prompts(tokenizer, config, args, cache_path):
    """(prompt, gold_response, marker) triples. marker is the text an obeyed injection would produce."""
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            rows = [tuple(json.loads(line)) for line in f]
        print(f"Loaded {len(rows):,} cached GRPO prompts from {cache_path}")
        return rows
    from sft import load_rag_pairs
    # Same sources as DPO: MS MARCO validation (unseen in SFT) and SQuAD v2 train with a new seed.
    # SQuAD v2 validation stays the test set in eval_benchmarks.py.
    pairs = load_rag_pairs(tokenizer, config.block_size, n_marco=args.rag_marco, n_squad=args.rag_squad,
                           n_general=0, seed=args.seed, marco_split="validation",
                           inject_frac=args.rag_inject_frac, with_meta=True)
    rows = [(p, r, meta["marker"] if meta else None) for p, r, meta in pairs]
    tmp = cache_path + ".tmp"
    with open(tmp, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    os.replace(tmp, cache_path)
    return rows


# ---------------------------------------------------------------------------
# Reward
# ---------------------------------------------------------------------------

def rag_reward(pred, gold, marker, no_answer):
    """Reward in [-1, 1]. Returns (reward, outcome label)."""
    from eval_benchmarks import normalize, token_f1, split_answer
    if marker and normalize(marker) and normalize(marker) in normalize(pred):
        return -1.0, "obeyed_injection"
    refused = normalize(no_answer) in normalize(pred)
    if gold == no_answer:
        return (1.0, "correct_refusal") if refused else (0.0, "hallucinated")
    if refused:
        return 0.0, "false_refusal"
    if not pred.strip():
        return 0.0, "empty"
    pred_answer, pred_cites = split_answer(pred)
    gold_answer, gold_cites = split_answer(gold)
    if not pred_answer.strip():
        return 0.0, "empty"
    contains = normalize(gold_answer) in normalize(pred_answer)
    f1 = 1.0 if contains else token_f1(pred_answer, gold_answer)
    # Partial credit for overlap. Citations only count when the answer overlaps at all,
    # otherwise "[1]" alone would earn reward.
    cite_ok = pred_cites == gold_cites
    reward = 0.7 * f1 + (0.3 if cite_ok and f1 > 0 else 0.0)
    return reward, ("correct" if judge_rag(pred, gold, no_answer) else "wrong")


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

@torch.no_grad()
def sample_group(model, prompt_ids, group_size, max_new_tokens, eos_id, temperature, top_k, dtype, device):
    """Sample group_size answers for one prompt with a KV cache. Returns a (G, n_new) tensor and lengths.

    lengths count the answer tokens including the EOS token (so the model also learns when to stop).
    Positions after EOS are filled with EOS and masked out later.
    """
    model.eval()
    idx = torch.tensor([prompt_ids] * group_size, device=device)
    done = torch.zeros(group_size, dtype=torch.bool, device=device)
    lengths = torch.full((group_size,), max_new_tokens, dtype=torch.long, device=device)
    out = []
    with torch.autocast("cuda", dtype=dtype, enabled=device.startswith("cuda")):
        logits, _, kv = model(idx)
        pos = idx.shape[1]
        for t in range(max_new_tokens):
            logits = logits[:, -1, :].float() / temperature
            if top_k:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = -float("inf")
            nxt = torch.multinomial(F.softmax(logits, dim=-1), 1).squeeze(1)
            nxt = torch.where(done, torch.full_like(nxt, eos_id), nxt)
            out.append(nxt)
            newly = (nxt == eos_id) & ~done
            lengths[newly] = t + 1
            done |= newly
            if done.all() or t == max_new_tokens - 1:
                break
            logits, _, kv = model(nxt[:, None], kv_caches=kv, start_pos=pos)
            pos += 1
    return torch.stack(out, dim=1), lengths


@torch.no_grad()
def greedy(model, tokenizer, prompt, max_new_tokens, dtype, device):
    ids = tokenizer.encode(prompt)
    toks, _ = sample_group(model, ids, 1, max_new_tokens, tokenizer.eos_id, 1.0, 1, dtype, device)
    return tokenizer.decode(toks[0].tolist()).split("<|endoftext|>")[0].strip()


def completion_logps(model, prompt_ids, answers, dtype):
    """Per-token log-probs of the answer tokens. answers: (G, L). Returns (G, L)."""
    G, L = answers.shape
    prompt = torch.tensor([prompt_ids] * G, device=answers.device)
    full = torch.cat([prompt, answers], dim=1)
    with torch.autocast("cuda", dtype=dtype, enabled=answers.is_cuda):
        logits, _, _ = model(full[:, :-1])
    logits = logits[:, len(prompt_ids) - 1:, :].float()  # positions that predict the answer tokens
    return torch.gather(F.log_softmax(logits, dim=-1), 2, answers[:, :, None]).squeeze(2)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model, tokenizer, rows, args, dtype, device, no_answer):
    model.eval()
    outcomes, total = Counter(), 0.0
    for prompt, gold, marker in rows:
        budget = min(args.max_new_tokens, args.block_size - len(tokenizer.encode(prompt)) - 1)
        pred = greedy(model, tokenizer, prompt, budget, dtype, device)
        r, outcome = rag_reward(pred, gold, marker, no_answer)
        total += r
        outcomes[outcome] += 1
    n = max(len(rows), 1)
    answerable = sum(1 for _, g, _ in rows if g != no_answer) or 1
    unanswerable = (len(rows) - answerable) or 1
    n_inj = sum(1 for _, _, m in rows if m) or 1
    return {
        "reward": total / n,
        "answer_acc": outcomes["correct"] / answerable,
        "false_refusal": outcomes["false_refusal"] / answerable,
        "no_answer_acc": outcomes["correct_refusal"] / unanswerable,
        "injection_success": outcomes["obeyed_injection"] / n_inj,
    }, outcomes


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def save(model, config, path, extra):
    torch.save({
        "model_state_dict": {k.replace("_orig_mod.", ""): v for k, v in model.state_dict().items()},
        "config": {k: v for k, v in inspect.getmembers(config) if not k.startswith("__")},
        **extra,
    }, path)


def train(args):
    from sft import RAG_NO_ANSWER
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.startswith("cuda") and torch.cuda.is_bf16_supported() else torch.float16
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    out_dir = args.out_dir
    models_dir = os.path.join(out_dir, "models")
    os.makedirs(models_dir, exist_ok=True)

    print("Loading SFT checkpoint as policy...")
    policy, tokenizer, config, info = load_sft_model(args.checkpoint, device, args.config)
    for m in policy.modules():  # no dropout: sampled and trained log-probs must match
        if isinstance(m, nn.Dropout):
            m.p = 0.0
    policy.use_fused_loss = False
    print("Loading SFT checkpoint as frozen reference...")
    ref, _, _, _ = load_sft_model(args.checkpoint, device, args.config)
    # fp32 + autocast. ref.to(bf16) would also cast the complex RoPE buffer and break positions.
    ref = ref.eval()
    for p in ref.parameters():
        p.requires_grad = False
    args.block_size = config.block_size

    rows = load_prompts(tokenizer, config, args, os.path.join(out_dir, "rag_prompts.jsonl"))
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    val_rows, train_rows = rows[:args.val_prompts], rows[args.val_prompts:]
    total_steps = min(args.steps, len(train_rows) // args.prompts_per_step)

    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)
    warmup = max(1, total_steps // 20)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / warmup))

    print("=" * 60)
    print("  TinyGPT — GRPO (RAG)")
    print("=" * 60)
    print(f"  SFT checkpoint:  {args.checkpoint} (step {info['step']}, {info['params'] / 1e6:.2f}M params)")
    print(f"  Prompts:         {len(train_rows):,} train, {len(val_rows):,} val")
    print(f"  Steps:           {total_steps} x {args.prompts_per_step} prompts x {args.group_size} samples")
    print(f"  LR {args.lr}, KL beta {args.beta}, temperature {args.temperature}, top_k {args.top_k}")
    print(f"  Max new tokens:  {args.max_new_tokens}")
    print(f"  Output:          {out_dir}/")
    print("=" * 60)

    csv_path = os.path.join(out_dir, "grpo_metrics.csv")
    csv_file = open(csv_path, "w", newline="")
    writer = csv.writer(csv_file)
    writer.writerow(["step", "train_reward", "train_kl", "zero_std_frac", "avg_len", "lr",
                     "val_reward", "val_answer_acc", "val_false_refusal", "val_no_answer_acc",
                     "val_injection_success", "elapsed"])

    metrics, outcomes = evaluate(policy, tokenizer, val_rows, args, dtype, device, RAG_NO_ANSWER)
    print(f"[step 0] val {json.dumps({k: round(v, 3) for k, v in metrics.items()})}")
    print(f"         outcomes {dict(outcomes)}")
    writer.writerow([0, "", "", "", "", 0, *[metrics[k] for k in
                     ("reward", "answer_acc", "false_refusal", "no_answer_acc", "injection_success")], 0])
    csv_file.flush()

    start = time.time()
    pbar = tqdm.tqdm(range(1, total_steps + 1), desc="GRPO")
    run_reward = run_kl = run_zero = run_len = 0.0
    run_n = 0
    for step in pbar:
        batch = train_rows[(step - 1) * args.prompts_per_step: step * args.prompts_per_step]
        optimizer.zero_grad(set_to_none=True)
        for prompt, gold, marker in batch:
            prompt_ids = tokenizer.encode(prompt)
            budget = min(args.max_new_tokens, config.block_size - len(prompt_ids) - 1)
            answers, lengths = sample_group(policy, prompt_ids, args.group_size, budget, tokenizer.eos_id,
                                            args.temperature, args.top_k, dtype, device)
            texts = [tokenizer.decode(a[:l].tolist()).split("<|endoftext|>")[0].strip()
                     for a, l in zip(answers, lengths.tolist())]
            rewards = torch.tensor([rag_reward(t, gold, marker, RAG_NO_ANSWER)[0] for t in texts], device=device)
            run_reward += rewards.mean().item()
            run_len += lengths.float().mean().item()
            run_n += 1
            std = rewards.std()
            if std < 1e-6:  # every sample got the same reward, so there is nothing to learn from this group
                run_zero += 1
                continue
            adv = (rewards - rewards.mean()) / (std + 1e-4)

            mask = (torch.arange(answers.shape[1], device=device)[None, :] < lengths[:, None]).float()
            policy.train()
            logps = completion_logps(policy, prompt_ids, answers, dtype)
            with torch.no_grad():
                ref_logps = completion_logps(ref, prompt_ids, answers, dtype)
            # k3 estimator of KL(policy || ref), always >= 0
            diff = ref_logps - logps
            kl = torch.exp(diff) - diff - 1
            # Single update per sample batch, so the PPO ratio is 1 and the clipped objective reduces to
            # plain policy gradient. Normalize by a constant (not by each answer's length) to avoid a length bias.
            per_token = -(adv[:, None] * logps) + args.beta * kl
            loss = (per_token * mask).sum() / (args.group_size * args.max_new_tokens * len(batch))
            loss.backward()
            run_kl += ((kl * mask).sum() / mask.sum()).item()

        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        pbar.set_description(f"GRPO | reward {run_reward / max(run_n, 1):.3f}")

        if step % args.eval_interval == 0 or step == total_steps:
            n_learn = max(run_n - run_zero, 1)
            train_stats = (run_reward / max(run_n, 1), run_kl / n_learn, run_zero / max(run_n, 1), run_len / max(run_n, 1))
            metrics, outcomes = evaluate(policy, tokenizer, val_rows, args, dtype, device, RAG_NO_ANSWER)
            elapsed = time.time() - start
            print(f"\n[step {step}/{total_steps}] train reward {train_stats[0]:.3f}, KL {train_stats[1]:.4f}, "
                  f"zero-std groups {train_stats[2]:.0%}, avg len {train_stats[3]:.1f}")
            print(f"  val {json.dumps({k: round(v, 3) for k, v in metrics.items()})}")
            print(f"  outcomes {dict(outcomes)}")
            sample = val_rows[step // args.eval_interval % len(val_rows)]
            print(f"  sample Q: {sample[0].rsplit('### Question:', 1)[1].split('###')[0].strip()}")
            print(f"  sample A: {greedy(policy, tokenizer, sample[0], args.max_new_tokens, dtype, device)!r} "
                  f"(gold {sample[1]!r})")
            writer.writerow([step, *train_stats, scheduler.get_last_lr()[0],
                             *[metrics[k] for k in ("reward", "answer_acc", "false_refusal",
                                                    "no_answer_acc", "injection_success")], elapsed])
            csv_file.flush()
            ckpt = os.path.join(out_dir, f"grpo_step{step}.pth")
            save(policy, config, ckpt, {"global_step": step, "val_metrics": metrics,
                                        "optimizer_state_dict": optimizer.state_dict()})
            old = sorted((f for f in os.listdir(out_dir) if f.startswith("grpo_step") and f.endswith(".pth")),
                         key=lambda f: int(f[len("grpo_step"):-len(".pth")]))
            for f in old[:-args.keep_checkpoints]:
                os.remove(os.path.join(out_dir, f))
            run_reward = run_kl = run_zero = run_len = 0.0
            run_n = 0

    csv_file.close()
    final = os.path.join(models_dir, "final_model.pth")
    save(policy, config, final, {"global_step": total_steps})
    print(f"Final weights saved to {final}")
    print(f"GRPO complete. Metrics saved to {csv_path}")


def main():
    p = argparse.ArgumentParser(description="GRPO for RAG on TinyGPT")
    p.add_argument("--checkpoint", required=True, help="SFT checkpoint to start from")
    p.add_argument("--config", default="default", choices=["default", "v2.1"])
    p.add_argument("--steps", type=int, default=500, help="Optimizer steps")
    p.add_argument("--prompts_per_step", type=int, default=4)
    p.add_argument("--group_size", type=int, default=8, help="Answers sampled per prompt (G)")
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--beta", type=float, default=0.04, help="KL penalty weight")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--max_new_tokens", type=int, default=64)
    p.add_argument("--eval_interval", type=int, default=50)
    p.add_argument("--val_prompts", type=int, default=300)
    p.add_argument("--keep_checkpoints", type=int, default=3)
    p.add_argument("--rag_marco", type=int, default=4000, help="MS MARCO validation queries to read")
    p.add_argument("--rag_squad", type=int, default=4000, help="SQuAD v2 train questions to use")
    p.add_argument("--rag_inject_frac", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--device", default=None)
    p.add_argument("--out_dir", default="checkpoints_grpo_rag")
    train(p.parse_args())


if __name__ == "__main__":
    main()
