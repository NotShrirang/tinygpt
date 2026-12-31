"""Build long multi-turn chat data for TinyGPT3 SFT and DPO.

Outputs (JSONL, one conversation or pair per line) in --out_dir:
1. sft_convs.jsonl: {"source", "messages"} for sft_tinygpt3.py --data_file.
   - UltraChat 200k and WildChat chats with at least --min_user_turns user turns.
   - smol-smoltalk chats, so short chats are not forgotten.
   - Memory tasks: a real chat plus a last question about the chat itself ("What was my first
     question?", "What's my name?", "How many questions have I asked?", "What have we talked
     about?"). The answers are made from the chat, so they are always right.
   - Short reactions after a real chat ("thanks", "ok", "bruh", "achha?") with a fitting reply.
2. dpo_pairs.jsonl: {"source", "chosen", "rejected"} for dpo_tinygpt3.py --pairs_file.
   - Capybara-Preferences: real multi-turn pairs, the last answer differs.
   - UltraFeedback pairs, to keep single-turn answers good.
   - Memory pairs: the right answer to a memory question vs a wrong one (another turn quoted,
     a made-up answer, "as an AI I can't remember", a wrong count or a wrong name).

Every chat is cut to whole turns that fit in --seq_len tokens and ends with an assistant turn.

Example:
    python scripts/build_chat_data.py --out_dir data/chat_long --sft_tokens 80M
"""
import argparse
import json
import os
import random
import re
import time

import numpy as np

TOKENIZER = "HuggingFaceTB/SmolLM2-360M"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_tokens(s):
    s = str(s).strip().upper()
    mult = {"K": 1e3, "M": 1e6, "B": 1e9}.get(s[-1], 1)
    return int(float(s[:-1] if s[-1] in "KMB" else s) * mult)


# ----------------------------------------------------------------------------
# Cleaning and fitting
# ----------------------------------------------------------------------------
REFUSAL = re.compile(r"as an ai language model|i'm sorry, but as an ai|as a language model, i", re.I)


def clean(messages):
    """user/assistant turns only (a leading system turn is kept), alternating, non-empty.
    Returns None if the chat is unusable."""
    out = []
    for i, m in enumerate(messages):
        role, content = m.get("role"), (m.get("content") or "").strip()
        if role == "system" and i == 0:
            if content:
                out.append(dict(role="system", content=content))
            continue
        if role not in ("user", "assistant") or not content:
            return None
        if out and out[-1]["role"] == role:
            return None
        if not out or out[-1]["role"] == "system":
            if role != "user":
                return None
        out.append(dict(role=role, content=content))
    while out and out[-1]["role"] != "assistant":
        out.pop()
    return out if any(m["role"] == "assistant" for m in out) else None


class Fitter:
    """Token counts of chat turns, to cut chats to whole turns that fit in a window."""

    def __init__(self, tok, seq_len):
        self.tok, self.limit = tok, seq_len + 1

    def lens(self, messages):
        texts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages]
        return [len(x) for x in self.tok(texts, add_special_tokens=False)["input_ids"]]

    def fit(self, messages, reserve=0):
        """Longest start of the chat that ends with an assistant turn and fits (leaving
        reserve tokens free). Returns (messages, tokens) or (None, 0)."""
        lens = self.lens(messages)
        best, total = None, 0
        for i, n in enumerate(lens):
            total += n
            if total + reserve > self.limit:
                break
            if messages[i]["role"] == "assistant":
                best = (i + 1, total)
        if best is None:
            return None, 0
        return messages[:best[0]], best[1]


def user_turns(messages):
    return sum(m["role"] == "user" for m in messages)


# ----------------------------------------------------------------------------
# Sources
# ----------------------------------------------------------------------------
def from_hf(repo, split, field, rng, limit_rows):
    from datasets import load_dataset
    ds = load_dataset(repo, split=split)
    order = rng.permutation(len(ds))[:limit_rows]
    for i in order:
        yield ds[int(i)][field]


def wildchat(n_files, rng):
    """English, non-toxic, not redacted WildChat chats with no 'As an AI language model' answers."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    files = [f"data/train-{i:05d}-of-00014.parquet" for i in range(14)]
    for f in rng.permutation(files)[:n_files]:
        path = hf_hub_download("allenai/WildChat-1M", str(f), repo_type="dataset")
        t = pq.read_table(path, columns=["conversation", "turn", "language", "toxic", "redacted"]).to_pylist()
        for r in t:
            if r["language"] != "English" or r["toxic"] or r["redacted"]:
                continue
            conv = r["conversation"]
            if any(m["role"] == "assistant" and REFUSAL.search(m["content"] or "") for m in conv):
                continue
            yield [dict(role=m["role"], content=m["content"]) for m in conv]


def collect(name, chats, fitter, budget, min_turns, out, pool=None, pool_size=0):
    """Fit chats and add them to out until budget tokens. Extra long chats go to pool (for
    memory tasks). Returns tokens used."""
    used, seen, kept = 0, 0, 0
    for raw in chats:
        seen += 1
        msgs = clean(raw)
        if msgs is None or user_turns(msgs) < min_turns:
            continue
        if pool is not None and len(pool) < pool_size and user_turns(msgs) >= 3:
            pool.append(msgs)  # keep the full chat: memory tasks fit it themselves
            continue
        fitted, n = fitter.fit(msgs)
        if fitted is None or user_turns(fitted) < min_turns:
            continue
        out.append(dict(source=name, messages=fitted))
        used += n
        kept += 1
        if used >= budget:
            break
    log(f"[{name}] {kept:,} chats, {used/1e6:.1f}M tokens (looked at {seen:,})")
    return used


# ----------------------------------------------------------------------------
# Memory tasks
# ----------------------------------------------------------------------------
NAMES = ["Priya", "Arjun", "Sara", "Rahul", "Ananya", "Vikram", "Meera", "Rohan", "Aisha", "Kabir",
         "Emma", "Liam", "Sofia", "Noah", "Mei", "Hiro", "Lucas", "Fatima", "Omar", "Chloe",
         "Daniel", "Nadia", "Ishaan", "Tara", "Diego", "Elena", "Sam", "Neha", "Aditya", "Zara"]
CITIES = ["Pune", "Mumbai", "Delhi", "Bengaluru", "Chennai", "Hyderabad", "Kolkata", "London",
          "Toronto", "Berlin", "Tokyo", "Sydney", "Nairobi", "Madrid", "Seoul", "Dubai", "Boston"]
JOBS = ["a teacher", "a nurse", "a software engineer", "a student", "a chef", "a designer",
        "an accountant", "a doctor", "a photographer", "a lawyer", "a data analyst", "a farmer"]

Q_FIRST = ["What was my first question?", "What did I ask you at the start?",
           "Can you remind me what my first question was?", "what was the first thing i asked you",
           "Go back to the beginning. What did I ask first?"]
Q_PREV = ["What did I ask before?", "What was my last question?", "what did i just ask you?",
          "Remind me, what was my previous question?", "What did I ask you before this?"]
Q_COUNT = ["How many questions have I asked so far?", "how many things have i asked you?",
           "Count my questions in this chat so far."]
Q_TOPICS = ["What have we talked about so far?", "Can you summarise our chat so far?",
            "List the things I asked you about in this chat.", "recap our conversation"]
FACT_INTRO = {
    "name": (["Hi, I'm {v}.", "My name is {v}.", "Hey, {v} here."],
             ["What's my name?", "Do you remember my name?", "what did i say my name was"],
             ["Your name is {v}.", "You said your name is {v}.", "You told me you're {v}."]),
    "city": (["I'm from {v}.", "I live in {v}.", "Writing from {v} here."],
             ["Where am I from?", "Do you remember where I live?", "which city did i mention"],
             ["You said you're from {v}.", "You mentioned you live in {v}.", "You said {v}."]),
    "job": (["I work as {v}.", "I'm {v} by profession.", "For context, I'm {v}."],
            ["What do I do for work?", "Do you remember my job?", "what did i say my job was"],
            ["You said you work as {v}.", "You mentioned you're {v}.", "You told me you're {v}."]),
}
WRONG_GENERIC = [
    "I'm sorry, but as an AI, I don't have memory of previous conversations.",
    "I don't have the ability to remember earlier messages.",
    "Before this, you asked me a few questions about your preferences and interests.",
    "You haven't asked me anything yet. How can I help you today?",
    "I'm sorry for any confusion, but as a text-based AI, I can't access past messages.",
]


def short(text, n=220):
    """First sentence or first n characters of a message, on one line."""
    t = " ".join(text.split())
    m = re.match(r"(.+?[.?!])(\s|$)", t)
    if m and len(m.group(1)) >= 20:
        t = m.group(1)
    return t if len(t) <= n else t[:n].rsplit(" ", 1)[0] + "..."


def memory_task(msgs, rng):
    """(chat with a memory question and its right answer, a wrong answer, kind)."""
    users = [i for i, m in enumerate(msgs) if m["role"] == "user"]
    kind = rng.choice(["first", "prev", "count", "topics", "fact", "fact"])
    msgs = [dict(m) for m in msgs]
    if kind == "fact":
        fact = rng.choice(list(FACT_INTRO))
        value = {"name": NAMES, "city": CITIES, "job": JOBS}[fact]
        v = rng.choice(value)
        intro, qs, ans = FACT_INTRO[fact]
        msgs[users[0]]["content"] = rng.choice(intro).format(v=v) + " " + msgs[users[0]]["content"]
        q, a = rng.choice(qs), rng.choice(ans).format(v=v)
        wrong = rng.choice([rng.choice(ans).format(v=rng.choice([x for x in value if x != v])),
                            rng.choice(WRONG_GENERIC[:2]),
                            "I'm sorry, you haven't told me that yet."])
    elif kind == "first":
        q = rng.choice(Q_FIRST)
        a = rng.choice(["Your first question was: \"{}\"", "You first asked: \"{}\"",
                        "At the start, you asked: \"{}\""]).format(short(msgs[users[0]]["content"]))
        other = short(msgs[users[-1]]["content"])
        wrong = rng.choice([f"Your first question was: \"{other}\"", rng.choice(WRONG_GENERIC)])
    elif kind == "prev":
        q = rng.choice(Q_PREV)
        a = rng.choice(["Before this, you asked: \"{}\"", "Your last question was: \"{}\"",
                        "You just asked: \"{}\""]).format(short(msgs[users[-1]]["content"]))
        other = short(msgs[users[0]]["content"])
        wrong = rng.choice([f"Your last question was: \"{other}\"", rng.choice(WRONG_GENERIC)])
    elif kind == "count":
        n = len(users)
        q = rng.choice(Q_COUNT)
        a = f"You've asked me {n} question{'s' if n != 1 else ''} so far, not counting this one."
        w = rng.choice([x for x in (n - 2, n - 1, n + 1, n + 2) if x > 0])
        wrong = rng.choice([f"You've asked me {w} questions so far, not counting this one.",
                            rng.choice(WRONG_GENERIC)])
    else:
        q = rng.choice(Q_TOPICS)
        items = "\n".join(f"{k + 1}. {short(msgs[i]['content'], 120)}" for k, i in enumerate(users))
        a = f"So far you asked me about:\n{items}"
        drop = rng.randrange(len(users))
        fake = "\n".join(f"{k + 1}. {short(msgs[i]['content'], 120)}"
                         for k, i in enumerate([u for j, u in enumerate(users) if j != drop]))
        wrong = rng.choice([f"So far you asked me about:\n{fake}" if len(users) > 1 else WRONG_GENERIC[0],
                            rng.choice(WRONG_GENERIC)])
    chat = msgs + [dict(role="user", content=q)]
    return chat + [dict(role="assistant", content=a)], chat + [dict(role="assistant", content=wrong)], kind


REACTIONS = [
    (["thanks", "thank you!", "thx", "Thanks a lot", "ty"],
     ["You're welcome! Let me know if there's anything else you need.",
      "Happy to help! Anything else?", "Glad I could help."]),
    (["ok", "okay", "cool", "nice", "great", "got it"],
     ["Great! Do you want me to go into more detail on any part?",
      "Glad that helps. Let me know if you have more questions.", "Sounds good!"]),
    (["bruh", "hmm", "what?", "huh", "achha?", "wait what"],
     ["Sorry if that wasn't clear. Do you want me to explain it more simply, or did I get something wrong?",
      "Did that not make sense? Tell me which part, and I'll explain it another way.",
      "Sorry, let me know what part confused you and I'll try again."]),
]


def reaction(msgs, rng):
    us, rs = rng.choice(REACTIONS)
    return msgs + [dict(role="user", content=rng.choice(us)), dict(role="assistant", content=rng.choice(rs))]


# ----------------------------------------------------------------------------
# DPO sources
# ----------------------------------------------------------------------------
def capybara(fitter, n, min_gap, rng):
    from datasets import load_dataset
    ds = load_dataset("argilla/Capybara-Preferences", split="train")
    out, drop = [], {"small gap": 0, "same": 0, "too long": 0, "bad": 0}
    for i in rng.permutation(len(ds)):
        r = ds[int(i)]
        if float(r["chosen_rating"]) - float(r["rejected_rating"]) < min_gap:
            drop["small gap"] += 1
            continue
        c, j = clean(r["chosen"]), clean(r["rejected"])
        if not c or not j or c[:-1] != j[:-1]:
            drop["bad"] += 1
            continue
        if c[-1]["content"] == j[-1]["content"]:
            drop["same"] += 1
            continue
        if sum(fitter.lens(c)) > fitter.limit or sum(fitter.lens(j)) > fitter.limit:
            drop["too long"] += 1
            continue
        out.append(dict(source="capybara", chosen=c, rejected=j))
        if len(out) >= n:
            break
    log(f"[capybara] {len(out):,} pairs, dropped {drop}")
    return out


def ultrafeedback(fitter, n, min_gap, rng):
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="train_prefs")
    out = []
    for i in rng.permutation(len(ds)):
        r = ds[int(i)]
        if r["score_chosen"] - r["score_rejected"] < min_gap:
            continue
        c, j = clean(r["chosen"]), clean(r["rejected"])
        if not c or not j or c[-1]["content"] == j[-1]["content"]:
            continue
        if max(sum(fitter.lens(c)), sum(fitter.lens(j))) > fitter.limit:
            continue
        out.append(dict(source="ultrafeedback", chosen=c, rejected=j))
        if len(out) >= n:
            break
    log(f"[ultrafeedback] {len(out):,} pairs")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", default="data/chat_long")
    ap.add_argument("--seq_len", type=int, default=2048, help="Max tokens per chat (whole turns are kept)")
    ap.add_argument("--min_user_turns", type=int, default=3, help="For UltraChat and WildChat")
    ap.add_argument("--ultrachat_tokens", type=parse_tokens, default=parse_tokens("35M"))
    ap.add_argument("--wildchat_tokens", type=parse_tokens, default=parse_tokens("20M"))
    ap.add_argument("--wildchat_files", type=int, default=4, help="WildChat-1M parquet files to read (of 14)")
    ap.add_argument("--smoltalk_tokens", type=parse_tokens, default=parse_tokens("15M"))
    ap.add_argument("--memory_convs", type=int, default=12000, help="SFT chats ending in a memory question")
    ap.add_argument("--reaction_convs", type=int, default=3000, help="SFT chats ending in a short reaction")
    ap.add_argument("--capybara_pairs", type=int, default=15000)
    ap.add_argument("--ultrafeedback_pairs", type=int, default=6000)
    ap.add_argument("--memory_pairs", type=int, default=5000)
    ap.add_argument("--min_gap", type=float, default=1.0, help="Min rating gap for Capybara/UltraFeedback pairs")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    fitter = Fitter(tok, args.seq_len)
    np_rng, rng = np.random.default_rng(args.seed), random.Random(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    # 1. Plain chats. Some long chats are held back as the base for memory tasks.
    sft, pool = [], []
    n_pool = int(1.5 * (args.memory_convs + args.memory_pairs + args.reaction_convs))  # some do not fit
    collect("ultrachat", from_hf("HuggingFaceH4/ultrachat_200k", "train_sft", "messages", np_rng, None),
            fitter, args.ultrachat_tokens, args.min_user_turns, sft, pool, n_pool // 2)
    collect("wildchat", wildchat(args.wildchat_files, np_rng), fitter, args.wildchat_tokens,
            args.min_user_turns, sft, pool, n_pool)
    collect("smoltalk", from_hf("HuggingFaceTB/smol-smoltalk", "train", "messages", np_rng, None),
            fitter, args.smoltalk_tokens, 1, sft)
    rng.shuffle(pool)
    log(f"Pool for memory tasks and reactions: {len(pool):,} long chats")

    # 2. Memory tasks and reactions (SFT), memory pairs (DPO). Each uses its own chats.
    reserve = 300  # room for the memory question and answer
    kinds, dpo_mem, n_mem, n_react = {}, [], 0, 0
    for msgs in pool:
        if n_react < args.reaction_convs and n_mem >= args.memory_convs:
            fitted, _ = fitter.fit(msgs, reserve=60)
            if fitted:
                sft.append(dict(source="reaction", messages=reaction(fitted, rng)))
                n_react += 1
            continue
        fitted, _ = fitter.fit(msgs, reserve=reserve)
        if fitted is None or user_turns(fitted) < 2:
            continue
        chosen, rejected, kind = memory_task(fitted, rng)
        if sum(fitter.lens(chosen)) > fitter.limit or sum(fitter.lens(rejected)) > fitter.limit:
            continue
        if n_mem < args.memory_convs:
            sft.append(dict(source=f"memory_{kind}", messages=chosen))
            n_mem += 1
            kinds[kind] = kinds.get(kind, 0) + 1
        elif len(dpo_mem) < args.memory_pairs:
            dpo_mem.append(dict(source=f"memory_{kind}", chosen=chosen, rejected=rejected))
        if n_mem >= args.memory_convs and len(dpo_mem) >= args.memory_pairs and n_react >= args.reaction_convs:
            break
    log(f"Memory SFT chats: {n_mem:,} {kinds} | reactions: {n_react:,} | memory DPO pairs: {len(dpo_mem):,}")

    rng.shuffle(sft)
    with open(os.path.join(args.out_dir, "sft_convs.jsonl"), "w") as f:
        for r in sft:
            f.write(json.dumps(r) + "\n")

    # 3. DPO pairs.
    dpo = capybara(fitter, args.capybara_pairs, args.min_gap, np_rng)
    dpo += ultrafeedback(fitter, args.ultrafeedback_pairs, args.min_gap, np_rng) + dpo_mem
    rng.shuffle(dpo)
    with open(os.path.join(args.out_dir, "dpo_pairs.jsonl"), "w") as f:
        for r in dpo:
            f.write(json.dumps(r) + "\n")

    # 4. Stats.
    def summary(rows, key):
        by = {}
        for r in rows:
            by.setdefault(r["source"].split("_")[0], []).append(user_turns(r[key]))
        return {k: dict(n=len(v), mean_user_turns=round(float(np.mean(v)), 2),
                        share_4plus=round(float(np.mean(np.array(v) >= 4)), 3)) for k, v in by.items()}
    stats = dict(args=vars(args), sft=summary(sft, "messages"), dpo=summary(dpo, "chosen"))
    json.dump(stats, open(os.path.join(args.out_dir, "stats.json"), "w"), indent=1)
    log(f"Wrote {len(sft):,} SFT chats and {len(dpo):,} DPO pairs to {args.out_dir}")
    log(json.dumps(stats["sft"]))
    log(json.dumps(stats["dpo"]))


if __name__ == "__main__":
    main()
