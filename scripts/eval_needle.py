"""Needle-in-a-haystack test for TinyGPT3 base models.

Hides a sentence with a random 5-digit passcode at a chosen depth inside real
text from a held-out val.bin file (from prepare_mix.py), then asks for the
passcode at the end and checks the greedy answer. This tests whether the model
can find and copy a fact from far back in a long context.

Prints a grid of accuracy by context length (rows) and needle depth (columns).

Example:
    python scripts/eval_needle.py --checkpoint runs/tinygpt3/models/final_model.pt \
        --haystack data/mix/fineweb_edu/val.bin --lengths 1024 2048 4096 8192 --trials 20
"""
import argparse
import json
import random

import numpy as np
import torch
from transformers import AutoTokenizer

from tinygpt.tinygpt3 import TinyGPT3


def main():
    ap = argparse.ArgumentParser(description="Needle-in-a-haystack test")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--haystack", required=True, help="A val.bin token file used as filler text")
    ap.add_argument("--tokenizer", default="HuggingFaceTB/SmolLM2-360M")
    ap.add_argument("--lengths", type=int, nargs="+", default=[1024, 2048, 4096, 8192])
    ap.add_argument("--depths", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 0.95])
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_json", default="", help="Optional path for the results")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    model = TinyGPT3.from_checkpoint(args.checkpoint, args.device).eval()
    hay = np.fromfile(args.haystack, dtype=np.uint16).astype(np.int64)
    eos = model.config.eos_id
    hay = hay[hay != eos]  # one continuous filler stream
    rng = random.Random(args.seed)

    question = tok.encode("\n\nWhat is the secret passcode mentioned above? The secret passcode is", add_special_tokens=False)
    results = {}
    print(f"{'length':>8} " + " ".join(f"{d:>6.2f}" for d in args.depths))
    for L in args.lengths:
        row = []
        for depth in args.depths:
            correct = 0
            for _ in range(args.trials):
                code = f"{rng.randint(10000, 99999)}"
                needle = tok.encode(f" The secret passcode is {code}. Remember it. ", add_special_tokens=False)
                n_fill = L - len(needle) - len(question)
                start = rng.randint(0, len(hay) - n_fill - 1)
                fill = hay[start:start + n_fill].tolist()
                pos = int(depth * n_fill)
                ids = fill[:pos] + needle + fill[pos:] + question
                x = torch.tensor([ids], device=args.device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.device.startswith("cuda")):
                    out = model.generate(x, max_new_tokens=8, temperature=0)
                answer = tok.decode(out[0, len(ids):].tolist())
                correct += code in answer.replace(" ", "")
            acc = correct / args.trials
            row.append(acc)
            results[f"{L}@{depth}"] = acc
        print(f"{L:>8} " + " ".join(f"{a:>6.2f}" for a in row), flush=True)
    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
