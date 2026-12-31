"""
Download and tokenize FineWeb-Edu into flat uint16 token shards for train_liger.py.

Why pre-tokenize: tokenizing on the fly in DataLoader workers was the main speed
limit of the old script. With shards on disk the GPU never waits for data.

Why FineWeb-Edu: it is web text filtered for educational value. In HuggingFace's
ablations, small models trained on it beat models trained on FineWeb, C4,
OpenWebText and others on knowledge and reasoning benchmarks.

Each document is written as [<|endoftext|>] + tokens, so documents are packed
back to back with no padding. The first shard is the validation split.

The parquet files are downloaded directly (much faster than datasets streaming).
The next file downloads while the current one is tokenized. Each raw file is
deleted after use unless --keep_raw is set.

Usage:
    python scripts/prepare_data.py                      # 3B tokens of fineweb-edu sample-10BT
    python scripts/prepare_data.py --tokens 1e9         # smaller run
    python scripts/prepare_data.py --name sample-100BT --tokens 20e9
"""
import os
import json
import argparse
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow.parquet as pq
import tiktoken
from huggingface_hub import list_repo_files, hf_hub_download
from tqdm import tqdm

enc = tiktoken.get_encoding("gpt2")
EOT = enc.eot_token  # 50256

SUBSETS = {
    "sample-10BT": "sample/10BT/",
    "sample-100BT": "sample/100BT/",
    "sample-350BT": "sample/350BT/",
}


def tokenize(text):
    tokens = [EOT]
    tokens.extend(enc.encode_ordinary(text))
    return np.asarray(tokens, dtype=np.uint16)


def iter_texts(path):
    pf = pq.ParquetFile(path)
    for rg in range(pf.num_row_groups):
        for text in pf.read_row_group(rg, columns=["text"]).column("text").to_pylist():
            yield text


def main():
    parser = argparse.ArgumentParser(description="Tokenize FineWeb-Edu into uint16 shards")
    parser.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    parser.add_argument("--name", default="sample-10BT", choices=list(SUBSETS))
    parser.add_argument("--out_dir", default="data/fineweb_edu")
    parser.add_argument("--tokens", type=float, default=3e9, help="Total tokens to write (train + val)")
    parser.add_argument("--val_tokens", type=float, default=10e6, help="Tokens in the validation shard")
    parser.add_argument("--shard_tokens", type=float, default=100e6, help="Tokens per train shard")
    parser.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 2))
    parser.add_argument("--keep_raw", action="store_true", help="Keep downloaded parquet files")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    raw_dir = os.path.join(args.out_dir, "raw")
    total_target = int(args.tokens)
    val_target = int(args.val_tokens)
    shard_size = int(args.shard_tokens)

    prefix = SUBSETS[args.name]
    files = sorted(f for f in list_repo_files(args.dataset, repo_type="dataset")
                   if f.startswith(prefix) and f.endswith(".parquet"))
    print(f"{len(files)} parquet files in {args.dataset}/{prefix}")

    def download(f):
        return hf_hub_download(args.dataset, f, repo_type="dataset", local_dir=raw_dir)

    buf = np.empty(max(shard_size, val_target), dtype=np.uint16)
    fill, written = 0, 0
    split, shard_idx, target = "val", 0, val_target
    shards = {"train": [], "val": []}
    done = False

    def flush():
        nonlocal fill, written, split, shard_idx, target, done
        path = os.path.join(args.out_dir, f"{split}_{shard_idx:04d}.bin")
        buf[:fill].tofile(path)
        shards[split].append(path)
        written += fill
        pbar.update(fill)
        fill = 0
        if split == "val":
            split, shard_idx = "train", 0
        else:
            shard_idx += 1
        target = min(shard_size, total_target - written)
        done = target <= 0

    pbar = tqdm(total=total_target, unit="tok", unit_scale=True, desc="Tokenizing")
    with mp.Pool(args.workers) as pool, ThreadPoolExecutor(max_workers=1) as dl:
        next_dl = dl.submit(download, files[0])
        for i in range(len(files)):
            path = next_dl.result()
            next_dl = None
            num_rows = pq.ParquetFile(path).metadata.num_rows
            rows_done, file_tokens = 0, 0
            for toks in pool.imap(tokenize, iter_texts(path), chunksize=64):
                rows_done += 1
                file_tokens += len(toks)
                # Prefetch the next file only if this one will not reach the target.
                if next_dl is None and i + 1 < len(files) and rows_done % 1000 == 0:
                    expected_left = file_tokens / rows_done * (num_rows - rows_done)
                    if written + fill + expected_left < total_target * 1.02:
                        next_dl = dl.submit(download, files[i + 1])
                while len(toks) > 0 and not done:
                    take = min(len(toks), target - fill)
                    buf[fill:fill + take] = toks[:take]
                    fill += take
                    toks = toks[take:]
                    if fill == target:
                        flush()
                if done:
                    break
            if not args.keep_raw:
                os.remove(path)
            if done or i + 1 >= len(files):
                break
            if next_dl is None:
                next_dl = dl.submit(download, files[i + 1])
        # Ran out of files before the target: keep the partial last shard.
        if not done and fill > 0:
            flush()
    pbar.close()

    # Remove a prefetched raw file we did not use.
    if not args.keep_raw and os.path.isdir(raw_dir):
        for root, _, names in os.walk(raw_dir):
            for n in names:
                if n.endswith(".parquet"):
                    os.remove(os.path.join(root, n))

    meta = {
        "dataset": args.dataset,
        "name": args.name,
        "tokenizer": "gpt2",
        "eot_token": EOT,
        "dtype": "uint16",
        "total_tokens": written,
        "val_shards": [os.path.basename(p) for p in shards["val"]],
        "train_shards": [os.path.basename(p) for p in shards["train"]],
    }
    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Wrote {written:,} tokens ({len(shards['train'])} train shards, "
          f"{len(shards['val'])} val shard) to {args.out_dir}")


if __name__ == "__main__":
    main()
