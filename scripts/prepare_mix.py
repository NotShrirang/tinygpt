"""Download and tokenize a multi-source pretraining mix for TinyGPT3.

Each source is a Hugging Face dataset repo, a file prefix inside it, a text
field and a token budget. Files are downloaded a few at a time in background
threads. Each file is split into chunks (groups of parquet row groups), and the
chunks are tokenized in parallel worker processes, so one big file still uses
every core. Output is uint16 token shards:

    <out_dir>/<source>/<file>_<chunk>of<n>.bin      tokens, one EOS after every document
    <out_dir>/<source>/<file>_<chunk>of<n>.len.npy  document lengths (int32, EOS included)
    <out_dir>/<source>/<file>.done                  marker: every chunk of this file is finished
    <out_dir>/<source>/val.bin (+ .len.npy)  held-out tokens from the first file
    <out_dir>/meta.json                  token counts per source

The document lengths let the training script pick long documents for the
long-context phase. Raw downloads are deleted after tokenizing unless
--keep_raw is given. Downloads go to the normal Hugging Face cache, so set
HF_HOME to control where they land.

Source spec (repeat --source):
    name=repo|prefix|field|budget[|kind]
    budget like 5.5B, 800M; kind is "text" (default) or "chat" (a messages list,
    written with the <|im_start|>/<|im_end|> chat template).

Examples:
    python scripts/prepare_mix.py --out_dir data/mix --preset tinygpt3 --workers 16
    python scripts/prepare_mix.py --out_dir data/tiny --preset tinygpt3 --scale 0.001   # quick test
"""
import argparse
import gzip
import io
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, FIRST_COMPLETED, wait

import numpy as np

PRESETS = {
    # ~10.5B tokens. Weights during training are set separately by the training script.
    "tinygpt3": [
        "fineweb_edu=HuggingFaceFW/fineweb-edu|sample/10BT/|text|5.5B",
        "dclm=mlfoundations/dclm-baseline-1.0-parquet|filtered/|text|1.5B",
        "finemath=HuggingFaceTB/finemath|finemath-4plus/|text|1.0B",
        "code=codeparrot/codeparrot-clean||content|1.0B",
        "cosmopedia=HuggingFaceTB/smollm-corpus|cosmopedia-v2/|text|1.0B",
        "smoltalk=HuggingFaceTB/smoltalk|data/all/train|messages|0.5B|chat",
    ],
}

DATA_EXTS = (".parquet", ".json.gz", ".jsonl.gz", ".json", ".jsonl")


def parse_tokens(s):
    s = s.strip().upper()
    mult = {"K": 1e3, "M": 1e6, "B": 1e9}.get(s[-1])
    return int(float(s[:-1]) * mult) if mult else int(float(s))


def parse_source(spec, scale):
    name, rest = spec.split("=", 1)
    parts = rest.split("|")
    if len(parts) not in (4, 5):
        raise ValueError(f"Bad --source {spec!r}. Expected name=repo|prefix|field|budget[|kind]")
    repo, prefix, field, budget = parts[:4]
    kind = parts[4] if len(parts) == 5 else "text"
    return dict(name=name, repo=repo, prefix=prefix, field=field,
                budget=max(1, int(parse_tokens(budget) * scale)), kind=kind)


# ----------------------------------------------------------------------------
# Worker side
# ----------------------------------------------------------------------------
_TOK = None
_EOS = None


def _init_worker(tokenizer_name):
    global _TOK, _EOS
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from transformers import AutoTokenizer
    _TOK = AutoTokenizer.from_pretrained(tokenizer_name)
    _EOS = _TOK.eos_token_id


def _chat_to_text(messages):
    return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)


def _iter_records(path, field, kind, batch=1000, row_groups=None):
    """Yields lists of document strings from a parquet or json(l)(.gz) file.

    For parquet, row_groups limits reading to those row groups (one chunk of the file).
    """
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(path)
        for rb in pf.iter_batches(batch_size=batch, columns=[field], row_groups=row_groups):
            col = rb.column(0).to_pylist()
            yield [_chat_to_text(x) for x in col] if kind == "chat" else [x for x in col if x]
    else:
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as f:
            first = f.read(1).strip()
        with opener(path, "rt", encoding="utf-8") as f:
            if first == "[":  # one JSON array
                rows = json.load(f)
                for i in range(0, len(rows), batch):
                    chunk = [r[field] for r in rows[i:i + batch]]
                    yield [_chat_to_text(x) for x in chunk] if kind == "chat" else [x for x in chunk if x]
            else:  # JSON lines
                buf = []
                for line in f:
                    if not line.strip():
                        continue
                    x = json.loads(line)[field]
                    buf.append(_chat_to_text(x) if kind == "chat" else x)
                    if len(buf) >= batch:
                        yield [b for b in buf if b]
                        buf = []
                if buf:
                    yield [b for b in buf if b]


def _write_shard(stem, toks, lens):
    """Write tokens and document lengths. The .bin is renamed into place last, so it marks a finished shard."""
    tmp = stem + ".bin.tmp"
    if toks:
        np.concatenate(toks).tofile(tmp)
    else:
        open(tmp, "wb").close()
    np.save(stem + ".len.npy", np.asarray(lens, dtype=np.int32))
    os.replace(tmp, stem + ".bin")


def _tokenize_chunk(job):
    """Tokenize one chunk (some row groups of a parquet file, or a whole json file) into one shard.

    The first val_tokens tokens of the chunk go to val.bin instead. Returns (n_tokens, n_docs, n_val, seconds).
    """
    t0 = time.time()
    val_cap = job["val_tokens"]
    out_tok, out_len, val_tok, val_len = [], [], [], []
    n = n_val = 0
    for docs in _iter_records(job["path"], job["field"], job["kind"], row_groups=job["row_groups"]):
        for ids in _TOK(docs, add_special_tokens=False)["input_ids"]:
            ids.append(_EOS)
            arr = np.asarray(ids, dtype=np.uint16)
            if n_val < val_cap:
                val_tok.append(arr); val_len.append(len(arr)); n_val += len(arr)
            else:
                out_tok.append(arr); out_len.append(len(arr)); n += len(arr)
    _write_shard(job["out_stem"], out_tok, out_len)
    if val_tok:
        _write_shard(os.path.join(os.path.dirname(job["out_stem"]), "val"), val_tok, val_len)
    return n, len(out_len), n_val, time.time() - t0


def _download(repo, file, retries):
    """Download one file into the HF cache, retrying on network and CDN errors. Returns (path, seconds)."""
    from huggingface_hub import hf_hub_download
    t0 = time.time()
    for attempt in range(retries):
        try:
            return hf_hub_download(repo, file, repo_type="dataset"), time.time() - t0
        except Exception as e:  # network hiccups and CDN errors (502s); partial downloads resume
            if attempt == retries - 1:
                raise
            wait_s = min(300, 15 * (attempt + 1))
            print(f"  download of {file} failed ({str(e)[:120]}). Retry {attempt + 1}/{retries - 1} in {wait_s}s",
                  flush=True)
            time.sleep(wait_s)


def _split_file(path, n_chunks):
    """Row-group lists that split a parquet file into about n_chunks parts. Other formats are one chunk."""
    if not path.endswith(".parquet"):
        return [None]
    import pyarrow.parquet as pq
    n_rg = pq.ParquetFile(path).num_row_groups
    k = max(1, min(n_chunks, n_rg))
    return [list(range(n_rg))[i::k] for i in range(k)]


# ----------------------------------------------------------------------------
# Main side
# ----------------------------------------------------------------------------
def _remove_raw(path):
    """Delete a downloaded file from the HF cache (the blob and its snapshot link)."""
    for p in (os.path.realpath(path), path):
        try:
            os.remove(p)
        except OSError:
            pass


def prepare_source(src, args, pool, dl_pool):
    """Download, split and tokenize the files of one source until its token budget is reached.

    Downloads run in threads (dl_pool) a few files ahead. Each downloaded file is split into
    chunks of parquet row groups, and the chunks are tokenized in parallel by the process pool,
    so even one big file uses every worker. Shards are named <file>_<chunk>of<n>.bin, and a
    <file>.done marker is written once every chunk of a file is finished. A rerun skips
    finished files and finished chunks, so it resumes where it stopped.
    """
    from huggingface_hub import HfApi
    name = src["name"]
    out = os.path.join(args.out_dir, name)
    os.makedirs(out, exist_ok=True)
    files = sorted(f for f in HfApi().list_repo_files(src["repo"], repo_type="dataset")
                   if f.startswith(src["prefix"]) and f.endswith(DATA_EXTS))
    if not files:
        raise RuntimeError(f"No data files under {src['repo']}/{src['prefix']}")

    # Resume: every shard already written counts towards the budget.
    shards = [f for f in os.listdir(out) if f.endswith(".bin") and not f.startswith("val")]
    done_tokens = sum(os.path.getsize(os.path.join(out, f)) // 2 for f in shards)
    done_files = {i for i in range(len(files))
                  if os.path.exists(os.path.join(out, f"{i:05d}.bin"))  # older one-shard-per-file layout
                  or os.path.exists(os.path.join(out, f"{i:05d}.done"))}
    have_val = os.path.exists(os.path.join(out, "val.bin"))
    budget = src["budget"]
    print(f"[{name}] {len(files)} files, budget {budget/1e6:.0f}M tokens, already have {done_tokens/1e6:.0f}M", flush=True)

    pending = [i for i in range(len(files)) if i not in done_files]
    downloads = {}    # future -> file index
    open_files = {}   # file index -> state of a downloaded file whose chunks are not all finished
    ready = []        # chunk jobs waiting for a free worker
    inflight = {}     # future -> chunk job
    est_chunk = None  # running average of tokens per chunk
    chunks_per_file = args.workers
    t0 = time.time()

    def close_file(i):
        info = open_files.pop(i)
        if info["complete"]:
            open(os.path.join(out, f"{i:05d}.done"), "w").close()
        print(f"[{name}] file {i}: {info['tokens']/1e6:.1f}M tokens, download {info['t_dl']:.0f}s, "
              f"tokenize {time.time() - info['t0']:.0f}s | {done_tokens/1e6:.0f}/{budget/1e6:.0f}M "
              f"| {(time.time() - t0)/60:.1f} min", flush=True)
        if not args.keep_raw:
            _remove_raw(info["path"])

    def budget_covered(extra_chunks):
        return done_tokens + extra_chunks * (est_chunk or 0) >= budget

    while True:
        # 1. Feed the workers. Until the first chunk finishes, run one wave only, to learn the chunk size.
        while ready and len(inflight) < 2 * args.workers:
            if est_chunk is None and len(inflight) >= args.workers:
                break
            job = ready.pop(0)
            if est_chunk is not None and budget_covered(len(inflight)):
                info = open_files[job["file_id"]]  # budget reached: skip this chunk
                info["left"] -= 1
                info["complete"] = False
                if info["left"] == 0:
                    close_file(job["file_id"])
                continue
            if not have_val:
                job["val_tokens"] = args.val_tokens
                have_val = True
            inflight[pool.submit(_tokenize_chunk, job)] = job

        # 2. Download ahead, but only as many files as the budget still needs.
        while pending and len(downloads) + len(open_files) < args.download_workers:
            if done_tokens >= budget:
                break
            if est_chunk is not None and budget_covered(len(inflight) + len(ready)
                                                        + len(downloads) * chunks_per_file):
                break
            i = pending.pop(0)
            downloads[dl_pool.submit(_download, src["repo"], files[i], args.download_retries)] = i

        if not downloads and not inflight:
            break
        finished, _ = wait(list(downloads) + list(inflight), return_when=FIRST_COMPLETED)
        for fut in finished:
            if fut in downloads:
                i = downloads.pop(fut)
                path, t_dl = fut.result()
                if done_tokens >= budget:
                    if not args.keep_raw:
                        _remove_raw(path)
                    continue
                # Reuse the chunk count of an interrupted earlier run, so its finished chunks still match.
                old = [f for f in os.listdir(out) if f.startswith(f"{i:05d}_") and f.endswith(".bin")]
                k = int(old[0].split("of")[1][:-4]) if old else args.workers
                parts = _split_file(path, k)
                chunks_per_file = len(parts)
                stems = [os.path.join(out, f"{i:05d}_{c:03d}of{len(parts):03d}") for c in range(len(parts))]
                todo = [c for c in range(len(parts)) if not os.path.exists(stems[c] + ".bin")]
                open_files[i] = dict(path=path, left=len(todo), complete=True, tokens=0, t_dl=t_dl, t0=time.time())
                if not todo:
                    close_file(i)
                    continue
                for c in todo:
                    ready.append(dict(file_id=i, path=path, field=src["field"], kind=src["kind"],
                                      row_groups=parts[c], val_tokens=0, out_stem=stems[c]))
            else:
                job = inflight.pop(fut)
                n, _ndocs, _nval, _secs = fut.result()
                done_tokens += n
                est_chunk = n if est_chunk is None else 0.8 * est_chunk + 0.2 * n
                info = open_files[job["file_id"]]
                info["left"] -= 1
                info["tokens"] += n
                if info["left"] == 0:
                    close_file(job["file_id"])
    return done_tokens


def main():
    ap = argparse.ArgumentParser(description="Download and tokenize a pretraining mix")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--preset", choices=sorted(PRESETS), help="Use a built-in list of sources")
    ap.add_argument("--source", action="append", default=[], help="name=repo|prefix|field|budget[|kind]")
    ap.add_argument("--only", nargs="*", help="Only prepare these source names")
    ap.add_argument("--tokenizer", default="HuggingFaceTB/SmolLM2-360M")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                    help="Tokenizer processes. Each file is also split into this many chunks")
    ap.add_argument("--download_workers", type=int, default=8, help="Files downloaded at the same time")
    ap.add_argument("--scale", type=float, default=1.0, help="Multiply every budget (e.g. 0.001 for a quick test)")
    ap.add_argument("--val_tokens", type=int, default=2_000_000, help="Held-out tokens per source")
    ap.add_argument("--keep_raw", action="store_true", help="Keep downloaded files in the HF cache")
    ap.add_argument("--download_retries", type=int, default=30,
                    help="Attempts per file (waits grow from 15 s to 5 min). Set HF_HUB_DOWNLOAD_TIMEOUT for slow links")
    args = ap.parse_args()

    specs = list(PRESETS[args.preset]) if args.preset else []
    specs += args.source
    if not specs:
        ap.error("Give --preset or at least one --source")
    sources = [parse_source(s, args.scale) for s in specs]
    if args.only:
        sources = [s for s in sources if s["name"] in args.only]
    os.makedirs(args.out_dir, exist_ok=True)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    assert len(tok) <= 65536, "uint16 shards need a vocabulary of at most 65536 tokens"

    meta_path = os.path.join(args.out_dir, "meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    meta.update(tokenizer=args.tokenizer, eos_id=tok.eos_token_id, vocab_size=len(tok))
    meta.setdefault("sources", {})
    with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(args.tokenizer,)) as pool, \
            ThreadPoolExecutor(args.download_workers) as dl_pool:
        for src in sources:
            n = prepare_source(src, args, pool, dl_pool)
            meta["sources"][src["name"]] = dict(repo=src["repo"], prefix=src["prefix"], kind=src["kind"],
                                                budget=src["budget"], tokens=n)
            with open(meta_path, "w") as f:
                json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
