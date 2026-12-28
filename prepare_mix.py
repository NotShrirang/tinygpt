"""Download and tokenize a multi-source pretraining mix for TinyGPT3.

Each source is a Hugging Face dataset repo, a file prefix inside it, a text
field and a token budget. Files are downloaded one by one, tokenized in
parallel worker processes, and written as uint16 token shards:

    <out_dir>/<source>/<shard>.bin      tokens, one EOS after every document
    <out_dir>/<source>/<shard>.len.npy  document lengths (int32, EOS included)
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
    python prepare_mix.py --out_dir data/mix --preset tinygpt3 --workers 48
    python prepare_mix.py --out_dir data/tiny --preset tinygpt3 --scale 0.001   # quick test
"""
import argparse
import gzip
import io
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, FIRST_COMPLETED, wait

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


def _iter_records(path, field, kind, batch=1000):
    """Yields lists of document strings from a parquet or json(l)(.gz) file."""
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(path)
        for rb in pf.iter_batches(batch_size=batch, columns=[field]):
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


def _process_file(job):
    """Download one file, tokenize it, write <out>.bin/.len.npy. Returns (job_id, n_tokens, n_docs)."""
    from huggingface_hub import hf_hub_download
    t0 = time.time()
    path = None
    retries = job["retries"]
    for attempt in range(retries):
        try:
            path = hf_hub_download(job["repo"], job["file"], repo_type="dataset")
            break
        except Exception as e:  # network hiccups and CDN errors (502s); partial downloads resume
            if attempt == retries - 1:
                raise
            wait_s = min(300, 15 * (attempt + 1))
            print(f"  download of {job['file']} failed ({str(e)[:120]}). Retry {attempt + 1}/{retries - 1} in {wait_s}s",
                  flush=True)
            time.sleep(wait_s)
    t_dl = time.time() - t0

    cap = job["cap"]
    val_cap = job["val_tokens"]
    out_tok, out_len = [], []
    val_tok, val_len = [], []
    n = n_val = 0
    for docs in _iter_records(path, job["field"], job["kind"]):
        enc = _TOK(docs, add_special_tokens=False)["input_ids"]
        for ids in enc:
            ids.append(_EOS)
            arr = np.asarray(ids, dtype=np.uint16)
            if n_val < val_cap:
                val_tok.append(arr); val_len.append(len(arr)); n_val += len(arr)
            else:
                out_tok.append(arr); out_len.append(len(arr)); n += len(arr)
        if n >= cap:
            break

    def write(stem, toks, lens):
        tmp = stem + ".bin.tmp"
        np.concatenate(toks).tofile(tmp) if toks else open(tmp, "wb").close()
        np.save(stem + ".len.npy", np.asarray(lens, dtype=np.int32))
        os.replace(tmp, stem + ".bin")

    write(job["out_stem"], out_tok, out_len)
    if val_tok:
        write(os.path.join(os.path.dirname(job["out_stem"]), "val"), val_tok, val_len)
    if not job["keep_raw"]:
        try:
            os.remove(os.path.realpath(path))
            os.remove(path)
        except OSError:
            pass
    return job["id"], n, len(out_len), n_val, t_dl, time.time() - t0


# ----------------------------------------------------------------------------
# Main side
# ----------------------------------------------------------------------------
def prepare_source(src, args, pool):
    from huggingface_hub import HfApi
    out = os.path.join(args.out_dir, src["name"])
    os.makedirs(out, exist_ok=True)
    files = sorted(f for f in HfApi().list_repo_files(src["repo"], repo_type="dataset")
                   if f.startswith(src["prefix"]) and f.endswith(DATA_EXTS))
    if not files:
        raise RuntimeError(f"No data files under {src['repo']}/{src['prefix']}")

    # Resume: shards already written count towards the budget.
    done_tokens = 0
    done_ids = set()
    for i in range(len(files)):
        stem = os.path.join(out, f"{i:05d}")
        if os.path.exists(stem + ".bin"):
            done_ids.add(i)
            done_tokens += os.path.getsize(stem + ".bin") // 2
    have_val = os.path.exists(os.path.join(out, "val.bin"))
    budget = src["budget"]
    print(f"[{src['name']}] {len(files)} files, budget {budget/1e6:.0f}M tokens, already have {done_tokens/1e6:.0f}M", flush=True)

    pending = [i for i in range(len(files)) if i not in done_ids]
    inflight = {}
    est_per_file = None
    t0 = time.time()
    while (done_tokens < budget or inflight) and (pending or inflight):
        # Keep enough files in flight to reach the budget, but not many more.
        if est_per_file is None:
            want = 1 if not inflight else 0
        else:
            committed = done_tokens + len(inflight) * est_per_file
            want = max(0, min(args.workers - len(inflight), math.ceil((budget - committed) / max(est_per_file, 1))))
        for _ in range(want):
            if not pending or done_tokens >= budget:
                break
            i = pending.pop(0)
            job = dict(id=i, repo=src["repo"], file=files[i], field=src["field"], kind=src["kind"],
                       cap=budget - done_tokens, keep_raw=args.keep_raw, retries=args.download_retries,
                       val_tokens=0 if have_val else args.val_tokens,
                       out_stem=os.path.join(out, f"{i:05d}"))
            have_val = True
            inflight[pool.submit(_process_file, job)] = i
        if not inflight:
            break
        finished, _ = wait(inflight, return_when=FIRST_COMPLETED)
        for fut in finished:
            inflight.pop(fut)
            i, n, ndocs, nval, t_dl, t_all = fut.result()
            done_tokens += n
            est_per_file = n if est_per_file is None else 0.7 * est_per_file + 0.3 * n
            print(f"[{src['name']}] file {i}: {n/1e6:.1f}M tokens, {ndocs} docs (val {nval/1e6:.2f}M), "
                  f"download {t_dl:.0f}s, total {t_all:.0f}s | {done_tokens/1e6:.0f}/{budget/1e6:.0f}M "
                  f"| {(time.time()-t0)/60:.1f} min", flush=True)
    return done_tokens


def main():
    ap = argparse.ArgumentParser(description="Download and tokenize a pretraining mix")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--preset", choices=sorted(PRESETS), help="Use a built-in list of sources")
    ap.add_argument("--source", action="append", default=[], help="name=repo|prefix|field|budget[|kind]")
    ap.add_argument("--only", nargs="*", help="Only prepare these source names")
    ap.add_argument("--tokenizer", default="HuggingFaceTB/SmolLM2-360M")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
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
    with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(args.tokenizer,)) as pool:
        for src in sources:
            n = prepare_source(src, args, pool)
            meta["sources"][src["name"]] = dict(repo=src["repo"], prefix=src["prefix"], kind=src["kind"],
                                                budget=src["budget"], tokens=n)
            with open(meta_path, "w") as f:
                json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
