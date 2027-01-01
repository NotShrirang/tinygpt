"""TinyGPT in the terminal. Chat with any TinyGPT model, in a Claude Code style interface.

Run it with no arguments. It opens the model you used last time (TinyGPT3.5-369M the first
time, downloaded from Hugging Face if it is missing). Type / to see the commands, and use
/model to switch models.

Supported models:
1. TinyGPT3.5-369M, TinyGPT3-369M, TinyGPT (TinyStories), TinyGPT2, TinyGPT2.1 and their
   fine-tunes (released weights in tinygpt/weights).
2. Local TinyGPT3 checkpoints found under runs/tinygpt3*/models/.
3. Any other checkpoint with --checkpoint or /model <path>. The model type is detected from the file.

Examples:
    python inference.py
    python inference.py --model TinyGPT3.5-369M
    python inference.py --checkpoint runs/tinygpt3_sft/models/tinygpt3_sft_final.pt
    python inference.py --model TinyGPT2.1 --prompt "The capital of France is"
    python inference.py --model TinyGPT2.1-RAG --doc notes.txt --prompt "When was it founded?"
"""
import argparse
import gc
import glob
import json
import os
import re
import shutil
import sys
import time
import warnings
import zipfile

import torch
import torch.nn.functional as F
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from tinygpt import GPTConfig, GPTLanguageModel, TinyGPT2, TinyGPT2Config, Tokenizer

try:
    import select
    import termios
    import tty
except ImportError:  # Windows: no Esc-to-stop, Ctrl-C still works
    termios = None

try:
    import prompt_toolkit  # noqa: F401
    HAVE_PTK = True
except ImportError:
    HAVE_PTK = False


ROOT = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR = os.path.join(ROOT, "tinygpt", "weights")
HF_BASE = "https://huggingface.co/NotShrirang/tinygpt/resolve/main"
HF_TOKENIZER = "HuggingFaceTB/SmolLM2-360M"  # TinyGPT3 tokenizer (fallback when the json is missing)
TINYGPT3_TOKENIZER = "tinygpt3_tokenizer.json"  # same tokenizer, saved next to the weights
USER_DIR = os.path.expanduser("~/.tinygpt")
SETTINGS_FILE = os.path.join(USER_DIR, "settings.json")
HISTORY_FILE = os.path.join(USER_DIR, "history")
DEFAULT_MODEL = "TinyGPT3.5-369M"
ACCENT = "#d97757"
MODES = ["chat", "instruction", "raw"]

# Sampling defaults. Old models were tuned with plain top-k; TinyGPT3 uses the Qwen-style
# settings with a presence penalty against loops.
SAMPLING_TINYGPT2 = dict(temperature=0.8, top_k=40, top_p=0.95, presence_penalty=0.0)
SAMPLING_TINYGPT3 = dict(temperature=0.7, top_k=20, top_p=0.8, presence_penalty=1.5)

# template: "alpaca" (### Instruction / ### Response), "chatml" (<|im_start|>), or None (text completion only).
# extra: other files to download with the weights.
# tools: the model was trained to call web_search, so the tool is on by default (see /tools).
RELEASED_MODELS = [
    dict(name="TinyGPT3.5-369M", file="tinygpt3_5_369m_chat.pt", template="chatml", extra=[TINYGPT3_TOKENIZER],
         tools=True, desc="369M hybrid · chat assistant with web search, 10B tokens, SFT + DPO"),
    dict(name="TinyGPT3-369M", file="tinygpt3_369m_dpo.pt", template="chatml", extra=[TINYGPT3_TOKENIZER],
         desc="369M hybrid · chat assistant, 6B tokens, SFT + DPO"),
    dict(name="TinyGPT2.1-Chat", file="tinygpt2_1_chat.pth", template="alpaca", rag=True,
         desc="95M · general chat, can also answer from documents"),
    dict(name="TinyGPT2.1-RAG", file="tinygpt2_1_rag.pth", template="alpaca", rag=True, rag_only=True,
         desc="95M · answers from your documents with [n] citations"),
    dict(name="TinyGPT2.1", file="tinygpt2_1_base.pth", template=None,
         desc="95M base · FineWeb-Edu, text completion"),
    dict(name="TinyGPT2-SFT", file="tinygpt2_ckpt_2026_02_21_8_15_it.pth", template="alpaca",
         desc="95M · Alpaca instruction tuned"),
    dict(name="TinyGPT2", file="tinygpt2_ckpt_2026_02_18_20_42.pth", template=None,
         desc="95M base · OpenWebText, text completion"),
    dict(name="TinyGPT", file="final_model_tiny_stories_tiktoken_best22042025_1_weights.pt", template=None,
         desc="51M · TinyStories, short stories"),
]

console = Console(highlight=False)
warnings.filterwarnings("ignore", category=UserWarning)  # torch/fla warnings would break the chat layout
warnings.filterwarnings("ignore", module="requests")     # RequestsDependencyWarning on the first web search


# ── Prompt formats ───────────────────────────────────────────────────

def format_prompt(instruction, input_text="", system=""):
    """Single-turn Alpaca format (TinyGPT2 SFT models)."""
    parts = []
    if system.strip():
        parts.append(f"### System:\n{system}")
    parts.append(f"### Instruction:\n{instruction}")
    if input_text.strip():
        parts.append(f"### Input:\n{input_text}")
    parts.append("### Response:\n")
    return "\n\n".join(parts)


def format_chat_prompt(messages, system=""):
    """Multi-turn Alpaca format. messages: list of {'role': 'user'|'assistant', 'content': str}."""
    parts = []
    if system.strip():
        parts.append(f"### System:\n{system}")
    for msg in messages:
        tag = "Instruction" if msg["role"] == "user" else "Response"
        parts.append(f"### {tag}:\n{msg['content']}")
    parts.append("### Response:\n")
    return "\n\n".join(parts)


def format_rag_prompt(documents, question):
    """Same format as the RAG SFT: numbered documents, then the question."""
    docs = "\n\n".join(f"[{i + 1}] {d.strip()}" for i, d in enumerate(documents))
    return f"### Documents:\n{docs}\n\n### Question:\n{question.strip()}\n\n### Response:\n"


def format_chatml(messages, system=""):
    """<|im_start|> format (TinyGPT3, same as SmolTalk in its training mix)."""
    parts = [f"<|im_start|>system\n{system}<|im_end|>\n"] if system.strip() else []
    parts += [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages]
    return "".join(parts) + "<|im_start|>assistant\n"


# ── Web search tool (TinyGPT3) ──────────────────────────────────────

TOOL_SYSTEM_PROMPT = (
    "You are a helpful assistant. Today is {date}. You can search the web. If you need current or "
    "factual information that you are not sure about, call the search tool by writing exactly:\n"
    '<tool_call>{{"name": "web_search", "arguments": {{"query": "<search query>"}}}}</tool_call>\n'
    "You will then get the search results to answer from. If you can answer without searching, "
    "for example a greeting or a simple question, answer directly."
)
_BROWSER_UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:128.0) Gecko/20100101 Firefox/128.0"}


def _strip_html(s):
    import html
    return html.unescape(re.sub(r"<[^>]+>", "", s)).strip()


def web_search(query, n=5):
    """Search the web without an API key: DuckDuckGo's HTML page, then Wikipedia as a fallback.

    Returns a list of {'title', 'url', 'snippet'} (empty if both fail).
    """
    import urllib.parse

    import requests
    try:
        r = requests.post("https://html.duckduckgo.com/html/", data={"q": query}, headers=_BROWSER_UA, timeout=15)
        r.raise_for_status()
        links = re.findall(r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', r.text, re.S)
        snips = re.findall(r'class="result__snippet"[^>]*>(.*?)</a>', r.text, re.S)
        out = []
        for (url, title), snip in zip(links, snips):
            if "uddg=" in url:  # DuckDuckGo redirect link: the real URL is in the uddg parameter
                url = urllib.parse.unquote(url.split("uddg=")[1].split("&")[0])
            if "duckduckgo.com/y.js" in url:  # ad
                continue
            out.append(dict(title=_strip_html(title), url=url, snippet=_strip_html(snip)))
            if len(out) >= n:
                break
        if out:
            return out
    except Exception:
        pass
    # DuckDuckGo blocks bursts of requests. Then: Wikipedia for facts plus Google News for current events.
    import xml.etree.ElementTree as ET
    ua = {"User-Agent": "tinygpt-cli/1.0"}
    wiki, news = [], []
    try:
        r = requests.get("https://en.wikipedia.org/w/api.php", timeout=15, headers=ua,
                         params=dict(action="query", list="search", srsearch=query, format="json", srlimit=3))
        wiki = [dict(title=x["title"], url="https://en.wikipedia.org/wiki/" + x["title"].replace(" ", "_"),
                     snippet=_strip_html(x["snippet"])) for x in r.json()["query"]["search"]]
    except Exception:
        pass
    try:
        r = requests.get("https://news.google.com/rss/search", params={"q": query}, headers=ua, timeout=15)
        for it in ET.fromstring(r.content).findall("./channel/item")[:3]:
            title = it.findtext("title") or ""
            src_url = it.find("source").get("url") if it.find("source") is not None else it.findtext("link")
            news.append(dict(title=title, url=src_url or "https://news.google.com",
                             snippet=f"{title} ({it.findtext('pubDate') or ''})".strip()))
    except Exception:
        pass
    return (news + wiki)[:n]


def urllib_domain(url):
    from urllib.parse import urlparse
    return urlparse(url).netloc.removeprefix("www.") or url


CALL_PREFIX = '{"name": "web_search", "arguments": {"query": "'  # written for the model (constrained call)


STOP_STRINGS = {
    "alpaca": ["\n### Instruction:", "\n### Response:", "\n### Input:", "\n### System:",
               "\n### Question:", "<|endoftext|>"],
    "chatml": ["<|im_start|>", "<|im_end|>", "<|endoftext|>"],
    None: ["<|endoftext|>"],
}


# ── Model registry ───────────────────────────────────────────────────

def released_entries():
    out = []
    for m in RELEASED_MODELS:
        e = dict(m)
        e["path"] = os.path.join(WEIGHTS_DIR, m["file"])
        e["url"] = f"{HF_BASE}/{m['file']}"
        e["extra"] = [(os.path.join(WEIGHTS_DIR, f), f"{HF_BASE}/{f}") for f in m.get("extra", [])]
        out.append(e)
    return out


# Local training runs with a proper name (TinyGPT<version>-<stage>). Shown first, when the file exists.
# Other TinyGPT3 checkpoints under runs/ are still listed below them with generic names.
LOCAL_MODELS = [
    ("TinyGPT3.5-Chat", "runs/tinygpt3_5_dpo/models/tinygpt3_dpo_final.pt", "369M hybrid · 10B base, SFT + DPO"),
    ("TinyGPT3.5-SFT", "runs/tinygpt3_5_sft/models/tinygpt3_sft_final.pt", "369M hybrid · 10B base, SFT only"),
    ("TinyGPT3.5-Base", "runs/tinygpt3_full/models/tinygpt3_base_final.pt", "369M hybrid · 10B base, text completion"),
    ("TinyGPT3-Chat-Search", "runs/tinygpt3_skills_dpo/models/tinygpt3_dpo_final.pt",
     "369M hybrid · TinyGPT3-Chat + search, documents and summaries"),
    ("TinyGPT3-SFT", "runs/tinygpt3_sft_long/models/tinygpt3_sft_final.pt", "369M hybrid · 6B base, long-chat SFT"),
]
# Models trained to call web_search. The tool is on by default for them (change it with /tools).
TOOL_MODELS = {"TinyGPT3.5-Chat", "TinyGPT3.5-SFT", "TinyGPT3-Chat-Search"}


def local_tinygpt3_entries():
    """TinyGPT3 checkpoints on this machine: named runs first, then the rest newest first.
    Released files are listed separately."""
    released = {m["file"] for m in RELEASED_MODELS}
    out, names, named_paths = [], set(), set()
    for name, rel, desc in LOCAL_MODELS:
        p = os.path.join(ROOT, rel)
        if os.path.isfile(p):
            out.append(dict(name=name, path=p, template="chatml" if "Base" not in name else None,
                            tools=name in TOOL_MODELS, desc=f"{desc} · local"))
            names.add(name)
            named_paths.add(os.path.realpath(p))
    paths = glob.glob(os.path.join(ROOT, "runs", "tinygpt3*", "models", "*.pt"))
    paths += [p for p in glob.glob(os.path.join(WEIGHTS_DIR, "tinygpt3*.pt")) if os.path.basename(p) not in released]
    paths = [p for p in paths if os.path.realpath(p) not in named_paths]
    for p in sorted(set(paths), key=os.path.getmtime, reverse=True):
        base = os.path.basename(p)
        run = os.path.basename(os.path.dirname(os.path.dirname(p)))
        if "smoke" in run:  # test runs, not real models
            continue
        where = f"{run} {base}".lower()
        stage = "DPO" if "dpo" in where else "SFT" if "sft" in where else ""
        m = re.search(r"step_?(\d+)", base)
        if "final" in base:
            name = f"TinyGPT3-{stage}" if stage else "TinyGPT3 (final)"
        else:
            tag = f"step {m.group(1)}" if m else base
            name = f"TinyGPT3-{stage} ({tag})" if stage else f"TinyGPT3 ({tag})"
        if name in names:
            continue
        names.add(name)
        out.append(dict(name=name, path=p, template="chatml",
                        desc=f"369M hybrid · local, {os.path.relpath(p, ROOT)}"))
    return out


def all_entries():
    return local_tinygpt3_entries() + released_entries()


def resolve_model(spec):
    """Model name (case-insensitive, 'TinyGPT3' means the newest TinyGPT3) or a checkpoint path."""
    spec = spec.strip()
    entries = all_entries()
    for e in entries:
        if e["name"].lower() == spec.lower():
            return e
    if spec.lower() == "tinygpt3":
        tg3 = [e for e in entries if e["name"].startswith("TinyGPT3")]
        if tg3:
            return tg3[0]
    path = os.path.expanduser(spec)
    if os.path.isfile(path):
        return dict(name=os.path.basename(path), path=os.path.abspath(path), template="auto",
                    desc="checkpoint file")
    return None


def is_available(entry):
    weights_ok = os.path.isfile(entry["path"]) and zipfile.is_zipfile(entry["path"])
    return weights_ok and all(os.path.isfile(p) for p, _ in entry.get("extra", []))


def _fetch(url, path, label):
    """Download one file with a progress bar. Writes to a .part file first, then renames it."""
    import requests
    from rich.progress import BarColumn, DownloadColumn, Progress, TextColumn, TransferSpeedColumn

    os.makedirs(os.path.dirname(path), exist_ok=True)
    part = path + ".part"  # a cut-off download never looks like a valid file
    with requests.get(url, stream=True, timeout=30) as r:
        r.raise_for_status()
        # With gzip the header gives the compressed size, so it cannot be compared with the file size.
        total = None if r.headers.get("content-encoding") else int(r.headers.get("content-length", 0)) or None
        with Progress(TextColumn(f"  Downloading {label}"), BarColumn(), DownloadColumn(),
                      TransferSpeedColumn(), console=console, transient=True) as prog, open(part, "wb") as f:
            task = prog.add_task("dl", total=total)
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                prog.update(task, advance=len(chunk))
    if total and os.path.getsize(part) != total:
        os.remove(part)
        raise IOError("download incomplete, please try again")
    return part


def download(entry):
    """Download released weights (and extra files such as the tokenizer) from Hugging Face."""
    for path, url in entry.get("extra", []):
        if not os.path.isfile(path):
            os.replace(_fetch(url, path, os.path.basename(path)), path)
    if os.path.isfile(entry["path"]) and zipfile.is_zipfile(entry["path"]):
        return
    part = _fetch(entry["url"], entry["path"], entry["name"])
    if not zipfile.is_zipfile(part):
        os.remove(part)
        raise IOError("download incomplete, please try again")
    os.replace(part, entry["path"])


def load_settings():
    try:
        with open(SETTINGS_FILE) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_settings(**kw):
    s = load_settings()
    s.update(kw)
    try:
        os.makedirs(USER_DIR, exist_ok=True)
        with open(SETTINGS_FILE, "w") as f:
            json.dump(s, f, indent=2)
    except OSError:
        pass


# ── Model loading ────────────────────────────────────────────────────

class HFTokenizer:
    """Wraps a Hugging Face tokenizer with the encode/decode/eos_id interface of tinygpt.Tokenizer.

    source is a tokenizer.json file (loaded with the small tokenizers package) or a Hugging Face
    repo name (loaded with transformers).
    """

    def __init__(self, source):
        if os.path.isfile(source):
            from tokenizers import Tokenizer as FastTokenizer
            tok = FastTokenizer.from_file(source)
            self._encode = lambda s: tok.encode(s, add_special_tokens=False).ids
            self._decode = lambda ids: tok.decode(ids, skip_special_tokens=False)
            to_id = tok.token_to_id
            self.eos_id = to_id("<|endoftext|>")
        else:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(source)
            self._encode = lambda s: tok.encode(s, add_special_tokens=False)
            self._decode = tok.decode
            to_id = tok.convert_tokens_to_ids
            self.eos_id = tok.eos_token_id
        self.stop_ids = {self.eos_id, to_id("<|im_end|>")}

    def encode(self, s):
        return self._encode(s)

    def decode(self, ids):
        return self._decode(ids)


def tinygpt3_tokenizer(cfg):
    """The local tokenizer.json when it is there, else the tokenizer from Hugging Face."""
    name = cfg.get("tokenizer", HF_TOKENIZER)
    local = os.path.join(WEIGHTS_DIR, TINYGPT3_TOKENIZER)
    return HFTokenizer(local if name == HF_TOKENIZER and os.path.isfile(local) else name)


class LoadedModel:
    def __init__(self, entry, device):
        path = entry["path"]
        try:  # mmap keeps big training checkpoints (with optimizer state) out of RAM
            ckpt = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        except Exception:
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
        meta = ckpt if isinstance(ckpt, dict) and "model_state_dict" in ckpt else {}
        sd = meta.get("model_state_dict", ckpt)
        sd = {k.removeprefix("_orig_mod.").removeprefix("module."): v for k, v in sd.items()}
        cfg = meta.get("config") if isinstance(meta.get("config"), dict) else {}

        if "attn_every" in cfg:
            from tinygpt.tinygpt3 import TinyGPT3
            self.family = "TinyGPT3"
            # Picks the pure PyTorch Gated DeltaNet on CPU (the fla kernels need a GPU) and drops the MTP heads.
            self.model = TinyGPT3.from_checkpoint(path, device)
            self.tok = tinygpt3_tokenizer(cfg)
            self.block_size = self.model.config.block_size
            self.stop_ids = self.tok.stop_ids
        else:
            self.tok = Tokenizer()
            self.stop_ids = {self.tok.eos_id}
            try:
                config = TinyGPT2Config()
                for k, v in cfg.items():
                    if hasattr(config, k):
                        setattr(config, k, v)
                self.model = TinyGPT2(config, pad_id=self.tok.pad_id)
                self.model.load_state_dict(sd)
                self.family, self.block_size = "TinyGPT2", config.block_size
            except RuntimeError:  # not a TinyGPT2 state dict: the original TinyStories model
                self.model = GPTLanguageModel(GPTConfig())
                self.model.load_state_dict(sd)
                self.family, self.block_size = "TinyGPT", GPTConfig().block_size
        del ckpt, sd
        self.model.to(device).eval()

        self.entry, self.device = entry, torch.device(device)
        self.name = entry["name"]
        template = entry.get("template", "auto")
        if template == "auto":
            template = {"TinyGPT3": "chatml", "TinyGPT2": "alpaca"}.get(self.family)
        self.template = template
        self.rag = entry.get("rag", False)
        self.rag_only = entry.get("rag_only", False)
        self.sampling = dict(SAMPLING_TINYGPT3 if self.family == "TinyGPT3" else SAMPLING_TINYGPT2)
        self.n_params = sum(p.numel() for p in self.model.parameters())
        self.step = meta.get("step", meta.get("opt_step", meta.get("global_step")))
        self.tokens = meta.get("tokens", meta.get("total_tokens_processed"))
        self.val_loss = meta.get("val_loss")

    @property
    def modes(self):
        return MODES if self.template else ["raw"]

    @property
    def default_mode(self):
        return "chat" if self.template else "raw"

    def summary(self):
        bits = [f"{self.n_params / 1e6:.0f}M params", self.family]
        if isinstance(self.step, int):
            bits.append(f"step {self.step:,}")
        if isinstance(self.tokens, (int, float)) and self.tokens:
            bits.append(f"{self.tokens / 1e9:.2f}B tokens")
        bits += [f"ctx {self.block_size}", self.device.type]
        return " · ".join(bits)

    # ── generation ──

    def _decoder(self, ids):
        """Returns (first logits, step function) for the model family, using a cache where the model has one."""
        m = self.model
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        if self.family == "TinyGPT3":
            from tinygpt.tinygpt3 import HybridCache
            cache = HybridCache(m.config.n_layer)
            logits = m(x, cache=cache)[0]
            return logits, lambda t: m(t, cache=cache)[0]
        if self.family == "TinyGPT2":
            logits, _, kv = m(x)
            state = {"kv": kv, "pos": len(ids)}

            def step(t):
                out, _, state["kv"] = m(t, kv_caches=state["kv"], start_pos=state["pos"])
                state["pos"] += 1
                return out
            return logits, step
        seq = {"x": x}

        def step(t):  # TinyGPT has no cache: rerun the window
            seq["x"] = torch.cat([seq["x"], t], dim=1)[:, -self.block_size:]
            return m(seq["x"])[0]
        return m(x)[0], step

    @torch.inference_mode()
    def stream(self, ids, max_new, sampling, on_text=None, should_stop=None, extra_stops=()):
        """Sample up to max_new tokens after ids. Calls on_text with each new piece of text.

        Stops at a stop token, a stop string of the template or extra_stops, Esc/Ctrl-C, or the
        context limit. Returns (text, n_tokens, interrupted). self.last_stop is the stop string
        that ended the text, or None.
        """
        stops = STOP_STRINGS[self.template] + list(extra_stops)
        self.last_stop = None
        hold = max(len(s) for s in stops) - 1  # do not print what could be the start of a stop string
        max_new = min(max_new, self.block_size - len(ids))
        out, emitted, interrupted, text = [], 0, False, ""
        use_amp = self.family == "TinyGPT3" and self.device.type == "cuda"
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits, step = self._decoder(ids)
                seen = None
                for _ in range(max_new):
                    last = logits[:, -1, :].float()
                    if seen is None:
                        seen = torch.zeros_like(last)
                    t = sample_next(last, seen, sampling)
                    if t in self.stop_ids:
                        break
                    seen[0, t] = 1.0
                    out.append(t)
                    text = self.tok.decode(out)
                    hits = [(text.find(s), s) for s in stops if s in text]
                    if hits:
                        cut, self.last_stop = min(hits)
                        text = text[:cut]
                        break
                    if not text.endswith("\ufffd"):  # wait until a multi-byte character is complete
                        safe = len(text) - hold
                        if on_text and safe > emitted:
                            on_text(text[emitted:safe])
                            emitted = safe
                    if should_stop and should_stop():
                        interrupted = True
                        break
                    logits = step(torch.tensor([[t]], device=self.device))
        except KeyboardInterrupt:
            interrupted = True
            text = self.tok.decode(out)
        text = text.rstrip("\ufffd")
        if on_text and len(text) > emitted:
            on_text(text[emitted:])
        return text, len(out), interrupted


def sample_next(logits, seen, s):
    """Pick the next token from (1, V) logits. seen marks tokens already generated (presence penalty)."""
    if s["presence_penalty"]:
        logits = logits - s["presence_penalty"] * seen
    if s["temperature"] <= 0:
        return int(logits.argmax(-1))
    logits = logits / s["temperature"]
    if s["top_k"]:
        v, _ = torch.topk(logits, min(s["top_k"], logits.size(-1)))
        logits = logits.masked_fill(logits < v[:, [-1]], -float("inf"))
    probs = F.softmax(logits, dim=-1)
    if 0 < s["top_p"] < 1:
        sp, si = probs.sort(dim=-1, descending=True)
        sp[sp.cumsum(-1) - sp > s["top_p"]] = 0
        probs = torch.zeros_like(probs).scatter(-1, si, sp)
    return int(torch.multinomial(probs, 1))


# ── Terminal helpers ─────────────────────────────────────────────────

class EscWatcher:
    """While active, lets the generation loop check if Esc was pressed (Unix terminals only)."""

    def __init__(self):
        self.fd = sys.stdin.fileno() if termios and sys.stdin.isatty() else None
        self.old = None

    def __enter__(self):
        if self.fd is not None:
            self.old = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)  # keys arrive one by one, Ctrl-C still works
        return self

    def pressed(self):
        if self.fd is None:
            return False
        while select.select([self.fd], [], [], 0)[0]:
            if os.read(self.fd, 1) == b"\x1b":
                return True
        return False

    def __exit__(self, *exc):
        if self.old is not None:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)
            termios.tcflush(self.fd, termios.TCIFLUSH)  # drop keys typed during the answer


class AnswerPrinter:
    """Prints a streamed answer as '⏺ text', word-wrapped and indented under the bullet."""

    DIM, RESET = "\x1b[2m", "\x1b[0m"

    def __init__(self, lead=""):
        self.started = False
        self.lead = lead  # raw mode: the user's text, shown dim before the continuation
        self.width = max(20, shutil.get_terminal_size().columns - 1)
        self.col = 2
        self.word = ""

    def _emit_word(self):
        w = self.word
        self.word = ""
        if not w:
            return
        if self.col + len(w.rstrip(" ")) > self.width and self.col > 2:
            sys.stdout.write("\n  ")
            self.col = 2
            w = w.lstrip(" ")
        while len(w) > self.width - 2:  # a single word longer than the line
            sys.stdout.write(w[:self.width - self.col] + "\n  ")
            w, self.col = w[self.width - self.col:], 2
        sys.stdout.write(w)
        self.col += len(w)

    def _feed(self, text):
        for ch in text:
            if ch == "\n":
                self._emit_word()
                sys.stdout.write("\n  ")
                self.col = 2
            elif ch == " " and self.word and not self.word.endswith(" "):
                self._emit_word()
                self.word = " "
            else:
                self.word += ch

    def __call__(self, piece):
        if not self.started:
            piece = piece if self.lead else piece.lstrip()
            if not piece:
                return
            console.print(Text("⏺ ", style=ACCENT), end="")
            self.started = True
            if self.lead:
                sys.stdout.write(self.DIM)
                self._feed(self.lead)
                self._emit_word()
                sys.stdout.write(self.RESET)
        self._feed(piece)
        sys.stdout.flush()

    def finish(self):
        if not self.started:
            console.print(Text("⏺ ", style=ACCENT) + Text("(empty answer)", style="dim"), end="")
        self._emit_word()
        sys.stdout.write("\n")
        sys.stdout.flush()


def info(msg, style="dim"):
    console.print(Text("  ⎿  ", style="dim") + Text(msg, style=style))


def pick(title, options, current):
    """Arrow-key picker. options: list of (label, description, note). Returns the chosen index or None."""
    if not (HAVE_PTK and sys.stdin.isatty()):
        for i, (label, desc, note) in enumerate(options, 1):
            console.print(Text(f"  {i}. {label}  ") + Text(f"{desc} {note}", style="dim"))
        try:
            choice = input("  Number: ").strip()
            return int(choice) - 1 if choice.isdigit() and 0 < int(choice) <= len(options) else None
        except EOFError:
            return None

    from prompt_toolkit.application import Application
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.layout import HSplit, Layout, Window
    from prompt_toolkit.layout.controls import FormattedTextControl
    from prompt_toolkit.styles import Style

    pos = [max(current, 0)]
    width = max(len(o[0]) for o in options) + 2

    def render():
        lines = [("class:title", f" {title}\n"), ("class:dim", " ↑/↓ to move · Enter to select · Esc to cancel\n\n")]
        for i, (label, desc, note) in enumerate(options):
            sel = i == pos[0]
            lines.append(("class:sel" if sel else "", f" {'❯' if sel else ' '} {i + 1}. {label:<{width}}"))
            lines.append(("class:check", "✔ " if i == current else "  "))
            lines.append(("class:dim", f"{desc}"))
            lines.append(("class:note", f"  {note}\n" if note else "\n"))
        return lines

    kb = KeyBindings()

    @kb.add("up")
    @kb.add("k")
    def _(e):
        pos[0] = (pos[0] - 1) % len(options)

    @kb.add("down")
    @kb.add("j")
    def _(e):
        pos[0] = (pos[0] + 1) % len(options)

    @kb.add("enter")
    def _(e):
        e.app.exit(result=pos[0])

    @kb.add("escape", eager=True)
    @kb.add("c-c")
    @kb.add("q")
    def _(e):
        e.app.exit(result=None)

    for d in range(1, min(len(options), 9) + 1):
        kb.add(str(d))(lambda e, d=d: e.app.exit(result=d - 1))

    style = Style.from_dict({"title": "bold", "dim": "#8a8a8a", "sel": f"{ACCENT} bold",
                             "check": "#5fd75f", "note": "#d7af5f"})
    app = Application(layout=Layout(HSplit([Window(FormattedTextControl(render), always_hide_cursor=True)])),
                      key_bindings=kb, style=style, full_screen=False, erase_when_done=True)
    return app.run()


# ── Session and slash commands ───────────────────────────────────────

COMMANDS = {}
ALIASES = {"exit": "quit", "q": "quit", "info": "status", "new": "clear", "load": "model",
           "docs": "doc", "regen": "retry", "?": "help"}


def command(name, desc, usage=None):
    def deco(fn):
        COMMANDS[name] = dict(fn=fn, desc=desc, usage=usage or f"/{name}")
        return fn
    return deco


class Session:
    def __init__(self, args, device):
        self.args, self.device = args, device
        self.lm = None
        self.mode = "chat"
        self.sampling = {}
        self.max_tokens = args.max_tokens
        self.system = args.system or ""
        self.messages = []    # chat turns: {'role', 'content'}
        self.docs = []        # RAG documents
        self.transcript = []  # everything said, for /save
        self.last_input = None
        self.ctx_used = 0
        # Web search tool for TinyGPT3. None means "the model's default": on for models trained on
        # tool use (TOOL_MODELS), off for the others, which call it for every message, even "Hi".
        # /tools on|off or --tools / --no-tools override it.
        self.tools = args.tools

    def load(self, entry, announce=True):
        if not is_available(entry):
            if not entry.get("url"):
                info(f"Not found: {entry['path']}", "red")
                return False
            try:
                download(entry)
            except Exception as e:
                info(f"Download failed: {e}", "red")
                return False
        old = self.lm
        self.lm = None
        del old
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        t0 = time.time()
        try:
            with console.status(f"[dim]Loading {entry['name']}…[/dim]", spinner="dots"):
                lm = LoadedModel(entry, self.device)
        except Exception as e:
            info(f"Failed to load {entry['name']}: {e}", "red")
            return False
        self.lm = lm
        self.sampling = dict(lm.sampling)
        a = self.args  # values given on the command line win over the model defaults
        for k in ("temperature", "top_k", "top_p", "presence_penalty"):
            if getattr(a, k) is not None:
                self.sampling[k] = getattr(a, k)
        self.mode = lm.default_mode
        self.ctx_used = 0
        save_settings(model=entry["name"] if entry.get("template") != "auto" else entry["path"])
        if announce:
            info(f"Loaded {lm.name} · {lm.summary()} · {time.time() - t0:.1f}s")
        return True

    # ── prompt building ──

    def build_ids(self, text):
        """Token ids for the next answer. In chat mode the oldest turns are dropped if the context is full."""
        lm, budget = self.lm, self.lm.block_size - min(self.max_tokens, self.lm.block_size // 2)
        if self.mode == "raw":
            return lm.tok.encode(text)[-budget:]
        if self.docs and lm.template == "alpaca":
            return lm.tok.encode(format_rag_prompt(self.docs, text))[-budget:]
        if self.docs:  # chatml models: put the documents into the user turn
            body = "\n\n".join(f"[{i + 1}] {d.strip()}" for i, d in enumerate(self.docs))
            text = f"Documents:\n{body}\n\nQuestion: {text}"
        history = self.messages if self.mode == "chat" else []
        fmt = format_chatml if lm.template == "chatml" else format_chat_prompt
        while True:
            turns = history + [dict(role="user", content=text)]
            ids = lm.tok.encode(fmt(turns, self.effective_system()))
            if len(ids) <= budget or not history:
                return ids[-budget:]
            history = history[2:]

    @property
    def tools_active(self):
        """The web search tool is offered to TinyGPT3-style (chatml) models in chat and instruction mode."""
        if self.lm is None or self.lm.template != "chatml" or self.mode == "raw":
            return False
        return self.tools if self.tools is not None else self.lm.entry.get("tools", False)

    def effective_system(self):
        if not self.tools_active:
            return self.system
        tool = TOOL_SYSTEM_PROMPT.format(date=time.strftime("%B %d, %Y"))
        return tool + ("\n\n" + self.system if self.system else "")

    def _printer(self, interactive, lead=""):
        if interactive:
            return AnswerPrinter(lead=lead)

        def plain(piece):
            sys.stdout.write(piece)
            sys.stdout.flush()
        plain.finish = lambda: sys.stdout.write("\n")
        plain.started = False
        return plain

    def _search(self, query, interactive):
        """Run the web search and show it like a tool call. Returns the results text for the model."""
        console.print(Text("⏺ ", style=ACCENT) + Text("web_search", style="bold") + Text(f'("{query}")'))
        if interactive:
            with console.status("[dim]Searching…[/dim]", spinner="dots"):
                results = web_search(query)
        else:
            results = web_search(query)
        sites = ", ".join(dict.fromkeys(urllib_domain(r["url"]) for r in results))
        info(f"{len(results)} results · {sites}" if results else "No results (search failed or found nothing)")
        return results

    def _generate(self, ids, interactive, lead="", extra_stops=()):
        printer = self._printer(interactive, lead=lead)
        with EscWatcher() as esc:
            answer, n, stopped = self.lm.stream(ids, self.max_tokens, self.sampling, on_text=printer,
                                                should_stop=esc.pressed if interactive else None,
                                                extra_stops=extra_stops)
        return answer, n, stopped, printer

    def _ask_query(self, ids, before, text):
        """Constrained tool call: we write the JSON up to the query string, so the call is always valid
        and names the right tool. The model only writes the query (greedy, not shown)."""
        greedy = dict(temperature=0.0, top_k=0, top_p=1.0, presence_penalty=0.0)
        q, n, _ = self.lm.stream(ids + self.lm.tok.encode(before + "<tool_call>" + CALL_PREFIX), 40, greedy,
                                 extra_stops=['"', "\n"])
        q = q.strip()
        # Use the user's words instead of an empty query, the prompt's placeholder, or a query that
        # shares no word with the message (the model sometimes copies an old question from the chat).
        words = set(re.findall(r"\w{3,}", text.lower()))
        ok = q and "search query" not in q.lower() and "<" not in q and words & set(re.findall(r"\w{3,}", q.lower()))
        return (q if ok else text), n

    def respond(self, text, interactive=True, force_search=False):
        """Answer text.

        With the search tool on (TinyGPT3), the model may start its answer with <tool_call>. Then it
        writes a search query, the search runs, and the model answers from the results. /search
        (force_search) skips the model's choice and searches right away, for any model.
        """
        lm = self.lm
        if lm.rag_only and not self.docs and self.mode != "raw" and not force_search:
            info("This model answers from documents. Add one with /doc <file or text>.", "yellow")
            return
        self.last_input = text
        if not interactive and self.mode == "raw":
            sys.stdout.write(text)
        t0, total, query = time.time(), 0, (text if force_search else None)

        if query is None:
            ids = self.build_ids(text)
            # With tools on, always stop at <tool_call> so the call is never printed.
            answer, n, stopped, printer = self._generate(
                ids, interactive, lead=text if self.mode == "raw" else "",
                extra_stops=["<tool_call>"] if self.tools_active else ())
            total += n
            if printer.started or lm.last_stop != "<tool_call>" or stopped:
                printer.finish()
            if lm.last_stop == "<tool_call>" and not stopped:
                query, n = self._ask_query(ids, answer, text)
                total += n

        if query is not None:
            # Answer from the results. They go in as documents with the tool prompt removed: the base
            # model answers from documents well, but given a tool turn it keeps calling the tool again.
            t_s = time.time()
            results = self._search(query, interactive)
            t0 += time.time() - t_s  # tok/s counts generation time only
            saved = self.docs, self.tools
            self.docs = [f"{r['title']} ({urllib_domain(r['url'])})\n{r['snippet'][:300]}" for r in results] or self.docs
            self.tools = False
            try:
                ids = self.build_ids(text)
                answer, n, stopped, printer = self._generate(ids, interactive)
                total += n
                printer.finish()
            finally:
                self.docs, self.tools = saved

        dt = max(time.time() - t0, 1e-6)
        if interactive:
            info(f"{total} tokens · {total / dt:.1f} tok/s" + (" · stopped" if stopped else ""))
        self.ctx_used = len(ids) + total
        if self.mode == "chat" and not self.docs:
            self.messages += [dict(role="user", content=text), dict(role="assistant", content=answer.strip())]
        self.transcript.append((text, answer.strip(), lm.name, self.mode))

    def toolbar(self):
        lm = self.lm
        name = lm.name if lm else "no model"
        ctx = f"ctx {self.ctx_used}/{lm.block_size}" if lm else ""
        docs = f" · {len(self.docs)} doc{'s' if len(self.docs) != 1 else ''}" if self.docs else ""
        search = " · web search" if self.tools_active else ""
        left = f"  {name} · {self.mode} · temp {self.sampling.get('temperature', '-')} · {ctx}{docs}{search}"
        right = "/ commands · esc stops · esc⏎ newline  "
        cols = shutil.get_terminal_size().columns
        rule = "─" * cols
        gap = max(1, cols - len(left) - len(right))
        return [("class:rule", rule + "\n"), ("class:status", left), ("", " " * gap), ("class:hint", right)]


def parse_number(arg, kind, lo, name, state_set):
    try:
        v = kind(arg)
        if v < lo:
            raise ValueError
    except ValueError:
        info(f"Invalid value. Usage: /{name} <number>", "red")
        return
    state_set(v)


@command("help", "Show the commands and shortcuts")
def cmd_help(s, arg):
    t = Table(box=None, show_header=False, padding=(0, 2))
    for name in COMMANDS:
        t.add_row(Text(COMMANDS[name]["usage"], style=ACCENT), Text(COMMANDS[name]["desc"], style="dim"))
    console.print(Text("\n  Commands", style="bold"))
    console.print(t)
    console.print(Text("\n  Shortcuts", style="bold"))
    for k, d in [("Tab", "complete a command or model name"), ("Esc", "stop the answer"),
                 ("Esc, Enter", "new line in your message"), ("↑ / ↓", "previous messages"),
                 ("Ctrl-C twice / Ctrl-D", "exit")]:
        console.print(Text(f"    {k:<24}", style=ACCENT) + Text(d, style="dim"))
    console.print()


@command("model", "Switch model (picker), or give a name or checkpoint path", "/model [name|path]")
def cmd_model(s, arg):
    if arg:
        entry = resolve_model(arg)
        if not entry:
            info(f"Unknown model or file: {arg}. Type /model to see the list.", "red")
            return
    else:
        entries = all_entries()
        cur = next((i for i, e in enumerate(entries) if s.lm and e["path"] == s.lm.entry["path"]), -1)
        opts = [(e["name"], e["desc"], "" if is_available(e) else "(download)") for e in entries]
        i = pick("Select model", opts, cur)
        if i is None:
            info("Kept " + (s.lm.name if s.lm else "no model"))
            return
        entry = entries[i]
        if s.lm and entry["path"] == s.lm.entry["path"]:
            info(f"Already using {s.lm.name}")
            return
    if s.load(entry):
        smp = s.sampling
        info(f"Mode {s.mode} · temp {smp['temperature']} · top_k {smp['top_k']} · top_p {smp['top_p']} · "
             f"penalty {smp['presence_penalty']}")
        if s.lm.rag_only:
            info("This model answers from documents. Add them with /doc <file or text>.", "yellow")


@command("mode", "chat (multi-turn), instruction (one turn) or raw (text completion)", "/mode [name]")
def cmd_mode(s, arg):
    modes = s.lm.modes
    if not arg:
        opts = [(m, {"chat": "multi-turn, remembers the conversation", "instruction": "one turn, no memory",
                     "raw": "plain text completion, the model continues your text"}[m], "") for m in modes]
        i = pick("Select mode", opts, modes.index(s.mode))
        if i is None:
            return
        arg = modes[i]
    arg = arg.strip().lower()
    if arg not in modes:
        info(f"{s.lm.name} supports: {', '.join(modes)}", "red")
        return
    s.mode = arg
    info(f"Mode: {arg}")


@command("temp", "Sampling temperature (0 = always the most likely token)", "/temp <value>")
def cmd_temp(s, arg):
    if not arg:
        return info(f"Temperature: {s.sampling['temperature']}")
    parse_number(arg, float, 0, "temp", lambda v: (s.sampling.update(temperature=v), info(f"Temperature: {v}")))


@command("topk", "Top-k sampling (0 = off)", "/topk <value>")
def cmd_topk(s, arg):
    if not arg:
        return info(f"Top-k: {s.sampling['top_k']}")
    parse_number(arg, int, 0, "topk", lambda v: (s.sampling.update(top_k=v), info(f"Top-k: {v}")))


@command("topp", "Top-p (nucleus) sampling (1 = off)", "/topp <value>")
def cmd_topp(s, arg):
    if not arg:
        return info(f"Top-p: {s.sampling['top_p']}")
    parse_number(arg, float, 0, "topp", lambda v: (s.sampling.update(top_p=v), info(f"Top-p: {v}")))


@command("penalty", "Presence penalty against repeating tokens (0 = off)", "/penalty <value>")
def cmd_penalty(s, arg):
    if not arg:
        return info(f"Presence penalty: {s.sampling['presence_penalty']}")
    parse_number(arg, float, 0, "penalty",
                 lambda v: (s.sampling.update(presence_penalty=v), info(f"Presence penalty: {v}")))


@command("max", "Max new tokens per answer", "/max <value>")
def cmd_max(s, arg):
    if not arg:
        return info(f"Max tokens: {s.max_tokens}")
    parse_number(arg, int, 1, "max", lambda v: (setattr(s, "max_tokens", v), info(f"Max tokens: {v}")))


@command("system", "Set the system prompt, or 'clear' it", "/system [text|clear]")
def cmd_system(s, arg):
    if not arg:
        return info(f"System prompt: {s.system or '(none)'}")
    s.system = "" if arg.strip().lower() == "clear" else arg
    info("System prompt cleared" if not s.system else f"System prompt: {s.system}")


@command("doc", "Add a document (file or text) to answer from, list them, or 'clear'", "/doc [file|text|clear]")
def cmd_doc(s, arg):
    if not arg:
        if not s.docs:
            return info("No documents. Add one with /doc <file or text>.")
        for i, d in enumerate(s.docs, 1):
            short = " ".join(d.split())
            info(f"[{i}] {short[:90]}{'…' if len(short) > 90 else ''}")
        return
    if arg.strip().lower() == "clear":
        s.docs.clear()
        return info("Documents cleared")
    if not s.lm.template:
        return info(f"{s.lm.name} is a text completion model and cannot use documents.", "red")
    path = os.path.expanduser(arg.strip())
    text = open(path, encoding="utf-8", errors="replace").read() if os.path.isfile(path) else arg
    s.docs.append(text)
    n = len(s.lm.tok.encode(text))
    info(f"Added document [{len(s.docs)}] · {n} tokens" + (" (from file)" if os.path.isfile(path) else ""))
    if not s.lm.rag:
        info(f"{s.lm.name} was not trained on documents. TinyGPT2.1-Chat or -RAG work better.", "yellow")


@command("tools", "Let TinyGPT3 call web search when it wants to: on or off", "/tools [on|off]")
def cmd_tools(s, arg):
    if arg.strip().lower() in ("on", "off"):
        s.tools = arg.strip().lower() == "on"
    elif arg:
        return info("Usage: /tools on  or  /tools off", "red")
    if s.lm.template != "chatml":
        return info(f"{s.lm.name} has no tool format. Use /search <question> to answer from web results.", "yellow")
    on = s.tools if s.tools is not None else s.lm.entry.get("tools", False)
    info(f"Web search tool: {'on' if on else 'off'}" + (" (model default)" if s.tools is None else "")
         + (" (not used in raw mode)" if on and s.mode == "raw" else ""))


@command("search", "Search the web now, then answer from the results", "/search <question>")
def cmd_search(s, arg):
    if not arg:
        return info("Usage: /search <question>", "red")
    if s.mode == "raw":
        return info("Switch to chat or instruction mode first (/mode chat).", "yellow")
    s.respond(arg, force_search=True)


@command("clear", "Start a new conversation")
def cmd_clear(s, arg):
    s.messages.clear()
    s.ctx_used = 0
    info("Conversation cleared" + (" (documents kept, /doc clear removes them)" if s.docs else ""))


@command("retry", "Answer the last message again")
def cmd_retry(s, arg):
    if not s.last_input:
        return info("Nothing to retry yet.")
    if s.mode == "chat" and len(s.messages) >= 2 and s.messages[-2]["content"] == s.last_input:
        del s.messages[-2:]
    if s.transcript:
        s.transcript.pop()
    console.print(Text("> ", style="dim") + Text(s.last_input, style="dim"))
    s.respond(s.last_input)


@command("status", "Model and session details")
def cmd_status(s, arg):
    lm = s.lm
    t = Table(box=None, show_header=False, padding=(0, 2))
    rows = [("Model", lm.name), ("File", os.path.relpath(lm.entry["path"])), ("Type", lm.family),
            ("Parameters", f"{lm.n_params / 1e6:.1f}M"), ("Context", f"{lm.block_size} tokens"),
            ("Trained", f"step {lm.step}, {lm.tokens / 1e9:.2f}B tokens" if lm.tokens else str(lm.step or "?")),
            ("Val loss", f"{lm.val_loss:.4f}" if isinstance(lm.val_loss, float) else "?"),
            ("Prompt format", lm.template or "none (text completion)"), ("Device", str(lm.device)),
            ("Mode", s.mode), ("Sampling", " · ".join(f"{k} {v}" for k, v in s.sampling.items())),
            ("Max tokens", str(s.max_tokens)), ("System", s.system or "(none)"),
            ("Chat turns", str(len(s.messages) // 2)), ("Documents", str(len(s.docs))),
            ("Web search tool", "on" if s.tools_active else ("off" if lm.template == "chatml" else "n/a (use /search)"))]
    for k, v in rows:
        t.add_row(Text(k, style="dim"), Text(v))
    console.print(Panel(t, title="status", title_align="left", border_style="grey35", expand=False))


@command("save", "Save the conversation to a markdown file", "/save [file]")
def cmd_save(s, arg):
    if not s.transcript:
        return info("Nothing to save yet.")
    path = arg.strip() or time.strftime("tinygpt_chat_%Y%m%d_%H%M%S.md")
    with open(path, "w") as f:
        f.write(f"# TinyGPT chat, {time.strftime('%Y-%m-%d %H:%M')}\n\n")
        if s.system:
            f.write(f"**System:** {s.system}\n\n")
        for i, d in enumerate(s.docs, 1):
            f.write(f"**Document [{i}]:**\n\n{d.strip()}\n\n")
        for q, a, model, mode in s.transcript:
            f.write(f"**You** ({mode}):\n\n{q}\n\n**{model}:**\n\n{a}\n\n---\n\n")
    info(f"Saved to {path}")


@command("quit", "Exit")
def cmd_quit(s, arg):
    raise EOFError


def run_command(s, line):
    name, _, arg = line[1:].partition(" ")
    name = ALIASES.get(name.lower(), name.lower())
    if name not in COMMANDS:
        info(f"Unknown command /{name}. Type /help to see the commands.", "red")
        return
    COMMANDS[name]["fn"](s, arg.strip())


# ── Interactive loop ─────────────────────────────────────────────────

def make_prompt(s):
    """prompt_toolkit session with slash-command completion, history and a status bar."""
    from prompt_toolkit import PromptSession
    from prompt_toolkit.completion import Completer, Completion, PathCompleter
    from prompt_toolkit.document import Document
    from prompt_toolkit.history import FileHistory, InMemoryHistory
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.styles import Style

    class SlashCompleter(Completer):
        paths = PathCompleter(expanduser=True)

        def get_completions(self, document, event):
            t = document.text_before_cursor
            if not t.startswith("/"):
                return
            if " " not in t:
                for name, c in COMMANDS.items():
                    if name.startswith(t[1:].lower()):
                        yield Completion("/" + name, start_position=-len(t), display="/" + name,
                                         display_meta=c["desc"])
                return
            cmd, _, arg = t[1:].partition(" ")
            cmd = ALIASES.get(cmd.lower(), cmd.lower())
            if cmd == "model":
                for e in all_entries():
                    if e["name"].lower().startswith(arg.lower()):
                        yield Completion(e["name"], start_position=-len(arg), display_meta=e["desc"])
            elif cmd == "mode":
                for m in (s.lm.modes if s.lm else MODES):
                    if m.startswith(arg.lower()):
                        yield Completion(m, start_position=-len(arg))
            elif cmd == "doc":
                yield from self.paths.get_completions(Document(arg, len(arg)), event)

    kb = KeyBindings()

    @kb.add("escape", "enter")
    def _(e):
        e.current_buffer.insert_text("\n")

    try:
        os.makedirs(USER_DIR, exist_ok=True)
        history = FileHistory(HISTORY_FILE)
    except OSError:
        history = InMemoryHistory()
    style = Style.from_dict({
        "bottom-toolbar": "noreverse", "rule": "#5f5f5f", "status": "#8a8a8a", "hint": "#5f5f5f",
        "prompt": "bold", "completion-menu": "bg:default", "completion-menu.completion": "bg:default #bcbcbc",
        "completion-menu.completion.current": f"bg:#303030 {ACCENT} bold",
        "completion-menu.meta.completion": "bg:default #6c6c6c",
        "completion-menu.meta.completion.current": "bg:#303030 #bcbcbc",
    })

    def message():
        cols = shutil.get_terminal_size().columns
        return [("class:rule", "─" * cols + "\n"), ("class:prompt", "> ")]

    session = PromptSession(history=history, completer=SlashCompleter(), complete_while_typing=True,
                            key_bindings=kb, style=style, bottom_toolbar=s.toolbar,
                            reserve_space_for_menu=8, prompt_continuation="  ")
    return lambda: session.prompt(message)


def print_welcome(s):
    body = Text()
    body.append("✻ ", style=ACCENT)
    body.append("Welcome to TinyGPT!\n\n", style="bold")
    body.append("  /help for help, /model to switch models\n\n", style="italic dim")
    body.append(f"  model: {s.lm.name}\n", style="dim")
    body.append(f"  {s.lm.summary()}\n", style="dim")
    body.append(f"  cwd: {os.getcwd()}", style="dim")
    console.print(Panel(body, border_style=ACCENT, expand=False, padding=(0, 2)))
    if s.lm.rag_only:
        info("This model answers from documents. Add them with /doc <file or text>.", "yellow")
    console.print()


def interactive(s):
    tty_in = sys.stdin.isatty()
    read = make_prompt(s) if HAVE_PTK and tty_in else (lambda: input("> " if tty_in else ""))
    if tty_in and not HAVE_PTK:
        info("Install prompt_toolkit for completion, the status bar and the picker: pip install prompt_toolkit",
             "yellow")
    print_welcome(s)
    last_ctrl_c = 0.0
    while True:
        try:
            line = read()
        except KeyboardInterrupt:
            if time.time() - last_ctrl_c < 2:
                break
            last_ctrl_c = time.time()
            info("Press Ctrl-C again to exit")
            continue
        except EOFError:
            break
        if not tty_in:  # piped input: show what was read
            console.print(Text("> ", style="bold") + Text(line))
        line = line.strip()
        if not line:
            continue
        try:
            if line.startswith("/"):
                run_command(s, line)
            else:
                s.respond(line)
        except EOFError:
            break
        console.print()
    console.print(Text("Bye!", style="dim"))


# ── Main ─────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="Chat with TinyGPT models in the terminal. Run with no arguments to start.")
    p.add_argument("--model", default=None, help="Model name, e.g. TinyGPT2.1-Chat or TinyGPT3 (default: last used)")
    p.add_argument("--checkpoint", default=None, help="Path to any TinyGPT/TinyGPT2/TinyGPT3 checkpoint")
    p.add_argument("--list", action="store_true", help="List the models and exit")
    p.add_argument("--prompt", default=None, help="Answer one prompt and exit")
    p.add_argument("--mode", default=None, choices=MODES, help="chat, instruction or raw (default: per model)")
    p.add_argument("--raw", action="store_true", help="Shorthand for --mode raw")
    p.add_argument("--doc", action="append", default=[], help="Document (text or a .txt path) to answer from. Repeatable.")
    p.add_argument("--max_tokens", type=int, default=300, help="Max new tokens per answer (default: 300)")
    p.add_argument("--temperature", type=float, default=None, help="Default: per model")
    p.add_argument("--top_k", type=int, default=None, help="Default: per model")
    p.add_argument("--top_p", type=float, default=None, help="Default: per model")
    p.add_argument("--presence_penalty", type=float, default=None, help="Default: per model")
    p.add_argument("--system", default=None, help="System prompt")
    p.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    p.add_argument("--tools", action=argparse.BooleanOptionalAction, default=None,
                   help="Let TinyGPT3 call the web search tool itself. Default: on for models trained on "
                        "tool use (TinyGPT3.5), off for the others. /search always works.")
    args = p.parse_args()

    if args.list:
        for e in all_entries():
            mark = "✔" if is_available(e) else " "
            console.print(Text(f" {mark} {e['name']:<24} ") + Text(e["desc"], style="dim"), soft_wrap=True)
        return

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    s = Session(args, device)

    spec = args.checkpoint or args.model or load_settings().get("model") or DEFAULT_MODEL
    entry = resolve_model(spec)
    if entry is None:
        if args.checkpoint or args.model:
            p.error(f"unknown model or file: {spec}. Use --list to see the models.")
        entry = resolve_model(DEFAULT_MODEL)  # the saved model is gone
    if not s.load(entry, announce=False):
        sys.exit(1)

    mode = "raw" if args.raw else args.mode
    if mode:
        if mode not in s.lm.modes:
            p.error(f"{s.lm.name} supports: {', '.join(s.lm.modes)}")
        s.mode = mode
    for d in args.doc:
        s.docs.append(open(d, encoding="utf-8").read() if os.path.isfile(d) else d)

    if args.prompt is not None:
        s.respond(args.prompt, interactive=False)
    else:
        interactive(s)


if __name__ == "__main__":
    main()
