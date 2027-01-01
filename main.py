import json
import os
import time
import zipfile

import requests
import streamlit as st
import torch

from tinygpt import GPTLanguageModel, TinyGPT2, GPTConfig, TinyGPT2Config, Tokenizer
from tinygpt.utils import generate


st.set_page_config(page_title="TinyGPT", page_icon=":robot_face:", layout="wide")

HF_BASE = "https://huggingface.co/NotShrirang/tinygpt/resolve/main"
WEIGHTS_DIR = "./tinygpt/weights"


def hf_file(name):
    """Local path and download URL for one release file."""
    return {"local_path": f"{WEIGHTS_DIR}/{name}", "download_url": f"{HF_BASE}/{name}"}


MODEL_CONFIGS = {
    "TinyGPT3.5-369M": {
        "family": "tinygpt3",
        **hf_file("tinygpt3_5_369m_chat.pt"),
        "tokenizer": hf_file("tinygpt3_tokenizer.json"),
        "description": "369M hybrid model (Gated DeltaNet + gated attention), pretrained on about 10B tokens. "
                       "Tuned on long multi-turn chats and instruction following, then DPO. Remembers what you "
                       "said earlier in the chat and follows format rules.",
        "chat": True,
    },
    "TinyGPT2.1-Chat": {
        "class": TinyGPT2,
        "config": TinyGPT2Config(),
        **hf_file("tinygpt2_1_chat.pth"),
        "description": "TinyGPT2.1 instruction-tuned for general chat (smol-smoltalk, small talk and RAG examples). "
                       "Chat normally, or paste documents to ask questions about them.",
        "sft": True,
        "optional_docs": True,
    },
    "TinyGPT2.1-RAG": {
        "class": TinyGPT2,
        "config": TinyGPT2Config(),
        **hf_file("tinygpt2_1_rag.pth"),
        "description": "TinyGPT2.1 fine-tuned to answer from documents you give it, with [n] citations. "
                       "It says so when the documents do not contain the answer, and ignores instructions hidden in them.",
        "rag": True,
    },
    "TinyGPT2.1": {
        "class": TinyGPT2,
        "config": TinyGPT2Config(),
        **hf_file("tinygpt2_1_base.pth"),
        "description": "A 95M parameter GPT model with RoPE, GQA, and RMSNorm, pretrained on 3B tokens of FineWeb-Edu.",
        "sft": False,
    },
    "TinyGPT2-SFT": {
        "class": TinyGPT2,
        "config": TinyGPT2Config(),
        **hf_file("tinygpt2_ckpt_2026_02_21_8_15_it.pth"),
        "description": "TinyGPT2 instruction fine-tuned on Stanford Alpaca (52K instructions). Follows instructions and answers questions.",
        "sft": True,
    },
    "TinyGPT2": {
        "class": TinyGPT2,
        "config": TinyGPT2Config(),
        **hf_file("tinygpt2_ckpt_2026_02_18_20_42.pth"),
        "description": "A 95M parameter GPT model with RoPE, GQA, and RMSNorm, pretrained on 2.1B tokens of OpenWebText.",
        "sft": False,
    },
    "TinyGPT": {
        "class": GPTLanguageModel,
        "config": GPTConfig(),
        **hf_file("final_model_tiny_stories_tiktoken_best22042025_1_weights.pt"),
        "description": "A 51M parameter GPT model trained on a dataset of tiny stories.",
    },
}

# TinyGPT3 chat settings
TINYGPT3_CONTEXT = 2048
TINYGPT3_STOP_IDS = (2, 0)  # <|im_end|>, <|endoftext|>


# ---------------------------------------------------------------------------
# Prompt formats
# ---------------------------------------------------------------------------

def format_rag_prompt(documents, question):
    """Same format as RAG SFT: numbered documents, then the question."""
    docs = "\n\n".join(f"[{i + 1}] {d.strip()}" for i, d in enumerate(documents))
    return f"### Documents:\n{docs}\n\n### Question:\n{question.strip()}\n\n### Response:\n"


def format_sft_prompt(instruction, input_text=""):
    """Format a prompt for the instruction fine-tuned model using the Alpaca template."""
    if input_text.strip():
        return f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n"
    return f"### Instruction:\n{instruction}\n\n### Response:\n"


def build_chatml_prompt(tokenizer, history, user_msg, max_new_tokens):
    """Token ids for a multi-turn ChatML prompt, with no system prompt.

    The oldest user/assistant pairs are dropped until the prompt and the reply fit in the
    context. Returns (ids, number of pairs dropped).
    """
    def enc(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    pairs = []
    for i in range(0, len(history) - 1, 2):
        user, assistant = history[i], history[i + 1]
        pairs.append(enc(f"<|im_start|>user\n{user['content']}<|im_end|>\n"
                         f"<|im_start|>assistant\n{assistant['content']}<|im_end|>\n"))
    last = enc(f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n")

    budget = TINYGPT3_CONTEXT - max_new_tokens
    dropped = 0
    while pairs and sum(map(len, pairs)) + len(last) > budget:
        pairs.pop(0)
        dropped += 1
    ids = [t for p in pairs for t in p] + last
    # A single message that is longer than the context: keep its end.
    return ids[-budget:], dropped


# ---------------------------------------------------------------------------
# Download and load
# ---------------------------------------------------------------------------

def is_valid_weights(path):
    """torch.save files are zip archives. A cut-off download fails this check."""
    return zipfile.is_zipfile(path)


def is_valid_json(path):
    """A cut-off tokenizer download is not valid JSON."""
    try:
        with open(path, encoding="utf-8") as f:
            json.load(f)
        return True
    except (OSError, ValueError):
        return False


def is_valid_file(path, kind_from=None):
    """Check a file. kind_from is the name that decides the type (the final name for a .part file)."""
    return is_valid_json(path) if (kind_from or path).endswith(".json") else is_valid_weights(path)


def required_files(model_name):
    """All (local_path, download_url) pairs a model needs."""
    cfg = MODEL_CONFIGS[model_name]
    files = [(cfg["local_path"], cfg["download_url"])]
    if "tokenizer" in cfg:
        files.append((cfg["tokenizer"]["local_path"], cfg["tokenizer"]["download_url"]))
    return files


def download_file(url, local_path):
    """Download one file from URL to local path, with a progress bar."""
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    # Write to a temp file and rename at the end. An interrupted download then never leaves
    # a half-written file at local_path, which would look "available" but fail to load.
    part_path = local_path + ".part"

    # Ask for the raw file. Hugging Face may gzip text files like the tokenizer JSON, and then
    # content-length is the compressed size, which never matches the bytes we receive.
    with requests.get(url, stream=True, headers={"Accept-Encoding": "identity"}, timeout=60) as r:
        r.raise_for_status()
        compressed = r.headers.get("content-encoding", "identity") != "identity"
        total_size = 0 if compressed else int(r.headers.get("content-length", 0))

        progress_bar = st.progress(0)
        status_text = st.empty()

        downloaded = 0
        with open(part_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_size > 0:
                        progress_bar.progress(downloaded / total_size)
                        status_text.text(f"Downloaded {downloaded / 1024 / 1024:.1f}MB / {total_size / 1024 / 1024:.1f}MB")

        progress_bar.empty()
        status_text.empty()

    if (total_size and downloaded != total_size) or not is_valid_file(part_path, kind_from=local_path):
        os.remove(part_path)
        raise IOError(f"Download incomplete ({downloaded / 1024 / 1024:.1f} MB). Please try again.")
    os.replace(part_path, local_path)


def ensure_model_downloaded(model_name):
    """Download any missing files for the model. Returns True when all files are present."""
    missing = [(p, u) for p, u in required_files(model_name) if not os.path.exists(p)]
    if not missing:
        return True

    with st.spinner(f"Downloading {model_name} model..."):
        st.info(f"Model files not found. Downloading {model_name} from Hugging Face...")
        try:
            for local_path, url in missing:
                download_file(url, local_path)
            st.success(f"{model_name} downloaded successfully!")
            return True
        except Exception as e:
            st.error(f"Failed to download {model_name}: {e}")
            return False


# Keep only one model in RAM. TinyGPT3 alone needs about 1.5 GB in fp32.
@st.cache_resource(max_entries=1)
def load_model(model_name):
    """Load the model and its tokenizer on the CPU."""
    cfg = MODEL_CONFIGS[model_name]
    if cfg.get("family") == "tinygpt3":
        # Imported here so the older models do not pay for it.
        from tokenizers import Tokenizer as HFTokenizer
        from tinygpt.tinygpt3 import TinyGPT3

        model = TinyGPT3.from_checkpoint(cfg["local_path"], device="cpu")
        model.eval()
        return model, HFTokenizer.from_file(cfg["tokenizer"]["local_path"])

    if cfg["class"] is TinyGPT2:
        model = TinyGPT2.from_pretrained(cfg["local_path"], device="cpu")
    else:
        model = cfg["class"].from_pretrained(pretrained_model_path=cfg["local_path"], device="cpu")
    return model, Tokenizer()


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def generate_text(model, tokenizer, input_tokens, max_new_tokens=100, temperature=0.8, top_k=50, top_p=0.95,
                  word_repetition_penalty=1.0):
    """Stream text from the TinyGPT / TinyGPT2 models."""
    generated_text = ""
    yielded_len = 0
    eos_text = "<|endoftext|>"
    eos_buf_len = len(eos_text)
    for idx_next in generate(model, input_tokens, max_new_tokens, temperature=temperature, top_k=top_k, top_p=top_p,
                             word_repetition_penalty=word_repetition_penalty):
        last_token = idx_next[:, -1]
        if last_token.item() == tokenizer.eos_id:
            break
        generated_text += tokenizer.decode(last_token.tolist())
        # Stop on literal <|endoftext|> from SFT models
        if eos_text in generated_text:
            remaining = generated_text[yielded_len:generated_text.index(eos_text)]
            if remaining:
                yield remaining
            return
        # Hold back enough characters to detect <|endoftext|> spanning tokens
        safe = generated_text[:max(0, len(generated_text) - eos_buf_len)]
        if len(safe) > yielded_len:
            yield safe[yielded_len:]
            yielded_len = len(safe)
    # Flush remaining buffered text
    if len(generated_text) > yielded_len:
        yield generated_text[yielded_len:]


def stream_tinygpt3(model, tokenizer, prompt_ids, stats, **sampling):
    """Stream a TinyGPT3 reply as text. Puts the number of new tokens in stats["tokens"].

    All new ids are decoded at each step and only the new text is yielded. Text that ends in
    an incomplete multi-byte character ("\\ufffd") is held back until the character is complete.
    """
    idx = torch.tensor([prompt_ids], dtype=torch.long)
    new_ids, shown = [], ""
    stats["tokens"] = 0
    for tok in model.generate_stream(idx, eos_id=TINYGPT3_STOP_IDS[0], **sampling):
        tok_id = tok.item()
        stats["tokens"] += 1
        if tok_id in TINYGPT3_STOP_IDS:
            break
        new_ids.append(tok_id)
        text = tokenizer.decode(new_ids, skip_special_tokens=True)
        if text.endswith("\ufffd"):
            continue
        if len(text) > len(shown):
            yield text[len(shown):]
            shown = text
    text = tokenizer.decode(new_ids, skip_special_tokens=True).rstrip("\ufffd")
    if len(text) > len(shown):
        yield text[len(shown):]


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Model Selection")
    selected_model = st.selectbox(
        "Choose Model:",
        options=list(MODEL_CONFIGS.keys()),
        index=0,
        help="Select which TinyGPT model to use for text generation",
    )
    model_cfg = MODEL_CONFIGS[selected_model]
    is_chat = model_cfg.get("chat", False)

    st.info(model_cfg["description"])

    # Model status
    for path, _ in required_files(selected_model):
        if os.path.exists(path) and not is_valid_file(path):
            # Left over from an interrupted download (older versions wrote straight to this path).
            os.remove(path)
            st.error(f"A {selected_model} file was incomplete and has been removed. Please download it again.")
    model_ready = all(os.path.exists(p) for p, _ in required_files(selected_model))
    if model_ready:
        st.success(f"✅ {selected_model} is available")
    else:
        st.warning(f"⚠️ {selected_model} needs to be downloaded")
        if st.button(f"Download {selected_model}"):
            if ensure_model_downloaded(selected_model):
                st.rerun()

    st.divider()

    st.header("Generation Settings")
    st.text("Adjust the generation settings below:")
    presence_penalty = 0.0
    if is_chat:
        temperature = st.slider("Temperature", min_value=0.0, max_value=1.5, value=0.7, step=0.05)
        top_k = st.slider("Top K", min_value=0, max_value=100, value=20, step=1)
        top_p = st.slider("Top P", min_value=0.0, max_value=1.0, value=0.8, step=0.01)
        presence_penalty = st.slider(
            "Presence Penalty", min_value=0.0, max_value=2.0, value=1.5, step=0.1,
            help="Lowers the chance of tokens that are already in the reply. Higher values mean less repetition.",
        )
        max_new_tokens = st.slider("Max New Tokens", min_value=20, max_value=1024, value=300, step=20)
    else:
        temperature = st.slider("Temperature", min_value=0.01, max_value=1.0, value=0.6, step=0.1)
        top_k = st.slider("Top K", min_value=0, max_value=100, value=50, step=1)
        top_p = st.slider("Top P", min_value=0.0, max_value=1.0, value=0.95, step=0.01)
        max_new_tokens = st.slider("Max New Tokens", min_value=20, max_value=500, value=100, step=20)

    if is_chat:
        st.info("💬 Chat as you would with any assistant. The model sees the whole chat, so you can ask follow-up "
                "questions. Press **New chat** to start over.")
    elif selected_model == "TinyGPT2-SFT":
        st.info("💬 TinyGPT2-SFT is instruction fine-tuned. Just type your question or instruction naturally.")
    elif model_cfg.get("optional_docs"):
        st.info("💬 Chat normally, or paste documents below to ask about them. Leave the documents box empty for normal chat.")
    elif model_cfg.get("rag"):
        st.info("📄 Paste documents below, then ask a question about them. Use a low temperature for the best answers.")

    st.info("Note: Adjusting these settings can affect the creativity and coherence of the generated text.")


# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------

history_key = f"history::{selected_model}"

if is_chat:
    title_col, button_col = st.columns([6, 1], vertical_alignment="center")
    with title_col:
        st.title("TinyGPT :robot_face:")
    with button_col:
        if st.button("New chat", icon=":material/add:", use_container_width=True):
            st.session_state[history_key] = []
            st.rerun()
else:
    st.title("TinyGPT :robot_face:")
st.markdown(f"Currently using: **{selected_model}**")
st.text(model_cfg["description"])

if not model_ready:
    st.warning(f"Please download {selected_model} from the sidebar first.")
    st.stop()

try:
    with st.spinner(f"Loading {selected_model}..."):
        model, tokenizer = load_model(selected_model)
except Exception as e:
    st.error(f"Error loading {selected_model}: {e}")
    st.stop()


def render_tinygpt3_chat():
    history = st.session_state.setdefault(history_key, [])
    for msg in history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("stats"):
                st.caption(msg["stats"])

    user_input = st.chat_input(placeholder="Type your message here...")
    if not user_input:
        return

    with st.chat_message("user"):
        st.markdown(user_input)

    prompt_ids, dropped = build_chatml_prompt(tokenizer, history, user_input, max_new_tokens)
    if dropped:
        st.caption(f"The chat is longer than the {TINYGPT3_CONTEXT}-token context. "
                   f"The oldest {dropped} exchange(s) were left out of this reply.")

    with st.chat_message("assistant"):
        stats = {}
        start = time.time()
        reply = st.write_stream(stream_tinygpt3(
            model, tokenizer, prompt_ids, stats,
            max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k or None,
            top_p=top_p, presence_penalty=presence_penalty,
        ))
        elapsed = time.time() - start
        # write_stream returns a list when nothing was streamed.
        reply = reply if isinstance(reply, str) else ""
        n = stats.get("tokens", 0)
        caption = f"{n} tokens in {elapsed:.1f}s, {n / elapsed:.1f} tok/s" if elapsed > 0 else f"{n} tokens"
        st.caption(caption)

    history.append({"role": "user", "content": user_input})
    history.append({"role": "assistant", "content": reply, "stats": caption})


def render_single_turn():
    is_rag = model_cfg.get("rag", False)
    optional_docs = model_cfg.get("optional_docs", False)
    rag_docs = []
    if is_rag or optional_docs:
        docs_text = st.text_area(
            "Documents (optional, separate documents with a blank line)" if optional_docs
            else "Documents (separate documents with a blank line)",
            height=200,
            placeholder="Rust is a systems programming language designed by Graydon Hoare.\n\n"
                        "Python emphasizes code readability.",
        )
        rag_docs = [d.strip() for d in docs_text.split("\n\n") if d.strip()]

    user_input = st.chat_input(placeholder="Ask a question about the documents..." if is_rag else "Type your message here...")

    if user_input and is_rag and not rag_docs:
        st.warning("Add at least one document above first.")
        return
    if not user_input:
        return

    # The chat model uses the RAG format when documents are given, and the instruction format otherwise.
    if rag_docs:
        full_prompt = format_rag_prompt(rag_docs, user_input)
        n_prompt = len(tokenizer.encode(full_prompt, bos=False, eos=False))
        if n_prompt + max_new_tokens > 512:
            st.warning(f"Documents + question are {n_prompt} tokens. With the answer this is over the "
                       "512-token context, so shorten the documents.")
    elif model_cfg.get("sft", False):
        full_prompt = format_sft_prompt(user_input)
    else:
        full_prompt = user_input
    prompt_tokens = tokenizer.encode(full_prompt, bos=False, eos=False)
    input_tokens = torch.tensor(prompt_tokens, dtype=torch.long, device="cpu").unsqueeze(0)

    with st.chat_message("user"):
        st.write(user_input)

    with st.chat_message("ai"):
        st.markdown(f"**{selected_model} is typing...**")
        start_time = time.time()
        text = st.write_stream(generate_text(
            model, tokenizer, input_tokens,
            max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k, top_p=top_p,
        ))
        elapsed_time = time.time() - start_time
        tokens = tokenizer.encode(text, bos=False, eos=False)
        st.success(f"Finished generating **{len(tokens)}** tokens in **{elapsed_time:.2f} seconds**! "
                   f"**{len(tokens) / elapsed_time:.2f} tokens/s**")


if is_chat:
    render_tinygpt3_chat()
else:
    render_single_turn()


with st.expander("Model Information", expanded=False):
    st.subheader("TinyGPT3.5-369M")
    col_a, col_b = st.columns(2)
    with col_a:
        st.write("- **Parameters**: ~369M")
        st.write("- **Architecture**: hybrid of Gated DeltaNet (linear attention) and gated attention")
        st.write("- **Layers**: 24, in 6 groups of (3 Gated DeltaNet + 1 gated attention)")
        st.write("- **Embedding Dimension**: 1024")
        st.write("- **Attention**: 8 query heads, 2 KV heads, head size 256, partial RoPE")
        st.write("- **FFN**: SwiGLU, hidden size 1792")
    with col_b:
        st.write("- **Tokenizer**: SmolLM2, 49,152 tokens")
        st.write("- **Context**: 2048 tokens")
        st.write("- **Pretraining**: about 10B tokens of educational web text, general web, code, math, "
                 "synthetic textbooks and chat")
        st.write("- **Fine-tuning**: SFT on long multi-turn chats and instruction following, then DPO")
        st.write("- **Prompt Format**: ChatML (`<|im_start|>user ... <|im_end|>`), no system prompt")

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("TinyGPT")
        st.write("- **Parameters**: ~51M")
        st.write("- **Training Data**: Tiny Stories dataset")
        st.write("- **Architecture**: Standard GPT")
        st.write("- **Layers**: 8")
        st.write("- **Attention Heads**: 8")
        st.write("- **Embedding Dimension**: 512")

    with col2:
        st.subheader("TinyGPT2 / TinyGPT2.1")
        st.write("- **Parameters**: ~95M (same architecture)")
        st.write("- **Architecture**: GPT with RoPE, GQA, RMSNorm")
        st.write("- **Layers**: 12")
        st.write("- **Attention Heads**: 12 (4 KV groups)")
        st.write("- **Embedding Dimension**: 768")
        st.write("- **FFN Hidden Size**: 2048")

    st.divider()
    col3, col4 = st.columns(2)

    with col3:
        st.subheader("TinyGPT2")
        st.write("- **Training Data**: OpenWebText, 2.1B tokens")
        st.write("- **TinyGPT2-SFT**: instruction fine-tuned on Stanford Alpaca (52K)")
        st.write("- **Prompt Format**: `### Instruction: ... ### Response: ...`")

    with col4:
        st.subheader("TinyGPT2.1")
        st.write("- **Training Data**: FineWeb-Edu, 3B tokens")
        st.write("- **TinyGPT2.1-Chat**: general instruction tuning (smol-smoltalk + RAG + small talk)")
        st.write("- **TinyGPT2.1-RAG**: RAG SFT + DPO. Answers from documents with [n] citations")
        st.write("- **Prompt Format**: `### Documents: [1] ... ### Question: ... ### Response:`")
