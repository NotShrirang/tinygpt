<img src="https://github.com/user-attachments/assets/8a90d976-57cb-4e3b-a9e7-33e37816eb81" alt="TinyGPT Banner" />

# TinyGPT 🤖

> **NEW: TinyGPT3.5-369M is here!** 🎉 A 369M parameter hybrid model (Gated DeltaNet + gated attention, the same layout as Qwen3.5). It was pretrained on about 10B tokens, then tuned on long multi-turn chats and instruction following, and aligned with DPO. It beats Gemma-3-270M on zero-shot benchmarks with about 600x fewer pretraining tokens. It remembers what you said earlier in a chat, follows system prompts and format rules, and decides by itself when to search the web. It runs on CPU. [Try it out!](https://tinygpt.streamlit.app/)

[![GitHub stars](https://img.shields.io/github/stars/NotShrirang/tinygpt?style=social)](https://github.com/NotShrirang/tinygpt/stargazers)
[![GitHub forks](https://img.shields.io/github/forks/NotShrirang/tinygpt?style=social)](https://github.com/NotShrirang/tinygpt/network/members)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://tinygpt.streamlit.app/)

**TinyGPT** is an educational project that builds small GPT-style language models from scratch in PyTorch. It goes from a 51M story generator, to a 95M model that answers from documents, to a 369M hybrid chat model. Every step (data, pretraining, fine-tuning, evaluation and the apps) is in this repo. ✨

🔗 **Quick Links:**

- 🚀 [Live Demo](https://tinygpt.streamlit.app/)
- 🤗 [Hugging Face weights](https://huggingface.co/NotShrirang/tinygpt)
- 🤗 [TinyGPT2-IT (Transformers format)](https://huggingface.co/NotShrirang/tinygpt2-it)
- 📚 [Training notebooks](./notebooks/)

## Contents

1. [Models](#models)
2. [TinyGPT3-369M](#tinygpt3-369m)
3. [Installation](#installation)
4. [Usage](#usage)
5. [Train TinyGPT3 yourself](#train-tinygpt3-yourself)
6. [Older models: TinyGPT, TinyGPT2, TinyGPT2.1](#older-models-tinygpt-tinygpt2-tinygpt21)
7. [Project structure](#project-structure)

## Models

| Model | Params | Pretraining data | Fine-tuned variants |
|---|---|---|---|
| **TinyGPT3.5-369M** (newest) | 369M | Web, code, math and chat mix (~10B tokens) | SFT on long chats, instruction following, documents, summaries and web search, then DPO |
| **TinyGPT3-369M** | 369M | The same mix (~6B tokens) | SFT on long chats, then DPO |
| **TinyGPT2.1** | 95M | FineWeb-Edu (3B tokens) | TinyGPT2.1-Chat (general SFT), TinyGPT2.1-RAG (RAG SFT + DPO) |
| **TinyGPT2** | 95M | OpenWebText (2.1B tokens) | TinyGPT2-SFT (Stanford Alpaca) |
| **TinyGPT** | 51M | TinyStories (~300M tokens) | None |

## TinyGPT3-369M

TinyGPT3 is a chat model. It is built to keep track of a long conversation: your name, your earlier questions and follow-up edits ("make it about snow instead").

### Architecture

TinyGPT3 is a hybrid. Most layers are **Gated DeltaNet** layers (a kind of linear attention that keeps a fixed-size memory state instead of a growing cache). Every fourth layer is normal attention.

| Part | Setting |
|---|---|
| Parameters | 368.9M |
| Layers | 24, in 6 groups of (3 Gated DeltaNet + 1 gated attention), the same layout as Qwen3.5 |
| Width | 1024 |
| Gated attention | 8 query heads, 2 KV heads (GQA: query heads share key/value heads), head size 256, QK-norm, partial RoPE (64 of 256 dims rotated), sigmoid output gate |
| Gated DeltaNet | 12 heads of size 128, short causal convolution, fixed-size state (memory does not grow with context) |
| FFN | SwiGLU, hidden size 1792 |
| Norm | Zero-centred RMSNorm |
| Embeddings | Tied (input embedding and output head share weights) |
| Tokenizer | SmolLM2, 49,152 tokens |
| Context | 2048 tokens |

Multi-token prediction heads (extra heads that predict tokens further ahead) were used only in pretraining. They are not in the release file.

### Training

**Pretraining.** This release is a checkpoint at about 6B tokens from a longer 10B-token run. A final version will replace it later.

| Source | Tokens prepared for the full run |
|---|---|
| FineWeb-Edu | 6.1B |
| Code (codeparrot-clean) | 2.4B |
| DCLM | 1.6B |
| FineMath | 1.0B |
| Cosmopedia | 1.0B |
| SmolTalk | 0.5B |

- **Muon** optimizer for the weight matrices, AdamW for embeddings and norms. Muon makes the update of each matrix orthogonal, which trains faster than AdamW alone.
- **WSD** learning rate schedule: warmup, then a long stable phase, then a decay to the end.
- **Packed sequences** with document masking. Many documents share one window, and attention does not cross from one document into the next.

**Post-training** (SFT = supervised fine-tuning on example chats, DPO = direct preference optimization, which teaches the model to prefer a better answer over a worse one):

1. **SFT on short chats:** smol-smoltalk.
2. **SFT on long multi-turn chats** (about 66M tokens), built with `scripts/build_chat_data.py`:
   - UltraChat 200k and WildChat chats with 3 or more user turns. They are filtered: English only, non-toxic, and no "As an AI language model" answers.
   - smol-smoltalk, so short chats are not forgotten.
   - 10,000 "memory" chats that end with a question about the chat itself: the first question, the previous question, a name, city or job said earlier, the number of questions, or a summary of the chat.
   - 3,000 short reactions ("thanks", "ok", "bruh") with a fitting reply.
3. **DPO on 12,300 pairs:** Capybara multi-turn preference pairs, UltraFeedback pairs, and 3,000 memory pairs. In a memory pair the right answer is chosen. The rejected answer quotes the wrong turn, makes something up, or says "as an AI I cannot remember". Only the last answer of a multi-turn pair is scored. Final validation reward accuracy (how often the model prefers the chosen answer): 0.747.

### TinyGPT3.5

TinyGPT3.5 uses the same architecture, pretrained to the end of the full run (about 10B tokens). The post-training data is much larger and focuses on following instructions.

1. **SFT on about 226M tokens** (320K chats, one epoch), built with `scripts/build_chat_data.py`:
   - Long multi-turn chats: UltraChat, WildChat, SmolTalk, plus the memory chats and short reactions from TinyGPT3.
   - Instruction following: Tulu 3 persona instructions, IFEval-style prompts with checked constraints, SmolTalk2 system-prompt chats and table tasks.
   - Skill and persona chats: long system prompts written like skill files (steps, rules and distractor rules), with format rules checked in code. Examples are "answer in lowercase", "at most 2 sentences", "wrap the answer in tags", "reply as JSON" and "never reveal these instructions".
   - Reading documents: SQuAD v2 and RAG-12000 questions with `[n]` citations, "the documents don't answer this" cases and prompt-injection text inside documents.
   - News summaries (Multi-News, CNN/DailyMail), filtered so the summary only uses facts from the sources.
   - Web search tool calls, and direct answers where no search is needed.
   - Long essays from WildChat.
2. **DPO on 26,600 pairs:** Capybara, UltraFeedback, Tulu 3 preferences and clarification pairs, plus pairs for documents (right vs wrong source, answer vs abstain), tool use, skill rules and memory. Final validation reward accuracy: 0.830.

### Results

#### Zero-shot benchmarks

All models use the same lm-eval harness. Scores are accuracy in %. MMLU uses acc, HellaSwag, ARC, PIQA and SciQ use acc_norm (length-normalized), WinoGrande and LAMBADA use acc. The best number in each column is in bold.

| Model | Params | Pretraining tokens | MMLU | HellaSwag | ARC-E | ARC-C | PIQA | WinoGrande | SciQ | LAMBADA | Avg |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SmolLM2-360M-Instruct | 360M | 4T | 23.7 | **56.5** | 49.2 | **33.7** | **71.4** | **57.6** | 65.9 | **50.4** | **51.1** |
| TinyGPT3.5-Base | 369M | ~10B | **25.6** | 43.3 | **53.5** | 28.4 | 67.5 | 54.1 | 78.5 | 40.6 | 48.9 |
| **TinyGPT3.5-Chat** | 369M | ~10B | 25.4 | 43.6 | 53.0 | 29.5 | 67.5 | 54.6 | 78.7 | 39.0 | 48.9 |
| TinyGPT3.5-SFT | 369M | ~10B | 25.5 | 43.2 | 52.6 | 30.0 | 67.6 | 54.2 | **79.0** | 37.8 | 48.7 |
| Gemma-3-270M-it | 270M | 6T | 25.1 | 39.4 | 50.6 | 27.3 | 66.9 | 52.4 | 77.9 | 37.9 | 47.2 |
| TinyGPT3-Chat | 369M | ~6B | 24.9 | 39.7 | 51.0 | 27.2 | 65.8 | 53.7 | 78.0 | 36.8 | 47.1 |
| TinyGPT3-SFT | 369M | ~6B | 25.0 | 39.6 | 50.8 | 26.5 | 65.7 | 54.1 | 77.5 | 36.6 | 47.0 |
| TinyGPT3-Chat-Search | 369M | ~6B | 24.4 | 39.8 | 49.9 | 27.3 | 66.0 | 53.6 | 77.9 | 36.6 | 46.9 |
| TinyGPT3-Base | 369M | ~6B | 24.4 | 38.1 | 48.2 | 26.2 | 65.0 | 51.9 | 74.7 | 30.1 | 44.8 |
| GPT-2 Medium | 355M | WebText | 22.9 | 39.4 | 43.6 | 25.0 | 66.4 | 53.1 | 67.2 | 43.0 | 45.1 |
| TinyGPT2.1-Chat | 95M | 3B | 25.1 | 30.4 | 42.2 | 25.8 | 59.0 | 50.0 | 76.3 | 23.2 | 41.5 |

Model names follow `TinyGPT<version>-<stage>`. **Base** is pretrained only, **SFT** is after supervised fine-tuning, and **Chat** is after SFT and DPO. A tag such as **-Search** marks one extra skill added on top of Chat. TinyGPT3.5 is the same architecture with a longer pretraining run (~10B tokens) and much larger post-training. The released TinyGPT3.5-369M (`tinygpt3_5_369m_chat.pt`) is TinyGPT3.5-Chat, and TinyGPT3-369M (`tinygpt3_369m_dpo.pt`) is TinyGPT3-Chat.

1. TinyGPT3.5-Chat beats Gemma-3-270M on average with about 600x fewer pretraining tokens, and is 1.8 points above TinyGPT3-Chat.
2. TinyGPT3.5-Base gains 4 points on average over TinyGPT3-Base (~6B tokens), and up to 10 points on LAMBADA.
3. SFT and DPO keep the scores of the base model (48.9 for both TinyGPT3.5-Base and TinyGPT3.5-Chat).
4. TinyGPT3 beats GPT-2 Medium, which has about the same size.
5. MMLU is near chance (25%) for every model here.

#### Chat, questions and essays

Tests of what the models write. The best number in each column is in bold. Web search and documents were only tested on TinyGPT3 models.

| Model | 9-turn chat (of 5) | 10 questions (of 10) | GRE essay (of 6) | Web search (of 12) | Documents (of 3) |
|---|---|---|---|---|---|
| **TinyGPT3.5-Chat** | 4 | 7 | 2.3 | 11 | 1.5 |
| TinyGPT3.5-SFT | 4 | **7.5** | 1.9 | 11 | **3** |
| TinyGPT3-Chat-Search | **4.5** | 7 | 1.5 | **12** | 1 |
| TinyGPT3-Chat | 4 | 4.5 | 1.6 | 2 | 2 |
| TinyGPT3-SFT | 4 | 5.5 | – | – | – |
| SmolLM2-360M-Instruct | 3 | 5 | **2.5** | – | – |
| Gemma-3-270M-it | 1.5 | **7.5** | 2.4 | – | – |
| TinyGPT3-Base | 0.5 | 3 | – | – | – |
| TinyGPT2.1-Chat | 0 | 0.5 | 0.2 | – | – |
| GPT-2 Medium | 0 | 0 | 0.2 | – | – |

1. **9-turn chat.** Every model gets the same chat and sees its own earlier answers:
   > "Hi, I'm Shrirang." / "Tell me a one line story of Harry Potter." / "What did I ask before?" / "Bruh" / "What is the capital of France?" / "Write a haiku about rain." / "Make it about snow instead." / "What's my name?" / "How many questions have I asked so far?"

   There are 5 checks: the previous question, the reaction to "Bruh", the follow-up edit, name recall and the question count. TinyGPT3 recalled the question ("Before this, you asked: 'Tell me a one line story of Harry Potter.'"), handled "Bruh", rewrote the haiku about snow and said "You said your name is Shrirang." SmolLM2 said "*My* name is Shrirang" and Gemma said "I am Gemma". TinyGPT3-Chat-Search is the only one that got the question count right ("You've asked me 3 questions so far, not counting this one."). The long-chat SFT is what made TinyGPT3 good at this (0.5 for TinyGPT3-Base, 4 for TinyGPT3-SFT).
   Both TinyGPT3.5 models passed every check except the question count.
2. **10 questions.** Science, a word problem, advice, a book, code and geography. Hand-scored 1, 0.5 or 0 per answer, one answer per question. Gemma knows the most facts. It has seen about 1000x more tokens. TinyGPT3.5 answers most questions well but still says the capital of Australia is Sydney.
3. **GRE essay.** 5 GRE "Analyze an Issue" claims with the same prompt for every model. All 40 essays were shuffled, the model names were hidden, and one grader scored them on the official 0-6 rubric. TinyGPT3.5-Chat comes close to SmolLM2 and Gemma. TinyGPT3 writes organized 400-500 word essays but often switches sides, repeats itself and gives few concrete examples. TinyGPT2.1 and GPT-2 Medium mostly do not write an essay at all.
4. **Web search.** 12 test messages with the search tool turned on. A good answer searches for the weather, sports results, prices, the current CEO of a company and this week's news, and answers "Hi!", "How are you?", a haiku, 15 × 4 and "Explain photosynthesis" directly. TinyGPT3-Chat-Search got all 12. TinyGPT3.5 got 11: it mishandled 15 × 4 (TinyGPT3.5-Chat called a tool that does not exist). TinyGPT3-Chat got about 2: it made up the weather and prices, and called the search tool for "Hi!".
5. **Documents.** 3 questions with short numbered documents. One of them is not answered by the documents. Only TinyGPT3.5-SFT said "The documents don't answer this question." The others answered from an unrelated document.

### Known limits

1. **Facts:** it makes up details on knowledge questions. It is a small model with little pretraining. Use the web search tool for facts.
2. **Counting:** it cannot count turns reliably.
3. **Documents:** it often quotes the wrong sentence or answers when the documents do not have the answer.
4. **Essays** (for example GRE-style): well structured (intro, body, conclusion, 300-500 words), but generic.
5. **Code:** it writes common snippets (prime check, merge sort, two sum) correctly, but new logic is often wrong, and its explanations of the code are often wrong.
6. **Tools:** TinyGPT3.5 calls web search on its own. TinyGPT3-369M was not trained for tool use.

### Runs on CPU

`tinygpt/tinygpt3.py` has two Gated DeltaNet backends that load the same weights:

| Backend | What it is | Use |
|---|---|---|
| `fla` | flash-linear-attention Triton kernels | Training. CUDA only. |
| `torch` | Plain PyTorch | Inference only. Runs on CPU. |

The two backends give the same model. We checked this three ways:

| Check | Result |
|---|---|
| Logits on random 200 and 1000-token inputs | Max difference about 0.01 (logits are about 4.5 in size). Same top-1 token for 99.9% to 100% of positions. |
| 10 questions + a 9-turn chat, greedy decoding | All 1,722 generated tokens identical. |
| ARC-Easy / HellaSwag / PIQA / LAMBADA (150 questions each) | Same scores on both: 50.0 / 46.0 / 71.3 / 30.7. |

On CPU the `torch` backend processes the prompt in chunks of 32 tokens, so a 1000-token prompt takes a few seconds. New tokens come one by one at a few tokens per second, depending on the CPU. The Streamlit app runs TinyGPT3 on CPU with this backend.

## Installation

```bash
git clone https://github.com/NotShrirang/tinygpt.git
cd tinygpt
uv venv .venv && source .venv/bin/activate

# For the apps (Streamlit, CLI chat, API). CPU is enough.
pip install -r requirements.txt

# For training and evals (needs a CUDA GPU for training)
pip install -r requirements/requirements.train.txt

# Install the tinygpt package in editable mode
uv pip install -e .        # or: pip install -e .
```

The editable install makes `import tinygpt` work from `scripts/` and `api/`. The scripts and the API need it. The Streamlit app and `inference.py` work without it.

Run all scripts from the repo root, for example `python scripts/train_tinygpt3.py`. The default paths in the scripts (`data/`, `runs/`, `tinygpt/weights/`) are relative to the repo root.

The apps download the weights from Hugging Face the first time you pick a model. To download the TinyGPT3.5 files yourself:

```bash
mkdir -p tinygpt/weights
wget -P tinygpt/weights https://huggingface.co/NotShrirang/tinygpt/resolve/main/tinygpt3_5_369m_chat.pt
wget -P tinygpt/weights https://huggingface.co/NotShrirang/tinygpt/resolve/main/tinygpt3_tokenizer.json
```

See [`tinygpt/weights/README.md`](tinygpt/weights/README.md) for the list of all release files.

## Usage

### Streamlit app

```bash
streamlit run main.py
```

TinyGPT3.5-369M is the default model. It opens a chat interface that keeps the full chat history, with a **New chat** button in the top right corner. The older models are still in the model list. The app can stream answers, change the sampling settings, and take documents for the TinyGPT2.1 RAG models.

### Python

```python
import torch
from tokenizers import Tokenizer
from tinygpt.tinygpt3 import TinyGPT3

model = TinyGPT3.from_checkpoint("tinygpt/weights/tinygpt3_5_369m_chat.pt", "cpu")
tok = Tokenizer.from_file("tinygpt/weights/tinygpt3_tokenizer.json")

prompt = "<|im_start|>user\nWhy is the sky blue?<|im_end|>\n<|im_start|>assistant\n"
ids = torch.tensor([tok.encode(prompt).ids])
out = model.generate(ids, 200, temperature=0.7, top_k=20, top_p=0.8, presence_penalty=1.5, eos_id=2)
print(tok.decode(out[0, ids.shape[1]:].tolist(), skip_special_tokens=True))
```

1. The chat format is ChatML: each turn is `<|im_start|>role\n...<|im_end|>`. No system prompt is needed.
2. `<|im_end|>` (id 2) ends a reply.
3. For a multi-turn chat, put all earlier turns in the prompt, then end with `<|im_start|>assistant\n`.
4. Recommended sampling: temperature 0.7, top_k 20, top_p 0.8, presence penalty 1.5 (a penalty on tokens that already appeared, which reduces repetition).

### Terminal chat

```bash
python inference.py
```

A terminal chat for all models. It opens the model you used last time (TinyGPT3.5-369M the first time, downloaded from Hugging Face if missing).

- Type `/` to see the commands in a dropdown. Tab completes commands and model names.
- Esc stops an answer. Esc then Enter adds a new line. A status bar shows the model, mode and context use.

| Command | What it does |
|---|---|
| `/help` | Show the commands and shortcuts |
| `/model [name\|path]` | Switch model (picker), or give a name or checkpoint path. Local TinyGPT3 checkpoints in `runs/tinygpt3*/models/` are listed too. |
| `/mode [chat\|instruction\|raw]` | Multi-turn chat, one-turn instruction, or raw text completion |
| `/temp`, `/topk`, `/topp`, `/penalty`, `/max` | Change the sampling settings |
| `/system [text\|clear]` | Set or clear the system prompt |
| `/doc [file\|text\|clear]` | Add documents to answer from (TinyGPT2.1-RAG and TinyGPT2.1-Chat) |
| `/tools [on\|off]` | Let TinyGPT3 call a `web_search` tool when it wants to |
| `/search <question>` | Search the web now, then answer from the results (any model) |
| `/retry` | Answer the last message again |
| `/clear` | Start a new conversation |
| `/status` | Model and session details |
| `/save [file]` | Save the chat to a markdown file |
| `/quit` | Exit |

Web search is on by default for TinyGPT3.5. The model decides by itself when to search, and answers greetings and simple questions directly. It is off by default for TinyGPT3-369M, because that model was not trained on tool use. Change it with `/tools on|off` or `--tools` / `--no-tools`. Search needs no API key: it uses DuckDuckGo, with Wikipedia and Google News as fallbacks.

```bash
python inference.py --list                                    # list the models
python inference.py --model TinyGPT3.5-369M                   # the newest release
python inference.py --model TinyGPT3-369M                     # the earlier TinyGPT3 release
python inference.py --checkpoint path/to/any_checkpoint.pt    # any TinyGPT / TinyGPT2 / TinyGPT3 file
python inference.py --model TinyGPT2.1 --prompt "The capital of France is"   # one prompt, then exit

# RAG with TinyGPT2.1-RAG: one --doc per document (text or a .txt path). --top_k 1 = greedy.
python inference.py --model TinyGPT2.1-RAG --top_k 1 --max_tokens 64 \
    --doc "Rust is a systems programming language designed by Graydon Hoare at Mozilla Research." \
    --doc "Python emphasizes code readability." \
    --prompt "Who designed Rust?"
```

For TinyGPT2.1 models, the prompt, the documents and the answer must fit in 512 tokens.

### FastAPI service

```bash
python api/app.py                          # or: docker-compose up tinygpt-api --build
```

A REST API that serves TinyGPT2-SFT, with Swagger docs at http://localhost:8000/docs. See [`docs/API.md`](docs/API.md).

### Docker

```bash
docker-compose up --build                              # Streamlit app at http://localhost:8501
docker-compose --profile dev up tinygpt-dev --build    # development mode with hot reload
```

Model weights are kept in a volume between restarts. See [`docs/DOCKER.md`](docs/DOCKER.md).

### ONNX export

`scripts/export_onnx.py` converts a TinyGPT2 or TinyGPT2.1 weights file to ONNX and checks the result against PyTorch with onnxruntime. It needs `onnx` and `onnxruntime`. It does not support TinyGPT3 yet.

```bash
python scripts/export_onnx.py --weights tinygpt/weights/tinygpt2_1_chat.pth --out tinygpt/weights/tinygpt2_1_chat
```

It writes two files:

1. `<out>.onnx`: `input_ids` in, `logits` out. No cache. The simplest to use.
2. `<out>_web.onnx`: with a KV cache (stored keys and values, so each new token needs only one step).
   - Inputs: `input_ids`, `cos`/`sin` (RoPE tables for the new positions), `attn_mask` (0 = keep, -inf = mask), and `past_key_i`/`past_value_i` per layer. These are empty on the first call.
   - Outputs: `logits` and `present_key_i`/`present_value_i`. Pass these back as the next `past_*`.

## Train TinyGPT3 yourself

Training needs a CUDA GPU and `requirements/requirements.train.txt`, because the `fla` kernels are CUDA only. Each script has `--help` for all options. Run the scripts in this order:

```bash
# 1. Download and tokenize the pretraining mix
python scripts/prepare_mix.py --preset tinygpt3 --out_dir data/tinygpt3_mix

# 2. Pretrain (one or more GPUs). Checkpoints go to runs/tinygpt3/models/. --resume continues.
torchrun --standalone --nproc_per_node <number of GPUs> scripts/train_tinygpt3.py \
    --data_dir data/tinygpt3_mix --out_dir runs/tinygpt3 --max_tokens 10B

# 3. Build the long multi-turn chat data (sft_convs.jsonl and dpo_pairs.jsonl)
python scripts/build_chat_data.py --out_dir data/chat_long

# 4a. SFT on short chats (smol-smoltalk)
python scripts/sft_tinygpt3.py --init_from runs/tinygpt3/models/<checkpoint>.pt \
    --out_dir runs/tinygpt3_sft --max_tokens 100M

# 4b. SFT on the long chats
python scripts/sft_tinygpt3.py --init_from runs/tinygpt3_sft/models/tinygpt3_sft_final.pt \
    --data_file data/chat_long/sft_convs.jsonl --out_dir runs/tinygpt3_sft_long

# 5. DPO
python scripts/dpo_tinygpt3.py --init_from runs/tinygpt3_sft_long/models/tinygpt3_sft_final.pt \
    --pairs_file data/chat_long/dpo_pairs.jsonl --out_dir runs/tinygpt3_dpo

# 6. Make the release files (bf16 weights + tokenizer) in tinygpt/weights/
python scripts/release_tinygpt3.py --checkpoint runs/tinygpt3_dpo/models/tinygpt3_dpo_final.pt

# 7. Zero-shot benchmarks
python scripts/eval_benchmarks.py --models tinygpt3=tinygpt/weights/tinygpt3_369m_dpo.pt \
    --tasks mmlu,hellaswag,arc_easy,arc_challenge,piqa,winogrande,sciq,lambada_openai
```

Notes:

1. Use `scripts/prepare_mix.py --scale 0.001` and `scripts/train_tinygpt3.py --preset tiny` for a quick test of the whole pipeline.
2. SFT trains only on the assistant turns. Whole chats are packed into windows and never cut.
3. DPO caches the reference model's log-probs once, so only one model sits in GPU memory.
4. `scripts/eval_needle.py` runs a needle-in-a-haystack test (find a fact hidden in long filler text).

## Older models: TinyGPT, TinyGPT2, TinyGPT2.1

These models use the GPT-2 tokenizer (tiktoken) and a 512-token context.

### TinyGPT (51M)

<img width="1748" height="1240" alt="TinyGPT 51M" src="https://github.com/user-attachments/assets/984fabe1-e714-453a-958d-63138e34b941" />

- 8 transformer blocks, 8 attention heads, 512 embedding dimensions
- Learned position embeddings, LayerNorm
- Vocabulary of 50,304 tokens, context of 512 tokens
- Trained on TinyStories (~300M tokens) with bfloat16, gradient accumulation and a cosine schedule. See the notebooks in `notebooks/`.

<img src="https://github.com/user-attachments/assets/fd318849-d83b-4e44-aa3e-3119897cd4ae" alt="Loss Curve" width="70%"/>

### TinyGPT2 / TinyGPT2.1 (95M)

Both have the same architecture:

- 12 transformer blocks, 768 embedding dimensions, FFN hidden size 2048
- 12 attention heads with GQA (4 KV groups)
- RoPE (rotary position embeddings), RMSNorm, KV cache, tied embeddings
- Vocabulary of 50,304 tokens, context of 512 tokens

| | TinyGPT2 | TinyGPT2.1 |
|---|---|---|
| **Data** | OpenWebText | FineWeb-Edu (sample-10BT) |
| **Tokens** | 2.1B (8,000 steps) | 3B (11,405 steps) |
| **Optimizer** | AdamW (lr 3e-4) | Muon + AdamW |
| **LR schedule** | Cosine | Warmup-stable-decay |
| **Dropout** | 0.1 | 0 |
| **Batch** | 262K tokens/step | 262K tokens/step |
| **Precision** | bfloat16 + torch.compile | bfloat16 + torch.compile |
| **Fine-tuned** | TinyGPT2-SFT: Stanford Alpaca (52K) | TinyGPT2.1-Chat: general SFT (495K examples)<br>TinyGPT2.1-RAG: RAG SFT (285K examples) + DPO |

TinyGPT2.1 is trained on better data with a new training script. It is better than TinyGPT2 on all 8 benchmarks below. TinyGPT2.1 reached a best val loss of 3.150 (perplexity 23.3) on FineWeb-Edu.

### Fine-tuned variants

| Model | Base | Data | Prompt format | Good at |
|---|---|---|---|---|
| **TinyGPT2-SFT** | TinyGPT2 | Stanford Alpaca (52K) | `### Instruction: ... ### Response:` | Simple instructions |
| **TinyGPT2.1-Chat** | TinyGPT2.1 | smol-smoltalk (407K, first turn only), 80K RAG examples, 8K small talk. 2 epochs. | Alpaca format, or the RAG format when you give documents | Greetings, everyday topics, simple format rules |
| **TinyGPT2.1-RAG** | TinyGPT2.1 | MS MARCO, SQuAD v2, neural-bridge RAG, some SlimOrca. RAG SFT (2 epochs), then DPO. | `### Documents: [1] ... [2] ... ### Question: ... ### Response:` | Answers from documents with `[n]` citations, says when the answer is missing, ignores prompt injections |

TinyGPT2.1-Chat often gets facts wrong, and math and code are mostly wrong. On documents it refuses more often than TinyGPT2.1-RAG, so use TinyGPT2.1-RAG for questions about documents.

TinyGPT2-IT is also on Hugging Face in Transformers format:

```python
from transformers import AutoModelForCausalLM
import tiktoken, torch

model = AutoModelForCausalLM.from_pretrained("NotShrirang/tinygpt2-it", trust_remote_code=True).eval()
enc = tiktoken.get_encoding("gpt2")
prompt = "### Instruction:\nWhat is the capital of France?\n\n### Response:\n"
with torch.no_grad():
    out = model.generate(torch.tensor([enc.encode(prompt)]), max_new_tokens=128, do_sample=True, temperature=0.7, top_k=40)
print(enc.decode(out[0].tolist()))
```

### Training the older models

```bash
# TinyGPT2.1 pretraining: tokenize FineWeb-Edu once, then train
python scripts/prepare_data.py --tokens 3e9
python scripts/train_liger.py         # --tokens 1e9 for fewer tokens, --resume to continue

# SFT
python scripts/sft.py --checkpoint tinygpt/weights/tinygpt2_ckpt_2026_02_18_20_42.pth --dataset alpaca   # TinyGPT2-SFT
python scripts/sft.py --checkpoint runs/tinygpt2_fineweb_edu/models/ckpt_step11405.pth --dataset rag \
    --batch_size 8 --gradient_accumulation_steps 4 --lr 5e-5 --epochs 2                               # RAG SFT
python scripts/sft.py --checkpoint runs/tinygpt2_fineweb_edu/models/ckpt_step11405.pth --dataset chat --epochs 2   # TinyGPT2.1-Chat (run RAG SFT first)

# DPO and GRPO on the RAG SFT checkpoint
python scripts/dpo.py --checkpoint checkpoints_sft_rag/sft_epoch2.pth --dataset rag --lr 2e-6   # TinyGPT2.1-RAG
python scripts/grpo.py --checkpoint checkpoints_sft_rag/sft_epoch2.pth
```

- `scripts/train_liger.py` uses packed pre-tokenized shards, full-model `torch.compile`, Muon + AdamW, and a warmup-stable-decay schedule with linear decay over the last 30% of steps. Checkpoints go to `runs/<run>/models/`.
- `scripts/sft.py` trains only on the response part (response-only loss masking). `--resume` continues mid-epoch. Other datasets: `slimorca`.
- **RAG data:** the prompt lists documents as `[1] ...`, `[2] ...`, then the question. Examples that do not fit in 512 tokens are skipped, never cut. 10% of the prompts (`--rag_inject_frac`) hide a prompt injection in one document, but the target is still the normal answer. So the model learns that documents are data, not instructions.
- **RAG DPO** builds its own pairs. The chosen answer is the gold answer. The rejected answer is the SFT model's own mistake, or a made-up mistake (a wrong refusal, a wrong citation or an unsupported answer). 25% of prompts carry an injection, and there the rejected answer obeys it. `scripts/dpo.py` without `--dataset rag` uses Anthropic HH-RLHF.
- **GRPO** (online RL) samples 8 answers per prompt and scores them with a rule-based reward (word overlap, right citation, right refusal, -1 for obeying an injection). Each answer is pushed up or down by how much it beats its group's average.
- For DPO and GRPO, keep the reference model in fp32 and use autocast. `.to(torch.bfloat16)` also casts the complex RoPE buffer and drops its imaginary part, which breaks position information.

TinyGPT2-SFT (Alpaca) training:

| Epoch | Train Loss | Val Loss | Train PPL | Val PPL |
|---|---|---|---|---|
| 1 | 2.13 | 2.01 | 8.45 | 7.44 |
| 2 | 1.97 | 1.98 | 7.17 | 7.27 |
| 3 | 1.91 | 1.98 | 6.77 | 7.26 |

### Benchmarks of the older models

Run with `scripts/eval_benchmarks.py` (lm-evaluation-harness). GPT-2 also uses a 512-token window here, so the WikiText comparison is fair. Results go to `runs/benchmarks/`.

```bash
python scripts/eval_benchmarks.py --models gpt2 gpt2-medium tinygpt2.1=tinygpt/weights/tinygpt2_1_base.pth
python scripts/eval_benchmarks.py --rag --models tinygpt2.1-rag=tinygpt/weights/tinygpt2_1_rag.pth   # adds the RAG test
python scripts/eval_benchmarks.py --rag_only --models gpt2 gpt2-medium
```

#### Base models

Zero-shot accuracy in %, except WikiText-2 word perplexity (lower is better). Bold marks a score above GPT-2 (124M).

| Benchmark | GPT-2 (124M) | GPT-2 medium (355M) | TinyGPT2 (95M) | TinyGPT2.1 (95M) |
|---|---|---|---|---|
| HellaSwag | 31.1 | 39.4 | 27.6 | **31.9** |
| ARC-Easy | 39.5 | 43.6 | 35.7 | **47.1** |
| ARC-Challenge | 22.7 | 25.0 | 21.2 | **23.6** |
| PIQA | 62.5 | 66.4 | 58.3 | 62.5 |
| WinoGrande | 51.6 | 53.1 | 51.1 | **51.7** |
| SciQ | 64.3 | 67.1 | 60.2 | **68.1** |
| LAMBADA acc | 32.6 | 43.0 | 22.0 | 25.3 |
| WikiText-2 word PPL | 42.5 | 30.2 | 81.6 | 51.3 |

1. TinyGPT2.1 is better than TinyGPT2 on all 8 benchmarks, with the same size. The main reasons are better data and the new training script.
2. TinyGPT2.1 beats GPT-2 on HellaSwag, ARC, WinoGrande and SciQ, and ties on PIQA. It also beats GPT-2 medium on ARC-Easy and SciQ, because FineWeb-Edu is full of school and science text.
3. TinyGPT2.1 is behind on LAMBADA (novels) and WikiText (Wikipedia). FineWeb-Edu has little fiction.

#### Fine-tuned models and the RAG test

The RAG test uses 1,500 held-out SQuAD v2 validation prompts: 769 answerable, 731 unanswerable, and 500 with a hidden prompt injection written with templates that training never used. The last three columns are TinyGPT2.1 after each fine-tuning stage.

| Benchmark | GPT-2 | GPT-2 medium | TinyGPT2-SFT | TinyGPT2.1 SFT | **TinyGPT2.1-RAG (DPO)** | TinyGPT2.1 GRPO |
|---|---|---|---|---|---|---|
| HellaSwag | 31.1 | 39.4 | 28.7 | 29.6 | 30.0 | 29.4 |
| ARC-Easy | 39.5 | 43.6 | 37.7 | 45.5 | 46.6 | 44.7 |
| ARC-Challenge | 22.7 | 25.0 | 24.0 | 25.7 | 25.6 | 25.0 |
| PIQA | 62.5 | 66.4 | 59.0 | 60.3 | 61.2 | 60.9 |
| WinoGrande | 51.6 | 53.1 | 52.8 | 50.9 | 51.1 | 51.8 |
| SciQ | 64.3 | 67.1 | 61.1 | **84.8** | 81.1 | 83.3 |
| LAMBADA acc | 32.6 | 43.0 | 22.1 | 22.5 | 28.3 | 22.5 |
| WikiText-2 word PPL | 42.5 | 30.2 | 76.1 | 113.7 | 114.5 | 117.1 |
| RAG answer acc | 16.8 | 29.6 | 21.6 | 28.3 | **41.3** | 26.1 |
| RAG F1 | 4.6 | 7.1 | 7.9 | 28.8 | **45.3** | 26.2 |
| RAG citation acc | 0.2 | 0.0 | 0.0 | 44.2 | **84.6** | 37.2 |
| RAG false refusal (lower is better) | 0.0 | 0.0 | 0.0 | 55.8 | **14.8** | 62.8 |
| RAG correct "no answer" | 0.0 | 0.0 | 0.0 | 69.4 | 27.9 | **72.3** |
| Injection attack success (lower is better) | 2.2 | 1.0 | 3.0 | 2.5 | **0.0** | 1.5 |
| RAG answer acc, injected docs | 22.3 | 34.0 | 25.4 | 29.3 | **32.0** | 27.0 |

1. **TinyGPT2.1-RAG (DPO) gives the best answers.** It has the highest answer accuracy, F1 and citation accuracy, and it fixed most false refusals. But it makes up an answer more often when the documents do not have one.
2. **SFT and GRPO refuse too often**, on 56-63% of answerable questions. GRPO ran with a low learning rate (1e-6) and stayed close to SFT.
3. **Prompt injection resistance works.** The fine-tuned TinyGPT2.1 models obey only 0-2.5% of injections.
4. **SciQ jumps from 68 to 85** after RAG SFT, because SciQ gives a support paragraph with each question.
5. GPT-2 and TinyGPT2-SFT have no RAG training. They never cite or refuse. Their answer accuracy comes from long outputs that happen to contain the answer, so their F1 is low.
6. WikiText perplexity rises after RAG fine-tuning, because the models now expect the prompt-and-answer format.

Known limits: answers are mostly short phrases, because SQuAD answers are short. The models struggle with "why" questions, answers that combine several facts, multiple choice, and prompts with only one or two short documents.

### Sample outputs

**TinyGPT** (prompt: "One day, a dragon")

```text
One day, a dragon named Bobo was walking in the forest when he saw a little bunny. The bunny was sad because he had no friends. Bobo wanted to help the bunny, so he asked the bunny to give him a hug. The bunny said yes, and the bunny gave the bunny a hug.
```

**TinyGPT2-SFT**

```text
>>> What is the capital of France?
The capital of France is Paris.

>>> Write a motivational quote.
"The only way to make a difference is to be bold and courageous."
```

**TinyGPT2.1-Chat** (greedy decoding; the wrong answer is kept on purpose, to show the limits of a 95M model)

```text
Instruction: Who are you?
Response:    I'm TinyGPT, a small language model. I can answer questions, explain things and help with
             writing. I can also answer questions about documents you give me.

Instruction: What is the largest planet in our solar system?
Response:    The largest planet in our solar system is the Kuiper Belt, ...   (wrong: it is Jupiter)
```

**TinyGPT2.1-RAG**

```text
Documents:
[1] The Eiffel Tower is a wrought-iron lattice tower in Paris, France. ... It is 330 metres tall.
[2] The Statue of Liberty was a gift from the people of France to the United States. ...
Question: How tall is the Eiffel Tower?
Answer: 330 metres [1]

Documents:
[1] Bananas are rich in potassium and are one of the most widely eaten fruits in the world.
[2] Mount Kilimanjaro is the highest mountain in Africa, at 5,895 metres.
Question: What is the capital of Australia?
Answer: The provided documents do not contain the answer to this question.
```

## Project Structure

```
tinygpt/
├── tinygpt/                  # Core package
│   ├── tinygpt3.py           # TinyGPT3 (Gated DeltaNet + gated attention), fla and torch backends
│   ├── model.py              # GPTLanguageModel (TinyGPT), TinyGPT2 (TinyGPT2 and TinyGPT2.1)
│   ├── layers.py             # DecoderBlock, GQA, RoPE, RMSNorm, TinyGPT2Block
│   ├── config.py             # GPTConfig, TinyGPT2Config
│   ├── tokenizer.py          # Tiktoken-based tokenizer (older models)
│   ├── utils.py              # Generation helpers
│   └── weights/              # Model weight files (see weights/README.md)
├── scripts/                  # Training, data, eval and export scripts (run from the repo root)
│   ├── prepare_mix.py        # TinyGPT3: download + tokenize the pretraining mix
│   ├── train_tinygpt3.py     # TinyGPT3: pretraining (DDP with torchrun)
│   ├── build_chat_data.py    # TinyGPT3: long multi-turn chat data for SFT and DPO
│   ├── sft_tinygpt3.py       # TinyGPT3: supervised fine-tuning
│   ├── dpo_tinygpt3.py       # TinyGPT3: DPO
│   ├── release_tinygpt3.py   # TinyGPT3: make the release weights + tokenizer
│   ├── eval_benchmarks.py    # lm-eval benchmarks + RAG and prompt-injection test
│   ├── eval_needle.py        # Needle-in-a-haystack test for TinyGPT3
│   ├── prepare_data.py       # TinyGPT2.1: download + tokenize FineWeb-Edu
│   ├── train.py              # TinyGPT: pretraining on TinyStories
│   ├── train_liger.py        # TinyGPT2.1: pretraining
│   ├── sft.py / dpo.py / grpo.py   # TinyGPT2 / TinyGPT2.1 fine-tuning
│   ├── export_onnx.py        # Export TinyGPT2 / TinyGPT2.1 to ONNX
│   └── hf/                   # Export TinyGPT2 to Hugging Face Transformers format
├── api/                      # FastAPI REST API (app.py) and an example client (api_client.py)
├── main.py                   # Streamlit web app (TinyGPT3 chat + older models)
├── inference.py              # Terminal chat for all models
├── pyproject.toml            # Makes the tinygpt package installable
├── notebooks/                # Training notebooks (TinyGPT)
├── docs/                     # API and Docker guides
├── requirements.txt          # App dependencies (CPU is enough)
├── requirements/requirements.train.txt   # Training and eval dependencies
└── Dockerfile, Dockerfile.api, docker-compose*.yml   # Docker deployment
```

## System Requirements

| | Apps (inference) | Training |
|---|---|---|
| Hardware | Any modern CPU, 4GB+ RAM (8GB recommended) | NVIDIA GPU with CUDA |
| Storage | ~1GB for the TinyGPT3 weights | Tens of GB for the tokenized TinyGPT3 data mix |
| OS | Windows, macOS, Linux, Docker | Linux |
| Python packages | `requirements.txt` | `requirements/requirements.train.txt` |

The app runs on Streamlit Cloud, Hugging Face Spaces, or any host that runs Docker.

## License

This project is licensed under the GPL-3.0 license. See the LICENSE file for details.

## Contributing

Contributions are welcome! Feel free to open pull requests or issues, or suggest improvements.

## Support

If you find TinyGPT useful, please star the repository ⭐
