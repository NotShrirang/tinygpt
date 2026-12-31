# Weights Folder

This folder holds the model weights. The Streamlit app (`main.py`) and the terminal chat (`inference.py`) download a file here from [Hugging Face](https://huggingface.co/NotShrirang/tinygpt) the first time you pick its model.

## Release files

| File | Model | Notes |
|---|---|---|
| `tinygpt3_369m_dpo.pt` | TinyGPT3-369M (DPO) | bf16 weights, 738 MB. Newest model. |
| `tinygpt3_tokenizer.json` | TinyGPT3 tokenizer | SmolLM2 tokenizer (49,152 tokens). Needed with the file above. |
| `tinygpt2_1_chat.pth` | TinyGPT2.1-Chat | General chat, optional documents |
| `tinygpt2_1_rag.pth` | TinyGPT2.1-RAG | Answers from documents with citations |
| `tinygpt2_1_base.pth` | TinyGPT2.1 | Base model (FineWeb-Edu) |
| `tinygpt2_ckpt_2026_02_21_8_15_it.pth` | TinyGPT2-SFT | Alpaca instruction tuning |
| `tinygpt2_ckpt_2026_02_18_20_42.pth` | TinyGPT2 | Base model (OpenWebText) |
| `final_model_tiny_stories_tiktoken_best22042025_1_weights.pt` | TinyGPT | TinyStories |

The older models use the GPT-2 tokenizer from tiktoken, so they need no tokenizer file.

To download the TinyGPT3 files by hand:

```bash
wget -P tinygpt/weights https://huggingface.co/NotShrirang/tinygpt/resolve/main/tinygpt3_369m_dpo.pt
wget -P tinygpt/weights https://huggingface.co/NotShrirang/tinygpt/resolve/main/tinygpt3_tokenizer.json
```

## Loading

```python
from tokenizers import Tokenizer
from tinygpt.tinygpt3 import TinyGPT3
from tinygpt import TinyGPT2

# TinyGPT3 (runs on CPU)
model = TinyGPT3.from_checkpoint("tinygpt/weights/tinygpt3_369m_dpo.pt", "cpu")
tok = Tokenizer.from_file("tinygpt/weights/tinygpt3_tokenizer.json")

# TinyGPT2 / TinyGPT2.1
model = TinyGPT2.from_pretrained("tinygpt/weights/tinygpt2_1_chat.pth", device="cpu")
```

See the [main README](../../README.md) for the chat format and the recommended sampling settings.
