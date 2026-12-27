# tinygpt/__init__.py
"""TinyGPT: Educational and production-ready GPT implementation.

Models:
    GPTLanguageModel  TinyGPT (~51M), trained on TinyStories
    TinyGPT2          TinyGPT2 and TinyGPT2.1 (~95M). Same architecture, different training data.
"""

__version__ = "1.0.0"

from .model import GPTLanguageModel, TinyGPT2
from .config import GPTConfig, TinyGPT2Config
from .tokenizer import Tokenizer
from .utils import generate

__all__ = [
    "GPTLanguageModel",
    "TinyGPT2",
    "GPTConfig",
    "TinyGPT2Config",
    "Tokenizer",
    "generate"
]
