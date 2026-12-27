import torch
import torch.nn as nn
import torch.nn.functional as F
import os

# Check if it is linux
if os.name == 'posix' and torch.cuda.is_available():
    from liger_kernel.transformers import LigerSwiGLUMLP, liger_rotary_pos_emb, LigerFusedLinearCrossEntropyLoss
else:
    LigerFusedLinearCrossEntropyLoss = None

from tinygpt.config import GPTConfig, TinyGPT2Config
from tinygpt.layers import DecoderBlock, TinyGPT2Block, get_rms_norm, precompute_freqs_cis
from tinygpt.utils import remove_orig_mod_prefix


class GPTLanguageModel(nn.Module):
    """
    A simple GPT language model with a stack of transformer blocks.
    """
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.vocab_size = config.vocab_size
        self.block_size = config.block_size
        self.n_embd = config.n_embd
        self.n_layer = config.n_layer
        self.n_head = config.n_head
        self.dropout = config.dropout

        self.token_embedding_table = nn.Embedding(self.vocab_size, self.n_embd)
        self.position_embedding_table = nn.Embedding(self.block_size, self.n_embd)

        self.blocks = nn.ModuleList([DecoderBlock(config) for _ in range(self.n_layer)])
        
        self.ln_f = nn.LayerNorm(self.n_embd)
        self.lm_head = nn.Linear(self.n_embd, self.vocab_size, bias=False)

        self.apply(self._init_weights)

        self.token_embedding_table.weight = self.lm_head.weight

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets=None):
        B, T = idx.shape

        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))
        x = tok_emb + pos_emb

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)
            
        return logits, loss
    
    @classmethod
    def from_pretrained(self, pretrained_model_path: str, device: str = "cpu") -> "GPTLanguageModel":
        """
        Load a pretrained model from the specified path.
        """
        model = self(GPTConfig())
        state_dict = torch.load(pretrained_model_path, map_location=device)
        model.load_state_dict(state_dict)
        model.eval()
        model.to(device)
        return model

    def generate(self, idx: torch.Tensor, max_new_tokens: int):
        """
        Given a sequence of indices 'idx', generate 'max_new_tokens' new tokens.
        """
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


class TinyGPT2(nn.Module):
    def __init__(self, config: TinyGPT2Config, pad_id: int = 50257):
        super().__init__()
        self.config = config
        self.block_size = config.block_size
        self.gradient_checkpointing = False
        self.use_fused_loss = LigerFusedLinearCrossEntropyLoss is not None

        if self.use_fused_loss:
            self.loss_fn = LigerFusedLinearCrossEntropyLoss(ignore_index=pad_id)
        else:
            self.loss_fn = nn.CrossEntropyLoss(ignore_index=pad_id)
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)

        self.blocks = nn.ModuleList([TinyGPT2Block(config) for _ in range(config.n_layer)])
        self.ln_f = get_rms_norm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        self.token_embedding.weight = self.lm_head.weight  # Weight tying

        # Precompute RoPE frequencies (*2 for extrapolation safety)
        self.register_buffer('freqs_cis', precompute_freqs_cis(config.n_embd // config.n_head, config.block_size * 2))

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, kv_caches=None, start_pos=None):
        B, T = idx.shape

        x = self.token_embedding(idx)

        if kv_caches is not None and start_pos is not None:
            freqs_cis = self.freqs_cis[start_pos:start_pos + T]
        else:
            freqs_cis = self.freqs_cis[:T]

        is_causal = True

        new_kv_caches = []

        for i, block in enumerate(self.blocks):
            kv_cache = kv_caches[i] if kv_caches else None
            if self.gradient_checkpointing and self.training and kv_cache is None:
                x, new_cache = torch.utils.checkpoint.checkpoint(
                    block, x, freqs_cis, is_causal, kv_cache, use_reentrant=False
                )
            else:
                x, new_cache = block(x, freqs_cis, is_causal=is_causal, kv_cache=kv_cache)
            new_kv_caches.append(new_cache)

        x = self.ln_f(x)

        loss = None
        if targets is not None and self.use_fused_loss and self.training:
            # Fused linear + cross-entropy: skip materializing the full logits tensor
            loss = self.loss_fn(self.lm_head.weight, x.view(-1, self.config.n_embd), targets.view(-1))
            logits = None  # Not needed during training
        else:
            logits = self.lm_head(x)
            if targets is not None:
                logits_flat = logits.view(-1, self.config.vocab_size)
                targets_flat = targets.view(-1)
                loss = self.loss_fn(logits_flat, targets_flat)

        return logits, loss, new_kv_caches

    @torch.inference_mode()
    @torch.compiler.disable
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, tokenizer=None, stream=False, eos_token_id=None):
        self.eval()
        B, T = idx.shape
        eos_text = "<|endoftext|>"
        # Buffer recent tokens to detect literal <|endoftext|> and avoid printing it
        stream_buffer = []
        eos_text_len = len(eos_text)

        def _flush_buffer(force=False):
            """Flush buffered tokens, holding back enough to detect EOS text."""
            if not stream or not tokenizer:
                return
            if force:
                text = tokenizer.decode(stream_buffer)
                if eos_text in text:
                    text = text[:text.index(eos_text)]
                print(text, end="", flush=True)
                stream_buffer.clear()
            elif len(stream_buffer) > eos_text_len:
                # Decode all buffered tokens, print all but the last eos_text_len chars
                text = tokenizer.decode(stream_buffer)
                if len(text) > eos_text_len:
                    safe = text[:-eos_text_len]
                    print(safe, end="", flush=True)
                    # Re-encode the held-back portion to keep buffer accurate
                    remaining = tokenizer.encode(text[-eos_text_len:])
                    stream_buffer.clear()
                    stream_buffer.extend(remaining)

        # Initial prefill pass
        logits, _, kv_caches = self(idx, kv_caches=None, start_pos=None)
        cur_pos = T

        logits = logits[:, -1, :] / temperature
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float('Inf')
        probs = F.softmax(logits, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, idx_next), dim=1)

        if eos_token_id is not None and idx_next.item() == eos_token_id:
            return idx

        stream_buffer.append(idx_next.item())
        _flush_buffer()

        # Autoregressive decoding with KV cache
        for _ in range(max_new_tokens - 1):
            logits, _, kv_caches = self(idx_next, kv_caches=kv_caches, start_pos=cur_pos)
            cur_pos += 1
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)

            # Check for EOS token ID
            if eos_token_id is not None and idx_next.item() == eos_token_id:
                break

            stream_buffer.append(idx_next.item())

            # Check for literal <|endoftext|> in recent decoded text
            if eos_token_id is not None and tokenizer:
                tail = tokenizer.decode(stream_buffer[-10:])
                if eos_text in tail:
                    break

            _flush_buffer()

        # Flush any remaining buffered tokens
        _flush_buffer(force=True)

        return idx

    @classmethod
    def from_pretrained(cls, pretrained_model_path: str, device: str = "cpu", config=None) -> "TinyGPT2":
        from tinygpt.tokenizer import Tokenizer

        if config is None:
            config = TinyGPT2Config()
        tokenizer = Tokenizer()
        model = cls(config, pad_id=tokenizer.pad_id)

        state_dict = torch.load(pretrained_model_path, map_location=device, weights_only=False)

        # Handle checkpoint format (dict with 'model_state_dict' key)
        if isinstance(state_dict, dict) and 'model_state_dict' in state_dict:
            state_dict = state_dict['model_state_dict']

        state_dict = remove_orig_mod_prefix(state_dict)
        model.load_state_dict(state_dict)
        model.eval()
        model.to(device)
        return model
