"""Turn a TinyGPT3 checkpoint (pretraining, SFT or DPO) into the release files.

It writes two files:
1. The weights: only the model state dict in bf16, with the optimizer state and the MTP
   heads removed. lm_head.weight and tok_emb.weight share one tensor, so it is saved once.
2. The tokenizer: tokenizer.json of the base tokenizer, so the app does not need transformers.

Example:
    python scripts/release_tinygpt3.py --checkpoint runs/tinygpt3_dpo/models/tinygpt3_dpo_final.pt
"""
import argparse
import os

import torch
from huggingface_hub import hf_hub_download

from tinygpt.tinygpt3 import TinyGPT3, TinyGPT3Config

TOKENIZER_REPO = "HuggingFaceTB/SmolLM2-360M"


def release_state_dict(sd):
    """bf16 copy of the state dict without MTP heads. Keeps the tied embedding as one tensor."""
    sd = {k.removeprefix("_orig_mod.").removeprefix("module."): v for k, v in sd.items()}
    out, done = {}, {}
    for k, v in sd.items():
        if k.startswith("mtp."):
            continue
        # Tensors that share storage in the checkpoint must share it in the output too.
        key = (v.untyped_storage().data_ptr(), v.storage_offset(), tuple(v.shape))
        if key not in done:
            done[key] = v.detach().to(torch.bfloat16).contiguous().clone()
        out[k] = done[key]
    if "lm_head.weight" in out and "tok_emb.weight" in out:
        out["lm_head.weight"] = out["tok_emb.weight"]  # weights are tied in the model
    return out


def main():
    p = argparse.ArgumentParser(description="Make the TinyGPT3 release files from a checkpoint.")
    p.add_argument("--checkpoint", required=True, help="TinyGPT3 training, SFT or DPO checkpoint (.pt)")
    p.add_argument("--out", default="tinygpt/weights/tinygpt3_369m_dpo.pt", help="Output weights file")
    p.add_argument("--name", default="TinyGPT3-369M-DPO", help="Model name stored in the file")
    p.add_argument("--tokenizer_out", default="tinygpt/weights/tinygpt3_tokenizer.json",
                   help="Where to copy the tokenizer.json")
    args = p.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False, mmap=True)
    if not isinstance(ckpt, dict) or "config" not in ckpt:
        raise SystemExit(f"{args.checkpoint} has no 'config'. Is it a TinyGPT3 checkpoint?")
    cfg = TinyGPT3Config.from_dict({**ckpt["config"], "mtp_depth": 0})
    sd = release_state_dict(ckpt.get("model_state_dict", ckpt))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({"model_state_dict": sd, "config": cfg.to_dict(), "name": args.name}, args.out)

    tok_path = hf_hub_download(TOKENIZER_REPO, "tokenizer.json")
    os.makedirs(os.path.dirname(os.path.abspath(args.tokenizer_out)), exist_ok=True)
    with open(tok_path, "rb") as src, open(args.tokenizer_out, "wb") as dst:
        dst.write(src.read())

    mb = lambda f: os.path.getsize(f) / 1e6
    print(f"weights:   {args.out} ({mb(args.out):.0f} MB, {len(sd)} tensors)")
    print(f"tokenizer: {args.tokenizer_out} ({mb(args.tokenizer_out):.1f} MB)")

    model = TinyGPT3.from_checkpoint(args.out, "cpu")
    n = sum(p.numel() for p in model.parameters())
    print(f"check: loads with TinyGPT3.from_checkpoint on CPU, {n / 1e6:.1f}M params")


if __name__ == "__main__":
    main()
