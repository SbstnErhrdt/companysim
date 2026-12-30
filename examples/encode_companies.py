#!/usr/bin/env python3
"""Minimal inference example for SbstnErhrdt/CompanySim and SbstnErhrdt/CompanySim-Qwen.

Usage:
  python examples/encode_companies.py --model companysim --dim 1024
  python examples/encode_companies.py --model qwen --dim 1024
"""
from __future__ import annotations

import argparse
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModel, AutoTokenizer

QWEN_TASK_PREFIX = (
    "Instruct: Given a company business description, retrieve direct competitors "
    "and comparable peer companies.\nQuery: "
)


@torch.inference_mode()
def encode_nemotron(model, tok, texts: list[str], prefix: str, dim: int) -> torch.Tensor:
    enc = tok([prefix + t for t in texts], padding=True, truncation=True, max_length=1024, return_tensors="pt").to(model.device)
    hidden = model(**enc).last_hidden_state.float()  # FP32 pooling avoids BF16 drift
    mask = enc["attention_mask"].unsqueeze(-1).float()
    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
    return F.normalize(pooled[:, :dim], p=2, dim=1)


@torch.inference_mode()
def encode_qwen(model, tok, texts: list[str], is_query: bool, dim: int) -> torch.Tensor:
    batch = [QWEN_TASK_PREFIX + t if is_query else t for t in texts]
    enc = tok(batch, padding=True, truncation=True, max_length=1024, return_tensors="pt").to(model.device)
    hidden = model(**enc).last_hidden_state.float()
    pooled = hidden[:, -1, :]  # left-padded last token
    return F.normalize(pooled[:, :dim], p=2, dim=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["companysim", "qwen"], default="companysim")
    parser.add_argument("--dim", type=int, choices=[512, 1024, 4096], default=1024)
    args = parser.parse_args()

    queries = [
        "Ambulante Dialyse- und Nierenzentren in Deutschland.",
        "Cloud observability and application performance monitoring platform for enterprise software.",
    ]
    candidates = [
        "DaVita Inc. provides kidney dialysis services for patients suffering from chronic kidney failure.",
        "Dynatrace, Inc. provides a software intelligence platform for cloud observability and application security.",
        "Caterpillar Inc. manufactures construction and mining equipment, off-highway diesel engines, and turbines.",
    ]

    if args.model == "companysim":
        base_id, adapter_id = "nvidia/Nemotron-3-Embed-8B-BF16", "SbstnErhrdt/CompanySim"
        tok = AutoTokenizer.from_pretrained(base_id, trust_remote_code=True)
        tok.padding_side = "right"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        base = AutoModel.from_pretrained(base_id, dtype=torch.bfloat16, trust_remote_code=True, device_map="auto")
        model = PeftModel.from_pretrained(base, adapter_id).merge_and_unload().eval()
        q = encode_nemotron(model, tok, queries, prefix="query: ", dim=args.dim)
        d = encode_nemotron(model, tok, candidates, prefix="passage: ", dim=args.dim)
    else:
        base_id, adapter_id = "Qwen/Qwen3-Embedding-8B", "SbstnErhrdt/CompanySim-Qwen"
        tok = AutoTokenizer.from_pretrained(base_id, padding_side="left")
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        base = AutoModel.from_pretrained(base_id, dtype=torch.bfloat16, device_map="auto")
        model = PeftModel.from_pretrained(base, adapter_id).merge_and_unload().eval()
        q = encode_qwen(model, tok, queries, is_query=True, dim=args.dim)
        d = encode_qwen(model, tok, candidates, is_query=False, dim=args.dim)

    sims = (q @ d.T).cpu().numpy()
    for i, qt in enumerate(queries):
        print(f"\nQuery {i + 1}: {qt}")
        for j in sims[i].argsort()[::-1]:
            print(f"  {sims[i, j]:.4f}  {candidates[j]}")


if __name__ == "__main__":
    main()
