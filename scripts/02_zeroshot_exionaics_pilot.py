#!/usr/bin/env python3
"""Phase 0 Zero-Shot Benchmark Pilot on ExioNAICS (Apache 2.0, arXiv:2502.06874).

Evaluates locally cached embedding backbones on Company-to-Company Peer Retrieval
(deduplicated firms, hierarchical graded NAICS 2022 relevance: L6=3, L4=2, L3=1)
across full and Matryoshka-truncated dimensions (512d, 1024d, full).

Usage:
  ./.venv/bin/python \
      scripts/02_zeroshot_exionaics_pilot.py --device cuda:0
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

# Support Nemotron-3-Embed-8B via local transformers 5.5.0 shim if present
if _NEMOTRON_TF.is_dir() and str(_NEMOTRON_TF) not in sys.path:
    sys.path.insert(0, str(_NEMOTRON_TF))

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
EXIO_CSV = REPO_ROOT / "data" / "raw" / "exionaics" / "ExioNAICS.csv"
OUT_DIR = REPO_ROOT / "artifacts" / "benchmarks"

MODEL_SPECS = {
    "bge-m3": {
        "hf_id": "BAAI/bge-m3",
        "pooling": "cls",
        "query_prefix": "",
        "doc_prefix": "",
        "max_length": 512,
        "batch_size": 64,
        "dims": [1024],
    },
    "qwen3-0.6b": {
        "hf_id": "Qwen/Qwen3-Embedding-0.6B",
        "pooling": "last_token",
        "query_prefix": "Instruct: Given a company business description, retrieve direct competitors and comparable companies in the same industry.\nQuery: ",
        "doc_prefix": "",
        "max_length": 512,
        "batch_size": 64,
        "dims": [512, 1024],
    },
    "qwen3-4b": {
        "hf_id": "Qwen/Qwen3-Embedding-4B",
        "pooling": "last_token",
        "query_prefix": "Instruct: Given a company business description, retrieve direct competitors and comparable companies in the same industry.\nQuery: ",
        "doc_prefix": "",
        "max_length": 512,
        "batch_size": 16,
        "dims": [512, 1024, 2560],
    },
    "qwen3-8b": {
        "hf_id": "Qwen/Qwen3-Embedding-8B",
        "pooling": "last_token",
        "query_prefix": "Instruct: Given a company business description, retrieve direct competitors and comparable companies in the same industry.\nQuery: ",
        "doc_prefix": "",
        "max_length": 512,
        "batch_size": 8,
        "dims": [512, 1024, 4096],
    },
    "nemotron-3-8b": {
        "hf_id": "nvidia/Nemotron-3-Embed-8B-BF16",
        "revision": "13f9e0c9178f17da61b3f311a40b7c5b4d47860f",
        "pooling": "mean",
        "query_prefix": "query: ",
        "doc_prefix": "passage: ",
        "max_length": 512,
        "batch_size": 8,
        "dims": [512, 1024, 4096],
    },
}


def load_exionaics_clean(max_firms: int = 0) -> pd.DataFrame:
    df = pd.read_csv(
        EXIO_CSV,
        usecols=["Company Name", "Company Description", "2022 NAICS Code", "NAICS_4 Code", "NAICS_3 Code", "NAICS_2 Code"],
        dtype=str,
    )
    df = df.dropna(subset=["Company Description", "2022 NAICS Code"]).copy()
    df["desc_clean"] = df["Company Description"].str.replace(r"\s+", " ", regex=True).str.strip()
    df = df[df["desc_clean"].str.len() >= 30].copy()
    df["desc_key"] = df["desc_clean"].str.lower()
    df = df.drop_duplicates(subset=["desc_key"]).drop_duplicates(subset=["Company Name"]).reset_index(drop=True)
    if max_firms > 0 and len(df) > max_firms:
        df = df.sample(n=max_firms, random_state=42).reset_index(drop=True)
    return df


@torch.inference_mode()
def encode_texts(
    hf_id: str,
    texts: list[str],
    *,
    pooling: str,
    prefix: str,
    max_length: int,
    batch_size: int,
    device: str,
    local_files_only: bool = True,
    revision: str | None = None,
) -> np.ndarray:
    dev = torch.device(device)
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32

    kw = {"local_files_only": local_files_only}
    if revision:
        kw["revision"] = revision

    tokenizer = AutoTokenizer.from_pretrained(hf_id, use_fast=True, **kw)
    if pooling == "last_token":
        tokenizer.padding_side = "left"
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModel.from_pretrained(hf_id, dtype=dtype, **kw)
    model = model.to(dev).eval()

    chunks = []
    t0 = time.time()
    for i in range(0, len(texts), batch_size):
        batch = [prefix + t for t in texts[i : i + batch_size]]
        toks = tokenizer(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(dev)
        out = model(**toks, use_cache=False)
        hidden = out.last_hidden_state.to(torch.float32)

        if pooling == "mean":
            mask = toks["attention_mask"].unsqueeze(-1).to(torch.float32)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        elif pooling == "cls":
            pooled = hidden[:, 0]
        elif pooling == "last_token":
            left_pad = toks["attention_mask"][:, -1].sum() == toks["attention_mask"].shape[0]
            if left_pad:
                pooled = hidden[:, -1]
            else:
                seq_lens = toks["attention_mask"].sum(dim=1) - 1
                pooled = hidden[torch.arange(hidden.shape[0], device=dev), seq_lens]
        else:
            raise ValueError(f"Unknown pooling: {pooling}")

        chunks.append(pooled.cpu().numpy().astype(np.float32))
        if (i // batch_size) % 50 == 0 and i > 0:
            print(f"    encoded {i}/{len(texts)} ({time.time() - t0:.1f}s)", flush=True)

    del model
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return np.vstack(chunks)


def slice_and_norm(arr: np.ndarray, dim: int) -> np.ndarray:
    sub = arr[:, :dim]
    return sub / np.maximum(np.linalg.norm(sub, axis=1, keepdims=True), 1e-12)


def evaluate_peer_retrieval(
    q_emb: np.ndarray,
    d_emb: np.ndarray,
    df: pd.DataFrame,
    query_indices: np.ndarray,
    device: str,
) -> dict[str, float]:
    n6 = df["2022 NAICS Code"].to_numpy()
    n4 = df["NAICS_4 Code"].to_numpy()
    n3 = df["NAICS_3 Code"].to_numpy()

    n6_counts = pd.Series(n6).value_counts().to_dict()
    n4_counts = pd.Series(n4).value_counts().to_dict()
    n3_counts = pd.Series(n3).value_counts().to_dict()

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    D_t = torch.from_numpy(d_emb).to(dev)
    Q_t = torch.from_numpy(q_emb[query_indices]).to(dev)

    rec10, rec50, mrrs, ndcg10s, first_ranks = [], [], [], [], []
    discounts_10 = np.array([1.0 / math.log2(r + 2) for r in range(10)], dtype=np.float64)

    bs = 256
    for start in range(0, len(query_indices), bs):
        q_idx_batch = query_indices[start : start + bs]
        scores = Q_t[start : start + bs] @ D_t.T  # [B, N]
        # Mask self
        for row_i, doc_i in enumerate(q_idx_batch):
            scores[row_i, doc_i] = -1e9
        topk_vals, topk_idx = torch.topk(scores, k=min(200, len(df) - 1), dim=1)
        topk_idx_np = topk_idx.cpu().numpy()

        for row_i, q_i in enumerate(q_idx_batch):
            q_n6, q_n4, q_n3 = n6[q_i], n4[q_i], n3[q_i]
            total_pos6 = n6_counts[q_n6] - 1
            if total_pos6 <= 0:
                continue

            cands = topk_idx_np[row_i]
            is_n6 = (n6[cands] == q_n6)
            is_n4 = (n4[cands] == q_n4)
            is_n3 = (n3[cands] == q_n3)

            rec10.append(is_n6[:10].sum() / min(10, total_pos6))
            rec50.append(is_n6[:50].sum() / min(50, total_pos6))

            hits = np.flatnonzero(is_n6)
            if len(hits) > 0:
                r1 = int(hits[0]) + 1
                mrrs.append(1.0 / r1)
                first_ranks.append(r1)
            else:
                mrrs.append(0.0)
                first_ranks.append(9999)

            # Graded NDCG@10: L6=3, L4=2, L3=1, else 0
            gains = np.where(is_n6[:10], 3.0, np.where(is_n4[:10], 2.0, np.where(is_n3[:10], 1.0, 0.0)))
            dcg = float(((2.0 ** gains - 1.0) * discounts_10).sum())

            c6 = min(10, max(0, n6_counts[q_n6] - 1))
            c4 = min(10 - c6, max(0, n4_counts[q_n4] - n6_counts[q_n6]))
            c3 = min(10 - c6 - c4, max(0, n3_counts[q_n3] - n4_counts[q_n4]))
            ideal_gains = np.array([3.0] * c6 + [2.0] * c4 + [1.0] * c3 + [0.0] * (10 - c6 - c4 - c3))
            idcg = float(((2.0 ** ideal_gains - 1.0) * discounts_10).sum())
            ndcg10s.append(dcg / idcg if idcg > 0 else 0.0)

    ranks_arr = np.array(first_ranks)
    k90 = int(np.quantile(ranks_arr, 0.90))
    return {
        "n_queries": len(mrrs),
        "P@10_cap_R@10_naics6": round(100.0 * float(np.mean(rec10)), 2),
        "P@50_cap_R@50_naics6": round(100.0 * float(np.mean(rec50)), 2),
        "MRR_naics6": round(100.0 * float(np.mean(mrrs)), 2),
        "NDCG@10_graded": round(100.0 * float(np.mean(ndcg10s)), 2),
        "Hit@10_naics6": round(100.0 * float((ranks_arr <= 10).mean()), 2),
        "K90_naics6": k90,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="bge-m3,qwen3-0.6b,qwen3-4b,qwen3-8b,nemotron-3-8b")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-queries", type=int, default=3000)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_exionaics_clean()
    n6_counts = df["2022 NAICS Code"].value_counts()
    eligible = df.index[df["2022 NAICS Code"].map(n6_counts) >= 2].to_numpy()
    rng = np.random.default_rng(42)
    if args.max_queries > 0 and len(eligible) > args.max_queries:
        query_indices = np.sort(rng.choice(eligible, size=args.max_queries, replace=False))
    else:
        query_indices = eligible

    print(f"ExioNAICS clean corpus={len(df):,} firms, eligible queries={len(eligible):,}, sampled={len(query_indices):,}", flush=True)
    texts = df["desc_clean"].tolist()

    out_path = OUT_DIR / "zeroshot_exionaics_pilot.json"
    existing_results = []
    if out_path.exists():
        try:
            existing_results = json.loads(out_path.read_text(encoding="utf-8")).get("results", [])
        except Exception:
            existing_results = []

    results_by_key = {(r["model"], r["dim"]): r for r in existing_results}
    for key in [m.strip() for m in args.models.split(",") if m.strip()]:
        spec = MODEL_SPECS[key]
        print(f"\n=== Model: {key} ({spec['hf_id']}) ===", flush=True)
        t0 = time.time()
        d_raw = encode_texts(
            spec["hf_id"],
            texts,
            pooling=spec["pooling"],
            prefix=spec["doc_prefix"],
            max_length=spec["max_length"],
            batch_size=spec["batch_size"],
            device=args.device,
            revision=spec.get("revision"),
        )
        if spec["query_prefix"] == spec["doc_prefix"]:
            q_raw = d_raw
        else:
            q_raw = np.zeros_like(d_raw)
            q_sub = encode_texts(
                spec["hf_id"],
                [texts[i] for i in query_indices],
                pooling=spec["pooling"],
                prefix=spec["query_prefix"],
                max_length=spec["max_length"],
                batch_size=spec["batch_size"],
                device=args.device,
                revision=spec.get("revision"),
            )
            q_raw[query_indices] = q_sub
        elapsed = time.time() - t0

        for dim in spec["dims"]:
            if dim > d_raw.shape[1]:
                continue
            q_emb = slice_and_norm(q_raw, dim)
            d_emb = slice_and_norm(d_raw, dim)
            metrics = evaluate_peer_retrieval(q_emb, d_emb, df, query_indices, args.device)
            row = {"model": key, "hf_id": spec["hf_id"], "dim": dim, "encode_sec": round(elapsed, 1), **metrics}
            results_by_key[(key, dim)] = row
            print(f"  dim={dim:4d} | NDCG@10={row['NDCG@10_graded']:5.2f} | MRR={row['MRR_naics6']:5.2f} | "
                  f"R@10={row['P@10_cap_R@10_naics6']:5.2f} | Hit@10={row['Hit@10_naics6']:5.2f} | K90={row['K90_naics6']}", flush=True)

        out_path.write_text(json.dumps({"corpus_size": len(df), "results": list(results_by_key.values())}, indent=2), encoding="utf-8")

    print(f"\nSaved results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
