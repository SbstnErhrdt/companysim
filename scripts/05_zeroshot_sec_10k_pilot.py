#!/usr/bin/env python3
"""Phase 0 Zero-Shot Benchmark Pilot #2: SEC EDGAR 2020 10-K Item 1 Peer Retrieval (US Public Domain).

Evaluates locally cached embedding backbones on 5,724 real SEC 10-K Business Descriptions
(1,024 tokens of Item 1) using official SEC 4-digit / 3-digit / 2-digit SIC hierarchy
(graded NDCG@10: SIC-4=3, SIC-3=2, SIC-2=1).

For each backbone, encodes the 5,724 passages ONCE and evaluates BOTH:
  - symmetric (doc-to-doc) retrieval, AND
  - asymmetric / instruction-prompted query-to-doc retrieval (on sampled queries).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import re
import sys
import time
from pathlib import Path

if _NEMOTRON_TF.is_dir() and str(_NEMOTRON_TF) not in sys.path:
    sys.path.insert(0, str(_NEMOTRON_TF))

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
SEC_PQ = REPO_ROOT / "data" / "processed" / "sec_edgar_2020_10k.parquet"
OUT_DIR = REPO_ROOT / "artifacts" / "benchmarks"
_WS_RE = re.compile(r"\s+")

MODEL_SPECS = {
    "bge-m3": {
        "hf_id": "BAAI/bge-m3",
        "pooling": "cls",
        "doc_prefix": "",
        "query_prefix": None,  # symmetric only
        "max_length": 1024,
        "batch_size": 32,
        "dims": [1024],
    },
    "qwen3-8b": {
        "hf_id": "Qwen/Qwen3-Embedding-8B",
        "pooling": "last_token",
        "doc_prefix": "",
        "query_prefix": "Instruct: Given a company business description from an SEC 10-K filing, retrieve direct competitors and comparable companies.\nQuery: ",
        "max_length": 1024,
        "batch_size": 4,
        "dims": [512, 1024, 4096],
    },
    "nemotron-3-8b": {
        "hf_id": "nvidia/Nemotron-3-Embed-8B-BF16",
        "revision": "13f9e0c9178f17da61b3f311a40b7c5b4d47860f",
        "pooling": "mean",
        "doc_prefix": "passage: ",
        "query_prefix": "query: ",
        "max_length": 1024,
        "batch_size": 4,
        "dims": [512, 1024, 4096],
    },
}


def load_sec_2020() -> pd.DataFrame:
    df = pd.read_parquet(SEC_PQ)
    df = df.dropna(subset=["sic", "section_1"]).copy()
    df["sic4"] = df["sic"].astype(str).str.zfill(4)
    df = df[df["sic4"].str.match(r"^\d{4}$") & (df["sic4"] != "0000")].copy()
    df["sic3"] = df["sic4"].str[:3]
    df["sic2"] = df["sic4"].str[:2]
    df["text_clean"] = df["section_1"].str[:6000].map(lambda s: _WS_RE.sub(" ", s).strip())
    df = df[df["text_clean"].str.len() >= 200].drop_duplicates(subset=["cik"]).reset_index(drop=True)
    return df


@torch.inference_mode()
def encode_with_loaded(
    model,
    tokenizer,
    texts: list[str],
    *,
    pooling: str,
    prefix: str,
    max_length: int,
    batch_size: int,
    device: torch.device,
    label: str,
) -> np.ndarray:
    chunks = []
    t0 = time.time()
    for i in range(0, len(texts), batch_size):
        batch = [prefix + t for t in texts[i : i + batch_size]]
        toks = tokenizer(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
        out = model(**toks, use_cache=False)
        hidden = out.last_hidden_state.to(torch.float32)

        if pooling == "mean":
            mask = toks["attention_mask"].unsqueeze(-1).to(torch.float32)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        elif pooling == "cls":
            pooled = hidden[:, 0]
        elif pooling == "last_token":
            if toks["attention_mask"][:, -1].sum() == toks["attention_mask"].shape[0]:
                pooled = hidden[:, -1]
            else:
                seq_lens = toks["attention_mask"].sum(dim=1) - 1
                pooled = hidden[torch.arange(hidden.shape[0], device=device), seq_lens]
        else:
            raise ValueError(pooling)

        chunks.append(pooled.cpu().numpy().astype(np.float32))
        if (i // batch_size) % 100 == 0 and i > 0:
            print(f"    [{label}] encoded {i}/{len(texts)} ({time.time() - t0:.1f}s)", flush=True)
    return np.vstack(chunks)


def slice_and_norm(arr: np.ndarray, dim: int) -> np.ndarray:
    sub = arr[:, :dim]
    return sub / np.maximum(np.linalg.norm(sub, axis=1, keepdims=True), 1e-12)


def evaluate_sec(q_emb: np.ndarray, d_emb: np.ndarray, df: pd.DataFrame, query_indices: np.ndarray, device: str) -> dict:
    s4 = df["sic4"].to_numpy()
    s3 = df["sic3"].to_numpy()
    s2 = df["sic2"].to_numpy()

    c4_map = pd.Series(s4).value_counts().to_dict()
    c3_map = pd.Series(s3).value_counts().to_dict()
    c2_map = pd.Series(s2).value_counts().to_dict()

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    D_t = torch.from_numpy(d_emb).to(dev)
    Q_t = torch.from_numpy(q_emb).to(dev)  # already aligned to query_indices

    rec10, mrrs, ndcg10s, first_ranks = [], [], [], []
    discounts_10 = np.array([1.0 / math.log2(r + 2) for r in range(10)], dtype=np.float64)

    bs = 256
    for start in range(0, len(query_indices), bs):
        q_idx_batch = query_indices[start : start + bs]
        scores = Q_t[start : start + bs] @ D_t.T
        for row_i, doc_i in enumerate(q_idx_batch):
            scores[row_i, doc_i] = -1e9
        order = torch.argsort(scores, dim=1, descending=True).cpu().numpy()

        for row_i, q_i in enumerate(q_idx_batch):
            q4, q3, q2 = s4[q_i], s3[q_i], s2[q_i]
            pos4 = c4_map[q4] - 1
            if pos4 <= 0:
                continue
            ranked = order[row_i]
            is4 = (s4[ranked] == q4)
            is3 = (s3[ranked[:10]] == q3)
            is2 = (s2[ranked[:10]] == q2)

            rec10.append(is4[:10].sum() / min(10, pos4))
            r1 = int(np.flatnonzero(is4)[0]) + 1
            mrrs.append(1.0 / r1)
            first_ranks.append(r1)

            gains = np.where(is4[:10], 3.0, np.where(is3, 2.0, np.where(is2, 1.0, 0.0)))
            dcg = float(((2.0 ** gains - 1.0) * discounts_10).sum())
            n4 = min(10, max(0, c4_map[q4] - 1))
            n3 = min(10 - n4, max(0, c3_map[q3] - c4_map[q4]))
            n2 = min(10 - n4 - n3, max(0, c2_map[q2] - c3_map[q3]))
            ideal = np.array([3.0] * n4 + [2.0] * n3 + [1.0] * n2 + [0.0] * (10 - n4 - n3 - n2))
            idcg = float(((2.0 ** ideal - 1.0) * discounts_10).sum())
            ndcg10s.append(dcg / idcg if idcg > 0 else 0.0)

    ranks_arr = np.array(first_ranks)
    return {
        "n_queries": len(mrrs),
        "NDCG@10_graded": round(100.0 * float(np.mean(ndcg10s)), 2),
        "MRR_sic4": round(100.0 * float(np.mean(mrrs)), 2),
        "R@10_sic4": round(100.0 * float(np.mean(rec10)), 2),
        "Hit@10_sic4": round(100.0 * float((ranks_arr <= 10).mean()), 2),
        "K90_sic4": int(np.quantile(ranks_arr, 0.90)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="bge-m3,nemotron-3-8b,qwen3-8b")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-queries", type=int, default=1500)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "zeroshot_sec_10k_pilot.json"

    df = load_sec_2020()
    c4_counts = df["sic4"].value_counts()
    eligible = df.index[df["sic4"].map(c4_counts) >= 2].to_numpy()
    rng = np.random.default_rng(42)
    if args.max_queries > 0 and len(eligible) > args.max_queries:
        query_indices = np.sort(rng.choice(eligible, size=args.max_queries, replace=False))
    else:
        query_indices = eligible

    print(f"SEC 2020 10-K corpus={len(df):,} firms, eligible={len(eligible):,}, sampled queries={len(query_indices):,}", flush=True)
    texts = df["text_clean"].tolist()
    q_texts = [texts[i] for i in query_indices]

    dev = torch.device(args.device)
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    results = []

    for key in [m.strip() for m in args.models.split(",") if m.strip()]:
        spec = MODEL_SPECS[key]
        print(f"\n=== Model: {key} ({spec['hf_id']}) ===", flush=True)
        kw = {"local_files_only": True}
        if spec.get("revision"):
            kw["revision"] = spec["revision"]

        tokenizer = AutoTokenizer.from_pretrained(spec["hf_id"], use_fast=True, **kw)
        if spec["pooling"] == "last_token":
            tokenizer.padding_side = "left"
        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModel.from_pretrained(spec["hf_id"], dtype=dtype, **kw).to(dev).eval()

        t0 = time.time()
        d_raw = encode_with_loaded(
            model, tokenizer, texts, pooling=spec["pooling"], prefix=spec["doc_prefix"],
            max_length=spec["max_length"], batch_size=spec["batch_size"], device=dev, label=f"{key}/docs",
        )
        t_docs = time.time() - t0

        # Evaluate symmetric (doc-to-doc)
        for dim in spec["dims"]:
            if dim > d_raw.shape[1]:
                continue
            d_n = slice_and_norm(d_raw, dim)
            metrics = evaluate_sec(d_n[query_indices], d_n, df, query_indices, args.device)
            row = {"model": f"{key} (sym)", "hf_id": spec["hf_id"], "mode": "symmetric", "dim": dim, "encode_sec": round(t_docs, 1), **metrics}
            results.append(row)
            print(f"  [sym ] dim={dim:4d} | NDCG@10={row['NDCG@10_graded']:5.2f} | MRR={row['MRR_sic4']:5.2f} | "
                  f"R@10={row['R@10_sic4']:5.2f} | Hit@10={row['Hit@10_sic4']:5.2f} | K90={row['K90_sic4']}", flush=True)

        # Evaluate asymmetric/instruct if configured
        if spec["query_prefix"] is not None:
            t1 = time.time()
            q_raw = encode_with_loaded(
                model, tokenizer, q_texts, pooling=spec["pooling"], prefix=spec["query_prefix"],
                max_length=spec["max_length"], batch_size=spec["batch_size"], device=dev, label=f"{key}/queries",
            )
            t_q = time.time() - t1
            for dim in spec["dims"]:
                if dim > d_raw.shape[1]:
                    continue
                d_n = slice_and_norm(d_raw, dim)
                q_n = slice_and_norm(q_raw, dim)
                metrics = evaluate_sec(q_n, d_n, df, query_indices, args.device)
                row = {"model": f"{key} (asym)", "hf_id": spec["hf_id"], "mode": "asymmetric", "dim": dim, "encode_sec": round(t_docs + t_q, 1), **metrics}
                results.append(row)
                print(f"  [asym] dim={dim:4d} | NDCG@10={row['NDCG@10_graded']:5.2f} | MRR={row['MRR_sic4']:5.2f} | "
                      f"R@10={row['R@10_sic4']:5.2f} | Hit@10={row['Hit@10_sic4']:5.2f} | K90={row['K90_sic4']}", flush=True)

        del model
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        out_path.write_text(json.dumps({"corpus_size": len(df), "results": results}, indent=2), encoding="utf-8")

    print(f"\nSaved results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
