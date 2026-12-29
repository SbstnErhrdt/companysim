#!/usr/bin/env python3
"""CompanySim-8B Unified 5-Benchmark Evaluation Suite (Leakage-Free Held-Out Val/Test).

Evaluates any base HuggingFace backbone OR LoRA checkpoint across Matryoshka dims [512, 1024, 4096]:
  1. DEF 14A Board-Selected Comparable Peers (Raw 10-K, Gemma Profile, and Cross-Format Gemma->Raw)
     reporting ALL, Cross-SIC-4, and Mutual NDCG@10, R@10, R@20, Hit@10.
  2. ExioNAICS Short-Description Retrieval (graded NAICS-6/4/3/2 NDCG@10, MRR, R@10, Hit@10).
  3. Cross-Lingual DE <-> EN:
       (a) DE -> EN exact company retrieval (R@1, R@5, MRR) on held-out Wikipedia companies
       (b) DE Wikipedia -> EN SEC 10-K DEF 14A Board Peer retrieval (NDCG@10, R@10, Hit@10)
  4. Native German Handelsregister SME Peer Retrieval (graded NACE-4/2 NDCG@10, MRR, Hit@10).
  5. Out-of-Sample Excess Equity Return Correlation of Top-10 Peers (optional, when returns table exists).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from peft import PeftModel
import torch
from transformers import AutoModel, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from companysim.pooling import BACKBONE_PRESETS, PoolingType, pool_hidden_states  # noqa: E402


@torch.inference_mode()
def encode_texts(
    model: torch.nn.Module,
    tokenizer: Any,
    texts: list[str],
    *,
    pooling: PoolingType,
    prefix: str,
    max_length: int,
    batch_size: int,
    device: torch.device,
    label: str,
) -> np.ndarray:
    if not texts:
        return np.zeros((0, 1), dtype=np.float32)
    lens = np.array([len(t) for t in texts])
    order = np.argsort(lens)
    out_arrs: list[np.ndarray | None] = [None] * len(texts)
    t0 = time.time()
    for s in range(0, len(texts), batch_size):
        idx = order[s : s + batch_size]
        batch = [prefix + texts[i] for i in idx]
        toks = tokenizer(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
        out = model(**toks, use_cache=False)
        emb = pool_hidden_states(out.last_hidden_state, toks["attention_mask"], pooling, normalize=False)
        arr = emb.cpu().numpy().astype(np.float32)
        for j, orig_i in enumerate(idx):
            out_arrs[orig_i] = arr[j]
        done = min(s + batch_size, len(texts))
        if done % 1000 < batch_size or done == len(texts):
            print(f"    [{label}] {done}/{len(texts)} ({time.time()-t0:.1f}s)", flush=True)
    return np.vstack(out_arrs)  # type: ignore[arg-type]


def slice_norm(arr: np.ndarray, dim: int) -> np.ndarray:
    sub = arr[:, :dim].astype(np.float32, copy=False)
    return sub / np.maximum(np.linalg.norm(sub, axis=1, keepdims=True), 1e-12)


def eval_peer_set_retrieval(
    q_emb: np.ndarray,
    d_emb: np.ndarray,
    q_ciks: list[str],
    d_ciks: list[str],
    q_sic4: list[str],
    d_sic4: list[str],
    peers_by_cik: dict[str, set[str]],
    device: torch.device,
    *,
    cross_sic_only: bool = False,
) -> dict[str, Any]:
    d_map = {c: i for i, c in enumerate(d_ciks)}
    Q_t = torch.from_numpy(q_emb).to(device)
    D_t = torch.from_numpy(d_emb).to(device)
    disc10 = np.array([1.0 / math.log2(r + 2) for r in range(10)], dtype=np.float64)

    ndcg10s, r10s, r20s, mrrs, hits, ranks = [], [], [], [], [], []
    bs = 256
    for s in range(0, len(q_ciks), bs):
        scores = Q_t[s : s + bs] @ D_t.T
        for r_i in range(scores.shape[0]):
            qc = q_ciks[s + r_i]
            if qc in d_map:
                scores[r_i, d_map[qc]] = -1e9
        order = torch.argsort(scores, dim=1, descending=True).cpu().numpy()

        for r_i in range(order.shape[0]):
            qi = s + r_i
            qc, qs = q_ciks[qi], q_sic4[qi]
            rel = {
                d_map[pc]
                for pc in peers_by_cik.get(qc, set())
                if pc in d_map and pc != qc and (not cross_sic_only or d_sic4[d_map[pc]] != qs)
            }
            if not rel:
                continue
            ranked = order[r_i]
            h = np.fromiter((1 if x in rel else 0 for x in ranked), dtype=np.int8, count=len(ranked))
            n_rel = len(rel)
            r10s.append(h[:10].sum() / min(10, n_rel))
            r20s.append(h[:20].sum() / min(20, n_rel))
            r1 = int(np.flatnonzero(h)[0]) + 1
            mrrs.append(1.0 / r1)
            ranks.append(r1)
            hits.append(1.0 if r1 <= 10 else 0.0)
            dcg = float((h[:10] * disc10).sum())
            idcg = float(disc10[: min(10, n_rel)].sum())
            ndcg10s.append(dcg / idcg if idcg > 0 else 0.0)

    ranks_arr = np.array(ranks) if ranks else np.array([9999])
    return {
        "n_queries": len(mrrs),
        "NDCG@10": round(100.0 * float(np.mean(ndcg10s)), 2) if ndcg10s else 0.0,
        "MRR": round(100.0 * float(np.mean(mrrs)), 2) if mrrs else 0.0,
        "R@10": round(100.0 * float(np.mean(r10s)), 2) if r10s else 0.0,
        "R@20": round(100.0 * float(np.mean(r20s)), 2) if r20s else 0.0,
        "Hit@10": round(100.0 * float(np.mean(hits)), 2) if hits else 0.0,
        "K90": int(np.quantile(ranks_arr, 0.90)),
    }


def eval_hierarchy_retrieval(
    q_emb: np.ndarray,
    d_emb: np.ndarray,
    q_indices: np.ndarray,
    fine_codes: np.ndarray,
    mid_codes: np.ndarray,
    coarse_codes: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    cf = pd.Series(fine_codes).value_counts().to_dict()
    cm = pd.Series(mid_codes).value_counts().to_dict()
    cc = pd.Series(coarse_codes).value_counts().to_dict()

    Q_t = torch.from_numpy(q_emb).to(device)
    D_t = torch.from_numpy(d_emb).to(device)
    disc10 = np.array([1.0 / math.log2(r + 2) for r in range(10)], dtype=np.float64)

    ndcg10s, r10s, mrrs, ranks = [], [], [], []
    bs = 256
    for s in range(0, len(q_indices), bs):
        q_idx_b = q_indices[s : s + bs]
        scores = Q_t[s : s + bs] @ D_t.T
        for r_i, doc_i in enumerate(q_idx_b):
            scores[r_i, doc_i] = -1e9
        order = torch.argsort(scores, dim=1, descending=True).cpu().numpy()

        for r_i, qi in enumerate(q_idx_b):
            qf, qm, qc = fine_codes[qi], mid_codes[qi], coarse_codes[qi]
            pos_f = cf[qf] - 1
            if pos_f <= 0:
                continue
            ranked = order[r_i]
            isf = fine_codes[ranked] == qf
            ism = mid_codes[ranked[:10]] == qm
            isc = coarse_codes[ranked[:10]] == qc
            r10s.append(isf[:10].sum() / min(10, pos_f))
            r1 = int(np.flatnonzero(isf)[0]) + 1
            mrrs.append(1.0 / r1)
            ranks.append(r1)
            gains = np.where(isf[:10], 3.0, np.where(ism, 2.0, np.where(isc, 1.0, 0.0)))
            dcg = float(((2.0**gains - 1.0) * disc10).sum())
            nf = min(10, max(0, cf[qf] - 1))
            nm = min(10 - nf, max(0, cm[qm] - cf[qf]))
            nc = min(10 - nf - nm, max(0, cc[qc] - cm[qm]))
            ideal = np.array([3.0] * nf + [2.0] * nm + [1.0] * nc + [0.0] * (10 - nf - nm - nc))
            idcg = float(((2.0**ideal - 1.0) * disc10).sum())
            ndcg10s.append(dcg / idcg if idcg > 0 else 0.0)

    ranks_arr = np.array(ranks) if ranks else np.array([9999])
    return {
        "n_queries": len(mrrs),
        "NDCG@10_graded": round(100.0 * float(np.mean(ndcg10s)), 2) if ndcg10s else 0.0,
        "MRR": round(100.0 * float(np.mean(mrrs)), 2) if mrrs else 0.0,
        "R@10": round(100.0 * float(np.mean(r10s)), 2) if r10s else 0.0,
        "Hit@10": round(100.0 * float((ranks_arr <= 10).mean()), 2) if len(ranks) else 0.0,
        "K90": int(np.quantile(ranks_arr, 0.90)),
    }


def eval_parallel_de_en(de_emb: np.ndarray, en_emb: np.ndarray, device: torch.device) -> dict[str, Any]:
    Q = torch.from_numpy(de_emb).to(device)
    D = torch.from_numpy(en_emb).to(device)
    scores = Q @ D.T
    order = torch.argsort(scores, dim=1, descending=True).cpu().numpy()
    ranks = [int(np.flatnonzero(order[i] == i)[0]) + 1 for i in range(len(order))]
    r_arr = np.array(ranks)
    return {
        "n_pairs": len(ranks),
        "R@1": round(100.0 * float((r_arr == 1).mean()), 2),
        "R@5": round(100.0 * float((r_arr <= 5).mean()), 2),
        "R@10": round(100.0 * float((r_arr <= 10).mean()), 2),
        "MRR": round(100.0 * float((1.0 / r_arr).mean()), 2),
    }


def eval_equity_return_corr(
    q_emb: np.ndarray,
    d_emb: np.ndarray,
    q_ciks: list[str],
    d_ciks: list[str],
    returns_path: Path,
    device: torch.device,
    top_k: int = 10,
) -> dict[str, Any]:
    """Non-circular financial validation (Vamvourellis et al. 2023):
    Mean out-of-sample pairwise daily excess-return correlation of Top-K retrieved peers."""
    ret_df = pd.read_parquet(returns_path)
    # Pivot: index=date, columns=cik, values=excess_return
    mat = ret_df.pivot(index="date", columns="cik", values="excess_ret")
    avail_ciks = set(mat.columns)
    d_map = {c: i for i, c in enumerate(d_ciks)}

    # Pre-normalize each available column (mean-zero, unit L2 norm on overlapping days computed cleanly via pandas/numpy)
    Q_t = torch.from_numpy(q_emb).to(device)
    D_t = torch.from_numpy(d_emb).to(device)
    scores = (Q_t @ D_t.T).cpu().numpy()

    top1_corrs, top5_corrs, top10_corrs = [], [], []
    for r_i, qc in enumerate(q_ciks):
        if qc not in avail_ciks:
            continue
        if qc in d_map:
            scores[r_i, d_map[qc]] = -1e9
        order = np.argsort(-scores[r_i])
        # Collect Top-K neighbors that have public equity return series
        peer_ciks = []
        for di in order:
            dc = d_ciks[int(di)]
            if dc != qc and dc in avail_ciks:
                peer_ciks.append(dc)
                if len(peer_ciks) >= top_k:
                    break
        if len(peer_ciks) < top_k:
            continue
        q_series = mat[qc]
        corrs = [float(q_series.corr(mat[pc], min_periods=120)) for pc in peer_ciks]
        corrs = [c for c in corrs if not math.isnan(c)]
        if len(corrs) >= 5:
            top1_corrs.append(corrs[0])
            top5_corrs.append(float(np.mean(corrs[:5])))
            top10_corrs.append(float(np.mean(corrs[:top_k])))

    return {
        "n_firms_evaluated": len(top10_corrs),
        "top1_excess_ret_corr": round(float(np.mean(top1_corrs)), 4) if top1_corrs else 0.0,
        "top5_excess_ret_corr": round(float(np.mean(top5_corrs)), 4) if top5_corrs else 0.0,
        "top10_excess_ret_corr": round(float(np.mean(top10_corrs)), 4) if top10_corrs else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=list(BACKBONE_PRESETS.keys()), required=True)
    parser.add_argument("--adapter", type=Path, default=None, help="Optional LoRA adapter checkpoint dir")
    parser.add_argument("--bench-dir", type=Path, default=REPO_ROOT / "data" / "benchmarks")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--dims", default="512,1024,4096")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--returns-parquet", type=Path, default=None)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    preset = BACKBONE_PRESETS[args.preset]
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    kw: dict[str, Any] = {"trust_remote_code": True}
    if preset.revision:
        kw["revision"] = preset.revision
    if args.local_files_only:
        kw["local_files_only"] = True

    tok = AutoTokenizer.from_pretrained(preset.hf_id, use_fast=True, **kw)
    tok.padding_side = preset.padding_side
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token

    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    try:
        model = AutoModel.from_pretrained(preset.hf_id, dtype=dtype, attn_implementation="sdpa", **kw)
    except Exception:
        model = AutoModel.from_pretrained(preset.hf_id, dtype=dtype, **kw)
    if args.adapter is not None:
        print(f"Loading LoRA adapter from {args.adapter} ...", flush=True)
        model = PeftModel.from_pretrained(model, str(args.adapter))
        model = model.merge_and_unload()
    model = model.to(dev).eval()

    dims = [int(x) for x in args.dims.split(",") if int(x) <= preset.default_dim]
    bdir = args.bench_dir
    split = args.split

    # Load frozen benchmark tables
    sec_df = pd.read_parquet(bdir / "eval_sec_corpus.parquet")
    edges_df = pd.read_parquet(bdir / "eval_def14a_edges.parquet")
    wd_df = pd.read_parquet(bdir / "eval_wikidata_de_en.parquet")
    ex_df = pd.read_parquet(bdir / "eval_exionaics.parquet")
    hr_df = pd.read_parquet(bdir / "eval_de_handelsregister.parquet")

    peers_dir: dict[str, set[str]] = {}
    for s, t in zip(edges_df["source_cik"].astype(str), edges_df["target_cik"].astype(str)):
        peers_dir.setdefault(s, set()).add(t)
    peers_mut: dict[str, set[str]] = {s: {t for t in ts if s in peers_dir.get(t, set())} for s, ts in peers_dir.items()}
    peers_mut = {k: v for k, v in peers_mut.items() if v}

    # --- 1. Encode SEC 10-K Gallery (Raw + Gemma) & Held-Out Split Queries ---
    sec_ciks = sec_df["cik"].astype(str).tolist()
    sec_sic4 = sec_df["sic4"].astype(str).tolist()
    sec_raw = sec_df["raw_text"].astype(str).tolist()
    sec_gem = [g if len(g) >= 80 else r for g, r in zip(sec_df["gemma_text"].astype(str), sec_raw)]
    q_sec_idx = np.flatnonzero((sec_df["split"] == split).to_numpy())
    q_sec_ciks = [sec_ciks[i] for i in q_sec_idx]
    q_sec_sic4 = [sec_sic4[i] for i in q_sec_idx]

    print(f"\n=== BENCHMARK 1: SEC DEF 14A BOARD PEERS (split={split}, q_firms={len(q_sec_idx):,}) ===", flush=True)
    d_sec_raw = encode_texts(model, tok, sec_raw, pooling=preset.pooling, prefix=preset.doc_prefix, max_length=1024, batch_size=args.batch_size, device=dev, label="sec/raw_docs")
    q_sec_raw = encode_texts(model, tok, [sec_raw[i] for i in q_sec_idx], pooling=preset.pooling, prefix=preset.query_prefix, max_length=1024, batch_size=args.batch_size, device=dev, label="sec/raw_q")
    d_sec_gem = encode_texts(model, tok, sec_gem, pooling=preset.pooling, prefix=preset.doc_prefix, max_length=512, batch_size=args.batch_size * 2, device=dev, label="sec/gem_docs")
    q_sec_gem = encode_texts(model, tok, [sec_gem[i] for i in q_sec_idx], pooling=preset.pooling, prefix=preset.query_prefix, max_length=512, batch_size=args.batch_size * 2, device=dev, label="sec/gem_q")

    # --- 2. ExioNAICS Held-Out Short Descriptions ---
    print(f"\n=== BENCHMARK 2: EXIONAICS SHORT DESCRIPTIONS (split={split}) ===", flush=True)
    ex_texts = ex_df["description"].astype(str).tolist()
    q_ex_idx = np.flatnonzero((ex_df["split"] == split).to_numpy())
    d_ex = encode_texts(model, tok, ex_texts, pooling=preset.pooling, prefix=preset.doc_prefix, max_length=256, batch_size=args.batch_size * 4, device=dev, label="exio/docs")
    q_ex = encode_texts(model, tok, [ex_texts[i] for i in q_ex_idx], pooling=preset.pooling, prefix=preset.query_prefix, max_length=256, batch_size=args.batch_size * 4, device=dev, label="exio/q")

    # --- 3. Cross-Lingual DE <-> EN Held-Out ---
    wd_sp = wd_df[wd_df["split"] == split].reset_index(drop=True)
    print(f"\n=== BENCHMARK 3: CROSS-LINGUAL DE<->EN (split={split}, n={len(wd_sp):,}) ===", flush=True)
    q_wd_de = encode_texts(model, tok, wd_sp["de_summary"].astype(str).tolist(), pooling=preset.pooling, prefix=preset.query_prefix, max_length=512, batch_size=args.batch_size * 2, device=dev, label="wd/de_q")
    d_wd_en = encode_texts(model, tok, wd_sp["en_summary"].astype(str).tolist(), pooling=preset.pooling, prefix=preset.doc_prefix, max_length=512, batch_size=args.batch_size * 2, device=dev, label="wd/en_d")

    # Subset of held-out DE Wikipedia companies that have SEC CIK in DEF 14A!
    wd_sec_mask = wd_sp["cik"].astype(str).isin(set(peers_dir.keys())).to_numpy()
    wd_sec_pos = np.flatnonzero(wd_sec_mask)
    wd_sec_ciks = wd_sp.iloc[wd_sec_pos]["cik"].astype(str).tolist()
    wd_sec_sics = wd_sp.iloc[wd_sec_pos]["sic4"].fillna("0000").astype(str).tolist()

    # --- 4. Native German Handelsregister SMEs ---
    print(f"\n=== BENCHMARK 4: GERMAN HANDELSREGISTER NACE-4 (split={split}) ===", flush=True)
    hr_texts = hr_df["corporate_purpose"].astype(str).tolist()
    q_hr_idx = np.flatnonzero((hr_df["split"] == split).to_numpy())
    d_hr = encode_texts(model, tok, hr_texts, pooling=preset.pooling, prefix=preset.doc_prefix, max_length=384, batch_size=args.batch_size * 3, device=dev, label="de_hr/docs")
    q_hr = encode_texts(model, tok, [hr_texts[i] for i in q_hr_idx], pooling=preset.pooling, prefix=preset.query_prefix, max_length=384, batch_size=args.batch_size * 3, device=dev, label="de_hr/q")

    results_by_dim: dict[str, Any] = {}
    for dim in dims:
        dr_n = slice_norm(d_sec_raw, dim)
        qr_n = slice_norm(q_sec_raw, dim)
        dg_n = slice_norm(d_sec_gem, dim)
        qg_n = slice_norm(q_sec_gem, dim)
        # Multi-view fusion (Raw + Gemma)
        df_n = slice_norm(dr_n + dg_n, dim)
        qf_n = slice_norm(qr_n + qg_n, dim)

        b1_raw_all = eval_peer_set_retrieval(qr_n, dr_n, q_sec_ciks, sec_ciks, q_sec_sic4, sec_sic4, peers_dir, dev)
        b1_raw_xsic = eval_peer_set_retrieval(qr_n, dr_n, q_sec_ciks, sec_ciks, q_sec_sic4, sec_sic4, peers_dir, dev, cross_sic_only=True)
        b1_raw_mut = eval_peer_set_retrieval(qr_n, dr_n, q_sec_ciks, sec_ciks, q_sec_sic4, sec_sic4, peers_mut, dev)

        b1_gem_all = eval_peer_set_retrieval(qg_n, dg_n, q_sec_ciks, sec_ciks, q_sec_sic4, sec_sic4, peers_dir, dev)
        b1_gem_xsic = eval_peer_set_retrieval(qg_n, dg_n, q_sec_ciks, sec_ciks, q_sec_sic4, sec_sic4, peers_dir, dev, cross_sic_only=True)
        b1_xform = eval_peer_set_retrieval(qg_n, dr_n, q_sec_ciks, sec_ciks, q_sec_sic4, sec_sic4, peers_dir, dev)
        b1_mv_all = eval_peer_set_retrieval(qf_n, df_n, q_sec_ciks, sec_ciks, q_sec_sic4, sec_sic4, peers_dir, dev)

        b2_ex = eval_hierarchy_retrieval(
            slice_norm(q_ex, dim),
            slice_norm(d_ex, dim),
            q_ex_idx,
            ex_df["naics6"].astype(str).to_numpy(),
            ex_df["naics4"].astype(str).to_numpy(),
            ex_df["naics2"].astype(str).to_numpy(),
            dev,
        )

        qwd_n = slice_norm(q_wd_de, dim)
        dwd_n = slice_norm(d_wd_en, dim)
        b3_align = eval_parallel_de_en(qwd_n, dwd_n, dev)
        b3_de_to_en_def14a = (
            eval_peer_set_retrieval(qwd_n[wd_sec_pos], dr_n, wd_sec_ciks, sec_ciks, wd_sec_sics, sec_sic4, peers_dir, dev)
            if len(wd_sec_pos) > 0
            else {"n_queries": 0}
        )

        b4_hr = eval_hierarchy_retrieval(
            slice_norm(q_hr, dim),
            slice_norm(d_hr, dim),
            q_hr_idx,
            hr_df["nace4"].astype(str).to_numpy(),
            hr_df["nace4"].astype(str).str[:3].to_numpy(),
            hr_df["nace2"].astype(str).to_numpy(),
            dev,
        )

        b5_eq = None
        if args.returns_parquet and args.returns_parquet.exists():
            b5_eq = {
                "raw_10k": eval_equity_return_corr(qr_n, dr_n, q_sec_ciks, sec_ciks, args.returns_parquet, dev),
                "gemma_profile": eval_equity_return_corr(qg_n, dg_n, q_sec_ciks, sec_ciks, args.returns_parquet, dev),
            }

        results_by_dim[str(dim)] = {
            "def14a_raw_all": b1_raw_all,
            "def14a_raw_cross_sic": b1_raw_xsic,
            "def14a_raw_mutual": b1_raw_mut,
            "def14a_gemma_all": b1_gem_all,
            "def14a_gemma_cross_sic": b1_gem_xsic,
            "def14a_cross_format_gemma_to_raw": b1_xform,
            "def14a_multiview_fusion": b1_mv_all,
            "exionaics_short": b2_ex,
            "crosslingual_de_en_parallel": b3_align,
            "crosslingual_de_to_en_def14a": b3_de_to_en_def14a,
            "de_handelsregister_nace4": b4_hr,
            "equity_return_validation": b5_eq,
        }
        print(
            f"\n[SUMMARY d={dim:4d}] DEF14A Raw={b1_raw_all['NDCG@10']:5.2f} (X-SIC={b1_raw_xsic['NDCG@10']:5.2f}) | "
            f"Gemma={b1_gem_all['NDCG@10']:5.2f} | X-Fmt={b1_xform['NDCG@10']:5.2f} | MV={b1_mv_all['NDCG@10']:5.2f} | "
            f"ExioNAICS={b2_ex['NDCG@10_graded']:5.2f} | DE->EN R@1={b3_align['R@1']:5.2f}% | "
            f"DE->DEF14A={b3_de_to_en_def14a.get('NDCG@10', 0):5.2f} | DE-HR={b4_hr['NDCG@10_graded']:5.2f}",
            flush=True,
        )

    payload = {
        "preset": args.preset,
        "hf_id": preset.hf_id,
        "adapter": str(args.adapter) if args.adapter else None,
        "split": split,
        "results_by_dim": results_by_dim,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2))
    print(f"\n=== EVALUATION COMPLETE -> {args.out_json} ===", flush=True)


if __name__ == "__main__":
    main()
