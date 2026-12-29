#!/usr/bin/env python3
"""Evaluate cached OpenAI text-embedding-3-large (512d/1024d/3072d) and
text-embedding-3-small (512d/1024d/1536d) across ALL four CompanySim benchmark suites,
with exact paired significance tests against CompanySim-N (1024d) on identical cohorts.

Saves:
  $COMPANYSIM_DATA_ROOT/artifacts/benchmarks/public_firms/openai_embedding_benchmark.json
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse, stats

REPO_ROOT = Path(__file__).resolve().parent.parent
T18_ROOT = Path(os.environ.get("COMPANYSIM_DATA_ROOT", "."))
BENCH_DIR = T18_ROOT / "data/benchmarks"
PUB_DIR = T18_ROOT / "data/public_benchmarks"
PE_DIR = PUB_DIR / "pe_applications"
RAW_IB = T18_ROOT / "data/raw/industrybench"
PF_CACHE_DIR = T18_ROOT / "artifacts/public_firm_cache"
OA_CACHE_DIR = T18_ROOT / "artifacts/openai_cache"
OUT_DIR = T18_ROOT / "artifacts/benchmarks/public_firms"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


eval15 = _load_mod("eval15", REPO_ROOT / "scripts/15_eval_public_firm_benchmarks.py")
audit23 = _load_mod("audit23", REPO_ROOT / "scripts/23_tier2_econometrics_and_commonsupport.py")

PE_SECTOR_TO_SIC2: dict[str, set[str]] = {
    "IT-Services und Software": {"73", "35", "36", "48", "87"},
    "Healthcare": {"28", "38", "80", "50", "51"},
    "Industrie und IndustryTech": {"33", "34", "35", "36", "37", "38", "28", "30"},
    "Umwelt, Energie und Infrastruktur": {"15", "16", "17", "48", "49", "35", "36", "13"},
    "Business Services": {"73", "87", "42", "47", "50", "30", "26", "72"},
    "Engineering": {"34", "35", "36", "37", "38", "87"},
    "Infrastructure": {"15", "16", "17", "24", "32", "34", "35", "36", "48", "49"},
    "Materials Solutions": {"28", "30", "32", "33", "34", "35", "38"},
}


def slice_norm(arr: np.ndarray, dim: int) -> np.ndarray:
    sub = arr[:, :dim].astype(np.float32, copy=False)
    return sub / np.maximum(np.linalg.norm(sub, axis=1, keepdims=True), 1e-12)


def eval_peer_set_np(
    q_emb: np.ndarray,
    d_emb: np.ndarray,
    q_ciks: list[str],
    d_ciks: list[str],
    q_sic4: list[str],
    d_sic4: list[str],
    peers_by_cik: dict[str, set[str]],
    *,
    cross_sic_only: bool = False,
    cand_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    d_map = {c: i for i, c in enumerate(d_ciks)}
    disc10 = np.array([1.0 / math.log2(r + 2) for r in range(10)], dtype=np.float64)
    scores = q_emb @ d_emb.T
    if cand_mask is not None:
        scores[:, ~cand_mask] = -1e9
    ndcg10s, r10s, mrrs, hits = [], [], [], []
    per_q: dict[str, float] = {}
    for qi, (qc, qs) in enumerate(zip(q_ciks, q_sic4)):
        if qc in d_map:
            scores[qi, d_map[qc]] = -1e9
        rel = {
            d_map[pc]
            for pc in peers_by_cik.get(qc, set())
            if pc in d_map
            and pc != qc
            and (cand_mask is None or bool(cand_mask[d_map[pc]]))
            and (not cross_sic_only or d_sic4[d_map[pc]] != qs)
        }
        if not rel:
            continue
        order = np.argsort(-scores[qi])
        top10 = order[:10]
        h10 = np.array([1.0 if int(x) in rel else 0.0 for x in top10], dtype=np.float64)
        n_rel = len(rel)
        dcg = float((h10 * disc10).sum())
        idcg = float(disc10[: min(10, n_rel)].sum())
        nd = dcg / idcg if idcg > 0 else 0.0
        ndcg10s.append(nd)
        per_q[qc] = nd
        r10s.append(float(h10.sum()) / min(10, n_rel))
        # Exact rank of first relevant peer for MRR & Hit@10
        r1 = next((idx + 1 for idx, x in enumerate(order) if int(x) in rel), len(order))
        mrrs.append(1.0 / r1)
        hits.append(1.0 if r1 <= 10 else 0.0)
    return {
        "n_queries": len(ndcg10s),
        "NDCG@10": round(100.0 * float(np.mean(ndcg10s)), 2) if ndcg10s else 0.0,
        "MRR": round(100.0 * float(np.mean(mrrs)), 2) if mrrs else 0.0,
        "Hit@10": round(100.0 * float(np.mean(hits)), 2) if hits else 0.0,
        "R@10": round(100.0 * float(np.mean(r10s)), 2) if r10s else 0.0,
        "_per_q": per_q,
    }


def eval_hierarchy_np(
    q_emb: np.ndarray,
    d_emb: np.ndarray,
    q_indices: np.ndarray,
    fine_codes: np.ndarray,
    mid_codes: np.ndarray,
    coarse_codes: np.ndarray,
) -> dict[str, Any]:
    cf = pd.Series(fine_codes).value_counts().to_dict()
    cm = pd.Series(mid_codes).value_counts().to_dict()
    cc = pd.Series(coarse_codes).value_counts().to_dict()
    disc10 = np.array([1.0 / math.log2(r + 2) for r in range(10)], dtype=np.float64)
    ndcg10s, mrrs, hits = [], [], []
    bs = 512
    for s in range(0, len(q_indices), bs):
        q_idx_b = q_indices[s : s + bs]
        scores = q_emb[s : s + bs] @ d_emb.T
        for r_i, doc_i in enumerate(q_idx_b):
            scores[r_i, doc_i] = -1e9
        top10_part = np.argpartition(-scores, 10, axis=1)[:, :10]
        for r_i, qi in enumerate(q_idx_b):
            qf, qm, qc = fine_codes[qi], mid_codes[qi], coarse_codes[qi]
            pos_f = cf[qf] - 1
            if pos_f <= 0:
                continue
            cand10 = top10_part[r_i]
            top10 = cand10[np.argsort(-scores[r_i, cand10])]
            isf = fine_codes[top10] == qf
            ism = mid_codes[top10] == qm
            isc = coarse_codes[top10] == qc
            gains = np.where(isf, 3.0, np.where(ism, 2.0, np.where(isc, 1.0, 0.0)))
            dcg = float(((2.0**gains - 1.0) * disc10).sum())
            nf = min(10, max(0, cf[qf] - 1))
            nm = min(10 - nf, max(0, cm[qm] - cf[qf]))
            nc = min(10 - nf - nm, max(0, cc[qc] - cm[qm]))
            ideal = np.array([3.0] * nf + [2.0] * nm + [1.0] * nc + [0.0] * (10 - nf - nm - nc))
            idcg = float(((2.0**ideal - 1.0) * disc10).sum())
            ndcg10s.append(dcg / idcg if idcg > 0 else 0.0)
            hits.append(1.0 if isf.any() else 0.0)
            if isf.any():
                mrrs.append(1.0 / (int(np.flatnonzero(isf)[0]) + 1))
            else:
                # exact rank only when not in top-10
                full_order = np.argsort(-scores[r_i])
                r1 = int(np.flatnonzero(fine_codes[full_order] == qf)[0]) + 1
                mrrs.append(1.0 / r1)
    return {
        "n_queries": len(ndcg10s),
        "NDCG@10_graded": round(100.0 * float(np.mean(ndcg10s)), 2),
        "MRR": round(100.0 * float(np.mean(mrrs)), 2),
        "Hit@10": round(100.0 * float(np.mean(hits)), 2),
    }


def eval_parallel_de_en_np(de_emb: np.ndarray, en_emb: np.ndarray) -> dict[str, Any]:
    scores = de_emb @ en_emb.T
    ranks = []
    for i in range(scores.shape[0]):
        s_i = scores[i, i]
        r = int((scores[i] > s_i).sum()) + 1
        ranks.append(r)
    r_arr = np.array(ranks)
    return {
        "n_pairs": len(ranks),
        "R@1": round(100.0 * float((r_arr == 1).mean()), 2),
        "R@5": round(100.0 * float((r_arr <= 5).mean()), 2),
        "MRR": round(100.0 * float((1.0 / r_arr).mean()), 2),
    }


def paired_t_boot(a: np.ndarray, b: np.ndarray, scale: float = 100.0, n_boot: int = 5000, seed: int = 42) -> dict[str, Any]:
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    diff = (a - b) * scale
    n = len(diff)
    t_st, p_val = stats.ttest_rel(a, b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "n": int(n),
        "a": round(float(a.mean() * scale), 2),
        "b": round(float(b.mean() * scale), 2),
        "delta": round(float(diff.mean()), 2),
        "ci95": [round(float(lo), 2), round(float(hi), 2)],
        "t": round(float(t_st), 2),
        "p": float(p_val),
    }


def block_boot_corr_diff_min12(
    nb_a: dict[int, list[int]],
    nb_b: dict[int, list[int]],
    R: np.ndarray,
    common_q: list[int],
    n_boot: int = 10000,
    block_len: int = 3,
    seed: int = 42,
) -> dict[str, Any]:
    """Exact 10,000-draw circular block-3 bootstrap matching Tier-2 Round-3 reconciliation (min_obs=12)."""
    T = R.shape[1]
    rng = np.random.default_rng(seed)

    def pack(nb: dict[int, list[int]]):
        q_ids, p_ids, f_pos = [], [], []
        for pos, qi in enumerate(common_q):
            for pi in nb[qi]:
                q_ids.append(qi)
                p_ids.append(pi)
                f_pos.append(pos)
        return np.array(q_ids, dtype=np.int32), np.array(p_ids, dtype=np.int32), np.array(f_pos, dtype=np.int32)

    qa, pa, fa = pack(nb_a)
    qb, pb, fb = pack(nb_b)
    nf = len(common_q)

    def mean_corr(X: np.ndarray, q_idx: np.ndarray, p_idx: np.ndarray, f_pos: np.ndarray) -> float:
        A, B = X[q_idx], X[p_idx]
        ok = np.isfinite(A) & np.isfinite(B)
        cnt = ok.sum(axis=1)
        A0 = np.where(ok, A, 0.0)
        B0 = np.where(ok, B, 0.0)
        denom = np.maximum(cnt, 1)
        da = np.where(ok, A0 - A0.sum(axis=1, keepdims=True) / denom[:, None], 0.0)
        db = np.where(ok, B0 - B0.sum(axis=1, keepdims=True) / denom[:, None], 0.0)
        va = (da * da).sum(axis=1)
        vb = (db * db).sum(axis=1)
        cov = (da * db).sum(axis=1)
        valid = (cnt >= 12) & (va > 1e-12) & (vb > 1e-12)
        corrs = np.where(valid, cov / np.sqrt(np.maximum(va * vb, 1e-24)), 0.0)
        f_sum = np.bincount(f_pos, weights=corrs, minlength=nf)
        f_cnt = np.bincount(f_pos, weights=valid.astype(np.float64), minlength=nf)
        ok_f = f_cnt > 0
        return float(np.mean(f_sum[ok_f] / f_cnt[ok_f])) if ok_f.any() else 0.0

    obs_a = mean_corr(R, qa, pa, fa)
    obs_b = mean_corr(R, qb, pb, fb)
    obs_diff = obs_a - obs_b
    diffs = np.empty(n_boot, dtype=np.float64)
    n_blocks = math.ceil(T / block_len)
    for b in range(n_boot):
        starts = rng.integers(0, T, size=n_blocks)
        t_idx = np.concatenate([(np.arange(s, s + block_len) % T) for s in starts])[:T]
        Rb = R[:, t_idx]
        diffs[b] = mean_corr(Rb, qa, pa, fa) - mean_corr(Rb, qb, pb, fb)
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    cross = int(np.sum(diffs <= 0.0)) if obs_diff >= 0 else int(np.sum(diffs >= 0.0))
    p_plus1 = float(2.0 * (cross + 1) / (n_boot + 1))
    return {
        "n_firms": nf,
        "a": round(100.0 * obs_a, 2),
        "b": round(100.0 * obs_b, 2),
        "delta": round(100.0 * obs_diff, 2),
        "ci95": [round(100.0 * float(lo), 2), round(100.0 * float(hi), 2)],
        "cross_zero": cross,
        "n_boot": n_boot,
        "p_boot_plus1": round(min(1.0, p_plus1), 5),
    }


def main() -> None:
    t0 = time.time()
    print("=== EVALUATING OPENAI EMBEDDINGS ACROSS ALL FOUR COMPANYSIM SUITES ===", flush=True)

    # Load frozen benchmark tables
    sec_df = pd.read_parquet(BENCH_DIR / "eval_sec_corpus.parquet")
    edges_df = pd.read_parquet(BENCH_DIR / "eval_def14a_edges.parquet")
    wd_df = pd.read_parquet(BENCH_DIR / "eval_wikidata_de_en.parquet")
    ex_df = pd.read_parquet(BENCH_DIR / "eval_exionaics.parquet")
    hr_df = pd.read_parquet(BENCH_DIR / "eval_de_handelsregister.parquet")

    n = len(sec_df)
    ciks = sec_df["cik"].astype(str).str.zfill(10).tolist()
    cik_to_idx = {c: i for i, c in enumerate(ciks)}
    sic4 = sec_df["sic4"].fillna("").astype(str).to_numpy()
    sic2 = sec_df["sic2"].fillna("").astype(str).str.zfill(2).to_numpy()
    groups = sec_df["corporate_group_id"].fillna("").astype(str).to_numpy()
    splits = sec_df["split"].astype(str).to_numpy()
    test_mask = splits == "test"
    test_idx = np.flatnonzero(test_mask)

    peers_dir: dict[str, set[str]] = {}
    for s, t in zip(edges_df["source_cik"].astype(str), edges_df["target_cik"].astype(str)):
        peers_dir.setdefault(s, set()).add(t)
    peers_mut = {s: {t for t in ts if s in peers_dir.get(t, set())} for s, ts in peers_dir.items()}
    peers_mut = {k: v for k, v in peers_mut.items() if v}

    # Load cached OpenAI + CompanySim-N reference embeddings
    oa_pf = {
        "openai_3_large": np.load(PF_CACHE_DIR / "openai_3_large.npz"),
        "openai_3_small": np.load(PF_CACHE_DIR / "openai_3_small.npz"),
    }
    oa_ex = {
        "openai_3_large": np.load(OA_CACHE_DIR / "openai_3_large_extra.npz"),
        "openai_3_small": np.load(OA_CACHE_DIR / "openai_3_small_extra.npz"),
    }
    a5_pf = np.load(PF_CACHE_DIR / "A5_nemotron3_8b.npz")

    # Model configs to evaluate
    eval_configs = [
        ("OpenAI-3-S (512d)", "openai_3_small", 512),
        ("OpenAI-3-S (1024d)", "openai_3_small", 1024),
        ("OpenAI-3-S (1536d)", "openai_3_small", 1536),
        ("OpenAI-3-L (512d)", "openai_3_large", 512),
        ("OpenAI-3-L (1024d)", "openai_3_large", 1024),
        ("OpenAI-3-L (3072d)", "openai_3_large", 3072),
    ]

    report: dict[str, Any] = {
        "caching_summary": json.loads((OA_CACHE_DIR / "openai_caching_summary.json").read_text()),
        "suite1_core_retrieval": {},
        "suite2_capital_markets": {},
        "suite3_external_benchmarks": {},
        "suite4_private_equity": {},
        "paired_sigtests_vs_CompanySimN_1024d": {},
    }

    # =========================================================================
    # SUITE 1: CORE RETRIEVAL (Table 3)
    # =========================================================================
    print("\n--- SUITE 1: CORE RETRIEVAL (Table 3) ---", flush=True)
    q_sec_ciks = [ciks[i] for i in test_idx]
    q_sec_sic4 = [sic4[i] for i in test_idx]
    q_ex_idx = np.flatnonzero((ex_df["split"] == "test").to_numpy())
    q_hr_idx = np.flatnonzero((hr_df["split"] == "test").to_numpy())

    wd_test = wd_df[wd_df["split"] == "test"].reset_index(drop=True)
    wd_sec_mask = wd_test["cik"].astype(str).isin(set(peers_dir.keys())).to_numpy()
    wd_sec_pos = np.flatnonzero(wd_sec_mask)
    wd_sec_ciks = wd_test.iloc[wd_sec_pos]["cik"].astype(str).tolist()
    wd_sec_sics = wd_test.iloc[wd_sec_pos]["sic4"].fillna("0000").astype(str).tolist()

    # Exact paired dedup SEC-test masked DE/EN subset (matching N=116 in paper)
    wd_120 = wd_test[
        wd_test["cik"].astype(str).isin(set(peers_dir.keys())) & wd_test["cik"].astype(str).isin(set(cik_to_idx.keys()))
    ].reset_index(drop=True)
    seen_ck = set()
    paired_rows = []
    for row_i, ck in enumerate(wd_120["cik"].astype(str)):
        if ck not in seen_ck and splits[cik_to_idx[ck]] == "test":
            seen_ck.add(ck)
            paired_rows.append(row_i)
    paired_ciks = [str(wd_120.iloc[i]["cik"]) for i in paired_rows]
    paired_sics = [str(wd_120.iloc[i]["sic4"] or "0000") for i in paired_rows]

    for lbl, mkey, dim in eval_configs:
        zpf, zex = oa_pf[mkey], oa_ex[mkey]
        dr = slice_norm(zpf["sec_raw_d"], dim)
        qr = dr[test_idx]
        dg = slice_norm(zpf["sec_gemma_q"], dim)
        qg = dg[test_idx]
        df_mv = slice_norm(dr + dg, dim)
        qf_mv = df_mv[test_idx]

        b_comp = eval_peer_set_np(qr, dr, q_sec_ciks, ciks, q_sec_sic4, sic4.tolist(), peers_dir)
        b_xsic = eval_peer_set_np(qr, dr, q_sec_ciks, ciks, q_sec_sic4, sic4.tolist(), peers_dir, cross_sic_only=True)
        b_mut = eval_peer_set_np(qr, dr, q_sec_ciks, ciks, q_sec_sic4, sic4.tolist(), peers_mut)
        b_t2t = eval_peer_set_np(qr, dr, q_sec_ciks, ciks, q_sec_sic4, sic4.tolist(), peers_dir, cand_mask=test_mask)
        b_prof = eval_peer_set_np(qg, dg, q_sec_ciks, ciks, q_sec_sic4, sic4.tolist(), peers_dir)
        b_xform = eval_peer_set_np(qg, dr, q_sec_ciks, ciks, q_sec_sic4, sic4.tolist(), peers_dir)
        b_mv = eval_peer_set_np(qf_mv, df_mv, q_sec_ciks, ciks, q_sec_sic4, sic4.tolist(), peers_dir)

        dex = slice_norm(zex["exio"], dim)
        b_ex = eval_hierarchy_np(
            dex[q_ex_idx], dex, q_ex_idx,
            ex_df["naics6"].astype(str).to_numpy(),
            ex_df["naics4"].astype(str).to_numpy(),
            ex_df["naics2"].astype(str).to_numpy(),
        )
        dhr = slice_norm(zex["de_hr"], dim)
        b_hr = eval_hierarchy_np(
            dhr[q_hr_idx], dhr, q_hr_idx,
            hr_df["nace4"].astype(str).to_numpy(),
            hr_df["nace4"].astype(str).str[:3].to_numpy(),
            hr_df["nace2"].astype(str).to_numpy(),
        )

        qwd_de = slice_norm(zex["wd_test_de"], dim)
        dwd_en = slice_norm(zex["wd_test_en"], dim)
        b_deen = eval_parallel_de_en_np(qwd_de, dwd_en)
        b_deus = eval_peer_set_np(qwd_de[wd_sec_pos], dr, wd_sec_ciks, ciks, wd_sec_sics, sic4.tolist(), peers_dir)

        q_dm = slice_norm(zex["wd_152_de_masked"][paired_rows], dim)
        q_em = slice_norm(zex["wd_152_en_masked"][paired_rows], dim)
        b_de_masked = eval_peer_set_np(q_dm, dr, paired_ciks, ciks, paired_sics, sic4.tolist(), peers_dir)
        b_en_masked = eval_peer_set_np(q_em, dr, paired_ciks, ciks, paired_sics, sic4.tolist(), peers_dir)

        row = {
            "Comp_NDCG10": b_comp["NDCG@10"],
            "Hit10": b_comp["Hit@10"],
            "MRR": b_comp["MRR"],
            "Mut_NDCG10": b_mut["NDCG@10"],
            "xSIC_NDCG10": b_xsic["NDCG@10"],
            "Cold_t2t_NDCG10": b_t2t["NDCG@10"],
            "Prof_NDCG10": b_prof["NDCG@10"],
            "P_to_10K_NDCG10": b_xform["NDCG@10"],
            "MV_NDCG10": b_mv["NDCG@10"],
            "Exio_NDCG10": b_ex["NDCG@10_graded"],
            "DE_to_EN_R1": b_deen["R@1"],
            "DE_to_US_NDCG10": b_deus["NDCG@10"],
            "DE_HR_NDCG10": b_hr["NDCG@10_graded"],
            "Paired_Masked_DE_NDCG10": b_de_masked["NDCG@10"],
            "Paired_Masked_EN_NDCG10": b_en_masked["NDCG@10"],
            "n_paired_masked": b_de_masked["n_queries"],
        }
        report["suite1_core_retrieval"][lbl] = row
        print(
            f"  {lbl:20s} | Comp={row['Comp_NDCG10']:5.1f} Hit10={row['Hit10']:5.1f} MRR={row['MRR']:5.1f} "
            f"Mut={row['Mut_NDCG10']:5.1f} xSIC={row['xSIC_NDCG10']:5.1f} Prof={row['Prof_NDCG10']:5.1f} "
            f"P->10K={row['P_to_10K_NDCG10']:5.1f} MV={row['MV_NDCG10']:5.1f} Exio={row['Exio_NDCG10']:5.1f} "
            f"DE->EN={row['DE_to_EN_R1']:5.1f} DE->US={row['DE_to_US_NDCG10']:5.1f} DE-HR={row['DE_HR_NDCG10']:5.1f} "
            f"| t2t={row['Cold_t2t_NDCG10']:5.1f} | mDE={row['Paired_Masked_DE_NDCG10']:5.1f} mEN={row['Paired_Masked_EN_NDCG10']:5.1f}",
            flush=True,
        )

    # =========================================================================
    # SUITE 2: PUBLIC CAPITAL MARKETS (EXACT COMMON SUPPORT FROM SCRIPT 23 & 24)
    # =========================================================================
    print("\n--- SUITE 2: CAPITAL MARKETS, VALUATION, M&A, 13F (EXACT COMMON SUPPORT) ---", flush=True)
    ff5_df = audit23.fetch_ff5_monthly()
    ret_bundle = audit23.build_factor_residual_returns(sec_df, ff5_df)
    ret_mat, ex_ret_mat, has_ret_mask, fund_metrics = eval15.prepare_returns_and_fundamentals(sec_df)

    # Market cap for SIC-4+Size & Size-Matched exact common-support reconstruction
    ret_df_raw = pd.read_parquet(PUB_DIR / "sec_monthly_returns_2019_2022.parquet")
    dec20_price: dict[str, float] = {}
    for target_ym in ("2020-12", "2021-01", "2020-11"):
        p_sub = ret_df_raw[(ret_df_raw["ym"] == target_ym) & (ret_df_raw["raw_close"] > 0)]
        for ck, pr in zip(p_sub["cik"], p_sub["raw_close"]):
            if ck not in dec20_price:
                dec20_price[ck] = float(pr)
    xbrl = pd.read_parquet(PUB_DIR / "sec_xbrl_fundamentals.parquet").set_index("cik")
    mcap_arr = np.full(n, np.nan, dtype=np.float64)
    for i, ck in enumerate(ciks):
        if ck in xbrl.index:
            sh = xbrl.loc[ck].get("shares_2020")
            pr = dec20_price.get(ck)
            if pr and pd.notna(sh) and sh > 1e4 and float(pr) * float(sh) > 1e6:
                mcap_arr[i] = float(pr) * float(sh)
    log_mcap = np.where(np.isfinite(mcap_arr) & (mcap_arr > 0), np.log(mcap_arr), np.nan)

    hp_tnic_mat, hp_tnic_cov = eval15.build_hp_matrix(PUB_DIR / "hp_tnic3_2020.parquet", cik_to_idx, n)
    hp_etnic_mat, hp_etnic_cov = eval15.build_hp_matrix(PUB_DIR / "hp_etnic3_2020.parquet", cik_to_idx, n)
    hp_both_cov = hp_tnic_cov & hp_etnic_cov
    test_hp_idx = np.array([int(i) for i in test_idx if int(i) in hp_both_cov], dtype=np.int32)

    sic4_sim = (sic4[:, None] == sic4[None, :]).astype(np.float32) * 2.0 - 1.0
    sic4_sim[sic4 == "", :] = -1.0
    sic4_sim[:, sic4 == ""] = -1.0
    size_sim, sic_size_sim = audit23.build_size_and_sic_size_sims(sec_df, mcap_arr)

    # Reference similarity matrices needed for exact common-support intersections + paired tests vs CompanySim-N
    sim_ref: dict[str, tuple[np.ndarray, float | None]] = {
        "SIC-4 (exact)": (sic4_sim, 0.0),
        "Size-Matched": (size_sim, -1e5),
        "SIC-4 + Size": (sic_size_sim, 50.0),
        "HP TNIC-3": (hp_tnic_mat, 0.0),
        "HP ETNIC-3": (hp_etnic_mat, 0.0),
        "CompanySim-N (1024d)": (
            (slice_norm(a5_pf["sec_raw_q"], 1024) @ slice_norm(a5_pf["sec_raw_d"], 1024).T).astype(np.float32),
            None,
        ),
    }
    for lbl, mkey, dim in eval_configs:
        z = oa_pf[mkey]
        E = slice_norm(z["sec_raw_d"], dim)
        sim_ref[lbl] = ((E @ E.T).astype(np.float32), None)
    # Also Anonymized Gemma->Gemma for OpenAI-3-L (1024d and 3072d)
    for lbl, mkey, dim in [("OpenAI-3-L Gemma (1024d)", "openai_3_large", 1024), ("OpenAI-3-L Gemma (3072d)", "openai_3_large", 3072)]:
        G = slice_norm(oa_pf[mkey]["sec_gemma_q"], dim)
        sim_ref[lbl] = ((G @ G.T).astype(np.float32), None)

    eval_labels_s2 = [x[0] for x in eval_configs] + ["OpenAI-3-L Gemma (1024d)", "OpenAI-3-L Gemma (3072d)", "CompanySim-N (1024d)"]

    # --- B1: Returns (exact common_b1_q N=312 & common_b1_ff_q N=286) ---
    q_ret_hp = test_hp_idx[has_ret_mask[test_hp_idx]]
    nb10_ret: dict[str, dict[int, list[int]]] = {}
    for mname, (smat, smin) in sim_ref.items():
        ms = -1e8 if smin is None else smin
        nb10_ret[mname] = eval15.get_topk_neighbors(smat, q_ret_hp, has_ret_mask, groups, k=10, min_score=ms)
    common_b1_q = sorted([
        int(qi) for qi in q_ret_hp
        if len(nb10_ret["SIC-4 (exact)"][int(qi)]) >= 3
        and len(nb10_ret["SIC-4 + Size"][int(qi)]) >= 3
        and len(nb10_ret["HP TNIC-3"][int(qi)]) >= 3
        and len(nb10_ret["HP ETNIC-3"][int(qi)]) >= 3
    ])
    common_b1_ff_q = [qi for qi in common_b1_q if ret_bundle["has_ff_pre"][qi]]
    print(f"  [B1 exact common support] EW N={len(common_b1_q)} | FF5 N={len(common_b1_ff_q)}", flush=True)

    b1_out = {}
    for lbl in eval_labels_s2:
        nb_c = {qi: nb10_ret[lbl][qi] for qi in common_b1_q}
        nb_ff = {qi: nb10_ret[lbl][qi] for qi in common_b1_ff_q}
        c_ew = audit23.compute_pairwise_corr_panel(nb_c, ex_ret_mat, min_obs=12)
        c_ff5 = audit23.compute_pairwise_corr_panel(nb_ff, ret_bundle["ff5_post"], min_obs=12)
        r2_s = audit23.monthly_r2_series(nb_c, ret_mat, common_b1_q)
        r2_ff5 = audit23.monthly_r2_series(nb_ff, ret_bundle["ff5_post"], common_b1_ff_q)
        b1_out[lbl] = {
            "n_ew": len(c_ew),
            "n_ff5": len(c_ff5),
            "ew_corr": round(100.0 * float(np.mean(list(c_ew.values()))), 2),
            "ff5_corr": round(100.0 * float(np.mean(list(c_ff5.values()))), 2),
            "raw_mo_r2": round(100.0 * float(np.nanmean(r2_s)), 2),
            "ff5_mo_r2": round(100.0 * float(np.nanmean(r2_ff5)), 2),
        }

    # --- B2: EV/Sales (N=226), P/B (N=251), Operating Fundamentals ---
    b2_out: dict[str, dict[str, Any]] = {lbl: {} for lbl in eval_labels_s2}
    ev_preds_store: dict[str, dict[int, float]] = {}
    ev_common_q: list[int] = []
    ev_vals_arr = fund_metrics["log_EV_Sales"]
    for mname in ["log_EV_Sales", "log_PB", "Gross_Margin", "Op_Margin", "ROA", "RnD_Sales", "Rev_Growth_2021"]:
        vals = fund_metrics[mname]
        valid_mask = np.isfinite(vals)
        q_valid_hp = test_hp_idx[valid_mask[test_hp_idx]]
        preds: dict[str, dict[int, float]] = {}
        for mkey_s in ["SIC-4 (exact)", "Size-Matched", "SIC-4 + Size", "HP TNIC-3", "HP ETNIC-3"] + eval_labels_s2:
            smat, smin = sim_ref[mkey_s]
            ms = -1e8 if smin is None else smin
            nb = eval15.get_topk_neighbors(smat, q_valid_hp, valid_mask, groups, k=10, min_score=ms)
            preds[mkey_s] = {qi: float(np.median(vals[ps])) for qi, ps in nb.items() if len(ps) >= 3}
        common_set = (
            set(preds["SIC-4 (exact)"])
            & set(preds["SIC-4 + Size"])
            & set(preds["HP TNIC-3"])
            & set(preds["HP ETNIC-3"])
            & set(preds["CompanySim-N (1024d)"])
        )
        if mname.startswith("log_"):
            common_set &= set(preds["Size-Matched"])
        cq = sorted(common_set)
        if mname == "log_EV_Sales":
            ev_common_q = cq
            ev_preds_store = preds
        yt = np.array([vals[i] for i in cq], dtype=np.float64)
        sst = float(np.sum((yt - yt.mean()) ** 2))
        for lbl in eval_labels_s2:
            yp = np.array([preds[lbl][i] for i in cq], dtype=np.float64)
            cc = float(np.corrcoef(yp, yt)[0, 1])
            r2_p = cc * cc
            r2_oos = 1.0 - float(np.sum((yt - yp) ** 2)) / sst
            ent = {"n": len(cq), "R2_pearson": round(100.0 * r2_p, 2), "R2_oos": round(100.0 * r2_oos, 2)}
            if mname.startswith("log_"):
                ot, op = np.exp(yt), np.exp(yp)
                ent["MdAPE"] = round(100.0 * float(np.median(np.abs(op - ot) / np.maximum(ot, 1e-8))), 2)
            b2_out[lbl][mname] = ent

    # --- B4: M&A Fairness Opinions (N=120 / 106 HP / 71 cold-start t->t + LBOs N=23 test / N=101 all) ---
    fo_e = pd.read_parquet(PUB_DIR / "defm14a_fairness_opinion_edges.parquet")
    fo_in = fo_e[fo_e["in_10k_both"]]
    fo_peers_all: dict[int, set[int]] = defaultdict(set)
    for row in fo_in.itertuples(index=False):
        s_i = cik_to_idx.get(str(row.source_cik).zfill(10))
        t_i = cik_to_idx.get(str(row.target_cik).zfill(10))
        if s_i is not None and t_i is not None and s_i != t_i:
            fo_peers_all[s_i].add(t_i)
    fo_test_q = sorted([int(i) for i in test_idx if len(fo_peers_all.get(int(i), set())) > 0])
    fo_test_hp_q = [i for i in fo_test_q if i in hp_both_cov]

    # LBO classification checkpoint from script 32
    lbo_ciks = set()
    lbo_ckpt = PE_DIR / "fo_pe_classification_ckpt.jsonl"
    if lbo_ckpt.exists():
        for ln in lbo_ckpt.read_text().splitlines():
            if ln.strip():
                rec = json.loads(ln)
                if rec.get("deal_type") == "pe_buyout":
                    lbo_ciks.add(str(rec["cik"]).zfill(10))
    fo_lbo_all_q = sorted([i for i in fo_peers_all if ciks[i] in lbo_ciks])
    fo_lbo_test_q = [i for i in fo_lbo_all_q if splits[i] == "test"]

    def score_ma_dict(smat: np.ndarray, q_list: list[int], cand_m: np.ndarray | None = None) -> dict[int, float]:
        disc10 = np.array([1.0 / math.log2(r + 2) for r in range(10)], dtype=np.float64)
        out = {}
        for qi in q_list:
            rel = {p for p in fo_peers_all[qi] if (cand_m is None or bool(cand_m[p]))}
            if not rel:
                continue
            sc = smat[qi].copy()
            sc[qi] = -1e9
            if cand_m is not None:
                sc[~cand_m] = -1e9
            top10 = np.argpartition(-sc, 10)[:10]
            top10 = top10[np.argsort(-sc[top10])]
            h10 = np.array([1.0 if int(x) in rel else 0.0 for x in top10], dtype=np.float64)
            idcg = float(disc10[: min(10, len(rel))].sum())
            out[qi] = float((h10 * disc10).sum()) / idcg if idcg > 0 else 0.0
        return out

    b4_out = {}
    ma_per_q_store: dict[str, dict[int, float]] = {}
    for lbl in eval_labels_s2:
        sm = sim_ref[lbl][0]
        d_all = score_ma_dict(sm, fo_test_q)
        d_hp = score_ma_dict(sm, fo_test_hp_q)
        d_t2t = score_ma_dict(sm, fo_test_q, cand_m=test_mask)
        d_lbo_t = score_ma_dict(sm, fo_lbo_test_q)
        d_lbo_a = score_ma_dict(sm, fo_lbo_all_q)
        ma_per_q_store[lbl] = d_all
        b4_out[lbl] = {
            "test_120": round(100.0 * float(np.mean(list(d_all.values()))), 2),
            "test_106_hp": round(100.0 * float(np.mean(list(d_hp.values()))), 2),
            "test_cold_t2t": round(100.0 * float(np.mean(list(d_t2t.values()))), 2),
            "n_t2t": len(d_t2t),
            "lbo_test_23": round(100.0 * float(np.mean(list(d_lbo_t.values()))), 2) if d_lbo_t else 0.0,
            "n_lbo_test": len(d_lbo_t),
            "lbo_all_101": round(100.0 * float(np.mean(list(d_lbo_a.values()))), 2) if d_lbo_a else 0.0,
            "n_lbo_all": len(d_lbo_a),
        }

    # --- B5: Form 13F Co-Holdings (exact common_13f_q N=397, Full / <=500 / <=250) ---
    h13f_mat = sparse.load_npz(PUB_DIR / "sec_13f_holdings_matrix.npz")
    h13f_ciks = json.loads((PUB_DIR / "sec_13f_ciks.json").read_text())["ciks"]
    h13f_map = {c: i for i, c in enumerate(h13f_ciks)}
    h13f_mat = h13f_mat[[h13f_map[c] for c in ciks]].tocsr()
    col_nnz = np.diff(h13f_mat.tocsc().indptr)

    def filter_13f(mat_csr: sparse.csr_matrix, max_b: int) -> sparse.csr_matrix:
        keep = np.flatnonzero(col_nnz <= max_b)
        sub = mat_csr[:, keep].tocsr()
        rn = np.sqrt(np.asarray(sub.multiply(sub).sum(axis=1)).ravel())
        rn[rn == 0] = 1.0
        return (sparse.diags(1.0 / rn) @ sub).tocsr().astype(np.float32)

    h13f_500 = filter_13f(h13f_mat, 500)
    h13f_250 = filter_13f(h13f_mat, 250)
    active_mask = np.diff(h13f_mat.indptr) >= 15
    q_13f_hp = test_hp_idx[active_mask[test_hp_idx]]
    cand_active = np.flatnonzero(active_mask)
    disc10 = np.array([1.0 / math.log2(r + 2) for r in range(10)], dtype=np.float64)

    def precompute_13f_gt(hmat: sparse.csr_matrix, q_arr: np.ndarray) -> dict[int, tuple[np.ndarray, float]]:
        gt_all = (hmat[q_arr] @ hmat.T).toarray()
        cache: dict[int, tuple[np.ndarray, float]] = {}
        for pos, qi in enumerate(q_arr):
            gt = gt_all[pos].copy()
            gt[int(qi)] = -1.0
            gt[groups == groups[int(qi)]] = -1.0
            ideal = np.sort(np.maximum(gt[cand_active], 0.0))[::-1][:10]
            idcg = float((ideal * disc10[: len(ideal)]).sum())
            cache[int(qi)] = (gt, idcg)
        return cache

    def score_13f(smat: np.ndarray, smin: float | None, gt_cache: dict[int, tuple[np.ndarray, float]], q_arr: np.ndarray) -> dict[int, float]:
        ms = -1e8 if smin is None else smin
        nb10 = eval15.get_topk_neighbors(smat, q_arr, active_mask, groups, k=10, min_score=ms)
        out = {}
        for qi in q_arr:
            peers = nb10.get(int(qi), [])
            if len(peers) < 3:
                continue
            gt, idcg = gt_cache[int(qi)]
            if idcg > 1e-8:
                ps = np.maximum(gt[peers], 0.0)
                out[int(qi)] = float((ps * disc10[: len(ps)]).sum()) / idcg
        return out

    gt_13f_full = precompute_13f_gt(h13f_mat, q_13f_hp)
    ref_13f_full = {m: score_13f(sim_ref[m][0], sim_ref[m][1], gt_13f_full, q_13f_hp) for m in ["SIC-4 (exact)", "SIC-4 + Size", "HP TNIC-3", "HP ETNIC-3", "CompanySim-N (1024d)"]}
    common_13f_q = np.array(sorted(set.intersection(*[set(v.keys()) for v in ref_13f_full.values()])), dtype=np.int32)
    gt_13f_500 = precompute_13f_gt(h13f_500, common_13f_q)
    gt_13f_250 = precompute_13f_gt(h13f_250, common_13f_q)

    b5_out = {}
    s13f_full_store: dict[str, dict[int, float]] = {}
    s13f_250_store: dict[str, dict[int, float]] = {}
    for lbl in eval_labels_s2:
        sf = score_13f(sim_ref[lbl][0], None, gt_13f_full, common_13f_q)
        s5 = score_13f(sim_ref[lbl][0], None, gt_13f_500, common_13f_q)
        s2 = score_13f(sim_ref[lbl][0], None, gt_13f_250, common_13f_q)
        s13f_full_store[lbl] = sf
        s13f_250_store[lbl] = s2
        b5_out[lbl] = {
            "n": len(sf),
            "full": round(100.0 * float(np.mean(list(sf.values()))), 2),
            "le500": round(100.0 * float(np.mean(list(s5.values()))), 2),
            "le250": round(100.0 * float(np.mean(list(s2.values()))), 2),
        }

    for lbl in eval_labels_s2:
        report["suite2_capital_markets"][lbl] = {
            "returns": b1_out[lbl],
            "xbrl": b2_out[lbl],
            "ma_fairness": b4_out[lbl],
            "form_13f": b5_out[lbl],
        }
        ev_d = b2_out[lbl]["log_EV_Sales"]
        pb_d = b2_out[lbl]["log_PB"]
        print(
            f"  {lbl:25s} | EW={b1_out[lbl]['ew_corr']:5.1f} FF5={b1_out[lbl]['ff5_corr']:5.1f} MoR2={b1_out[lbl]['raw_mo_r2']:4.1f} | "
            f"EV/S={ev_d['R2_oos']:5.1f} (MdAPE={ev_d['MdAPE']:4.1f}) P/B={pb_d['R2_oos']:4.1f} | "
            f"M&A={b4_out[lbl]['test_120']:4.1f}/{b4_out[lbl]['test_106_hp']:4.1f}/{b4_out[lbl]['test_cold_t2t']:4.1f} (LBO={b4_out[lbl]['lbo_test_23']:4.1f}/{b4_out[lbl]['lbo_all_101']:4.1f}) | "
            f"13F={b5_out[lbl]['full']:4.1f}/{b5_out[lbl]['le500']:4.1f}/{b5_out[lbl]['le250']:4.1f}",
            flush=True,
        )

    # =========================================================================
    # SUITE 3: EXTERNAL BENCHMARKS (Table 7: FinMTEB, IndustryBench, S&P 500)
    # =========================================================================
    print("\n--- SUITE 3: EXTERNAL BENCHMARKS (Table 7) ---", flush=True)
    wdf = pd.read_parquet(PUB_DIR / "wikicompany2industry.parquet")
    wiki_texts = pd.read_parquet(PF_CACHE_DIR / "index_wikicompany.parquet")["text"].tolist()
    ib_uniq_q = pd.read_parquet(PF_CACHE_DIR / "index_ib_queries.parquet")["text"].tolist()
    ib_q_map = {t: i for i, t in enumerate(ib_uniq_q)}

    sp500 = pd.read_parquet(PUB_DIR / "sp500_gics.parquet")
    sp500 = sp500[sp500["in_sec_10k"]].drop_duplicates(subset=["cik"])
    sp500_idx = np.array([cik_to_idx[c] for c in sp500["cik"]], dtype=np.int32)
    gics_sec = np.full(n, "", dtype=object)
    gics_sub = np.full(n, "", dtype=object)
    for row in sp500.itertuples(index=False):
        ii = cik_to_idx[row.cik]
        gics_sec[ii] = row.gics_sector
        gics_sub[ii] = row.gics_sub_industry
    sp500_test_only = np.array([i for i in sp500_idx if splits[i] == "test"], dtype=np.int32)

    for lbl, mkey, dim in eval_configs:
        z = oa_pf[mkey]
        sm = sim_ref[lbl][0]
        fm = eval15.eval_b6_wikicompany(slice_norm(z["wiki_emb"], dim), wiki_texts, wdf)
        ib_n6 = eval15.eval_b6_industrybench(
            slice_norm(z["ib_uniq_q"], dim), slice_norm(z["ib_naics_c"], dim), ib_q_map, RAW_IB / "naics-l6-graded"
        )
        ib_s4 = eval15.eval_b6_industrybench(
            slice_norm(z["ib_uniq_q"], dim), slice_norm(z["ib_sic_c"], dim), ib_q_map, RAW_IB / "sic-l4-graded"
        )
        sp_all = eval15.eval_b6_sp500_gics(sm, sp500_idx, gics_sec, gics_sub)
        sp_test = eval15.eval_b6_sp500_gics(sm, sp500_idx, gics_sec, gics_sub, query_subset=sp500_test_only)
        report["suite3_external_benchmarks"][lbl] = {
            "finmteb_v_measure": fm["V_measure"],
            "finmteb_std": fm.get("V_measure_std", 0.0),
            "ib_naics6_ndcg10": ib_n6["NDCG@10_graded"],
            "ib_sic4_ndcg10": ib_s4["NDCG@10_graded"],
            "sp500_all_sec1nn": sp_all["GICS_Sector_1NN"],
            "sp500_all_sub1nn": sp_all["GICS_SubInd_1NN"],
            "sp500_test_sec1nn": sp_test["GICS_Sector_1NN"],
            "sp500_test_sub1nn": sp_test["GICS_SubInd_1NN"],
            "sp500_test_sub_ndcg10": sp_test["GICS_SubInd_NDCG@10"],
        }
        print(
            f"  {lbl:20s} | FinMTEB={fm['V_measure']:5.1f}±{fm.get('V_measure_std',0):.1f} | "
            f"IB_N6={ib_n6['NDCG@10_graded']:5.1f} IB_S4={ib_s4['NDCG@10_graded']:5.1f} | "
            f"S&P All={sp_all['GICS_Sector_1NN']:4.1f}/{sp_all['GICS_SubInd_1NN']:4.1f} | "
            f"S&P Test={sp_test['GICS_Sector_1NN']:4.1f}/{sp_test['GICS_SubInd_1NN']:4.1f} (NDCG={sp_test['GICS_SubInd_NDCG@10']:4.1f})",
            flush=True,
        )

    # =========================================================================
    # SUITE 4: PRIVATE EQUITY APPLICATIONS (Table 8 & Blind Teasers)
    # =========================================================================
    print("\n--- SUITE 4: PRIVATE EQUITY (POST-2020 US IPOs & GERMAN PE DACH) ---", flush=True)
    # 4A. Post-2020 US IPOs (raw & blind-teaser masked)
    ipo_raw_df = pd.read_parquet(PE_DIR / "post2020_ipo_benchmark_corpus.parquet")
    ipo_df = ipo_raw_df[ipo_raw_df["preipo_text_len"] >= 400].copy().reset_index(drop=True)
    ipo_embs_ref = np.load(PE_DIR / "post2020_ipo_embeddings.npz")

    # Peer sets
    peer_sets_all: list[set[int]] = []
    peer_sets_xsic: list[set[int]] = []
    for _, r in ipo_df.iterrows():
        c_list = r["peers_in_2020_ciks"]
        if isinstance(c_list, np.ndarray):
            c_list = c_list.tolist()
        idxs = {cik_to_idx[c] for c in (c_list or []) if c in cik_to_idx}
        peer_sets_all.append(idxs)
        s4 = str(r["sic4"])
        peer_sets_xsic.append({j for j in idxs if sic4[j] != s4})
    q_all = [i for i, ps in enumerate(peer_sets_all) if len(ps) >= 1]
    q_xsic = [i for i, ps in enumerate(peer_sets_xsic) if len(ps) >= 1]
    q_pe = [i for i in q_all if bool(ipo_df.iloc[i]["is_pe_backed"])]

    def ndcg10_set(ranked: np.ndarray, rel: set[int]) -> float:
        if not rel:
            return 0.0
        dcg = sum(1.0 / math.log2(r + 2) for r, idx in enumerate(ranked[:10]) if int(idx) in rel)
        idcg = sum(1.0 / math.log2(r + 2) for r in range(min(len(rel), 10)))
        return dcg / idcg if idcg > 0 else 0.0

    # Load cached Yahoo 2021-2025 returns & XBRL EV/Sales from PE_DIR (zero network calls!)
    yf_cache_p = PE_DIR / "post2020_ipo_yahoo_2021_2025.jsonl"
    yf_data = {}
    for ln in yf_cache_p.read_text().splitlines():
        if ln.strip():
            rec = json.loads(ln)
            yf_data[rec["ticker"]] = rec

    ff5_2125 = pd.read_csv(PE_DIR / "ff5_monthly_2019_2025.csv")

    yms = sorted([ym for ym in ff5_2125["ym"] if "2021-02" <= ym <= "2025-12"])
    ym_to_col = {ym: i for i, ym in enumerate(yms)}
    T_pe = len(yms)
    ff5_sub = ff5_2125.set_index("ym").loc[yms]
    X_ff5 = np.column_stack([
        np.ones(T_pe),
        ff5_sub["mkt_rf"].values, ff5_sub["smb"].values, ff5_sub["hml"].values,
        ff5_sub["rmw"].values, ff5_sub["cma"].values,
    ])
    rf_vec = ff5_sub["rf"].values

    sec_tickers = sec_df["tickers"].fillna("").astype(str).apply(lambda s: s.split(",")[0].strip()).tolist()
    ipo_tickers = [str(t or "").strip() for t in ipo_df["ticker"]]
    # Use all cached gallery tickers present in yf_data so EW cross-section is exact
    gal_with_yf = [gi for gi, tk in enumerate(sec_tickers) if tk and tk in yf_data and yf_data[tk].get("ok")]
    gal_pos = {gi: len(ipo_df) + pos for pos, gi in enumerate(gal_with_yf)}
    comb_tickers = ipo_tickers + [sec_tickers[gi] for gi in gal_with_yf]

    raw_m = np.full((len(comb_tickers), T_pe), np.nan, dtype=np.float64)
    for i, tk in enumerate(comb_tickers):
        rec = yf_data.get(tk)
        if rec and rec.get("ok"):
            for ym, rv in rec["rets"].items():
                c = ym_to_col.get(ym)
                if c is not None and math.isfinite(rv):
                    raw_m[i, c] = rv
    for c in range(T_pe):
        v = raw_m[:, c]
        ok = np.isfinite(v)
        if ok.sum() >= 20:
            lo, hi = np.percentile(v[ok], [1, 99])
            raw_m[ok, c] = np.clip(v[ok], lo, hi)
    comb_ew = raw_m - np.nanmean(raw_m, axis=0, keepdims=True)
    comb_ff5 = np.full_like(raw_m, np.nan)
    pen = np.diag([0.0, 0.005, 0.005, 0.005, 0.005, 0.005])
    for i in range(len(comb_tickers)):
        ok = np.isfinite(raw_m[i])
        if ok.sum() >= 18:
            Xi = X_ff5[ok]
            yi = raw_m[i, ok] - rf_vec[ok]
            beta = np.linalg.solve(Xi.T @ Xi + pen, Xi.T @ yi)
            beta[1:] = np.clip(beta[1:], -3.0, 4.0)
            comb_ff5[i, ok] = yi - Xi @ beta
    ipo_ew, ipo_ff5 = comb_ew[: len(ipo_df)], comb_ff5[: len(ipo_df)]

    # Load cached XBRL EV/Sales JSONL
    ev_by_cik: dict[str, dict[str, float]] = {}
    xbrl_p = PE_DIR / "post2020_ipo_xbrl_ev_sales.jsonl"
    if xbrl_p.exists():
        for ln in xbrl_p.read_text().splitlines():
            if ln.strip():
                rec = json.loads(ln)
                ev_by_cik[str(rec["cik"]).zfill(10)] = rec.get("ev_sales_by_yr", {})
    ipo_target_yr: dict[int, str] = {}
    ipo_target_log_ev: dict[int, float] = {}
    for i, r in ipo_df.iterrows():
        c = str(r["cik"]).zfill(10)
        d_ev = ev_by_cik.get(c, {})
        iy = int(r["ipo_year"])
        for cand_y in [str(iy), str(iy + 1), str(iy + 2)]:
            if cand_y in d_ev and d_ev[cand_y] > 0:
                ipo_target_yr[i] = cand_y
                ipo_target_log_ev[i] = math.log(d_ev[cand_y])
                break
    vals_all_ev = np.array(list(ipo_target_log_ev.values()))
    lo_w, hi_w = np.percentile(vals_all_ev, [2, 98])
    for i in list(ipo_target_log_ev):
        ipo_target_log_ev[i] = float(np.clip(ipo_target_log_ev[i], lo_w, hi_w))

    def top10_from_qd(Q: np.ndarray, D: np.ndarray) -> np.ndarray:
        sims = Q @ D.T
        t10 = np.empty((Q.shape[0], 10), dtype=np.int32)
        for i in range(Q.shape[0]):
            top = np.argpartition(-sims[i], 10)[:10]
            t10[i] = top[np.argsort(-sims[i][top])]
        return t10

    def build_ipo_pm(t10: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pm_f = np.full((len(ipo_df), T_pe), np.nan)
        pm_e = np.full((len(ipo_df), T_pe), np.nan)
        nv = np.zeros(len(ipo_df), dtype=np.int32)
        for i in range(len(ipo_df)):
            rf_rows, re_rows = [], []
            for gi in t10[i]:
                if int(gi) in gal_pos:
                    vf = comb_ff5[gal_pos[int(gi)]]
                    ve = comb_ew[gal_pos[int(gi)]]
                    if np.isfinite(vf).sum() >= 18:
                        rf_rows.append(vf)
                        re_rows.append(ve)
            nv[i] = len(rf_rows)
            if len(rf_rows) >= 3:
                af, ae = np.vstack(rf_rows), np.vstack(re_rows)
                cnt = np.isfinite(af).sum(axis=0)
                with np.errstate(invalid="ignore"):
                    mf, me = np.nanmean(af, axis=0), np.nanmean(ae, axis=0)
                mf[cnt < 2] = np.nan
                me[cnt < 2] = np.nan
                pm_f[i], pm_e[i] = mf, me
        return pm_f, pm_e, nv

    # Reconstruct EXACT common-support cohorts (N=258 returns, N=88 EV/Sales) matching 30c_eval_post2020_ipo_pe_benchmark.py
    ref_gal_files = {
        "bge-m3": "bge_m3.npz",
        "Base-Q": "A0_qwen3_8b.npz",
        "TaxOnly-Q": "A1_qwen3_8b_tax.npz",
        "CompanySim-Q": "A3_qwen3_8b.npz",
        "Base-N": "A0_nemotron3_8b.npz",
        "CompanySim-N": "A5_nemotron3_8b.npz",
    }
    ref_t10_ipo: dict[str, np.ndarray] = {}
    for mkey_r, gfn in ref_gal_files.items():
        D_r = np.load(PF_CACHE_DIR / gfn)["sec_raw_d"]
        dims_r = [512, 1024, 4096] if mkey_r == "CompanySim-N" else [1024]
        for dr_i in dims_r:
            ref_t10_ipo[f"{mkey_r}_{dr_i}"] = top10_from_qd(slice_norm(ipo_embs_ref[mkey_r], dr_i), slice_norm(D_r, dr_i))
    # Exact vectorized BM25 matching 30c_eval_post2020_ipo_pe_benchmark.py
    def build_bm25_topk_local(query_texts: list[str], doc_texts: list[str], k: int = 10) -> np.ndarray:
        tok_re = re.compile(r"[a-z]{2,}")
        doc_tf_rows, doc_tf_cols, doc_tf_vals = [], [], []
        vocab: dict[str, int] = {}
        doc_lens = np.zeros(len(doc_texts), dtype=np.float32)
        for di, txt in enumerate(doc_texts):
            toks = tok_re.findall(txt.lower())
            doc_lens[di] = len(toks)
            cnt: dict[int, int] = defaultdict(int)
            for w in toks:
                vid = vocab.get(w)
                if vid is None:
                    vid = len(vocab)
                    vocab[w] = vid
                cnt[vid] += 1
            for vid, c in cnt.items():
                doc_tf_rows.append(di)
                doc_tf_cols.append(vid)
                doc_tf_vals.append(c)
        n_docs, n_vocab = len(doc_texts), len(vocab)
        tf = sparse.csr_matrix((np.array(doc_tf_vals, dtype=np.float32), (doc_tf_rows, doc_tf_cols)), shape=(n_docs, n_vocab))
        df = np.bincount(doc_tf_cols, minlength=n_vocab).astype(np.float32)
        idf = np.log((n_docs - df + 0.5) / (df + 0.5) + 1.0).astype(np.float32)
        avgdl = float(doc_lens.mean())
        k1, b = 1.5, 0.75
        tf_coo = tf.tocoo()
        denom = tf_coo.data + k1 * (1.0 - b + b * doc_lens[tf_coo.row] / max(avgdl, 1.0))
        w_data = idf[tf_coo.col] * (tf_coo.data * (k1 + 1.0)) / denom
        bm25_mat = sparse.csr_matrix((w_data, (tf_coo.row, tf_coo.col)), shape=(n_docs, n_vocab))
        q_rows, q_cols, q_vals = [], [], []
        for qi, txt in enumerate(query_texts):
            for w in set(tok_re.findall(txt.lower())):
                vid = vocab.get(w)
                if vid is not None:
                    q_rows.append(qi)
                    q_cols.append(vid)
                    q_vals.append(1.0)
        q_mat = sparse.csr_matrix((np.array(q_vals, dtype=np.float32), (q_rows, q_cols)), shape=(len(query_texts), n_vocab))
        scores = (q_mat @ bm25_mat.T).toarray()
        out = np.zeros((len(query_texts), k), dtype=np.int32)
        for qi in range(len(query_texts)):
            top = np.argpartition(-scores[qi], k)[:k]
            out[qi] = top[np.argsort(-scores[qi, top])]
        return out

    ref_t10_ipo["BM25"] = build_bm25_topk_local(
        ipo_df["preipo_text"].tolist(), sec_df["raw_text"].fillna("").astype(str).tolist(), k=10
    )

    cs_ret_mask = np.isfinite(ipo_ff5).sum(axis=1) >= 18
    ev_cs_sets = []
    for k_r, t10_r in ref_t10_ipo.items():
        pm_fr, _, nv_r = build_ipo_pm(t10_r)
        cs_ret_mask &= (nv_r >= 3) & ((np.isfinite(ipo_ff5) & np.isfinite(pm_fr)).sum(axis=1) >= 12)
        ok_ev_i = set()
        for i, yr_s in ipo_target_yr.items():
            pvals = [math.log(ev_by_cik[ciks[int(gi)]][yr_s]) for gi in t10_r[i] if yr_s in ev_by_cik.get(ciks[int(gi)], {}) and ev_by_cik[ciks[int(gi)]][yr_s] > 0]
            if len(pvals) >= 3:
                ok_ev_i.add(i)
        ev_cs_sets.append(ok_ev_i)
    ipo_cs_ret_idx = np.flatnonzero(cs_ret_mask)
    ipo_cs_ev_idx = sorted(set.intersection(*ev_cs_sets))
    print(f"  [PE IPO exact common support] Returns N={len(ipo_cs_ret_idx)} | EV/Sales N={len(ipo_cs_ev_idx)}", flush=True)

    def eval_ipo_top10(t10: np.ndarray) -> dict[str, Any]:
        nd_all = np.array([ndcg10_set(t10[i], peer_sets_all[i]) for i in q_all])
        nd_pe = np.array([ndcg10_set(t10[i], peer_sets_all[i]) for i in q_pe])
        nd_xs = np.array([ndcg10_set(t10[i], peer_sets_xsic[i]) for i in q_xsic])
        pm_f, pm_e, _ = build_ipo_pm(t10)

        ff5_cs, ew_cs = [], []
        for i in ipo_cs_ret_idx:
            mf = np.isfinite(ipo_ff5[i]) & np.isfinite(pm_f[i])
            if mf.sum() >= 12:
                c = np.corrcoef(ipo_ff5[i, mf], pm_f[i, mf])[0, 1]
                if np.isfinite(c):
                    ff5_cs.append(c)
            me = np.isfinite(ipo_ew[i]) & np.isfinite(pm_e[i])
            if me.sum() >= 12:
                c = np.corrcoef(ipo_ew[i, me], pm_e[i, me])[0, 1]
                if np.isfinite(c):
                    ew_cs.append(c)

        y_t, y_p = [], []
        for i in ipo_cs_ev_idx:
            yr_s = ipo_target_yr[i]
            pvals = [math.log(ev_by_cik[ciks[int(gi)]][yr_s]) for gi in t10[i] if yr_s in ev_by_cik.get(ciks[int(gi)], {}) and ev_by_cik[ciks[int(gi)]][yr_s] > 0]
            if len(pvals) >= 3:
                y_t.append(ipo_target_log_ev[i])
                y_p.append(float(np.median(pvals)))
        y_t_a, y_p_a = np.array(y_t), np.array(y_p)
        mdape = float(np.median(np.abs(np.exp(y_p_a) - np.exp(y_t_a)) / np.exp(y_t_a))) * 100.0 if len(y_t_a) else np.nan
        return {
            "peer_all_ndcg10": round(float(nd_all.mean() * 100), 2),
            "peer_pe_ndcg10": round(float(nd_pe.mean() * 100), 2),
            "peer_xsic_ndcg10": round(float(nd_xs.mean() * 100), 2),
            "ff5_corr": round(float(np.mean(ff5_cs) * 100), 2),
            "ew_corr": round(float(np.mean(ew_cs) * 100), 2),
            "n_ret": len(ff5_cs),
            "ev_sales_mdape": round(mdape, 1),
            "n_ev": len(y_t_a),
            "_nd_all": nd_all,
            "_pm_f": pm_f,
        }

    # Reference CompanySim-N (1024d) on IPOs
    res_csn_ipo = eval_ipo_top10(ref_t10_ipo["CompanySim-N_1024"])

    # 4B. Cross-Border German PE (DBAG & INDUS, N=77, 73 sector-labeled)
    dach_df = pd.read_parquet(PE_DIR / "dach_pe_portfolios_de.parquet")
    pe_sectors = dach_df["pe_sector_raw"].tolist()
    scorable_sec = np.array([s in PE_SECTOR_TO_SIC2 for s in pe_sectors], dtype=bool)
    ff5_mat_sec = ret_bundle["ff5_post"]
    ev_sales_log_sec = fund_metrics["log_EV_Sales"]

    def eval_dach_top10(t10: np.ndarray) -> dict[str, Any]:
        p1, p5, ff5_l, iqr_l = [], [], [], []
        for i in range(len(dach_df)):
            if scorable_sec[i]:
                allowed = PE_SECTOR_TO_SIC2[pe_sectors[i]]
                hits = np.array([sic2[j] in allowed for j in t10[i]], dtype=float)
                p1.append(hits[0])
                p5.append(hits[:5].mean())
            sub = ff5_mat_sec[t10[i]]
            sub = sub[np.isfinite(sub).sum(axis=1) >= 12]
            if len(sub) >= 3:
                cs = []
                for a_i in range(len(sub)):
                    for b_i in range(a_i + 1, len(sub)):
                        m = np.isfinite(sub[a_i]) & np.isfinite(sub[b_i])
                        if m.sum() >= 12:
                            c = np.corrcoef(sub[a_i, m], sub[b_i, m])[0, 1]
                            if np.isfinite(c):
                                cs.append(c)
                ff5_l.append(float(np.mean(cs)) if cs else np.nan)
            else:
                ff5_l.append(np.nan)
            evv = ev_sales_log_sec[t10[i]]
            evv = evv[np.isfinite(evv)]
            iqr_l.append(float(np.percentile(evv, 75) - np.percentile(evv, 25)) if len(evv) >= 3 else np.nan)
        return {
            "sec_1nn": round(float(np.mean(p1) * 100), 1),
            "sec_p5": round(float(np.mean(p5) * 100), 1),
            "intra_ff5": round(float(np.nanmean(ff5_l) * 100), 2),
            "med_evs_iqr": round(float(np.nanmedian(iqr_l)), 3),
            "_p5_arr": np.array(p5),
            "_ff5_arr": np.array(ff5_l),
        }

    # Reference CompanySim-N (1024d) on German PE
    dach_embs_ref = np.load(PE_DIR / "dach_pe_embeddings.npz")
    t10_csn_dach = top10_from_qd(slice_norm(dach_embs_ref["CompanySim-N"], 1024), slice_norm(a5_pf["sec_raw_d"], 1024))
    res_csn_dach = eval_dach_top10(t10_csn_dach)

    ipo_store: dict[str, dict[str, Any]] = {"CompanySim-N (1024d)": res_csn_ipo}
    dach_store: dict[str, dict[str, Any]] = {"CompanySim-N (1024d)": res_csn_dach}

    for lbl, mkey, dim in eval_configs:
        D = slice_norm(oa_pf[mkey]["sec_raw_d"], dim)
        t10_ipo = top10_from_qd(slice_norm(oa_ex[mkey]["ipo_raw"], dim), D)
        t10_ipo_m = top10_from_qd(slice_norm(oa_ex[mkey]["ipo_masked"], dim), D)
        t10_dach = top10_from_qd(slice_norm(oa_ex[mkey]["dach_raw"], dim), D)
        t10_dach_m = top10_from_qd(slice_norm(oa_ex[mkey]["dach_masked"], dim), D)

        r_ipo = eval_ipo_top10(t10_ipo)
        r_ipo_m = eval_ipo_top10(t10_ipo_m)
        r_dach = eval_dach_top10(t10_dach)
        r_dach_m = eval_dach_top10(t10_dach_m)
        ipo_store[lbl] = r_ipo
        dach_store[lbl] = r_dach

        report["suite4_private_equity"][lbl] = {
            "ipo_raw": {k: v for k, v in r_ipo.items() if not k.startswith("_")},
            "ipo_masked": {k: v for k, v in r_ipo_m.items() if not k.startswith("_")},
            "dach_raw": {k: v for k, v in r_dach.items() if not k.startswith("_")},
            "dach_masked": {k: v for k, v in r_dach_m.items() if not k.startswith("_")},
        }
        print(
            f"  {lbl:20s} | IPO Peer={r_ipo['peer_all_ndcg10']:4.1f} (PE={r_ipo['peer_pe_ndcg10']:4.1f}, xSIC={r_ipo['peer_xsic_ndcg10']:4.1f}, Mask={r_ipo_m['peer_all_ndcg10']:4.1f}) "
            f"FF5={r_ipo['ff5_corr']:4.1f} EW={r_ipo['ew_corr']:4.1f} EV/S_MdAPE={r_ipo['ev_sales_mdape']:4.1f} | "
            f"DACH 1NN={r_dach['sec_1nn']:4.1f} P@5={r_dach['sec_p5']:4.1f} (Mask={r_dach_m['sec_p5']:4.1f}) "
            f"IntraFF5={r_dach['intra_ff5']:4.1f} IQR={r_dach['med_evs_iqr']:.2f}",
            flush=True,
        )

    # =========================================================================
    # PAIRED SIGNIFICANCE TESTS: CompanySim-N (1024d) vs OpenAI-3-L (1024d & 3072d)
    # =========================================================================
    print("\n--- PAIRED SIGNIFICANCE TESTS: CompanySim-N (1024d) vs OpenAI-3-L ---", flush=True)
    for oa_lbl in ["OpenAI-3-L (1024d)", "OpenAI-3-L (3072d)"]:
        st: dict[str, Any] = {}
        # 1. FF5 returns (10,000-draw circular block-3 bootstrap, exact N=286)
        st["FF5_returns_N286"] = block_boot_corr_diff_min12(
            nb10_ret["CompanySim-N (1024d)"], nb10_ret[oa_lbl], ret_bundle["ff5_post"], common_b1_ff_q, n_boot=10000, block_len=3
        )
        # 1b. Incremental Fama-MacBeth FF5 horse-race controlling for SIC-4+Size, log(MCap), and OpenAI-3-L
        st["FM_FF5_incremental_vs_OpenAI"] = audit23.incremental_fm_regression(
            ret_bundle["ff5_post"],
            common_b1_ff_q,
            nb10_ret["SIC-4 + Size"],
            nb10_ret[oa_lbl],
            nb10_ret["CompanySim-N (1024d)"],
            log_mcap,
        )
        # 2. EV/Sales R2_OOS paired firm bootstrap (N=226)
        yt_ev = np.array([ev_vals_arr[i] for i in ev_common_q], dtype=np.float64)
        ya_ev = np.column_stack([yt_ev, [ev_preds_store["CompanySim-N (1024d)"][i] for i in ev_common_q]])
        yb_ev = np.column_stack([yt_ev, [ev_preds_store[oa_lbl][i] for i in ev_common_q]])
        fn_oos = lambda arr: float(1.0 - np.sum((arr[:, 0] - arr[:, 1]) ** 2) / np.sum((arr[:, 0] - arr[:, 0].mean()) ** 2))
        st["EV_Sales_R2_OOS_N226"] = audit23.paired_boot_diff(ya_ev, yb_ev, fn_oos, n_boot=5000)
        # 3. M&A Fairness Opinions (N=120)
        ma_a = np.array([ma_per_q_store["CompanySim-N (1024d)"][i] for i in fo_test_q])
        ma_b = np.array([ma_per_q_store[oa_lbl][i] for i in fo_test_q])
        st["MA_fairness_N120"] = paired_t_boot(ma_a, ma_b)
        # 4. Form 13F Co-Holdings (Full & <=250, N=397)
        f13_a = np.array([s13f_full_store["CompanySim-N (1024d)"][int(i)] for i in common_13f_q])
        f13_b = np.array([s13f_full_store[oa_lbl][int(i)] for i in common_13f_q])
        st["Form13F_Full_N397"] = paired_t_boot(f13_a, f13_b)
        f13_250_a = np.array([s13f_250_store["CompanySim-N (1024d)"][int(i)] for i in common_13f_q])
        f13_250_b = np.array([s13f_250_store[oa_lbl][int(i)] for i in common_13f_q])
        st["Form13F_le250_N397"] = paired_t_boot(f13_250_a, f13_250_b)
        # 5. PE Post-2020 IPO Peers (N=114) & German PE P@5 (N=73) & Intra-FF5 (N=77)
        st["PE_IPO_Peers_N114"] = paired_t_boot(ipo_store["CompanySim-N (1024d)"]["_nd_all"], ipo_store[oa_lbl]["_nd_all"])
        st["PE_DACH_P5_N73"] = paired_t_boot(dach_store["CompanySim-N (1024d)"]["_p5_arr"], dach_store[oa_lbl]["_p5_arr"])
        st["PE_DACH_IntraFF5_N77"] = paired_t_boot(dach_store["CompanySim-N (1024d)"]["_ff5_arr"], dach_store[oa_lbl]["_ff5_arr"])

        report["paired_sigtests_vs_CompanySimN_1024d"][oa_lbl] = st
        print(f"\n  [CompanySim-N (1024d) vs {oa_lbl}]", flush=True)
        for k, v in st.items():
            print(f"    {k:24s}: {v}", flush=True)

    out_p = OUT_DIR / "openai_embedding_benchmark.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\n=== SAVED {out_p} in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
