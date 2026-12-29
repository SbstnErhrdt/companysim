#!/usr/bin/env python3
"""Unified Publicly Traded Firm Benchmark Evaluation Suite (CompanySim-8B).

Evaluates ALL lexical, Finance-literature, general-embedding, and CompanySim-8B models
across 6 canonical Publicly-Traded-Firm benchmarks (100% open & reproducible):

  B1. Out-of-Sample Monthly Stock Return Comovement (2021-01 to 2022-12, strictly post-2020 10-K)
      - Protocols: Bhojraj, Lee & Oler (2003 JAR), Lee, Ma & Wang (2015 JFE),
                   Vamvourellis et al. (2023 BlackRock), Molinari et al. (2025 ACL)
  B2. Valuation Multiples & Fundamental Homogeneity (SEC XBRL companyfacts + Dec-2020 MarketCap)
      - Protocols: Bhojraj & Lee (2002 JAR), Lee, Ma & Wang (2015 JFE), Geertsema & Lu (2023 JAR)
  B3. Head-to-Head vs. Hoberg & Phillips TNIC-3 (JPE 2016) & ETNIC-3 (JF 2024) on DEF 14A Board Peers
  B4. Zero-Shot Out-of-Domain Investment-Banker M&A Fairness Opinion Comparables
      (SEC DEFM14A / SC 14D-9; Eaton, Guo, Liu & Officer 2022 JFE)
  B5. Institutional 13F Co-Holding Alignment (SEC Form 13F 2020Q4-2021Q1; Gabaix et al. 2025 JF)
  B6. External Standardized Benchmarks:
      - S&P 500 GICS Sector & Sub-Industry (Vamvourellis et al. 2023 BlackRock)
      - FinanceMTEB/WikiCompany2Industry-en (EMNLP 2025 FinMTEB official V-Measure)
      - IndustryBench NAICS-L6 & SIC-L4 Graded BEIR Retrieval (test splits)
"""
from __future__ import annotations

import os

import json
import math
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import v_measure_score

T18_ROOT = Path(os.environ.get("COMPANYSIM_DATA_ROOT", "."))
BENCH_DIR = T18_ROOT / "data/benchmarks"
PUB_DIR = T18_ROOT / "data/public_benchmarks"
RAW_IB = T18_ROOT / "data/raw/industrybench"
CACHE_DIR = T18_ROOT / "artifacts/public_firm_cache"
OUT_DIR = T18_ROOT / "artifacts/benchmarks/public_firms"
OUT_DIR.mkdir(parents=True, exist_ok=True)

_TOK_RE = re.compile(r"[a-z]{2,}")
_STOPWORDS = {
    "the", "and", "of", "to", "in", "for", "with", "on", "at", "by", "from", "as", "is", "are",
    "was", "were", "be", "been", "being", "that", "this", "these", "those", "or", "an", "we",
    "our", "us", "its", "their", "such", "which", "may", "can", "will", "not", "all", "also",
    "other", "have", "has", "had", "under", "through", "into", "over", "more", "than", "any",
    "including", "company", "inc", "corp", "corporation", "item", "business", "december", "fiscal",
    "year", "years", "ended", "million", "billion", "approximately", "certain", "various",
}


def slice_norm(arr: np.ndarray, dim: int | None) -> np.ndarray:
    if dim is None or dim >= arr.shape[1]:
        sub = arr.astype(np.float32, copy=False)
    else:
        sub = arr[:, :dim].astype(np.float32, copy=False)
    norms = np.linalg.norm(sub, axis=1, keepdims=True)
    return sub / np.maximum(norms, 1e-12)


def build_bm25_similarity(texts: list[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    """Exact Okapi BM25 similarity matrix (N x N) computed via sparse matrix product."""
    t0 = time.time()
    n = len(texts)
    vocab: dict[str, int] = {}
    rows, cols, vals = [], [], []
    doc_lens = np.zeros(n, dtype=np.float32)

    for i, txt in enumerate(texts):
        # Cap to ~1,000 words (~first 8,000 chars, comparable to 1024-token budget of neural models!)
        toks = [w for w in _TOK_RE.findall(txt[:8000].lower()) if w not in _STOPWORDS]
        doc_lens[i] = len(toks)
        tf: dict[int, int] = defaultdict(int)
        for w in toks:
            wid = vocab.get(w)
            if wid is None:
                wid = len(vocab)
                vocab[w] = wid
            tf[wid] += 1
        for wid, c in tf.items():
            rows.append(i)
            cols.append(wid)
            vals.append(float(c))

    tf_mat = sparse.csr_matrix((vals, (rows, cols)), shape=(n, len(vocab)), dtype=np.float32)
    df = np.bincount(tf_mat.indices, minlength=len(vocab)).astype(np.float32)
    # Keep terms with df >= 2 and df <= 0.5*N
    keep = (df >= 2) & (df <= 0.5 * n)
    tf_mat = tf_mat[:, keep].tocsr()
    df_k = df[keep]
    idf = np.log((n - df_k + 0.5) / (df_k + 0.5) + 1.0).astype(np.float32)

    avgdl = float(doc_lens.mean()) if n > 0 else 1.0
    # Compute BM25 document-side weights: idf * (tf*(k1+1)) / (tf + k1*(1-b + b*dl/avgdl))
    bm25_doc = tf_mat.copy().astype(np.float32)
    for i in range(n):
        s, e = bm25_doc.indptr[i], bm25_doc.indptr[i + 1]
        if s == e:
            continue
        tf_v = bm25_doc.data[s:e]
        denom = tf_v + k1 * (1.0 - b + b * (doc_lens[i] / avgdl))
        bm25_doc.data[s:e] = (tf_v * (k1 + 1.0)) / denom
    bm25_doc = bm25_doc @ sparse.diags(idf)

    # Query side: log(1+tf) binary/sublinear query weights (standard document-as-query BM25)
    q_mat = tf_mat.copy().astype(np.float32)
    q_mat.data = np.log1p(q_mat.data)
    # Normalize rows so query length doesn't distort rankings (monotone per query)
    q_norms = np.sqrt(np.asarray(q_mat.multiply(q_mat).sum(axis=1)).ravel())
    q_norms[q_norms == 0] = 1.0
    q_mat = sparse.diags(1.0 / q_norms) @ q_mat

    sim = (q_mat @ bm25_doc.T).toarray().astype(np.float32)
    print(f"  [BM25] built {n}x{n} matrix ({int(keep.sum())} vocab terms) in {time.time()-t0:.1f}s", flush=True)
    return sim


def build_hp_matrix(parquet_path: Path, cik_to_idx: dict[str, int], n: int) -> tuple[np.ndarray, set[int]]:
    df = pd.read_parquet(parquet_path)
    mat = np.full((n, n), -1.0, dtype=np.float32)
    covered: set[int] = set()
    for c1, c2, sc in zip(df["cik1"], df["cik2"], df["score"]):
        i1 = cik_to_idx.get(c1)
        i2 = cik_to_idx.get(c2)
        if i1 is not None and i2 is not None and i1 != i2:
            if sc > mat[i1, i2]:
                mat[i1, i2] = float(sc)
            covered.add(i1)
    return mat, covered


def get_topk_neighbors(
    sim_mat: np.ndarray,
    query_indices: np.ndarray,
    cand_mask: np.ndarray,
    group_ids: np.ndarray,
    k: int,
    *,
    min_score: float = -1e8,
) -> dict[int, list[int]]:
    """Return top-k valid candidate indices for each query, excluding self and same corporate group."""
    cand_idx = np.flatnonzero(cand_mask)
    out: dict[int, list[int]] = {}
    for qi in query_indices:
        qg = group_ids[qi]
        scores = sim_mat[qi, cand_idx].copy()
        # Exclude self and same corporate group
        bad = (cand_idx == qi) | (group_ids[cand_idx] == qg) | (scores <= min_score)
        scores[bad] = -1e9
        valid_cnt = int((scores > -1e8).sum())
        if valid_cnt == 0:
            out[int(qi)] = []
            continue
        kk = min(k, valid_cnt)
        top_local = np.argpartition(-scores, kk - 1)[:kk]
        top_local = top_local[np.argsort(-scores[top_local])]
        out[int(qi)] = [int(cand_idx[j]) for j in top_local]
    return out


def eval_peer_retrieval_from_sim(
    sim_mat: np.ndarray,
    query_indices: list[int],
    peers_by_idx: dict[int, set[int]],
    sic4_arr: np.ndarray,
    *,
    cross_sic_only: bool = False,
    min_valid_score: float | None = None,
) -> dict[str, Any]:
    disc10 = np.array([1.0 / math.log2(r + 2) for r in range(10)], dtype=np.float64)
    ndcg10s, r10s, r20s, mrrs, hits, ranks = [], [], [], [], [], []
    n = sim_mat.shape[1]

    for qi in query_indices:
        qs = sic4_arr[qi]
        rel = {
            pi for pi in peers_by_idx.get(qi, set())
            if pi != qi and (not cross_sic_only or sic4_arr[pi] != qs)
        }
        if not rel:
            continue
        scores = sim_mat[qi].copy()
        scores[qi] = -1e9
        if min_valid_score is not None:
            # For sparse methods (TNIC/ETNIC/SIC): only consider candidates with score > min_valid_score;
            # items with score <= min_valid_score are unretrieved (rank = infinity for hit/ndcg/recall)
            pos_mask = scores > min_valid_score
            pos_idx = np.flatnonzero(pos_mask)
            if len(pos_idx) == 0:
                ndcg10s.append(0.0)
                r10s.append(0.0)
                r20s.append(0.0)
                mrrs.append(0.0)
                hits.append(0.0)
                ranks.append(n)
                continue
            order = pos_idx[np.argsort(-scores[pos_idx])]
        else:
            order = np.argsort(-scores)

        n_rel = len(rel)
        top20 = order[:20]
        h20 = np.array([1 if int(x) in rel else 0 for x in top20], dtype=np.int8)
        h10 = h20[:10]
        r10s.append(float(h10.sum()) / min(10, n_rel))
        r20s.append(float(h20.sum()) / min(20, n_rel))

        # Exact first hit rank
        hit_pos = None
        for r_idx, cand in enumerate(order):
            if int(cand) in rel:
                hit_pos = r_idx + 1
                break
        if hit_pos is None:
            mrrs.append(0.0)
            hits.append(0.0)
            ranks.append(n)
        else:
            mrrs.append(1.0 / hit_pos)
            hits.append(1.0 if hit_pos <= 10 else 0.0)
            ranks.append(hit_pos)

        dcg = float((h10 * disc10[: len(h10)]).sum())
        idcg = float(disc10[: min(10, n_rel)].sum())
        ndcg10s.append(dcg / idcg if idcg > 0 else 0.0)

    ranks_arr = np.array(ranks) if ranks else np.array([n])
    return {
        "n_queries": len(mrrs),
        "NDCG@10": round(100.0 * float(np.mean(ndcg10s)), 2) if ndcg10s else 0.0,
        "MRR": round(100.0 * float(np.mean(mrrs)), 2) if mrrs else 0.0,
        "R@10": round(100.0 * float(np.mean(r10s)), 2) if r10s else 0.0,
        "R@20": round(100.0 * float(np.mean(r20s)), 2) if r20s else 0.0,
        "Hit@10": round(100.0 * float(np.mean(hits)), 2) if hits else 0.0,
        "K90": int(np.quantile(ranks_arr, 0.90)),
    }


def eval_b1_return_comovement(
    neighbors_k5: dict[int, list[int]],
    neighbors_k10: dict[int, list[int]],
    ret_mat: np.ndarray,
    ex_ret_mat: np.ndarray,
) -> dict[str, Any]:
    """B1: Out-of-Sample Monthly Stock Return Comovement (2021-01..2022-12).

    ret_mat / ex_ret_mat: shape (N_firms, T_months) with NaN where missing.
    Computes:
      - Mean pairwise raw return correlation @K=5, 10 (Vamvourellis et al. 2023; Molinari et al. 2025)
      - Mean pairwise market-excess return correlation @K=5, 10
      - Fama-MacBeth Cross-Sectional Monthly Return R^2 @K=10 (Bhojraj, Lee & Oler 2003; Lee, Ma & Wang 2015)
    """
    def pair_corrs(nb_map: dict[int, list[int]], R: np.ndarray) -> float:
        firm_means = []
        for qi, peers in nb_map.items():
            if not peers:
                continue
            x = R[qi]
            cs = []
            for pi in peers:
                y = R[pi]
                ok = np.isfinite(x) & np.isfinite(y)
                if ok.sum() >= 12:
                    xv, yv = x[ok], y[ok]
                    sx, sy = xv.std(), yv.std()
                    if sx > 1e-8 and sy > 1e-8:
                        cs.append(float(np.corrcoef(xv, yv)[0, 1]))
            if cs:
                firm_means.append(float(np.mean(cs)))
        return round(100.0 * float(np.mean(firm_means)), 2) if firm_means else 0.0

    # Fama-MacBeth cross-sectional R^2 (24 monthly cross-sections)
    q_list = sorted([qi for qi, ps in neighbors_k10.items() if ps])
    n_months = ret_mat.shape[1]
    r2_months = []
    r2_ex_months = []
    for t in range(n_months):
        ys, xs = [], []
        ys_e, xs_e = [], []
        for qi in q_list:
            y_val = ret_mat[qi, t]
            ye_val = ex_ret_mat[qi, t]
            peers = neighbors_k10[qi]
            p_vals = ret_mat[peers, t]
            p_vals = p_vals[np.isfinite(p_vals)]
            if np.isfinite(y_val) and len(p_vals) >= 3:
                ys.append(float(y_val))
                xs.append(float(np.mean(p_vals)))
            pe_vals = ex_ret_mat[peers, t]
            pe_vals = pe_vals[np.isfinite(pe_vals)]
            if np.isfinite(ye_val) and len(pe_vals) >= 3:
                ys_e.append(float(ye_val))
                xs_e.append(float(np.mean(pe_vals)))
        if len(ys) >= 50:
            c = np.corrcoef(xs, ys)[0, 1]
            if np.isfinite(c):
                r2_months.append(float(c * c))
        if len(ys_e) >= 50:
            ce = np.corrcoef(xs_e, ys_e)[0, 1]
            if np.isfinite(ce):
                r2_ex_months.append(float(ce * ce))

    return {
        "n_firms": len(q_list),
        "raw_corr@5": pair_corrs(neighbors_k5, ret_mat),
        "raw_corr@10": pair_corrs(neighbors_k10, ret_mat),
        "excess_corr@5": pair_corrs(neighbors_k5, ex_ret_mat),
        "excess_corr@10": pair_corrs(neighbors_k10, ex_ret_mat),
        "fm_R2@10": round(100.0 * float(np.mean(r2_months)), 2) if r2_months else 0.0,
        "fm_excess_R2@10": round(100.0 * float(np.mean(r2_ex_months)), 2) if r2_ex_months else 0.0,
    }


def eval_b2_fundamentals_and_multiples(
    sim_mat: np.ndarray,
    query_indices: np.ndarray,
    group_ids: np.ndarray,
    metrics_dict: dict[str, np.ndarray],
    *,
    k: int = 10,
    min_score: float = -1e8,
) -> dict[str, Any]:
    """B2: Out-of-Sample Valuation Multiples & Fundamental Homogeneity (Bhojraj & Lee 2002; Lee, Ma & Wang 2015)."""
    res: dict[str, Any] = {}
    for mname, vals in metrics_dict.items():
        valid_mask = np.isfinite(vals)
        q_valid = query_indices[valid_mask[query_indices]]
        nb = get_topk_neighbors(sim_mat, q_valid, valid_mask, group_ids, k=k, min_score=min_score)
        y_true, y_pred = [], []
        for qi, peers in nb.items():
            if len(peers) < 3:
                continue
            y_true.append(float(vals[qi]))
            y_pred.append(float(np.median(vals[peers])))
        if len(y_true) < 30:
            res[mname] = {"n": len(y_true), "R2": 0.0}
            continue
        yt = np.array(y_true, dtype=np.float64)
        yp = np.array(y_pred, dtype=np.float64)
        # For valuation multiples (log-transformed inputs), compute R^2 on log-scale AND MdAPE on original scale!
        is_log = mname.startswith("log_")
        c = np.corrcoef(yp, yt)[0, 1]
        r2 = float(c * c) if np.isfinite(c) else 0.0
        entry: dict[str, Any] = {"n": len(y_true), "R2": round(100.0 * r2, 2)}
        if is_log:
            orig_t = np.exp(yt)
            orig_p = np.exp(yp)
            mdape = float(np.median(np.abs(orig_p - orig_t) / np.maximum(orig_t, 1e-8)))
            entry["MdAPE"] = round(100.0 * mdape, 2)
        res[mname] = entry
    return res


def eval_b5_13f_coholdings(
    sim_mat: np.ndarray,
    query_indices: np.ndarray,
    group_ids: np.ndarray,
    h13f_mat: sparse.csr_matrix,
    *,
    min_score: float = -1e8,
) -> dict[str, Any]:
    """B5: Institutional 13F Co-Holding Alignment (Gabaix, Koijen, Richmond & Yogo 2025)."""
    # Active firms: >= 15 institutional holders in 2020Q4-2021Q1
    n_holders = np.diff(h13f_mat.indptr)
    active_mask = n_holders >= 15
    q_active = query_indices[active_mask[query_indices]]
    nb10 = get_topk_neighbors(sim_mat, q_active, active_mask, group_ids, k=10, min_score=min_score)

    disc10 = np.array([1.0 / math.log2(r + 2) for r in range(10)], dtype=np.float64)
    mean_cos_list = []
    ndcg10_list = []
    cand_active = np.flatnonzero(active_mask)

    for qi in q_active:
        peers = nb10.get(int(qi), [])
        if len(peers) < 3:
            continue
        # Ground-truth 13F cosine vector for query qi
        gt_row = (h13f_mat[qi] @ h13f_mat.T).toarray().ravel()
        gt_row[qi] = -1.0
        gt_row[group_ids == group_ids[qi]] = -1.0

        # 1) Mean 13F cosine similarity of retrieved Top-10 peers
        p_scores = np.maximum(gt_row[peers], 0.0)
        mean_cos_list.append(float(np.mean(p_scores)))

        # 2) Graded NDCG@10 against true 13F co-holding cosines (continuous relevance!)
        ideal_top = np.sort(np.maximum(gt_row[cand_active], 0.0))[::-1][:10]
        idcg = float((ideal_top * disc10[: len(ideal_top)]).sum())
        dcg = float((p_scores * disc10[: len(p_scores)]).sum())
        if idcg > 1e-8:
            ndcg10_list.append(dcg / idcg)

    return {
        "n_firms": len(mean_cos_list),
        "mean_13f_cos@10": round(100.0 * float(np.mean(mean_cos_list)), 2) if mean_cos_list else 0.0,
        "graded_NDCG@10": round(100.0 * float(np.mean(ndcg10_list)), 2) if ndcg10_list else 0.0,
    }


def eval_b6_sp500_gics(
    sim_mat: np.ndarray,
    sp500_indices: np.ndarray,
    gics_sector: np.ndarray,
    gics_sub: np.ndarray,
    *,
    query_subset: np.ndarray | None = None,
    min_valid_score: float | None = None,
) -> dict[str, Any]:
    """B6A: S&P 500 GICS Sector & Sub-Industry Retrieval + 1-NN (Vamvourellis et al. 2023)."""
    idx_set = sp500_indices
    q_idx = sp500_indices if query_subset is None else query_subset
    disc10 = np.array([1.0 / math.log2(r + 2) for r in range(10)], dtype=np.float64)

    sub_ndcgs, sec_ndcgs, sub_1nn, sec_1nn, sub_5nn = [], [], [], [], []
    # Restrict candidate pool to S&P 500 firms (standard Vamvourellis et al. 2023 protocol)
    for qi in q_idx:
        s_sec = gics_sector[qi]
        s_sub = gics_sub[qi]
        # Candidate pool: all other S&P 500 firms
        cands = idx_set[idx_set != qi]
        scores = sim_mat[qi, cands]
        if min_valid_score is not None:
            ok = scores > min_valid_score
            cands = cands[ok]
            scores = scores[ok]
        if len(cands) == 0:
            sub_1nn.append(0.0)
            sec_1nn.append(0.0)
            sub_5nn.append(0.0)
            sub_ndcgs.append(0.0)
            sec_ndcgs.append(0.0)
            continue
        order = cands[np.argsort(-scores)]
        sec_1nn.append(1.0 if gics_sector[order[0]] == s_sec else 0.0)

        # Sub-industry metrics only when >=1 other S&P 500 firm shares the same sub-industry
        n_rel_sub = int((gics_sub[idx_set] == s_sub).sum()) - 1
        if n_rel_sub >= 1:
            sub_1nn.append(1.0 if gics_sub[order[0]] == s_sub else 0.0)
            top5 = order[:5]
            sub_5nn.append(1.0 if any(gics_sub[x] == s_sub for x in top5) else 0.0)
            top10 = order[:10]
            h10 = np.array([1.0 if gics_sub[x] == s_sub else 0.0 for x in top10])
            dcg = float((h10 * disc10[: len(h10)]).sum())
            idcg = float(disc10[: min(10, n_rel_sub)].sum())
            sub_ndcgs.append(dcg / idcg)

        n_rel_sec = int((gics_sector[idx_set] == s_sec).sum()) - 1
        if n_rel_sec >= 1:
            top10 = order[:10]
            h10s = np.array([1.0 if gics_sector[x] == s_sec else 0.0 for x in top10])
            dcg_s = float((h10s * disc10[: len(h10s)]).sum())
            idcg_s = float(disc10[: min(10, n_rel_sec)].sum())
            sec_ndcgs.append(dcg_s / idcg_s)

    return {
        "n_sp500": len(q_idx),
        "n_sub_valid": len(sub_ndcgs),
        "GICS_SubInd_NDCG@10": round(100.0 * float(np.mean(sub_ndcgs)), 2) if sub_ndcgs else 0.0,
        "GICS_SubInd_1NN": round(100.0 * float(np.mean(sub_1nn)), 2) if sub_1nn else 0.0,
        "GICS_SubInd_Hit@5": round(100.0 * float(np.mean(sub_5nn)), 2) if sub_5nn else 0.0,
        "GICS_Sector_1NN": round(100.0 * float(np.mean(sec_1nn)), 2) if sec_1nn else 0.0,
        "GICS_Sector_NDCG@10": round(100.0 * float(np.mean(sec_ndcgs)), 2) if sec_ndcgs else 0.0,
    }


def eval_b6_wikicompany(wiki_emb: np.ndarray, wiki_texts: list[str], wdf: pd.DataFrame) -> dict[str, Any]:
    """B6B: Official FinanceMTEB/WikiCompany2Industry-en Clustering V-Measure (10 splits)."""
    text_to_i = {t: i for i, t in enumerate(wiki_texts)}
    v_scores = []
    for row in wdf.itertuples(index=False):
        sents = list(row.sentences)
        labels = list(row.labels)
        idx = [text_to_i[str(s)] for s in sents]
        X = wiki_emb[idx]
        n_clust = len(set(labels))
        km = MiniBatchKMeans(n_clusters=n_clust, batch_size=32, n_init="auto", random_state=42)
        pred = km.fit_predict(X)
        v_scores.append(float(v_measure_score(labels, pred)))
    return {
        "n_splits": len(v_scores),
        "V_measure": round(100.0 * float(np.mean(v_scores)), 2),
        "V_measure_std": round(100.0 * float(np.std(v_scores)), 2),
    }


def eval_b6_industrybench(
    q_emb: np.ndarray,
    c_emb: np.ndarray,
    q_text_to_i: dict[str, int],
    ib_dir: Path,
) -> dict[str, Any]:
    """B6C: Exact BEIR Graded NDCG@10 & MRR@10 on IndustryBench test split."""
    c_df = pd.read_parquet(ib_dir / "data/corpus/corpus.parquet")
    q_df = pd.read_parquet(ib_dir / "data/queries/test.parquet")
    qr_df = pd.read_parquet(ib_dir / "data/qrels/test.parquet")

    cid_to_i = {str(cid): i for i, cid in enumerate(c_df["_id"])}
    qrels: dict[str, dict[int, float]] = defaultdict(dict)
    for qid, cid, sc in zip(qr_df["query-id"], qr_df["corpus-id"], qr_df["score"]):
        ci = cid_to_i.get(str(cid))
        if ci is not None and float(sc) > 0:
            qrels[str(qid)][ci] = float(sc)

    qids = q_df["_id"].astype(str).tolist()
    q_idx = np.array([q_text_to_i[str(t)] for t in q_df["text"]], dtype=np.int32)
    Q = q_emb[q_idx]
    C = c_emb
    disc10 = np.array([1.0 / math.log2(r + 2) for r in range(10)], dtype=np.float64)

    ndcgs, mrrs = [], []
    bs = 1024
    for s in range(0, len(qids), bs):
        scores = Q[s : s + bs] @ C.T
        top10 = np.argpartition(-scores, 9, axis=1)[:, :10]
        for r_i in range(top10.shape[0]):
            qid = qids[s + r_i]
            rel_map = qrels.get(qid)
            if not rel_map:
                continue
            row_top = top10[r_i]
            row_top = row_top[np.argsort(-scores[r_i, row_top])]
            gains = np.array([rel_map.get(int(c), 0.0) for c in row_top], dtype=np.float64)
            # Standard BEIR NDCG: (2^rel - 1) / log2(rank + 1)
            dcg = float(((np.power(2.0, gains) - 1.0) * disc10).sum())
            ideal = np.sort(np.array(list(rel_map.values()), dtype=np.float64))[::-1][:10]
            idcg = float(((np.power(2.0, ideal) - 1.0) * disc10[: len(ideal)]).sum())
            if idcg > 0:
                ndcgs.append(dcg / idcg)
            max_rel = max(rel_map.values())
            hit_pos = next((r + 1 for r, g in enumerate(gains) if g >= max_rel - 1e-6), None)
            mrrs.append(1.0 / hit_pos if hit_pos else 0.0)

    return {
        "n_queries": len(ndcgs),
        "NDCG@10_graded": round(100.0 * float(np.mean(ndcgs)), 2) if ndcgs else 0.0,
        "MRR@10_exact": round(100.0 * float(np.mean(mrrs)), 2) if mrrs else 0.0,
    }


def prepare_returns_and_fundamentals(sec_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Build aligned (N, 24) monthly returns (2021-01..2022-12) and XBRL+MarketCap fundamentals."""
    n = len(sec_df)
    cik_to_idx = {c: i for i, c in enumerate(sec_df["cik"])}

    # 1) Monthly returns 2021-01 .. 2022-12 (strictly post-2020 10-K!)
    ret_df = pd.read_parquet(PUB_DIR / "sec_monthly_returns_2019_2022.parquet")
    months = [f"{yr}-{m:02d}" for yr in (2021, 2022) for m in range(1, 13)]
    ym_to_t = {ym: t for t, ym in enumerate(months)}
    ret_mat = np.full((n, len(months)), np.nan, dtype=np.float64)

    sub_r = ret_df[ret_df["ym"].isin(ym_to_t) & ret_df["ret"].notna()]
    for ck, ym, rv in zip(sub_r["cik"], sub_r["ym"], sub_r["ret"]):
        i = cik_to_idx.get(ck)
        if i is not None:
            ret_mat[i, ym_to_t[ym]] = float(rv)

    # Winsorize monthly returns per month at [1%, 99%] to protect against delisting/microcap outliers
    ex_ret_mat = np.full_like(ret_mat, np.nan)
    for t in range(len(months)):
        col = ret_mat[:, t]
        ok = np.isfinite(col)
        if ok.sum() > 20:
            lo, hi = np.quantile(col[ok], [0.01, 0.99])
            col_w = np.clip(col, lo, hi)
            ret_mat[:, t] = col_w
            mkt = float(np.nanmean(col_w))
            ex_ret_mat[:, t] = col_w - mkt

    has_ret_mask = np.isfinite(ret_mat).sum(axis=1) >= 18

    # End-of-2020 price (prefer 2020-12, fallback 2020-11 or 2021-01) for Market Cap
    dec20_price: dict[str, float] = {}
    for target_ym in ("2020-12", "2021-01", "2020-11"):
        p_sub = ret_df[(ret_df["ym"] == target_ym) & (ret_df["raw_close"] > 0)]
        for ck, pr in zip(p_sub["cik"], p_sub["raw_close"]):
            if ck not in dec20_price:
                dec20_price[ck] = float(pr)

    # 2) SEC XBRL Fundamentals
    xbrl = pd.read_parquet(PUB_DIR / "sec_xbrl_fundamentals.parquet").set_index("cik")
    raw_metrics: dict[str, np.ndarray] = {
        "log_EV_Sales": np.full(n, np.nan, dtype=np.float64),
        "log_PB": np.full(n, np.nan, dtype=np.float64),
        "Gross_Margin": np.full(n, np.nan, dtype=np.float64),
        "Op_Margin": np.full(n, np.nan, dtype=np.float64),
        "ROA": np.full(n, np.nan, dtype=np.float64),
        "RnD_Sales": np.full(n, np.nan, dtype=np.float64),
        "Rev_Growth_2021": np.full(n, np.nan, dtype=np.float64),
    }

    for i, ck in enumerate(sec_df["cik"]):
        if ck not in xbrl.index:
            continue
        row = xbrl.loc[ck]
        rev20 = row.get("revenue_2020")
        rev21 = row.get("revenue_2021")
        gp20 = row.get("gross_profit_2020")
        oi20 = row.get("operating_income_2020")
        ni20 = row.get("net_income_2020")
        at20 = row.get("assets_2020")
        eq20 = row.get("equity_2020")
        debt20 = row.get("long_term_debt_2020")
        cash20 = row.get("cash_2020")
        rnd20 = row.get("rnd_2020")
        sh20 = row.get("shares_2020")
        pr20 = dec20_price.get(ck)

        mcap = (pr20 * sh20) if (pr20 and pd.notna(sh20) and sh20 > 1e4) else None
        if mcap and mcap > 1e6:
            if pd.notna(rev20) and rev20 > 1e6:
                d_val = float(debt20) if (pd.notna(debt20) and debt20 > 0) else 0.0
                c_val = float(cash20) if (pd.notna(cash20) and cash20 > 0) else 0.0
                ev = mcap + d_val - c_val
                if ev > 1e6:
                    evs = ev / float(rev20)
                    if 0.05 <= evs <= 100.0:
                        raw_metrics["log_EV_Sales"][i] = math.log(evs)
            if pd.notna(eq20) and eq20 > 1e6:
                pb = mcap / float(eq20)
                if 0.05 <= pb <= 50.0:
                    raw_metrics["log_PB"][i] = math.log(pb)

        if pd.notna(rev20) and rev20 > 1e6:
            if pd.notna(gp20):
                gm = float(gp20) / float(rev20)
                if -1.0 <= gm <= 1.0:
                    raw_metrics["Gross_Margin"][i] = gm
            if pd.notna(oi20):
                om = float(oi20) / float(rev20)
                if -2.0 <= om <= 1.0:
                    raw_metrics["Op_Margin"][i] = om
            if pd.notna(rnd20) and rnd20 >= 0:
                rd = float(rnd20) / float(rev20)
                if 0.0 <= rd <= 2.0:
                    raw_metrics["RnD_Sales"][i] = rd
            if pd.notna(rev21) and rev21 > 0:
                gr = (float(rev21) - float(rev20)) / float(rev20)
                if -0.9 <= gr <= 5.0:
                    raw_metrics["Rev_Growth_2021"][i] = gr
        if pd.notna(at20) and at20 > 1e6 and pd.notna(ni20):
            roa = float(ni20) / float(at20)
            if -1.0 <= roa <= 1.0:
                raw_metrics["ROA"][i] = roa

    # Winsorize each fundamental metric at [2%, 98%]
    for k, arr in raw_metrics.items():
        ok = np.isfinite(arr)
        if ok.sum() > 50:
            lo, hi = np.quantile(arr[ok], [0.02, 0.98])
            arr[ok] = np.clip(arr[ok], lo, hi)
        print(f"  [B2 Metric] {k:18s}: valid firms = {int(ok.sum())}", flush=True)

    print(f"  [B1 Returns] firms with >=18 post-2020 monthly returns (2021-2022): {int(has_ret_mask.sum())}", flush=True)
    return ret_mat, ex_ret_mat, has_ret_mask, raw_metrics


def main() -> None:
    t_start = time.time()
    sec_df = pd.read_parquet(BENCH_DIR / "eval_sec_corpus.parquet")
    n = len(sec_df)
    ciks = sec_df["cik"].tolist()
    cik_to_idx = {c: i for i, c in enumerate(ciks)}
    sic4 = sec_df["sic4"].fillna("").astype(str).values
    sic3 = sec_df["sic3"].fillna("").astype(str).values
    groups = sec_df["corporate_group_id"].fillna("").astype(str).values
    splits = sec_df["split"].values
    test_idx = np.flatnonzero(splits == "test")
    val_test_idx = np.flatnonzero((splits == "test") | (splits == "val"))

    print(f"Loaded SEC corpus: N={n} | test={len(test_idx)} | val+test={len(val_test_idx)}", flush=True)

    # 1) Prepare B1 (Returns) & B2 (XBRL Fundamentals + Multiples)
    ret_mat, ex_ret_mat, has_ret_mask, fund_metrics = prepare_returns_and_fundamentals(sec_df)

    # 2) Prepare B3 (DEF 14A test peers) & Hoberg-Phillips TNIC-3 / ETNIC-3 matrices
    def14a = pd.read_parquet(BENCH_DIR / "eval_def14a_edges.parquet")
    def14a_in = def14a[def14a["in_10k_both"]]
    def14a_peers: dict[int, set[int]] = defaultdict(set)
    for sc, tc in zip(def14a_in["source_cik"], def14a_in["target_cik"]):
        if sc in cik_to_idx and tc in cik_to_idx:
            def14a_peers[cik_to_idx[sc]].add(cik_to_idx[tc])
    def14a_mutual: dict[int, set[int]] = {
        i: {j for j in ps if i in def14a_peers.get(j, set())} for i, ps in def14a_peers.items()
    }
    def14a_test_q = [int(i) for i in test_idx if len(def14a_peers.get(int(i), set())) > 0]

    hp_tnic_mat, hp_tnic_cov = build_hp_matrix(PUB_DIR / "hp_tnic3_2020.parquet", cik_to_idx, n)
    hp_etnic_mat, hp_etnic_cov = build_hp_matrix(PUB_DIR / "hp_etnic3_2020.parquet", cik_to_idx, n)
    hp_both_cov = hp_tnic_cov & hp_etnic_cov
    def14a_test_hp_q = [i for i in def14a_test_q if i in hp_both_cov]
    test_hp_idx = np.array([int(i) for i in test_idx if int(i) in hp_both_cov], dtype=np.int32)
    print(
        f"  [HP Coverage] TNIC3={len(hp_tnic_cov)}, ETNIC3={len(hp_etnic_cov)}, both={len(hp_both_cov)} | "
        f"test_hp={len(test_hp_idx)} | DEF14A test_all={len(def14a_test_q)}, test_hp={len(def14a_test_hp_q)}",
        flush=True,
    )

    # 3) Prepare B4 (DEFM14A / SC 14D-9 M&A Fairness Opinion Peers — Zero-Shot Out-of-Domain!)
    fo_edges_p = PUB_DIR / "defm14a_fairness_opinion_edges.parquet"
    fo_peers: dict[int, set[int]] = defaultdict(set)
    fo_all_q: list[int] = []
    fo_test_q: list[int] = []
    fo_hp_q: list[int] = []
    if fo_edges_p.exists():
        fo_e = pd.read_parquet(fo_edges_p)
        fo_in = fo_e[fo_e["in_10k_both"]]
        for sc, tc in zip(fo_in["source_cik"], fo_in["target_cik"]):
            if sc in cik_to_idx and tc in cik_to_idx:
                fo_peers[cik_to_idx[sc]].add(cik_to_idx[tc])
        fo_all_q = sorted([i for i, ps in fo_peers.items() if len(ps) >= 1])
        fo_test_q = [i for i in fo_all_q if splits[i] == "test"]
        fo_hp_q = [i for i in fo_all_q if i in hp_both_cov]
        print(
            f"  [B4 M&A Fairness Opinions] targets w/ >=1 in-10k banker peer: "
            f"all={len(fo_all_q)}, held-out test={len(fo_test_q)}, HP-overlap={len(fo_hp_q)}",
            flush=True,
        )

    # 4) Prepare B5 (SEC Form 13F Co-Holdings)
    h13f_mat = sparse.load_npz(PUB_DIR / "sec_13f_holdings_matrix.npz")
    h13f_ciks = json.loads((PUB_DIR / "sec_13f_ciks.json").read_text())["ciks"]
    # Reorder h13f_mat rows to match eval_sec_corpus row order!
    h13f_map = {c: i for i, c in enumerate(h13f_ciks)}
    perm_13f = [h13f_map[c] for c in ciks]
    h13f_mat = h13f_mat[perm_13f].tocsr()

    # 5) Prepare B6A (S&P 500 GICS)
    sp500 = pd.read_parquet(PUB_DIR / "sp500_gics.parquet")
    sp500 = sp500[sp500["in_sec_10k"]].drop_duplicates(subset=["cik"])
    sp500_idx = np.array([cik_to_idx[c] for c in sp500["cik"]], dtype=np.int32)
    gics_sector = np.full(n, "", dtype=object)
    gics_sub = np.full(n, "", dtype=object)
    for row in sp500.itertuples(index=False):
        ii = cik_to_idx[row.cik]
        gics_sector[ii] = row.gics_sector
        gics_sub[ii] = row.gics_sub_industry
    sp500_val_test = np.array([i for i in sp500_idx if splits[i] in ("val", "test")], dtype=np.int32)
    print(f"  [B6A S&P 500 GICS] matched={len(sp500_idx)} (val+test={len(sp500_val_test)})", flush=True)

    # 6) Prepare B6B (WikiCompany2Industry) & B6C (IndustryBench)
    wdf = pd.read_parquet(PUB_DIR / "wikicompany2industry.parquet")
    wiki_texts = pd.read_parquet(CACHE_DIR / "index_wikicompany.parquet")["text"].tolist()
    ib_uniq_q = pd.read_parquet(CACHE_DIR / "index_ib_queries.parquet")["text"].tolist()
    ib_q_text_to_i = {t: i for i, t in enumerate(ib_uniq_q)}

    # 7) Build SIC-4, SIC-3, and BM25 baseline similarity matrices
    sic4_sim = (sic4[:, None] == sic4[None, :]).astype(np.float32) * 2.0 - 1.0  # +1 same SIC-4, -1 else
    sic4_sim[sic4 == "", :] = -1.0
    sic4_sim[:, sic4 == ""] = -1.0
    sic3_sim = (sic3[:, None] == sic3[None, :]).astype(np.float32) * 2.0 - 1.0
    sic3_sim[sic3 == "", :] = -1.0
    sic3_sim[:, sic3 == ""] = -1.0
    bm25_sim = build_bm25_similarity(sec_df["raw_text"].fillna("").astype(str).tolist())

    # Assemble all evaluation entries: (label, sim_mat, min_score_or_None, optional_npz_info)
    # Run non-neural Finance/Lexical baselines first
    results: dict[str, Any] = {
        "metadata": {
            "n_sec_corpus": n,
            "n_test_firms": len(test_idx),
            "n_test_hp_overlap": len(test_hp_idx),
            "n_def14a_test": len(def14a_test_q),
            "n_def14a_test_hp": len(def14a_test_hp_q),
            "n_fairness_opinions_all": len(fo_all_q),
            "n_fairness_opinions_test": len(fo_test_q),
            "n_fairness_opinions_hp": len(fo_hp_q),
            "n_sp500": len(sp500_idx),
        },
        "models": {},
    }

    def eval_one_sim(label: str, sim_mat: np.ndarray, sparse_min: float | None = None) -> dict[str, Any]:
        ms = -1e8 if sparse_min is None else sparse_min
        out: dict[str, Any] = {}

        # B1: Post-2020 Monthly Stock Return Comovement (strictly held-out test firms AND HP-overlap test firms)
        q_ret_test = test_idx[has_ret_mask[test_idx]]
        nb5_t = get_topk_neighbors(sim_mat, q_ret_test, has_ret_mask, groups, k=5, min_score=ms)
        nb10_t = get_topk_neighbors(sim_mat, q_ret_test, has_ret_mask, groups, k=10, min_score=ms)
        out["B1_returns_test"] = eval_b1_return_comovement(nb5_t, nb10_t, ret_mat, ex_ret_mat)

        q_ret_hp = test_hp_idx[has_ret_mask[test_hp_idx]]
        nb5_hp = get_topk_neighbors(sim_mat, q_ret_hp, has_ret_mask, groups, k=5, min_score=ms)
        nb10_hp = get_topk_neighbors(sim_mat, q_ret_hp, has_ret_mask, groups, k=10, min_score=ms)
        out["B1_returns_test_hp"] = eval_b1_return_comovement(nb5_hp, nb10_hp, ret_mat, ex_ret_mat)

        # B2: Valuation Multiples & Fundamental Homogeneity (held-out test + HP-overlap test)
        out["B2_fundamentals_test"] = eval_b2_fundamentals_and_multiples(sim_mat, test_idx, groups, fund_metrics, k=10, min_score=ms)
        out["B2_fundamentals_test_hp"] = eval_b2_fundamentals_and_multiples(sim_mat, test_hp_idx, groups, fund_metrics, k=10, min_score=ms)

        # B3: DEF 14A Board Peers (all held-out test + exact HP-overlap test!)
        out["B3_def14a_test_all"] = eval_peer_retrieval_from_sim(sim_mat, def14a_test_q, def14a_peers, sic4, min_valid_score=sparse_min)
        out["B3_def14a_test_hp_all"] = eval_peer_retrieval_from_sim(sim_mat, def14a_test_hp_q, def14a_peers, sic4, min_valid_score=sparse_min)
        out["B3_def14a_test_hp_xsic"] = eval_peer_retrieval_from_sim(sim_mat, def14a_test_hp_q, def14a_peers, sic4, cross_sic_only=True, min_valid_score=sparse_min)
        out["B3_def14a_test_hp_mutual"] = eval_peer_retrieval_from_sim(sim_mat, def14a_test_hp_q, def14a_mutual, sic4, min_valid_score=sparse_min)

        # B4: Zero-Shot M&A Fairness Opinion Comparables (DEFM14A / SC 14D-9)
        if fo_all_q:
            out["B4_fairness_all"] = eval_peer_retrieval_from_sim(sim_mat, fo_all_q, fo_peers, sic4, min_valid_score=sparse_min)
            out["B4_fairness_all_xsic"] = eval_peer_retrieval_from_sim(sim_mat, fo_all_q, fo_peers, sic4, cross_sic_only=True, min_valid_score=sparse_min)
            out["B4_fairness_test"] = eval_peer_retrieval_from_sim(sim_mat, fo_test_q, fo_peers, sic4, min_valid_score=sparse_min)
            out["B4_fairness_hp"] = eval_peer_retrieval_from_sim(sim_mat, fo_hp_q, fo_peers, sic4, min_valid_score=sparse_min)

        # B5: Institutional 13F Co-Holdings (held-out test + HP-overlap test)
        out["B5_13f_test"] = eval_b5_13f_coholdings(sim_mat, test_idx, groups, h13f_mat, min_score=ms)
        out["B5_13f_test_hp"] = eval_b5_13f_coholdings(sim_mat, test_hp_idx, groups, h13f_mat, min_score=ms)

        # B6A: S&P 500 GICS (all 419 + held-out val+test)
        out["B6A_sp500_gics_all"] = eval_b6_sp500_gics(sim_mat, sp500_idx, gics_sector, gics_sub, min_valid_score=sparse_min)
        out["B6A_sp500_gics_valtest"] = eval_b6_sp500_gics(
            sim_mat, sp500_idx, gics_sector, gics_sub, query_subset=sp500_val_test, min_valid_score=sparse_min
        )
        print(
            f"  [{label:26s}] RetEx@10={out['B1_returns_test_hp']['excess_corr@10']:5.2f} "
            f"FM_R2={out['B1_returns_test_hp']['fm_R2@10']:5.2f} | "
            f"EV/S_R2={out['B2_fundamentals_test_hp']['log_EV_Sales']['R2']:5.2f} | "
            f"14A_HP={out['B3_def14a_test_hp_all']['NDCG@10']:5.2f} (xSIC={out['B3_def14a_test_hp_xsic']['NDCG@10']:5.2f}) | "
            f"MA_FO={out.get('B4_fairness_all', {}).get('NDCG@10', 0):5.2f} | "
            f"13F={out['B5_13f_test_hp']['graded_NDCG@10']:5.2f} | "
            f"GICS_Sub={out['B6A_sp500_gics_all']['GICS_SubInd_NDCG@10']:5.2f}",
            flush=True,
        )
        return out

    print("\n=== EVALUATING CLASSICAL, LEXICAL & HOBERG-PHILLIPS BASELINES ===", flush=True)
    for label, mat, smin in [
        ("SIC-4 (exact)", sic4_sim, 0.0),
        ("SIC-3 (exact)", sic3_sim, 0.0),
        ("BM25 (Okapi 10-K)", bm25_sim, None),
        ("Hoberg-Phillips TNIC-3", hp_tnic_mat, 0.0),
        ("Hoberg-Phillips ETNIC-3", hp_etnic_mat, 0.0),
    ]:
        results["models"][label] = eval_one_sim(label, mat, sparse_min=smin)

    print("\n=== EVALUATING NEURAL EMBEDDING MODELS ===", flush=True)
    eval_plan: list[tuple[str, str, int | None]] = [
        ("bge-m3 (1024d)", "bge_m3", 1024),
        ("FinLang-Investopedia (768d)", "finlang_investopedia", 768),
        ("gte-Qwen2-7B (3584d)", "gte_qwen2_7b", None),
        ("A0 Qwen3-8B (1024d)", "A0_qwen3_8b", 1024),
        ("A0 Nemotron3-8B (1024d)", "A0_nemotron3_8b", 1024),
        ("A1 Qwen3-8B TaxOnly (1024d)", "A1_qwen3_8b_tax", 1024),
        ("A3 CompanySim-Qwen3 (512d)", "A3_qwen3_8b", 512),
        ("A3 CompanySim-Qwen3 (1024d)", "A3_qwen3_8b", 1024),
        ("A3 CompanySim-Qwen3 (4096d)", "A3_qwen3_8b", 4096),
        ("A5 CompanySim-Nemo3 (512d)", "A5_nemotron3_8b", 512),
        ("A5 CompanySim-Nemo3 (1024d)", "A5_nemotron3_8b", 1024),
        ("A5 CompanySim-Nemo3 (4096d)", "A5_nemotron3_8b", 4096),
    ]

    loaded_npz: dict[str, Any] = {}
    for label, key, dim in eval_plan:
        npz_p = CACHE_DIR / f"{key}.npz"
        if not npz_p.exists():
            print(f"  [MISSING CACHE] skipping {label} ({npz_p.name})", flush=True)
            continue
        if key not in loaded_npz:
            loaded_npz[key] = np.load(npz_p)
        z = loaded_npz[key]

        Q_sec = slice_norm(z["sec_raw_q"], dim)
        D_sec = slice_norm(z["sec_raw_d"], dim)
        sim_mat = (Q_sec @ D_sec.T).astype(np.float32)

        res = eval_one_sim(label, sim_mat, sparse_min=None)

        # Also evaluate Cross-Format (Gemma Profile -> Raw 10-K) on M&A Fairness Opinions!
        if fo_all_q:
            Q_gem = slice_norm(z["sec_gemma_q"], dim)
            sim_gem = (Q_gem @ D_sec.T).astype(np.float32)
            res["B4_fairness_gemma_to_raw_all"] = eval_peer_retrieval_from_sim(sim_gem, fo_all_q, fo_peers, sic4)

        # B6B: FinanceMTEB/WikiCompany2Industry-en
        wiki_e = slice_norm(z["wiki_emb"], dim)
        res["B6B_finmteb_wikicompany"] = eval_b6_wikicompany(wiki_e, wiki_texts, wdf)

        # B6C: IndustryBench NAICS-L6 & SIC-L4
        ib_q = slice_norm(z["ib_uniq_q"], dim)
        ib_nc = slice_norm(z["ib_naics_c"], dim)
        ib_sc = slice_norm(z["ib_sic_c"], dim)
        res["B6C_industrybench_naics_l6"] = eval_b6_industrybench(ib_q, ib_nc, ib_q_text_to_i, RAW_IB / "naics-l6-graded")
        res["B6C_industrybench_sic_l4"] = eval_b6_industrybench(ib_q, ib_sc, ib_q_text_to_i, RAW_IB / "sic-l4-graded")

        print(
            f"      -> ExtBench | WikiComp V={res['B6B_finmteb_wikicompany']['V_measure']:5.2f} | "
            f"IB-NAICS6={res['B6C_industrybench_naics_l6']['NDCG@10_graded']:5.2f} | "
            f"IB-SIC4={res['B6C_industrybench_sic_l4']['NDCG@10_graded']:5.2f}",
            flush=True,
        )
        results["models"][label] = res

    out_json = OUT_DIR / "public_firms_full_benchmark.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\n=== SAVED FULL PUBLIC-FIRM BENCHMARK RESULTS -> {out_json} ({time.time()-t_start:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
