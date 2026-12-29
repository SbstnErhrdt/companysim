#!/usr/bin/env python3
"""C7: Single Deterministic Master Evaluation Pipeline for CompanySim (all models + all Stage-2 ablations).

Guarantees:
  - One deterministic cosine-ranking function (`np.lexsort((idx, -sims))`) across EVERY suite & model
  - Identical corporate-group / self exclusion rules everywhere
  - Unified 10,000-draw bootstrap inference across all valuation, return, 13F, and retrieval contrasts
  - Strict separation of M&A test subsets (N=120 all, N=106 ETNIC-covered, N=95 joint TNIC+ETNIC)
    plus C2 Dual-Audit subsets (N=108 valid trading, N=96 no-SPAC, N=92 ETNIC-no-SPAC, N=84 joint-no-SPAC)
  - Both true R^2_OOS AND squared Pearson r^2 for EV/Sales subsamples (non-financial, profitable, loss-making)
  - C4-verified true 2021-2025 first-time IPO cohort (N=469 total, N=108 peers, N=59 clean PE-backed, N=32 named PE)
    with strictly identical common-support N across all models including OpenAI
  - Full forensic audit block (A1 DEF 14A year distribution, A4 negative-sampling rates, A8 exact denominators,
    cross-SIC random baselines 97.8% / 97.3%).

Saves:
  COMPANYSIM_DATA_ROOT/artifacts/benchmarks/public_firms/stage2_c7_unified_master.json
"""
from __future__ import annotations

import json
import os
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse, stats

T18 = Path(os.environ.get("COMPANYSIM_DATA_ROOT", "."))
BENCH_DIR = T18 / "data/benchmarks"
PUB_DIR = T18 / "data/public_benchmarks"
PE_DIR = PUB_DIR / "pe_applications"
RAW_IB = T18 / "data/raw/industrybench"
PF_CACHE = T18 / "artifacts/public_firm_cache"
OA_CACHE = T18 / "artifacts/openai_cache"
S2_CACHE = T18 / "artifacts/stage2_cache"
OUT_JSON = T18 / "artifacts/benchmarks/public_firms/stage2_c7_unified_master.json"

PE_SECTOR_TO_SIC2 = {
    "IT-Services und Software": {"73", "35", "36", "48", "87"},
    "Healthcare": {"28", "38", "80", "50", "51"},
    "Industrie und IndustryTech": {"33", "34", "35", "36", "37", "38", "28", "30"},
    "Umwelt, Energie und Infrastruktur": {"15", "16", "17", "48", "49", "35", "36", "13"},
    "Business Services": {"73", "87", "42", "47", "50", "30", "26", "72"},
    "Engineering": {"34", "35", "36", "37", "38", "87"},
    "Infrastructure": {"15", "16", "17", "24", "32", "34", "35", "36", "48", "49"},
    "Materials Solutions": {"28", "30", "32", "33", "34", "35", "38"},
}

DISC10 = 1.0 / np.log2(np.arange(2, 12, dtype=np.float64))


def l2_norm(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def det_topk(Q: np.ndarray, D: np.ndarray, k: int = 10, excl_sets: list[set[int]] | None = None, valid_doc_mask: np.ndarray | None = None) -> np.ndarray:
    """Strictly deterministic top-k via np.lexsort((idx, -row)) in float64."""
    sims = l2_norm(Q) @ l2_norm(D).T
    M = D.shape[0]
    idx = np.arange(M, dtype=np.int32)
    out = np.empty((Q.shape[0], k), dtype=np.int32)
    if valid_doc_mask is not None:
        sims[:, ~valid_doc_mask] = -np.inf
    for i in range(Q.shape[0]):
        row = sims[i]
        if excl_sets is not None:
            row = row.copy()
            for ex in excl_sets[i]:
                if 0 <= ex < M:
                    row[ex] = -np.inf
        out[i] = np.lexsort((idx, -row))[:k]
    return out


def ndcg10_binary(top10: np.ndarray, rel_sets: list[set[int]]) -> np.ndarray:
    scores = np.zeros(len(rel_sets), dtype=np.float64)
    for i, rel in enumerate(rel_sets):
        if not rel:
            continue
        dcg = 0.0
        for r, idx in enumerate(top10[i]):
            if int(idx) in rel:
                dcg += DISC10[r]
        idcg = float(DISC10[: min(10, len(rel))].sum())
        scores[i] = 100.0 * (dcg / idcg if idcg > 0 else 0.0)
    return scores


def ndcg10_graded_code(top10: np.ndarray, q_codes: list[str], d_codes: list[str], levels: tuple[int, ...]) -> np.ndarray:
    """Exponential graded NDCG@10 matching 11_eval_companysim_suite.py (rel = number of matching prefix levels)."""
    n_q = len(q_codes)
    # Precompute code prefix counts in gallery for ideal DCG
    from collections import Counter
    cnt_by_lvl = {L: Counter(c[:L] for c in d_codes) for L in levels}

    scores = np.zeros(n_q, dtype=np.float64)
    for i, qc in enumerate(q_codes):
        dcg = 0.0
        for r, di in enumerate(top10[i]):
            dc = d_codes[int(di)]
            rel = sum(1 for L in levels if len(qc) >= L and len(dc) >= L and qc[:L] == dc[:L])
            if rel > 0:
                dcg += ((2.0 ** rel) - 1.0) * DISC10[r]
        # Ideal gains excluding self (subtract 1 from finest level if query is in gallery -> conservative approx via max counts)
        gains = []
        # Exact counts per grade (from highest grade down)
        prev = 0
        for g_idx, L in enumerate(reversed(levels)):
            grade = len(levels) - g_idx
            c_tot = max(cnt_by_lvl[L][qc[:L]] - 1, 0) if len(qc) >= L else 0
            c_exact = max(c_tot - prev, 0)
            prev = max(prev, c_tot)
            need = min(10 - len(gains), c_exact)
            gains.extend([(2.0 ** grade) - 1.0] * need)
            if len(gains) >= 10:
                break
        idcg = float(sum(g * DISC10[r] for r, g in enumerate(gains[:10])))
        scores[i] = 100.0 * (dcg / idcg) if idcg > 0 else np.nan
    return scores


def paired_firm_boot(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42) -> dict[str, Any]:
    ok = np.isfinite(a) & np.isfinite(b)
    av, bv = a[ok], b[ok]
    diff = av - bv
    obs = float(diff.mean())
    t_stat, p_t = stats.ttest_rel(av, bv)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    bmeans = diff[idx].mean(axis=1)
    lo, hi = np.percentile(bmeans, [2.5, 97.5])
    return {
        "N": int(len(diff)),
        "model": round(float(av.mean()), 2),
        "base": round(float(bv.mean()), 2),
        "delta_pp": round(obs, 2),
        "ci95_pp": [round(float(lo), 2), round(float(hi), 2)],
        "t": round(float(t_stat), 2),
        "p_t": float(p_t),
        "n_boot": n_boot,
    }


def compute_forensic_audits(sec_df: pd.DataFrame) -> dict[str, Any]:
    """Compute A1 (DEF 14A years), A4 (negative rates), A8 (denominators), and 3.2 (cross-SIC random baselines)."""
    tr = pd.read_parquet(BENCH_DIR / "train_query_groups.parquet")
    def_e = pd.read_parquet(BENCH_DIR / "eval_def14a_edges.parquet")
    fo_e = pd.read_parquet(PUB_DIR / "defm14a_fairness_opinion_edges.parquet")
    wd = pd.read_parquet(BENCH_DIR / "eval_wikidata_de_en.parquet")

    sec_df = sec_df.copy()
    sec_df["cik10"] = sec_df["cik"].astype(str).str.zfill(10)
    sic4_by_cik = dict(zip(sec_df["cik10"], sec_df["sic4"].astype(str)))
    gid_by_cik = dict(zip(sec_df["cik10"], sec_df["corporate_group_id"].astype(str)))
    split_by_cik = dict(zip(sec_df["cik10"], sec_df["split"].astype(str)))

    # A1: DEF 14A year distribution of the 16,097 P1 training pairs
    def_e["source_cik"] = def_e["source_cik"].astype(str).str.zfill(10)
    def_e["target_cik"] = def_e["target_cik"].astype(str).str.zfill(10)
    date_by_pair = dict(zip(zip(def_e["source_cik"], def_e["target_cik"]), def_e["def14a_date"].astype(str)))

    p1 = tr[tr["pillar"] == "def14a_board_peer"]
    p1_years = []
    p1_cross = 0
    for qid, pid in zip(p1["query_id"].astype(str), p1["pos_id"].astype(str)):
        sc = qid.split(":")[1].zfill(10)
        tc = pid.split(":")[1].zfill(10)
        dt = date_by_pair.get((sc, tc), "")
        p1_years.append(dt[:4] if len(dt) >= 4 else "unknown")
        if sic4_by_cik.get(sc, "a") != sic4_by_cik.get(tc, "b"):
            p1_cross += 1
    yr_counts = pd.Series(p1_years).value_counts().sort_index().to_dict()
    post_2022 = sum(v for k, v in yr_counts.items() if k.isdigit() and int(k) > 2022)
    le_2020 = sum(v for k, v in yr_counts.items() if k.isdigit() and int(k) <= 2020)

    # 3.2: Cross-SIC observed vs random-candidate baseline (excluding same corporate group, link-weighted)
    all_ciks = sec_df["cik10"].tolist()
    from collections import Counter
    sic_counts = Counter(sic4_by_cik.values())
    gid_counts = Counter(gid_by_cik.values())
    N_gal = len(all_ciks)

    def random_cross_sic_rate(src_ciks: list[str]) -> float:
        rates = []
        for sc in src_ciks:
            if sc not in sic4_by_cik:
                continue
            s4 = sic4_by_cik[sc]
            sg = gid_by_cik[sc]
            elig = N_gal - gid_counts[sg]
            # Same-SIC non-same-group candidates (approx: subtract 1 for self; exact check below)
            same_sic_non_grp = sum(1 for c in all_ciks if sic4_by_cik[c] == s4 and gid_by_cik[c] != sg)
            rates.append(1.0 - same_sic_non_grp / max(elig, 1))
        return round(100.0 * float(np.mean(rates)), 2)

    def_in = def_e[def_e["in_10k_both"] == True]
    def_cross_in = sum(1 for s, t in zip(def_in["source_cik"], def_in["target_cik"]) if sic4_by_cik.get(s) != sic4_by_cik.get(t))

    fo_in = fo_e[fo_e["in_10k_both"] == True].copy()
    fo_in["source_cik"] = fo_in["source_cik"].astype(str).str.zfill(10)
    fo_in["target_cik"] = fo_in["target_cik"].astype(str).str.zfill(10)
    fo_test_e = fo_in[fo_in["source_cik"].map(split_by_cik) == "test"]
    fo_cross_all = sum(1 for s, t in zip(fo_in["source_cik"], fo_in["target_cik"]) if sic4_by_cik.get(s) != sic4_by_cik.get(t))
    fo_cross_test = sum(1 for s, t in zip(fo_test_e["source_cik"], fo_test_e["target_cik"]) if sic4_by_cik.get(s) != sic4_by_cik.get(t))

    def_undir = set()
    for s, t in zip(def_in["source_cik"], def_in["target_cik"]):
        def_undir.add((s, t))
        def_undir.add((t, s))
    fo_novel_all = sum(1 for s, t in zip(fo_in["source_cik"], fo_in["target_cik"]) if (s, t) not in def_undir)
    fo_novel_test = sum(1 for s, t in zip(fo_test_e["source_cik"], fo_test_e["target_cik"]) if (s, t) not in def_undir)

    # A4: Negative same-2digit breakdown
    neg_audit = {}
    for pil in tr["pillar"].unique():
        sub = tr[tr["pillar"] == pil]
        s2 = 0
        for qi, njs in zip(sub["query_industry"].astype(str), sub["neg_industries_json"]):
            qc = qi.split(":", 1)[1] if ":" in qi else qi
            nis = json.loads(njs)
            nc = nis[0].split(":", 1)[1] if nis and ":" in str(nis[0]) else ""
            if len(qc) >= 2 and len(nc) >= 2 and qc[:2] == nc[:2]:
                s2 += 1
        neg_audit[pil] = {"n": int(len(sub)), "same_2digit_pct": round(100.0 * s2 / len(sub), 2)}

    # A8: DE Wiki 152 breakdown
    def_src = set(def_e["source_cik"])
    wd152 = wd[(wd["split"] == "test") & (wd["cik"].astype(str).str.zfill(10).isin(def_src))].copy()
    wd152["cik10"] = wd152["cik"].astype(str).str.zfill(10)
    wd152["sec_split"] = wd152["cik10"].map(split_by_cik).fillna("not_in_sec_gallery")

    return {
        "A1_p1_def14a_year_distribution": {
            "total_p1_groups": int(len(p1)),
            "by_year": {str(k): int(v) for k, v in yr_counts.items()},
            "post_2022_count": int(post_2022),
            "post_2022_pct": round(100.0 * post_2022 / len(p1), 2),
            "le_2020_count": int(le_2020),
            "le_2020_pct": round(100.0 * le_2020 / len(p1), 2),
        },
        "A4_negative_same_2digit_pct": neg_audit,
        "A8_and_3_2_cross_sic_and_denominators": {
            "def14a_in_corpus_edges": int(len(def_in)),
            "def14a_in_corpus_cross_sic_pct": round(100.0 * def_cross_in / len(def_in), 2),
            "def14a_p1_train_cross_sic_pct": round(100.0 * p1_cross / len(p1), 2),
            "def14a_random_candidate_cross_sic_pct": random_cross_sic_rate(def_in["source_cik"].tolist()),
            "ma_in_corpus_edges": int(len(fo_in)),
            "ma_in_corpus_cross_sic_pct": round(100.0 * fo_cross_all / len(fo_in), 2),
            "ma_test_edges": int(len(fo_test_e)),
            "ma_test_cross_sic_pct": round(100.0 * fo_cross_test / len(fo_test_e), 2),
            "ma_random_candidate_cross_sic_pct": random_cross_sic_rate(fo_in["source_cik"].tolist()),
            "ma_novel_non_def14a_all_pct": round(100.0 * fo_novel_all / len(fo_in), 2),
            "ma_novel_non_def14a_test_pct": round(100.0 * fo_novel_test / len(fo_test_e), 2),
            "wd_152_rows": int(len(wd152)),
            "wd_152_unique_ciks": int(wd152["cik10"].nunique()),
            "wd_152_by_sec_split_rows": wd152["sec_split"].value_counts().to_dict(),
            "wd_152_unique_sec_test_ciks": int(wd152[wd152["sec_split"] == "test"]["cik10"].nunique()),
        },
    }


def main() -> None:
    t0 = time.time()
    sec_df = pd.read_parquet(BENCH_DIR / "eval_sec_corpus.parquet").reset_index(drop=True)
    sec_df["cik10"] = sec_df["cik"].astype(str).str.zfill(10)
    N_sec = len(sec_df)
    idx_by_cik = {c: i for i, c in enumerate(sec_df["cik10"])}
    gids = sec_df["corporate_group_id"].astype(str).tolist()
    splits = sec_df["split"].astype(str).tolist()
    sic4s = sec_df["sic4"].astype(str).tolist()
    sic2s = [s[:2] for s in sic4s]
    grp_members: dict[str, set[int]] = {}
    for i, g in enumerate(gids):
        grp_members.setdefault(g, set()).add(i)
    excl_groups = [grp_members[g] for g in gids]

    print("[C7] Running forensic audits (A1, A4, A8, 3.2)...", flush=True)
    forensic = compute_forensic_audits(sec_df)

    # Discover all cached models (main + OpenAI + Stage-2)
    candidate_models = [
        ("Base-Q", PF_CACHE / "A0_qwen3_8b.npz", S2_CACHE / "A0_qwen3_8b_extra.npz", 1024),
        ("Base-N", PF_CACHE / "A0_nemotron3_8b.npz", S2_CACHE / "A0_nemotron3_8b_extra.npz", 1024),
        ("TaxOnly-Q@250", PF_CACHE / "A1_qwen3_8b_tax.npz", S2_CACHE / "A1_qwen3_8b_tax_extra.npz", 1024),
        ("TaxOnly-Q@500", PF_CACHE / "A1_qwen3_8b_tax_500.npz", S2_CACHE / "A1_qwen3_8b_tax_500_extra.npz", 1024),
        ("CompanySim-Q", PF_CACHE / "A3_qwen3_8b.npz", S2_CACHE / "A3_qwen3_8b_extra.npz", 1024),
        ("CompanySim-N", PF_CACHE / "A5_nemotron3_8b.npz", S2_CACHE / "A5_nemotron3_8b_extra.npz", 1024),
        ("CompanySim-N-512", PF_CACHE / "A5_nemotron3_8b.npz", S2_CACHE / "A5_nemotron3_8b_extra.npz", 512),
        ("CompanySim-N-4096", PF_CACHE / "A5_nemotron3_8b.npz", S2_CACHE / "A5_nemotron3_8b_extra.npz", 4096),
        ("OpenAI-3-S", PF_CACHE / "openai_3_small.npz", OA_CACHE / "openai_3_small_extra.npz", 1536),
        ("OpenAI-3-L-1024", PF_CACHE / "openai_3_large.npz", OA_CACHE / "openai_3_large_extra.npz", 1024),
        ("OpenAI-3-L-3072", PF_CACHE / "openai_3_large.npz", OA_CACHE / "openai_3_large_extra.npz", 3072),
        # Stage-2 new models (auto-included whenever cached!)
        ("TaxOnly-N@200", PF_CACHE / "S2_taxonly_n_200.npz", S2_CACHE / "S2_taxonly_n_200_extra.npz", 1024),
        ("TaxOnly-N@600", PF_CACHE / "S2_taxonly_n_600.npz", S2_CACHE / "S2_taxonly_n_600_extra.npz", 1024),
        ("NoTax-N@600", PF_CACHE / "S2_notax_n_600.npz", S2_CACHE / "S2_notax_n_600_extra.npz", 1024),
        ("TaxOnly-Q-RandNeg@250", PF_CACHE / "S2_taxonly_q_randneg_250.npz", S2_CACHE / "S2_taxonly_q_randneg_250_extra.npz", 1024),
        ("TaxOnly-Q-RandNeg@500", PF_CACHE / "S2_taxonly_q_randneg_500.npz", S2_CACHE / "S2_taxonly_q_randneg_500_extra.npz", 1024),
        ("TaxOnly-Q-RandNeg@600", PF_CACHE / "S2_taxonly_q_randneg_600.npz", S2_CACHE / "S2_taxonly_q_randneg_600_extra.npz", 1024),
        ("CompanySim-N-Pre2021", PF_CACHE / "S2_pre2021_n_600.npz", S2_CACHE / "S2_pre2021_n_600_extra.npz", 1024),
        ("CompanySim-N-Seed123", PF_CACHE / "S2_seed123_n_600.npz", S2_CACHE / "S2_seed123_n_600_extra.npz", 1024),
    ]
    avail_models = [(n, pf, ex, d) for (n, pf, ex, d) in candidate_models if pf.exists()]
    print(f"[C7] Evaluating {len(avail_models)} cached models deterministically: {[m[0] for m in avail_models]}", flush=True)

    # Build HP & classical Top-10 maps (deterministic)
    hp_et = pd.read_parquet(PUB_DIR / "hp_etnic3_2020.parquet")
    hp_tn = pd.read_parquet(PUB_DIR / "hp_tnic3_2020.parquet")

    def build_hp(df_hp: pd.DataFrame) -> tuple[dict[int, list[int]], set[str]]:
        nbrs: dict[int, list[tuple[float, int]]] = {}
        cov = set()
        for c1, c2, s in zip(df_hp["cik1"].astype(str), df_hp["cik2"].astype(str), df_hp["score"]):
            c1, c2 = c1.zfill(10), c2.zfill(10)
            if c1 in idx_by_cik and c2 in idx_by_cik and c1 != c2:
                i1, i2 = idx_by_cik[c1], idx_by_cik[c2]
                if gids[i1] != gids[i2]:
                    nbrs.setdefault(i1, []).append((float(s), i2))
                    cov.add(c1)
        out = {}
        for i1, lst in nbrs.items():
            lst.sort(key=lambda x: (-x[0], x[1]))
            out[i1] = [x[1] for x in lst[:10]]
        return out, cov

    etnic_t10, etnic_cov = build_hp(hp_et)
    tnic_t10, tnic_cov = build_hp(hp_tn)

    # XBRL + Market Cap + Returns (24m & 60m)
    xbrl = pd.read_parquet(PUB_DIR / "sec_xbrl_fundamentals.parquet")
    ret_old = pd.read_parquet(PUB_DIR / "sec_monthly_returns_2019_2022.parquet")
    ret_old["cik10"] = ret_old["cik"].astype(str).str.zfill(10)
    ff5_25 = pd.read_csv(PE_DIR / "ff5_monthly_2019_2025.csv")
    if ff5_25["mkt_rf"].abs().max() > 1.0:
        for c in ["mkt_rf", "smb", "hml", "rmw", "cma", "rf"]:
            ff5_25[c] = ff5_25[c] / 100.0
    ff_by_ym = ff5_25.set_index("ym")

    # End-2020 MCap & XBRL ratios (exact filters documented in Appendix A)
    xb_map = xbrl.assign(cik10=xbrl["cik"].astype(str).str.zfill(10)).set_index("cik10")
    px_map = {}
    for ym in ["2020-12", "2021-01", "2020-11"]:
        sub = ret_old[ret_old["ym"] == ym]
        for c, px in zip(sub["cik10"], sub["raw_close"]):
            if c not in px_map and np.isfinite(px) and px > 0:
                px_map[c] = float(px)
    mcap = np.full(N_sec, np.nan)
    log_evs = np.full(N_sec, np.nan)
    log_pb = np.full(N_sec, np.nan)
    op_inc = np.full(N_sec, np.nan)
    for i, c in enumerate(sec_df["cik10"]):
        if c not in xb_map.index:
            continue
        r = xb_map.loc[c]
        if isinstance(r, pd.DataFrame):
            r = r.iloc[0]
        sh = float(r.get("shares_2020", np.nan))
        pr = px_map.get(c, np.nan)
        mc = pr * sh if (np.isfinite(pr) and np.isfinite(sh) and sh > 1e4) else np.nan
        if np.isfinite(mc) and mc > 1e6:
            mcap[i] = mc
            rev = float(r.get("revenue_2020", np.nan))
            eq = float(r.get("equity_2020", np.nan))
            ltd = float(r.get("long_term_debt_2020", np.nan))
            cash = float(r.get("cash_2020", np.nan))
            if np.isfinite(rev) and rev > 1e6:
                ev = mc + (ltd if (np.isfinite(ltd) and ltd > 0) else 0.0) - (cash if (np.isfinite(cash) and cash > 0) else 0.0)
                if ev > 1e6 and 0.05 <= ev / rev <= 100.0:
                    log_evs[i] = math.log(ev / rev)
            if np.isfinite(eq) and eq > 1e6 and 0.05 <= mc / eq <= 50.0:
                log_pb[i] = math.log(mc / eq)
        oi = float(r.get("operating_income_2020", np.nan))
        if np.isfinite(oi):
            op_inc[i] = oi

    for arr in (log_evs, log_pb):
        ok = np.isfinite(arr)
        lo, hi = np.percentile(arr[ok], [2, 98])
        arr[ok] = np.clip(arr[ok], lo, hi)

    # SIC-4 + Size baseline
    by_sic4: dict[str, list[int]] = {}
    for i, s4 in enumerate(sic4s):
        by_sic4.setdefault(s4, []).append(i)
    sic4_size_t10 = {}
    for i in range(N_sec):
        cands = [j for j in by_sic4[sic4s[i]] if j not in excl_groups[i]]
        if np.isfinite(mcap[i]):
            cands.sort(key=lambda j: (abs(math.log(mcap[j]) - math.log(mcap[i])) if np.isfinite(mcap[j]) else 1e9, j))
        sic4_size_t10[i] = cands[:10]

    # Preload raw cached embeddings for masked-gallery deterministic Top-10 (returns, multiples, 13F, S&P500)
    emb_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    t10_sec: dict[str, np.ndarray] = {}
    for mname, pf, _ex, dim in avail_models:
        z = np.load(pf)
        Q = l2_norm(z["sec_raw_q"][:, :dim])
        D = l2_norm(z["sec_raw_d"][:, :dim])
        emb_cache[mname] = (Q, D)
        t10_sec[mname] = det_topk(Q, D, k=10, excl_sets=excl_groups)

    def get_t10_on_valid_mask(mname: str, valid_doc_mask: np.ndarray, q_indices: list[int]) -> dict[int, list[int]]:
        """Deterministic Top-10 restricted to candidates where valid_doc_mask is True (matches 15_eval & 23_tier2!)."""
        if mname in ("ETNIC-3", "TNIC-3", "SIC-4+Size"):
            # Filter full ranked neighbor lists to valid_doc_mask!
            if mname == "ETNIC-3":
                src_hp = hp_et
            elif mname == "TNIC-3":
                src_hp = hp_tn
            else:
                out = {}
                for qi in q_indices:
                    cands = [j for j in by_sic4[sic4s[qi]] if j not in excl_groups[qi] and valid_doc_mask[j]]
                    if np.isfinite(mcap[qi]):
                        cands.sort(key=lambda j: (abs(math.log(mcap[j]) - math.log(mcap[qi])) if np.isfinite(mcap[j]) else 1e9, j))
                    out[qi] = cands[:10]
                return out
            # HP filtered to valid_doc_mask
            qset = set(q_indices)
            nbrs: dict[int, list[tuple[float, int]]] = {}
            for c1, c2, s in zip(src_hp["cik1"].astype(str), src_hp["cik2"].astype(str), src_hp["score"]):
                c1, c2 = c1.zfill(10), c2.zfill(10)
                if c1 in idx_by_cik and c2 in idx_by_cik and c1 != c2:
                    i1, i2 = idx_by_cik[c1], idx_by_cik[c2]
                    if i1 in qset and valid_doc_mask[i2] and gids[i1] != gids[i2]:
                        nbrs.setdefault(i1, []).append((float(s), i2))
            out = {}
            for qi in q_indices:
                lst = nbrs.get(qi, [])
                lst.sort(key=lambda x: (-x[0], x[1]))
                out[qi] = [x[1] for x in lst[:10]]
            return out
        else:
            Q, D = emb_cache[mname]
            t10 = det_topk(Q[q_indices], D, k=10, excl_sets=[excl_groups[qi] for qi in q_indices], valid_doc_mask=valid_doc_mask)
            return {qi: [int(p) for p in t10[k] if valid_doc_mask[int(p)]] for k, qi in enumerate(q_indices)}

    # Add baselines as dict[int, list[int]] for full-gallery scoring (M&A)
    t10_all: dict[str, dict[int, list[int]]] = {
        "ETNIC-3": etnic_t10,
        "TNIC-3": tnic_t10,
        "SIC-4+Size": sic4_size_t10,
    }
    for mname, arr in t10_sec.items():
        t10_all[mname] = {i: arr[i].tolist() for i in range(N_sec)}

    # =========================================================================
    # SUITE 1: CORE RETRIEVAL (SEC Comp Peers, Cross-SIC, Cold-Start, P->10K, ExioNAICS, DE-HR, DE->EN, DE->US 116)
    # =========================================================================
    def_e = pd.read_parquet(BENCH_DIR / "eval_def14a_edges.parquet")
    def_e["source_cik"] = def_e["source_cik"].astype(str).str.zfill(10)
    def_e["target_cik"] = def_e["target_cik"].astype(str).str.zfill(10)
    def_in = def_e[def_e["in_10k_both"] == True]
    rel_all_by_idx: dict[int, set[int]] = {}
    rel_xsic_by_idx: dict[int, set[int]] = {}
    rel_cold_by_idx: dict[int, set[int]] = {}
    for s, t in zip(def_in["source_cik"], def_in["target_cik"]):
        if s in idx_by_cik and t in idx_by_cik:
            si, ti = idx_by_cik[s], idx_by_cik[t]
            if splits[si] == "test" and gids[si] != gids[ti]:
                rel_all_by_idx.setdefault(si, set()).add(ti)
                if sic4s[si] != sic4s[ti]:
                    rel_xsic_by_idx.setdefault(si, set()).add(ti)
                if splits[ti] == "test":
                    rel_cold_by_idx.setdefault(si, set()).add(ti)

    q_comp = sorted(rel_all_by_idx.keys())
    q_xsic = sorted(rel_xsic_by_idx.keys())
    q_cold = sorted(rel_cold_by_idx.keys())
    test_doc_mask = np.array([s == "test" for s in splits], dtype=bool)

    exio_df = pd.read_parquet(BENCH_DIR / "eval_exionaics.parquet").reset_index(drop=True)
    exio_test_idx = np.flatnonzero((exio_df["split"] == "test").to_numpy())
    exio_codes = exio_df["naics6"].astype(str).tolist() if "naics6" in exio_df.columns else exio_df["industry_code"].astype(str).tolist()
    exio_gids = exio_df["corporate_group_id"].astype(str).tolist()
    exio_grp: dict[str, set[int]] = {}
    for i, g in enumerate(exio_gids):
        exio_grp.setdefault(g, set()).add(i)
    exio_excl = [exio_grp[exio_gids[i]] for i in exio_test_idx]

    dehr_df = pd.read_parquet(BENCH_DIR / "eval_de_handelsregister.parquet").reset_index(drop=True)
    dehr_test_idx = np.flatnonzero((dehr_df["split"] == "test").to_numpy())
    dehr_codes = dehr_df["nace4"].astype(str).tolist() if "nace4" in dehr_df.columns else dehr_df["industry_code"].astype(str).tolist()
    dehr_excl = [{int(i)} for i in dehr_test_idx]

    wd = pd.read_parquet(BENCH_DIR / "eval_wikidata_de_en.parquet").reset_index(drop=True)
    sec_test_ciks = set(sec_df.loc[sec_df["split"] == "test", "cik10"])
    wd116 = wd[wd["cik"].astype(str).str.zfill(10).isin(sec_test_ciks)].drop_duplicates("cik").reset_index(drop=True)
    wd116_ciks = wd116["cik"].astype(str).str.zfill(10).tolist()
    wd116_q_idx = [idx_by_cik[c] for c in wd116_ciks]
    wd116_rel = [rel_all_by_idx.get(qi, set()) for qi in wd116_q_idx]
    wd116_valid = [k for k, r in enumerate(wd116_rel) if len(r) > 0]
    wd116_excl = [excl_groups[wd116_q_idx[k]] for k in wd116_valid]
    wd116_rel_v = [wd116_rel[k] for k in wd116_valid]

    suite1 = {"N_comp": len(q_comp), "N_xsic": len(q_xsic), "N_cold": len(q_cold), "N_wd_paired_sec_test": len(wd116_valid), "models": {}}
    per_q_comp, per_q_xsic, per_q_p10k, per_q_de116_m, per_q_en116_m = {}, {}, {}, {}, {}

    for mname, pf, ex, dim in avail_models:
        z = np.load(pf)
        ze = np.load(ex) if ex.exists() else None
        # Comp, x-SIC, Cold-Start, P->10K
        sc_comp = ndcg10_binary(t10_sec[mname][q_comp], [rel_all_by_idx[i] for i in q_comp])
        sc_xsic = ndcg10_binary(t10_sec[mname][q_xsic], [rel_xsic_by_idx[i] for i in q_xsic])
        t10_cold = det_topk(z["sec_raw_q"][q_cold, :dim], z["sec_raw_d"][:, :dim], k=10, excl_sets=[excl_groups[i] for i in q_cold], valid_doc_mask=test_doc_mask)
        sc_cold = ndcg10_binary(t10_cold, [rel_cold_by_idx[i] for i in q_cold])
        # Use full 5,724 sec_gemma_q from _extra.npz if available, else pf if non-zero on all q_comp
        gem_q = ze["sec_gemma_q"] if (ze is not None and "sec_gemma_q" in ze) else z["sec_gemma_q"]
        gem_norms = np.linalg.norm(gem_q[q_comp, :dim].astype(np.float32), axis=1)
        if np.all(gem_norms > 1e-6):
            t10_p10k = det_topk(gem_q[q_comp, :dim], z["sec_raw_d"][:, :dim], k=10, excl_sets=[excl_groups[i] for i in q_comp])
            sc_p10k = ndcg10_binary(t10_p10k, [rel_all_by_idx[i] for i in q_comp])
            per_q_p10k[mname] = sc_p10k
            p10k_val = round(float(sc_p10k.mean()), 2)
        else:
            p10k_val = None

        per_q_comp[mname] = sc_comp
        per_q_xsic[mname] = sc_xsic

        row = {
            "comp_ndcg10": round(float(sc_comp.mean()), 2),
            "xsic_ndcg10": round(float(sc_xsic.mean()), 2),
            "cold_t2t_ndcg10": round(float(sc_cold.mean()), 2),
            "p_to_10k_ndcg10": p10k_val,
        }

        if ze is not None:
            # ExioNAICS
            eq = ze["exio_q"][exio_test_idx, :dim] if "exio_q" in ze else ze["exio"][exio_test_idx, :dim]
            ed = ze["exio_d"][:, :dim] if "exio_d" in ze else ze["exio"][:, :dim]
            t10_ex = det_topk(eq, ed, k=10, excl_sets=exio_excl)
            sc_ex = ndcg10_graded_code(t10_ex, [exio_codes[i] for i in exio_test_idx], exio_codes, (2, 4, 6))
            row["exio_ndcg10"] = round(float(np.nanmean(sc_ex)), 2)

            # DE-HR
            hq = ze["de_hr_q"][dehr_test_idx, :dim] if "de_hr_q" in ze else ze["de_hr"][dehr_test_idx, :dim]
            hd = ze["de_hr_d"][:, :dim] if "de_hr_d" in ze else ze["de_hr"][:, :dim]
            t10_hr = det_topk(hq, hd, k=10, excl_sets=dehr_excl)
            sc_hr = ndcg10_graded_code(t10_hr, [dehr_codes[i] for i in dehr_test_idx], dehr_codes, (2, 4))
            row["de_hr_ndcg10"] = round(float(np.nanmean(sc_hr)), 2)

            # DE->EN Identity Recall@1
            wd_de = ze["wd_test_de"][:, :dim]
            wd_en = ze["wd_test_en"][:, :dim]
            t1_id = det_topk(wd_de, wd_en, k=1)[:, 0]
            row["de_en_id_r1"] = round(100.0 * float(np.mean(t1_id == np.arange(len(t1_id)))), 2)

            # Deduplicated SEC-test paired DE/EN (masked & raw where cached)
            if "wd_116_de_masked" in ze:
                d_sec = z["sec_raw_d"][:, :dim]
                t10_dm = det_topk(ze["wd_116_de_masked"][wd116_valid, :dim], d_sec, k=10, excl_sets=wd116_excl)
                t10_em = det_topk(ze["wd_116_en_masked"][wd116_valid, :dim], d_sec, k=10, excl_sets=wd116_excl)
                sc_dm = ndcg10_binary(t10_dm, wd116_rel_v)
                sc_em = ndcg10_binary(t10_em, wd116_rel_v)
                per_q_de116_m[mname] = sc_dm
                per_q_en116_m[mname] = sc_em
                row["de_us_116_masked_de"] = round(float(sc_dm.mean()), 2)
                row["de_us_116_masked_en"] = round(float(sc_em.mean()), 2)
                if "wd_116_de_raw" in ze:
                    t10_dr = det_topk(ze["wd_116_de_raw"][wd116_valid, :dim], d_sec, k=10, excl_sets=wd116_excl)
                    row["de_us_116_raw_de"] = round(float(ndcg10_binary(t10_dr, wd116_rel_v).mean()), 2)
        suite1["models"][mname] = row

    # =========================================================================
    # SUITE 2: PUBLIC CAPITAL MARKETS (Returns 24m, EV/Sales + TRUE Subsample R^2_OOS & r^2, M&A Unified, 13F)
    # =========================================================================
    # 2A. Pairwise FF5 & EW Returns (2021-2022)
    def build_ret_mats(df_r: pd.DataFrame, end_ym: str, min_mo: int):
        df = df_r[(df_r["ym"] >= "2019-01") & (df_r["ym"] <= end_ym)].copy()
        df["cik10"] = df["cik"].astype(str).str.zfill(10)
        lo = df.groupby("ym")["ret"].transform(lambda s: s.quantile(0.01))
        hi = df.groupby("ym")["ret"].transform(lambda s: s.quantile(0.99))
        df["ret"] = df["ret"].clip(lo, hi)
        yms = sorted(df["ym"].unique())
        y_pre = [y for y in yms if "2019-01" <= y <= "2020-12" and y in ff_by_ym.index]
        y_post = [y for y in yms if "2021-01" <= y <= end_ym and y in ff_by_ym.index]
        piv = df.pivot(index="cik10", columns="ym", values="ret")
        post_df = piv.reindex(columns=y_post)
        ew_mkt = post_df.mean(axis=0).to_numpy(dtype=np.float64)
        ew_m = np.full((N_sec, len(y_post)), np.nan)
        ff5_m = np.full((N_sec, len(y_post)), np.nan)
        Xpre = ff_by_ym.loc[y_pre, ["mkt_rf", "smb", "hml", "rmw", "cma"]].to_numpy(dtype=np.float64)
        rf_pre = ff_by_ym.loc[y_pre, "rf"].to_numpy(dtype=np.float64)
        Xpost = ff_by_ym.loc[y_post, ["mkt_rf", "smb", "hml", "rmw", "cma"]].to_numpy(dtype=np.float64)
        rf_post = ff_by_ym.loc[y_post, "rf"].to_numpy(dtype=np.float64)
        for i, c in enumerate(sec_df["cik10"]):
            if c not in piv.index:
                continue
            rp = post_df.loc[c].to_numpy(dtype=np.float64)
            if np.isfinite(rp).sum() < min_mo:
                continue
            ew_m[i] = rp - ew_mkt
            rpre = piv.loc[c].reindex(y_pre).to_numpy(dtype=np.float64)
            ok = np.isfinite(rpre)
            if ok.sum() >= 12:
                yex = rpre[ok] - rf_pre[ok]
                X = np.column_stack([np.ones(ok.sum()), Xpre[ok]])
                coef = np.linalg.solve(X.T @ X + np.diag([0.0, 0.005, 0.005, 0.005, 0.005, 0.005]), X.T @ yex)
                coef[1:] = np.clip(coef[1:], -3.0, 4.0)
                ff5_m[i] = (rp - rf_post) - (coef[0] + Xpost @ coef[1:])
        return ew_m, ff5_m

    ew24, ff5_24 = build_ret_mats(ret_old, "2022-12", 18)
    valid_ff5_doc = np.isfinite(ff5_24).sum(axis=1) >= 18
    valid_ew_doc = np.isfinite(ew24).sum(axis=1) >= 18
    test_ff5_cands = [i for i in range(N_sec) if splits[i] == "test" and valid_ff5_doc[i]]
    test_ew_cands = [i for i in range(N_sec) if splits[i] == "test" and valid_ew_doc[i]]

    t10_ff5 = {m: get_t10_on_valid_mask(m, valid_ff5_doc, test_ff5_cands) for m in t10_all}
    t10_ew = {m: get_t10_on_valid_mask(m, valid_ew_doc, test_ew_cands) for m in t10_all}

    core_check = ["ETNIC-3", "TNIC-3", "SIC-4+Size", "CompanySim-N", "Base-N", "OpenAI-3-L-1024"]
    cs_ff5 = [i for i in test_ff5_cands if all(len(t10_ff5[m].get(i, [])) >= 3 for m in core_check)]
    cs_ew = [i for i in test_ew_cands if all(len(t10_ew[m].get(i, [])) >= 3 for m in core_check)]

    # 60-month 2021-2025 extended panel (if cached by C5!)
    ret_60_p = PUB_DIR / "sec_monthly_returns_2019_2025.parquet"
    ew60, ff5_60, t10_ff5_60, cs_ff5_60 = None, None, None, []
    if ret_60_p.exists():
        ret_60_df = pd.read_parquet(ret_60_p)
        ew60, ff5_60 = build_ret_mats(ret_60_df, "2025-12", 24)
        valid_ff5_60 = np.isfinite(ff5_60).sum(axis=1) >= 24
        test_ff5_60_cands = [i for i in range(N_sec) if splits[i] == "test" and valid_ff5_60[i]]
        t10_ff5_60 = {m: get_t10_on_valid_mask(m, valid_ff5_60, test_ff5_60_cands) for m in t10_all}
        cs_ff5_60 = [i for i in test_ff5_60_cands if all(len(t10_ff5_60[m].get(i, [])) >= 3 for m in core_check)]

    def pairwise_corr_mean(mat: np.ndarray, focals: list[int], t10_map: dict[int, list[int]], t_idx: np.ndarray | None = None) -> float:
        T = mat.shape[1] if t_idx is None else len(t_idx)
        m_sub = mat if t_idx is None else mat[:, t_idx]
        vals = []
        for fi in focals:
            f = m_sub[fi]
            ps = [p for p in t10_map.get(fi, []) if np.isfinite(mat[p]).sum() >= 18][:10]
            pcs = []
            for p in ps:
                g = m_sub[p]
                ok = np.isfinite(f) & np.isfinite(g)
                if ok.sum() >= 12:
                    r = np.corrcoef(f[ok], g[ok])[0, 1]
                    if np.isfinite(r):
                        pcs.append(r)
            if len(pcs) >= 3:
                vals.append(float(np.mean(pcs)))
        return 100.0 * float(np.mean(vals)) if vals else float(np.nan)

    def ff5_block_boot(mat: np.ndarray, focals: list[int], t10_dict: dict[str, dict[int, list[int]]], ma: str, mb: str, n_boot: int = 10000) -> dict[str, Any]:
        T = mat.shape[1]
        N = len(focals)
        def prep(mname):
            P = np.zeros((N, 10), dtype=np.int32)
            M = np.zeros((N, 10), dtype=bool)
            for k, fi in enumerate(focals):
                ps = [p for p in t10_dict[mname].get(fi, []) if np.isfinite(mat[p]).sum() >= 18][:10]
                for j, p in enumerate(ps):
                    P[k, j] = p; M[k, j] = True
            return P, M
        Pa, Ma = prep(ma)
        Pb, Mb = prep(mb)
        F_idx = np.array(focals, dtype=np.int32)
        def eval_t(t_idx, P, M):
            F = mat[F_idx][:, t_idx]
            Pm = mat[P][:, :, t_idx]
            ok = np.isfinite(F[:, None, :]) & np.isfinite(Pm) & M[:, :, None]
            cnt = ok.sum(axis=2)
            vp = cnt >= 12
            n = np.maximum(cnt, 1).astype(np.float64)
            mf = np.where(ok, F[:, None, :], 0.0).sum(axis=2) / n
            mp = np.where(ok, Pm, 0.0).sum(axis=2) / n
            df = np.where(ok, F[:, None, :] - mf[:, :, None], 0.0)
            dp = np.where(ok, Pm - mp[:, :, None], 0.0)
            den = np.sqrt((df * df).sum(axis=2) * (dp * dp).sum(axis=2))
            okp = vp & (den > 1e-12)
            corrs = np.where(okp, (df * dp).sum(axis=2) / np.maximum(den, 1e-12), 0.0)
            npf = okp.sum(axis=1)
            okf = npf >= 3
            return 100.0 * float(np.mean(corrs[okf].sum(axis=1) / npf[okf]))
        full_t = np.arange(T)
        ca, cb = eval_t(full_t, Pa, Ma), eval_t(full_t, Pb, Mb)
        obs = ca - cb
        rng = np.random.default_rng(42)
        nb = int(np.ceil(T / 3))
        starts = rng.integers(0, T, size=(n_boot, nb))
        offs = np.arange(3)
        diffs = np.empty(n_boot)
        for b in range(n_boot):
            ti = ((starts[b][:, None] + offs[None, :]) % T).ravel()[:T]
            diffs[b] = eval_t(ti, Pa, Ma) - eval_t(ti, Pb, Mb)
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        n_opp = int((diffs <= 0).sum()) if obs >= 0 else int((diffs >= 0).sum())
        return {
            "N": N, "T": T, "model": round(ca, 2), "base": round(cb, 2), "delta_pp": round(obs, 2),
            "ci95_pp": [round(float(lo), 2), round(float(hi), 2)],
            "n_opp": n_opp, "n_boot": n_boot, "p_mc": min(1.0, float(2.0 * (n_opp + 1) / (n_boot + 1))),
        }

    # 2B. EV/Sales & P/B + Subsamples (valid-doc Top-10 matching 15_eval -> exact N=226 & N=251; TRUE R^2_OOS AND Pearson r^2!)
    valid_evs_doc = np.isfinite(log_evs)
    valid_pb_doc = np.isfinite(log_pb)
    test_mask = np.array([s == "test" for s in splits], dtype=bool)
    test_evs_cands = [i for i in range(N_sec) if test_mask[i] and valid_evs_doc[i]]
    test_pb_cands = [i for i in range(N_sec) if test_mask[i] and valid_pb_doc[i]]
    t10_evs = {m: get_t10_on_valid_mask(m, valid_evs_doc, test_evs_cands) for m in t10_all}
    t10_pb = {m: get_t10_on_valid_mask(m, valid_pb_doc, test_pb_cands) for m in t10_all}

    def peer_med_vec(y: np.ndarray, t10_dict: dict[int, list[int]]) -> np.ndarray:
        out = np.full(N_sec, np.nan)
        for i, ps in t10_dict.items():
            vals = [y[p] for p in ps if np.isfinite(y[p])]
            if len(vals) >= 3:
                out[i] = float(np.median(vals))
        return out

    pm_evs = {m: peer_med_vec(log_evs, t10_evs[m]) for m in t10_all}
    pm_pb = {m: peer_med_vec(log_pb, t10_pb[m]) for m in t10_all}
    cs_evs = test_mask & valid_evs_doc
    cs_pb = test_mask & valid_pb_doc
    for m in core_check:
        cs_evs &= np.isfinite(pm_evs[m])
        cs_pb &= np.isfinite(pm_pb[m])
    evs_idx = np.flatnonzero(cs_evs)
    pb_idx = np.flatnonzero(cs_pb)

    def val_metrics(y: np.ndarray, yh: np.ndarray) -> dict[str, float]:
        sst = float(np.sum((y - y.mean()) ** 2))
        r2_oos = 1.0 - float(np.sum((y - yh) ** 2)) / sst if sst > 1e-12 else np.nan
        r = np.corrcoef(y, yh)[0, 1] if len(y) >= 3 else np.nan
        r2_p = float(r * r) if np.isfinite(r) else np.nan
        mdape = float(np.median(np.abs(np.exp(yh) - np.exp(y)) / np.exp(y)))
        return {"r2_oos": round(100.0 * r2_oos, 2), "pearson_r2": round(100.0 * r2_p, 2), "mdape": round(100.0 * mdape, 2)}

    # A3 Subsamples on EV/Sales (non-financial: SIC2 not in 60-67; profitable: op_inc > 0; loss-making: op_inc <= 0)
    is_fin = np.array([60 <= int(s) <= 67 if s.isdigit() else False for s in sic2s], dtype=bool)
    evs_subsamples = {}
    for sub_name, sub_mask in [
        ("all_common_support", cs_evs),
        ("non_financial", cs_evs & (~is_fin)),
        ("profitable_opinc_gt_0", cs_evs & np.isfinite(op_inc) & (op_inc > 0)),
        ("loss_making_opinc_le_0", cs_evs & np.isfinite(op_inc) & (op_inc <= 0)),
    ]:
        sidx = np.flatnonzero(sub_mask)
        y_s = log_evs[sidx]
        evs_subsamples[sub_name] = {
            "N": int(len(sidx)),
            "models": {m: val_metrics(y_s, pm_evs[m][sidx]) for m in ["ETNIC-3", "TNIC-3", "SIC-4+Size", "Base-N", "OpenAI-3-L-1024", "CompanySim-N", "CompanySim-Q"] if m in pm_evs},
        }

    # 2C. M&A Fairness Opinions — SINGLE DETERMINISTIC PATH across ALL subsets (fixes A5!)
    fo = pd.read_parquet(PUB_DIR / "defm14a_fairness_opinions.parquet")
    fo["cik10"] = fo["cik"].astype(str).str.zfill(10)
    fo_e = pd.read_parquet(PUB_DIR / "defm14a_fairness_opinion_edges.parquet")
    fo_e["source_cik"] = fo_e["source_cik"].astype(str).str.zfill(10)
    fo_e["target_cik"] = fo_e["target_cik"].astype(str).str.zfill(10)
    fo_test = fo[fo["cik10"].isin(sec_test_ciks) & (fo["n_peers_in_10k"] >= 1)].sort_values("cik10").reset_index(drop=True)
    ma_ciks = fo_test["cik10"].tolist()
    ma_idx = [idx_by_cik[c] for c in ma_ciks]

    ma_orig_rel = []
    for c in ma_ciks:
        sub = fo_e[(fo_e["source_cik"] == c) & (fo_e["in_10k_both"] == True)]
        ma_orig_rel.append({idx_by_cik[t] for t in sub["target_cik"] if t in idx_by_cik})

    # Also load C2 dual-audit labels if present
    aud_pq = PUB_DIR / "defm14a_test120_dual_audit.parquet"
    aud_df = pd.read_parquet(aud_pq).sort_values("cik10").reset_index(drop=True) if aud_pq.exists() else None

    ma_etnic_mask = np.array([c in etnic_cov for c in ma_ciks], dtype=bool)
    ma_joint_mask = np.array([(c in etnic_cov) and (c in tnic_cov) for c in ma_ciks], dtype=bool)

    ma_scores = {}
    for m in t10_all:
        t10_m = np.array([t10_all[m].get(i, []) + [-1] * max(0, 10 - len(t10_all[m].get(i, []))) for i in ma_idx], dtype=np.int32)[:, :10]
        sc_120 = ndcg10_binary(t10_m, ma_orig_rel)
        entry = {
            "orig_120": round(float(sc_120.mean()), 2),
            "orig_etnic_106": round(float(sc_120[ma_etnic_mask].mean()), 2),
            "orig_joint_hp_95": round(float(sc_120[ma_joint_mask].mean()), 2),
            "_arr_120": sc_120,
        }
        if aud_df is not None:
            aud_rel = [{idx_by_cik[t] for t in json.loads(js) if t in idx_by_cik} for js in aud_df["audit_ciks_json"]]
            sc_aud = ndcg10_binary(t10_m, aud_rel)
            m_val = ((aud_df["n_audit_in10k"] >= 1) & (aud_df["precedent_tx_only"] == 0)).to_numpy()
            m_nospac = m_val & (aud_df["is_spac"] == 0).to_numpy()
            entry["audit_valid_108"] = round(float(sc_aud[m_val].mean()), 2)
            entry["audit_nospac_96"] = round(float(sc_aud[m_nospac].mean()), 2)
            entry["audit_etnic_nospac_92"] = round(float(sc_aud[m_nospac & ma_etnic_mask].mean()), 2)
            entry["audit_joint_nospac_84"] = round(float(sc_aud[m_nospac & ma_joint_mask].mean()), 2)
        ma_scores[m] = entry

    # 2D. Form 13F Co-Holdings (Full & Breadth <= 250)
    H = sparse.load_npz(PUB_DIR / "sec_13f_holdings_matrix.npz").tocsc()
    raw_13f = json.loads((PUB_DIR / "sec_13f_ciks.json").read_text())
    ciks_13f = [str(c).zfill(10) for c in (raw_13f["ciks"] if isinstance(raw_13f, dict) else raw_13f)]
    row_13f = {c: i for i, c in enumerate(ciks_13f)}
    H_csr = H.tocsr()
    M_mgr = H.shape[1]
    aligned_13f = []
    valid_13f = np.zeros(N_sec, dtype=bool)
    for i, c in enumerate(sec_df["cik10"]):
        if c in row_13f:
            r = H_csr.getrow(row_13f[c])
            if r.nnz >= 15:
                valid_13f[i] = True
            aligned_13f.append(r)
        else:
            aligned_13f.append(sparse.csr_matrix((1, M_mgr), dtype=np.float32))
    H_sec = sparse.vstack(aligned_13f, format="csc")
    # NOTE: sec_13f_holdings_matrix.npz is ALREADY TF-IDF weighted & L2-normalized (matching 15_eval)!
    df_m = np.diff(H_sec.indptr).astype(np.float64)

    test_13f_cands = [i for i in range(N_sec) if splits[i] == "test" and valid_13f[i]]
    t10_13f = {m: get_t10_on_valid_mask(m, valid_13f, test_13f_cands) for m in t10_all}
    cs_13f = [i for i in test_13f_cands if all(len(t10_13f[m].get(i, [])) >= 3 for m in core_check)]
    v_gal = np.flatnonzero(valid_13f)
    gpos = {int(g): pos for pos, g in enumerate(v_gal)}
    q_gpos = np.array([gpos[i] for i in cs_13f], dtype=np.int32)
    X_gal_13f = H_sec[v_gal].tocsr().astype(np.float64)

    def score_13f(col_mask: np.ndarray) -> dict[str, np.ndarray]:
        Xw = X_gal_13f @ sparse.diags(col_mask.astype(np.float64))
        norms = np.sqrt(np.asarray(Xw.multiply(Xw).sum(axis=1)).ravel())
        Xn = sparse.diags(np.where(norms > 1e-12, 1.0 / norms, 0.0)) @ Xw
        S = (Xn[q_gpos] @ Xn.T).toarray()
        for qi, fi in enumerate(cs_13f):
            for ex in excl_groups[fi]:
                if ex in gpos:
                    S[qi, gpos[ex]] = -1.0
        top_gt = np.sort(np.partition(S, -10, axis=1)[:, -10:], axis=1)[:, ::-1]
        idcg = (np.maximum(top_gt, 0.0) * DISC10[None, :]).sum(axis=1)
        out = {}
        for m in t10_all:
            sc = np.zeros(len(cs_13f))
            for qi, fi in enumerate(cs_13f):
                ps = [gpos[p] for p in t10_13f[m].get(fi, []) if p in gpos][:10]
                if idcg[qi] > 1e-12 and ps:
                    sc[qi] = 100.0 * float((np.maximum(S[qi, ps], 0.0) * DISC10[: len(ps)]).sum() / idcg[qi])
            out[m] = sc
        return out

    s13_full = score_13f(np.ones(M_mgr, dtype=bool))
    s13_500 = score_13f(df_m <= 500)
    s13_250 = score_13f(df_m <= 250)

    # Assemble Suite 2 summary table across ALL models
    suite2_models = {}
    for m in t10_all:
        suite2_models[m] = {
            "ew_corr_24m": round(pairwise_corr_mean(ew24, cs_ew, t10_ew[m]), 2),
            "ff5_corr_24m": round(pairwise_corr_mean(ff5_24, cs_ff5, t10_ff5[m]), 2),
            "ff5_corr_60m": round(pairwise_corr_mean(ff5_60, cs_ff5_60, t10_ff5_60[m]), 2) if ff5_60 is not None else None,
            "ev_sales_r2_oos": val_metrics(log_evs[evs_idx], pm_evs[m][evs_idx])["r2_oos"],
            "ev_sales_mdape": val_metrics(log_evs[evs_idx], pm_evs[m][evs_idx])["mdape"],
            "pb_r2_oos": val_metrics(log_pb[pb_idx], pm_pb[m][pb_idx])["r2_oos"],
            "ma_orig_120": ma_scores[m]["orig_120"],
            "ma_orig_etnic_106": ma_scores[m]["orig_etnic_106"],
            "ma_orig_joint_95": ma_scores[m]["orig_joint_hp_95"],
            "ma_audit_valid_108": ma_scores[m].get("audit_valid_108"),
            "ma_audit_nospac_96": ma_scores[m].get("audit_nospac_96"),
            "ma_audit_etnic_nospac_92": ma_scores[m].get("audit_etnic_nospac_92"),
            "ma_audit_joint_nospac_84": ma_scores[m].get("audit_joint_nospac_84"),
            "f13_full": round(float(s13_full[m].mean()), 2),
            "f13_le500": round(float(s13_500[m].mean()), 2),
            "f13_le250": round(float(s13_250[m].mean()), 2),
        }

    # =========================================================================
    # SUITE 4: C4-VERIFIED TRUE POST-2020 FIRST-TIME IPO COHORT + 77 DACH PE
    # =========================================================================
    ipo_df = pd.read_parquet(PE_DIR / "post2020_ipo_benchmark_corpus.parquet").reset_index(drop=True)
    ipo_df["cik10"] = ipo_df["cik"].astype(str).str.zfill(10)
    ipo_flags = pd.read_parquet(PE_DIR / "post2020_true_ipo_flags.parquet")
    ipo_m = ipo_df.merge(ipo_flags[["cik10", "is_true_first_ipo_2021_2025", "is_pe_backed_clean", "has_named_pe_sponsor"]], on="cik10", how="left")

    true_ipo_mask = ipo_m["is_true_first_ipo_2021_2025"].fillna(False).to_numpy()
    has_p = (ipo_m["n_peers_in_2020_gallery"] >= 1).to_numpy()
    ipo_peer_idx = np.flatnonzero(true_ipo_mask & has_p)  # N=108
    ipo_pe_clean_mask = ipo_m.loc[ipo_peer_idx, "is_pe_backed_clean"].to_numpy()  # N=59
    ipo_pe_named_mask = ipo_m.loc[ipo_peer_idx, "has_named_pe_sponsor"].to_numpy()  # N=32
    ipo_rels = [{idx_by_cik[str(c).zfill(10)] for c in ipo_m.at[i, "peers_in_2020_ciks"] if str(c).zfill(10) in idx_by_cik} for i in ipo_peer_idx]
    ipo_xsic_rels = [{p for p in rel if sic4s[p] != str(ipo_m.at[i, "sic4"])} for i, rel in zip(ipo_peer_idx, ipo_rels)]
    ipo_xsic_valid = np.array([len(r) >= 1 for r in ipo_xsic_rels], dtype=bool)

    dach_df = pd.read_parquet(PE_DIR / "dach_pe_portfolios_de.parquet").reset_index(drop=True)
    dach_sec_valid = [i for i, s in enumerate(dach_df["pe_sector_raw"].astype(str)) if s in PE_SECTOR_TO_SIC2]

    suite4 = {
        "N_true_first_ipos": int(true_ipo_mask.sum()),
        "N_true_ipo_peers": int(len(ipo_peer_idx)),
        "N_true_ipo_pe_clean": int(ipo_pe_clean_mask.sum()),
        "N_true_ipo_pe_named": int(ipo_pe_named_mask.sum()),
        "N_true_ipo_xsic": int(ipo_xsic_valid.sum()),
        "N_dach_sector_mapped": int(len(dach_sec_valid)),
        "models": {},
    }

    for mname, pf, ex, dim in avail_models:
        if not ex.exists():
            continue
        z = np.load(pf)
        ze = np.load(ex)
        if "ipo_raw" not in ze or "dach_raw" not in ze:
            continue
        D_sec = z["sec_raw_d"][:, :dim]
        t10_ipo = det_topk(ze["ipo_raw"][ipo_peer_idx, :dim], D_sec, k=10)
        sc_ipo = ndcg10_binary(t10_ipo, ipo_rels)
        sc_ipo_xs = ndcg10_binary(t10_ipo[ipo_xsic_valid], [r for r, v in zip(ipo_xsic_rels, ipo_xsic_valid) if v])

        t10_ipo_m = det_topk(ze["ipo_masked"][ipo_peer_idx, :dim], D_sec, k=10)
        sc_ipo_m = ndcg10_binary(t10_ipo_m, ipo_rels)

        t5_dach = det_topk(ze["dach_raw"][dach_sec_valid, :dim], D_sec, k=5)
        t5_dach_m = det_topk(ze["dach_masked"][dach_sec_valid, :dim], D_sec, k=5)

        def dach_sec_metrics(t5: np.ndarray) -> tuple[float, float]:
            nn1, p5 = [], []
            for row_k, di in enumerate(dach_sec_valid):
                allowed = PE_SECTOR_TO_SIC2[str(dach_df.at[di, "pe_sector_raw"])]
                hits = [1.0 if sic2s[int(p)] in allowed else 0.0 for p in t5[row_k]]
                nn1.append(hits[0])
                p5.append(float(np.mean(hits)))
            return round(100.0 * float(np.mean(nn1)), 2), round(100.0 * float(np.mean(p5)), 2)

        d1, d5 = dach_sec_metrics(t5_dach)
        d1m, d5m = dach_sec_metrics(t5_dach_m)

        suite4["models"][mname] = {
            "ipo_all_108": round(float(sc_ipo.mean()), 2),
            "ipo_pe_clean_59": round(float(sc_ipo[ipo_pe_clean_mask].mean()), 2),
            "ipo_pe_named_32": round(float(sc_ipo[ipo_pe_named_mask].mean()), 2),
            "ipo_xsic": round(float(sc_ipo_xs.mean()), 2),
            "ipo_masked_108": round(float(sc_ipo_m.mean()), 2),
            "ipo_masked_pe_clean_59": round(float(sc_ipo_m[ipo_pe_clean_mask].mean()), 2),
            "dach_sec_1nn": d1,
            "dach_sec_p5": d5,
            "dach_masked_1nn": d1m,
            "dach_masked_p5": d5m,
        }

    # =========================================================================
    # SUITE 4B: C4-VERIFIED TRUE IPO POST-IPO RETURN COMOVEMENT & EV/SALES (STRICT COMMON SUPPORT!)
    # =========================================================================
    ipo_yf_p = PE_DIR / "post2020_ipo_yahoo_2021_2025.jsonl"
    ipo_ev_p = PE_DIR / "post2020_ipo_xbrl_ev_sales.jsonl"
    ipo_t10_all: dict[str, np.ndarray] = {}
    true_ipo_idx_all = np.flatnonzero(true_ipo_mask)  # N=469 verified true 2021-2025 first-time US IPOs

    # Collect deterministic Top-10 over 5,724 SEC gallery for ALL 469 verified IPOs across every model with ipo_raw
    for mname, pf, ex, dim in avail_models:
        if not ex.exists():
            continue
        z = np.load(pf)
        ze = np.load(ex)
        if "ipo_raw" not in ze:
            continue
        D_sec = z["sec_raw_d"][:, :dim]
        ipo_t10_all[mname] = det_topk(ze["ipo_raw"][true_ipo_idx_all, :dim], D_sec, k=10)

    if ipo_yf_p.exists() and ipo_ev_p.exists() and ipo_t10_all:
        yf_map = {}
        with ipo_yf_p.open() as fh:
            for ln in fh:
                rec = json.loads(ln)
                if rec.get("ok"):
                    yf_map[rec["ticker"]] = rec
        ev_map = {}
        with ipo_ev_p.open() as fh:
            for ln in fh:
                rec = json.loads(ln)
                d_ev = rec.get("ev_sales_by_yr") or rec.get("ev_sales")
                if d_ev:
                    ev_map[str(rec["cik"]).zfill(10)] = d_ev

        yms_ipo = sorted([y for y in ff_by_ym.index if "2021-02" <= y <= "2025-12"])
        ym_i = {y: k for k, y in enumerate(yms_ipo)}
        T_ipo = len(yms_ipo)
        X_ff5_ipo = np.column_stack([
            np.ones(T_ipo),
            ff_by_ym.loc[yms_ipo, ["mkt_rf", "smb", "hml", "rmw", "cma"]].to_numpy(dtype=np.float64),
        ])
        rf_ipo = ff_by_ym.loc[yms_ipo, "rf"].to_numpy(dtype=np.float64)
        sec_tickers = [str(x or "").split(",")[0].strip() for x in sec_df["tickers"].fillna("")]
        ipo_tickers = [str(ipo_m.at[i, "ticker"] or "").strip() for i in true_ipo_idx_all]
        needed_gal = sorted({int(j) for arr in ipo_t10_all.values() for j in arr.ravel() if j >= 0})
        gpos_ipo = {gi: len(true_ipo_idx_all) + pos for pos, gi in enumerate(needed_gal)}
        comb_tks = ipo_tickers + [sec_tickers[gi] for gi in needed_gal]
        raw_m = np.full((len(comb_tks), T_ipo), np.nan)
        for ri, tk in enumerate(comb_tks):
            rec = yf_map.get(tk)
            if not rec:
                continue
            for ym, rv in (rec.get("rets") or {}).items():
                ci = ym_i.get(ym)
                if ci is not None and math.isfinite(rv):
                    raw_m[ri, ci] = rv
        for ci in range(T_ipo):
            v = raw_m[:, ci]
            ok = np.isfinite(v)
            if ok.sum() >= 20:
                lo, hi = np.percentile(v[ok], [1, 99])
                raw_m[ok, ci] = np.clip(v[ok], lo, hi)
        ew_ipo_all = raw_m - np.nanmean(raw_m, axis=0, keepdims=True)
        ff5_ipo_all = np.full_like(raw_m, np.nan)
        pen = np.diag([0.0, 0.005, 0.005, 0.005, 0.005, 0.005])
        for ri in range(len(comb_tks)):
            ok = np.isfinite(raw_m[ri])
            if ok.sum() < 18:
                continue
            Xi = X_ff5_ipo[ok]
            yi = raw_m[ri, ok] - rf_ipo[ok]
            b = np.linalg.solve(Xi.T @ Xi + pen, Xi.T @ yi)
            b[1:] = np.clip(b[1:], -3.0, 4.0)
            ff5_ipo_all[ri, ok] = yi - Xi @ b

        ipo_f_ff5 = ff5_ipo_all[: len(true_ipo_idx_all)]
        ipo_f_ew = ew_ipo_all[: len(true_ipo_idx_all)]
        pm_ipo_ff5, pm_ipo_ew = {}, {}
        cs_ipo_ret = np.isfinite(ipo_f_ff5).sum(axis=1) >= 18
        for mname, t10 in ipo_t10_all.items():
            pmf = np.full_like(ipo_f_ff5, np.nan)
            pme = np.full_like(ipo_f_ew, np.nan)
            nv = np.zeros(len(true_ipo_idx_all), dtype=np.int32)
            for qi in range(len(true_ipo_idx_all)):
                rows_f, rows_e = [], []
                for gi in t10[qi]:
                    gp = gpos_ipo.get(int(gi))
                    if gp is not None and np.isfinite(ff5_ipo_all[gp]).sum() >= 18:
                        rows_f.append(ff5_ipo_all[gp])
                        rows_e.append(ew_ipo_all[gp])
                nv[qi] = len(rows_f)
                if len(rows_f) >= 3:
                    af = np.vstack(rows_f)
                    ae = np.vstack(rows_e)
                    cf = np.isfinite(af).sum(axis=0)
                    ce = np.isfinite(ae).sum(axis=0)
                    with np.errstate(invalid="ignore"):
                        mf = np.nanmean(af, axis=0); mf[cf < 2] = np.nan
                        me = np.nanmean(ae, axis=0); me[ce < 2] = np.nan
                    pmf[qi] = mf
                    pme[qi] = me
            pm_ipo_ff5[mname] = pmf
            pm_ipo_ew[mname] = pme
            cs_ipo_ret &= (nv >= 3) & ((np.isfinite(ipo_f_ff5) & np.isfinite(pmf)).sum(axis=1) >= 12)
        ipo_ret_cs = np.flatnonzero(cs_ipo_ret)

        def mean_port_corr(X: np.ndarray, Y: np.ndarray) -> float:
            vals = []
            for ri in range(len(X)):
                ok = np.isfinite(X[ri]) & np.isfinite(Y[ri])
                if ok.sum() >= 12:
                    c = np.corrcoef(X[ri, ok], Y[ri, ok])[0, 1]
                    if np.isfinite(c):
                        vals.append(c)
            return round(100.0 * float(np.mean(vals)), 2) if vals else float(np.nan)

        # EV/Sales on verified 469 true IPOs (strictly identical common support across all ipo_t10_all models!)
        tgt_yr, tgt_log = {}, {}
        for qi, orig_i in enumerate(true_ipo_idx_all):
            c = str(ipo_m.at[orig_i, "cik10"])
            d_ev = ev_map.get(c, {})
            iy = int(ipo_m.at[orig_i, "ipo_year"])
            for cy in (str(iy), str(iy + 1), str(iy + 2)):
                if cy in d_ev and d_ev[cy] > 0:
                    tgt_yr[qi] = cy
                    tgt_log[qi] = math.log(d_ev[cy])
                    break
        if len(tgt_log) >= 20:
            va = np.array(list(tgt_log.values()))
            lo_w, hi_w = np.percentile(va, [2, 98])
            for qi in list(tgt_log):
                tgt_log[qi] = float(np.clip(tgt_log[qi], lo_w, hi_w))
        ipo_ev_pred = {m: {} for m in ipo_t10_all}
        for m, t10 in ipo_t10_all.items():
            for qi, cy in tgt_yr.items():
                vs = []
                for gi in t10[qi]:
                    v = ev_map.get(sec_df.at[int(gi), "cik10"], {}).get(cy)
                    if v and v > 0:
                        vs.append(math.log(v))
                if len(vs) >= 3:
                    ipo_ev_pred[m][qi] = float(np.median(vs))
        ipo_ev_cs = sorted(set.intersection(*[set(ipo_ev_pred[m].keys()) for m in ipo_t10_all])) if ipo_t10_all else []
        y_ipo_ev = np.array([tgt_log[qi] for qi in ipo_ev_cs], dtype=np.float64)

        suite4["N_true_ipo_ret_common_support"] = int(len(ipo_ret_cs))
        suite4["N_true_ipo_ev_common_support"] = int(len(ipo_ev_cs))
        for m in ipo_t10_all:
            if m in suite4["models"]:
                suite4["models"][m]["ipo_ff5_port_corr"] = mean_port_corr(ipo_f_ff5[ipo_ret_cs], pm_ipo_ff5[m][ipo_ret_cs])
                suite4["models"][m]["ipo_ew_port_corr"] = mean_port_corr(ipo_f_ew[ipo_ret_cs], pm_ipo_ew[m][ipo_ret_cs])
                if len(ipo_ev_cs) >= 20:
                    yh = np.array([ipo_ev_pred[m][qi] for qi in ipo_ev_cs], dtype=np.float64)
                    vm = val_metrics(y_ipo_ev, yh)
                    suite4["models"][m]["ipo_ev_r2_oos"] = vm["r2_oos"]
                    suite4["models"][m]["ipo_ev_mdape"] = vm["mdape"]

    # =========================================================================
    # KEY PAIRED SIGNIFICANCE TESTS (ALL UNIFIED 10,000 BOOTSTRAPS!)
    # =========================================================================
    def val_boot_10k(y: np.ndarray, pa: np.ndarray, pb: np.ndarray, n_boot: int = 10000) -> dict[str, Any]:
        rng = np.random.default_rng(42)
        n = len(y)
        idx = rng.integers(0, n, size=(n_boot, n))
        yb = y[idx]
        sst_b = np.sum((yb - yb.mean(axis=1, keepdims=True)) ** 2, axis=1)
        r2a = 1.0 - np.sum((yb - pa[idx]) ** 2, axis=1) / sst_b
        r2b = 1.0 - np.sum((yb - pb[idx]) ** 2, axis=1) / sst_b
        dr2 = (r2a - r2b) * 100.0
        obs_a = val_metrics(y, pa)
        obs_b = val_metrics(y, pb)
        obs_r2 = obs_a["r2_oos"] - obs_b["r2_oos"]
        n_opp_r2 = int((dr2 <= 0).sum()) if obs_r2 >= 0 else int((dr2 >= 0).sum())
        ape_a = np.abs(np.exp(pa) - np.exp(y)) / np.exp(y)
        ape_b = np.abs(np.exp(pb) - np.exp(y)) / np.exp(y)
        dmd = (np.median(ape_a[idx], axis=1) - np.median(ape_b[idx], axis=1)) * 100.0
        obs_md = obs_a["mdape"] - obs_b["mdape"]
        n_opp_md = int((dmd >= 0).sum()) if obs_md <= 0 else int((dmd <= 0).sum())
        return {
            "N": n,
            "r2_a": obs_a["r2_oos"], "r2_b": obs_b["r2_oos"], "r2_delta_pp": round(obs_r2, 2),
            "r2_ci95_pp": [round(float(np.percentile(dr2, 2.5)), 2), round(float(np.percentile(dr2, 97.5)), 2)],
            "r2_p_mc": min(1.0, float(2.0 * (n_opp_r2 + 1) / (n_boot + 1))),
            "mdape_a": obs_a["mdape"], "mdape_b": obs_b["mdape"], "mdape_delta_pp": round(obs_md, 2),
            "mdape_ci95_pp": [round(float(np.percentile(dmd, 2.5)), 2), round(float(np.percentile(dmd, 97.5)), 2)],
            "mdape_p_mc": min(1.0, float(2.0 * (n_opp_md + 1) / (n_boot + 1))),
            "n_boot": n_boot,
        }

    sig = {}
    # Primary 4 comparisons: CompanySim-N vs ETNIC-3 & vs OpenAI-3-L-1024 & vs Base-N (ALL 10,000 draws!)
    for base_m in ["ETNIC-3", "OpenAI-3-L-1024", "Base-N"]:
        if base_m not in t10_all:
            continue
        sig[f"FF5_CompanySimN_vs_{base_m}"] = ff5_block_boot(ff5_24, cs_ff5, t10_ff5, "CompanySim-N", base_m, n_boot=10000)
        if ff5_60 is not None:
            sig[f"FF5_60m_CompanySimN_vs_{base_m}"] = ff5_block_boot(ff5_60, cs_ff5_60, t10_ff5_60, "CompanySim-N", base_m, n_boot=10000)
        sig[f"EVS_CompanySimN_vs_{base_m}"] = val_boot_10k(log_evs[evs_idx], pm_evs["CompanySim-N"][evs_idx], pm_evs[base_m][evs_idx], n_boot=10000)
        sig[f"PB_CompanySimN_vs_{base_m}"] = val_boot_10k(log_pb[pb_idx], pm_pb["CompanySim-N"][pb_idx], pm_pb[base_m][pb_idx], n_boot=10000)
        sig[f"MA120_CompanySimN_vs_{base_m}"] = paired_firm_boot(ma_scores["CompanySim-N"]["_arr_120"], ma_scores[base_m]["_arr_120"], n_boot=10000)
        sig[f"MA106_CompanySimN_vs_{base_m}"] = paired_firm_boot(ma_scores["CompanySim-N"]["_arr_120"][ma_etnic_mask], ma_scores[base_m]["_arr_120"][ma_etnic_mask], n_boot=10000)
        sig[f"13F_Full_CompanySimN_vs_{base_m}"] = paired_firm_boot(s13_full["CompanySim-N"], s13_full[base_m], n_boot=10000)
        sig[f"13F_250_CompanySimN_vs_{base_m}"] = paired_firm_boot(s13_250["CompanySim-N"], s13_250[base_m], n_boot=10000)

    # Stage-2 Mechanism & Ablation Tests (auto-computed when adapters are cached!)
    for pair_label, ma, mb in [
        ("TaxTrap_Qwen_250_vs_BaseQ", "TaxOnly-Q@250", "Base-Q"),
        ("TaxTrap_Qwen_500_vs_BaseQ", "TaxOnly-Q@500", "Base-Q"),
        ("TaxTrap_Nemotron_600_vs_BaseN", "TaxOnly-N@600", "Base-N"),
        ("TaxTrap_Nemotron_200_vs_BaseN", "TaxOnly-N@200", "Base-N"),
        ("NoTax_Nemotron_600_vs_CompanySimN", "NoTax-N@600", "CompanySim-N"),
        ("RandNeg_vs_HardNeg_Q_250", "TaxOnly-Q-RandNeg@250", "TaxOnly-Q@250"),
        ("RandNeg_vs_HardNeg_Q_500", "TaxOnly-Q-RandNeg@500", "TaxOnly-Q@500"),
        ("RandNeg_Q_250_vs_BaseQ", "TaxOnly-Q-RandNeg@250", "Base-Q"),
        ("RandNeg_Q_500_vs_BaseQ", "TaxOnly-Q-RandNeg@500", "Base-Q"),
        ("Pre2021_vs_ETNIC3", "CompanySim-N-Pre2021", "ETNIC-3"),
        ("Pre2021_vs_BaseN", "CompanySim-N-Pre2021", "Base-N"),
        ("Pre2021_vs_OpenAI3L", "CompanySim-N-Pre2021", "OpenAI-3-L-1024"),
        ("Pre2021_vs_CompanySimN", "CompanySim-N-Pre2021", "CompanySim-N"),
        ("Seed123_vs_CompanySimN", "CompanySim-N-Seed123", "CompanySim-N"),
    ]:
        if ma in t10_all and mb in t10_all:
            blk = {
                "ff5": ff5_block_boot(ff5_24, cs_ff5, t10_ff5, ma, mb, n_boot=10000),
                "evs": val_boot_10k(log_evs[evs_idx], pm_evs[ma][evs_idx], pm_evs[mb][evs_idx], n_boot=10000),
                "ma120": paired_firm_boot(ma_scores[ma]["_arr_120"], ma_scores[mb]["_arr_120"], n_boot=10000),
                "f13_full": paired_firm_boot(s13_full[ma], s13_full[mb], n_boot=10000),
            }
            if ff5_60 is not None:
                blk["ff5_60m"] = ff5_block_boot(ff5_60, cs_ff5_60, t10_ff5_60, ma, mb, n_boot=10000)
            if ma in per_q_xsic and mb in per_q_xsic:
                blk["xsic"] = paired_firm_boot(per_q_xsic[ma], per_q_xsic[mb], n_boot=10000)
                blk["comp"] = paired_firm_boot(per_q_comp[ma], per_q_comp[mb], n_boot=10000)
            if ma in per_q_p10k and mb in per_q_p10k:
                blk["p10k"] = paired_firm_boot(per_q_p10k[ma], per_q_p10k[mb], n_boot=10000)
            sig[pair_label] = blk

    # Masked DE vs EN paired CI for CompanySim-N (A8: check exact CI!)
    if "CompanySim-N" in per_q_de116_m:
        sig["Paired_116_Masked_DE_vs_EN_CompanySimN"] = paired_firm_boot(per_q_de116_m["CompanySim-N"], per_q_en116_m["CompanySim-N"], n_boot=10000)

    out = {
        "wall_sec": round(time.time() - t0, 1),
        "forensic_audits": forensic,
        "suite1_core_retrieval": suite1,
        "suite2_public_markets": {
            "N_ew_24m": len(cs_ew),
            "N_ff5_24m": len(cs_ff5),
            "N_ff5_60m": len(cs_ff5_60),
            "N_evs": int(len(evs_idx)),
            "N_pb": int(len(pb_idx)),
            "N_13f": int(len(cs_13f)),
            "models": suite2_models,
            "ev_sales_subsamples_true_r2oos_and_r2": evs_subsamples,
        },
        "suite4_pe_verified_c4": suite4,
        "significance_10k_unified": sig,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\n=== C7 UNIFIED MASTER EVAL DONE in {out['wall_sec']}s -> {OUT_JSON} ===", flush=True)


if __name__ == "__main__":
    main()
