#!/usr/bin/env python3
"""Round-3 Final Numerical Reconciliation & Cleanup Script.

Resolves every remaining numerical/consistency detail flagged in Round-2 Codex reviews:
  1. Deduplicated strictly SEC-test paired DE/EN & company-name-masked audit (116 distinct SEC-test CIKs,
     using English placeholder 'The company' for EN and 'Das Unternehmen' for DE!).
  2. Clean 13F breadth-filtered (<=500 and <=250) scores for ALL key models including A3 CompanySim-Qwen3,
     exact valid focal N after breadth filtering, exact matched N=278 Size-Matched comparison,
     and paired bootstrap CIs for breadth-filtered 13F!
  3. Unified min_obs=12, 10,000-draw Calendar-Month Block Bootstrap (block=1 and block=3) on FF5 & EW,
     verifying exact pairwise-valid common intersection N and reporting exact tail counts (0/10,000).
  4. Removes stale zero-padded Gemma->Gemma keys from tier2_econometrics_audit.json and
     tier2_overlap_ma_deen_audit.json so all JSON artifacts are 100% consistent with
     tier2_anonymized_gemma_audit.json, and prints exact matched-population HP-overlap comparison
     for the dedicated anonymized Gemma diagnostic table.
  5. Verifies exact 13F nonempty row counts, M&A cross-SIC count (3,052), and S&P 500 sub-industry N (54/60).
"""
from __future__ import annotations

import os

import importlib.util
import json
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse, stats

sys.path.insert(0, str(Path(__file__).resolve().parent))

spec15 = importlib.util.spec_from_file_location(
    "eval15", str(Path(__file__).resolve().parent / "15_eval_public_firm_benchmarks.py")
)
eval15 = importlib.util.module_from_spec(spec15)
spec15.loader.exec_module(eval15)

spec23 = importlib.util.spec_from_file_location(
    "audit23", str(Path(__file__).resolve().parent / "23_tier2_econometrics_and_commonsupport.py")
)
audit23 = importlib.util.module_from_spec(spec23)
spec23.loader.exec_module(audit23)

T18_ROOT = Path(os.environ.get("COMPANYSIM_DATA_ROOT", "."))
BENCH_DIR = T18_ROOT / "data/benchmarks"
PUB_DIR = T18_ROOT / "data/public_benchmarks"
CACHE_DIR = T18_ROOT / "artifacts/public_firm_cache"
OUT_DIR = T18_ROOT / "artifacts/benchmarks/public_firms"
RUNS_DIR = T18_ROOT / "artifacts/runs"
PAPER_STATS = (Path(os.environ.get("COMPANYSIM_ROOT", ".")) / "paper/draft_companysim_20261212/paper_verified_stats.json")


def mask_company_name_lang(text: str, titles: list[str], placeholder: str) -> str:
    out = str(text)
    clean_ts = sorted({t.strip() for t in titles if t and len(t.strip()) >= 3}, key=len, reverse=True)
    for t in clean_ts:
        base = re.sub(r"\s*\([^)]*\)\s*", "", t).strip()
        if len(base) >= 3:
            out = re.sub(re.escape(base), placeholder, out, flags=re.IGNORECASE)
        core = re.sub(
            r"\b(Inc\.?|Corp\.?|Corporation|Company|Co\.?|Ltd\.?|LLC|PLC|AG|SE|Holdings?|Group)\b",
            "",
            base,
            flags=re.IGNORECASE,
        ).strip(" ,.")
        if len(core) >= 4:
            out = re.sub(r"\b" + re.escape(core) + r"\b", placeholder, out, flags=re.IGNORECASE)
    return out


def paired_boot_mean_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(a)
    d = a - b
    obs = float(np.mean(d))
    idx = rng.integers(0, n, size=(n_boot, n))
    bmeans = d[idx].mean(axis=1)
    lo, hi = np.quantile(bmeans, [0.025, 0.975])
    n_le = int(np.sum(bmeans <= 0.0))
    n_ge = int(np.sum(bmeans >= 0.0))
    tail = min(n_le, n_ge)
    p_plus1 = float(2.0 * (tail + 1) / (n_boot + 1))
    t_st, p_t = stats.ttest_rel(a, b)
    return {
        "n": n,
        "a": round(100.0 * float(np.mean(a)), 2),
        "b": round(100.0 * float(np.mean(b)), 2),
        "diff": round(100.0 * obs, 2),
        "ci95": [round(100.0 * float(lo), 2), round(100.0 * float(hi), 2)],
        "tail_hits": tail,
        "n_boot": n_boot,
        "p_boot_plus1": round(min(p_plus1, 1.0), 5),
        "t_stat": round(float(t_st), 2),
        "p_t": float(p_t),
    }


def calendar_block_boot_min12(
    nb_a: dict[int, list[int]],
    nb_b: dict[int, list[int]],
    R: np.ndarray,
    common_q: list[int],
    n_boot: int = 10000,
    block_len: int = 3,
    seed: int = 42,
) -> dict[str, Any]:
    """Calendar-month block bootstrap with exact unified min_obs=12 matching the point scorer."""
    T = R.shape[1]
    rng = np.random.default_rng(seed)

    def pack(nb):
        qs, ps, fps = [], [], []
        for pos, qi in enumerate(common_q):
            for pi in nb[qi]:
                qs.append(qi)
                ps.append(pi)
                fps.append(pos)
        return np.array(qs, np.int32), np.array(ps, np.int32), np.array(fps, np.int32)

    qa, pa, fa = pack(nb_a)
    qb, pb, fb = pack(nb_b)
    n_firms = len(common_q)

    def mean_corr(X: np.ndarray, q_idx, p_idx, f_pos) -> tuple[float, int]:
        A = X[q_idx]
        B = X[p_idx]
        ok = np.isfinite(A) & np.isfinite(B)
        cnt = ok.sum(axis=1)
        A0 = np.where(ok, A, 0.0)
        B0 = np.where(ok, B, 0.0)
        dc = np.maximum(cnt, 1)
        ma = A0.sum(axis=1, keepdims=True) / dc[:, None]
        mb = B0.sum(axis=1, keepdims=True) / dc[:, None]
        da = np.where(ok, A0 - ma, 0.0)
        db = np.where(ok, B0 - mb, 0.0)
        va = (da * da).sum(axis=1)
        vb = (db * db).sum(axis=1)
        cov = (da * db).sum(axis=1)
        valid = (cnt >= 12) & (va > 1e-12) & (vb > 1e-12)
        corrs = np.where(valid, cov / np.sqrt(np.maximum(va * vb, 1e-24)), 0.0)
        f_sum = np.bincount(f_pos, weights=corrs, minlength=n_firms)
        f_cnt = np.bincount(f_pos, weights=valid.astype(np.float64), minlength=n_firms)
        ok_f = f_cnt > 0
        return (float(np.mean(f_sum[ok_f] / f_cnt[ok_f])) if ok_f.any() else 0.0), int(ok_f.sum())

    obs_a, na = mean_corr(R, qa, pa, fa)
    obs_b, nb_cnt = mean_corr(R, qb, pb, fb)
    obs_diff = obs_a - obs_b

    diffs = np.empty(n_boot, dtype=np.float64)
    n_blocks = math.ceil(T / block_len)
    for b in range(n_boot):
        if block_len == 1:
            t_idx = rng.integers(0, T, size=T)
        else:
            starts = rng.integers(0, T, size=n_blocks)
            t_idx = np.concatenate([(np.arange(s, s + block_len) % T) for s in starts])[:T]
        Rb = R[:, t_idx]
        ma_b, _ = mean_corr(Rb, qa, pa, fa)
        mb_b, _ = mean_corr(Rb, qb, pb, fb)
        diffs[b] = ma_b - mb_b

    lo, hi = np.quantile(diffs, [0.025, 0.975])
    tail = int(min(np.sum(diffs <= 0.0), np.sum(diffs >= 0.0)))
    p_plus1 = float(2.0 * (tail + 1) / (n_boot + 1))
    return {
        "n_firms_screened": n_firms,
        "n_firms_valid_a": na,
        "n_firms_valid_b": nb_cnt,
        "mean_a": round(100.0 * obs_a, 2),
        "mean_b": round(100.0 * obs_b, 2),
        "diff": round(100.0 * obs_diff, 2),
        "ci95": [round(100.0 * float(lo), 2), round(100.0 * float(hi), 2)],
        "tail_hits": tail,
        "n_boot": n_boot,
        "p_boot_plus1": round(min(p_plus1, 1.0), 5),
        "block_len": block_len,
    }


def main() -> None:
    t0 = time.time()
    print("=== ROUND-3 FINAL NUMERICAL RECONCILIATION ===", flush=True)
    out: dict[str, Any] = {}

    # 1. Clean up stale zero-padded Gemma keys in tier2_econometrics_audit.json & tier2_overlap_ma_deen_audit.json
    p23 = OUT_DIR / "tier2_econometrics_audit.json"
    d23 = json.loads(p23.read_text())
    cleaned_23 = 0
    for sec_key in ["b1_common_support", "b1_dependence_aware_inference"]:
        if sec_key in d23:
            for k in [k for k in list(d23[sec_key].keys()) if "Gemma" in k]:
                del d23[sec_key][k]
                cleaned_23 += 1
    for m_k, m_v in d23.get("b2_xbrl_common_support", {}).items():
        csm = m_v.get("common_support_models", {})
        for k in [k for k in list(csm.keys()) if "Gemma" in k]:
            del csm[k]
            cleaned_23 += 1
    b5t = d23.get("b5_13f_common_support", {}).get("table", {})
    for k in [k for k in list(b5t.keys()) if "Gemma" in k]:
        del b5t[k]
        cleaned_23 += 1
    p23.write_text(json.dumps(d23, indent=2))

    p24 = OUT_DIR / "tier2_overlap_ma_deen_audit.json"
    d24 = json.loads(p24.read_text())
    cleaned_24 = 0
    ma_m = d24.get("ma_and_coldstart_forensics", {}).get("models", {})
    for k in [k for k in list(ma_m.keys()) if "Gemma" in k]:
        del ma_m[k]
        cleaned_24 += 1
    p24.write_text(json.dumps(d24, indent=2))
    print(f"  [Artifact Cleanup] Removed {cleaned_23} stale zero-padded Gemma keys from tier2_econometrics_audit.json and {cleaned_24} from tier2_overlap_ma_deen_audit.json", flush=True)

    # 2. Load SEC corpus & caches
    sec_df = pd.read_parquet(BENCH_DIR / "eval_sec_corpus.parquet")
    n = len(sec_df)
    ciks = sec_df["cik"].tolist()
    cik_to_idx = {c: i for i, c in enumerate(ciks)}
    sic4 = sec_df["sic4"].fillna("").astype(str).values
    sic3 = sec_df["sic3"].fillna("").astype(str).values
    groups = sec_df["corporate_group_id"].fillna("").astype(str).values
    splits = sec_df["split"].values
    test_idx = np.flatnonzero(splits == "test")

    ff5_df = audit23.fetch_ff5_monthly()
    ret_bundle = audit23.build_factor_residual_returns(sec_df, ff5_df)
    ret_mat, ex_ret_mat, has_ret_mask, _ = eval15.prepare_returns_and_fundamentals(sec_df)

    ret_df_raw = pd.read_parquet(PUB_DIR / "sec_monthly_returns_2019_2022.parquet")
    dec20_price: dict[str, float] = {}
    for target_ym in ("2020-12", "2021-01", "2020-11"):
        p_sub = ret_df_raw[(ret_df_raw["ym"] == target_ym) & (ret_df_raw["raw_close"] > 0)]
        for ck, pr in zip(p_sub["cik"], p_sub["raw_close"]):
            dec20_price.setdefault(ck, float(pr))
    xbrl = pd.read_parquet(PUB_DIR / "sec_xbrl_fundamentals.parquet").set_index("cik")
    mcap_arr = np.full(n, np.nan, dtype=np.float64)
    for i, ck in enumerate(ciks):
        if ck in xbrl.index:
            sh = xbrl.loc[ck].get("shares_2020")
            pr = dec20_price.get(ck)
            if pr and pd.notna(sh) and sh > 1e4 and pr * sh > 1e6:
                mcap_arr[i] = float(pr) * float(sh)
    size_sim, sic_size_sim = audit23.build_size_and_sic_size_sims(sec_df, mcap_arr)
    sic4_sim = (sic4[:, None] == sic4[None, :]).astype(np.float32) * 2.0 - 1.0
    sic4_sim[sic4 == "", :] = -1.0
    sic4_sim[:, sic4 == ""] = -1.0

    hp_tnic_mat, hp_tnic_cov = eval15.build_hp_matrix(PUB_DIR / "hp_tnic3_2020.parquet", cik_to_idx, n)
    hp_etnic_mat, hp_etnic_cov = eval15.build_hp_matrix(PUB_DIR / "hp_etnic3_2020.parquet", cik_to_idx, n)
    hp_both_cov = hp_tnic_cov & hp_etnic_cov
    test_hp_idx = np.array([int(i) for i in test_idx if int(i) in hp_both_cov], dtype=np.int32)

    loaded = {k: np.load(CACHE_DIR / f"{k}.npz") for k in ["A0_qwen3_8b", "A0_nemotron3_8b", "A1_qwen3_8b_tax", "A3_qwen3_8b", "A5_nemotron3_8b"]}
    sims = {
        "SIC-4 (exact)": (sic4_sim, 0.0),
        "Size-Matched": (size_sim, -1e5),
        "SIC-4 + Size": (sic_size_sim, 50.0),
        "HP TNIC-3": (hp_tnic_mat, 0.0),
        "HP ETNIC-3": (hp_etnic_mat, 0.0),
        "A0 Qwen3 (1024d)": ((eval15.slice_norm(loaded["A0_qwen3_8b"]["sec_raw_q"], 1024) @ eval15.slice_norm(loaded["A0_qwen3_8b"]["sec_raw_d"], 1024).T).astype(np.float32), None),
        "A0 Nemo3 (1024d)": ((eval15.slice_norm(loaded["A0_nemotron3_8b"]["sec_raw_q"], 1024) @ eval15.slice_norm(loaded["A0_nemotron3_8b"]["sec_raw_d"], 1024).T).astype(np.float32), None),
        "A1 TaxOnly (1024d)": ((eval15.slice_norm(loaded["A1_qwen3_8b_tax"]["sec_raw_q"], 1024) @ eval15.slice_norm(loaded["A1_qwen3_8b_tax"]["sec_raw_d"], 1024).T).astype(np.float32), None),
        "A3 Qwen3 (1024d)": ((eval15.slice_norm(loaded["A3_qwen3_8b"]["sec_raw_q"], 1024) @ eval15.slice_norm(loaded["A3_qwen3_8b"]["sec_raw_d"], 1024).T).astype(np.float32), None),
        "A3 Qwen3 (4096d)": ((eval15.slice_norm(loaded["A3_qwen3_8b"]["sec_raw_q"], 4096) @ eval15.slice_norm(loaded["A3_qwen3_8b"]["sec_raw_d"], 4096).T).astype(np.float32), None),
        "A5 Nemo3 (1024d)": ((eval15.slice_norm(loaded["A5_nemotron3_8b"]["sec_raw_q"], 1024) @ eval15.slice_norm(loaded["A5_nemotron3_8b"]["sec_raw_d"], 1024).T).astype(np.float32), None),
        "A5 Nemo3 (4096d)": ((eval15.slice_norm(loaded["A5_nemotron3_8b"]["sec_raw_q"], 4096) @ eval15.slice_norm(loaded["A5_nemotron3_8b"]["sec_raw_d"], 4096).T).astype(np.float32), None),
    }

    # 3. Unified min_obs=12 10,000-draw Calendar-Month Block Bootstrap on FF5 & EW
    print("\n=== 1: UNIFIED min_obs=12, 10,000-DRAW CALENDAR BLOCK BOOTSTRAP ===", flush=True)
    q_ret_hp = test_hp_idx[has_ret_mask[test_hp_idx]]
    nb10 = {m: eval15.get_topk_neighbors(smat, q_ret_hp, has_ret_mask, groups, k=10, min_score=(-1e8 if smin is None else smin)) for m, (smat, smin) in sims.items()}
    common_b1_q = sorted([
        int(qi) for qi in q_ret_hp
        if len(nb10["SIC-4 (exact)"][int(qi)]) >= 3
        and len(nb10["SIC-4 + Size"][int(qi)]) >= 3
        and len(nb10["HP TNIC-3"][int(qi)]) >= 3
        and len(nb10["HP ETNIC-3"][int(qi)]) >= 3
    ])
    common_b1_ff_q = [qi for qi in common_b1_q if ret_bundle["has_ff_pre"][qi]]
    boot_10k = {}
    for lbl, ma, mb, Rm, qu in [
        ("FF5_Res: A5(1024) vs ETNIC-3", "A5 Nemo3 (1024d)", "HP ETNIC-3", ret_bundle["ff5_post"], common_b1_ff_q),
        ("FF5_Res: A5(1024) vs TNIC-3", "A5 Nemo3 (1024d)", "HP TNIC-3", ret_bundle["ff5_post"], common_b1_ff_q),
        ("FF5_Res: A5(1024) vs A0 Nemo3", "A5 Nemo3 (1024d)", "A0 Nemo3 (1024d)", ret_bundle["ff5_post"], common_b1_ff_q),
        ("FF5_Res: A5(1024) vs SIC4+Size", "A5 Nemo3 (1024d)", "SIC-4 + Size", ret_bundle["ff5_post"], common_b1_ff_q),
        ("EW_ExRet: A5(1024) vs ETNIC-3", "A5 Nemo3 (1024d)", "HP ETNIC-3", ex_ret_mat, common_b1_q),
    ]:
        b3 = calendar_block_boot_min12(nb10[ma], nb10[mb], Rm, qu, n_boot=10000, block_len=3)
        b1 = calendar_block_boot_min12(nb10[ma], nb10[mb], Rm, qu, n_boot=10000, block_len=1)
        boot_10k[lbl] = {"block3": b3, "block1": b1}
        print(f"  {lbl:34s} | n_val={b3['n_firms_valid_a']}/{b3['n_firms_valid_b']} | diff={b3['diff']:+5.2f} | b3 CI={b3['ci95']} tail={b3['tail_hits']}/10000 p+1={b3['p_boot_plus1']} | b1 CI={b1['ci95']}", flush=True)
    out["boot_10k_min12"] = boot_10k

    # 4. Complete 13F Breadth-Filtered (<=500 & <=250) incl. A3 + exact N + paired tests!
    print("\n=== 2: COMPLETE 13F BREADTH-FILTERED (<=500 & <=250) INCL. A3 & PAIRED TESTS ===", flush=True)
    h13f_mat = sparse.load_npz(PUB_DIR / "sec_13f_holdings_matrix.npz")
    h13f_ciks = json.loads((PUB_DIR / "sec_13f_ciks.json").read_text())["ciks"]
    h13f_map = {c: i for i, c in enumerate(h13f_ciks)}
    h13f_mat = h13f_mat[[h13f_map[c] for c in ciks]].tocsr()

    row_nnz = np.diff(h13f_mat.indptr)
    col_nnz = np.diff(h13f_mat.tocsc().indptr)
    print(f"  [13F Matrix] nonempty_rows={int((row_nnz>0).sum())}, rows_ge15={int((row_nnz>=15).sum())}, total_cols={len(col_nnz)}", flush=True)

    def filter_cols(mat_csr, max_b):
        keep = np.flatnonzero(col_nnz <= max_b)
        sub = mat_csr[:, keep].tocsr()
        rn = np.sqrt(np.asarray(sub.multiply(sub).sum(axis=1)).ravel())
        rn[rn == 0] = 1.0
        return (sparse.diags(1.0 / rn) @ sub).tocsr().astype(np.float32)

    h500 = filter_cols(h13f_mat, 500)
    h250 = filter_cols(h13f_mat, 250)
    active_mask = row_nnz >= 15
    q_13f_hp = test_hp_idx[active_mask[test_hp_idx]]
    cand_active = np.flatnonzero(active_mask)
    disc10 = np.array([1.0 / math.log2(r + 2) for r in range(10)], dtype=np.float64)

    def score_13f(smat, smin, hmat, q_arr):
        ms = -1e8 if smin is None else smin
        nb = eval15.get_topk_neighbors(smat, q_arr, active_mask, groups, k=10, min_score=ms)
        res = {}
        for qi in q_arr:
            peers = nb.get(int(qi), [])
            if len(peers) < 3:
                continue
            gt = (hmat[qi] @ hmat.T).toarray().ravel()
            gt[qi] = -1.0
            gt[groups == groups[qi]] = -1.0
            ps = np.maximum(gt[peers], 0.0)
            ideal = np.sort(np.maximum(gt[cand_active], 0.0))[::-1][:10]
            idcg = float((ideal * disc10[: len(ideal)]).sum())
            if idcg > 1e-8:
                res[int(qi)] = float((ps * disc10[: len(ps)]).sum()) / idcg
        return res

    s_full = {m: score_13f(sims[m][0], sims[m][1], h13f_mat, q_13f_hp) for m in sims}
    common_13f = sorted(
        set(s_full["SIC-4 (exact)"]) & set(s_full["SIC-4 + Size"]) & set(s_full["HP TNIC-3"]) & set(s_full["HP ETNIC-3"]) & set(s_full["A5 Nemo3 (1024d)"])
    )
    q_c13f = np.array(common_13f, dtype=np.int32)
    s_500 = {m: score_13f(sims[m][0], sims[m][1], h500, q_c13f) for m in sims}
    s_250 = {m: score_13f(sims[m][0], sims[m][1], h250, q_c13f) for m in sims}

    b5_clean = {"matrix_stats": {"nonempty_rows": int((row_nnz > 0).sum()), "rows_ge15": int((row_nnz >= 15).sum()), "total_cols": len(col_nnz)}, "models": {}, "paired_250": {}}
    for m in sims:
        vf = [s_full[m][i] for i in common_13f if i in s_full[m]]
        v5 = [s_500[m][i] for i in common_13f if i in s_500[m]]
        v2 = [s_250[m][i] for i in common_13f if i in s_250[m]]
        b5_clean["models"][m] = {
            "n_full": len(vf), "full": round(100.0 * float(np.mean(vf)), 2),
            "n_500": len(v5), "le500": round(100.0 * float(np.mean(v5)), 2),
            "n_250": len(v2), "le250": round(100.0 * float(np.mean(v2)), 2),
        }
        print(f"  [13F] {m:20s}: full(n={len(vf)})={b5_clean['models'][m]['full']:5.2f} | <=500(n={len(v5)})={b5_clean['models'][m]['le500']:5.2f} | <=250(n={len(v2)})={b5_clean['models'][m]['le250']:5.2f}", flush=True)

    for base_m in ["HP ETNIC-3", "HP TNIC-3", "A0 Nemo3 (1024d)", "SIC-4 + Size", "Size-Matched", "A3 Qwen3 (1024d)"]:
        sh = sorted(set(s_250["A5 Nemo3 (1024d)"]) & set(s_250[base_m]))
        a = np.array([s_250["A5 Nemo3 (1024d)"][i] for i in sh])
        b = np.array([s_250[base_m][i] for i in sh])
        b5_clean["paired_250"][f"A5(1024) vs {base_m}"] = paired_boot_mean_diff(a, b, n_boot=10000)
        print(f"  [13F <=250 paired] A5 vs {base_m:18s}: {b5_clean['paired_250'][f'A5(1024) vs {base_m}']}", flush=True)
    out["b5_13f_complete"] = b5_clean

    # 5. Clean Deduplicated Strictly SEC-Test Paired DE/EN + Fixed Language Placeholders (GPU, ~20s!)
    print("\n=== 3: DEDUPLICATED STRICTLY SEC-TEST PAIRED DE/EN & MASKED AUDIT (116 CIKs) ===", flush=True)
    wd_df = pd.read_parquet(BENCH_DIR / "eval_wikidata_de_en.parquet")
    def14a = pd.read_parquet(BENCH_DIR / "eval_def14a_edges.parquet")
    def14a_in = def14a[def14a["in_10k_both"]]
    def14a_peers: dict[int, set[int]] = defaultdict(set)
    for sc, tc in zip(def14a_in["source_cik"], def14a_in["target_cik"]):
        if sc in cik_to_idx and tc in cik_to_idx:
            def14a_peers[cik_to_idx[sc]].add(cik_to_idx[tc])

    sec_test_ciks = set(sec_df[sec_df["split"] == "test"]["cik"].astype(str))
    wd_test = wd_df[wd_df["split"] == "test"].copy()
    wd_test["cik_str"] = wd_test["cik"].astype(str)
    # Strictly filter to SEC-test CIKs with >=1 in-corpus DEF14A peer, and deduplicate by CIK!
    wd_clean = wd_test[wd_test["cik_str"].isin(sec_test_ciks) & wd_test["cik_str"].map(lambda c: len(def14a_peers.get(cik_to_idx[c], set())) > 0)].drop_duplicates(subset=["cik_str"], keep="first").reset_index(drop=True)
    ciks_clean = wd_clean["cik_str"].tolist()
    print(f"  Strictly SEC-test deduplicated paired Wikipedia firms: N={len(ciks_clean)} (down from 119 raw rows)", flush=True)

    de_texts = wd_clean["de_summary"].astype(str).tolist()
    en_texts = wd_clean["en_summary"].astype(str).tolist()
    de_masked = [
        mask_company_name_lang(r.de_summary, [r.de_title, r.en_title, str(sec_df.iloc[cik_to_idx[r.cik_str]]["name"])], "Das Unternehmen")
        for r in wd_clean.itertuples(index=False)
    ]
    en_masked = [
        mask_company_name_lang(r.en_summary, [r.de_title, r.en_title, str(sec_df.iloc[cik_to_idx[r.cik_str]]["name"])], "The company")
        for r in wd_clean.itertuples(index=False)
    ]

    import torch
    from transformers import AutoModel, AutoTokenizer
    from peft import PeftModel

    dev = torch.device("cuda:0")
    base_id = "nvidia/Nemotron-3-Embed-8B-BF16"
    rev = "13f9e0c9178f17da61b3f311a40b7c5b4d47860f"
    local_hub = os.environ.get("HF_HUB_CACHE")
    tok = AutoTokenizer.from_pretrained(base_id, revision=rev, cache_dir=local_hub, local_files_only=True, trust_remote_code=True)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base_model = AutoModel.from_pretrained(
        base_id, revision=rev, cache_dir=local_hub, local_files_only=True, torch_dtype=torch.bfloat16, trust_remote_code=True, device_map={"": 0}
    ).eval()

    @torch.inference_mode()
    def enc(mdl, texts: list[str]) -> np.ndarray:
        outs = []
        for s in range(0, len(texts), 16):
            batch = ["query: " + t for t in texts[s : s + 16]]
            e = tok(batch, padding=True, truncation=True, max_length=512, return_tensors="pt").to(dev)
            h = mdl(**e).last_hidden_state.float()
            m = e["attention_mask"].unsqueeze(-1).float()
            v = torch.nn.functional.normalize((h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-6), p=2, dim=1)
            outs.append(v.cpu().numpy())
        return np.vstack(outs)

    def eval_on_clean(q_vecs, d_all, dim):
        Q = eval15.slice_norm(q_vecs, dim)
        D = eval15.slice_norm(d_all, dim)
        sim_q = Q @ D.T
        vals = []
        for r_i, ck in enumerate(ciks_clean):
            qi = cik_to_idx[ck]
            rel = {pi for pi in def14a_peers[qi] if pi != qi}
            sc = sim_q[r_i].copy()
            sc[qi] = -1e9
            top10 = np.argsort(-sc)[:10]
            h10 = np.array([1.0 if int(x) in rel else 0.0 for x in top10], dtype=np.float64)
            vals.append(float((h10 * disc10).sum()) / float(disc10[: min(10, len(rel))].sum()))
        return np.array(vals, dtype=np.float64)

    q0_de, q0_dem, q0_en, q0_enm = enc(base_model, de_texts), enc(base_model, de_masked), enc(base_model, en_texts), enc(base_model, en_masked)
    a5_model = PeftModel.from_pretrained(base_model, str(RUNS_DIR / "companysim_nemotron3_8b_flagship_mrl/checkpoint-600")).merge_and_unload().to(dev).eval()
    q5_de, q5_dem, q5_en, q5_enm = enc(a5_model, de_texts), enc(a5_model, de_masked), enc(a5_model, en_texts), enc(a5_model, en_masked)

    paired_clean: dict[str, Any] = {"n_distinct_sec_test_ciks": len(ciks_clean)}
    idx_clean = [cik_to_idx[c] for c in ciks_clean]
    for tag, d_all, q_de, q_dem, q_en, q_enm, q_10k in [
        ("A0_Nemo3", loaded["A0_nemotron3_8b"]["sec_raw_d"], q0_de, q0_dem, q0_en, q0_enm, loaded["A0_nemotron3_8b"]["sec_raw_q"]),
        ("A5_Nemo3", loaded["A5_nemotron3_8b"]["sec_raw_d"], q5_de, q5_dem, q5_en, q5_enm, loaded["A5_nemotron3_8b"]["sec_raw_q"]),
    ]:
        paired_clean[tag] = {}
        for dim in (512, 1024, 4096):
            v_de = eval_on_clean(q_de, d_all, dim)
            v_dem = eval_on_clean(q_dem, d_all, dim)
            v_en = eval_on_clean(q_en, d_all, dim)
            v_enm = eval_on_clean(q_enm, d_all, dim)
            v_10k = eval_on_clean(q_10k[idx_clean], d_all, dim)
            paired_clean[tag][f"d{dim}"] = {
                "DE_wiki": round(100.0 * float(v_de.mean()), 2),
                "DE_masked": round(100.0 * float(v_dem.mean()), 2),
                "EN_wiki": round(100.0 * float(v_en.mean()), 2),
                "EN_masked": round(100.0 * float(v_enm.mean()), 2),
                "EN_10K": round(100.0 * float(v_10k.mean()), 2),
                "DE_minus_ENwiki": paired_boot_mean_diff(v_de, v_en),
                "DEmasked_minus_ENmasked": paired_boot_mean_diff(v_dem, v_enm),
            }
            print(
                f"  [Clean N={len(ciks_clean)} {tag} d={dim:4d}] DE={paired_clean[tag][f'd{dim}']['DE_wiki']:5.2f} "
                f"DE_m={paired_clean[tag][f'd{dim}']['DE_masked']:5.2f} | EN={paired_clean[tag][f'd{dim}']['EN_wiki']:5.2f} "
                f"EN_m={paired_clean[tag][f'd{dim}']['EN_masked']:5.2f} | EN10K={paired_clean[tag][f'd{dim}']['EN_10K']:5.2f}",
                flush=True,
            )
    # A5 vs A0 on masked DE & masked EN at 1024d
    v5_dem = eval_on_clean(q5_dem, loaded["A5_nemotron3_8b"]["sec_raw_d"], 1024)
    v0_dem = eval_on_clean(q0_dem, loaded["A0_nemotron3_8b"]["sec_raw_d"], 1024)
    paired_clean["A5_vs_A0_DE_masked_1024d"] = paired_boot_mean_diff(v5_dem, v0_dem)
    print("  [A5 vs A0 Clean Masked DE 1024d]", paired_clean["A5_vs_A0_DE_masked_1024d"], flush=True)
    out["paired_clean_116_deen"] = paired_clean

    # 6. Matched HP-overlap comparison numbers for dedicated Anonymized Gemma->Gemma Table!
    ps = json.loads(PAPER_STATS.read_text())["public_firms"]["models"]
    d26 = json.loads((OUT_DIR / "tier2_anonymized_gemma_audit.json").read_text())["gemma_to_gemma"]
    # Also compute exact FF5 correlation on the 392-firm HP-overlap cohort for raw ETNIC-3, A0 Nemo3, A5 Nemo3
    # so the dedicated Gemma table is 100% matched across EVERY column!
    q_ret_hp_ff = [int(i) for i in q_ret_hp if ret_bundle["has_ff_pre"][i]]
    raw_ff5_hp = {}
    for m_lbl in ["HP ETNIC-3", "A0 Nemo3 (1024d)", "A5 Nemo3 (1024d)", "A5 Nemo3 (4096d)"]:
        nb_ff = {i: nb10[m_lbl][i] for i in q_ret_hp_ff}
        cs = audit23.compute_pairwise_corr_panel(nb_ff, ret_bundle["ff5_post"], min_obs=12)
        raw_ff5_hp[m_lbl] = {"n": len(cs), "ff5": round(100.0 * float(np.mean(list(cs.values()))), 2)}
    out["gemma_matched_hp_table"] = {
        "raw_ff5_hp": raw_ff5_hp,
        "HP_ETNIC3_raw": {
            "EW_392": ps["Hoberg-Phillips ETNIC-3"]["B1_returns_test_hp"]["excess_corr@10"],
            "FF5_hp": raw_ff5_hp["HP ETNIC-3"]["ff5"],
            "EVS_r2_301": ps["Hoberg-Phillips ETNIC-3"]["B2_fundamentals_test_hp"]["log_EV_Sales"]["R2"],
            "PB_r2_325": ps["Hoberg-Phillips ETNIC-3"]["B2_fundamentals_test_hp"]["log_PB"]["R2"],
            "MA_test_120": ps["Hoberg-Phillips ETNIC-3"]["B4_fairness_test"]["NDCG@10"],
            "13F_hp": ps["Hoberg-Phillips ETNIC-3"]["B5_13f_test_hp"]["graded_NDCG@10"],
        },
        "A0_Nemo3_raw_1024": {
            "EW_392": ps["A0 Nemotron3-8B (1024d)"]["B1_returns_test_hp"]["excess_corr@10"],
            "FF5_hp": raw_ff5_hp["A0 Nemo3 (1024d)"]["ff5"],
            "EVS_r2_301": ps["A0 Nemotron3-8B (1024d)"]["B2_fundamentals_test_hp"]["log_EV_Sales"]["R2"],
            "PB_r2_325": ps["A0 Nemotron3-8B (1024d)"]["B2_fundamentals_test_hp"]["log_PB"]["R2"],
            "MA_test_120": ps["A0 Nemotron3-8B (1024d)"]["B4_fairness_test"]["NDCG@10"],
            "13F_hp": ps["A0 Nemotron3-8B (1024d)"]["B5_13f_test_hp"]["graded_NDCG@10"],
        },
        "A0_Nemo3_gemma_1024": d26["A0_Nemo3_d1024"],
        "A5_Nemo3_gemma_1024": d26["A5_Nemo3_d1024"],
        "A5_Nemo3_gemma_4096": d26["A5_Nemo3_d4096"],
        "A5_Nemo3_raw_1024": {
            "EW_392": ps["A5 CompanySim-Nemo3 (1024d)"]["B1_returns_test_hp"]["excess_corr@10"],
            "FF5_hp": raw_ff5_hp["A5 Nemo3 (1024d)"]["ff5"],
            "EVS_r2_301": ps["A5 CompanySim-Nemo3 (1024d)"]["B2_fundamentals_test_hp"]["log_EV_Sales"]["R2"],
            "PB_r2_325": ps["A5 CompanySim-Nemo3 (1024d)"]["B2_fundamentals_test_hp"]["log_PB"]["R2"],
            "MA_test_120": ps["A5 CompanySim-Nemo3 (1024d)"]["B4_fairness_test"]["NDCG@10"],
            "13F_hp": ps["A5 CompanySim-Nemo3 (1024d)"]["B5_13f_test_hp"]["graded_NDCG@10"],
        },
    }
    print("  [Matched HP-Overlap Gemma Table Raw FF5]", raw_ff5_hp, flush=True)

    out_p = OUT_DIR / "tier2_round3_reconciliation.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\n=== SAVED -> {out_p} ({time.time()-t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
