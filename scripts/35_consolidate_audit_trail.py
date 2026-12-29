#!/usr/bin/env python3
"""Consolidate complete CPU audit trail into tier2_round3_reconciliation.json.

Restores/persists without overwriting existing keys:
  1. boot_10k_min12: 10,000-draw calendar-month block bootstrap (block=3 & block=1)
     on FF5 and EW excess returns for CompanySim-N vs ETNIC-3, TNIC-3, Base-N, SIC-4+Size.
  2. b5_13f_complete: Complete 13F co-holding NDCG@10 (full, <=500, <=250) for all models
     in Table 4 + paired 10,000-draw tests at <=250.
  3. b4_ma_test_hp_106: All-model strict held-out M&A fairness-opinion NDCG@10 on the
     N=106 HP-covered subset (so every cell in Table 4 is backed by on-disk JSON).
  4. phase2_vs_public_xsic_check: Inspects why TaxOnly-Q vs Base-Q cross-SIC DEF 14A
     differs by 0.1-0.2 pp between phase2 (13.17 vs 9.30) and public_firms (13.05 vs 9.35).
"""
from __future__ import annotations

import os

import importlib.util
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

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

spec27 = importlib.util.spec_from_file_location(
    "rec27", str(Path(__file__).resolve().parent / "27_round3_final_reconciliation.py")
)
rec27 = importlib.util.module_from_spec(spec27)
spec27.loader.exec_module(rec27)

T18_ROOT = Path(os.environ.get("COMPANYSIM_DATA_ROOT", "."))
BENCH_DIR = T18_ROOT / "data/benchmarks"
PUB_DIR = T18_ROOT / "data/public_benchmarks"
CACHE_DIR = T18_ROOT / "artifacts/public_firm_cache"
OUT_DIR = T18_ROOT / "artifacts/benchmarks/public_firms"
REC_PATH = OUT_DIR / "tier2_round3_reconciliation.json"


def main() -> None:
    t0 = time.time()
    existing = json.loads(REC_PATH.read_text())

    sec_df = pd.read_parquet(BENCH_DIR / "eval_sec_corpus.parquet")
    n = len(sec_df)
    ciks = sec_df["cik"].tolist()
    cik_to_idx = {c: i for i, c in enumerate(ciks)}
    sic4 = sec_df["sic4"].fillna("").astype(str).values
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

    # BM25 sim
    bm25_sim = eval15.build_bm25_similarity(sec_df["raw_text"].fillna("").astype(str).tolist())

    hp_tnic_mat, hp_tnic_cov = eval15.build_hp_matrix(PUB_DIR / "hp_tnic3_2020.parquet", cik_to_idx, n)
    hp_etnic_mat, hp_etnic_cov = eval15.build_hp_matrix(PUB_DIR / "hp_etnic3_2020.parquet", cik_to_idx, n)
    hp_both_cov = hp_tnic_cov & hp_etnic_cov
    test_hp_idx = np.array([int(i) for i in test_idx if int(i) in hp_both_cov], dtype=np.int32)

    loaded = {
        k: np.load(CACHE_DIR / f"{k}.npz")
        for k in ["A0_qwen3_8b", "A0_nemotron3_8b", "A1_qwen3_8b_tax", "A3_qwen3_8b", "A5_nemotron3_8b"]
    }

    def dense_sim(key: str, dim: int) -> np.ndarray:
        return (
            eval15.slice_norm(loaded[key]["sec_raw_q"], dim)
            @ eval15.slice_norm(loaded[key]["sec_raw_d"], dim).T
        ).astype(np.float32)

    sims = {
        "SIC-4 (exact)": (sic4_sim, 0.0),
        "Size-Matched": (size_sim, -1e5),
        "SIC-4 + Size": (sic_size_sim, 50.0),
        "BM25 (Okapi 10-K)": (bm25_sim, None),
        "HP TNIC-3": (hp_tnic_mat, 0.0),
        "HP ETNIC-3": (hp_etnic_mat, 0.0),
        "A0 Qwen3 (1024d)": (dense_sim("A0_qwen3_8b", 1024), None),
        "A0 Qwen3 (4096d)": (dense_sim("A0_qwen3_8b", 4096), None),
        "A0 Nemo3 (1024d)": (dense_sim("A0_nemotron3_8b", 1024), None),
        "A0 Nemo3 (4096d)": (dense_sim("A0_nemotron3_8b", 4096), None),
        "A1 TaxOnly (1024d)": (dense_sim("A1_qwen3_8b_tax", 1024), None),
        "A3 Qwen3 (1024d)": (dense_sim("A3_qwen3_8b", 1024), None),
        "A3 Qwen3 (4096d)": (dense_sim("A3_qwen3_8b", 4096), None),
        "A5 Nemo3 (512d)": (dense_sim("A5_nemotron3_8b", 512), None),
        "A5 Nemo3 (1024d)": (dense_sim("A5_nemotron3_8b", 1024), None),
        "A5 Nemo3 (4096d)": (dense_sim("A5_nemotron3_8b", 4096), None),
    }

    # 1. boot_10k_min12
    print("=== 1. 10,000-DRAW CALENDAR BLOCK BOOTSTRAP ===", flush=True)
    q_ret_hp = test_hp_idx[has_ret_mask[test_hp_idx]]
    nb10 = {
        m: eval15.get_topk_neighbors(smat, q_ret_hp, has_ret_mask, groups, k=10, min_score=(-1e8 if smin is None else smin))
        for m, (smat, smin) in sims.items()
    }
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
        b3 = rec27.calendar_block_boot_min12(nb10[ma], nb10[mb], Rm, qu, n_boot=10000, block_len=3)
        b1 = rec27.calendar_block_boot_min12(nb10[ma], nb10[mb], Rm, qu, n_boot=10000, block_len=1)
        boot_10k[lbl] = {"block3": b3, "block1": b1}
        print(f"  {lbl:34s} | diff={b3['diff']:+5.2f} | b3 CI={b3['ci95']} tail={b3['tail_hits']}/10000 p+1={b3['p_boot_plus1']}", flush=True)
    existing["boot_10k_min12"] = boot_10k

    # 2. b5_13f_complete
    print("\n=== 2. COMPLETE 13F BREADTH-FILTERED ===", flush=True)
    h13f_mat = sparse.load_npz(PUB_DIR / "sec_13f_holdings_matrix.npz")
    h13f_ciks = json.loads((PUB_DIR / "sec_13f_ciks.json").read_text())["ciks"]
    h13f_map = {c: i for i, c in enumerate(h13f_ciks)}
    h13f_mat = h13f_mat[[h13f_map[c] for c in ciks]].tocsr()
    row_nnz = np.diff(h13f_mat.indptr)
    col_nnz = np.diff(h13f_mat.tocsc().indptr)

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

    def precompute_gt(hmat, q_arr):
        gt_all = (hmat[q_arr] @ hmat.T).toarray()
        cache = {}
        for pos, qi in enumerate(q_arr):
            gt = gt_all[pos].copy()
            gt[int(qi)] = -1.0
            gt[groups == groups[int(qi)]] = -1.0
            ideal = np.sort(np.maximum(gt[cand_active], 0.0))[::-1][:10]
            idcg = float((ideal * disc10[: len(ideal)]).sum())
            cache[int(qi)] = (gt, idcg)
        return cache

    def score_13f(smat, smin, gt_cache, q_arr):
        ms = -1e8 if smin is None else smin
        nb = eval15.get_topk_neighbors(smat, q_arr, active_mask, groups, k=10, min_score=ms)
        res = {}
        for qi in q_arr:
            peers = nb.get(int(qi), [])
            if len(peers) < 3:
                continue
            gt, idcg = gt_cache[int(qi)]
            if idcg > 1e-8:
                ps = np.maximum(gt[peers], 0.0)
                res[int(qi)] = float((ps * disc10[: len(ps)]).sum()) / idcg
        return res

    gt_full = precompute_gt(h13f_mat, q_13f_hp)
    s_full = {m: score_13f(sims[m][0], sims[m][1], gt_full, q_13f_hp) for m in sims}
    common_13f = sorted(
        set(s_full["SIC-4 (exact)"]) & set(s_full["SIC-4 + Size"]) & set(s_full["HP TNIC-3"]) & set(s_full["HP ETNIC-3"]) & set(s_full["A5 Nemo3 (1024d)"])
    )
    q_c13f = np.array(common_13f, dtype=np.int32)
    gt_500 = precompute_gt(h500, q_c13f)
    gt_250 = precompute_gt(h250, q_c13f)
    s_500 = {m: score_13f(sims[m][0], sims[m][1], gt_500, q_c13f) for m in sims}
    s_250 = {m: score_13f(sims[m][0], sims[m][1], gt_250, q_c13f) for m in sims}

    b5_clean = {
        "matrix_stats": {"nonempty_rows": int((row_nnz > 0).sum()), "rows_ge15": int((row_nnz >= 15).sum()), "total_cols": len(col_nnz)},
        "models": {},
        "paired_250": {},
    }
    for m in sims:
        vf = [s_full[m][i] for i in common_13f if i in s_full[m]]
        v5 = [s_500[m][i] for i in common_13f if i in s_500[m]]
        v2 = [s_250[m][i] for i in common_13f if i in s_250[m]]
        b5_clean["models"][m] = {
            "n_full": len(vf), "full": round(100.0 * float(np.mean(vf)), 2),
            "n_500": len(v5), "le500": round(100.0 * float(np.mean(v5)), 2),
            "n_250": len(v2), "le250": round(100.0 * float(np.mean(v2)), 2),
        }
        print(f"  [13F] {m:20s}: full({len(vf)})={b5_clean['models'][m]['full']:5.2f} | <=500({len(v5)})={b5_clean['models'][m]['le500']:5.2f} | <=250({len(v2)})={b5_clean['models'][m]['le250']:5.2f}", flush=True)

    for base_m in ["HP ETNIC-3", "HP TNIC-3", "A0 Nemo3 (1024d)", "SIC-4 + Size", "Size-Matched", "A3 Qwen3 (1024d)"]:
        sh = sorted(set(s_250["A5 Nemo3 (1024d)"]) & set(s_250[base_m]))
        a = np.array([s_250["A5 Nemo3 (1024d)"][i] for i in sh])
        b = np.array([s_250[base_m][i] for i in sh])
        b5_clean["paired_250"][f"A5(1024) vs {base_m}"] = rec27.paired_boot_mean_diff(a, b, n_boot=10000)
        print(f"  [13F <=250] A5 vs {base_m:18s}: n={len(sh)} a={b5_clean['paired_250'][f'A5(1024) vs {base_m}']['a']} b={b5_clean['paired_250'][f'A5(1024) vs {base_m}']['b']} diff={b5_clean['paired_250'][f'A5(1024) vs {base_m}']['diff']:+.2f} CI={b5_clean['paired_250'][f'A5(1024) vs {base_m}']['ci95']} t={b5_clean['paired_250'][f'A5(1024) vs {base_m}']['t_stat']} p={b5_clean['paired_250'][f'A5(1024) vs {base_m}']['p_t']:.2e}", flush=True)
    existing["b5_13f_complete"] = b5_clean

    # 3. All-model B4 M&A strict test (N=120 all and N=106 HP-covered)
    print("\n=== 3. ALL-MODEL M&A FAIRNESS TEST (N=120 & N=106 HP) ===", flush=True)
    ma_df = pd.read_parquet(PUB_DIR / "defm14a_fairness_opinion_edges.parquet")
    ma_in = ma_df[ma_df["in_10k_both"]]
    ma_peers: dict[int, set[int]] = defaultdict(set)
    for sc, tc in zip(ma_in["source_cik"], ma_in["target_cik"]):
        sc_s, tc_s = str(sc), str(tc)
        if sc_s in cik_to_idx and tc_s in cik_to_idx and sc_s != tc_s:
            ma_peers[cik_to_idx[sc_s]].add(cik_to_idx[tc_s])
    test_ma_all = sorted([int(i) for i in test_idx if len(ma_peers.get(int(i), set())) > 0])
    test_ma_hp = sorted([int(i) for i in test_ma_all if int(i) in hp_both_cov])
    print(f"  test_ma_all={len(test_ma_all)}, test_ma_hp={len(test_ma_hp)}", flush=True)

    b4_all_models = {"n_test_all": len(test_ma_all), "n_test_hp": len(test_ma_hp), "models": {}}
    all_cand = np.ones(n, dtype=bool)
    for m, (smat, smin) in sims.items():
        ms = -1e8 if smin is None else smin
        nb_ma = eval15.get_topk_neighbors(smat, np.array(test_ma_all, dtype=np.int32), all_cand, groups, k=10, min_score=ms)
        sc_all, sc_hp = [], []
        for qi in test_ma_all:
            rel = {pi for pi in ma_peers[qi] if groups[pi] != groups[qi]}
            if not rel:
                rel = ma_peers[qi]
            top10 = nb_ma.get(qi, [])
            h10 = np.array([1.0 if int(p) in rel else 0.0 for p in top10], dtype=np.float64)
            idcg = float(disc10[: min(10, len(rel))].sum())
            val = float((h10 * disc10[: len(h10)]).sum()) / idcg if idcg > 0 else 0.0
            sc_all.append(val)
            if qi in hp_both_cov:
                sc_hp.append(val)
        b4_all_models["models"][m] = {
            "ndcg10_test_all_120": round(100.0 * float(np.mean(sc_all)), 2),
            "ndcg10_test_hp_106": round(100.0 * float(np.mean(sc_hp)), 2),
        }
        print(f"  [M&A] {m:20s}: test_120={b4_all_models['models'][m]['ndcg10_test_all_120']:5.2f} | test_hp_106={b4_all_models['models'][m]['ndcg10_test_hp_106']:5.2f}", flush=True)
    existing["b4_ma_test_hp_106"] = b4_all_models

    # 4. Check TaxOnly-Q vs Base-Q cross-SIC DEF14A (corporate_group masking vs no masking)
    print("\n=== 4. RECONCILE TAXONLY-Q VS BASE-Q CROSS-SIC DEF14A ===", flush=True)
    def14a = pd.read_parquet(BENCH_DIR / "eval_def14a_edges.parquet")
    def14a_in = def14a[def14a["in_10k_both"]]
    xsic_peers: dict[int, set[int]] = defaultdict(set)
    for sc, tc in zip(def14a_in["source_cik"], def14a_in["target_cik"]):
        if sc in cik_to_idx and tc in cik_to_idx:
            si, ti = cik_to_idx[sc], cik_to_idx[tc]
            if sic4[si] != sic4[ti]:
                xsic_peers[si].add(ti)
    q_xsic = sorted([int(i) for i in test_idx if len(xsic_peers.get(int(i), set())) > 0])
    for mask_grp in [False, True]:
        vals = {}
        for m in ["A0 Qwen3 (1024d)", "A1 TaxOnly (1024d)"]:
            smat = sims[m][0]
            arr = []
            for qi in q_xsic:
                sc = smat[qi].copy()
                sc[qi] = -1e9
                if mask_grp:
                    sc[groups == groups[qi]] = -1e9
                top10 = np.argsort(-sc)[:10]
                rel = xsic_peers[qi]
                h10 = np.array([1.0 if int(p) in rel else 0.0 for p in top10], dtype=np.float64)
                arr.append(float((h10 * disc10).sum()) / float(disc10[: min(10, len(rel))].sum()))
            vals[m] = np.array(arr)
        pb = rec27.paired_boot_mean_diff(vals["A1 TaxOnly (1024d)"], vals["A0 Qwen3 (1024d)"], n_boot=10000)
        print(f"  mask_grp={str(mask_grp):5s} | n={len(q_xsic)} | TaxOnly={pb['a']} vs BaseQ={pb['b']} | diff={pb['diff']:+.2f} CI={pb['ci95']} p+1={pb['p_boot_plus1']}", flush=True)

    REC_PATH.write_text(json.dumps(existing, indent=2))
    print(f"\nConsolidated audit trail saved -> {REC_PATH} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
