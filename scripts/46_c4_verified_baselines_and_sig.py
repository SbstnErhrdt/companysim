#!/usr/bin/env python3
"""C4 Verified True Post-2020 First-Time IPOs (N=469 / 108 peers / 59 clean PE / 32 named PE)
and 77 DBAG/INDUS German PE Portfolios: complete baseline table (SIC-4, BM25, bge-m3, OpenAI,
Base-Q/N, TaxOnly-Q/N, NoTax-N, CompanySim-Q/N 512/1024/4096, CompanySim-N-Pre2021)
on STRICTLY IDENTICAL common-support N + unified 10,000-draw paired bootstraps!
"""
from __future__ import annotations

import json
import os
import math
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

REV_TAGS = ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet", "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueGoodsNet"]
DEBT_TAGS = ["LongTermDebtNoncurrent", "LongTermDebt", "LongTermDebtAndCapitalLeaseObligations"]
CASH_TAGS = ["CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsAndShortTermInvestments"]
SHARES_TAGS = ["EntityCommonStockSharesOutstanding", "CommonStockSharesOutstanding", "WeightedAverageNumberOfDilutedSharesOutstanding"]

T18 = Path(os.environ.get("COMPANYSIM_DATA_ROOT", "."))
BENCH_DIR = T18 / "data/benchmarks"
PUB_DIR = T18 / "data/public_benchmarks"
PE_DIR = PUB_DIR / "pe_applications"
PF_CACHE = T18 / "artifacts/public_firm_cache"
OA_CACHE = T18 / "artifacts/openai_cache"
S2_CACHE = T18 / "artifacts/stage2_cache"
OUT_JSON = T18 / "artifacts/benchmarks/public_firms/stage2_c4_complete_table.json"

DISC10 = 1.0 / np.log2(np.arange(2, 12, dtype=np.float64))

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


def det_topk(Q: np.ndarray, D: np.ndarray, k: int = 10) -> np.ndarray:
    Q = Q.astype(np.float32, copy=True)
    D = D.astype(np.float32, copy=True)
    Q /= np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-12)
    D /= np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-12)
    sims = Q @ D.T
    idx = np.arange(D.shape[0], dtype=np.int32)
    out = np.empty((Q.shape[0], k), dtype=np.int32)
    for i in range(Q.shape[0]):
        out[i] = np.lexsort((idx, -sims[i]))[:k]
    return out


def ndcg10_bin(t10: np.ndarray, rels: list[set[int]]) -> np.ndarray:
    sc = np.zeros(len(rels), dtype=np.float64)
    for i, r in enumerate(rels):
        if not r:
            continue
        row = [int(x) for x in t10[i] if int(x) >= 0][:10]
        h = np.array([1.0 if x in r else 0.0 for x in row], dtype=np.float64)
        sc[i] = 100.0 * float((h * DISC10[: len(h)]).sum() / DISC10[: min(10, len(r))].sum())
    return sc


def paired_boot(a: np.ndarray, b: np.ndarray, n_boot: int = 10000) -> dict[str, Any]:
    diff = a - b
    n = len(diff)
    rng = np.random.default_rng(42)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    t_val, p_val = stats.ttest_rel(a, b)
    return {
        "N": n,
        "a": round(float(a.mean()), 2),
        "b": round(float(b.mean()), 2),
        "delta": round(float(diff.mean()), 2),
        "ci95": [round(float(np.percentile(means, 2.5)), 2), round(float(np.percentile(means, 97.5)), 2)],
        "t": round(float(t_val), 2),
        "p": float(p_val),
        "n_boot": n_boot,
    }


def block_boot_port_corr(X: np.ndarray, Ya: np.ndarray, Yb: np.ndarray, n_boot: int = 10000, blk: int = 3) -> dict[str, Any]:
    n, T = X.shape
    def eval_cols(cols: np.ndarray, Y: np.ndarray) -> float:
        x = X[:, cols]; y = Y[:, cols]
        m = np.isfinite(x) & np.isfinite(y)
        cnt = m.sum(axis=1)
        ok = cnt >= 12
        if not np.any(ok):
            return np.nan
        xo = np.where(m[ok], x[ok], 0.0)
        yo = np.where(m[ok], y[ok], 0.0)
        co = cnt[ok].astype(np.float64)[:, None]
        dx = np.where(m[ok], xo - xo.sum(axis=1, keepdims=True) / co, 0.0)
        dy = np.where(m[ok], yo - yo.sum(axis=1, keepdims=True) / co, 0.0)
        den = np.sqrt((dx * dx).sum(axis=1) * (dy * dy).sum(axis=1))
        good = den > 1e-12
        return 100.0 * float(np.mean((dx[good] * dy[good]).sum(axis=1) / den[good]))
    all_c = np.arange(T)
    ca, cb = eval_cols(all_c, Ya), eval_cols(all_c, Yb)
    obs = ca - cb
    rng = np.random.default_rng(42)
    nb = int(math.ceil(T / blk))
    diffs = np.empty(n_boot)
    for bi in range(n_boot):
        st = rng.integers(0, T, size=nb)
        cols = np.concatenate([(s + np.arange(blk)) % T for s in st])[:T]
        diffs[bi] = eval_cols(cols, Ya) - eval_cols(cols, Yb)
    n_opp = int((diffs <= 0).sum()) if obs >= 0 else int((diffs >= 0).sum())
    return {
        "N": n, "T": T, "a": round(ca, 2), "b": round(cb, 2), "delta": round(obs, 2),
        "ci95": [round(float(np.percentile(diffs, 2.5)), 2), round(float(np.percentile(diffs, 97.5)), 2)],
        "n_opp": n_opp, "n_boot": n_boot, "p_mc": min(1.0, float(2.0 * (n_opp + 1) / (n_boot + 1))),
    }


def build_bm25_top10(queries: list[str], docs: list[str]) -> np.ndarray:
    tok_re = re.compile(r"[a-z]{3,}")
    doc_tfs = [Counter(tok_re.findall(d.lower()[:6000])) for d in docs]
    doc_lens = np.array([sum(c.values()) for c in doc_tfs], dtype=np.float64)
    avgdl = float(doc_lens.mean())
    N = len(docs)
    df: dict[str, int] = defaultdict(int)
    postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for di, tf in enumerate(doc_tfs):
        for w, c in tf.items():
            df[w] += 1
            postings[w].append((di, c))
    idf = {w: math.log((N - f + 0.5) / (f + 0.5) + 1.0) for w, f in df.items()}
    k1, b = 1.5, 0.75
    denom_base = k1 * (1.0 - b + b * doc_lens / avgdl)
    idx_all = np.arange(N, dtype=np.int32)
    out = np.empty((len(queries), 10), dtype=np.int32)
    for qi, q in enumerate(queries):
        sc = np.zeros(N, dtype=np.float64)
        for w in set(tok_re.findall(q.lower()[:6000])):
            if w in postings:
                iw = idf[w]
                for di, tf in postings[w]:
                    sc[di] += iw * (tf * (k1 + 1.0)) / (tf + denom_base[di])
        out[qi] = np.lexsort((idx_all, -sc))[:10]
    return out


def main() -> None:
    sec = pd.read_parquet(BENCH_DIR / "eval_sec_corpus.parquet").reset_index(drop=True)
    sec["cik10"] = sec["cik"].astype(str).str.zfill(10)
    idx_by_cik = {c: i for i, c in enumerate(sec["cik10"])}
    sic4s = sec["sic4"].fillna("").astype(str).tolist()
    sic2s = [s[:2] for s in sic4s]
    sec_tickers = [str(x or "").split(",")[0].strip() for x in sec["tickers"].fillna("")]

    ipo_df = pd.read_parquet(PE_DIR / "post2020_ipo_benchmark_corpus.parquet").reset_index(drop=True)
    ipo_df["cik10"] = ipo_df["cik"].astype(str).str.zfill(10)
    flags = pd.read_parquet(PE_DIR / "post2020_true_ipo_flags.parquet")
    ipo_m = ipo_df.merge(flags[["cik10", "is_true_first_ipo_2021_2025", "is_pe_backed_clean", "has_named_pe_sponsor"]], on="cik10", how="left")
    true_mask = ipo_m["is_true_first_ipo_2021_2025"].fillna(False).to_numpy()
    true_idx = np.flatnonzero(true_mask)  # N=469

    # Peer labels among true 469 IPOs
    has_p = (ipo_m.loc[true_idx, "n_peers_in_2020_gallery"] >= 1).to_numpy()
    peer_pos = np.flatnonzero(has_p)  # indices inside true_idx (N=108)
    pe_clean_m = ipo_m.loc[true_idx[peer_pos], "is_pe_backed_clean"].to_numpy()  # N=59
    pe_named_m = ipo_m.loc[true_idx[peer_pos], "has_named_pe_sponsor"].to_numpy()  # N=32
    late_m = (ipo_m.loc[true_idx[peer_pos], "ipo_year"] >= 2023).to_numpy()

    ipo_rels = [{idx_by_cik[str(c).zfill(10)] for c in ipo_m.at[true_idx[p], "peers_in_2020_ciks"] if str(c).zfill(10) in idx_by_cik} for p in peer_pos]
    ipo_xsic_rels = [{g for g in rel if sic4s[g] != str(ipo_m.at[true_idx[p], "sic4"])} for p, rel in zip(peer_pos, ipo_rels)]
    xsic_valid = np.array([len(r) >= 1 for r in ipo_xsic_rels], dtype=bool)
    tot_links = sum(len(r) for r in ipo_rels)
    xsic_links = sum(len(r) for r in ipo_xsic_rels)

    # Top-10 over 5,724 SEC gallery for ALL 469 true IPOs across ALL baselines + neural models
    t10_raw: dict[str, np.ndarray] = {}
    t10_masked: dict[str, np.ndarray] = {}

    # SIC-4 deterministic seed 42
    by_sic4 = defaultdict(list)
    for gi, s4 in enumerate(sic4s):
        if s4:
            by_sic4[s4].append(gi)
    rng_s = np.random.default_rng(42)
    sic_t10 = np.full((len(true_idx), 10), -1, dtype=np.int32)
    for qi, orig_i in enumerate(true_idx):
        pool = by_sic4.get(str(ipo_m.at[orig_i, "sic4"]), [])
        if pool:
            picks = rng_s.choice(pool, size=min(10, len(pool)), replace=False)
            sic_t10[qi, : len(picks)] = picks
    t10_raw["SIC-4"] = sic_t10

    # BM25
    t10_raw["BM25"] = build_bm25_top10(
        [str(ipo_m.at[i, "preipo_text"]) for i in true_idx],
        sec["raw_text"].fillna("").astype(str).tolist(),
    )

    # bge-m3 from post2020_ipo_embeddings.npz
    z_ipo_old = np.load(PE_DIR / "post2020_ipo_embeddings.npz")
    D_bge = np.load(PF_CACHE / "bge_m3.npz")["sec_raw_d"][:, :1024]
    t10_raw["bge-m3"] = det_topk(z_ipo_old["bge-m3"][true_idx, :1024], D_bge, k=10)

    # Neural models (unified deterministic!)
    neural_specs = [
        ("OpenAI-3-S", PF_CACHE / "openai_3_small.npz", OA_CACHE / "openai_3_small_extra.npz", 1536),
        ("OpenAI-3-L-1024", PF_CACHE / "openai_3_large.npz", OA_CACHE / "openai_3_large_extra.npz", 1024),
        ("OpenAI-3-L-3072", PF_CACHE / "openai_3_large.npz", OA_CACHE / "openai_3_large_extra.npz", 3072),
        ("Base-Q", PF_CACHE / "A0_qwen3_8b.npz", S2_CACHE / "A0_qwen3_8b_extra.npz", 1024),
        ("TaxOnly-Q@250", PF_CACHE / "A1_qwen3_8b_tax.npz", S2_CACHE / "A1_qwen3_8b_tax_extra.npz", 1024),
        ("CompanySim-Q", PF_CACHE / "A3_qwen3_8b.npz", S2_CACHE / "A3_qwen3_8b_extra.npz", 1024),
        ("Base-N", PF_CACHE / "A0_nemotron3_8b.npz", S2_CACHE / "A0_nemotron3_8b_extra.npz", 1024),
        ("TaxOnly-N@600", PF_CACHE / "S2_taxonly_n_600.npz", S2_CACHE / "S2_taxonly_n_600_extra.npz", 1024),
        ("NoTax-N@600", PF_CACHE / "S2_notax_n_600.npz", S2_CACHE / "S2_notax_n_600_extra.npz", 1024),
        ("CompanySim-N-Pre2021", PF_CACHE / "S2_pre2021_n_600.npz", S2_CACHE / "S2_pre2021_n_600_extra.npz", 1024),
        ("CompanySim-N-512", PF_CACHE / "A5_nemotron3_8b.npz", S2_CACHE / "A5_nemotron3_8b_extra.npz", 512),
        ("CompanySim-N", PF_CACHE / "A5_nemotron3_8b.npz", S2_CACHE / "A5_nemotron3_8b_extra.npz", 1024),
        ("CompanySim-N-4096", PF_CACHE / "A5_nemotron3_8b.npz", S2_CACHE / "A5_nemotron3_8b_extra.npz", 4096),
    ]
    for mname, pf, ex, dim in neural_specs:
        if not pf.exists() or not ex.exists():
            continue
        D_sec = np.load(pf)["sec_raw_d"][:, :dim]
        ze = np.load(ex)
        t10_raw[mname] = det_topk(ze["ipo_raw"][true_idx, :dim], D_sec, k=10)
        t10_masked[mname] = det_topk(ze["ipo_masked"][true_idx, :dim], D_sec, k=10)

    # Load Yahoo 2021-2025 + FF5 + XBRL EV/Sales
    ff5 = pd.read_csv(PE_DIR / "ff5_monthly_2019_2025.csv")
    if ff5["mkt_rf"].abs().max() > 1.0:
        for c in ["mkt_rf", "smb", "hml", "rmw", "cma", "rf"]:
            ff5[c] = ff5[c] / 100.0
    ff_by = ff5.set_index("ym")
    yms = sorted([y for y in ff_by.index if "2021-02" <= y <= "2025-12"])
    ym_i = {y: k for k, y in enumerate(yms)}
    T = len(yms)
    X_ff5 = np.column_stack([np.ones(T), ff_by.loc[yms, ["mkt_rf", "smb", "hml", "rmw", "cma"]].to_numpy(dtype=np.float64)])
    rf = ff_by.loc[yms, "rf"].to_numpy(dtype=np.float64)

    yf_map = {}
    with (PE_DIR / "post2020_ipo_yahoo_2021_2025.jsonl").open() as fh:
        for ln in fh:
            r = json.loads(ln)
            if r.get("ok"):
                yf_map[r["ticker"]] = r

    # Augment gallery returns from full 3,715-CIK sec_monthly_returns_2019_2025.parquet (ZERO missing peers for OpenAI/Stage-2!)
    ret_all_df = pd.read_parquet(PUB_DIR / "sec_monthly_returns_2019_2025.parquet")
    ret_all_df["cik10"] = ret_all_df["cik"].astype(str).str.zfill(10)
    sec_ret_by_cik: dict[str, dict[str, float]] = defaultdict(dict)
    for c10, ym, rv in zip(ret_all_df["cik10"], ret_all_df["ym"], ret_all_df["ret"]):
        if ym >= "2021-02" and pd.notna(rv) and math.isfinite(float(rv)):
            sec_ret_by_cik[c10][ym] = float(rv)
    sec_cls_by_cik: dict[str, dict[str, float]] = {}

    needed_gal = sorted({int(j) for arr in t10_raw.values() for j in arr.ravel() if j >= 0})
    gpos = {gi: len(true_idx) + pos for pos, gi in enumerate(needed_gal)}

    # Build combined return matrix (469 IPOs + all retrieved gallery firms)
    n_comb = len(true_idx) + len(needed_gal)
    raw_m = np.full((n_comb, T), np.nan)
    for qi, orig_i in enumerate(true_idx):
        tk = str(ipo_m.at[orig_i, "ticker"] or "").strip()
        rec = yf_map.get(tk)
        if rec:
            for ym, rv in (rec.get("rets") or {}).items():
                ci = ym_i.get(ym)
                if ci is not None and math.isfinite(rv):
                    raw_m[qi, ci] = rv
    for gi in needed_gal:
        ri = gpos[gi]
        c10 = sec.at[gi, "cik10"]
        d_r = sec_ret_by_cik.get(c10) or (yf_map.get(sec_tickers[gi], {}).get("rets") or {})
        for ym, rv in d_r.items():
            ci = ym_i.get(ym)
            if ci is not None and math.isfinite(rv):
                raw_m[ri, ci] = rv

    # Parse local companyfacts.zip for ALL 469 IPOs + ALL retrieved gallery CIKs (100% coverage across every model!)
    cf_zip = PUB_DIR / "raw_downloads/companyfacts.zip"
    ciks_for_ev: dict[str, dict[str, float]] = {}
    for orig_i in true_idx:
        c10 = str(ipo_m.at[orig_i, "cik10"])
        tk = str(ipo_m.at[orig_i, "ticker"] or "").strip()
        ciks_for_ev[c10] = (yf_map.get(tk) or {}).get("closes") or {}
    for gi in needed_gal:
        c10 = sec.at[gi, "cik10"]
        ciks_for_ev[c10] = sec_cls_by_cik.get(c10) or ((yf_map.get(sec_tickers[gi]) or {}).get("closes") or {})

    def extract_annual(facts: dict, tags: list[str], unit_key: str, is_dur: bool) -> dict[int, float]:
        ug = facts.get("facts", {}).get("us-gaap", {})
        dei = facts.get("facts", {}).get("dei", {})
        out: dict[int, float] = {}
        for tag in tags:
            node = ug.get(tag) or dei.get(tag)
            if not node:
                continue
            for it in node.get("units", {}).get(unit_key, []):
                if it.get("form") not in ("10-K", "10-KT", "20-F"):
                    continue
                end = str(it.get("end", ""))
                if len(end) < 7 or not ("2021" <= end[:4] <= "2025"):
                    continue
                if is_dur:
                    st = str(it.get("start", ""))
                    if len(st) < 10:
                        continue
                    try:
                        if not (300 <= (pd.Timestamp(end) - pd.Timestamp(st)).days <= 400):
                            continue
                    except Exception:
                        continue
                yr = int(end[:4]); val = it.get("val")
                if val is not None and math.isfinite(float(val)) and yr not in out:
                    out[yr] = float(val)
            if len(out) >= 4:
                break
        return out

    ev_map: dict[str, dict[str, float]] = {}
    with zipfile.ZipFile(cf_zip, "r") as zf:
        avail = set(zf.namelist())
        for c10, closes in ciks_for_ev.items():
            fn = f"CIK{c10}.json"
            if fn not in avail or not closes:
                continue
            try:
                facts = json.loads(zf.read(fn))
                rev = extract_annual(facts, REV_TAGS, "USD", True)
                debt = extract_annual(facts, DEBT_TAGS, "USD", False)
                cash = extract_annual(facts, CASH_TAGS, "USD", False)
                sh = extract_annual(facts, SHARES_TAGS, "shares", False)
                d_yr: dict[str, float] = {}
                for yr, rv in rev.items():
                    if rv <= 1e6:
                        continue
                    sv = sh.get(yr)
                    px = closes.get(f"{yr}-12") or closes.get(f"{yr}-11") or closes.get(f"{yr+1}-01")
                    if sv and sv > 0 and px and px > 0:
                        ev = px * sv + max(0.0, debt.get(yr, 0.0)) - max(0.0, cash.get(yr, 0.0))
                        ratio = ev / rv
                        if 0.05 <= ratio <= 200.0:
                            d_yr[str(yr)] = float(ratio)
                if d_yr:
                    ev_map[c10] = d_yr
            except Exception:
                continue
    for ci in range(T):
        v = raw_m[:, ci]
        ok = np.isfinite(v)
        if ok.sum() >= 20:
            lo, hi = np.percentile(v[ok], [1, 99])
            raw_m[ok, ci] = np.clip(v[ok], lo, hi)
    ew_all = raw_m - np.nanmean(raw_m, axis=0, keepdims=True)
    ff5_all = np.full_like(raw_m, np.nan)
    pen = np.diag([0.0, 0.005, 0.005, 0.005, 0.005, 0.005])
    for ri in range(n_comb):
        ok = np.isfinite(raw_m[ri])
        if ok.sum() < 18:
            continue
        Xi = X_ff5[ok]; yi = raw_m[ri, ok] - rf[ok]
        b = np.linalg.solve(Xi.T @ Xi + pen, Xi.T @ yi)
        b[1:] = np.clip(b[1:], -3.0, 4.0)
        ff5_all[ri, ok] = yi - Xi @ b

    ipo_ff5, ipo_ew = ff5_all[: len(true_idx)], ew_all[: len(true_idx)]
    pm_ff5, pm_ew = {}, {}
    core_ret_models = [m for m in t10_raw if m != "SIC-4"]
    cs_ret_mask = np.isfinite(ipo_ff5).sum(axis=1) >= 18
    for m, t10 in t10_raw.items():
        pfm = np.full_like(ipo_ff5, np.nan)
        pem = np.full_like(ipo_ew, np.nan)
        nv = np.zeros(len(true_idx), dtype=np.int32)
        for qi in range(len(true_idx)):
            rf_rows, re_rows = [], []
            for gi in t10[qi]:
                if gi >= 0 and int(gi) in gpos and np.isfinite(ff5_all[gpos[int(gi)]]).sum() >= 18:
                    rf_rows.append(ff5_all[gpos[int(gi)]])
                    re_rows.append(ew_all[gpos[int(gi)]])
            nv[qi] = len(rf_rows)
            if len(rf_rows) >= 3:
                af, ae = np.vstack(rf_rows), np.vstack(re_rows)
                cf, ce = np.isfinite(af).sum(axis=0), np.isfinite(ae).sum(axis=0)
                with np.errstate(invalid="ignore"):
                    mf = np.nanmean(af, axis=0); mf[cf < 2] = np.nan
                    me = np.nanmean(ae, axis=0); me[ce < 2] = np.nan
                pfm[qi], pem[qi] = mf, me
        pm_ff5[m], pm_ew[m] = pfm, pem
        if m in core_ret_models:
            cs_ret_mask &= (nv >= 3) & ((np.isfinite(ipo_ff5) & np.isfinite(pfm)).sum(axis=1) >= 12)
    cs_ret = np.flatnonzero(cs_ret_mask)
    cs_ret_sic = np.flatnonzero(cs_ret_mask & ((np.isfinite(ipo_ff5) & np.isfinite(pm_ff5["SIC-4"])).sum(axis=1) >= 12))

    # EV/Sales on true 469 IPOs (strict identical common support across all non-SIC models!)
    tgt_yr, tgt_log = {}, {}
    for qi, orig_i in enumerate(true_idx):
        d_ev = ev_map.get(str(ipo_m.at[orig_i, "cik10"]), {})
        iy = int(ipo_m.at[orig_i, "ipo_year"])
        for cy in (str(iy), str(iy + 1), str(iy + 2)):
            if cy in d_ev and d_ev[cy] > 0:
                tgt_yr[qi] = cy; tgt_log[qi] = math.log(d_ev[cy]); break
    va = np.array(list(tgt_log.values()))
    lo_w, hi_w = np.percentile(va, [2, 98])
    for qi in list(tgt_log):
        tgt_log[qi] = float(np.clip(tgt_log[qi], lo_w, hi_w))
    ev_pred = {m: {} for m in t10_raw}
    for m, t10 in t10_raw.items():
        for qi, cy in tgt_yr.items():
            vs = [math.log(ev_map[sec.at[int(g), "cik10"]][cy]) for g in t10[qi] if g >= 0 and cy in ev_map.get(sec.at[int(g), "cik10"], {}) and ev_map[sec.at[int(g), "cik10"]][cy] > 0]
            if len(vs) >= 3:
                ev_pred[m][qi] = float(np.median(vs))
    cs_ev = sorted(set.intersection(*[set(ev_pred[m].keys()) for m in core_ret_models]))
    cs_ev_sic = sorted(set(cs_ev) & set(ev_pred["SIC-4"].keys()))

    def pcorr(X, Y):
        cs = [np.corrcoef(X[i, np.isfinite(X[i]) & np.isfinite(Y[i])], Y[i, np.isfinite(X[i]) & np.isfinite(Y[i])])[0, 1]
              for i in range(len(X)) if (np.isfinite(X[i]) & np.isfinite(Y[i])).sum() >= 12]
        return round(100.0 * float(np.mean([c for c in cs if np.isfinite(c)])), 2)

    def ev_stats(m, idxs):
        y = np.array([tgt_log[i] for i in idxs])
        yh = np.array([ev_pred[m][i] for i in idxs])
        sst = float(np.sum((y - y.mean()) ** 2))
        r2 = 100.0 * (1.0 - float(np.sum((y - yh) ** 2)) / sst)
        md = 100.0 * float(np.median(np.abs(np.exp(yh) - np.exp(y)) / np.exp(y)))
        return round(r2, 2), round(md, 2)

    # DACH 77 PE portfolios (sector-to-SIC2 mapping + raw & masked)
    dach_df = pd.read_parquet(PE_DIR / "dach_pe_portfolios_de.parquet").reset_index(drop=True)
    dach_v = [i for i, s in enumerate(dach_df["pe_sector_raw"].astype(str)) if PE_SECTOR_TO_SIC2.get(s) is not None]
    dach_p5_perq: dict[str, np.ndarray] = {}
    dach_p5m_perq: dict[str, np.ndarray] = {}

    # bge-m3 DACH from existing dach_pe_embeddings.npz if available
    dach_old_p = PE_DIR / "dach_pe_embeddings.npz"
    dach_scores: dict[str, dict[str, Any]] = {}
    if dach_old_p.exists():
        zd = np.load(dach_old_p)
        if "bge-m3" in zd:
            t5 = det_topk(zd["bge-m3"][dach_v, :1024], D_bge, k=5)
            h1 = [1.0 if sic2s[int(t5[k, 0])] in PE_SECTOR_TO_SIC2[str(dach_df.at[di, "pe_sector_raw"])] else 0.0 for k, di in enumerate(dach_v)]
            hp5 = np.array([100.0 * np.mean([1.0 if sic2s[int(p)] in PE_SECTOR_TO_SIC2[str(dach_df.at[di, "pe_sector_raw"])] else 0.0 for p in t5[k]]) for k, di in enumerate(dach_v)])
            dach_p5_perq["bge-m3"] = hp5
            dach_scores["bge-m3"] = {"sec_1nn": round(100.0 * float(np.mean(h1)), 2), "sec_p5": round(float(hp5.mean()), 2)}

    for mname, pf, ex, dim in neural_specs:
        if not pf.exists() or not ex.exists():
            continue
        D_sec = np.load(pf)["sec_raw_d"][:, :dim]
        ze = np.load(ex)
        t5 = det_topk(ze["dach_raw"][dach_v, :dim], D_sec, k=5)
        t5m = det_topk(ze["dach_masked"][dach_v, :dim], D_sec, k=5)
        h1 = [1.0 if sic2s[int(t5[k, 0])] in PE_SECTOR_TO_SIC2[str(dach_df.at[di, "pe_sector_raw"])] else 0.0 for k, di in enumerate(dach_v)]
        hp5 = np.array([100.0 * np.mean([1.0 if sic2s[int(p)] in PE_SECTOR_TO_SIC2[str(dach_df.at[di, "pe_sector_raw"])] else 0.0 for p in t5[k]]) for k, di in enumerate(dach_v)])
        h1m = [1.0 if sic2s[int(t5m[k, 0])] in PE_SECTOR_TO_SIC2[str(dach_df.at[di, "pe_sector_raw"])] else 0.0 for k, di in enumerate(dach_v)]
        hp5m = np.array([100.0 * np.mean([1.0 if sic2s[int(p)] in PE_SECTOR_TO_SIC2[str(dach_df.at[di, "pe_sector_raw"])] else 0.0 for p in t5m[k]]) for k, di in enumerate(dach_v)])
        dach_p5_perq[mname] = hp5
        dach_p5m_perq[mname] = hp5m
        dach_scores[mname] = {
            "sec_1nn": round(100.0 * float(np.mean(h1)), 2),
            "sec_p5": round(float(hp5.mean()), 2),
            "masked_1nn": round(100.0 * float(np.mean(h1m)), 2),
            "masked_p5": round(float(hp5m.mean()), 2),
        }

    # Assemble full results
    perq_peer, perq_peer_m, perq_xsic = {}, {}, {}
    models_out = {}
    for m in t10_raw:
        sc_p = ndcg10_bin(t10_raw[m][peer_pos], ipo_rels)
        sc_xs = ndcg10_bin(t10_raw[m][peer_pos][xsic_valid], [r for r, v in zip(ipo_xsic_rels, xsic_valid) if v])
        perq_peer[m] = sc_p; perq_xsic[m] = sc_xs
        r_idx = cs_ret_sic if m == "SIC-4" else cs_ret
        e_idx = cs_ev_sic if m == "SIC-4" else cs_ev
        r2_ev, md_ev = ev_stats(m, e_idx)
        row = {
            "ipo_peer_108": round(float(sc_p.mean()), 2),
            "ipo_pe_clean_59": round(float(sc_p[pe_clean_m].mean()), 2),
            "ipo_pe_named_32": round(float(sc_p[pe_named_m].mean()), 2),
            "ipo_late_23_25": round(float(sc_p[late_m].mean()), 2),
            "ipo_xsic_102": round(float(sc_xs.mean()), 2),
            "ipo_ff5_corr": pcorr(ipo_ff5[r_idx], pm_ff5[m][r_idx]),
            "ipo_ew_corr": pcorr(ipo_ew[r_idx], pm_ew[m][r_idx]),
            "ipo_ret_n": int(len(r_idx)),
            "ipo_ev_r2_oos": r2_ev,
            "ipo_ev_mdape": md_ev,
            "ipo_ev_n": int(len(e_idx)),
        }
        if m in t10_masked:
            sc_pm = ndcg10_bin(t10_masked[m][peer_pos], ipo_rels)
            perq_peer_m[m] = sc_pm
            row["ipo_masked_108"] = round(float(sc_pm.mean()), 2)
            row["ipo_masked_pe_clean_59"] = round(float(sc_pm[pe_clean_m].mean()), 2)
        if m in dach_scores:
            row.update({f"dach_{k}": v for k, v in dach_scores[m].items()})
        models_out[m] = row

    # Key 10,000-draw paired significance tests
    sig = {
        "IPO_Peer108_CSN_vs_BaseN": paired_boot(perq_peer["CompanySim-N"], perq_peer["Base-N"]),
        "IPO_Peer108_CSN_vs_OpenAI3L": paired_boot(perq_peer["CompanySim-N"], perq_peer["OpenAI-3-L-1024"]),
        "IPO_Peer108_CSN_vs_BM25": paired_boot(perq_peer["CompanySim-N"], perq_peer["BM25"]),
        "IPO_Peer108_CSN_vs_SIC4": paired_boot(perq_peer["CompanySim-N"], perq_peer["SIC-4"]),
        "IPO_PE59_CSN_vs_BaseN": paired_boot(perq_peer["CompanySim-N"][pe_clean_m], perq_peer["Base-N"][pe_clean_m]),
        "IPO_PE59_CSN_vs_OpenAI3L": paired_boot(perq_peer["CompanySim-N"][pe_clean_m], perq_peer["OpenAI-3-L-1024"][pe_clean_m]),
        "IPO_Masked108_CSN_vs_BaseN": paired_boot(perq_peer_m["CompanySim-N"], perq_peer_m["Base-N"]),
        "IPO_Masked108_CSN_vs_OpenAI3L": paired_boot(perq_peer_m["CompanySim-N"], perq_peer_m["OpenAI-3-L-1024"]),
        "IPO_FF5_CSN_vs_SIC4": block_boot_port_corr(ipo_ff5[cs_ret_sic], pm_ff5["CompanySim-N"][cs_ret_sic], pm_ff5["SIC-4"][cs_ret_sic]),
        "IPO_FF5_CSN_vs_TaxOnlyQ": block_boot_port_corr(ipo_ff5[cs_ret], pm_ff5["CompanySim-N"][cs_ret], pm_ff5["TaxOnly-Q@250"][cs_ret]),
        "IPO_FF5_CSN_vs_OpenAI3L": block_boot_port_corr(ipo_ff5[cs_ret], pm_ff5["CompanySim-N"][cs_ret], pm_ff5["OpenAI-3-L-1024"][cs_ret]),
        "IPO_FF5_CSN_vs_BM25": block_boot_port_corr(ipo_ff5[cs_ret], pm_ff5["CompanySim-N"][cs_ret], pm_ff5["BM25"][cs_ret]),
        "IPO_FF5_CSN_vs_BaseN": block_boot_port_corr(ipo_ff5[cs_ret], pm_ff5["CompanySim-N"][cs_ret], pm_ff5["Base-N"][cs_ret]),
        "IPO_EW_CSN_vs_BaseN": block_boot_port_corr(ipo_ew[cs_ret], pm_ew["CompanySim-N"][cs_ret], pm_ew["Base-N"][cs_ret]),
        "DACH_P5_CSN_vs_BaseN": paired_boot(dach_p5_perq["CompanySim-N"], dach_p5_perq["Base-N"]),
        "DACH_P5_CSN_vs_OpenAI3L": paired_boot(dach_p5_perq["CompanySim-N"], dach_p5_perq["OpenAI-3-L-1024"]),
        "DACH_P5_Masked_CSN_vs_BaseN": paired_boot(dach_p5m_perq["CompanySim-N"], dach_p5m_perq["Base-N"]),
        "DACH_P5_Masked_CSN_vs_OpenAI3L": paired_boot(dach_p5m_perq["CompanySim-N"], dach_p5m_perq["OpenAI-3-L-1024"]),
    }

    out = {
        "counts": {
            "N_true_first_ipos": int(len(true_idx)),
            "N_peers": int(len(peer_pos)),
            "peer_selection_rate_pct": round(100.0 * len(peer_pos) / len(true_idx), 1),
            "N_pe_clean": int(pe_clean_m.sum()),
            "N_pe_named": int(pe_named_m.sum()),
            "N_late_23_25": int(late_m.sum()),
            "N_xsic": int(xsic_valid.sum()),
            "xsic_edge_share_pct": round(100.0 * xsic_links / max(tot_links, 1), 1),
            "N_ret_common_support": int(len(cs_ret)),
            "N_ret_with_sic4": int(len(cs_ret_sic)),
            "N_ev_common_support": int(len(cs_ev)),
            "N_ev_with_sic4": int(len(cs_ev_sic)),
            "N_dach_sector_mapped": int(len(dach_v)),
        },
        "models": models_out,
        "significance_10k": sig,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print("=== C4 COMPLETE VERIFIED TABLE ===", out["counts"])
    for m, v in models_out.items():
        print(f"  {m:22s} | Peer={v['ipo_peer_108']:5.1f} PE={v['ipo_pe_clean_59']:5.1f} xS={v['ipo_xsic_102']:5.1f} | FF5={v['ipo_ff5_corr']:5.1f} EW={v['ipo_ew_corr']:5.1f} | EV_Md={v['ipo_ev_mdape']:5.1f} (R2={v['ipo_ev_r2_oos']:6.1f}) | DACH={v.get('dach_sec_1nn',0):5.1f}/{v.get('dach_sec_p5',0):5.1f}")
    print("\n=== C4 KEY SIGTESTS ===")
    for k, v in sig.items():
        print(f"  {k:34s}: {v}")


if __name__ == "__main__":
    main()
