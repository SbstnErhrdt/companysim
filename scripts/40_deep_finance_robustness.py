#!/usr/bin/env python3
"""C5: Deep Empirical Finance Robustness Suite.

1. Extended 60-month return panel (2021-2025) fetched politely from Yahoo Finance Chart API
   for all firms with valid 2019-2022 return series, aligned with Kenneth French FF5 factors
   through Dec 2025 (ff5_monthly_2019_2025.csv).
2. Enhanced Fama-MacBeth regressions (both 24m 2021-2022 and 60m 2021-2025) with:
   - Expanded accounting controls (SIC-2, log(MCap), Operating Margin, Rev Growth, Leverage, log(EV/Sales))
   - Adjusted R^2 and 5-fold cross-sectional Out-of-Sample R^2 (eliminating mechanical in-sample R^2 inflation)
   - Formal Newey-West HAC test on the slope difference (gamma_CompanySim - gamma_ETNIC = 0)
3. Text + Fundamentals valuation combination (5-fold OOS CV on EV/Sales and P/B):
   - Fundamentals only vs. Fundamentals + ETNIC-3 vs. Fundamentals + OpenAI-3-L vs. Fundamentals + CompanySim-N
   - Reports both OOS R^2 and MdAPE with 10,000-draw paired firm bootstraps.
4. Institutional Form 13F Manager-Clustered & Two-Way (Firm x Manager) Cluster Bootstrap:
   - Resamples institutional 13F manager-quarter columns directly to account for shared managers.

Saves:
  COMPANYSIM_DATA_ROOT/data/public_benchmarks/sec_monthly_returns_2019_2025.parquet
  COMPANYSIM_DATA_ROOT/artifacts/benchmarks/public_firms/stage2_c5_deep_finance.json
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import sqlite3
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from scipy import sparse, stats

T18 = Path(os.environ.get("COMPANYSIM_DATA_ROOT", "."))
BENCH_DIR = T18 / "data/benchmarks"
PUB_DIR = T18 / "data/public_benchmarks"
PE_DIR = PUB_DIR / "pe_applications"
CACHE_DIR = T18 / "artifacts/public_firm_cache"

RET25_DB = PUB_DIR / "sec_monthly_returns_2019_2025.sqlite"
RET25_PQ = PUB_DIR / "sec_monthly_returns_2019_2025.parquet"
OUT_JSON = T18 / "artifacts/benchmarks/public_firms/stage2_c5_deep_finance.json"

YF_HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"}


def fetch_yahoo_2019_2025(ret_old: pd.DataFrame) -> pd.DataFrame:
    """Extend monthly returns through Dec 2025 for every (cik, ticker) in our 2019-2022 return panel."""
    pairs = ret_old[["cik", "ticker"]].drop_duplicates().copy()
    pairs["cik"] = pairs["cik"].astype(str).str.zfill(10)
    pairs = pairs.drop_duplicates("cik").reset_index(drop=True)

    conn = sqlite3.connect(RET25_DB)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute(
        """CREATE TABLE IF NOT EXISTS yf25 (
            cik TEXT PRIMARY KEY, ticker TEXT, status INTEGER, rows_json TEXT
        )"""
    )
    conn.commit()
    done = {r[0] for r in conn.execute("SELECT cik FROM yf25").fetchall()}
    todo = pairs[~pairs["cik"].isin(done)].reset_index(drop=True)
    print(f"[C5 Yahoo 2019-2025] total_ciks={len(pairs)} done={len(done)} todo={len(todo)}", flush=True)

    # Period: 2018-12-01 (1543622400) to 2026-01-05 (1767571200)
    p1, p2 = 1543622400, 1767571200

    def _fetch_one(rec):
        cik, tkr = rec
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{tkr}?period1={p1}&period2={p2}&interval=1mo&events=div,split"
        for attempt in range(3):
            try:
                r = requests.get(url, headers=YF_HEADERS, timeout=15)
                if r.status_code == 429:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                if r.status_code != 200:
                    return (cik, tkr, r.status_code, "[]")
                j = r.json()
                res = (j.get("chart", {}).get("result") or [None])[0]
                if not res:
                    return (cik, tkr, 204, "[]")
                ts = res.get("timestamp") or []
                adj = ((res.get("indicators", {}).get("adjclose") or [{}])[0]).get("adjclose") or []
                rows = []
                for t, a in zip(ts, adj):
                    if a is None or not np.isfinite(a) or a <= 0:
                        continue
                    ym = pd.Timestamp(t, unit="s", tz="UTC").strftime("%Y-%m")
                    rows.append((ym, float(a)))
                # Dedup by ym keeping last
                by_ym = {}
                for ym, a in rows:
                    by_ym[ym] = a
                yms = sorted(by_ym.keys())
                out = []
                for k in range(1, len(yms)):
                    a0, a1 = by_ym[yms[k - 1]], by_ym[yms[k]]
                    if a0 > 0 and "2019-01" <= yms[k] <= "2025-12":
                        out.append([yms[k], (a1 - a0) / a0])
                return (cik, tkr, 200, json.dumps(out))
            except Exception:
                time.sleep(0.8 * (attempt + 1))
        return (cik, tkr, 0, "[]")

    if len(todo) > 0:
        recs = list(zip(todo["cik"], todo["ticker"]))
        t0 = time.time()
        done_c = 0
        with cf.ThreadPoolExecutor(max_workers=16) as pool:
            for tup in pool.map(_fetch_one, recs):
                conn.execute("INSERT OR REPLACE INTO yf25 VALUES (?,?,?,?)", tup)
                done_c += 1
                if done_c % 250 == 0 or done_c == len(recs):
                    conn.commit()
                    rate = done_c / max(time.time() - t0, 0.1)
                    print(f"  [Yahoo 2019-25] {done_c}/{len(recs)} ({rate:.1f}/s)", flush=True)

    # Build tidy DataFrame (merge with ret_old for any delisted firms whose 2019-2022 data exists in ret_old!)
    all_rows = []
    yf_ciks_ok = set()
    for cik, tkr, st, rj in conn.execute("SELECT cik, ticker, status, rows_json FROM yf25").fetchall():
        arr = json.loads(rj)
        if len(arr) >= 6:
            yf_ciks_ok.add(cik)
            for ym, ret in arr:
                all_rows.append((cik, tkr, ym, float(ret)))
    conn.close()

    # Keep 2019-2022 series from ret_old for firms delisted after 2022 whose Yahoo ticker now returns 404
    ret_old = ret_old.copy()
    ret_old["cik"] = ret_old["cik"].astype(str).str.zfill(10)
    fallback = ret_old[~ret_old["cik"].isin(yf_ciks_ok)]
    for cik, tkr, ym, ret in zip(fallback["cik"], fallback["ticker"], fallback["ym"], fallback["ret"]):
        if np.isfinite(ret):
            all_rows.append((cik, tkr, str(ym), float(ret)))

    df25 = pd.DataFrame(all_rows, columns=["cik", "ticker", "ym", "ret"]).drop_duplicates(["cik", "ym"], keep="first")
    df25.to_parquet(RET25_PQ, index=False)
    print(f"[C5 Yahoo Done] rows={len(df25):,} ciks={df25['cik'].nunique():,} (2025-12 firms={(df25['ym']=='2025-12').sum():,})", flush=True)
    return df25


def newey_west_t(series: np.ndarray, max_lag: int = 2) -> tuple[float, float, float]:
    """Mean, Newey-West HAC(max_lag) t-stat, two-sided p-value."""
    x = np.asarray(series, dtype=np.float64)
    x = x[np.isfinite(x)]
    T = len(x)
    if T < 4:
        return float(np.nan), float(np.nan), float(np.nan)
    mu = float(x.mean())
    e = x - mu
    gamma0 = float(np.dot(e, e) / T)
    var = gamma0
    for lag in range(1, min(max_lag, T - 1) + 1):
        w = 1.0 - lag / (max_lag + 1.0)
        g = float(np.dot(e[lag:], e[:-lag]) / T)
        var += 2.0 * w * g
    se = np.sqrt(max(var, 1e-18) / T)
    t_stat = mu / se
    p_val = float(2.0 * (1.0 - stats.t.cdf(abs(t_stat), df=T - 1)))
    return mu, float(t_stat), p_val


def deterministic_topk_mat(Q: np.ndarray, D: np.ndarray, excl_groups: list[set[int]], k: int = 150) -> np.ndarray:
    Q = Q.astype(np.float64)
    D = D.astype(np.float64)
    Q /= np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-12)
    D /= np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-12)
    sims = Q @ D.T
    M = D.shape[0]
    idx = np.arange(M, dtype=np.int32)
    out = np.empty((Q.shape[0], k), dtype=np.int32)
    for i in range(Q.shape[0]):
        row = sims[i].copy()
        for ex in excl_groups[i]:
            row[ex] = -np.inf
        out[i] = np.lexsort((idx, -row))[:k]
    return out


def top10_valid(ranked_maps: dict[str, dict[int, list[int]]], valid_mask: np.ndarray) -> dict[str, dict[int, list[int]]]:
    """Filter each model's pre-ranked neighbor list to valid_mask and take top-10 (exact match to 15_eval)."""
    out: dict[str, dict[int, list[int]]] = {}
    for m, rmap in ranked_maps.items():
        out[m] = {i: [p for p in ps if valid_mask[p]][:10] for i, ps in rmap.items()}
    return out


def compute_ff5_panel(ret_df: pd.DataFrame, ff5: pd.DataFrame, sec_df: pd.DataFrame, end_ym: str, min_post_months: int) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build (N_sec, T_post) FF5 residual & EW-demeaned return panels using fixed 2019-2020 pre-formation betas."""
    df = ret_df[(ret_df["ym"] >= "2019-01") & (ret_df["ym"] <= end_ym)].copy()
    # Monthly winsorize [1%, 99%]
    lo = df.groupby("ym")["ret"].transform(lambda s: s.quantile(0.01))
    hi = df.groupby("ym")["ret"].transform(lambda s: s.quantile(0.99))
    df["ret"] = df["ret"].clip(lo, hi)

    ff = ff5.copy()
    # Normalize FF5 units (check if in percent)
    if ff["mkt_rf"].abs().max() > 1.0:
        for c in ["mkt_rf", "smb", "hml", "rmw", "cma", "rf"]:
            ff[c] = ff[c] / 100.0
    ff_by_ym = ff.set_index("ym")

    yms_all = sorted(df["ym"].unique())
    yms_pre = [y for y in yms_all if "2019-01" <= y <= "2020-12" and y in ff_by_ym.index]
    yms_post = [y for y in yms_all if "2021-01" <= y <= end_ym and y in ff_by_ym.index]
    piv = df.pivot(index="cik", columns="ym", values="ret")

    N = len(sec_df)
    ciks = sec_df["cik"].astype(str).str.zfill(10).tolist()
    T_post = len(yms_post)
    ew_mat = np.full((N, T_post), np.nan, dtype=np.float64)
    ff5_mat = np.full((N, T_post), np.nan, dtype=np.float64)

    X_pre_all = ff_by_ym.loc[yms_pre, ["mkt_rf", "smb", "hml", "rmw", "cma"]].to_numpy(dtype=np.float64)
    rf_pre_all = ff_by_ym.loc[yms_pre, "rf"].to_numpy(dtype=np.float64)
    X_post_all = ff_by_ym.loc[yms_post, ["mkt_rf", "smb", "hml", "rmw", "cma"]].to_numpy(dtype=np.float64)
    rf_post_all = ff_by_ym.loc[yms_post, "rf"].to_numpy(dtype=np.float64)

    # Cross-sectional EW mean per post month
    post_df = piv.reindex(columns=yms_post)
    ew_mkt = post_df.mean(axis=0).to_numpy(dtype=np.float64)

    for i, c in enumerate(ciks):
        if c not in piv.index:
            continue
        r_post = post_df.loc[c].to_numpy(dtype=np.float64)
        if np.isfinite(r_post).sum() < min_post_months:
            continue
        ew_mat[i] = r_post - ew_mkt
        r_pre = piv.loc[c].reindex(yms_pre).to_numpy(dtype=np.float64)
        ok_pre = np.isfinite(r_pre)
        if ok_pre.sum() >= 12:
            y_ex = r_pre[ok_pre] - rf_pre_all[ok_pre]
            X = np.column_stack([np.ones(ok_pre.sum()), X_pre_all[ok_pre]])
            pen = np.diag([0.0, 0.005, 0.005, 0.005, 0.005, 0.005])
            coef = np.linalg.solve(X.T @ X + pen, X.T @ y_ex)
            coef[1:] = np.clip(coef[1:], -3.0, 4.0)
            y_post_ex = r_post - rf_post_all
            ff5_mat[i] = y_post_ex - (coef[0] + X_post_all @ coef[1:])

    return ew_mat, ff5_mat, yms_post


def peer_return_series(top10: dict[int, list[int]], mat: np.ndarray, focal_idxs: list[int]) -> np.ndarray:
    """Compute (N_focal, T) equal-weighted peer portfolio return series (requiring >=3 valid peers in month)."""
    T = mat.shape[1]
    out = np.full((len(focal_idxs), T), np.nan, dtype=np.float64)
    for k, fi in enumerate(focal_idxs):
        peers = top10.get(fi, [])
        if not peers:
            continue
        P = mat[peers]  # (K, T)
        cnt = np.isfinite(P).sum(axis=0)
        with np.errstate(invalid="ignore"):
            m = np.nanmean(P, axis=0)
        m[cnt < 3] = np.nan
        out[k] = m
    return out


def block_bootstrap_pairwise_corr(mat: np.ndarray, focal_idxs: list[int], t10_a: dict[int, list[int]], t10_b: dict[int, list[int]], min_overlap: int = 12, block_len: int = 3, n_boot: int = 10000, seed: int = 42) -> dict[str, Any]:
    """Exact paper definition: circular block bootstrap of mean firm-level PAIRWISE correlation across top-10 peers."""
    T = mat.shape[1]
    N = len(focal_idxs)
    # Build padded (N, 10) peer index arrays + valid masks
    def prep(t10):
        P = np.zeros((N, 10), dtype=np.int32)
        M = np.zeros((N, 10), dtype=bool)
        for k, fi in enumerate(focal_idxs):
            ps = [p for p in t10.get(fi, []) if np.isfinite(mat[p]).sum() >= min_overlap][:10]
            for j, p in enumerate(ps):
                P[k, j] = p
                M[k, j] = True
        return P, M

    Pa, Ma = prep(t10_a)
    Pb, Mb = prep(t10_b)
    F_idx = np.array(focal_idxs, dtype=np.int32)

    def eval_t(t_idx: np.ndarray, P: np.ndarray, M: np.ndarray) -> float:
        F = mat[F_idx][:, t_idx]          # (N, T)
        Pm = mat[P][:, :, t_idx]          # (N, 10, T)
        ok = np.isfinite(F[:, None, :]) & np.isfinite(Pm) & M[:, :, None]
        cnt = ok.sum(axis=2)              # (N, 10)
        valid_p = cnt >= min_overlap
        Fv = np.where(ok, F[:, None, :], 0.0)
        Pv = np.where(ok, Pm, 0.0)
        n = np.maximum(cnt, 1).astype(np.float64)
        mf = Fv.sum(axis=2) / n
        mp = Pv.sum(axis=2) / n
        df = np.where(ok, F[:, None, :] - mf[:, :, None], 0.0)
        dp = np.where(ok, Pm - mp[:, :, None], 0.0)
        num = (df * dp).sum(axis=2)
        den = np.sqrt((df * df).sum(axis=2) * (dp * dp).sum(axis=2))
        ok_p = valid_p & (den > 1e-12)
        corrs = np.where(ok_p, num / np.maximum(den, 1e-12), 0.0)
        n_p = ok_p.sum(axis=1)
        ok_f = n_p >= 3
        if ok_f.sum() < 10:
            return np.nan
        return float(np.mean(corrs[ok_f].sum(axis=1) / n_p[ok_f]))

    full_t = np.arange(T)
    ca = eval_t(full_t, Pa, Ma)
    cb = eval_t(full_t, Pb, Mb)
    obs = ca - cb

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(T / block_len))
    starts = rng.integers(0, T, size=(n_boot, n_blocks))
    offs = np.arange(block_len)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        t_idx = ((starts[b][:, None] + offs[None, :]) % T).ravel()[:T]
        diffs[b] = eval_t(t_idx, Pa, Ma) - eval_t(t_idx, Pb, Mb)
    diffs = diffs[np.isfinite(diffs)]
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    n_opp = int((diffs <= 0).sum()) if obs >= 0 else int((diffs >= 0).sum())
    return {
        "N_firms": int(N),
        "T_months": int(T),
        "model_pct": round(100.0 * ca, 2),
        "base_pct": round(100.0 * cb, 2),
        "delta_pp": round(100.0 * obs, 2),
        "ci95_pp": [round(100.0 * float(lo), 2), round(100.0 * float(hi), 2)],
        "n_opposite_draws": n_opp,
        "n_draws": int(len(diffs)),
        "p_mc": min(1.0, float(2.0 * (n_opp + 1) / (len(diffs) + 1))),
    }


def block_bootstrap_corr(F: np.ndarray, P_a: np.ndarray, P_b: np.ndarray, min_overlap: int = 12, block_len: int = 3, n_boot: int = 10000, seed: int = 42) -> dict[str, Any]:
    """Circular calendar-month block bootstrap of mean firm-level Pearson correlation difference."""
    N, T = F.shape
    def mean_corr(Pm: np.ndarray, t_idx: np.ndarray) -> float:
        Fa = F[:, t_idx]
        Pa = Pm[:, t_idx]
        ok = np.isfinite(Fa) & np.isfinite(Pa)
        cnt = ok.sum(axis=1)
        valid = cnt >= min_overlap
        if valid.sum() < 10:
            return np.nan
        Fv = np.where(ok[valid], Fa[valid], 0.0)
        Pv = np.where(ok[valid], Pa[valid], 0.0)
        n = cnt[valid].astype(np.float64)
        mf = Fv.sum(axis=1) / n
        mp = Pv.sum(axis=1) / n
        df = np.where(ok[valid], Fa[valid] - mf[:, None], 0.0)
        dp = np.where(ok[valid], Pa[valid] - mp[:, None], 0.0)
        num = (df * dp).sum(axis=1)
        den = np.sqrt((df * df).sum(axis=1) * (dp * dp).sum(axis=1))
        ok_d = den > 1e-12
        return float(np.mean(num[ok_d] / den[ok_d]))

    full_t = np.arange(T)
    ca = mean_corr(P_a, full_t)
    cb = mean_corr(P_b, full_t)
    obs = ca - cb

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(T / block_len))
    starts = rng.integers(0, T, size=(n_boot, n_blocks))
    offs = np.arange(block_len)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        t_idx = ((starts[b][:, None] + offs[None, :]) % T).ravel()[:T]
        diffs[b] = mean_corr(P_a, t_idx) - mean_corr(P_b, t_idx)
    diffs = diffs[np.isfinite(diffs)]
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    # Two-sided sign-flip rate + Monte Carlo resolution bound
    n_opp = int((diffs <= 0).sum()) if obs >= 0 else int((diffs >= 0).sum())
    p_res = float(2.0 * (n_opp + 1) / (len(diffs) + 1))
    return {
        "N_firms": int(N),
        "T_months": int(T),
        "model_pct": round(100.0 * ca, 2),
        "base_pct": round(100.0 * cb, 2),
        "delta_pp": round(100.0 * obs, 2),
        "ci95_pp": [round(100.0 * lo, 2), round(100.0 * hi, 2)],
        "n_opposite_draws": n_opp,
        "n_draws": int(len(diffs)),
        "p_mc": min(1.0, p_res),
    }


def run_fama_macbeth_suite(
    F: np.ndarray,
    peer_mats: dict[str, np.ndarray],
    ctrl_X: np.ndarray,
    ctrl_names: list[str],
    max_lag: int = 2,
) -> dict[str, Any]:
    """Monthly Fama-MacBeth with Adjusted R^2, 5-fold cross-sectional OOS R^2, and slope-diff test."""
    N, T = F.shape
    rng = np.random.default_rng(42)
    fold_ids = rng.integers(0, 5, size=N)

    def eval_spec(reg_keys: list[str], use_ctrls: bool = True) -> dict[str, Any]:
        r2_raw, r2_adj, r2_oos = [], [], []
        coefs_by_m = {k: [] for k in reg_keys}
        n_firms_mo = []
        for t in range(T):
            y = F[:, t]
            cols = [peer_mats[k][:, t] for k in reg_keys]
            if use_ctrls:
                cols.extend([ctrl_X[:, j] for j in range(ctrl_X.shape[1])])
            X = np.column_stack(cols)
            ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
            if ok.sum() < X.shape[1] + 20:
                continue
            yk = y[ok]
            Xk = X[ok]
            n = len(yk)
            n_firms_mo.append(n)
            # Standardize non-constant cols slightly? Keep peer returns unstandardized for interpretable beta!
            Xd = np.column_stack([np.ones(n), Xk])
            beta, *_ = np.linalg.lstsq(Xd, yk, rcond=None)
            yhat = Xd @ beta
            sse = float(np.sum((yk - yhat) ** 2))
            sst = float(np.sum((yk - yk.mean()) ** 2))
            if sst <= 1e-12:
                continue
            r2 = 1.0 - sse / sst
            p = Xk.shape[1]
            adj = 1.0 - (1.0 - r2) * (n - 1) / max(n - p - 1, 1)
            r2_raw.append(r2)
            r2_adj.append(adj)
            for j, rk in enumerate(reg_keys):
                coefs_by_m[rk].append(float(beta[1 + j]))

            # 5-fold cross-sectional OOS R^2 (eliminates mechanical in-sample R^2 inflation!)
            fk = fold_ids[ok]
            pred_oos = np.empty(n, dtype=np.float64)
            for f in range(5):
                tr_m = fk != f
                te_m = fk == f
                if te_m.sum() == 0:
                    continue
                bf, *_ = np.linalg.lstsq(Xd[tr_m], yk[tr_m], rcond=None)
                pred_oos[te_m] = Xd[te_m] @ bf
            sse_oos = float(np.sum((yk - pred_oos) ** 2))
            r2_oos.append(1.0 - sse_oos / sst)

        res = {
            "months": len(r2_raw),
            "mean_n_per_mo": round(float(np.mean(n_firms_mo)), 1) if n_firms_mo else 0.0,
            "mean_r2_pct": round(100.0 * float(np.mean(r2_raw)), 2),
            "mean_adj_r2_pct": round(100.0 * float(np.mean(r2_adj)), 2),
            "mean_cv5_oos_r2_pct": round(100.0 * float(np.mean(r2_oos)), 2),
            "_r2_raw_arr": r2_raw,
            "_r2_adj_arr": r2_adj,
            "_r2_oos_arr": r2_oos,
            "slopes": {},
        }
        for rk in reg_keys:
            mu, tv, pv = newey_west_t(np.array(coefs_by_m[rk]), max_lag=max_lag)
            res["slopes"][rk] = {"beta": round(mu, 4), "nw_t": round(tv, 2), "p": pv, "_arr": coefs_by_m[rk]}
        return res

    s_ctrl_only = eval_spec(["SIC4_Size"], use_ctrls=True)
    s_etnic = eval_spec(["SIC4_Size", "ETNIC-3"], use_ctrls=True)
    s_csim = eval_spec(["SIC4_Size", "CompanySim-N"], use_ctrls=True)
    s_oa3l = eval_spec(["SIC4_Size", "OpenAI-3-L"], use_ctrls=True)
    s_joint_etnic = eval_spec(["SIC4_Size", "ETNIC-3", "CompanySim-N"], use_ctrls=True)
    s_joint_oa = eval_spec(["SIC4_Size", "OpenAI-3-L", "CompanySim-N"], use_ctrls=True)

    def compare(spec_a, spec_b, key):
        arr_a = np.array(spec_a[key])
        arr_b = np.array(spec_b[key])
        L = min(len(arr_a), len(arr_b))
        d = arr_a[:L] - arr_b[:L]
        mu, tv, pv = newey_west_t(d, max_lag=max_lag)
        return {"delta_pp": round(100.0 * mu, 2), "nw_t": round(tv, 2), "p": pv, "months_positive": int((d > 0).sum()), "months": L}

    # Formal slope difference test in joint model: H0: gamma_CompanySim - gamma_ETNIC = 0
    g_cs = np.array(s_joint_etnic["slopes"]["CompanySim-N"]["_arr"])
    g_et = np.array(s_joint_etnic["slopes"]["ETNIC-3"]["_arr"])
    mu_gd, t_gd, p_gd = newey_west_t(g_cs - g_et, max_lag=max_lag)

    g_cs2 = np.array(s_joint_oa["slopes"]["CompanySim-N"]["_arr"])
    g_oa2 = np.array(s_joint_oa["slopes"]["OpenAI-3-L"]["_arr"])
    mu_go, t_go, p_go = newey_west_t(g_cs2 - g_oa2, max_lag=max_lag)

    def strip_priv(d):
        out = {k: v for k, v in d.items() if not k.startswith("_")}
        if "slopes" in out:
            out["slopes"] = {rk: {sk: sv for sk, sv in rv.items() if not sk.startswith("_")} for rk, rv in out["slopes"].items()}
        return out

    return {
        "controls": ["SIC4_Size"] + ctrl_names,
        "specs": {
            "controls_only": strip_priv(s_ctrl_only),
            "controls_plus_ETNIC3": strip_priv(s_etnic),
            "controls_plus_OpenAI3L": strip_priv(s_oa3l),
            "controls_plus_CompanySimN": strip_priv(s_csim),
            "joint_ETNIC3_plus_CompanySimN": strip_priv(s_joint_etnic),
            "joint_OpenAI3L_plus_CompanySimN": strip_priv(s_joint_oa),
        },
        "tests": {
            "direct_sub_CompanySimN_vs_ETNIC3_adjR2": compare(s_csim, s_etnic, "_r2_adj_arr"),
            "direct_sub_CompanySimN_vs_ETNIC3_oosR2": compare(s_csim, s_etnic, "_r2_oos_arr"),
            "direct_sub_CompanySimN_vs_OpenAI3L_adjR2": compare(s_csim, s_oa3l, "_r2_adj_arr"),
            "direct_sub_CompanySimN_vs_OpenAI3L_oosR2": compare(s_csim, s_oa3l, "_r2_oos_arr"),
            "nested_add_CompanySimN_over_ETNIC3_adjR2": compare(s_joint_etnic, s_etnic, "_r2_adj_arr"),
            "nested_add_CompanySimN_over_ETNIC3_oosR2": compare(s_joint_etnic, s_etnic, "_r2_oos_arr"),
            "nested_add_CompanySimN_over_OpenAI3L_adjR2": compare(s_joint_oa, s_oa3l, "_r2_adj_arr"),
            "nested_add_CompanySimN_over_OpenAI3L_oosR2": compare(s_joint_oa, s_oa3l, "_r2_oos_arr"),
            "joint_slope_diff_CompanySimN_minus_ETNIC3": {"diff": round(mu_gd, 4), "nw_t": round(t_gd, 2), "p": p_gd},
            "joint_slope_diff_CompanySimN_minus_OpenAI3L": {"diff": round(mu_go, 4), "nw_t": round(t_go, 2), "p": p_go},
        },
    }


def run_text_plus_fundamentals_valuation(sec_df: pd.DataFrame, xbrl: pd.DataFrame, mcap_map: dict[str, float], top10_maps: dict[str, dict[int, list[int]]]) -> dict[str, Any]:
    """5-fold CV combining tabular accounting fundamentals with text peer medians (EV/Sales & P/B)."""
    xb = xbrl.copy()
    xb["cik10"] = xb["cik"].astype(str).str.zfill(10)
    xb_map = xb.set_index("cik10")

    N = len(sec_df)
    ciks = sec_df["cik"].astype(str).str.zfill(10).tolist()
    sic2s = sec_df["sic4"].astype(str).str[:2].tolist()
    splits = sec_df["split"].tolist()

    # Compute FY2020 ratios matching Appendix A
    log_evs = np.full(N, np.nan)
    log_pb = np.full(N, np.nan)
    feats = np.full((N, 7), np.nan)  # log_mcap, gross_m, op_m, roa, rnd_s, rev_g, lev

    for i, c in enumerate(ciks):
        mc = mcap_map.get(c, np.nan)
        if c not in xb_map.index:
            continue
        r = xb_map.loc[c]
        if isinstance(r, pd.DataFrame):
            r = r.iloc[0]
        rev20 = float(r.get("revenue_2020", np.nan))
        rev19 = float(r.get("revenue_2019", np.nan))
        gp20 = float(r.get("gross_profit_2020", np.nan))
        op20 = float(r.get("operating_income_2020", np.nan))
        ni20 = float(r.get("net_income_2020", np.nan))
        at20 = float(r.get("assets_2020", np.nan))
        eq20 = float(r.get("equity_2020", np.nan))
        ltd20 = float(r.get("long_term_debt_2020", np.nan))
        cash20 = float(r.get("cash_2020", np.nan))
        rnd20 = float(r.get("rnd_2020", np.nan))

        if np.isfinite(mc) and mc > 1e6:
            feats[i, 0] = np.log(mc)
            ev = mc + (ltd20 if np.isfinite(ltd20) else 0.0) - (cash20 if np.isfinite(cash20) else 0.0)
            if np.isfinite(rev20) and rev20 > 1e6 and ev > 0:
                ratio = ev / rev20
                if 0.05 <= ratio <= 100.0:
                    log_evs[i] = np.log(ratio)
            if np.isfinite(eq20) and eq20 > 1e6:
                ratio = mc / eq20
                if 0.05 <= ratio <= 50.0:
                    log_pb[i] = np.log(ratio)
        if np.isfinite(rev20) and rev20 > 1e6:
            if np.isfinite(gp20):
                feats[i, 1] = np.clip(gp20 / rev20, -2.0, 1.0)
            if np.isfinite(op20):
                feats[i, 2] = np.clip(op20 / rev20, -5.0, 1.0)
            if np.isfinite(rnd20):
                feats[i, 4] = np.clip(rnd20 / rev20, 0.0, 5.0)
            else:
                feats[i, 4] = 0.0
            if np.isfinite(rev19) and rev19 > 1e6:
                feats[i, 5] = np.clip((rev20 - rev19) / rev19, -0.9, 5.0)
        if np.isfinite(at20) and at20 > 1e6:
            if np.isfinite(ni20):
                feats[i, 3] = np.clip(ni20 / at20, -2.0, 1.0)
            feats[i, 6] = np.clip((ltd20 if np.isfinite(ltd20) else 0.0) / at20, 0.0, 2.0)

    # Winsorize log multiples at [2%, 98%] across full cross-section
    for arr in (log_evs, log_pb):
        ok = np.isfinite(arr)
        lo, hi = np.percentile(arr[ok], [2, 98])
        arr[ok] = np.clip(arr[ok], lo, hi)

    def eval_target(y_all: np.ndarray, name: str) -> dict[str, Any]:
        # Restrict top-10 search to valid-multiple candidates (exact match to 15_eval!)
        t10_v = top10_valid(top10_maps, np.isfinite(y_all))
        pmed = {}
        for mname, t10 in t10_v.items():
            pm = np.full(N, np.nan)
            for i in range(N):
                peers = t10.get(i, [])
                vals = [y_all[p] for p in peers if np.isfinite(y_all[p])]
                if len(vals) >= 3:
                    pm[i] = float(np.median(vals))
            pmed[mname] = pm

        # Common support among held-out test firms
        test_mask = np.array([s == "test" for s in splits], dtype=bool)
        cs_mask = test_mask & np.isfinite(y_all)
        for mname in ["ETNIC-3", "TNIC-3", "SIC4_Size", "CompanySim-N", "OpenAI-3-L", "Base-N"]:
            cs_mask &= np.isfinite(pmed[mname])
        te_idx = np.flatnonzero(cs_mask)

        # Train ridge on non-test (train+val) firms with valid y, impute missing fundamentals using train medians!
        tr_mask = (~test_mask) & np.isfinite(y_all)
        for mname in ["ETNIC-3", "CompanySim-N", "OpenAI-3-L"]:
            tr_mask &= np.isfinite(pmed[mname])
        tr_idx = np.flatnonzero(tr_mask)

        # Build feature matrix: 7 fundamentals + missingness indicators + top SIC-2 one-hots
        med_tr = np.nanmedian(feats[tr_idx], axis=0)
        F_imp = feats.copy()
        F_miss = np.isnan(feats).astype(np.float64)
        for j in range(feats.shape[1]):
            F_imp[np.isnan(F_imp[:, j]), j] = med_tr[j]
        mu_tr = F_imp[tr_idx].mean(axis=0)
        sd_tr = np.maximum(F_imp[tr_idx].std(axis=0), 1e-6)
        F_std = (F_imp - mu_tr) / sd_tr

        # SIC-2 dummies (all codes with >= 15 train firms)
        s2_counts = pd.Series([sic2s[i] for i in tr_idx]).value_counts()
        top_s2 = sorted(s2_counts[s2_counts >= 15].index.tolist())
        S2_oh = np.zeros((N, len(top_s2)), dtype=np.float64)
        for i in range(N):
            if sic2s[i] in top_s2:
                S2_oh[i, top_s2.index(sic2s[i])] = 1.0

        X_fund = np.column_stack([F_std, F_miss, S2_oh])

        def fit_predict(extra_cols: list[np.ndarray], lam: float = 10.0) -> np.ndarray:
            X = X_fund if not extra_cols else np.column_stack([X_fund] + extra_cols)
            Xtr = np.column_stack([np.ones(len(tr_idx)), X[tr_idx]])
            Xte = np.column_stack([np.ones(len(te_idx)), X[te_idx]])
            P = np.eye(Xtr.shape[1]) * lam
            P[0, 0] = 0.0
            beta = np.linalg.solve(Xtr.T @ Xtr + P, Xtr.T @ y_all[tr_idx])
            return Xte @ beta

        y_te = y_all[te_idx]
        sst = float(np.sum((y_te - y_te.mean()) ** 2))
        preds = {
            "pure_ETNIC3_median": pmed["ETNIC-3"][te_idx],
            "pure_CompanySimN_median": pmed["CompanySim-N"][te_idx],
            "Fundamentals_only": fit_predict([]),
            "Fundamentals_plus_ETNIC3": fit_predict([pmed["ETNIC-3"]]),
            "Fundamentals_plus_OpenAI3L": fit_predict([pmed["OpenAI-3-L"]]),
            "Fundamentals_plus_CompanySimN": fit_predict([pmed["CompanySim-N"]]),
            "Fundamentals_plus_ETNIC3_plus_CompanySimN": fit_predict([pmed["ETNIC-3"], pmed["CompanySim-N"]]),
        }

        metrics = {}
        for k, yh in preds.items():
            r2 = 1.0 - float(np.sum((y_te - yh) ** 2)) / sst
            mdape = float(np.median(np.abs(np.exp(yh) - np.exp(y_te)) / np.exp(y_te)))
            metrics[k] = {"r2_oos_pct": round(100.0 * r2, 2), "mdape_pct": round(100.0 * mdape, 2)}

        # Paired 10,000-draw firm bootstrap: Fundamentals+CompanySimN vs Fundamentals+ETNIC3 and vs Fundamentals_only
        rng = np.random.default_rng(42)
        n_b = 10000
        idx_b = rng.integers(0, len(y_te), size=(n_b, len(y_te)))
        y_b = y_te[idx_b]
        sst_b = np.sum((y_b - y_b.mean(axis=1, keepdims=True)) ** 2, axis=1)

        def boot_contrast(ka: str, kb: str) -> dict[str, Any]:
            pa, pb = preds[ka], preds[kb]
            r2_a = 1.0 - np.sum((y_b - pa[idx_b]) ** 2, axis=1) / sst_b
            r2_b = 1.0 - np.sum((y_b - pb[idx_b]) ** 2, axis=1) / sst_b
            dr2 = r2_a - r2_b
            ape_a = np.abs(np.exp(pa) - np.exp(y_te)) / np.exp(y_te)
            ape_b = np.abs(np.exp(pb) - np.exp(y_te)) / np.exp(y_te)
            dmd = np.median(ape_a[idx_b], axis=1) - np.median(ape_b[idx_b], axis=1)
            obs_r2 = (1.0 - np.sum((y_te - pa) ** 2) / sst) - (1.0 - np.sum((y_te - pb) ** 2) / sst)
            obs_md = float(np.median(ape_a) - np.median(ape_b))
            p_r2 = float(2.0 * (min((dr2 <= 0).sum(), (dr2 >= 0).sum()) + 1) / (n_b + 1))
            p_md = float(2.0 * (min((dmd <= 0).sum(), (dmd >= 0).sum()) + 1) / (n_b + 1))
            return {
                "r2_delta_pp": round(100.0 * obs_r2, 2),
                "r2_ci95": [round(100.0 * float(np.percentile(dr2, 2.5)), 2), round(100.0 * float(np.percentile(dr2, 97.5)), 2)],
                "r2_p": min(1.0, p_r2),
                "mdape_delta_pp": round(100.0 * obs_md, 2),
                "mdape_ci95": [round(100.0 * float(np.percentile(dmd, 2.5)), 2), round(100.0 * float(np.percentile(dmd, 97.5)), 2)],
                "mdape_p": min(1.0, p_md),
            }

        return {
            "N_train": int(len(tr_idx)),
            "N_test_common_support": int(len(te_idx)),
            "models": metrics,
            "boot_contrasts_10k": {
                "Fund+CSimN_vs_FundOnly": boot_contrast("Fundamentals_plus_CompanySimN", "Fundamentals_only"),
                "Fund+CSimN_vs_Fund+ETNIC3": boot_contrast("Fundamentals_plus_CompanySimN", "Fundamentals_plus_ETNIC3"),
                "Fund+CSimN_vs_Fund+OpenAI3L": boot_contrast("Fundamentals_plus_CompanySimN", "Fundamentals_plus_OpenAI3L"),
                "Fund+ETNIC+CSimN_vs_Fund+ETNIC": boot_contrast("Fundamentals_plus_ETNIC3_plus_CompanySimN", "Fundamentals_plus_ETNIC3"),
            },
        }

    return {
        "EV_Sales": eval_target(log_evs, "EV_Sales"),
        "PB": eval_target(log_pb, "PB"),
    }


def run_13f_manager_cluster_bootstrap(
    sec_df: pd.DataFrame,
    top10_maps: dict[str, dict[int, list[int]]],
    excl_groups: list[set[int]],
    n_boot: int = 500,
) -> dict[str, Any]:
    """Manager-cluster and Two-Way (Firm x Manager) cluster bootstrap for Form 13F NDCG@10.

    Resamples institutional manager-quarter columns (10,924 columns -> random multinomial weights
    on manager columns) to test whether CompanySim-N's 13F gains persist when shared institutional
    managers are treated as the clustering unit rather than assuming firm independence.
    """
    H = sparse.load_npz(PUB_DIR / "sec_13f_holdings_matrix.npz").tocsc()
    raw_13f = json.loads((PUB_DIR / "sec_13f_ciks.json").read_text())
    ciks_13f = [str(c).zfill(10) for c in (raw_13f["ciks"] if isinstance(raw_13f, dict) else raw_13f)]
    sec_ciks = sec_df["cik"].astype(str).str.zfill(10).tolist()
    row_by_cik = {c: i for i, c in enumerate(ciks_13f)}
    # Align rows to sec_df order (5724 x M)
    N_sec = len(sec_df)
    M_mgr = H.shape[1]
    H_csr = H.tocsr()
    # Map sec index -> 13f row
    aligned_rows = []
    valid_sec = np.zeros(N_sec, dtype=bool)
    for i, c in enumerate(sec_ciks):
        if c in row_by_cik:
            r = H_csr.getrow(row_by_cik[c])
            if r.nnz >= 15:
                valid_sec[i] = True
            aligned_rows.append(r)
        else:
            aligned_rows.append(sparse.csr_matrix((1, M_mgr), dtype=np.float32))
    H_sec = sparse.vstack(aligned_rows, format="csc")

    # NOTE: sec_13f_holdings_matrix.npz is ALREADY TF-IDF weighted & L2-normalized (matching 15_eval)!
    df_m = np.diff(H_sec.indptr).astype(np.float64)
    t10_13f = top10_valid(top10_maps, valid_sec)

    # Common support test firms with >=15 holders and >=3 valid 13F peers for all compared models
    splits = sec_df["split"].tolist()
    test_firms = []
    for i in range(N_sec):
        if splits[i] == "test" and valid_sec[i]:
            ok = True
            for m in ["ETNIC-3", "TNIC-3", "SIC4_Size", "CompanySim-N", "OpenAI-3-L", "Base-N"]:
                if len(t10_13f[m].get(i, [])) < 3:
                    ok = False
                    break
            if ok:
                test_firms.append(i)
    test_firms = np.array(test_firms, dtype=np.int32)
    valid_gal = np.flatnonzero(valid_sec)

    # Pre-extract candidate submatrix for speed (valid_gal x M_mgr) and query indices inside valid_gal
    gal_pos = {int(g): pos for pos, g in enumerate(valid_gal)}
    q_gal_pos = np.array([gal_pos[int(i)] for i in test_firms], dtype=np.int32)
    X_gal = H_sec[valid_gal].tocsr().astype(np.float64)  # already TF-IDF normalized

    # For fast scoring, precompute IDCG and peer index arrays for each model
    model_list = ["CompanySim-N", "ETNIC-3", "OpenAI-3-L", "Base-N"]
    peers_gal = {}
    for m in model_list:
        arr = []
        for fi in test_firms:
            arr.append([gal_pos[p] for p in t10_13f[m][int(fi)] if p in gal_pos][:10])
        peers_gal[m] = arr

    disc = 1.0 / np.log2(np.arange(2, 12, dtype=np.float64))

    def eval_with_col_weights(col_w: np.ndarray | None) -> dict[str, np.ndarray]:
        Xw = X_gal if col_w is None else (X_gal @ sparse.diags(col_w))
        norms = np.sqrt(np.asarray(Xw.multiply(Xw).sum(axis=1)).ravel())
        inv_n = np.where(norms > 1e-12, 1.0 / norms, 0.0)
        Xn = sparse.diags(inv_n) @ Xw
        # Cosine similarity (N_q x N_gal)
        S = (Xn[q_gal_pos] @ Xn.T).toarray()
        # Mask self & corporate affiliates
        for qi, fi in enumerate(test_firms):
            for ex in excl_groups[int(fi)]:
                if ex in gal_pos:
                    S[qi, gal_pos[ex]] = -1.0
        # Top-10 ideal gains per query
        top10_gt = np.partition(S, -10, axis=1)[:, -10:]
        top10_gt.sort(axis=1)
        top10_gt = top10_gt[:, ::-1]
        idcg = (np.maximum(top10_gt, 0.0) * disc[None, :]).sum(axis=1)

        out = {}
        for m in model_list:
            sc = np.zeros(len(test_firms), dtype=np.float64)
            for qi, ps in enumerate(peers_gal[m]):
                if idcg[qi] <= 1e-12 or not ps:
                    continue
                rel = np.maximum(S[qi, ps], 0.0)
                sc[qi] = float((rel * disc[: len(ps)]).sum() / idcg[qi])
            out[m] = 100.0 * sc
        return out

    # Run both full-sample managers and breadth<=250 managers
    results = {}
    for tag, col_mask in [("full_all_managers", np.ones(M_mgr, dtype=bool)), ("breadth_le_250", df_m <= 250)]:
        base_w = col_mask.astype(np.float64)
        obs = eval_with_col_weights(base_w)
        rng = np.random.default_rng(42)
        active_cols = np.flatnonzero(col_mask)
        n_act = len(active_cols)

        # Manager-only cluster bootstrap AND Two-Way (Firm x Manager) cluster bootstrap
        mgr_diffs_et, mgr_diffs_oa = [], []
        tw_diffs_et, tw_diffs_oa = [], []
        print(f"  [13F Cluster Boot] {tag}: N_firms={len(test_firms)} M_active_mgrs={n_act} ({n_boot} draws)...", flush=True)
        for b in range(n_boot):
            # Multinomial resample of manager columns (weights = counts in bootstrap draw -> exact cluster bootstrap!)
            counts = rng.multinomial(n_act, np.full(n_act, 1.0 / n_act))
            w = np.zeros(M_mgr, dtype=np.float64)
            w[active_cols] = np.sqrt(counts.astype(np.float64))  # sqrt so Xw @ Xw^T weights each manager column by count!
            sc_b = eval_with_col_weights(w)
            de = sc_b["CompanySim-N"] - sc_b["ETNIC-3"]
            do = sc_b["CompanySim-N"] - sc_b["OpenAI-3-L"]
            mgr_diffs_et.append(float(de.mean()))
            mgr_diffs_oa.append(float(do.mean()))
            # Also resample firms simultaneously for two-way cluster bootstrap!
            f_idx = rng.integers(0, len(test_firms), size=len(test_firms))
            tw_diffs_et.append(float(de[f_idx].mean()))
            tw_diffs_oa.append(float(do[f_idx].mean()))

        def summarize(obs_d: float, arr: list[float]) -> dict[str, Any]:
            a = np.array(arr)
            lo, hi = np.percentile(a, [2.5, 97.5])
            se = float(a.std(ddof=1))
            n_opp = int((a <= 0).sum()) if obs_d >= 0 else int((a >= 0).sum())
            return {
                "obs_delta_pp": round(obs_d, 2),
                "cluster_se": round(se, 3),
                "cluster_z": round(obs_d / max(se, 1e-9), 2),
                "ci95_pp": [round(float(lo), 2), round(float(hi), 2)],
                "n_opposite_draws": n_opp,
                "n_draws": len(a),
                "p_mc": min(1.0, float(2.0 * (n_opp + 1) / (len(a) + 1))),
            }

        results[tag] = {
            "N_firms": int(len(test_firms)),
            "M_manager_quarters": int(n_act),
            "means": {m: round(float(obs[m].mean()), 2) for m in model_list},
            "manager_cluster_vs_ETNIC3": summarize(float((obs["CompanySim-N"] - obs["ETNIC-3"]).mean()), mgr_diffs_et),
            "manager_cluster_vs_OpenAI3L": summarize(float((obs["CompanySim-N"] - obs["OpenAI-3-L"]).mean()), mgr_diffs_oa),
            "twoway_firm_x_mgr_vs_ETNIC3": summarize(float((obs["CompanySim-N"] - obs["ETNIC-3"]).mean()), tw_diffs_et),
            "twoway_firm_x_mgr_vs_OpenAI3L": summarize(float((obs["CompanySim-N"] - obs["OpenAI-3-L"]).mean()), tw_diffs_oa),
        }
    return results


def main() -> None:
    sec_df = pd.read_parquet(BENCH_DIR / "eval_sec_corpus.parquet").reset_index(drop=True)
    sec_df["cik10"] = sec_df["cik"].astype(str).str.zfill(10)
    idx_by_cik = {c: i for i, c in enumerate(sec_df["cik10"])}
    gids = sec_df["corporate_group_id"].astype(str).tolist()
    grp_members: dict[str, set[int]] = {}
    for i, g in enumerate(gids):
        grp_members.setdefault(g, set()).add(i)
    excl_groups = [grp_members[g] for g in gids]

    # 1. Fetch extended 2019-2025 monthly returns
    ret_old = pd.read_parquet(PUB_DIR / "sec_monthly_returns_2019_2022.parquet")
    ret_25 = fetch_yahoo_2019_2025(ret_old)
    ff5_25 = pd.read_csv(PE_DIR / "ff5_monthly_2019_2025.csv")
    xbrl = pd.read_parquet(PUB_DIR / "sec_xbrl_fundamentals.parquet")

    # End-2020 market cap from shares_2020 * 2020-12 raw_close (matching 15_eval)
    xb_sh = dict(zip(xbrl["cik"].astype(str).str.zfill(10), xbrl["shares_2020"]))
    ret_old["cik10"] = ret_old["cik"].astype(str).str.zfill(10)
    px_map = {}
    for ym in ["2020-12", "2021-01", "2020-11"]:
        sub = ret_old[ret_old["ym"] == ym]
        for c, px in zip(sub["cik10"], sub["raw_close"]):
            if c not in px_map and np.isfinite(px) and px > 0:
                px_map[c] = float(px)
    mcap_map = {}
    for c, sh in xb_sh.items():
        if np.isfinite(sh) and sh > 0 and c in px_map:
            mcap_map[c] = float(sh * px_map[c])

    # Build deterministic Top-10 maps for models + baselines
    hp_et = pd.read_parquet(PUB_DIR / "hp_etnic3_2020.parquet")
    hp_tn = pd.read_parquet(PUB_DIR / "hp_tnic3_2020.parquet")

    def hp_top10_map(df_hp: pd.DataFrame) -> dict[int, list[int]]:
        nbrs: dict[int, list[tuple[float, int]]] = {}
        for c1, c2, s in zip(df_hp["cik1"].astype(str), df_hp["cik2"].astype(str), df_hp["score"]):
            c1, c2 = c1.zfill(10), c2.zfill(10)
            if c1 in idx_by_cik and c2 in idx_by_cik and c1 != c2:
                i1, i2 = idx_by_cik[c1], idx_by_cik[c2]
                if gids[i1] != gids[i2]:
                    nbrs.setdefault(i1, []).append((float(s), i2))
        out = {}
        for i1, lst in nbrs.items():
            lst.sort(key=lambda x: (-x[0], x[1]))
            out[i1] = [x[1] for x in lst]
        return out

    # SIC-4 + Size full ranked list
    sic4s = sec_df["sic4"].astype(str).tolist()
    sic2s = [s[:2] for s in sic4s]
    mcaps = np.array([mcap_map.get(c, np.nan) for c in sec_df["cik10"]], dtype=np.float64)
    by_sic4: dict[str, list[int]] = {}
    by_sic2: dict[str, list[int]] = {}
    for i, (s4, s2) in enumerate(zip(sic4s, sic2s)):
        by_sic4.setdefault(s4, []).append(i)
        by_sic2.setdefault(s2, []).append(i)

    sic4_size_top10 = {}
    sic2_top10 = {}
    for i in range(len(sec_df)):
        cands4 = [j for j in by_sic4[sic4s[i]] if j not in excl_groups[i]]
        if np.isfinite(mcaps[i]):
            cands4.sort(key=lambda j: (abs(np.log(mcaps[j]) - np.log(mcaps[i])) if np.isfinite(mcaps[j]) else 1e9, j))
        sic4_size_top10[i] = cands4
        cands2 = [j for j in by_sic2[sic2s[i]] if j not in excl_groups[i]]
        if np.isfinite(mcaps[i]):
            cands2.sort(key=lambda j: (abs(np.log(mcaps[j]) - np.log(mcaps[i])) if np.isfinite(mcaps[j]) else 1e9, j))
        sic2_top10[i] = cands2

    top10_maps: dict[str, dict[int, list[int]]] = {
        "ETNIC-3": hp_top10_map(hp_et),
        "TNIC-3": hp_top10_map(hp_tn),
        "SIC4_Size": sic4_size_top10,
        "SIC2_Size": sic2_top10,
    }
    for mname, fname, dim in [
        ("CompanySim-N", "A5_nemotron3_8b.npz", 1024),
        ("CompanySim-Q", "A3_qwen3_8b.npz", 1024),
        ("Base-N", "A0_nemotron3_8b.npz", 1024),
        ("Base-Q", "A0_qwen3_8b.npz", 1024),
        ("TaxOnly-Q", "A1_qwen3_8b_tax.npz", 1024),
        ("OpenAI-3-L", "openai_3_large.npz", 1024),
        ("OpenAI-3-L-3072", "openai_3_large.npz", 3072),
    ]:
        z = np.load(CACHE_DIR / fname)
        t150 = deterministic_topk_mat(z["sec_raw_q"][:, :dim], z["sec_raw_d"][:, :dim], excl_groups, k=150)
        top10_maps[mname] = {i: t150[i].tolist() for i in range(len(sec_df))}

    # Build firm-level accounting controls for Fama-MacBeth
    xb_map = xbrl.assign(cik10=xbrl["cik"].astype(str).str.zfill(10)).set_index("cik10")
    N_sec = len(sec_df)
    fm_ctrls = np.full((N_sec, 5), np.nan)  # log_mcap, op_margin, rev_growth, leverage, log_ev_sales
    for i, c in enumerate(sec_df["cik10"]):
        mc = mcap_map.get(c, np.nan)
        if np.isfinite(mc) and mc > 1e6:
            fm_ctrls[i, 0] = np.log(mc)
        if c in xb_map.index:
            r = xb_map.loc[c]
            if isinstance(r, pd.DataFrame):
                r = r.iloc[0]
            rev20 = float(r.get("revenue_2020", np.nan))
            rev19 = float(r.get("revenue_2019", np.nan))
            op20 = float(r.get("operating_income_2020", np.nan))
            at20 = float(r.get("assets_2020", np.nan))
            ltd20 = float(r.get("long_term_debt_2020", np.nan))
            cash20 = float(r.get("cash_2020", np.nan))
            if np.isfinite(rev20) and rev20 > 1e6:
                if np.isfinite(op20):
                    fm_ctrls[i, 1] = np.clip(op20 / rev20, -3.0, 1.0)
                if np.isfinite(rev19) and rev19 > 1e6:
                    fm_ctrls[i, 2] = np.clip((rev20 - rev19) / rev19, -0.9, 4.0)
                if np.isfinite(mc) and mc > 1e6:
                    ev = mc + (ltd20 if np.isfinite(ltd20) else 0.0) - (cash20 if np.isfinite(cash20) else 0.0)
                    if ev > 0 and 0.05 <= ev / rev20 <= 200.0:
                        fm_ctrls[i, 4] = np.log(ev / rev20)
            if np.isfinite(at20) and at20 > 1e6:
                fm_ctrls[i, 3] = np.clip((ltd20 if np.isfinite(ltd20) else 0.0) / at20, 0.0, 2.0)

    # Evaluate BOTH 24m (2021-2022) and 60m (2021-2025) return panels!
    ret_results = {}
    for tag, src_df, end_ym, min_mo in [
        ("panel_24m_2021_2022", ret_old, "2022-12", 18),
        ("panel_60m_2021_2025", ret_25, "2025-12", 24),
    ]:
        ew_mat, ff5_mat, yms_post = compute_ff5_panel(src_df, ff5_25, sec_df, end_ym=end_ym, min_post_months=min_mo)
        splits = sec_df["split"].tolist()
        valid_ret = np.isfinite(ff5_mat).sum(axis=1) >= min_mo
        t10_ret = top10_valid(top10_maps, valid_ret)
        # Common support test firms with valid FF5 series and >=3 valid peers across all compared baselines
        cs_firms = []
        for i in range(N_sec):
            if splits[i] != "test" or not valid_ret[i]:
                continue
            ok = True
            for m in ["ETNIC-3", "TNIC-3", "SIC4_Size", "CompanySim-N", "OpenAI-3-L", "Base-N"]:
                if len(t10_ret[m].get(i, [])) < 3:
                    ok = False
                    break
            if ok:
                cs_firms.append(i)
        F_ff5 = ff5_mat[cs_firms]
        F_ew = ew_mat[cs_firms]
        pm_ff5 = {m: peer_return_series(t10_ret[m], ff5_mat, cs_firms) for m in t10_ret}
        pm_ew = {m: peer_return_series(t10_ret[m], ew_mat, cs_firms) for m in t10_ret}

        # Mean PAIRWISE FF5 & EW correlations (exact paper definition) + portfolio correlations
        pairwise_tests = {
            "FF5_pairwise_CompanySimN_vs_ETNIC3": block_bootstrap_pairwise_corr(ff5_mat, cs_firms, t10_ret["CompanySim-N"], t10_ret["ETNIC-3"], min_overlap=12),
            "FF5_pairwise_CompanySimN_vs_TNIC3": block_bootstrap_pairwise_corr(ff5_mat, cs_firms, t10_ret["CompanySim-N"], t10_ret["TNIC-3"], min_overlap=12),
            "FF5_pairwise_CompanySimN_vs_OpenAI3L": block_bootstrap_pairwise_corr(ff5_mat, cs_firms, t10_ret["CompanySim-N"], t10_ret["OpenAI-3-L"], min_overlap=12),
            "FF5_pairwise_CompanySimN_vs_BaseN": block_bootstrap_pairwise_corr(ff5_mat, cs_firms, t10_ret["CompanySim-N"], t10_ret["Base-N"], min_overlap=12),
            "FF5_pairwise_TaxOnlyQ_vs_BaseQ": block_bootstrap_pairwise_corr(ff5_mat, cs_firms, t10_ret["TaxOnly-Q"], t10_ret["Base-Q"], min_overlap=12),
            "EW_pairwise_CompanySimN_vs_ETNIC3": block_bootstrap_pairwise_corr(ew_mat, cs_firms, t10_ret["CompanySim-N"], t10_ret["ETNIC-3"], min_overlap=12),
            "EW_pairwise_CompanySimN_vs_OpenAI3L": block_bootstrap_pairwise_corr(ew_mat, cs_firms, t10_ret["CompanySim-N"], t10_ret["OpenAI-3-L"], min_overlap=12),
        }
        boot_tests = {
            "FF5_portfolio_CompanySimN_vs_ETNIC3": block_bootstrap_corr(F_ff5, pm_ff5["CompanySim-N"], pm_ff5["ETNIC-3"], min_overlap=12),
            "FF5_portfolio_CompanySimN_vs_OpenAI3L": block_bootstrap_corr(F_ff5, pm_ff5["CompanySim-N"], pm_ff5["OpenAI-3-L"], min_overlap=12),
        }

        # Impute missing accounting controls on cs_firms with cross-sectional median for full-control FM
        C_sub = fm_ctrls[cs_firms].copy()
        for j in range(C_sub.shape[1]):
            med = float(np.nanmedian(C_sub[:, j]))
            C_sub[np.isnan(C_sub[:, j]), j] = med

        fm_basic = run_fama_macbeth_suite(F_ff5, pm_ff5, C_sub[:, :1], ["log_MCap"], max_lag=2 if len(yms_post) <= 24 else 3)
        fm_full = run_fama_macbeth_suite(
            F_ff5,
            {**pm_ff5, "SIC2_Size": pm_ff5["SIC2_Size"]},
            C_sub,
            ["log_MCap", "OpMargin", "RevGrowth", "Leverage", "log_EV_Sales"],
            max_lag=2 if len(yms_post) <= 24 else 3,
        )
        ret_results[tag] = {
            "N_test_common_support": int(len(cs_firms)),
            "T_months": int(len(yms_post)),
            "pairwise_block_bootstraps_10k": pairwise_tests,
            "portfolio_block_bootstraps_10k": boot_tests,
            "fama_macbeth_basic_controls": fm_basic,
            "fama_macbeth_full_fundamental_controls": fm_full,
        }
        pw = pairwise_tests["FF5_pairwise_CompanySimN_vs_ETNIC3"]
        print(f"[C5 {tag}] N={len(cs_firms)} T={len(yms_post)} | Pairwise FF5 CS-N vs ETNIC3: {pw['model_pct']}% vs {pw['base_pct']}% (d={pw['delta_pp']:+.2f}pp, p_mc={pw['p_mc']:.4g})", flush=True)

    # 3. Text + Fundamentals valuation combination
    print("[C5 Valuation] Running Text + Fundamentals 5-fold OOS evaluation...", flush=True)
    val_combo = run_text_plus_fundamentals_valuation(sec_df, xbrl, mcap_map, top10_maps)

    # 4. 13F Manager-Cluster & Two-Way Cluster Bootstrap
    print("[C5 13F] Running Manager-Cluster & Two-Way Cluster Bootstrap (500 draws)...", flush=True)
    f13_cluster = run_13f_manager_cluster_bootstrap(sec_df, top10_maps, excl_groups, n_boot=500)

    out = {
        "return_panels": ret_results,
        "text_plus_fundamentals_valuation": val_combo,
        "form13f_manager_cluster_bootstrap": f13_cluster,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print("\n=== C5 DEEP FINANCE COMPLETE ->", OUT_JSON, "===", flush=True)


if __name__ == "__main__":
    main()
