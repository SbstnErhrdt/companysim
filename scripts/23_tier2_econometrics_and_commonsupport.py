#!/usr/bin/env python3
"""Tier-2 Econometric, Common-Support, Factor-Residual & Robustness Audit Suite.

Directly addresses all empirical finance & NLP/IR reviewer critiques on cached embeddings
and public benchmark data (zero retraining required):
  1. Evaluates unadapted A0 models at 4,096d alongside 1,024d (eliminates cross-dim comparisons).
  2. Exact Common-Support comparisons across all models (SIC-4, SIC-4+Size, Size-Only, BM25,
     TNIC-3, ETNIC-3, A0, A1, A3, A5) + TNIC/ETNIC degree distributions & full-bucket SIC-4.
  3. B1 Econometric Upgrade:
     - Official Kenneth French FF5 monthly factors (2019-2022).
     - Firm-specific pre-formation betas (2019-2020, >=18 mos) -> FF3 & FF5 residualized 2021-2022 returns.
     - 2021 vs 2022 subperiod split.
     - Dependence-aware Calendar-Month Block Bootstrap (5,000 resamples, block=1 and circular block=3).
     - Monthly paired Delta-R^2_t time series (24 months: mean, paired t, Newey-West HAC t, win months).
     - Incremental multivariate Fama-MacBeth regression:
       r_{i,t} = a_t + b1*r_{SIC4,i,t} + b2*logMCap_i + b3*r_{ETNIC,i,t} + g*r_{A5,i,t} + e_{i,t}.
     - Yahoo Finance survivorship/attrition audit + >=6 months sensitivity.
  4. B2 XBRL Upgrade:
     - Exact held-out test N for every metric + common-support table.
     - Out-of-sample predictive R^2 (1 - SSE/SST), MdALE, MdAPE, paired bootstrap 95% CIs.
     - Non-financials only (excl. SIC 6000-6999) & profitable vs loss firms.
     - Incremental valuation value over SIC-4+Size and fundamentals regression.
  5. B5 13F Upgrade:
     - Exact common-support + Size-Matched & SIC-4+Size baselines + paired bootstrap CIs.
     - Active-specialist sensitivity excluding mega-broad (>500 and >250 stock) institutional managers.
  6. Anonymized Gemma->Gemma Shortcut Diagnostic (name- & geography-stripped profiles on B1/B2/B4/B5).
"""
from __future__ import annotations

import os

import io
import json
import math
import time
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse, stats
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import v_measure_score

# Import reusable helpers from script 15
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import importlib.util

spec15 = importlib.util.spec_from_file_location(
    "eval15", str(Path(__file__).resolve().parent / "15_eval_public_firm_benchmarks.py")
)
eval15 = importlib.util.module_from_spec(spec15)
spec15.loader.exec_module(eval15)

T18_ROOT = Path(os.environ.get("COMPANYSIM_DATA_ROOT", "."))
BENCH_DIR = T18_ROOT / "data/benchmarks"
PUB_DIR = T18_ROOT / "data/public_benchmarks"
RAW_IB = T18_ROOT / "data/raw/industrybench"
CACHE_DIR = T18_ROOT / "artifacts/public_firm_cache"
OUT_DIR = T18_ROOT / "artifacts/benchmarks/public_firms"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def fetch_ff5_monthly() -> pd.DataFrame:
    cache_csv = PUB_DIR / "ff5_monthly_factors.csv"
    if not cache_csv.exists():
        url = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_5_Factors_2x3_CSV.zip"
        req = urllib.request.Request(url, headers={"User-Agent": "CompanySim-Research/1.0"})
        data = urllib.request.urlopen(req, timeout=30).read()
        zf = zipfile.ZipFile(io.BytesIO(data))
        txt = zf.read(zf.namelist()[0]).decode("latin1")
        rows = []
        for line in txt.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 7 and len(parts[0]) == 6 and parts[0].isdigit():
                ym = f"{parts[0][:4]}-{parts[0][4:]}"
                rows.append({
                    "ym": ym,
                    "mktrf": float(parts[1]) / 100.0,
                    "smb": float(parts[2]) / 100.0,
                    "hml": float(parts[3]) / 100.0,
                    "rmw": float(parts[4]) / 100.0,
                    "cma": float(parts[5]) / 100.0,
                    "rf": float(parts[6]) / 100.0,
                })
            elif rows and line.strip().startswith("Annual"):
                break
        df = pd.DataFrame(rows)
        df.to_csv(cache_csv, index=False)
        return df
    return pd.read_csv(cache_csv)


def newey_west_t(x: np.ndarray, lags: int = 2) -> tuple[float, float, float]:
    """Mean, Newey-West HAC t-stat, two-sided p-value (t-dist df=T-1) for time series x."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    T = len(x)
    if T < 4:
        return float(np.mean(x)) if T else 0.0, 0.0, 1.0
    mu = float(np.mean(x))
    e = x - mu
    gamma0 = float(np.dot(e, e)) / T
    lrv = gamma0
    for l in range(1, min(lags, T - 1) + 1):
        w = 1.0 - l / (lags + 1.0)
        gl = float(np.dot(e[l:], e[:-l])) / T
        lrv += 2.0 * w * gl
    se = math.sqrt(max(lrv, 1e-18) / T)
    t_stat = mu / se if se > 0 else 0.0
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=T - 1))
    return mu, t_stat, p_val


def build_size_and_sic_size_sims(
    sec_df: pd.DataFrame, mcap_arr: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Build deterministic Size-only and SIC-4+Size similarity matrices."""
    n = len(sec_df)
    log_mc = np.where(np.isfinite(mcap_arr) & (mcap_arr > 0), np.log(mcap_arr), np.nan)
    sic4 = sec_df["sic4"].fillna("").astype(str).values
    sic3 = sec_df["sic3"].fillna("").astype(str).values

    # Size-only similarity: -|log_mc_i - log_mc_j| (valid when both finite)
    diff = np.abs(log_mc[:, None] - log_mc[None, :])
    size_sim = np.where(np.isfinite(diff), -diff, -1e6).astype(np.float32)

    # SIC-4 + Size: +100 if same SIC-4 (non-empty), +50 if same SIC-3, minus |log_mc diff|
    # (Falls back cleanly to SIC-3 then size if <10 firms in SIC-4, or strict SIC-4+Size when min_score=50)
    same4 = (sic4[:, None] == sic4[None, :]) & (sic4[:, None] != "")
    same3 = (sic3[:, None] == sic3[None, :]) & (sic3[:, None] != "")
    size_term = np.where(np.isfinite(diff), -np.minimum(diff, 20.0), -25.0)
    sic_size_sim = (same4.astype(np.float32) * 100.0 + same3.astype(np.float32) * 30.0 + size_term).astype(np.float32)
    return size_sim, sic_size_sim


def build_factor_residual_returns(
    sec_df: pd.DataFrame, ff5_df: pd.DataFrame
) -> dict[str, Any]:
    """Build 2021-2022 raw, EW-demeaned, FF3-residual, and FF5-residual monthly return matrices."""
    n = len(sec_df)
    cik_to_idx = {c: i for i, c in enumerate(sec_df["cik"])}
    ret_df = pd.read_parquet(PUB_DIR / "sec_monthly_returns_2019_2022.parquet")

    months_pre = [f"{yr}-{m:02d}" for yr in (2019, 2020) for m in range(1, 13)]
    months_post = [f"{yr}-{m:02d}" for yr in (2021, 2022) for m in range(1, 13)]
    all_months = months_pre + months_post
    ym_to_t = {ym: t for t, ym in enumerate(all_months)}

    full_ret = np.full((n, len(all_months)), np.nan, dtype=np.float64)
    sub = ret_df[ret_df["ym"].isin(ym_to_t) & ret_df["ret"].notna()]
    for ck, ym, rv in zip(sub["cik"], sub["ym"], sub["ret"]):
        i = cik_to_idx.get(ck)
        if i is not None:
            full_ret[i, ym_to_t[ym]] = float(rv)

    # Winsorize monthly cross-sections at [1%, 99%]
    for t in range(len(all_months)):
        col = full_ret[:, t]
        ok = np.isfinite(col)
        if ok.sum() > 20:
            lo, hi = np.quantile(col[ok], [0.01, 0.99])
            full_ret[:, t] = np.clip(col, lo, hi)

    ff_map = ff5_df.set_index("ym")
    F_all = np.zeros((len(all_months), 6), dtype=np.float64)  # mktrf, smb, hml, rmw, cma, rf
    for t, ym in enumerate(all_months):
        row = ff_map.loc[ym]
        F_all[t] = [row["mktrf"], row["smb"], row["hml"], row["rmw"], row["cma"], row["rf"]]

    ret_pre = full_ret[:, :24]
    ret_post = full_ret[:, 24:]
    F_pre = F_all[:24]
    F_post = F_all[24:]

    # EW-demeaned (exact B1 paper spec)
    ew_post = np.full_like(ret_post, np.nan)
    for t in range(24):
        col = ret_post[:, t]
        if np.isfinite(col).sum() > 20:
            ew_post[:, t] = col - float(np.nanmean(col))

    # Firm-specific pre-formation (2019-2020) OLS betas -> 2021-2022 FF3 and FF5 residuals
    ff3_res_post = np.full_like(ret_post, np.nan)
    ff5_res_post = np.full_like(ret_post, np.nan)
    # Also compute in-window FF5 residuals (2021-2022) for sensitivity
    ff5_inwin_post = np.full_like(ret_post, np.nan)

    n_pre_valid = 0
    for i in range(n):
        y_pre = ret_pre[i] - F_pre[:, 5]  # excess over Rf
        ok_pre = np.isfinite(y_pre)
        y_post = ret_post[i] - F_post[:, 5]
        ok_post = np.isfinite(y_post)
        if ok_pre.sum() >= 18 and ok_post.sum() >= 6:
            n_pre_valid += 1
            # FF3: intercept + mktrf, smb, hml (ridge tiny 1e-4 for stability)
            X3 = np.column_stack([np.ones(ok_pre.sum()), F_pre[ok_pre, :3]])
            b3 = np.linalg.lstsq(X3, y_pre[ok_pre], rcond=None)[0]
            # Clip extreme betas [-3, 4] to guard against noisy microcap estimates
            b3[1:] = np.clip(b3[1:], -3.0, 4.0)
            pred3 = F_post[:, :3] @ b3[1:]
            ff3_res_post[i] = y_post - pred3

            # FF5: intercept + mktrf, smb, hml, rmw, cma (light ridge lambda=0.01 on slopes)
            X5 = np.column_stack([np.ones(ok_pre.sum()), F_pre[ok_pre, :5]])
            reg = np.diag([0.0, 0.005, 0.005, 0.005, 0.005, 0.005])
            b5 = np.linalg.solve(X5.T @ X5 + reg, X5.T @ y_pre[ok_pre])
            b5[1:] = np.clip(b5[1:], -3.0, 4.0)
            pred5 = F_post[:, :5] @ b5[1:]
            ff5_res_post[i] = y_post - pred5

        if ok_post.sum() >= 18:
            X5p = np.column_stack([np.ones(ok_post.sum()), F_post[ok_post, :5]])
            b5p = np.linalg.lstsq(X5p, y_post[ok_post], rcond=None)[0]
            ff5_inwin_post[i, ok_post] = y_post[ok_post] - X5p @ b5p

    return {
        "ret_post": ret_post,
        "ew_post": ew_post,
        "ff3_post": ff3_res_post,
        "ff5_post": ff5_res_post,
        "ff5_inwin_post": ff5_inwin_post,
        "has_ret_18": np.isfinite(ret_post).sum(axis=1) >= 18,
        "has_ret_6": np.isfinite(ret_post).sum(axis=1) >= 6,
        "has_ff_pre": np.isfinite(ff5_res_post).sum(axis=1) >= 18,
        "n_pre_valid": n_pre_valid,
        "months_post": months_post,
    }


def compute_pairwise_corr_panel(
    nb_map: dict[int, list[int]], R: np.ndarray, month_idx: np.ndarray | None = None, min_obs: int = 12
) -> dict[int, float]:
    """Return firm_idx -> mean pairwise correlation with its peers on selected months."""
    Rm = R if month_idx is None else R[:, month_idx]
    out: dict[int, float] = {}
    for qi, peers in nb_map.items():
        if not peers:
            continue
        x = Rm[qi]
        cs = []
        for pi in peers:
            y = Rm[pi]
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() >= min_obs:
                xv, yv = x[ok], y[ok]
                sx, sy = xv.std(), yv.std()
                if sx > 1e-8 and sy > 1e-8:
                    cs.append(float(np.corrcoef(xv, yv)[0, 1]))
        if cs:
            out[qi] = float(np.mean(cs))
    return out


def calendar_block_bootstrap_corr_diff(
    nb_a: dict[int, list[int]],
    nb_b: dict[int, list[int]],
    R: np.ndarray,
    common_q: list[int],
    n_boot: int = 3000,
    block_len: int = 1,
    seed: int = 42,
) -> dict[str, Any]:
    """Dependence-aware calendar-month block bootstrap across the 24-month panel.

    Resamples calendar months jointly across all stocks (preserving exact cross-sectional
    peer-overlap and common-shock correlation structure!) and recomputes mean_i corr(i, peers_i).
    """
    T = R.shape[1]
    rng = np.random.default_rng(seed)

    # Pre-build index arrays of (qi, pi) pairs for model A and model B
    def pack_pairs(nb: dict[int, list[int]]):
        q_ids, p_ids, firm_pos = [], [], []
        for pos, qi in enumerate(common_q):
            for pi in nb[qi]:
                q_ids.append(qi)
                p_ids.append(pi)
                firm_pos.append(pos)
        return np.array(q_ids, dtype=np.int32), np.array(p_ids, dtype=np.int32), np.array(firm_pos, dtype=np.int32)

    qa, pa, fa = pack_pairs(nb_a)
    qb, pb, fb = pack_pairs(nb_b)
    n_firms = len(common_q)

    def fast_mean_corr(X: np.ndarray, q_idx: np.ndarray, p_idx: np.ndarray, f_pos: np.ndarray) -> float:
        # Vectorized Pearson correlation over all (q, p) pairs with NaN handling
        A = X[q_idx]  # (P, T)
        B = X[p_idx]  # (P, T)
        ok = np.isfinite(A) & np.isfinite(B)
        cnt = ok.sum(axis=1)
        A0 = np.where(ok, A, 0.0)
        B0 = np.where(ok, B, 0.0)
        denom_cnt = np.maximum(cnt, 1)
        ma = A0.sum(axis=1, keepdims=True) / denom_cnt[:, None]
        mb = B0.sum(axis=1, keepdims=True) / denom_cnt[:, None]
        da = np.where(ok, A0 - ma, 0.0)
        db = np.where(ok, B0 - mb, 0.0)
        va = (da * da).sum(axis=1)
        vb = (db * db).sum(axis=1)
        cov = (da * db).sum(axis=1)
        valid = (cnt >= 10) & (va > 1e-12) & (vb > 1e-12)
        corrs = np.where(valid, cov / np.sqrt(np.maximum(va * vb, 1e-24)), 0.0)
        # Average per focal firm, then across focal firms
        f_sum = np.bincount(f_pos, weights=corrs, minlength=n_firms)
        f_cnt = np.bincount(f_pos, weights=valid.astype(np.float64), minlength=n_firms)
        ok_f = f_cnt > 0
        return float(np.mean(f_sum[ok_f] / f_cnt[ok_f])) if ok_f.any() else 0.0

    obs_a = fast_mean_corr(R, qa, pa, fa)
    obs_b = fast_mean_corr(R, qb, pb, fb)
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
        diffs[b] = fast_mean_corr(Rb, qa, pa, fa) - fast_mean_corr(Rb, qb, pb, fb)

    lo, hi = np.quantile(diffs, [0.025, 0.975])
    # Two-sided bootstrap p-value
    p_boot = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))
    se_boot = float(np.std(diffs, ddof=1))
    return {
        "n_firms": n_firms,
        "mean_a": round(100.0 * obs_a, 2),
        "mean_b": round(100.0 * obs_b, 2),
        "diff": round(100.0 * obs_diff, 2),
        "boot_se": round(100.0 * se_boot, 2),
        "ci95": [round(100.0 * float(lo), 2), round(100.0 * float(hi), 2)],
        "p_boot_2s": round(p_boot, 5),
        "block_len": block_len,
    }


def monthly_r2_series(nb_map: dict[int, list[int]], R: np.ndarray, q_list: list[int]) -> np.ndarray:
    T = R.shape[1]
    out = np.full(T, np.nan, dtype=np.float64)
    for t in range(T):
        ys, xs = [], []
        for qi in q_list:
            yv = R[qi, t]
            pv = R[nb_map[qi], t]
            pv = pv[np.isfinite(pv)]
            if np.isfinite(yv) and len(pv) >= 3:
                ys.append(float(yv))
                xs.append(float(np.mean(pv)))
        if len(ys) >= 50:
            c = np.corrcoef(xs, ys)[0, 1]
            if np.isfinite(c):
                out[t] = float(c * c)
    return out


def incremental_fm_regression(
    R: np.ndarray,
    q_list: list[int],
    nb_sic4: dict[int, list[int]],
    nb_etnic: dict[int, list[int]],
    nb_a5: dict[int, list[int]],
    log_mcap: np.ndarray,
) -> dict[str, Any]:
    """Monthly cross-sectional regression testing incremental explanatory power of A5
    controlling simultaneously for SIC-4 peer return, log(MCap), and ETNIC-3 peer return!"""
    T = R.shape[1]
    r2_base_list, r2_full_list, r2_etnic_only, r2_a5_only = [], [], [], []
    r2_sic_size_list, r2_sic_size_etnic, r2_sic_size_a5 = [], [], []
    gamma_a5, gamma_etnic, gamma_sic4 = [], [], []
    n_obs_list = []

    for t in range(T):
        rows = []
        for qi in q_list:
            y = R[qi, t]
            lm = log_mcap[qi]
            if not (np.isfinite(y) and np.isfinite(lm)):
                continue
            p_s = R[nb_sic4[qi], t]
            p_s = p_s[np.isfinite(p_s)]
            p_e = R[nb_etnic[qi], t]
            p_e = p_e[np.isfinite(p_e)]
            p_a = R[nb_a5[qi], t]
            p_a = p_a[np.isfinite(p_a)]
            if len(p_s) >= 3 and len(p_e) >= 3 and len(p_a) >= 3:
                rows.append((float(y), float(np.mean(p_s)), float(lm), float(np.mean(p_e)), float(np.mean(p_a))))
        if len(rows) < 50:
            continue
        arr = np.array(rows, dtype=np.float64)
        n_obs_list.append(len(rows))
        y = arr[:, 0]
        x_sic, x_sz, x_et, x_a5 = arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4]
        sst = float(np.sum((y - y.mean()) ** 2))
        if sst <= 1e-12:
            continue

        def ols_r2_beta(X: np.ndarray):
            Xd = np.column_stack([np.ones(len(y)), X])
            b = np.linalg.lstsq(Xd, y, rcond=None)[0]
            sse = float(np.sum((y - Xd @ b) ** 2))
            return 1.0 - sse / sst, b

        r_ss, _ = ols_r2_beta(np.column_stack([x_sic, x_sz]))
        r_sse, _ = ols_r2_beta(np.column_stack([x_sic, x_sz, x_et]))
        r_ssa, _ = ols_r2_beta(np.column_stack([x_sic, x_sz, x_a5]))
        r_full, b_full = ols_r2_beta(np.column_stack([x_sic, x_sz, x_et, x_a5]))
        r_e1, _ = ols_r2_beta(x_et[:, None])
        r_a1, _ = ols_r2_beta(x_a5[:, None])

        r2_sic_size_list.append(r_ss)
        r2_sic_size_etnic.append(r_sse)
        r2_sic_size_a5.append(r_ssa)
        r2_base_list.append(r_sse)
        r2_full_list.append(r_full)
        r2_etnic_only.append(r_e1)
        r2_a5_only.append(r_a1)
        gamma_sic4.append(float(b_full[1]))
        gamma_etnic.append(float(b_full[3]))
        gamma_a5.append(float(b_full[4]))

    dr2_add_a5_over_etnic = np.array(r2_full_list) - np.array(r2_base_list)
    dr2_a5_vs_etnic_over_ss = np.array(r2_sic_size_a5) - np.array(r2_sic_size_etnic)
    m_da5, t_da5, p_da5 = newey_west_t(dr2_add_a5_over_etnic, lags=2)
    m_cmp, t_cmp, p_cmp = newey_west_t(dr2_a5_vs_etnic_over_ss, lags=2)
    m_ga5, t_ga5, p_ga5 = newey_west_t(np.array(gamma_a5), lags=2)
    m_get, t_get, p_get = newey_west_t(np.array(gamma_etnic), lags=2)
    m_gsic, t_gsic, p_gsic = newey_west_t(np.array(gamma_sic4), lags=2)

    return {
        "n_months": len(n_obs_list),
        "mean_n_firms_per_month": round(float(np.mean(n_obs_list)), 1),
        "R2_SIC4_Size": round(100.0 * float(np.mean(r2_sic_size_list)), 2),
        "R2_SIC4_Size_ETNIC3": round(100.0 * float(np.mean(r2_sic_size_etnic)), 2),
        "R2_SIC4_Size_A5": round(100.0 * float(np.mean(r2_sic_size_a5)), 2),
        "R2_Full_All": round(100.0 * float(np.mean(r2_full_list)), 2),
        "delta_R2_adding_A5_to_SIC4_Size_ETNIC3": {
            "mean_pp": round(100.0 * m_da5, 2),
            "nw_t": round(t_da5, 2),
            "p_val": round(p_da5, 6),
        },
        "delta_R2_A5_minus_ETNIC3_given_SIC4_Size": {
            "mean_pp": round(100.0 * m_cmp, 2),
            "nw_t": round(t_cmp, 2),
            "p_val": round(p_cmp, 6),
            "months_a5_wins": int((dr2_a5_vs_etnic_over_ss > 0).sum()),
        },
        "horse_race_slopes_FM": {
            "gamma_A5": {"mean": round(m_ga5, 3), "nw_t": round(t_ga5, 2), "p_val": round(p_ga5, 6)},
            "gamma_ETNIC3": {"mean": round(m_get, 3), "nw_t": round(t_get, 2), "p_val": round(p_get, 6)},
            "gamma_SIC4": {"mean": round(m_gsic, 3), "nw_t": round(t_gsic, 2), "p_val": round(p_gsic, 6)},
        },
    }


def paired_boot_diff(a: np.ndarray, b: np.ndarray, fn, n_boot: int = 5000, seed: int = 42) -> dict[str, Any]:
    """Paired bootstrap of fn(a) - fn(b) over matched firms."""
    rng = np.random.default_rng(seed)
    n = len(a)
    va = float(fn(a))
    vb = float(fn(b))
    obs = va - vb
    diffs = np.empty(n_boot, dtype=np.float64)
    for k in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[k] = float(fn(a[idx])) - float(fn(b[idx]))
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    p = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))
    return {
        "n": n,
        "a": round(100.0 * va, 2),
        "b": round(100.0 * vb, 2),
        "diff": round(100.0 * obs, 2),
        "ci95": [round(100.0 * float(lo), 2), round(100.0 * float(hi), 2)],
        "p_boot_2s": round(p, 5),
    }


def main() -> None:
    t0 = time.time()
    print("=== TIER-2 ECONOMETRICS, COMMON-SUPPORT & ROBUSTNESS AUDIT ===", flush=True)
    sec_df = pd.read_parquet(BENCH_DIR / "eval_sec_corpus.parquet")
    n = len(sec_df)
    ciks = sec_df["cik"].tolist()
    cik_to_idx = {c: i for i, c in enumerate(ciks)}
    sic4 = sec_df["sic4"].fillna("").astype(str).values
    sic3 = sec_df["sic3"].fillna("").astype(str).values
    groups = sec_df["corporate_group_id"].fillna("").astype(str).values
    splits = sec_df["split"].values
    test_idx = np.flatnonzero(splits == "test")

    # 1) Returns + FF5 + MarketCap + XBRL
    ff5_df = fetch_ff5_monthly()
    ret_bundle = build_factor_residual_returns(sec_df, ff5_df)
    ret_mat, ex_ret_mat, has_ret_mask, fund_metrics = eval15.prepare_returns_and_fundamentals(sec_df)

    # Extract Dec-2020 market cap & profitability/financial flags for Size baselines & subsamples
    ret_df_raw = pd.read_parquet(PUB_DIR / "sec_monthly_returns_2019_2022.parquet")
    dec20_price: dict[str, float] = {}
    for target_ym in ("2020-12", "2021-01", "2020-11"):
        p_sub = ret_df_raw[(ret_df_raw["ym"] == target_ym) & (ret_df_raw["raw_close"] > 0)]
        for ck, pr in zip(p_sub["cik"], p_sub["raw_close"]):
            if ck not in dec20_price:
                dec20_price[ck] = float(pr)
    xbrl = pd.read_parquet(PUB_DIR / "sec_xbrl_fundamentals.parquet").set_index("cik")
    mcap_arr = np.full(n, np.nan, dtype=np.float64)
    assets_arr = np.full(n, np.nan, dtype=np.float64)
    is_profitable = np.full(n, np.nan, dtype=np.float64)
    is_financial = np.array([s.startswith("6") for s in sic4], dtype=bool)
    for i, ck in enumerate(ciks):
        if ck in xbrl.index:
            r = xbrl.loc[ck]
            sh = r.get("shares_2020")
            pr = dec20_price.get(ck)
            if pr and pd.notna(sh) and sh > 1e4:
                mc = float(pr) * float(sh)
                if mc > 1e6:
                    mcap_arr[i] = mc
            at = r.get("assets_2020")
            if pd.notna(at) and at > 0:
                assets_arr[i] = float(at)
            ni = r.get("net_income_2020")
            if pd.notna(ni):
                is_profitable[i] = 1.0 if float(ni) > 0 else 0.0
    log_mcap = np.where(np.isfinite(mcap_arr) & (mcap_arr > 0), np.log(mcap_arr), np.nan)

    # Yahoo Finance Attrition Audit
    n_months_post = np.isfinite(ret_bundle["ret_post"]).sum(axis=1)
    attrition_audit = {
        "total_sec_firms": n,
        "firms_with_0_post_months": int((n_months_post == 0).sum()),
        "firms_with_1_to_17_post_months": int(((n_months_post >= 1) & (n_months_post < 18)).sum()),
        "firms_with_ge18_post_months": int((n_months_post >= 18).sum()),
        "firms_with_ge6_post_months": int((n_months_post >= 6).sum()),
        "median_assets_M_retained_ge18": round(float(np.nanmedian(assets_arr[n_months_post >= 18])) / 1e6, 1),
        "median_assets_M_dropped_lt18": round(float(np.nanmedian(assets_arr[n_months_post < 18])) / 1e6, 1),
        "median_assets_M_partial_1_17": round(float(np.nanmedian(assets_arr[(n_months_post >= 1) & (n_months_post < 18)])) / 1e6, 1),
        "test_firms_total": int(len(test_idx)),
        "test_firms_ge18": int((n_months_post[test_idx] >= 18).sum()),
        "test_firms_ge6": int((n_months_post[test_idx] >= 6).sum()),
        "firms_with_ff5_pre_betas": int(ret_bundle["has_ff_pre"].sum()),
        "test_firms_with_ff5_pre_betas": int(ret_bundle["has_ff_pre"][test_idx].sum()),
    }
    print("\n[Yahoo Attrition Audit]", json.dumps(attrition_audit), flush=True)

    # 2) Build similarity matrices for all baselines & neural models
    hp_tnic_mat, hp_tnic_cov = eval15.build_hp_matrix(PUB_DIR / "hp_tnic3_2020.parquet", cik_to_idx, n)
    hp_etnic_mat, hp_etnic_cov = eval15.build_hp_matrix(PUB_DIR / "hp_etnic3_2020.parquet", cik_to_idx, n)
    hp_both_cov = hp_tnic_cov & hp_etnic_cov
    test_hp_idx = np.array([int(i) for i in test_idx if int(i) in hp_both_cov], dtype=np.int32)

    sic4_sim = (sic4[:, None] == sic4[None, :]).astype(np.float32) * 2.0 - 1.0
    sic4_sim[sic4 == "", :] = -1.0
    sic4_sim[:, sic4 == ""] = -1.0
    size_sim, sic_size_sim = build_size_and_sic_size_sims(sec_df, mcap_arr)
    bm25_sim = eval15.build_bm25_similarity(sec_df["raw_text"].fillna("").astype(str).tolist())

    # Load cached neural models (including A0 at 4096d and Gemma->Gemma!)
    npz_keys = ["A0_qwen3_8b", "A0_nemotron3_8b", "A1_qwen3_8b_tax", "A3_qwen3_8b", "A5_nemotron3_8b", "bge_m3", "finlang_investopedia"]
    loaded = {k: np.load(CACHE_DIR / f"{k}.npz") for k in npz_keys}

    sim_models: dict[str, tuple[np.ndarray, float | None]] = {
        "SIC-4 (exact)": (sic4_sim, 0.0),
        "Size-Matched": (size_sim, -1e5),
        "SIC-4 + Size": (sic_size_sim, 50.0),  # strict same SIC-4 ranked by size!
        "SIC-4/3 + Size (full)": (sic_size_sim, -1e5),  # falls back if <10 in SIC-4
        "BM25 (Okapi 10-K)": (bm25_sim, None),
        "HP TNIC-3": (hp_tnic_mat, 0.0),
        "HP ETNIC-3": (hp_etnic_mat, 0.0),
    }

    for label, key, dim in [
        ("A0 Qwen3 (1024d)", "A0_qwen3_8b", 1024),
        ("A0 Qwen3 (4096d)", "A0_qwen3_8b", 4096),
        ("A0 Nemo3 (1024d)", "A0_nemotron3_8b", 1024),
        ("A0 Nemo3 (4096d)", "A0_nemotron3_8b", 4096),
        ("A1 Qwen3-TaxOnly (1024d)", "A1_qwen3_8b_tax", 1024),
        ("A3 CompanySim-Qwen3 (1024d)", "A3_qwen3_8b", 1024),
        ("A3 CompanySim-Qwen3 (4096d)", "A3_qwen3_8b", 4096),
        ("A5 CompanySim-Nemo3 (512d)", "A5_nemotron3_8b", 512),
        ("A5 CompanySim-Nemo3 (1024d)", "A5_nemotron3_8b", 1024),
        ("A5 CompanySim-Nemo3 (4096d)", "A5_nemotron3_8b", 4096),
    ]:
        z = loaded[key]
        sim_models[label] = ((eval15.slice_norm(z["sec_raw_q"], dim) @ eval15.slice_norm(z["sec_raw_d"], dim).T).astype(np.float32), None)

    # Anonymized Gemma->Gemma (symmetric sec_gemma_q @ sec_gemma_q.T at 1024d)
    for label, key in [
        ("A0 Qwen3 Gemma->Gemma (1024d)", "A0_qwen3_8b"),
        ("A0 Nemo3 Gemma->Gemma (1024d)", "A0_nemotron3_8b"),
        ("A1 TaxOnly Gemma->Gemma (1024d)", "A1_qwen3_8b_tax"),
        ("A3 CompanySim-Qwen3 Gemma->Gemma (1024d)", "A3_qwen3_8b"),
        ("A5 CompanySim-Nemo3 Gemma->Gemma (1024d)", "A5_nemotron3_8b"),
    ]:
        G = eval15.slice_norm(loaded[key]["sec_gemma_q"], 1024)
        sim_models[label] = ((G @ G.T).astype(np.float32), None)

    report: dict[str, Any] = {"attrition_audit": attrition_audit}

    # =========================================================================
    # SECTION A: A0 AT 4096d ON EXTERNAL BENCHMARKS (FinMTEB, IndustryBench, S&P 500)
    # =========================================================================
    print("\n=== A: A0 AT 4096d ON EXTERNAL BENCHMARKS ===", flush=True)
    wdf = pd.read_parquet(PUB_DIR / "wikicompany2industry.parquet")
    wiki_texts = pd.read_parquet(CACHE_DIR / "index_wikicompany.parquet")["text"].tolist()
    ib_uniq_q = pd.read_parquet(CACHE_DIR / "index_ib_queries.parquet")["text"].tolist()
    ib_q_text_to_i = {t: i for i, t in enumerate(ib_uniq_q)}
    sp500 = pd.read_parquet(PUB_DIR / "sp500_gics.parquet")
    sp500 = sp500[sp500["in_sec_10k"]].drop_duplicates(subset=["cik"])
    sp500_idx = np.array([cik_to_idx[c] for c in sp500["cik"]], dtype=np.int32)
    gics_sector = np.full(n, "", dtype=object)
    gics_sub = np.full(n, "", dtype=object)
    for row in sp500.itertuples(index=False):
        ii = cik_to_idx[row.cik]
        gics_sector[ii] = row.gics_sector
        gics_sub[ii] = row.gics_sub_industry
    sp500_test_only = np.array([i for i in sp500_idx if splits[i] == "test"], dtype=np.int32)
    sp500_valtest = np.array([i for i in sp500_idx if splits[i] in ("val", "test")], dtype=np.int32)

    a0_4096_ext: dict[str, Any] = {}
    for label, key, dim in [
        ("A0 Qwen3 (1024d)", "A0_qwen3_8b", 1024),
        ("A0 Qwen3 (4096d)", "A0_qwen3_8b", 4096),
        ("A0 Nemo3 (1024d)", "A0_nemotron3_8b", 1024),
        ("A0 Nemo3 (4096d)", "A0_nemotron3_8b", 4096),
        ("A1 Qwen3-TaxOnly (1024d)", "A1_qwen3_8b_tax", 1024),
        ("A3 CompanySim-Qwen3 (1024d)", "A3_qwen3_8b", 1024),
        ("A3 CompanySim-Qwen3 (4096d)", "A3_qwen3_8b", 4096),
        ("A5 CompanySim-Nemo3 (1024d)", "A5_nemotron3_8b", 1024),
        ("A5 CompanySim-Nemo3 (4096d)", "A5_nemotron3_8b", 4096),
    ]:
        z = loaded[key]
        sm = sim_models[label][0]
        entry = {
            "sp500_all": eval15.eval_b6_sp500_gics(sm, sp500_idx, gics_sector, gics_sub),
            "sp500_test_only": eval15.eval_b6_sp500_gics(sm, sp500_idx, gics_sector, gics_sub, query_subset=sp500_test_only),
            "sp500_valtest": eval15.eval_b6_sp500_gics(sm, sp500_idx, gics_sector, gics_sub, query_subset=sp500_valtest),
        }
        if label.startswith("A0") and dim == 4096:
            entry["finmteb"] = eval15.eval_b6_wikicompany(eval15.slice_norm(z["wiki_emb"], dim), wiki_texts, wdf)
            entry["ib_naics6"] = eval15.eval_b6_industrybench(
                eval15.slice_norm(z["ib_uniq_q"], dim), eval15.slice_norm(z["ib_naics_c"], dim), ib_q_text_to_i, RAW_IB / "naics-l6-graded"
            )
            entry["ib_sic4"] = eval15.eval_b6_industrybench(
                eval15.slice_norm(z["ib_uniq_q"], dim), eval15.slice_norm(z["ib_sic_c"], dim), ib_q_text_to_i, RAW_IB / "sic-l4-graded"
            )
        a0_4096_ext[label] = entry
        print(
            f"  {label:30s} | SP500 all Sub1NN={entry['sp500_all']['GICS_SubInd_1NN']:5.2f} "
            f"test_only(N={len(sp500_test_only)}) Sec1NN={entry['sp500_test_only']['GICS_Sector_1NN']:5.2f} "
            f"Sub1NN={entry['sp500_test_only']['GICS_SubInd_1NN']:5.2f} SubNDCG={entry['sp500_test_only']['GICS_SubInd_NDCG@10']:5.2f}"
            + (f" | FinMTEB={entry['finmteb']['V_measure']:5.2f} IB_N6={entry['ib_naics6']['NDCG@10_graded']:5.2f} IB_S4={entry['ib_sic4']['NDCG@10_graded']:5.2f}" if "finmteb" in entry else ""),
            flush=True,
        )
    report["external_and_sp500_strict_test"] = a0_4096_ext

    # =========================================================================
    # SECTION B: B1 RETURN COMOVEMENT — COMMON SUPPORT, FF3/FF5, 2021 vs 2022, BLOCK BOOTSTRAP, INCREMENTAL FM
    # =========================================================================
    print("\n=== B: B1 ECONOMETRIC UPGRADE (COMMON SUPPORT, FF3/FF5, 2021 vs 2022, BLOCK BOOTSTRAP) ===", flush=True)
    q_ret_hp = test_hp_idx[has_ret_mask[test_hp_idx]]
    # Precompute Top-10 neighbors on return-valid universe for every model
    nb10_ret: dict[str, dict[int, list[int]]] = {}
    degree_stats: dict[str, Any] = {}
    for mname, (smat, smin) in sim_models.items():
        ms = -1e8 if smin is None else smin
        nb = eval15.get_topk_neighbors(smat, q_ret_hp, has_ret_mask, groups, k=10, min_score=ms)
        nb10_ret[mname] = nb
        if mname in ("SIC-4 (exact)", "SIC-4 + Size", "HP TNIC-3", "HP ETNIC-3"):
            # Count total eligible peers (not capped at 10) for degree distribution
            cand_idx = np.flatnonzero(has_ret_mask)
            degs = []
            for qi in q_ret_hp:
                sc = smat[qi, cand_idx]
                ok = (cand_idx != qi) & (groups[cand_idx] != groups[qi]) & (sc > ms)
                degs.append(int(ok.sum()))
            degs_a = np.array(degs)
            degree_stats[mname] = {
                "n_focal": len(degs_a),
                "median_deg": float(np.median(degs_a)),
                "p25_deg": float(np.quantile(degs_a, 0.25)),
                "p75_deg": float(np.quantile(degs_a, 0.75)),
                "pct_lt_10": round(100.0 * float(np.mean(degs_a < 10)), 1),
                "pct_lt_3": round(100.0 * float(np.mean(degs_a < 3)), 1),
                "n_ge_3": int((degs_a >= 3).sum()),
                "n_ge_1": int((degs_a >= 1).sum()),
            }
    print("  [B1 Degree Distributions]", json.dumps(degree_stats), flush=True)
    report["b1_degree_distributions"] = degree_stats

    # Exact Common-Support firms: firms in q_ret_hp where SIC-4, SIC-4+Size, TNIC-3, ETNIC-3 ALL have >=3 return-valid peers!
    common_b1_q = sorted([
        int(qi) for qi in q_ret_hp
        if len(nb10_ret["SIC-4 (exact)"][int(qi)]) >= 3
        and len(nb10_ret["SIC-4 + Size"][int(qi)]) >= 3
        and len(nb10_ret["HP TNIC-3"][int(qi)]) >= 3
        and len(nb10_ret["HP ETNIC-3"][int(qi)]) >= 3
    ])
    # Also exact FF5 common-support (pre-formation betas available)
    common_b1_ff_q = [qi for qi in common_b1_q if ret_bundle["has_ff_pre"][qi]]
    print(f"  [B1 Exact Common-Support] N={len(common_b1_q)} (out of {len(q_ret_hp)} HP-ret test firms) | FF5-valid N={len(common_b1_ff_q)}", flush=True)

    # Full-bucket SIC-4 neighbors (all same-SIC-4 return-valid firms, not capped at 10!)
    nb_sic4_full: dict[int, list[int]] = {}
    cand_ret_idx = np.flatnonzero(has_ret_mask)
    for qi in q_ret_hp:
        qs = sic4[qi]
        if qs == "":
            nb_sic4_full[int(qi)] = []
        else:
            ok = (cand_ret_idx != qi) & (groups[cand_ret_idx] != groups[qi]) & (sic4[cand_ret_idx] == qs)
            nb_sic4_full[int(qi)] = [int(x) for x in cand_ret_idx[ok]]

    # Native-degree TNIC-3 & ETNIC-3 (all edges > 0, uncapped!)
    nb_tnic_native: dict[int, list[int]] = {}
    nb_etnic_native: dict[int, list[int]] = {}
    for qi in q_ret_hp:
        ok_t = (cand_ret_idx != qi) & (groups[cand_ret_idx] != groups[qi]) & (hp_tnic_mat[qi, cand_ret_idx] > 0)
        nb_tnic_native[int(qi)] = [int(x) for x in cand_ret_idx[ok_t]]
        ok_e = (cand_ret_idx != qi) & (groups[cand_ret_idx] != groups[qi]) & (hp_etnic_mat[qi, cand_ret_idx] > 0)
        nb_etnic_native[int(qi)] = [int(x) for x in cand_ret_idx[ok_e]]

    b1_eval_sets: dict[str, dict[int, list[int]]] = {
        "SIC-4 (Top-10)": nb10_ret["SIC-4 (exact)"],
        "SIC-4 (Full Bucket)": nb_sic4_full,
        "Size-Matched": nb10_ret["Size-Matched"],
        "SIC-4 + Size": nb10_ret["SIC-4 + Size"],
        "BM25": nb10_ret["BM25 (Okapi 10-K)"],
        "HP TNIC-3 (Top-10)": nb10_ret["HP TNIC-3"],
        "HP TNIC-3 (Native)": nb_tnic_native,
        "HP ETNIC-3 (Top-10)": nb10_ret["HP ETNIC-3"],
        "HP ETNIC-3 (Native)": nb_etnic_native,
        "A0 Qwen3 (1024d)": nb10_ret["A0 Qwen3 (1024d)"],
        "A0 Qwen3 (4096d)": nb10_ret["A0 Qwen3 (4096d)"],
        "A0 Nemo3 (1024d)": nb10_ret["A0 Nemo3 (1024d)"],
        "A0 Nemo3 (4096d)": nb10_ret["A0 Nemo3 (4096d)"],
        "A1 TaxOnly (1024d)": nb10_ret["A1 Qwen3-TaxOnly (1024d)"],
        "A3 CompanySim-Qwen3 (1024d)": nb10_ret["A3 CompanySim-Qwen3 (1024d)"],
        "A3 CompanySim-Qwen3 (4096d)": nb10_ret["A3 CompanySim-Qwen3 (4096d)"],
        "A5 CompanySim-Nemo3 (512d)": nb10_ret["A5 CompanySim-Nemo3 (512d)"],
        "A5 CompanySim-Nemo3 (1024d)": nb10_ret["A5 CompanySim-Nemo3 (1024d)"],
        "A5 CompanySim-Nemo3 (4096d)": nb10_ret["A5 CompanySim-Nemo3 (4096d)"],
        "A0 Nemo3 Gemma->Gemma": nb10_ret["A0 Nemo3 Gemma->Gemma (1024d)"],
        "A3 Qwen3 Gemma->Gemma": nb10_ret["A3 CompanySim-Qwen3 Gemma->Gemma (1024d)"],
        "A5 Nemo3 Gemma->Gemma": nb10_ret["A5 CompanySim-Nemo3 Gemma->Gemma (1024d)"],
    }

    b1_common_table: dict[str, Any] = {}
    m2021 = np.arange(0, 12)
    m2022 = np.arange(12, 24)
    for name, nb in b1_eval_sets.items():
        nb_c = {qi: nb[qi] for qi in common_b1_q}
        nb_ff = {qi: nb[qi] for qi in common_b1_ff_q}
        c_raw = compute_pairwise_corr_panel(nb_c, ret_mat, min_obs=12)
        c_ew = compute_pairwise_corr_panel(nb_c, ex_ret_mat, min_obs=12)
        c_21 = compute_pairwise_corr_panel(nb_c, ex_ret_mat, month_idx=m2021, min_obs=8)
        c_22 = compute_pairwise_corr_panel(nb_c, ex_ret_mat, month_idx=m2022, min_obs=8)
        c_ff3 = compute_pairwise_corr_panel(nb_ff, ret_bundle["ff3_post"], min_obs=12)
        c_ff5 = compute_pairwise_corr_panel(nb_ff, ret_bundle["ff5_post"], min_obs=12)
        c_ff5in = compute_pairwise_corr_panel(nb_c, ret_bundle["ff5_inwin_post"], min_obs=12)
        r2_s = monthly_r2_series(nb_c, ret_mat, common_b1_q)
        r2_ff5_s = monthly_r2_series(nb_ff, ret_bundle["ff5_post"], common_b1_ff_q)
        row = {
            "n_common": len(c_ew),
            "raw_corr": round(100.0 * float(np.mean(list(c_raw.values()))), 2),
            "ew_ex_corr": round(100.0 * float(np.mean(list(c_ew.values()))), 2),
            "ew_ex_2021": round(100.0 * float(np.mean(list(c_21.values()))), 2),
            "ew_ex_2022": round(100.0 * float(np.mean(list(c_22.values()))), 2),
            "ff3_res_corr": round(100.0 * float(np.mean(list(c_ff3.values()))), 2) if c_ff3 else 0.0,
            "ff5_res_corr": round(100.0 * float(np.mean(list(c_ff5.values()))), 2) if c_ff5 else 0.0,
            "ff5_inwin_corr": round(100.0 * float(np.mean(list(c_ff5in.values()))), 2) if c_ff5in else 0.0,
            "mean_monthly_R2": round(100.0 * float(np.nanmean(r2_s)), 2),
            "mean_monthly_FF5_R2": round(100.0 * float(np.nanmean(r2_ff5_s)), 2),
        }
        b1_common_table[name] = row
        print(
            f"  {name:29s} | Raw={row['raw_corr']:5.2f} EW={row['ew_ex_corr']:5.2f} "
            f"(21:{row['ew_ex_2021']:5.2f} 22:{row['ew_ex_2022']:5.2f}) | "
            f"FF3={row['ff3_res_corr']:5.2f} FF5={row['ff5_res_corr']:5.2f} FF5in={row['ff5_inwin_corr']:5.2f} | "
            f"MoR2={row['mean_monthly_R2']:5.2f} FF5R2={row['mean_monthly_FF5_R2']:5.2f}",
            flush=True,
        )
    report["b1_common_support"] = b1_common_table

    # Relaxed >=6 month attrition sensitivity on exact test_hp_idx
    q_ret6_hp = test_hp_idx[ret_bundle["has_ret_6"][test_hp_idx]]
    nb_a5_6 = eval15.get_topk_neighbors(sim_models["A5 CompanySim-Nemo3 (1024d)"][0], q_ret6_hp, ret_bundle["has_ret_6"], groups, k=10)
    nb_et_6 = eval15.get_topk_neighbors(hp_etnic_mat, q_ret6_hp, ret_bundle["has_ret_6"], groups, k=10, min_score=0.0)
    nb_a0_6 = eval15.get_topk_neighbors(sim_models["A0 Nemo3 (1024d)"][0], q_ret6_hp, ret_bundle["has_ret_6"], groups, k=10)
    c_a5_6 = compute_pairwise_corr_panel(nb_a5_6, ret_bundle["ew_post"], min_obs=6)
    c_et_6 = compute_pairwise_corr_panel(nb_et_6, ret_bundle["ew_post"], min_obs=6)
    c_a0_6 = compute_pairwise_corr_panel(nb_a0_6, ret_bundle["ew_post"], min_obs=6)
    shared6 = sorted(set(c_a5_6) & set(c_et_6) & set(c_a0_6))
    report["b1_attrition_ge6_sensitivity"] = {
        "n_firms": len(shared6),
        "A5_1024d": round(100.0 * float(np.mean([c_a5_6[i] for i in shared6])), 2),
        "ETNIC3": round(100.0 * float(np.mean([c_et_6[i] for i in shared6])), 2),
        "A0_Nemo3": round(100.0 * float(np.mean([c_a0_6[i] for i in shared6])), 2),
    }
    print("  [B1 >=6mo Attrition Sensitivity]", report["b1_attrition_ge6_sensitivity"], flush=True)

    # Dependence-aware Calendar-Month Block Bootstrap & Monthly Paired Delta R^2
    print("\n=== B1 DEPENDENCE-AWARE INFERENCE (CALENDAR-MONTH BLOCK BOOTSTRAP & INCREMENTAL FM) ===", flush=True)
    dep_inf: dict[str, Any] = {}
    for comp_name, m_a, m_b, R_use, q_use in [
        ("EW_ExRet: A5(1024) vs ETNIC-3", "A5 CompanySim-Nemo3 (1024d)", "HP ETNIC-3 (Top-10)", ex_ret_mat, common_b1_q),
        ("EW_ExRet: A5(1024) vs TNIC-3", "A5 CompanySim-Nemo3 (1024d)", "HP TNIC-3 (Top-10)", ex_ret_mat, common_b1_q),
        ("EW_ExRet: A5(1024) vs A0 Nemo3(1024)", "A5 CompanySim-Nemo3 (1024d)", "A0 Nemo3 (1024d)", ex_ret_mat, common_b1_q),
        ("EW_ExRet: A5(1024) vs SIC4+Size", "A5 CompanySim-Nemo3 (1024d)", "SIC-4 + Size", ex_ret_mat, common_b1_q),
        ("FF5_Res: A5(1024) vs ETNIC-3", "A5 CompanySim-Nemo3 (1024d)", "HP ETNIC-3 (Top-10)", ret_bundle["ff5_post"], common_b1_ff_q),
        ("FF5_Res: A5(1024) vs TNIC-3", "A5 CompanySim-Nemo3 (1024d)", "HP TNIC-3 (Top-10)", ret_bundle["ff5_post"], common_b1_ff_q),
        ("FF5_Res: A5(1024) vs A0 Nemo3(1024)", "A5 CompanySim-Nemo3 (1024d)", "A0 Nemo3 (1024d)", ret_bundle["ff5_post"], common_b1_ff_q),
        ("FF5_Res: A5(1024) vs SIC4+Size", "A5 CompanySim-Nemo3 (1024d)", "SIC-4 + Size", ret_bundle["ff5_post"], common_b1_ff_q),
        ("EW_ExRet: A5(Gemma) vs A0(Gemma)", "A5 Nemo3 Gemma->Gemma", "A0 Nemo3 Gemma->Gemma", ex_ret_mat, common_b1_q),
    ]:
        b1 = calendar_block_bootstrap_corr_diff(b1_eval_sets[m_a], b1_eval_sets[m_b], R_use, q_use, n_boot=3000, block_len=1)
        b3 = calendar_block_bootstrap_corr_diff(b1_eval_sets[m_a], b1_eval_sets[m_b], R_use, q_use, n_boot=3000, block_len=3)
        dep_inf[comp_name] = {"month_boot_b1": b1, "block3_boot": b3}
        print(
            f"  {comp_name:38s} | diff={b1['diff']:+5.2f} | b1 CI={b1['ci95']} p={b1['p_boot_2s']:.4f} | "
            f"b3 CI={b3['ci95']} p={b3['p_boot_2s']:.4f}",
            flush=True,
        )

    # Monthly paired Delta-R^2 time series (24 months)
    r2_a5 = monthly_r2_series(b1_eval_sets["A5 CompanySim-Nemo3 (1024d)"], ret_mat, common_b1_q)
    r2_a5_4k = monthly_r2_series(b1_eval_sets["A5 CompanySim-Nemo3 (4096d)"], ret_mat, common_b1_q)
    r2_et = monthly_r2_series(b1_eval_sets["HP ETNIC-3 (Top-10)"], ret_mat, common_b1_q)
    r2_tn = monthly_r2_series(b1_eval_sets["HP TNIC-3 (Top-10)"], ret_mat, common_b1_q)
    r2_a0 = monthly_r2_series(b1_eval_sets["A0 Nemo3 (1024d)"], ret_mat, common_b1_q)
    r2_ss = monthly_r2_series(b1_eval_sets["SIC-4 + Size"], ret_mat, common_b1_q)
    monthly_r2_tests = {}
    for lbl, va, vb in [
        ("A5(1024) vs ETNIC-3", r2_a5, r2_et),
        ("A5(4096) vs ETNIC-3", r2_a5_4k, r2_et),
        ("A5(1024) vs TNIC-3", r2_a5, r2_tn),
        ("A5(1024) vs A0 Nemo3(1024)", r2_a5, r2_a0),
        ("A5(1024) vs SIC4+Size", r2_a5, r2_ss),
    ]:
        d = va - vb
        mu, nwt, nwp = newey_west_t(d, lags=2)
        t_p, p_p = stats.ttest_rel(va, vb, nan_policy="omit")
        monthly_r2_tests[lbl] = {
            "mean_a": round(100.0 * float(np.nanmean(va)), 2),
            "mean_b": round(100.0 * float(np.nanmean(vb)), 2),
            "delta_pp": round(100.0 * mu, 2),
            "nw_t": round(nwt, 2),
            "nw_p": round(nwp, 5),
            "paired_t": round(float(t_p), 2),
            "paired_p": round(float(p_p), 5),
            "months_won": int(np.sum(d > 0)),
            "n_months": int(np.sum(np.isfinite(d))),
        }
        print(f"  [Monthly Delta R^2] {lbl:28s}: {monthly_r2_tests[lbl]}", flush=True)

    inc_fm = incremental_fm_regression(
        ret_mat, common_b1_q, b1_eval_sets["SIC-4 + Size"], b1_eval_sets["HP ETNIC-3 (Top-10)"],
        b1_eval_sets["A5 CompanySim-Nemo3 (1024d)"], log_mcap
    )
    inc_fm_ff5 = incremental_fm_regression(
        ret_bundle["ff5_post"], common_b1_ff_q, b1_eval_sets["SIC-4 + Size"], b1_eval_sets["HP ETNIC-3 (Top-10)"],
        b1_eval_sets["A5 CompanySim-Nemo3 (1024d)"], log_mcap
    )
    print("  [Incremental FM Regression (Raw)]", json.dumps(inc_fm), flush=True)
    print("  [Incremental FM Regression (FF5 Res)]", json.dumps(inc_fm_ff5), flush=True)
    report["b1_dependence_aware_inference"] = dep_inf
    report["b1_monthly_r2_tests"] = monthly_r2_tests
    report["b1_incremental_fm_raw"] = inc_fm
    report["b1_incremental_fm_ff5"] = inc_fm_ff5

    # =========================================================================
    # SECTION C: B2 XBRL VALUATION MULTIPLES — EXACT TEST N, COMMON SUPPORT, OOS R^2, SUBSAMPLES, BOOTSTRAP CIs
    # =========================================================================
    print("\n=== C: B2 XBRL VALUATION MULTIPLES & SUBSAMPLES ===", flush=True)
    b2_models_check = [
        "SIC-4 (exact)", "Size-Matched", "SIC-4 + Size", "BM25 (Okapi 10-K)",
        "HP TNIC-3", "HP ETNIC-3",
        "A0 Qwen3 (1024d)", "A0 Qwen3 (4096d)", "A0 Nemo3 (1024d)", "A0 Nemo3 (4096d)",
        "A1 Qwen3-TaxOnly (1024d)",
        "A3 CompanySim-Qwen3 (1024d)", "A3 CompanySim-Qwen3 (4096d)",
        "A5 CompanySim-Nemo3 (512d)", "A5 CompanySim-Nemo3 (1024d)", "A5 CompanySim-Nemo3 (4096d)",
        "A0 Nemo3 Gemma->Gemma (1024d)", "A3 CompanySim-Qwen3 Gemma->Gemma (1024d)", "A5 CompanySim-Nemo3 Gemma->Gemma (1024d)",
    ]
    b2_report: dict[str, Any] = {}
    for mname in ["log_EV_Sales", "log_PB", "Gross_Margin", "Op_Margin", "ROA", "RnD_Sales", "Rev_Growth_2021"]:
        vals = fund_metrics[mname]
        valid_mask = np.isfinite(vals)
        q_valid_hp = test_hp_idx[valid_mask[test_hp_idx]]
        q_valid_alltest = test_idx[valid_mask[test_idx]]

        preds_by_model: dict[str, dict[int, float]] = {}
        for mdl in b2_models_check:
            smat, smin = sim_models[mdl]
            ms = -1e8 if smin is None else smin
            nb = eval15.get_topk_neighbors(smat, q_valid_hp, valid_mask, groups, k=10, min_score=ms)
            preds_by_model[mdl] = {qi: float(np.median(vals[ps])) for qi, ps in nb.items() if len(ps) >= 3}

        # Common support across SIC-4, SIC-4+Size, TNIC-3, ETNIC-3, A5 (and Size-Matched when available)
        common_set = (
            set(preds_by_model["SIC-4 (exact)"])
            & set(preds_by_model["SIC-4 + Size"])
            & set(preds_by_model["HP TNIC-3"])
            & set(preds_by_model["HP ETNIC-3"])
            & set(preds_by_model["A5 CompanySim-Nemo3 (1024d)"])
        )
        if mname.startswith("log_"):
            common_set &= set(preds_by_model["Size-Matched"])
        common_q = sorted(common_set)
        m_out: dict[str, Any] = {
            "n_corpus_valid": int(valid_mask.sum()),
            "n_test_all_valid": int(len(q_valid_alltest)),
            "n_test_hp_valid": int(len(q_valid_hp)),
            "n_common_support": len(common_q),
            "common_support_models": {},
        }
        yt_c = np.array([vals[i] for i in common_q], dtype=np.float64)
        for mdl in b2_models_check:
            sub_q = [i for i in common_q if i in preds_by_model[mdl]]
            yt_m = np.array([vals[i] for i in sub_q], dtype=np.float64)
            yp_c = np.array([preds_by_model[mdl][i] for i in sub_q], dtype=np.float64)
            c = float(np.corrcoef(yp_c, yt_m)[0, 1]) if len(yt_m) >= 10 else 0.0
            r2_pearson = c * c if np.isfinite(c) else 0.0
            sst = float(np.sum((yt_m - yt_m.mean()) ** 2))
            sse = float(np.sum((yt_m - yp_c) ** 2))
            r2_oos = 1.0 - sse / sst if sst > 1e-12 else 0.0
            entry = {
                "n": len(sub_q),
                "R2_pearson": round(100.0 * r2_pearson, 2),
                "R2_oos": round(100.0 * r2_oos, 2),
            }
            if mname.startswith("log_"):
                ot, op = np.exp(yt_m), np.exp(yp_c)
                entry["MdAPE"] = round(100.0 * float(np.median(np.abs(op - ot) / np.maximum(ot, 1e-8))), 2)
                entry["MdALE"] = round(float(np.median(np.abs(yp_c - yt_m))), 3)
            m_out["common_support_models"][mdl] = entry

        # Bootstrap CIs for key log multiples (A5 1024d vs ETNIC-3, TNIC-3, A0 Nemo3, SIC-4+Size)
        if mname in ("log_EV_Sales", "log_PB"):
            nonfin_mask = np.array([not is_financial[i] for i in common_q], dtype=bool)
            prof_mask = np.array([is_profitable[i] == 1.0 for i in common_q], dtype=bool)
            loss_mask = np.array([is_profitable[i] == 0.0 for i in common_q], dtype=bool)
            m_out["subsamples"] = {}
            for s_lbl, smask in [("non_financial", nonfin_mask), ("profitable", prof_mask), ("loss_making", loss_mask)]:
                if smask.sum() >= 25:
                    sub_d = {"n": int(smask.sum())}
                    for mdl in ["SIC-4 + Size", "HP TNIC-3", "HP ETNIC-3", "A0 Nemo3 (1024d)", "A3 CompanySim-Qwen3 (1024d)", "A5 CompanySim-Nemo3 (1024d)", "A5 CompanySim-Nemo3 (4096d)"]:
                        yp_s = np.array([preds_by_model[mdl][i] for i in common_q])[smask]
                        yt_s = yt_c[smask]
                        cc = float(np.corrcoef(yp_s, yt_s)[0, 1])
                        md = float(np.median(np.abs(np.exp(yp_s) - np.exp(yt_s)) / np.exp(yt_s)))
                        sub_d[mdl] = {"R2": round(100.0 * cc * cc, 2), "MdAPE": round(100.0 * md, 2)}
                    m_out["subsamples"][s_lbl] = sub_d

            # Paired bootstrap CIs on R2_pearson and MdAPE
            m_out["paired_bootstrap"] = {}
            for base_m in ["HP ETNIC-3", "HP TNIC-3", "A0 Nemo3 (1024d)", "SIC-4 + Size"]:
                ya = np.column_stack([yt_c, [preds_by_model["A5 CompanySim-Nemo3 (1024d)"][i] for i in common_q]])
                yb = np.column_stack([yt_c, [preds_by_model[base_m][i] for i in common_q]])
                fn_r2 = lambda arr: float(np.corrcoef(arr[:, 0], arr[:, 1])[0, 1] ** 2)
                fn_oos = lambda arr: float(1.0 - np.sum((arr[:, 0] - arr[:, 1]) ** 2) / np.sum((arr[:, 0] - arr[:, 0].mean()) ** 2))
                fn_mdape = lambda arr: float(np.median(np.abs(np.exp(arr[:, 1]) - np.exp(arr[:, 0])) / np.exp(arr[:, 0])))
                m_out["paired_bootstrap"][f"A5(1024) vs {base_m}"] = {
                    "R2_pearson": paired_boot_diff(ya, yb, fn_r2, n_boot=3000),
                    "R2_oos": paired_boot_diff(ya, yb, fn_oos, n_boot=3000),
                    "MdAPE": paired_boot_diff(ya, yb, fn_mdape, n_boot=3000),
                }
            print(f"\n  [B2 {mname}] corpus={m_out['n_corpus_valid']}, test_all={m_out['n_test_all_valid']}, test_hp={m_out['n_test_hp_valid']}, common={len(common_q)}", flush=True)
            for mdl in ["SIC-4 (exact)", "SIC-4 + Size", "HP TNIC-3", "HP ETNIC-3", "A0 Nemo3 (1024d)", "A0 Nemo3 (4096d)", "A3 CompanySim-Qwen3 (1024d)", "A5 CompanySim-Nemo3 (1024d)", "A5 CompanySim-Nemo3 (4096d)", "A0 Nemo3 Gemma->Gemma (1024d)", "A5 CompanySim-Nemo3 Gemma->Gemma (1024d)"]:
                print(f"    {mdl:40s}: {m_out['common_support_models'][mdl]}", flush=True)
            print("    Bootstrap:", json.dumps(m_out["paired_bootstrap"]), flush=True)
            print("    Subsamples:", json.dumps(m_out["subsamples"]), flush=True)
        else:
            print(
                f"  [B2 {mname:15s}] corpus={m_out['n_corpus_valid']}, test_all={m_out['n_test_all_valid']}, common={len(common_q)} | "
                f"SIC4+Sz={m_out['common_support_models']['SIC-4 + Size']['R2_pearson']:5.2f} "
                f"ETNIC={m_out['common_support_models']['HP ETNIC-3']['R2_pearson']:5.2f} "
                f"A0N={m_out['common_support_models']['A0 Nemo3 (1024d)']['R2_pearson']:5.2f} "
                f"A3={m_out['common_support_models']['A3 CompanySim-Qwen3 (1024d)']['R2_pearson']:5.2f} "
                f"A5={m_out['common_support_models']['A5 CompanySim-Nemo3 (1024d)']['R2_pearson']:5.2f}",
                flush=True,
            )
        b2_report[mname] = m_out
    report["b2_xbrl_common_support"] = b2_report

    # =========================================================================
    # SECTION D: B5 13F CO-HOLDINGS — COMMON SUPPORT, SIZE/SIC BASELINES, PASSIVE-GIANT FILTER, BOOTSTRAP CIs
    # =========================================================================
    print("\n=== D: B5 13F CO-HOLDINGS UPGRADE (COMMON SUPPORT & ACTIVE-SPECIALIST FILTER) ===", flush=True)
    h13f_mat = sparse.load_npz(PUB_DIR / "sec_13f_holdings_matrix.npz")
    h13f_ciks = json.loads((PUB_DIR / "sec_13f_ciks.json").read_text())["ciks"]
    h13f_map = {c: i for i, c in enumerate(h13f_ciks)}
    h13f_mat = h13f_mat[[h13f_map[c] for c in ciks]].tocsr()

    # Build Active-Specialist 13F matrix excluding mega-broad index managers (>500 stocks and >250 stocks)
    col_nnz = np.diff(h13f_mat.tocsc().indptr)
    def filter_13f_cols(mat_csr: sparse.csr_matrix, max_breadth: int) -> sparse.csr_matrix:
        keep_cols = np.flatnonzero(col_nnz <= max_breadth)
        sub_m = mat_csr[:, keep_cols].tocsr()
        rn = np.sqrt(np.asarray(sub_m.multiply(sub_m).sum(axis=1)).ravel())
        rn[rn == 0] = 1.0
        return (sparse.diags(1.0 / rn) @ sub_m).tocsr().astype(np.float32)

    h13f_no_mega500 = filter_13f_cols(h13f_mat, 500)
    h13f_no_mega250 = filter_13f_cols(h13f_mat, 250)
    print(f"  [13F Manager-Quarters] total={len(col_nnz)}, <=500 stocks={int((col_nnz<=500).sum())}, <=250 stocks={int((col_nnz<=250).sum())}", flush=True)

    n_holders = np.diff(h13f_mat.indptr)
    active_mask = n_holders >= 15
    q_13f_hp = test_hp_idx[active_mask[test_hp_idx]]
    cand_active = np.flatnonzero(active_mask)
    disc10 = np.array([1.0 / math.log2(r + 2) for r in range(10)], dtype=np.float64)

    # Precompute ground-truth 13F rows for q_13f_hp (full & active-filtered)
    def score_13f_per_firm(smat: np.ndarray, smin: float | None, hmat: sparse.csr_matrix, q_arr: np.ndarray) -> dict[int, float]:
        ms = -1e8 if smin is None else smin
        nb10 = eval15.get_topk_neighbors(smat, q_arr, active_mask, groups, k=10, min_score=ms)
        out = {}
        for qi in q_arr:
            peers = nb10.get(int(qi), [])
            if len(peers) < 3:
                continue
            gt_row = (hmat[qi] @ hmat.T).toarray().ravel()
            gt_row[qi] = -1.0
            gt_row[groups == groups[qi]] = -1.0
            p_scores = np.maximum(gt_row[peers], 0.0)
            ideal_top = np.sort(np.maximum(gt_row[cand_active], 0.0))[::-1][:10]
            idcg = float((ideal_top * disc10[: len(ideal_top)]).sum())
            dcg = float((p_scores * disc10[: len(p_scores)]).sum())
            if idcg > 1e-8:
                out[int(qi)] = dcg / idcg
        return out

    b5_scores_full = {m: score_13f_per_firm(sim_models[m][0], sim_models[m][1], h13f_mat, q_13f_hp) for m in b2_models_check}
    common_13f_q = sorted(
        set(b5_scores_full["SIC-4 (exact)"])
        & set(b5_scores_full["SIC-4 + Size"])
        & set(b5_scores_full["HP TNIC-3"])
        & set(b5_scores_full["HP ETNIC-3"])
        & set(b5_scores_full["A5 CompanySim-Nemo3 (1024d)"])
    )
    b5_scores_no500 = {
        m: score_13f_per_firm(sim_models[m][0], sim_models[m][1], h13f_no_mega500, np.array(common_13f_q, dtype=np.int32))
        for m in ["SIC-4 (exact)", "Size-Matched", "SIC-4 + Size", "HP TNIC-3", "HP ETNIC-3", "A0 Nemo3 (1024d)", "A0 Nemo3 (4096d)", "A3 CompanySim-Qwen3 (1024d)", "A5 CompanySim-Nemo3 (1024d)", "A5 CompanySim-Nemo3 (4096d)", "A5 CompanySim-Nemo3 Gemma->Gemma (1024d)"]
    }
    b5_scores_no250 = {
        m: score_13f_per_firm(sim_models[m][0], sim_models[m][1], h13f_no_mega250, np.array(common_13f_q, dtype=np.int32))
        for m in ["SIC-4 (exact)", "Size-Matched", "SIC-4 + Size", "HP TNIC-3", "HP ETNIC-3", "A0 Nemo3 (1024d)", "A5 CompanySim-Nemo3 (1024d)", "A5 CompanySim-Nemo3 (4096d)"]
    }

    b5_table = {}
    for m in b2_models_check:
        vals_f = [b5_scores_full[m][i] for i in common_13f_q if i in b5_scores_full[m]]
        row = {"n_common": len(vals_f), "ndcg10_full": round(100.0 * float(np.mean(vals_f)), 2) if vals_f else 0.0}
        if m in b5_scores_no500:
            v5 = [b5_scores_no500[m][i] for i in common_13f_q if i in b5_scores_no500[m]]
            row["ndcg10_excl_gt500"] = round(100.0 * float(np.mean(v5)), 2) if v5 else 0.0
        if m in b5_scores_no250:
            v2 = [b5_scores_no250[m][i] for i in common_13f_q if i in b5_scores_no250[m]]
            row["ndcg10_excl_gt250"] = round(100.0 * float(np.mean(v2)), 2) if v2 else 0.0
        b5_table[m] = row
        print(f"  [13F common N={len(vals_f)}] {m:40s}: {row}", flush=True)

    b5_boot = {}
    for base_m in ["HP ETNIC-3", "HP TNIC-3", "A0 Nemo3 (1024d)", "SIC-4 + Size", "Size-Matched"]:
        sh_q = [i for i in common_13f_q if i in b5_scores_full[base_m]]
        a5_13f = np.array([b5_scores_full["A5 CompanySim-Nemo3 (1024d)"][i] for i in sh_q])
        bm = np.array([b5_scores_full[base_m][i] for i in sh_q])
        res_b = paired_boot_diff(a5_13f, bm, np.mean, n_boot=5000)
        t_st, p_st = stats.ttest_rel(a5_13f, bm)
        res_b["t_stat"] = round(float(t_st), 2)
        res_b["p_t"] = float(p_st)
        b5_boot[f"A5(1024) vs {base_m}"] = res_b
    print("  [13F Bootstrap]", json.dumps(b5_boot), flush=True)
    report["b5_13f_common_support"] = {"table": b5_table, "paired_tests": b5_boot}

    out_path = OUT_DIR / "tier2_econometrics_audit.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n=== SAVED TIER-2 ECONOMETRICS AUDIT -> {out_path} ({time.time()-t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
