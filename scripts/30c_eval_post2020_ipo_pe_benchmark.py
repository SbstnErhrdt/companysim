#!/usr/bin/env python3
"""Track 1 (Step C): Evaluate Post-2020 Private-to-Public US IPO Benchmark (2021-2025).

Every focal firm was 100% PRIVATE in 2020 (0% overlap with our 5,724-firm 2020 SEC 10-K corpus,
0% coverage in Hoberg-Phillips TNIC-3 / ETNIC-3). Using ONLY each firm's pre-IPO Form 424B4
prospectus business description (no financial statements), we retrieve Top-10 public trading
comparables from our frozen 2020 5,724-firm SEC 10-K gallery and evaluate:
  1. Post-IPO Board Public Peer Recovery (2022-2026 DEF 14A): NDCG@10, Hit@10, MRR, Cross-SIC NDCG@10
     (All IPOs, PE/Sponsor-Backed IPOs, and 2023-2025 Late IPOs).
  2. Post-IPO Return Comovement (2021-2025): EW-demeaned & FF5-residualized monthly return correlation
     between the newly public firm and its pre-IPO-selected public comps, with calendar-month block bootstrap.
  3. Contemporaneous Private-to-Public Exit Valuation (EV/Sales R^2_OOS & MdAPE):
     predicting the newly listed firm's first-year-end log(EV/Sales) directly from the contemporaneous
     same-year-end median log(EV/Sales) of its pre-IPO-selected Top-10 public comps.
"""
from __future__ import annotations

import concurrent.futures as cf
import gc
import io
import json
import math
import os
import re
import sys
import threading
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

T18_ROOT = Path(os.environ.get("COMPANYSIM_DATA_ROOT", "."))
os.environ["TMPDIR"] = str(T18_ROOT / "tmp")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import requests
import torch
from peft import PeftModel
from requests.adapters import HTTPAdapter
from scipy import stats
from transformers import AutoModel, AutoTokenizer

from companysim.pooling import pool_hidden_states

BENCH_DIR = T18_ROOT / "data/benchmarks"
PUB_DIR = T18_ROOT / "data/public_benchmarks"
PE_DIR = PUB_DIR / "pe_applications"
CACHE_DIR = T18_ROOT / "artifacts/public_firm_cache"
RUNS_DIR = T18_ROOT / "artifacts/runs"
OUT_DIR = T18_ROOT / "artifacts/benchmarks/public_firms"
LOCAL_HF_HUB = os.environ.get("HF_HUB_CACHE")

SEC_HEADERS = {"User-Agent": "CompanySimResearch your-email@example.com"}
YF_HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"}

QWEN_Q_PREFIX = (
    "Instruct: Given a company business description, retrieve direct competitors "
    "and comparable peer companies.\nQuery: "
)

REV_TAGS = [
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "Revenues",
    "SalesRevenueNet",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "SalesRevenueGoodsNet",
    "RegulatedAndUnregulatedOperatingRevenue",
]
DEBT_TAGS = ["LongTermDebtNoncurrent", "LongTermDebt", "LongTermDebtAndCapitalLeaseObligations"]
CASH_TAGS = ["CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsAndShortTermInvestments"]
SHARES_TAGS = ["CommonStockSharesOutstanding", "EntityCommonStockSharesOutstanding"]


def make_session() -> requests.Session:
    s = requests.Session()
    ad = HTTPAdapter(pool_connections=16, pool_maxsize=16, max_retries=3)
    s.mount("https://", ad)
    s.mount("http://", ad)
    return s


@torch.inference_mode()
def encode_texts(mdl, tok, texts: list[str], prefix: str, pooling: str, max_len: int, bs: int) -> np.ndarray:
    order = np.argsort([len(t) for t in texts])
    dim = mdl.config.hidden_size
    outs = np.empty((len(texts), dim), dtype=np.float32)
    in_dev = next(mdl.parameters()).device
    for s in range(0, len(texts), bs):
        idx = order[s : s + bs]
        batch = [prefix + texts[i] for i in idx]
        enc = tok(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(in_dev)
        out = mdl(**enc, use_cache=False)
        emb = pool_hidden_states(out.last_hidden_state, enc["attention_mask"], pooling, normalize=False)
        outs[idx] = emb.float().cpu().numpy()
    return outs


def load_hybrid_8b(hf_id: str, revision: str | None = None, adapter: str | None = None):
    kwargs: dict[str, Any] = dict(
        cache_dir=LOCAL_HF_HUB, local_files_only=True, trust_remote_code=True,
        dtype=torch.bfloat16, device_map={"": 0},
    )
    if revision:
        kwargs["revision"] = revision
    base = AutoModel.from_pretrained(hf_id, **kwargs).eval()
    if adapter:
        return PeftModel.from_pretrained(base, adapter).merge_and_unload().eval()
    return base


def build_bm25_topk(query_texts: list[str], doc_texts: list[str], k: int = 10) -> np.ndarray:
    """Fast vectorized BM25 over the 5,724-doc 2020 SEC 10-K gallery."""
    from scipy import sparse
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

    n_docs = len(doc_texts)
    n_vocab = len(vocab)
    tf = sparse.csr_matrix((np.array(doc_tf_vals, dtype=np.float32), (doc_tf_rows, doc_tf_cols)), shape=(n_docs, n_vocab))
    df = np.bincount(doc_tf_cols, minlength=n_vocab).astype(np.float32)
    idf = np.log((n_docs - df + 0.5) / (df + 0.5) + 1.0).astype(np.float32)
    avgdl = float(doc_lens.mean())
    k1, b = 1.5, 0.75

    # Convert TF to BM25 weight matrix (docs x vocab)
    tf_coo = tf.tocoo()
    denom = tf_coo.data + k1 * (1.0 - b + b * doc_lens[tf_coo.row] / max(avgdl, 1.0))
    w_data = idf[tf_coo.col] * (tf_coo.data * (k1 + 1.0)) / denom
    bm25_mat = sparse.csr_matrix((w_data, (tf_coo.row, tf_coo.col)), shape=(n_docs, n_vocab))

    # Build query binary/tf indicator matrix
    q_rows, q_cols, q_vals = [], [], []
    for qi, txt in enumerate(query_texts):
        seen = set(tok_re.findall(txt.lower()))
        for w in seen:
            vid = vocab.get(w)
            if vid is not None:
                q_rows.append(qi)
                q_cols.append(vid)
                q_vals.append(1.0)
    q_mat = sparse.csr_matrix((np.array(q_vals, dtype=np.float32), (q_rows, q_cols)), shape=(len(query_texts), n_vocab))
    scores = (q_mat @ bm25_mat.T).toarray()
    out = np.zeros((len(query_texts), k), dtype=np.int32)
    for qi in range(len(query_texts)):
        sc = scores[qi]
        top = np.argpartition(-sc, k)[:k]
        out[qi] = top[np.argsort(-sc[top])]
    return out


def ndcg_at_k(ranked: np.ndarray, rel: set[int], k: int = 10) -> float:
    if not rel or len(ranked) == 0:
        return 0.0
    dcg = sum(1.0 / np.log2(r + 2) for r, idx in enumerate(ranked[:k]) if int(idx) in rel)
    idcg = sum(1.0 / np.log2(r + 2) for r in range(min(len(rel), k)))
    return dcg / idcg if idcg > 0 else 0.0


def mrr_at_k(ranked: np.ndarray, rel: set[int], k: int = 10) -> float:
    for r, idx in enumerate(ranked[:k]):
        if int(idx) in rel:
            return 1.0 / (r + 1)
    return 0.0


def fetch_ff5_2021_2025() -> pd.DataFrame:
    cache_p = PE_DIR / "ff5_monthly_2019_2025.csv"
    if cache_p.exists():
        df = pd.read_csv(cache_p)
        if df["ym"].max() >= "2025-06":
            return df
    url = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_5_Factors_2x3_CSV.zip"
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
        csv_name = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
        raw = zf.read(csv_name).decode("utf-8", errors="ignore")
    rows = []
    for line in raw.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 7 and re.fullmatch(r"\d{6}", parts[0]):
            ym = f"{parts[0][:4]}-{parts[0][4:6]}"
            if "2019-01" <= ym <= "2026-12":
                rows.append({
                    "ym": ym,
                    "mkt_rf": float(parts[1]) / 100.0,
                    "smb": float(parts[2]) / 100.0,
                    "hml": float(parts[3]) / 100.0,
                    "rmw": float(parts[4]) / 100.0,
                    "cma": float(parts[5]) / 100.0,
                    "rf": float(parts[6]) / 100.0,
                })
    df = pd.DataFrame(rows).drop_duplicates("ym").sort_values("ym").reset_index(drop=True)
    df.to_csv(cache_p, index=False)
    print(f"  Fetched FF5 monthly factors: {len(df)} months ({df['ym'].min()} .. {df['ym'].max()})", flush=True)
    return df


def fetch_yahoo_monthly_batch(tickers: list[str], ckpt_path: Path) -> dict[str, dict[str, Any]]:
    """Fetch 2021-01 .. 2025-12 monthly adjusted close prices & returns from Yahoo Finance Chart API."""
    done: dict[str, dict[str, Any]] = {}
    if ckpt_path.exists():
        for line in ckpt_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["ticker"]] = r

    todo = [t for t in sorted(set(tickers)) if t and t not in done]
    print(f"  Yahoo Finance monthly fetch (2021-2025): total={len(set(tickers))} | cached={len(done)} | todo={len(todo)}", flush=True)
    if not todo:
        return done

    sess = make_session()
    sem = threading.Semaphore(8)
    lock = threading.Lock()
    # period1=2020-12-01 (1606780800), period2=2026-01-05 (1767571200)
    p1, p2 = 1606780800, 1767571200

    def fetch_one(tk: str) -> dict[str, Any]:
        y_tk = tk.replace(".", "-")
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{y_tk}?period1={p1}&period2={p2}&interval=1mo&includeAdjustedClose=true"
        for attempt in range(3):
            try:
                with sem:
                    time.sleep(0.06)
                    r = sess.get(url, headers=YF_HEADERS, timeout=15)
                if r.status_code == 429:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                if r.status_code != 200:
                    return {"ticker": tk, "ok": False, "rets": {}, "closes": {}}
                res = (r.json().get("chart", {}).get("result") or [None])[0]
                if not res:
                    return {"ticker": tk, "ok": False, "rets": {}, "closes": {}}
                ts = res.get("timestamp") or []
                adj = ((res.get("indicators", {}).get("adjclose") or [{}])[0]).get("adjclose") or []
                cls = ((res.get("indicators", {}).get("quote") or [{}])[0]).get("close") or []
                if not ts or not adj:
                    return {"ticker": tk, "ok": False, "rets": {}, "closes": {}}
                ym_adj: dict[str, float] = {}
                ym_cls: dict[str, float] = {}
                for t_sec, a_val, c_val in zip(ts, adj, cls if len(cls) == len(ts) else adj):
                    if a_val is None or not math.isfinite(a_val) or a_val <= 0:
                        continue
                    ym = time.strftime("%Y-%m", time.gmtime(t_sec))
                    ym_adj[ym] = float(a_val)
                    if c_val is not None and math.isfinite(c_val) and c_val > 0:
                        ym_cls[ym] = float(c_val)
                yms = sorted(ym_adj.keys())
                rets = {}
                for i in range(1, len(yms)):
                    # Require consecutive months (at most 35 days gap)
                    y0, m0 = int(yms[i-1][:4]), int(yms[i-1][5:7])
                    y1, m1 = int(yms[i][:4]), int(yms[i][5:7])
                    if (y1 - y0) * 12 + (m1 - m0) == 1:
                        rets[yms[i]] = ym_adj[yms[i]] / ym_adj[yms[i-1]] - 1.0
                return {"ticker": tk, "ok": len(rets) >= 6, "rets": rets, "closes": ym_cls}
            except Exception:
                time.sleep(0.4)
        return {"ticker": tk, "ok": False, "rets": {}, "closes": {}}

    t0 = time.time()
    with open(ckpt_path, "a") as fout, cf.ThreadPoolExecutor(max_workers=10) as ex:
        for k, res in enumerate(ex.map(fetch_one, todo), 1):
            with lock:
                fout.write(json.dumps(res) + "\n")
                fout.flush()
                done[res["ticker"]] = res
            if k % 150 == 0 or k == len(todo):
                ok_n = sum(1 for v in done.values() if v.get("ok"))
                print(f"    Yahoo [{k}/{len(todo)}] ({time.time()-t0:.1f}s) | valid series={ok_n}", flush=True)
    return done


def fetch_xbrl_annual_ev_sales(ciks_needed: list[tuple[str, str]], ckpt_path: Path, yf_data: dict[str, dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Parse local SEC EDGAR companyfacts.zip (1.4 GB) to compute annual FY2021-FY2025 EV/Sales."""
    cf_zip = PUB_DIR / "raw_downloads/companyfacts.zip"
    print(f"  Parsing local {cf_zip.name} for {len(ciks_needed)} CIKs (EV/Sales 2021-2025)...", flush=True)

    def extract_annual(facts: dict, tags: list[str], unit_key: str, is_duration: bool) -> dict[int, float]:
        us_gaap = facts.get("facts", {}).get("us-gaap", {})
        dei = facts.get("facts", {}).get("dei", {})
        out: dict[int, tuple[str, float]] = {}
        for tag in tags:
            node = us_gaap.get(tag) or dei.get(tag)
            if not node:
                continue
            items = node.get("units", {}).get(unit_key, [])
            for it in items:
                if it.get("form") not in ("10-K", "10-KT", "20-F"):
                    continue
                end = str(it.get("end", ""))
                if len(end) < 7 or not ("2021" <= end[:4] <= "2025"):
                    continue
                if is_duration:
                    st = str(it.get("start", ""))
                    if len(st) < 10:
                        continue
                    try:
                        days = (pd.Timestamp(end) - pd.Timestamp(st)).days
                        if not (300 <= days <= 400):
                            continue
                    except Exception:
                        continue
                yr = int(end[:4])
                val = it.get("val")
                filed = str(it.get("filed", ""))
                if val is None or not math.isfinite(float(val)):
                    continue
                if yr not in out:
                    out[yr] = (filed, float(val))
            if len(out) >= 4:
                break
        return {yr: v for yr, (_, v) in out.items()}

    out_map: dict[str, dict[str, float]] = {}
    t0 = time.time()
    ok_cnt = 0
    with zipfile.ZipFile(cf_zip, "r") as zf:
        avail = set(zf.namelist())
        for cik, tk in ciks_needed:
            fn = f"CIK{cik}.json"
            if fn not in avail:
                continue
            try:
                facts = json.loads(zf.read(fn))
                rev = extract_annual(facts, REV_TAGS, "USD", True)
                debt = extract_annual(facts, DEBT_TAGS, "USD", False)
                cash = extract_annual(facts, CASH_TAGS, "USD", False)
                sh = extract_annual(facts, SHARES_TAGS, "shares", False)
                closes = (yf_data.get(tk) or {}).get("closes") or {}
                evs_by_yr: dict[str, float] = {}
                for yr, r_val in rev.items():
                    if r_val <= 1e6:
                        continue
                    s_val = sh.get(yr)
                    if not s_val or s_val <= 0:
                        continue
                    px = closes.get(f"{yr}-12") or closes.get(f"{yr}-11") or closes.get(f"{yr+1}-01")
                    if not px or px <= 0:
                        continue
                    mcap = px * s_val
                    ev = mcap + max(0.0, debt.get(yr, 0.0)) - max(0.0, cash.get(yr, 0.0))
                    ratio = ev / r_val
                    if 0.05 <= ratio <= 200.0:
                        evs_by_yr[str(yr)] = round(float(ratio), 4)
                if evs_by_yr:
                    out_map[cik] = evs_by_yr
                    ok_cnt += 1
            except Exception:
                continue
    print(f"    Parsed local companyfacts.zip in {time.time()-t0:.1f}s | valid EV/Sales firms={ok_cnt}/{len(ciks_needed)}", flush=True)
    return out_map


def paired_t_boot(a: np.ndarray, b: np.ndarray, scale: float = 100.0, n_boot: int = 5000, seed: int = 42) -> dict[str, Any]:
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    n = len(a)
    if n < 3:
        return {"n": n}
    diff = (a - b) * scale
    t_s, p_v = stats.ttest_rel(a, b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "n": int(n),
        "mean_a": round(float(a.mean() * scale), 2),
        "mean_b": round(float(b.mean() * scale), 2),
        "delta": round(float(diff.mean()), 2),
        "ci95": [round(float(lo), 2), round(float(hi), 2)],
        "t": round(float(t_s), 3),
        "p": float(p_v),
        "win_pct": round(float((diff > 1e-12).mean() * 100), 1),
    }


def eval_r2_mdape(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> dict[str, float]:
    sse = float(np.sum((y_true_log - y_pred_log) ** 2))
    sst = float(np.sum((y_true_log - y_true_log.mean()) ** 2))
    r2_oos = (1.0 - sse / sst) * 100.0 if sst > 0 else np.nan
    r2_p = float(np.corrcoef(y_true_log, y_pred_log)[0, 1] ** 2 * 100.0)
    mdape = float(np.median(np.abs(np.exp(y_pred_log) - np.exp(y_true_log)) / np.exp(y_true_log)) * 100.0)
    return {"r2_oos": round(r2_oos, 2), "pearson_r2": round(r2_p, 2), "mdape": round(mdape, 2)}


def boot_r2_diff(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, n_boot: int = 5000, seed: int = 42) -> dict[str, Any]:
    n = len(y)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    diffs = np.empty(n_boot)
    for bi in range(n_boot):
        ii = idx[bi]
        yb = y[ii]
        sst = np.sum((yb - yb.mean()) ** 2)
        if sst <= 0:
            diffs[bi] = 0.0
            continue
        r2a = 1.0 - np.sum((yb - p_a[ii]) ** 2) / sst
        r2b = 1.0 - np.sum((yb - p_b[ii]) ** 2) / sst
        diffs[bi] = (r2a - r2b) * 100.0
    obs_a = eval_r2_mdape(y, p_a)["r2_oos"]
    obs_b = eval_r2_mdape(y, p_b)["r2_oos"]
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_two = float(2.0 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return {"n": int(n), "a": obs_a, "b": obs_b, "delta": round(obs_a - obs_b, 2), "ci95": [round(float(lo), 2), round(float(hi), 2)], "p": round(p_two, 4)}


def block_boot_return_corr(
    ipo_mat: np.ndarray,
    peer_mats_a: np.ndarray,
    peer_mats_b: np.ndarray,
    block_len: int = 3,
    n_boot: int = 10000,
    min_mos: int = 12,
    seed: int = 42,
) -> dict[str, Any]:
    """Circular calendar-month block bootstrap on post-IPO return correlation difference."""
    n_firms, T = ipo_mat.shape

    def mean_corr(pm: np.ndarray, cols: np.ndarray) -> float:
        x = ipo_mat[:, cols]
        y = pm[:, cols]
        m = np.isfinite(x) & np.isfinite(y)
        cnt = m.sum(axis=1)
        ok = cnt >= min_mos
        if not np.any(ok):
            return np.nan
        xo = np.where(m[ok], x[ok], 0.0)
        yo = np.where(m[ok], y[ok], 0.0)
        co = cnt[ok].astype(np.float64)
        mx = xo.sum(axis=1, keepdims=True) / co[:, None]
        my = yo.sum(axis=1, keepdims=True) / co[:, None]
        dx = np.where(m[ok], xo - mx, 0.0)
        dy = np.where(m[ok], yo - my, 0.0)
        num = (dx * dy).sum(axis=1)
        den = np.sqrt((dx * dx).sum(axis=1) * (dy * dy).sum(axis=1))
        good = den > 1e-12
        return float(np.mean(num[good] / den[good]) * 100.0) if np.any(good) else np.nan

    all_cols = np.arange(T)
    obs_a = mean_corr(peer_mats_a, all_cols)
    obs_b = mean_corr(peer_mats_b, all_cols)
    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(T / block_len))
    diffs = np.empty(n_boot)
    for bi in range(n_boot):
        starts = rng.integers(0, T, size=n_blocks)
        cols = np.concatenate([(s + np.arange(block_len)) % T for s in starts])[:T]
        diffs[bi] = mean_corr(peer_mats_a, cols) - mean_corr(peer_mats_b, cols)
    diffs = diffs[np.isfinite(diffs)]
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    n_cross = int((diffs <= 0).sum()) if (obs_a >= obs_b) else int((diffs >= 0).sum())
    return {
        "n_firms": int(n_firms),
        "n_months": int(T),
        "a": round(obs_a, 2),
        "b": round(obs_b, 2),
        "delta": round(obs_a - obs_b, 2),
        "ci95": [round(float(lo), 2), round(float(hi), 2)],
        "cross_zero_draws": n_cross,
        "n_draws": int(len(diffs)),
        "p_str": "< 0.001" if n_cross == 0 else f"{2.0 * n_cross / len(diffs):.4f}",
    }


def main() -> None:
    t0 = time.time()
    sec_df = pd.read_parquet(BENCH_DIR / "eval_sec_corpus.parquet")
    sec_ciks = sec_df["cik"].astype(str).str.zfill(10).tolist()
    cik_to_idx = {c: i for i, c in enumerate(sec_ciks)}
    sec_sic4 = sec_df["sic4"].fillna("").astype(str).values
    sec_tickers = [str(x or "").split(",")[0].strip() for x in sec_df["tickers"].fillna("")]
    sec_names = sec_df["name"].fillna("").astype(str).values

    ipo_raw = pd.read_parquet(PE_DIR / "post2020_ipo_benchmark_corpus.parquet")
    ipo_df = ipo_raw[ipo_raw["preipo_text_len"] >= 400].copy().reset_index(drop=True)
    # Audit zero CIK overlap & GLEIF/name overlap with 2020 SEC corpus
    overlap = set(ipo_df["cik"]).intersection(set(sec_ciks))
    assert len(overlap) == 0, f"Unexpected CIK overlap: {overlap}"
    # Check normalized company-name overlap against 2020 train/val/test
    def _nk(s: str) -> str:
        s = re.sub(r"\b(inc|incorporated|corp|corporation|co|company|ltd|limited|llc|lp|plc|holdings|holding|group|the)\b", " ", str(s).lower())
        return re.sub(r"[^a-z0-9]+", " ", s).strip()
    sec_nk_train = {_nk(nm) for nm, sp in zip(sec_df["name"], sec_df["split"]) if sp == "train" and len(_nk(nm)) >= 4}
    ipo_name_hits = [r["name"] for _, r in ipo_df.iterrows() if _nk(r["name"]) in sec_nk_train]
    print(f"Loaded {len(ipo_df)} post-2020 Private->IPO operating firms (0% CIK overlap with 2020 SEC corpus; name-key overlap w/ train={len(ipo_name_hits)}: {ipo_name_hits[:5]})", flush=True)

    # 1. Encode all pre-IPO 424B4 business descriptions across 6 neural models (cached to .npz)
    emb_cache_p = PE_DIR / "post2020_ipo_embeddings.npz"
    texts = ipo_df["preipo_text"].tolist()
    embs: dict[str, np.ndarray] = {}

    if emb_cache_p.exists():
        z = np.load(emb_cache_p)
        if z["CompanySim-N"].shape[0] == len(ipo_df):
            embs = {k: z[k] for k in z.files}
            print(f"  [cache] Loaded {emb_cache_p.name}: {list(embs.keys())}", flush=True)

    if not embs:
        print("\n[1/6] Encoding bge-m3...", flush=True)
        tok = AutoTokenizer.from_pretrained("BAAI/bge-m3", cache_dir=LOCAL_HF_HUB, local_files_only=True)
        mdl = AutoModel.from_pretrained("BAAI/bge-m3", cache_dir=LOCAL_HF_HUB, local_files_only=True, dtype=torch.bfloat16).to("cuda:0").eval()
        embs["bge-m3"] = encode_texts(mdl, tok, texts, "", "cls", 1024, 32)
        del mdl; gc.collect(); torch.cuda.empty_cache()

        nemo_id = "nvidia/Nemotron-3-Embed-8B-BF16"
        nemo_rev = "13f9e0c9178f17da61b3f311a40b7c5b4d47860f"
        tok = AutoTokenizer.from_pretrained(nemo_id, revision=nemo_rev, cache_dir=LOCAL_HF_HUB, local_files_only=True, trust_remote_code=True)
        tok.padding_side = "right"
        for lbl, mname, adp in [
            ("[2/6]", "Base-N", None),
            ("[3/6]", "CompanySim-N", str(RUNS_DIR / "companysim_nemotron3_8b_flagship_mrl/checkpoint-600")),
        ]:
            print(f"{lbl} Encoding {mname} ({len(texts)} pre-IPO texts)...", flush=True)
            mdl = load_hybrid_8b(nemo_id, revision=nemo_rev, adapter=adp)
            embs[mname] = encode_texts(mdl, tok, texts, "query: ", "mean", 1024, 4)
            del mdl; gc.collect(); torch.cuda.empty_cache()

        qwen_id = "Qwen/Qwen3-Embedding-8B"
        tok = AutoTokenizer.from_pretrained(qwen_id, cache_dir=LOCAL_HF_HUB, local_files_only=True, trust_remote_code=True)
        tok.padding_side = "left"
        for lbl, mname, adp in [
            ("[4/6]", "Base-Q", None),
            ("[5/6]", "TaxOnly-Q", str(RUNS_DIR / "companysim_qwen3_8b_ablation_taxonomy_only/checkpoint-250")),
            ("[6/6]", "CompanySim-Q", str(RUNS_DIR / "companysim_qwen3_8b_flagship_mrl/checkpoint-600")),
        ]:
            print(f"{lbl} Encoding {mname} ({len(texts)} pre-IPO texts)...", flush=True)
            mdl = load_hybrid_8b(qwen_id, adapter=adp)
            embs[mname] = encode_texts(mdl, tok, texts, QWEN_Q_PREFIX, "last_token", 1024, 4)
            del mdl; gc.collect(); torch.cuda.empty_cache()

        np.savez_compressed(emb_cache_p, **{k: v.astype(np.float32) for k, v in embs.items()})
        print(f"  Saved {emb_cache_p.name} ({time.time()-t0:.1f}s)", flush=True)

    # 2. Retrieve Top-10 public comps from 5,724-firm 2020 SEC 10-K gallery for ALL models & baselines
    gallery_files = {
        "bge-m3": "bge_m3.npz",
        "Base-Q": "A0_qwen3_8b.npz",
        "TaxOnly-Q": "A1_qwen3_8b_tax.npz",
        "CompanySim-Q": "A3_qwen3_8b.npz",
        "Base-N": "A0_nemotron3_8b.npz",
        "CompanySim-N": "A5_nemotron3_8b.npz",
    }

    top10_by_model: dict[str, np.ndarray] = {}
    # SIC-4 baseline (random deterministic seed 42 within same 4-digit SIC)
    sic_to_idxs: dict[str, list[int]] = defaultdict(list)
    for gi, s4 in enumerate(sec_sic4):
        if s4:
            sic_to_idxs[s4].append(gi)
    rng_sic = np.random.default_rng(42)
    sic_top10 = np.full((len(ipo_df), 10), -1, dtype=np.int32)
    for i, s4 in enumerate(ipo_df["sic4"].astype(str)):
        pool = sic_to_idxs.get(s4, [])
        if pool:
            picks = rng_sic.choice(pool, size=min(10, len(pool)), replace=False)
            sic_top10[i, : len(picks)] = picks
    top10_by_model["SIC-4"] = sic_top10

    print("\nBuilding BM25 Top-10 over 5,724 2020 10-Ks...", flush=True)
    top10_by_model["BM25"] = build_bm25_topk(texts, sec_df["raw_text"].fillna("").astype(str).tolist(), k=10)

    eval_neural = [
        ("bge-m3", "bge-m3", 1024),
        ("Base-Q (1024d)", "Base-Q", 1024),
        ("TaxOnly-Q (1024d)", "TaxOnly-Q", 1024),
        ("CompanySim-Q (1024d)", "CompanySim-Q", 1024),
        ("Base-N (1024d)", "Base-N", 1024),
        ("CompanySim-N (512d)", "CompanySim-N", 512),
        ("CompanySim-N (1024d)", "CompanySim-N", 1024),
        ("CompanySim-N (4096d)", "CompanySim-N", 4096),
    ]
    for label, mkey, dim in eval_neural:
        q = embs[mkey][:, :dim].astype(np.float32)
        q = q / np.linalg.norm(q, axis=1, keepdims=True).clip(min=1e-8)
        d = np.load(CACHE_DIR / gallery_files[mkey])["sec_raw_d"][:, :dim].astype(np.float32)
        d = d / np.linalg.norm(d, axis=1, keepdims=True).clip(min=1e-8)
        sims = q @ d.T
        t10 = np.empty((len(ipo_df), 10), dtype=np.int32)
        for i in range(len(ipo_df)):
            sc = sims[i]
            top = np.argpartition(-sc, 10)[:10]
            t10[i] = top[np.argsort(-sc[top])]
        top10_by_model[label] = t10

    # ==========================================================================
    # BENCHMARK 1: POST-IPO DEF 14A BOARD PUBLIC PEER RECOVERY
    # ==========================================================================
    peer_sets_all: list[set[int]] = []
    peer_sets_xsic: list[set[int]] = []
    for i, r in ipo_df.iterrows():
        c_list = r["peers_in_2020_ciks"]
        if isinstance(c_list, np.ndarray):
            c_list = c_list.tolist()
        idxs = {cik_to_idx[c] for c in (c_list or []) if c in cik_to_idx}
        peer_sets_all.append(idxs)
        s4 = str(r["sic4"])
        peer_sets_xsic.append({j for j in idxs if sec_sic4[j] != s4})

    q_all = [i for i, ps in enumerate(peer_sets_all) if len(ps) >= 1]
    q_xsic = [i for i, ps in enumerate(peer_sets_xsic) if len(ps) >= 1]
    q_pe = [i for i in q_all if bool(ipo_df.iloc[i]["is_pe_backed"])]
    q_late = [i for i in q_all if int(ipo_df.iloc[i]["ipo_year"]) >= 2023]

    total_links = sum(len(peer_sets_all[i]) for i in q_all)
    xsic_links = sum(len(peer_sets_xsic[i]) for i in q_all)
    xsic_share = xsic_links / max(total_links, 1) * 100.0
    print(f"\n=== BENCHMARK 1: POST-IPO PUBLIC PEER RECOVERY (N={len(q_all)}, PE-backed={len(q_pe)}, 2023-25={len(q_late)}, Cross-SIC share={xsic_share:.1f}%) ===")

    peer_results: dict[str, Any] = {
        "n_all": len(q_all), "n_xsic": len(q_xsic), "n_pe_backed": len(q_pe), "n_late_2023_2025": len(q_late),
        "total_links": total_links, "cross_sic_share_pct": round(xsic_share, 1),
        "models": {}, "sigtests": {},
    }
    per_q_ndcg: dict[str, np.ndarray] = {}
    per_q_xsic: dict[str, np.ndarray] = {}
    per_q_pe: dict[str, np.ndarray] = {}

    for mlabel, t10 in top10_by_model.items():
        nd_all = np.array([ndcg_at_k(t10[i][t10[i] >= 0], peer_sets_all[i], 10) for i in q_all])
        hit_all = np.array([1.0 if any(int(j) in peer_sets_all[i] for j in t10[i] if j >= 0) else 0.0 for i in q_all])
        mrr_all = np.array([mrr_at_k(t10[i][t10[i] >= 0], peer_sets_all[i], 10) for i in q_all])
        nd_xs = np.array([ndcg_at_k(t10[i][t10[i] >= 0], peer_sets_xsic[i], 10) for i in q_xsic])
        nd_pe = np.array([ndcg_at_k(t10[i][t10[i] >= 0], peer_sets_all[i], 10) for i in q_pe])
        nd_lt = np.array([ndcg_at_k(t10[i][t10[i] >= 0], peer_sets_all[i], 10) for i in q_late]) if q_late else np.array([])

        per_q_ndcg[mlabel] = nd_all
        per_q_xsic[mlabel] = nd_xs
        per_q_pe[mlabel] = nd_pe
        peer_results["models"][mlabel] = {
            "ndcg10_all": round(float(nd_all.mean() * 100), 2),
            "hit10_all": round(float(hit_all.mean() * 100), 1),
            "mrr10_all": round(float(mrr_all.mean() * 100), 2),
            "ndcg10_xsic": round(float(nd_xs.mean() * 100), 2),
            "ndcg10_pe_backed": round(float(nd_pe.mean() * 100), 2) if len(nd_pe) else None,
            "ndcg10_2023_2025": round(float(nd_lt.mean() * 100), 2) if len(nd_lt) else None,
        }
        print(f"  {mlabel:22s} | NDCG@10={nd_all.mean()*100:5.1f}% Hit@10={hit_all.mean()*100:5.1f}% MRR={mrr_all.mean()*100:5.1f}% | x-SIC={nd_xs.mean()*100:5.1f}% | PE={nd_pe.mean()*100:5.1f}% | 23-25={nd_lt.mean()*100 if len(nd_lt) else 0:5.1f}%")

    peer_results["sigtests"] = {
        "CompanySimN_vs_BaseN_all": paired_t_boot(per_q_ndcg["CompanySim-N (1024d)"], per_q_ndcg["Base-N (1024d)"]),
        "CompanySimN_vs_TaxOnlyQ_all": paired_t_boot(per_q_ndcg["CompanySim-N (1024d)"], per_q_ndcg["TaxOnly-Q (1024d)"]),
        "CompanySimN_vs_BM25_all": paired_t_boot(per_q_ndcg["CompanySim-N (1024d)"], per_q_ndcg["BM25"]),
        "CompanySimN_vs_SIC4_all": paired_t_boot(per_q_ndcg["CompanySim-N (1024d)"], per_q_ndcg["SIC-4"]),
        "CompanySimN_vs_BaseN_xsic": paired_t_boot(per_q_xsic["CompanySim-N (1024d)"], per_q_xsic["Base-N (1024d)"]),
        "CompanySimN_vs_BaseN_pe": paired_t_boot(per_q_pe["CompanySim-N (1024d)"], per_q_pe["Base-N (1024d)"]),
        "TaxOnlyQ_vs_BaseQ_all": paired_t_boot(per_q_ndcg["TaxOnly-Q (1024d)"], per_q_ndcg["Base-Q (1024d)"]),
        "TaxOnlyQ_vs_BaseQ_xsic": paired_t_boot(per_q_xsic["TaxOnly-Q (1024d)"], per_q_xsic["Base-Q (1024d)"]),
        "CompanySimQ_vs_BaseQ_all": paired_t_boot(per_q_ndcg["CompanySim-Q (1024d)"], per_q_ndcg["Base-Q (1024d)"]),
    }

    # ==========================================================================
    # BENCHMARK 2 & 3: POST-IPO RETURN COMOVEMENT (2021-2025 FF5) & EV/SALES VALUATION
    # ==========================================================================
    print("\nFetching Yahoo Finance monthly returns (2021-2025) & FF5 factors for IPO firms + retrieved public gallery peers...", flush=True)
    needed_gallery_idxs = set()
    for t10 in top10_by_model.values():
        needed_gallery_idxs.update(int(j) for j in t10.ravel() if j >= 0)
    ipo_tickers = [str(t or "").strip() for t in ipo_df["ticker"]]
    gal_tickers_needed = {sec_tickers[j] for j in needed_gallery_idxs if sec_tickers[j]}
    all_tickers = sorted(set(t for t in ipo_tickers if t) | gal_tickers_needed)

    ff5_df = fetch_ff5_2021_2025()
    yf_data = fetch_yahoo_monthly_batch(all_tickers, PE_DIR / "post2020_ipo_yahoo_2021_2025.jsonl")

    # Build monthly return panel (2021-02 .. 2025-12) and FF5-residualized panel
    yms = sorted([ym for ym in ff5_df["ym"] if "2021-02" <= ym <= "2025-12"])
    ym_to_col = {ym: i for i, ym in enumerate(yms)}
    T = len(yms)
    ff5_sub = ff5_df.set_index("ym").loc[yms]
    X_ff5 = np.column_stack([
        np.ones(T),
        ff5_sub["mkt_rf"].values, ff5_sub["smb"].values, ff5_sub["hml"].values,
        ff5_sub["rmw"].values, ff5_sub["cma"].values,
    ])
    rf_vec = ff5_sub["rf"].values

    def build_ret_matrix(tk_list: list[str]) -> tuple[np.ndarray, np.ndarray]:
        raw = np.full((len(tk_list), T), np.nan, dtype=np.float64)
        for i, tk in enumerate(tk_list):
            rec = yf_data.get(tk)
            if not rec or not rec.get("ok"):
                continue
            for ym, rv in rec["rets"].items():
                c = ym_to_col.get(ym)
                if c is not None and math.isfinite(rv):
                    raw[i, c] = rv
        # Monthly winsorize [1%, 99%] across cross-section
        for c in range(T):
            v = raw[:, c]
            ok = np.isfinite(v)
            if ok.sum() >= 20:
                lo, hi = np.percentile(v[ok], [1, 99])
                raw[ok, c] = np.clip(v[ok], lo, hi)
        # EW-demeaned and FF5-residualized (ridge 0.005 on slopes, >= 18 valid months)
        ew = raw - np.nanmean(raw, axis=0, keepdims=True)
        ff5_res = np.full_like(raw, np.nan)
        pen = np.diag([0.0, 0.005, 0.005, 0.005, 0.005, 0.005])
        for i in range(len(tk_list)):
            ok = np.isfinite(raw[i])
            if ok.sum() < 18:
                continue
            Xi = X_ff5[ok]
            yi = raw[i, ok] - rf_vec[ok]
            beta = np.linalg.solve(Xi.T @ Xi + pen, Xi.T @ yi)
            beta[1:] = np.clip(beta[1:], -3.0, 4.0)
            ff5_res[i, ok] = yi - Xi @ beta
        return ew, ff5_res

    # Combine IPO firms + gallery firms in one matrix so EW-demeaning uses full market cross-section
    gal_idx_list = sorted(needed_gallery_idxs)
    gal_pos = {gi: len(ipo_df) + pos for pos, gi in enumerate(gal_idx_list)}
    comb_tickers = ipo_tickers + [sec_tickers[gi] for gi in gal_idx_list]
    comb_ew, comb_ff5 = build_ret_matrix(comb_tickers)
    ipo_ew, ipo_ff5 = comb_ew[: len(ipo_df)], comb_ff5[: len(ipo_df)]

    def build_peer_port_mat(t10: np.ndarray, source_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pm = np.full((len(ipo_df), T), np.nan, dtype=np.float64)
        n_valid_peers = np.zeros(len(ipo_df), dtype=np.int32)
        for i in range(len(ipo_df)):
            p_rows = []
            for gi in t10[i]:
                if gi >= 0 and int(gi) in gal_pos:
                    r_vec = source_mat[gal_pos[int(gi)]]
                    if np.isfinite(r_vec).sum() >= 18:
                        p_rows.append(r_vec)
            n_valid_peers[i] = len(p_rows)
            if len(p_rows) >= 3:
                arr = np.vstack(p_rows)
                # Average available peers per month (requiring >= 2 peers active that month)
                cnt = np.isfinite(arr).sum(axis=0)
                with np.errstate(invalid="ignore"):
                    mean_v = np.nanmean(arr, axis=0)
                mean_v[cnt < 2] = np.nan
                pm[i] = mean_v
        return pm, n_valid_peers

    # Common support across all main models (where IPO firm has >=18 valid FF5 months AND all compared models have >=3 valid peers)
    compare_ret_models = ["SIC-4", "BM25", "bge-m3", "Base-Q (1024d)", "TaxOnly-Q (1024d)", "CompanySim-Q (1024d)", "Base-N (1024d)", "CompanySim-N (512d)", "CompanySim-N (1024d)", "CompanySim-N (4096d)"]
    peer_pm_ff5: dict[str, np.ndarray] = {}
    peer_pm_ew: dict[str, np.ndarray] = {}
    cs_mask = np.isfinite(ipo_ff5).sum(axis=1) >= 18
    for ml in compare_ret_models:
        pm_f, nv_f = build_peer_port_mat(top10_by_model[ml], comb_ff5)
        pm_e, _ = build_peer_port_mat(top10_by_model[ml], comb_ew)
        peer_pm_ff5[ml] = pm_f
        peer_pm_ew[ml] = pm_e
        # Require >= 3 valid peers on all non-SIC baselines (SIC-4 may be sparse; check common support both with & without SIC-4)
        if ml != "SIC-4":
            cs_mask &= (nv_f >= 3) & ((np.isfinite(ipo_ff5) & np.isfinite(pm_f)).sum(axis=1) >= 12)
    cs_idx = np.flatnonzero(cs_mask)
    cs_with_sic = np.flatnonzero(cs_mask & ((np.isfinite(ipo_ff5) & np.isfinite(peer_pm_ff5["SIC-4"])).sum(axis=1) >= 12))

    print(f"\n=== BENCHMARK 2: POST-IPO RETURN COMOVEMENT (2021-2025, N={len(cs_idx)} common support; N={len(cs_with_sic)} w/ SIC-4) ===")
    ret_results: dict[str, Any] = {"n_common_support": int(len(cs_idx)), "n_with_sic4": int(len(cs_with_sic)), "n_months": T, "models": {}, "sigtests": {}}

    def avg_corr_simple(x: np.ndarray, y: np.ndarray) -> float:
        cs = []
        for i in range(len(x)):
            m = np.isfinite(x[i]) & np.isfinite(y[i])
            if m.sum() >= 12:
                c = np.corrcoef(x[i, m], y[i, m])[0, 1]
                if np.isfinite(c):
                    cs.append(c)
        return round(float(np.mean(cs) * 100.0), 2) if cs else np.nan

    for ml in compare_ret_models:
        idx_use = cs_with_sic if ml == "SIC-4" else cs_idx
        ff5_c = avg_corr_simple(ipo_ff5[idx_use], peer_pm_ff5[ml][idx_use])
        ew_c = avg_corr_simple(ipo_ew[idx_use], peer_pm_ew[ml][idx_use])
        ret_results["models"][ml] = {"ff5_corr": ff5_c, "ew_corr": ew_c, "n": int(len(idx_use))}
        print(f"  {ml:22s} | FF5 Corr={ff5_c:5.2f}% | EW Corr={ew_c:5.2f}% (N={len(idx_use)})")

    if len(cs_idx) >= 20:
        ret_results["sigtests"] = {
            "FF5_CompanySimN_vs_BaseN": block_boot_return_corr(ipo_ff5[cs_idx], peer_pm_ff5["CompanySim-N (1024d)"][cs_idx], peer_pm_ff5["Base-N (1024d)"][cs_idx]),
            "FF5_CompanySimN_vs_TaxOnlyQ": block_boot_return_corr(ipo_ff5[cs_idx], peer_pm_ff5["CompanySim-N (1024d)"][cs_idx], peer_pm_ff5["TaxOnly-Q (1024d)"][cs_idx]),
            "FF5_CompanySimN_vs_BM25": block_boot_return_corr(ipo_ff5[cs_idx], peer_pm_ff5["CompanySim-N (1024d)"][cs_idx], peer_pm_ff5["BM25"][cs_idx]),
            "FF5_CompanySimN_vs_SIC4": block_boot_return_corr(ipo_ff5[cs_with_sic], peer_pm_ff5["CompanySim-N (1024d)"][cs_with_sic], peer_pm_ff5["SIC-4"][cs_with_sic]),
            "FF5_TaxOnlyQ_vs_BaseQ": block_boot_return_corr(ipo_ff5[cs_idx], peer_pm_ff5["TaxOnly-Q (1024d)"][cs_idx], peer_pm_ff5["Base-Q (1024d)"][cs_idx]),
            "EW_CompanySimN_vs_BaseN": block_boot_return_corr(ipo_ew[cs_idx], peer_pm_ew["CompanySim-N (1024d)"][cs_idx], peer_pm_ew["Base-N (1024d)"][cs_idx]),
        }
        print("\n  Return Comovement Block-Bootstrap Tests (10,000 draws, Blk-3):")
        for k, v in ret_results["sigtests"].items():
            print(f"    {k:32s}: {v['a']:.2f} vs {v['b']:.2f} | delta={v['delta']:+.2f} CI={v['ci95']} cross0={v['cross_zero_draws']}/{v['n_draws']} p={v['p_str']}")

    # ==========================================================================
    # BENCHMARK 3: CONTEMPORANEOUS PRIVATE-TO-PUBLIC EXIT EV/SALES VALUATION
    # ==========================================================================
    print("\nFetching SEC XBRL annual EV/Sales (2021-2025) for IPO firms & retrieved gallery peers...", flush=True)
    xbrl_pairs = [(str(r["cik"]).zfill(10), str(r["ticker"] or "").strip()) for _, r in ipo_df.iterrows() if r["ticker"]]
    xbrl_pairs += [(sec_ciks[gi], sec_tickers[gi]) for gi in gal_idx_list if sec_tickers[gi]]
    # Deduplicate by CIK
    xbrl_unique = list({c: (c, tk) for c, tk in xbrl_pairs}.values())
    ev_by_cik = fetch_xbrl_annual_ev_sales(xbrl_unique, PE_DIR / "post2020_ipo_xbrl_ev_sales.jsonl", yf_data)

    # For each IPO firm, pick its earliest post-IPO fiscal year with valid EV/Sales (prefer ipo_year, else ipo_year+1)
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

    # Winsorize IPO target log(EV/Sales) at [2%, 98%]
    if len(ipo_target_log_ev) >= 20:
        vals_all = np.array(list(ipo_target_log_ev.values()))
        lo_w, hi_w = np.percentile(vals_all, [2, 98])
        for i in list(ipo_target_log_ev.keys()):
            ipo_target_log_ev[i] = float(np.clip(ipo_target_log_ev[i], lo_w, hi_w))

    # For each model, predict each IPO's log(EV/Sales) as median same-year log(EV/Sales) of its Top-10 retrieved peers
    pred_ev_by_model: dict[str, dict[int, float]] = {ml: {} for ml in compare_ret_models}
    for ml in compare_ret_models:
        t10 = top10_by_model[ml]
        for i, yr_s in ipo_target_yr.items():
            p_vals = []
            for gi in t10[i]:
                if gi < 0:
                    continue
                d_ev = ev_by_cik.get(sec_ciks[int(gi)], {})
                v = d_ev.get(yr_s)
                if v and v > 0:
                    p_vals.append(math.log(v))
            if len(p_vals) >= 3:
                pred_ev_by_model[ml][i] = float(np.median(p_vals))

    # Common support across all non-SIC models (and separately with SIC-4)
    ev_cs = sorted(set.intersection(*[set(pred_ev_by_model[ml].keys()) for ml in compare_ret_models if ml != "SIC-4"]))
    ev_cs_sic = sorted(set(ev_cs) & set(pred_ev_by_model["SIC-4"].keys()))
    print(f"\n=== BENCHMARK 3: CONTEMPORANEOUS PRIVATE-TO-PUBLIC EV/SALES VALUATION (N={len(ev_cs)}; w/ SIC-4 N={len(ev_cs_sic)}) ===")
    val_results: dict[str, Any] = {"n_common_support": len(ev_cs), "n_with_sic4": len(ev_cs_sic), "models": {}, "sigtests": {}}

    if len(ev_cs) >= 20:
        y_cs = np.array([ipo_target_log_ev[i] for i in ev_cs])
        y_cs_sic = np.array([ipo_target_log_ev[i] for i in ev_cs_sic])
        for ml in compare_ret_models:
            if ml == "SIC-4":
                if len(ev_cs_sic) >= 10:
                    p_v = np.array([pred_ev_by_model[ml][i] for i in ev_cs_sic])
                    m_d = eval_r2_mdape(y_cs_sic, p_v)
                    m_d["n"] = len(ev_cs_sic)
                    val_results["models"][ml] = m_d
                    print(f"  {ml:22s} | R2_OOS={m_d['r2_oos']:6.1f}% | Pearson r2={m_d['pearson_r2']:5.1f}% | MdAPE={m_d['mdape']:5.1f}% (N={len(ev_cs_sic)})")
            else:
                p_v = np.array([pred_ev_by_model[ml][i] for i in ev_cs])
                m_d = eval_r2_mdape(y_cs, p_v)
                m_d["n"] = len(ev_cs)
                val_results["models"][ml] = m_d
                print(f"  {ml:22s} | R2_OOS={m_d['r2_oos']:6.1f}% | Pearson r2={m_d['pearson_r2']:5.1f}% | MdAPE={m_d['mdape']:5.1f}% (N={len(ev_cs)})")

        p_csn = np.array([pred_ev_by_model["CompanySim-N (1024d)"][i] for i in ev_cs])
        p_bn = np.array([pred_ev_by_model["Base-N (1024d)"][i] for i in ev_cs])
        p_tq = np.array([pred_ev_by_model["TaxOnly-Q (1024d)"][i] for i in ev_cs])
        p_bq = np.array([pred_ev_by_model["Base-Q (1024d)"][i] for i in ev_cs])
        p_bm = np.array([pred_ev_by_model["BM25"][i] for i in ev_cs])
        val_results["sigtests"] = {
            "CompanySimN_vs_BaseN": boot_r2_diff(y_cs, p_csn, p_bn),
            "CompanySimN_vs_TaxOnlyQ": boot_r2_diff(y_cs, p_csn, p_tq),
            "CompanySimN_vs_BM25": boot_r2_diff(y_cs, p_csn, p_bm),
            "TaxOnlyQ_vs_BaseQ": boot_r2_diff(y_cs, p_tq, p_bq),
        }
        if len(ev_cs_sic) >= 20:
            p_csn_s = np.array([pred_ev_by_model["CompanySim-N (1024d)"][i] for i in ev_cs_sic])
            p_sic_s = np.array([pred_ev_by_model["SIC-4"][i] for i in ev_cs_sic])
            val_results["sigtests"]["CompanySimN_vs_SIC4"] = boot_r2_diff(y_cs_sic, p_csn_s, p_sic_s)
        print("\n  EV/Sales Valuation Bootstrap Tests:")
        for k, v in val_results["sigtests"].items():
            print(f"    {k:28s}: {v['a']:.1f}% vs {v['b']:.1f}% | delta={v['delta']:+.1f} CI={v['ci95']} p={v['p']:.4f}")

    # Save sample PE-backed IPO examples for case inspection
    pe_examples = []
    for pos, i in enumerate(q_pe):
        r = ipo_df.iloc[i]
        t10_csn = top10_by_model["CompanySim-N (1024d)"][i]
        pe_examples.append({
            "cik": r["cik"], "ticker": r["ticker"], "name": r["name"], "sic4": r["sic4"],
            "ipo_date": r["ipo_date"], "sponsors": list(r["sponsor_hits"])[:5] if hasattr(r["sponsor_hits"], "__iter__") else [],
            "n_gold_peers": len(peer_sets_all[i]),
            "ndcg_CompanySimN": round(float(per_q_pe["CompanySim-N (1024d)"][pos] * 100), 1),
            "ndcg_BaseN": round(float(per_q_pe["Base-N (1024d)"][pos] * 100), 1),
            "ndcg_BM25": round(float(per_q_pe["BM25"][pos] * 100), 1),
            "top5_CompanySimN": [f"{sec_names[j]} ({sec_sic4[j]})" + ("*" if int(j) in peer_sets_all[i] else "") for j in t10_csn[:5]],
        })

    full_report = {
        "n_ipo_corpus_valid_text": len(ipo_df),
        "n_zero_2020_overlap": len(ipo_df),
        "ipo_year_counts": {str(k): int(v) for k, v in ipo_df["ipo_year"].value_counts().sort_index().items()},
        "benchmark1_post_ipo_peers": peer_results,
        "benchmark2_post_ipo_returns": ret_results,
        "benchmark3_post_ipo_ev_sales": val_results,
        "pe_backed_examples": sorted(pe_examples, key=lambda x: -x["ndcg_CompanySimN"])[:25],
    }
    (OUT_DIR / "pe_post2020_ipo_audit.json").write_text(json.dumps(full_report, indent=2, ensure_ascii=False))
    print(f"\nSaved {OUT_DIR / 'pe_post2020_ipo_audit.json'} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
