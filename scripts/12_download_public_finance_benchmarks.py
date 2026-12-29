#!/usr/bin/env python3
"""Download and construct 100% open public-firm benchmark datasets under COMPANYSIM_DATA_ROOT.

Builds (all strictly in ./data/public_benchmarks/):
  1. Crosswalks (Wenzhi-Ding/Std_Security_Code + SEC company_tickers_exchange.json):
       - cik_gvkey.parquet, cik_cusip.parquet, cik_ticker.parquet
  2. Hoberg & Phillips TNIC-3 (JPE 2016) & ETNIC-3 (JF 2024, Doc2Vec) for 2020:
       - hp_tnic3_2020.parquet, hp_etnic3_2020.parquet (mapped to our 5,724 SEC CIKs)
  3. S&P 500 GICS Sector & Sub-Industry Constituents (datasets/s-and-p-500-companies):
       - sp500_gics.parquet (mapped to our SEC 2020 10-K corpus)
  4. FinanceMTEB/WikiCompany2Industry-en (EMNLP 2025 FinMTEB):
       - wikicompany2industry.parquet
  5. SEC EDGAR XBRL companyfacts.zip -> FY2020 & FY2021 Fundamentals:
       - sec_xbrl_fundamentals.parquet (Revenue, GrossProfit, OperatingIncome, NetIncome,
         Assets, Equity, LongTermDebt, Cash, RnD, SharesOutstanding, DA)
  6. SEC Form 13F Institutional Co-Holdings (2020Q4 + 2021Q1, Gabaix et al. 2025):
       - sec_13f_coholdings_2020q4_2021q1.parquet (top co-held CIK pairs + sparse matrix)
  7. Monthly Stock Returns (2019-01 to 2022-12) + Dec-2020 Price via Yahoo Finance Chart API:
       - sec_monthly_returns_2019_2022.parquet
"""
from __future__ import annotations

import concurrent.futures as cf
import io
import json
import os
import re
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from scipy import sparse

# Keep ALL caches and temp files under COMPANYSIM_DATA_ROOT (never fill root NVMe!)
T18_ROOT = Path(os.environ.get("COMPANYSIM_DATA_ROOT", "."))
os.environ["HF_HOME"] = str(T18_ROOT / "hf_cache")
os.environ["HF_DATASETS_CACHE"] = str(T18_ROOT / "hf_cache/datasets")
os.environ["TMPDIR"] = str(T18_ROOT / "tmp")
(T18_ROOT / "tmp").mkdir(parents=True, exist_ok=True)

RAW_DIR = T18_ROOT / "data/raw"
BENCH_DIR = T18_ROOT / "data/benchmarks"
OUT_DIR = T18_ROOT / "data/public_benchmarks"
RAW_PUB = OUT_DIR / "raw_downloads"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RAW_PUB.mkdir(parents=True, exist_ok=True)

SEC_HEADERS = {"User-Agent": "CompanySimResearch your-email@example.com"}
BROWSER_HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"}


def download_file(url: str, dst: Path, headers: dict[str, str] | None = None, min_bytes: int = 100) -> Path:
    if dst.exists() and dst.stat().st_size >= min_bytes:
        print(f"  [cache] {dst.name} ({dst.stat().st_size / 1e6:.2f} MB)", flush=True)
        return dst
    tmp = dst.with_suffix(dst.suffix + ".part")
    print(f"  [download] {url} -> {dst.name}", flush=True)
    with requests.get(url, headers=headers or BROWSER_HEADERS, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        got = 0
        t0 = time.time()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    got += len(chunk)
                    if total > 20_000_000 and got % (100 * 1024 * 1024) < 1024 * 1024:
                        print(f"    ... {got/1e6:.0f}/{total/1e6:.0f} MB ({time.time()-t0:.1f}s)", flush=True)
    tmp.replace(dst)
    print(f"  [done] {dst.name} ({dst.stat().st_size / 1e6:.2f} MB)", flush=True)
    return dst


def norm_cik(val: Any) -> str | None:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    s = re.sub(r"\D", "", str(val).split(".")[0])
    if not s:
        return None
    return s.zfill(10)


def step1_crosswalks_and_sp500(sec_df: pd.DataFrame) -> dict[str, Any]:
    print("\n=== STEP 1: Crosswalks (CIK-GVKEY, CIK-CUSIP, CIK-Ticker) & S&P 500 GICS ===", flush=True)
    base_wd = "https://raw.githubusercontent.com/Wenzhi-Ding/Std_Security_Code/main/other"
    for fname in ["cik_gvkey.pq", "cik_cusip.pq", "cik_ticker.pq"]:
        download_file(f"{base_wd}/{fname}", RAW_PUB / fname)

    sp500_csv = download_file(
        "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv",
        RAW_PUB / "sp500_constituents.csv",
    )

    sec_ciks = set(sec_df["cik"])
    sp500 = pd.read_csv(sp500_csv)
    sp500["cik"] = sp500["CIK"].apply(norm_cik)
    sp500_clean = sp500.rename(
        columns={
            "Symbol": "symbol",
            "Security": "security",
            "GICS Sector": "gics_sector",
            "GICS Sub-Industry": "gics_sub_industry",
        }
    )[["cik", "symbol", "security", "gics_sector", "gics_sub_industry"]].dropna(subset=["cik"])
    sp500_clean["in_sec_10k"] = sp500_clean["cik"].isin(sec_ciks)
    sp500_clean.to_parquet(OUT_DIR / "sp500_gics.parquet", index=False)
    print(
        f"  S&P 500 GICS: {len(sp500_clean)} constituents, "
        f"{int(sp500_clean['in_sec_10k'].sum())} matched in our 5,724 SEC 2020 10-K corpus "
        f"({sp500_clean['gics_sector'].nunique()} sectors, {sp500_clean['gics_sub_industry'].nunique()} sub-industries)",
        flush=True,
    )

    # Load CIK-GVKEY
    cg = pd.read_parquet(RAW_PUB / "cik_gvkey.pq")
    print(f"  cik_gvkey.pq: shape={cg.shape}, cols={list(cg.columns)}", flush=True)
    cik_col = [c for c in cg.columns if "cik" in c.lower()][0]
    gv_col = [c for c in cg.columns if "gvkey" in c.lower()][0]
    cg["cik_norm"] = cg[cik_col].apply(norm_cik)
    cg["gvkey_int"] = pd.to_numeric(cg[gv_col], errors="coerce").dropna().astype(int)
    cg = cg.dropna(subset=["cik_norm", "gvkey_int"])
    cg["gvkey_int"] = cg["gvkey_int"].astype(int)
    # Prefer rows with latest linkenddt if present
    date_cols = [c for c in cg.columns if "end" in c.lower() or "date" in c.lower() or "year" in c.lower()]
    if date_cols:
        cg = cg.sort_values(date_cols[-1], ascending=False, na_position="first")
    gvkey_to_cik: dict[int, str] = {}
    for row in cg.itertuples(index=False):
        gv = int(getattr(row, "gvkey_int"))
        ck = getattr(row, "cik_norm")
        if ck in sec_ciks and gv not in gvkey_to_cik:
            gvkey_to_cik[gv] = ck
    # Also map any remaining gvkeys (even outside 5,724, though we focus on in-corpus)
    print(f"  Mapped {len(gvkey_to_cik)} unique GVKEYs -> {len(set(gvkey_to_cik.values()))} of our 5,724 SEC CIKs", flush=True)

    # Load CIK-CUSIP
    cc = pd.read_parquet(RAW_PUB / "cik_cusip.pq")
    print(f"  cik_cusip.pq: shape={cc.shape}, cols={list(cc.columns)}", flush=True)
    cc_cik_col = [c for c in cc.columns if "cik" in c.lower()][0]
    cc_cus_col = [c for c in cc.columns if "cusip" in c.lower()][0]
    cc["cik_norm"] = cc[cc_cik_col].apply(norm_cik)
    cc["cusip9"] = cc[cc_cus_col].astype(str).str.strip().str.upper()
    cc["cusip6"] = cc["cusip9"].str[:6]
    cusip9_to_cik: dict[str, str] = {}
    cusip6_to_cik: dict[str, str] = {}
    for ck, c9, c6 in zip(cc["cik_norm"], cc["cusip9"], cc["cusip6"]):
        if ck in sec_ciks:
            if len(c9) >= 8 and c9[:8] not in cusip9_to_cik:
                cusip9_to_cik[c9[:8]] = ck
            if len(c6) == 6 and c6 not in cusip6_to_cik:
                cusip6_to_cik[c6] = ck
    print(f"  Mapped {len(cusip9_to_cik)} CUSIP-8 / {len(cusip6_to_cik)} CUSIP-6 -> SEC CIKs", flush=True)

    # Build comprehensive CIK -> list of candidate tickers for Yahoo Finance
    cik_to_tickers: dict[str, list[str]] = defaultdict(list)
    def add_t(ck: str | None, t: Any) -> None:
        if not ck or ck not in sec_ciks or t is None or (isinstance(t, float) and np.isnan(t)):
            return
        for tok in re.split(r"[,;\s|]+", str(t).strip().upper()):
            tok = tok.strip()
            if tok and tok not in ("NONE", "NAN", "NULL", "N/A") and len(tok) <= 8:
                if tok not in cik_to_tickers[ck]:
                    cik_to_tickers[ck].append(tok)

    # Source A: eval_sec_corpus.parquet
    for ck, tk in zip(sec_df["cik"], sec_df["tickers"]):
        add_t(ck, tk)

    # Source B: SEC official company_tickers_exchange.json
    sec_tjson = RAW_DIR / "sec_edgar/company_tickers_exchange.json"
    if sec_tjson.exists():
        tj = json.loads(sec_tjson.read_text())
        fields = tj.get("fields", [])
        if "cik" in fields and "ticker" in fields:
            ic, it = fields.index("cik"), fields.index("ticker")
            for row in tj.get("data", []):
                add_t(norm_cik(row[ic]), row[it])

    # Source C: Wenzhi-Ding cik_ticker.pq
    ct = pd.read_parquet(RAW_PUB / "cik_ticker.pq")
    print(f"  cik_ticker.pq: shape={ct.shape}, cols={list(ct.columns)}", flush=True)
    ct_cik_col = [c for c in ct.columns if "cik" in c.lower()][0]
    ct_tk_col = [c for c in ct.columns if "tick" in c.lower()][0]
    for ck_raw, tk_raw in zip(ct[ct_cik_col], ct[ct_tk_col]):
        add_t(norm_cik(ck_raw), tk_raw)

    print(f"  Total SEC 10-K CIKs with >=1 candidate ticker: {len(cik_to_tickers)} / {len(sec_ciks)}", flush=True)
    return {
        "gvkey_to_cik": gvkey_to_cik,
        "cusip8_to_cik": cusip9_to_cik,
        "cusip6_to_cik": cusip6_to_cik,
        "cik_to_tickers": dict(cik_to_tickers),
    }


def step2_hoberg_phillips(gvkey_to_cik: dict[int, str]) -> None:
    print("\n=== STEP 2: Hoberg & Phillips TNIC-3 & ETNIC-3 (2020) ===", flush=True)
    hp_dir = RAW_DIR / "hoberg_phillips"
    for label, zname, inner_name, out_name in [
        ("TNIC-3", "tnic3_data.zip", "tnic3_data.txt", "hp_tnic3_2020.parquet"),
        ("ETNIC-3", "ETNIC3_data.zip", "ETNIC3_data.txt", "hp_etnic3_2020.parquet"),
    ]:
        out_p = OUT_DIR / out_name
        if out_p.exists() and out_p.stat().st_size > 100_000:
            df_ex = pd.read_parquet(out_p)
            print(f"  [cache] {out_name}: {len(df_ex)} edges, {df_ex['cik1'].nunique()} focal CIKs", flush=True)
            continue
        zp = hp_dir / zname
        t0 = time.time()
        rows = []
        years_seen = defaultdict(int)
        with zipfile.ZipFile(zp) as zf:
            with zf.open(inner_name) as f:
                header = f.readline().decode("utf-8", errors="ignore").strip().split()
                print(f"  [{label}] header={header}", flush=True)
                for line_b in f:
                    parts = line_b.decode("utf-8", errors="ignore").split()
                    if len(parts) < 4:
                        continue
                    yr = int(parts[0])
                    if yr < 2019 or yr > 2021:
                        continue
                    years_seen[yr] += 1
                    g1, g2 = int(parts[1]), int(parts[2])
                    c1 = gvkey_to_cik.get(g1)
                    c2 = gvkey_to_cik.get(g2)
                    if c1 and c2 and c1 != c2:
                        rows.append((yr, c1, c2, float(parts[3])))
        df = pd.DataFrame(rows, columns=["year", "cik1", "cik2", "score"])
        # Prefer year==2020; for any focal cik missing in 2020, keep 2019 or 2021 fallback in separate col
        df20 = df[df["year"] == 2020].copy()
        # Deduplicate (cik1, cik2) keeping max score
        df20 = df20.groupby(["cik1", "cik2"], as_index=False)["score"].max()
        df20.to_parquet(out_p, index=False)
        # Also save 2019-2021 union (best year per focal cik: 2020 > 2021 > 2019)
        df_all_out = OUT_DIR / out_name.replace("2020", "2019_2021")
        df.to_parquet(df_all_out, index=False)
        print(
            f"  [{label}] parsed in {time.time()-t0:.1f}s | raw rows (2019-2021)={dict(years_seen)} | "
            f"2020 in-corpus: {len(df20)} edges across {df20['cik1'].nunique()} focal CIKs",
            flush=True,
        )


def step3_finmteb_wikicompany() -> None:
    print("\n=== STEP 3: FinanceMTEB/WikiCompany2Industry-en ===", flush=True)
    out_p = OUT_DIR / "wikicompany2industry.parquet"
    if out_p.exists() and out_p.stat().st_size > 10_000:
        df = pd.read_parquet(out_p)
        print(f"  [cache] wikicompany2industry.parquet: shape={df.shape}", flush=True)
        return
    from datasets import load_dataset
    ds = load_dataset("FinanceMTEB/WikiCompany2Industry-en")
    print(f"  splits={list(ds.keys())}", flush=True)
    frames = []
    for sp, d in ds.items():
        pdf = d.to_pandas()
        pdf["split"] = sp
        frames.append(pdf)
    full = pd.concat(frames, ignore_index=True)
    full.to_parquet(out_p, index=False)
    print(f"  Saved wikicompany2industry.parquet: shape={full.shape}, cols={list(full.columns)}", flush=True)


def step4_sec_xbrl_fundamentals(sec_df: pd.DataFrame) -> None:
    print("\n=== STEP 4: SEC EDGAR XBRL companyfacts.zip (FY2020 & FY2021 Fundamentals) ===", flush=True)
    out_p = OUT_DIR / "sec_xbrl_fundamentals.parquet"
    if out_p.exists() and out_p.stat().st_size > 100_000:
        df = pd.read_parquet(out_p)
        print(f"  [cache] sec_xbrl_fundamentals.parquet: shape={df.shape}", flush=True)
        return

    cf_zip = download_file(
        "https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip",
        RAW_PUB / "companyfacts.zip",
        headers=SEC_HEADERS,
        min_bytes=500_000_000,
    )

    # Ordered tag priority lists (US-GAAP + IFRS equivalents)
    CONCEPT_TAGS: dict[str, list[tuple[str, str]]] = {
        "revenue": [
            ("us-gaap", "RevenueFromContractWithCustomerExcludingAssessedTax"),
            ("us-gaap", "Revenues"),
            ("us-gaap", "SalesRevenueNet"),
            ("us-gaap", "RevenueFromContractWithCustomerIncludingAssessedTax"),
            ("us-gaap", "InterestAndDividendIncomeOperating"),
            ("ifrs-full", "Revenue"),
        ],
        "gross_profit": [
            ("us-gaap", "GrossProfit"),
            ("ifrs-full", "GrossProfit"),
        ],
        "operating_income": [
            ("us-gaap", "OperatingIncomeLoss"),
            ("ifrs-full", "ProfitLossFromOperatingActivities"),
        ],
        "net_income": [
            ("us-gaap", "NetIncomeLoss"),
            ("us-gaap", "ProfitLoss"),
            ("ifrs-full", "ProfitLoss"),
        ],
        "assets": [
            ("us-gaap", "Assets"),
            ("ifrs-full", "Assets"),
        ],
        "equity": [
            ("us-gaap", "StockholdersEquity"),
            ("us-gaap", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"),
            ("ifrs-full", "Equity"),
        ],
        "long_term_debt": [
            ("us-gaap", "LongTermDebtNoncurrent"),
            ("us-gaap", "LongTermDebt"),
            ("us-gaap", "LongTermDebtAndCapitalLeaseObligations"),
            ("ifrs-full", "NoncurrentFinancialLiabilities"),
        ],
        "cash": [
            ("us-gaap", "CashAndCashEquivalentsAtCarryingValue"),
            ("us-gaap", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"),
            ("ifrs-full", "CashAndCashEquivalents"),
        ],
        "rnd": [
            ("us-gaap", "ResearchAndDevelopmentExpense"),
            ("us-gaap", "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost"),
            ("ifrs-full", "ResearchAndDevelopmentExpense"),
        ],
        "da": [
            ("us-gaap", "DepreciationDepletionAndAmortization"),
            ("us-gaap", "DepreciationAndAmortization"),
            ("us-gaap", "Depreciation"),
        ],
        "shares": [
            ("dei", "EntityCommonStockSharesOutstanding"),
            ("us-gaap", "CommonStockSharesOutstanding"),
            ("us-gaap", "WeightedAverageNumberOfDilutedSharesOutstanding"),
            ("us-gaap", "WeightedAverageNumberOfSharesOutstandingBasic"),
        ],
    }

    FLOW_FIELDS = {"revenue", "gross_profit", "operating_income", "net_income", "rnd", "da"}

    def extract_annual_val(facts: dict, tags: list[tuple[str, str]], target_yr: int, is_flow: bool) -> float | None:
        for ns, tag in tags:
            tag_obj = facts.get(ns, {}).get(tag)
            if not tag_obj:
                continue
            units = tag_obj.get("units", {})
            unit_key = "shares" if "shares" in units else ("USD" if "USD" in units else (next(iter(units), None)))
            if not unit_key:
                continue
            cands = []
            for item in units[unit_key]:
                form = str(item.get("form", ""))
                if not any(form.startswith(p) for p in ("10-K", "20-F", "40-F")):
                    continue
                end = str(item.get("end", ""))
                if not end or len(end) < 4:
                    continue
                try:
                    end_yr = int(end[:4])
                except ValueError:
                    continue
                if end_yr != target_yr:
                    continue
                val = item.get("val")
                if val is None:
                    continue
                if is_flow:
                    start = str(item.get("start", ""))
                    if len(start) >= 10 and len(end) >= 10:
                        try:
                            d0 = pd.Timestamp(start)
                            d1 = pd.Timestamp(end)
                            days = (d1 - d0).days
                            if days < 300 or days > 400:
                                continue
                        except Exception:
                            continue
                filed = str(item.get("filed", ""))
                cands.append((filed, float(val)))
            if cands:
                cands.sort(key=lambda x: x[0], reverse=True)
                return cands[0][1]
        return None

    target_ciks = set(sec_df["cik"])
    rows = []
    t0 = time.time()
    matched = 0
    with zipfile.ZipFile(cf_zip) as zf:
        names = set(zf.namelist())
        for cik in sorted(target_ciks):
            fname = f"CIK{cik}.json"
            if fname not in names:
                continue
            try:
                data = json.loads(zf.read(fname))
            except Exception:
                continue
            facts = data.get("facts", {})
            matched += 1
            rec: dict[str, Any] = {"cik": cik}
            for yr in (2019, 2020, 2021):
                for field, tags in CONCEPT_TAGS.items():
                    rec[f"{field}_{yr}"] = extract_annual_val(facts, tags, yr, field in FLOW_FIELDS)
            rows.append(rec)
            if matched % 1000 == 0:
                print(f"  [XBRL] parsed {matched}/{len(target_ciks)} CIKs ({time.time()-t0:.1f}s)", flush=True)

    df = pd.DataFrame(rows)
    df.to_parquet(out_p, index=False)
    print(
        f"  [XBRL DONE] {len(df)} CIKs parsed in {time.time()-t0:.1f}s | "
        f"rev_2020={df['revenue_2020'].notna().sum()} | assets_2020={df['assets_2020'].notna().sum()} | "
        f"equity_2020={df['equity_2020'].notna().sum()} | shares_2020={df['shares_2020'].notna().sum()}",
        flush=True,
    )


def step5_sec_13f_coholdings(
    sec_df: pd.DataFrame, cusip8_to_cik: dict[str, str], cusip6_to_cik: dict[str, str]
) -> None:
    print("\n=== STEP 5: SEC Form 13F Institutional Co-Holdings (2020Q4 & 2021Q1) ===", flush=True)
    out_npz = OUT_DIR / "sec_13f_holdings_matrix.npz"
    out_meta = OUT_DIR / "sec_13f_ciks.json"
    if out_npz.exists() and out_meta.exists():
        print(f"  [cache] {out_npz.name} already exists", flush=True)
        return

    ciks_sorted = sorted(sec_df["cik"].tolist())
    cik_to_idx = {c: i for i, c in enumerate(ciks_sorted)}

    # Download 2020q4 + 2021q1 Form 13F data sets
    mgr_id_map: dict[str, int] = {}
    rows_i, cols_j, vals_v = [], [], []
    for q in ["2020q4", "2021q1"]:
        zp = download_file(
            f"https://www.sec.gov/files/structureddata/data/form-13f-data-sets/{q}_form13f.zip",
            RAW_PUB / f"{q}_form13f.zip",
            headers=SEC_HEADERS,
            min_bytes=1_000_000,
        )
        with zipfile.ZipFile(zp) as zf:
            names = zf.namelist()
            infotable = [n for n in names if "INFOTABLE" in n.upper() and n.upper().endswith(".TSV")][0]
            subtable = [n for n in names if "SUBMISSION" in n.upper() and n.upper().endswith(".TSV")][0]
            # Map ACCESSION_NUMBER -> CIK (manager)
            with zf.open(subtable) as f:
                sub_df = pd.read_csv(f, sep="\t", usecols=["ACCESSION_NUMBER", "CIK"], dtype=str, low_memory=False)
            acc_to_mgr = dict(zip(sub_df["ACCESSION_NUMBER"], sub_df["CIK"]))

            print(f"  [13F {q}] reading {infotable} ({len(acc_to_mgr)} managers)...", flush=True)
            with zf.open(infotable) as f:
                chunk_iter = pd.read_csv(
                    f,
                    sep="\t",
                    usecols=["ACCESSION_NUMBER", "CUSIP", "VALUE", "PUTCALL"],
                    dtype={"ACCESSION_NUMBER": str, "CUSIP": str, "PUTCALL": str},
                    chunksize=500_000,
                    low_memory=False,
                )
                for chunk in chunk_iter:
                    # Exclude put/call options (equity holdings only!)
                    chunk = chunk[chunk["PUTCALL"].isna() | (chunk["PUTCALL"].str.strip() == "")]
                    chunk["val"] = pd.to_numeric(chunk["VALUE"], errors="coerce")
                    chunk = chunk[chunk["val"] > 0]
                    c_str = chunk["CUSIP"].astype(str).str.strip().str.upper()
                    c8 = c_str.str[:8]
                    c6 = c_str.str[:6]
                    mapped = c8.map(cusip8_to_cik).fillna(c6.map(cusip6_to_cik))
                    ok = mapped.notna()
                    if not ok.any():
                        continue
                    sub = chunk.loc[ok, ["ACCESSION_NUMBER", "val"]].copy()
                    sub["cik"] = mapped.loc[ok].values
                    sub["mgr"] = sub["ACCESSION_NUMBER"].map(acc_to_mgr)
                    sub = sub.dropna(subset=["mgr"])
                    for cik_val, mgr_val, v in zip(sub["cik"], sub["mgr"], sub["val"]):
                        m_key = f"{q}:{mgr_val}"
                        mi = mgr_id_map.get(m_key)
                        if mi is None:
                            mi = len(mgr_id_map)
                            mgr_id_map[m_key] = mi
                        rows_i.append(cik_to_idx[cik_val])
                        cols_j.append(mi)
                        vals_v.append(float(v))

    mat = sparse.coo_matrix(
        (np.array(vals_v, dtype=np.float32), (np.array(rows_i, dtype=np.int32), np.array(cols_j, dtype=np.int32))),
        shape=(len(ciks_sorted), len(mgr_id_map)),
    ).tocsr()
    # Log-weight + TF-IDF across institutional managers (following Gabaix et al. 2025 / standard portfolio cosine)
    mat.data = np.log1p(mat.data)
    # Downweight giant index funds (Vanguard/BlackRock hold everything!) via IDF over managers
    mgr_df = np.bincount(mat.indices, minlength=mat.shape[1]).astype(np.float32)
    idf = np.log((len(ciks_sorted) + 1.0) / (mgr_df + 1.0)) + 1.0
    mat = mat @ sparse.diags(idf)
    # L2-normalize each company row
    row_norms = np.sqrt(np.asarray(mat.multiply(mat).sum(axis=1)).ravel())
    row_norms[row_norms == 0] = 1.0
    mat = sparse.diags(1.0 / row_norms) @ mat
    mat = mat.tocsr().astype(np.float32)

    sparse.save_npz(out_npz, mat)
    out_meta.write_text(json.dumps({"ciks": ciks_sorted, "n_manager_quarters": len(mgr_id_map)}))
    n_active = int((np.diff(mat.indptr) >= 5).sum())
    print(
        f"  [13F DONE] matrix shape={mat.shape}, nnz={mat.nnz:,}, "
        f"CIKs with >=5 institutional holders={n_active}/{len(ciks_sorted)}",
        flush=True,
    )


def step6_yahoo_monthly_returns(sec_df: pd.DataFrame, cik_to_tickers: dict[str, list[str]]) -> None:
    print("\n=== STEP 6: Yahoo Finance Monthly Stock Returns (2019-01 to 2022-12) ===", flush=True)
    out_p = OUT_DIR / "sec_monthly_returns_2019_2022.parquet"
    ckpt_p = OUT_DIR / "sec_monthly_returns_ckpt.jsonl"
    if out_p.exists() and out_p.stat().st_size > 500_000:
        df = pd.read_parquet(out_p)
        print(f"  [cache] {out_p.name}: {len(df)} rows across {df['cik'].nunique()} CIKs", flush=True)
        return

    done_ciks: set[str] = set()
    if ckpt_p.exists():
        with open(ckpt_p) as f:
            for line in f:
                if line.strip():
                    done_ciks.add(json.loads(line)["cik"])
        print(f"  [resume] {len(done_ciks)} CIKs already fetched", flush=True)

    # Period: 2018-12-01 (1543622400) to 2023-01-15 (1673740800) so we get clean monthly returns for 2019-01..2022-12
    P1, P2 = 1543622400, 1673740800
    todo = [(ck, tks) for ck, tks in sorted(cik_to_tickers.items()) if ck not in done_ciks]
    print(f"  Fetching monthly series for {len(todo)} CIKs (8 threads, polite rate)...", flush=True)

    def fetch_one(item: tuple[str, list[str]]) -> dict[str, Any]:
        ck, tks = item
        sess = requests.Session()
        sess.headers.update({"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"})
        for tk in tks[:3]:
            for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
                url = f"https://{host}/v8/finance/chart/{tk}?period1={P1}&period2={P2}&interval=1mo&events=div%2Csplits"
                for attempt in range(2):
                    try:
                        r = sess.get(url, timeout=10)
                        if r.status_code == 429:
                            time.sleep(2.0 * (attempt + 1))
                            continue
                        if r.status_code != 200:
                            break
                        js = r.json()
                        res = (js.get("chart") or {}).get("result")
                        if not res:
                            break
                        r0 = res[0]
                        ts = r0.get("timestamp") or []
                        adj = (((r0.get("indicators") or {}).get("adjclose") or [{}])[0]).get("adjclose")
                        cls = (((r0.get("indicators") or {}).get("quote") or [{}])[0]).get("close")
                        if not ts or not (adj or cls):
                            break
                        prices = adj if adj else cls
                        raw_cls = cls if cls else adj
                        pts = []
                        for t, p_adj, p_raw in zip(ts, prices, raw_cls):
                            if p_adj is not None and p_adj > 0:
                                ym = pd.Timestamp(t, unit="s", tz="UTC").strftime("%Y-%m")
                                pts.append((ym, float(p_adj), float(p_raw) if p_raw else float(p_adj)))
                        if len(pts) >= 12:
                            return {"cik": ck, "ticker": tk, "status": "ok", "points": pts}
                        break
                    except Exception:
                        time.sleep(0.5)
        return {"cik": ck, "ticker": tks[0] if tks else "", "status": "miss", "points": []}

    t0 = time.time()
    n_ok = 0
    with open(ckpt_p, "a") as fout:
        with cf.ThreadPoolExecutor(max_workers=8) as ex:
            for i, rec in enumerate(ex.map(fetch_one, todo), 1):
                fout.write(json.dumps(rec) + "\n")
                if rec["status"] == "ok":
                    n_ok += 1
                if i % 250 == 0 or i == len(todo):
                    fout.flush()
                    print(
                        f"  [Yahoo] {i}/{len(todo)} done | ok={n_ok} | elapsed={time.time()-t0:.1f}s",
                        flush=True,
                    )

    # Assemble clean long parquet of monthly returns
    rows = []
    with open(ckpt_p) as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec["status"] != "ok":
                continue
            # Deduplicate by year-month keeping last
            by_ym = {}
            for ym, p_adj, p_raw in rec["points"]:
                by_ym[ym] = (p_adj, p_raw)
            yms = sorted(by_ym.keys())
            prev_p = None
            prev_ym = None
            for ym in yms:
                p_adj, p_raw = by_ym[ym]
                ret = None
                if prev_p is not None and prev_p > 0:
                    # Ensure consecutive month (gap <= 45 days)
                    d_gap = (pd.Timestamp(ym + "-01") - pd.Timestamp(prev_ym + "-01")).days
                    if 20 <= d_gap <= 45:
                        ret = (p_adj / prev_p) - 1.0
                        if abs(ret) > 3.0:  # guard against bad split artifacts
                            ret = None
                rows.append((rec["cik"], rec["ticker"], ym, p_adj, p_raw, ret))
                prev_p, prev_ym = p_adj, ym

    ret_df = pd.DataFrame(rows, columns=["cik", "ticker", "ym", "adj_close", "raw_close", "ret"])
    ret_df.to_parquet(out_p, index=False)
    # Count post-2020 (2021-01..2022-12) coverage
    post = ret_df[(ret_df["ym"] >= "2021-01") & (ret_df["ym"] <= "2022-12") & ret_df["ret"].notna()]
    cnt = post.groupby("cik").size()
    print(
        f"  [Yahoo DONE] saved {len(ret_df):,} monthly rows across {ret_df['cik'].nunique()} CIKs | "
        f"CIKs with >=12 post-2020 monthly returns (2021-2022): {int((cnt >= 12).sum())}",
        flush=True,
    )


def main() -> None:
    sec_df = pd.read_parquet(BENCH_DIR / "eval_sec_corpus.parquet")
    print(f"Loaded eval_sec_corpus.parquet: {len(sec_df)} SEC 2020 10-K firms (splits={sec_df['split'].value_counts().to_dict()})", flush=True)

    maps = step1_crosswalks_and_sp500(sec_df)
    step2_hoberg_phillips(maps["gvkey_to_cik"])
    step3_finmteb_wikicompany()
    step4_sec_xbrl_fundamentals(sec_df)
    step5_sec_13f_coholdings(sec_df, maps["cusip8_to_cik"], maps["cusip6_to_cik"])
    step6_yahoo_monthly_returns(sec_df, maps["cik_to_tickers"])
    print("\n=== ALL PUBLIC FINANCE BENCHMARK DATASETS READY ===", flush=True)


if __name__ == "__main__":
    main()
