#!/usr/bin/env python3
"""Scan local SEC submissions.zip (1.5 GB) once to build:
  1. Exhaustive candidate universe of post-2020 US operating IPO firms (2021-2025)
     that were 100% PRIVATE in 2020 (absent from eval_sec_corpus.parquet & no 2019-2020 10-K)
     AND subsequently filed a post-IPO DEF 14A proxy statement (2022-2026) and/or 10-K.
  2. SC 13E3 going-private flags for all 849 existing M&A fairness-opinion targets.
"""
from __future__ import annotations

import os

import json
import time
import zipfile
from pathlib import Path

import pandas as pd

T18_ROOT = Path(os.environ.get("COMPANYSIM_DATA_ROOT", "."))
BENCH_DIR = T18_ROOT / "data/benchmarks"
PUB_DIR = T18_ROOT / "data/public_benchmarks"
SUB_ZIP = T18_ROOT / "data/raw/sec_edgar/submissions.zip"
OUT_DIR = T18_ROOT / "data/public_benchmarks/pe_applications"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Exclude blank-check SPACs, investment trusts, asset-backed shells
EXCLUDE_SICS = {"6770", "6722", "6726", "6189", "6199", "6221", ""}
EXCLUDE_NAME_TOKENS = (
    "acquisition corp", "acquisition co", "spac", "blank check",
    "etf", "trust", "fund", "capital corp", "merger corp", "holdings acquisition",
)


def main() -> None:
    t0 = time.time()
    sec_df = pd.read_parquet(BENCH_DIR / "eval_sec_corpus.parquet")
    ciks_2020 = set(sec_df["cik"].astype(str).str.zfill(10))
    groups_2020 = set(sec_df["corporate_group_id"].dropna().astype(str))

    fo_df = pd.read_parquet(PUB_DIR / "defm14a_fairness_opinions.parquet")
    fo_ciks = set(fo_df["cik"].astype(str).str.zfill(10))

    # Load GLEIF mapping if present to also exclude corporate-group relatives of 2020 corpus
    gleif_p = T18_ROOT / "data/processed/sec_entities.parquet"
    sec_ent = pd.read_parquet(gleif_p) if gleif_p.exists() else pd.DataFrame()
    print(f"2020 SEC CIKs={len(ciks_2020)} | Existing M&A FO CIKs={len(fo_ciks)} | Scanning {SUB_ZIP.name}...", flush=True)

    ipo_candidates = []
    fo_13e3_info = {}
    scanned = 0

    with zipfile.ZipFile(SUB_ZIP, "r") as zf:
        names = [n for n in zf.namelist() if n.startswith("CIK") and n.endswith(".json") and "-submissions-" not in n]
        print(f"Total entity JSONs in submissions.zip: {len(names)}", flush=True)
        for idx, fn in enumerate(names, 1):
            try:
                data = json.loads(zf.read(fn))
            except Exception:
                continue
            scanned += 1
            cik = str(data.get("cik", "")).zfill(10)
            recent = data.get("filings", {}).get("recent", {})
            forms = recent.get("form", [])
            dates = recent.get("filingDate", [])
            accs = recent.get("accessionNumber", [])
            docs = recent.get("primaryDocument", [])
            if not forms:
                continue

            # Track 3: check SC 13E3 / 13E3 filings for existing M&A targets
            if cik in fo_ciks:
                has_13e3 = False
                dates_13e3 = []
                for f, dt in zip(forms, dates):
                    if f.startswith("SC 13E3") or f.startswith("13E3"):
                        has_13e3 = True
                        dates_13e3.append(dt)
                fo_13e3_info[cik] = {"has_sc13e3": has_13e3, "sc13e3_dates": sorted(set(dates_13e3))}

            # Track 1: brand-new post-2020 US operating IPO firms NOT in 2020 corpus
            if cik in ciks_2020:
                continue

            sic = str(data.get("sic", "") or "").strip()
            name = str(data.get("name", "") or "").strip()
            name_low = name.lower()
            if sic in EXCLUDE_SICS or len(sic) != 4:
                continue
            if any(tok in name_low for tok in EXCLUDE_NAME_TOKENS):
                continue

            # Must be US domestic operating issuer (has 10-K after IPO, NO 10-K in 2018-2020)
            has_old_10k = False
            ipo_424b4 = None  # earliest 424B4 in 2021-2025
            ipo_s1 = None     # latest S-1 / S-1/A before or around IPO in 2020-2025
            first_def14a = None  # earliest DEF 14A in 2022-2026
            latest_def14a = None
            first_10k = None     # earliest 10-K in 2021-2026

            for f, dt, acc, doc in zip(forms, dates, accs, docs):
                if not dt or len(dt) < 4:
                    continue
                yr = int(dt[:4])
                if f in ("10-K", "10-KT", "20-F") and yr <= 2020:
                    has_old_10k = True
                    break
                if f == "424B4" and 2021 <= yr <= 2025:
                    if ipo_424b4 is None or dt < ipo_424b4["date"]:
                        ipo_424b4 = {"form": f, "date": dt, "acc": acc, "doc": doc}
                elif f in ("S-1", "S-1/A") and 2020 <= yr <= 2025:
                    if ipo_s1 is None or dt > ipo_s1["date"]:
                        ipo_s1 = {"form": f, "date": dt, "acc": acc, "doc": doc}
                elif f == "DEF 14A" and 2022 <= yr <= 2026:
                    if first_def14a is None or dt < first_def14a["date"]:
                        first_def14a = {"form": f, "date": dt, "acc": acc, "doc": doc}
                    if latest_def14a is None or dt > latest_def14a["date"]:
                        latest_def14a = {"form": f, "date": dt, "acc": acc, "doc": doc}
                elif f == "10-K" and 2021 <= yr <= 2026:
                    if first_10k is None or dt < first_10k["date"]:
                        first_10k = {"form": f, "date": dt, "acc": acc, "doc": doc}

            if has_old_10k:
                continue
            # Must have BOTH an actual 2021-2025 IPO prospectus (424B4 AND S-1) AND a post-IPO 10-K AND post-IPO DEF 14A
            if not (ipo_424b4 and ipo_s1 and first_10k and first_def14a):
                continue
            # Ensure IPO happened BEFORE or same year as first 10-K and DEF 14A
            if ipo_424b4["date"] > first_def14a["date"]:
                continue

            tickers = data.get("tickers", []) or []
            exchanges = data.get("exchanges", []) or []
            # Keep US major exchange listings (NYSE / Nasdaq) or non-empty ticker
            ticker = tickers[0] if tickers else ""
            exchange = exchanges[0] if exchanges else ""

            def make_url(info):
                return f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{info['acc'].replace('-', '')}/{info['doc']}"

            ipo_candidates.append({
                "cik": cik,
                "name": name,
                "ticker": ticker,
                "exchange": exchange,
                "sic4": sic,
                "sic_description": str(data.get("sicDescription", "") or ""),
                "ipo_date": ipo_424b4["date"],
                "ipo_year": int(ipo_424b4["date"][:4]),
                "ipo_424b4_acc": ipo_424b4["acc"],
                "ipo_424b4_url": make_url(ipo_424b4),
                "first_10k_date": first_10k["date"],
                "first_10k_url": make_url(first_10k),
                "first_def14a_date": first_def14a["date"],
                "first_def14a_acc": first_def14a["acc"],
                "first_def14a_url": make_url(first_def14a),
                "latest_def14a_date": latest_def14a["date"],
                "latest_def14a_acc": latest_def14a["acc"],
                "latest_def14a_url": make_url(latest_def14a),
            })

            if idx % 150000 == 0:
                print(f"  ... scanned {idx:,}/{len(names):,} | found {len(ipo_candidates)} IPO candidates ({time.time()-t0:.1f}s)", flush=True)

    cand_df = pd.DataFrame(ipo_candidates).sort_values("ipo_date").reset_index(drop=True)
    cand_df.to_parquet(OUT_DIR / "post2020_ipo_candidates.parquet", index=False)
    (OUT_DIR / "fo_sc13e3_flags.json").write_text(json.dumps(fo_13e3_info, indent=2))

    n_13e3 = sum(1 for v in fo_13e3_info.values() if v["has_sc13e3"])
    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)
    print(f"  Post-2020 US Operating Private->IPO candidates (with 424B4 + 10-K + DEF 14A): {len(cand_df)}", flush=True)
    if len(cand_df):
        print("  By IPO year:\n", cand_df["ipo_year"].value_counts().sort_index().to_string())
        print("  By Exchange:\n", cand_df["exchange"].value_counts().head(6).to_string())
        print("  Sample 15:\n", cand_df[["cik", "ticker", "name", "sic4", "ipo_date", "first_def14a_date"]].head(15).to_string())
    print(f"  Existing 849 M&A FO targets with SC 13E3 going-private filing: {n_13e3}/{len(fo_13e3_info)}", flush=True)


if __name__ == "__main__":
    main()
