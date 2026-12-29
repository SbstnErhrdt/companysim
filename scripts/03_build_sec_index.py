#!/usr/bin/env python3
"""Build clean, paper-ready SEC EDGAR entity & 10-K / DEF 14A index tables under COMPANYSIM_DATA_ROOT.

Inputs (100% US Government Public Domain):
  - data/raw/sec_edgar/submissions.zip
  - data/raw/edgar_corpus_2020/{train,validate,test}.jsonl

Outputs (data/processed/):
  - sec_entities.parquet       : Active/recent SEC filers with SIC + latest 10-K / 20-F / DEF 14A URLs
  - sec_edgar_2020_10k.parquet : 2020 10-K Item 1 & 1A joined with official SEC metadata & SIC codes
"""
from __future__ import annotations

import json
import time
import zipfile
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"
PROC_DIR = REPO_ROOT / "data" / "processed"
PROC_DIR.mkdir(parents=True, exist_ok=True)


def _latest_filing(recent: dict, target_forms: set[str], min_year: int = 2018) -> tuple[str | None, str | None, str | None]:
    forms = recent.get("form") or []
    dates = recent.get("filingDate") or []
    accs = recent.get("accessionNumber") or []
    docs = recent.get("primaryDocument") or []
    for form, fdate, acc, doc in zip(forms, dates, accs, docs):
        if form in target_forms and fdate and len(fdate) >= 4:
            try:
                yr = int(fdate[:4])
            except ValueError:
                continue
            if yr >= min_year and acc and doc:
                return form, fdate, f"{acc.replace('-', '')}/{doc}"
    return None, None, None


def build_sec_entities() -> pd.DataFrame:
    sub_zip = RAW_DIR / "sec_edgar" / "submissions.zip"
    rows = []
    t0 = time.time()
    scanned = 0
    with zipfile.ZipFile(sub_zip, "r") as zf:
        names = [n for n in zf.namelist() if n.startswith("CIK") and n.endswith(".json") and "submissions" not in n]
        print(f"Scanning {len(names):,} primary CIK files in submissions.zip...", flush=True)
        for name in names:
            scanned += 1
            raw = zf.read(name)
            try:
                d = json.loads(raw)
            except Exception:
                continue

            recent = (d.get("filings") or {}).get("recent") or {}
            f10_form, f10_date, f10_rel = _latest_filing(recent, {"10-K", "20-F"}, min_year=2018)
            def_form, def_date, def_rel = _latest_filing(recent, {"DEF 14A"}, min_year=2018)

            if not f10_rel and not def_rel:
                continue

            cik_str = str(d.get("cik", "")).zfill(10)
            sic = str(d.get("sic") or "").strip()
            tickers = [t for t in (d.get("tickers") or []) if t]
            exchanges = [e for e in (d.get("exchanges") or []) if e]
            addrs = d.get("addresses") or {}
            biz_addr = addrs.get("business") or addrs.get("mailing") or {}

            rows.append(
                {
                    "cik": cik_str,
                    "cik_int": int(cik_str) if cik_str.isdigit() else -1,
                    "name": (d.get("name") or "").strip(),
                    "sic": sic if sic and sic != "0000" else None,
                    "sic_description": (d.get("sicDescription") or "").strip() or None,
                    "entity_type": (d.get("entityType") or "").strip() or None,
                    "tickers": ",".join(tickers) if tickers else None,
                    "exchanges": ",".join(exchanges) if exchanges else None,
                    "state_of_inc": (d.get("stateOfIncorporation") or "").strip() or None,
                    "country_or_state": (biz_addr.get("stateOrCountry") or "").strip() or None,
                    "latest_annual_form": f10_form,
                    "latest_annual_date": f10_date,
                    "latest_annual_path": f10_rel,
                    "latest_def14a_date": def_date,
                    "latest_def14a_path": def_rel,
                }
            )
            if scanned % 200_000 == 0:
                print(f"  scanned {scanned:,}/{len(names):,} ({len(rows):,} active 10-K/20-F/DEF14A filers, {time.time()-t0:.1f}s)", flush=True)

    df = pd.DataFrame(rows)
    out = PROC_DIR / "sec_entities.parquet"
    df.to_parquet(out, index=False)
    print(f"Wrote {out} ({len(df):,} entities in {time.time()-t0:.1f}s)", flush=True)
    print(f"  with SIC: {df['sic'].notna().sum():,}, with 10-K/20-F: {df['latest_annual_path'].notna().sum():,}, "
          f"with DEF 14A: {df['latest_def14a_path'].notna().sum():,}, with BOTH 10-K/20-F & DEF 14A: "
          f"{(df['latest_annual_path'].notna() & df['latest_def14a_path'].notna()).sum():,}", flush=True)
    return df


def build_edgar_2020_joined(entities_df: pd.DataFrame) -> None:
    ec_dir = RAW_DIR / "edgar_corpus_2020"
    meta = entities_df.set_index("cik")[["name", "sic", "sic_description", "tickers", "exchanges", "country_or_state"]].to_dict("index")

    rows = []
    for split in ["train", "validate", "test"]:
        p = ec_dir / f"{split}.jsonl"
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                cik = str(obj.get("cik", "")).strip().zfill(10)
                s1 = (obj.get("section_1") or "").strip()
                s1a = (obj.get("section_1A") or "").strip()
                if len(s1) < 200:
                    continue
                m = meta.get(cik, {})
                rows.append(
                    {
                        "cik": cik,
                        "edgar_split": split,
                        "year": int(obj.get("year") or 2020),
                        "filename": obj.get("filename"),
                        "name": m.get("name"),
                        "sic": m.get("sic"),
                        "sic_description": m.get("sic_description"),
                        "tickers": m.get("tickers"),
                        "exchanges": m.get("exchanges"),
                        "country_or_state": m.get("country_or_state"),
                        "section_1_len": len(s1),
                        "section_1": s1,
                        "section_1A": s1a[:12000] if s1a else None,
                    }
                )
    df = pd.DataFrame(rows).drop_duplicates(subset=["cik"]).reset_index(drop=True)
    out = PROC_DIR / "sec_edgar_2020_10k.parquet"
    df.to_parquet(out, index=False)
    print(f"Wrote {out}: {len(df):,} unique CIKs, with valid SIC={df['sic'].notna().sum():,}, "
          f"unique 4d SIC={df['sic'].nunique():,}, median section_1 chars={df['section_1_len'].median():.0f}", flush=True)


if __name__ == "__main__":
    ent = build_sec_entities()
    build_edgar_2020_joined(ent)
