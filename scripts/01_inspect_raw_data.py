#!/usr/bin/env python3
"""Inspect all downloaded open datasets in data/raw/ and print a clean summary."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def main() -> None:
    manifest_path = RAW_DIR / "PROVENANCE_MANIFEST.json"
    if manifest_path.exists():
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        print(f"=== PROVENANCE MANIFEST ({len(m['items'])} items, {m['total_bytes']/1e9:.2f} GB, {len(m['errors'])} errors) ===")
        for item in m["items"]:
            print(f"  - {item['id']:32s} | {item['bytes']/1e6:7.1f} MB | {item['license']}")
        if m["errors"]:
            print("  ERRORS:", m["errors"])
    print()

    # 1. Hoberg-Phillips Readmes & Zip contents
    hp_dir = RAW_DIR / "hoberg_phillips"
    if hp_dir.exists():
        print("=== HOBERG-PHILLIPS TNIC-3 / ETNIC-3 ===")
        for name in ["Readme_tnic3.txt", "Readme_Etnic3.txt"]:
            p = hp_dir / name
            if p.exists():
                lines = [ln.strip() for ln in p.read_text(errors="ignore").splitlines() if ln.strip()]
                print(f"  [{name}] first lines:")
                for ln in lines[:6]:
                    print("    ", ln[:140])
        for zname in ["tnic3_data.zip", "ETNIC3_data.zip"]:
            zp = hp_dir / zname
            if zp.exists():
                with zipfile.ZipFile(zp) as zf:
                    info = zf.infolist()[0]
                    with zf.open(info) as f:
                        head = [f.readline().decode("utf-8", errors="ignore").strip() for _ in range(3)]
                    print(f"  [{zname}] inner={info.filename} ({info.file_size/1e6:.1f} MB uncomp), head={head}")
        print()

    # 2. ExioNAICS
    exio = RAW_DIR / "exionaics" / "ExioNAICS.csv"
    if exio.exists():
        df = pd.read_csv(exio, usecols=["Company Name", "Company Description", "2022 NAICS Code", "NAICS_2 Code", "region"])
        print("=== ExioNAICS (Apache 2.0) ===")
        print(f"  rows={len(df):,}, unique_companies={df['Company Name'].nunique():,}, "
              f"unique_naics6={df['2022 NAICS Code'].nunique():,}, unique_naics2={df['NAICS_2 Code'].nunique():,}")
        print(f"  top regions: {df['region'].value_counts().head(8).to_dict()}")
        print()

    # 3. EDGAR-CORPUS 2020
    ec_dir = RAW_DIR / "edgar_corpus_2020"
    if ec_dir.exists():
        print("=== EDGAR-CORPUS 2020 ===")
        for split in ["train.jsonl", "validate.jsonl", "test.jsonl"]:
            p = ec_dir / split
            if not p.exists():
                continue
            n = 0
            has_s1 = 0
            sample_keys = None
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    n += 1
                    obj = json.loads(line)
                    if sample_keys is None:
                        sample_keys = list(obj.keys())
                    if len((obj.get("section_1") or "").strip()) > 200:
                        has_s1 += 1
            print(f"  {split:14s}: rows={n:,}, with section_1>200ch={has_s1:,}, keys={sample_keys}")
        print()

    # 4. SEC EDGAR Tickers & Submissions
    sec_dir = RAW_DIR / "sec_edgar"
    if sec_dir.exists():
        print("=== SEC EDGAR ===")
        tk = sec_dir / "company_tickers_exchange.json"
        if tk.exists():
            d = json.loads(tk.read_text(encoding="utf-8"))
            print(f"  company_tickers_exchange.json: fields={d.get('fields')}, rows={len(d.get('data', [])):,}")
        sub = sec_dir / "submissions.zip"
        if sub.exists():
            with zipfile.ZipFile(sub) as zf:
                names = zf.namelist()
                cik_files = [n for n in names if n.startswith("CIK") and n.endswith(".json") and "submissions" not in n]
                print(f"  submissions.zip: total_files={len(names):,}, primary_cik_files={len(cik_files):,}")
                if cik_files:
                    sample = json.loads(zf.read(cik_files[0]))
                    print(f"    sample CIK: {sample.get('cik')} | name={sample.get('name')} | sic={sample.get('sic')} ({sample.get('sicDescription')}) | tickers={sample.get('tickers')}")
        print()

    # 5. GLEIF Level 1 & Level 2
    gleif_dir = RAW_DIR / "gleif"
    if gleif_dir.exists():
        print("=== GLEIF (CC0 Public Domain) ===")
        for zp in sorted(gleif_dir.glob("*.zip")):
            with zipfile.ZipFile(zp) as zf:
                info = zf.infolist()[0]
                with zf.open(info) as f:
                    header = f.readline().decode("utf-8", errors="ignore").strip()
                cols = header.split(",")
                print(f"  {zp.name}: inner={info.filename} ({info.file_size/1e9:.2f} GB uncomp), {len(cols)} cols, first 6={cols[:6]}")
        print()

    # 6. UK Companies House
    uk_dir = RAW_DIR / "uk_companies_house"
    if uk_dir.exists():
        print("=== UK COMPANIES HOUSE (OGL v3.0) ===")
        for zp in sorted(uk_dir.glob("*.zip")):
            with zipfile.ZipFile(zp) as zf:
                info = zf.infolist()[0]
                with zf.open(info) as f:
                    header = f.readline().decode("utf-8", errors="ignore").strip()
                    sample = f.readline().decode("utf-8", errors="ignore").strip()
                print(f"  {zp.name}: inner={info.filename} ({info.file_size/1e9:.2f} GB uncomp)")
                print(f"    header[:180]: {header[:180]}")
                print(f"    sample[:180]: {sample[:180]}")
        print()

    # 7. France SIRENE
    fr_dir = RAW_DIR / "france_sirene"
    if fr_dir.exists():
        print("=== FRANCE SIRENE (Licence Ouverte) ===")
        for pq_file in sorted(fr_dir.glob("*.parquet")):
            pf = pq.ParquetFile(pq_file)
            print(f"  {pq_file.name}: rows={pf.metadata.num_rows:,}, cols={pf.metadata.num_columns}, schema_names={pf.schema_arrow.names[:12]}")
        print()


if __name__ == "__main__":
    main()
