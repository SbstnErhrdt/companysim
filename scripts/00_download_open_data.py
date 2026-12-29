#!/usr/bin/env python3
"""Download 100% open, legally clean, paper-citable datasets & benchmarks for CompanySim.

All files are written to data/raw/ (symlinked to ./data/raw)
and Hugging Face caches are redirected to ./hf_cache so the
system NVMe (/) is never used.

Generates data/raw/PROVENANCE_MANIFEST.json with source URLs, licenses, sizes, and SHA-256.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Redirect all HF caches off the NVMe BEFORE importing huggingface_hub
T18_ROOT = Path(os.environ.get("COMPANYSIM_DATA_ROOT", "."))
HF_CACHE = T18_ROOT / "hf_cache"
HF_CACHE.mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"] = str(HF_CACHE)
os.environ["HF_HUB_CACHE"] = str(HF_CACHE / "hub")
os.environ["HF_DATASETS_CACHE"] = str(HF_CACHE / "datasets")

import requests
from huggingface_hub import hf_hub_download, snapshot_download

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"
MANIFEST_PATH = RAW_DIR / "PROVENANCE_MANIFEST.json"

SEC_USER_AGENT = "CompanySimResearch your-email@example.com"
DEFAULT_USER_AGENT = "CompanySimResearch/1.0 (academic open-data downloader; your-email@example.com)"


HTTP_DOWNLOADS = [
    {
        "id": "hoberg_phillips_tnic3",
        "subdir": "hoberg_phillips",
        "filename": "tnic3_data.zip",
        "url": "https://hobergphillips.tuck.dartmouth.edu/idata/tnic3_data.zip",
        "license": "Academic Research (Hoberg-Phillips Data Library)",
        "category": "external_benchmark",
    },
    {
        "id": "hoberg_phillips_tnic3_readme",
        "subdir": "hoberg_phillips",
        "filename": "Readme_tnic3.txt",
        "url": "https://hobergphillips.tuck.dartmouth.edu/idata/Readme_tnic3.txt",
        "license": "Academic Research (Hoberg-Phillips Data Library)",
        "category": "external_benchmark",
    },
    {
        "id": "hoberg_phillips_etnic3",
        "subdir": "hoberg_phillips",
        "filename": "ETNIC3_data.zip",
        "url": "https://hobergphillips.tuck.dartmouth.edu/idata/ETNIC3_data.zip",
        "license": "Academic Research (Hoberg-Phillips Data Library)",
        "category": "external_benchmark",
    },
    {
        "id": "hoberg_phillips_etnic3_readme",
        "subdir": "hoberg_phillips",
        "filename": "Readme_Etnic3.txt",
        "url": "https://hobergphillips.tuck.dartmouth.edu/idata/Readme_Etnic3.txt",
        "license": "Academic Research (Hoberg-Phillips Data Library)",
        "category": "external_benchmark",
    },
    {
        "id": "sec_company_tickers_exchange",
        "subdir": "sec_edgar",
        "filename": "company_tickers_exchange.json",
        "url": "https://www.sec.gov/files/company_tickers_exchange.json",
        "license": "US Government Public Domain (SEC EDGAR)",
        "category": "open_registry",
        "headers": {"User-Agent": SEC_USER_AGENT},
    },
    {
        "id": "sec_bulk_submissions",
        "subdir": "sec_edgar",
        "filename": "submissions.zip",
        "url": "https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip",
        "license": "US Government Public Domain (SEC EDGAR)",
        "category": "open_registry",
        "headers": {"User-Agent": SEC_USER_AGENT},
    },
    {
        "id": "gleif_level1_lei2",
        "subdir": "gleif",
        "filename": "gleif_goldencopy_lei2_20261209.csv.zip",
        "url": "https://goldencopy.gleif.org/api/v2/golden-copies/publishes/lei2/latest.csv",
        "license": "CC0 1.0 Public Domain (GLEIF)",
        "category": "open_registry",
    },
    {
        "id": "gleif_level2_rr",
        "subdir": "gleif",
        "filename": "gleif_goldencopy_rr_20261209.csv.zip",
        "url": "https://goldencopy.gleif.org/api/v2/golden-copies/publishes/rr/latest.csv",
        "license": "CC0 1.0 Public Domain (GLEIF)",
        "category": "corporate_ownership_graph",
    },
    {
        "id": "uk_companies_house_basic",
        "subdir": "uk_companies_house",
        "filename": "BasicCompanyDataAsOneFile-2026-12-09.zip",
        "url": "https://download.companieshouse.gov.uk/BasicCompanyDataAsOneFile-2026-12-09.zip",
        "license": "Open Government Licence v3.0 (UK Companies House)",
        "category": "open_registry",
    },
    {
        "id": "france_sirene_unite_legale",
        "subdir": "france_sirene",
        "filename": "stock-stockunitelegale-2026-12-01.parquet",
        "url": "https://static.data.gouv.fr/resources/base-sirene-des-entreprises-et-de-leurs-etablissements-siren-siret/20261201-075253/stock-stockunitelegale-parquet.parquet",
        "license": "Licence Ouverte / Etalab v2.0 (INSEE SIRENE)",
        "category": "open_registry",
    },
]

HF_FILE_DOWNLOADS = [
    {
        "id": "exionaics_csv",
        "repo_id": "Yvnminc/ExioNAICS",
        "filename": "ExioNAICS.csv",
        "subdir": "exionaics",
        "license": "Open Academic Dataset (Hugging Face: Yvnminc/ExioNAICS)",
        "category": "external_benchmark",
    },
    {
        "id": "exionaics_readme",
        "repo_id": "Yvnminc/ExioNAICS",
        "filename": "README.md",
        "subdir": "exionaics",
        "license": "Open Academic Dataset (Hugging Face: Yvnminc/ExioNAICS)",
        "category": "external_benchmark",
    },
    {
        "id": "edgar_corpus_2020_train",
        "repo_id": "eloukas/edgar-corpus",
        "filename": "2020/train.jsonl",
        "subdir": "edgar_corpus_2020",
        "license": "SEC Public Domain / EDGAR-CORPUS (Loukas et al.)",
        "category": "sec_10k_corpus",
    },
    {
        "id": "edgar_corpus_2020_val",
        "repo_id": "eloukas/edgar-corpus",
        "filename": "2020/validate.jsonl",
        "subdir": "edgar_corpus_2020",
        "license": "SEC Public Domain / EDGAR-CORPUS (Loukas et al.)",
        "category": "sec_10k_corpus",
    },
    {
        "id": "edgar_corpus_2020_test",
        "repo_id": "eloukas/edgar-corpus",
        "filename": "2020/test.jsonl",
        "subdir": "edgar_corpus_2020",
        "license": "SEC Public Domain / EDGAR-CORPUS (Loukas et al.)",
        "category": "sec_10k_corpus",
    },
]

HF_SNAPSHOT_DOWNLOADS = [
    {
        "id": "industrybench_naics_l3",
        "repo_id": "blackmlengineer/industrybench-naics-l3-graded",
        "subdir": "industrybench/naics-l3-graded",
        "license": "Open Benchmark (Hugging Face: blackmlengineer)",
        "category": "external_benchmark",
    },
    {
        "id": "industrybench_naics_l6",
        "repo_id": "blackmlengineer/industrybench-naics-l6-graded",
        "subdir": "industrybench/naics-l6-graded",
        "license": "Open Benchmark (Hugging Face: blackmlengineer)",
        "category": "external_benchmark",
    },
    {
        "id": "industrybench_nace_l4",
        "repo_id": "blackmlengineer/industrybench-nace-l4-graded",
        "subdir": "industrybench/nace-l4-graded",
        "license": "Open Benchmark (Hugging Face: blackmlengineer)",
        "category": "external_benchmark",
    },
    {
        "id": "industrybench_sic_l4",
        "repo_id": "blackmlengineer/industrybench-sic-l4-graded",
        "subdir": "industrybench/sic-l4-graded",
        "license": "Open Benchmark (Hugging Face: blackmlengineer)",
        "category": "external_benchmark",
    },
    {
        "id": "industrybench_isic_l4",
        "repo_id": "blackmlengineer/industrybench-isic-l4-graded",
        "subdir": "industrybench/isic-l4-graded",
        "license": "Open Benchmark (Hugging Face: blackmlengineer)",
        "category": "external_benchmark",
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def download_http(item: dict) -> dict:
    dest_dir = RAW_DIR / item["subdir"]
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / item["filename"]
    tmp = dest.with_suffix(dest.suffix + ".part")

    headers = {"User-Agent": DEFAULT_USER_AGENT}
    headers.update(item.get("headers", {}))

    if dest.exists() and dest.stat().st_size > 0:
        print(f"[SKIP] {item['id']} already exists ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
        final_url = item["url"]
    else:
        t0 = time.time()
        print(f"[GET]  {item['id']} -> {dest}", flush=True)
        with requests.get(item["url"], headers=headers, stream=True, timeout=60, allow_redirects=True) as r:
            r.raise_for_status()
            final_url = r.url
            total = int(r.headers.get("Content-Length", 0))
            written = 0
            last_report = 0
            with tmp.open("wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    if chunk:
                        f.write(chunk)
                        written += len(chunk)
                        if written - last_report >= 100_000_000:
                            pct = f" ({100 * written / total:.0f}%)" if total else ""
                            print(f"       {item['id']}: {written / 1e6:.1f} MB{pct}", flush=True)
                            last_report = written
        shutil.move(str(tmp), str(dest))
        dt = time.time() - t0
        speed = (dest.stat().st_size / 1e6) / max(dt, 0.01)
        print(f"[OK]   {item['id']} ({dest.stat().st_size / 1e6:.1f} MB in {dt:.1f}s, {speed:.1f} MB/s)", flush=True)

    return {
        "id": item["id"],
        "category": item["category"],
        "license": item["license"],
        "source_url": item["url"],
        "resolved_url": final_url,
        "local_path": str(dest.resolve()),
        "bytes": dest.stat().st_size,
        "sha256": sha256_file(dest),
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def download_hf_file(item: dict) -> dict:
    dest_dir = RAW_DIR / item["subdir"]
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / Path(item["filename"]).name

    if dest.exists() and dest.stat().st_size > 0:
        print(f"[SKIP] {item['id']} already exists ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
    else:
        t0 = time.time()
        print(f"[HF]   {item['id']} ({item['repo_id']} :: {item['filename']})", flush=True)
        cached = hf_hub_download(
            repo_id=item["repo_id"],
            filename=item["filename"],
            repo_type="dataset",
            cache_dir=str(HF_CACHE / "hub"),
        )
        shutil.copy2(cached, dest)
        dt = time.time() - t0
        print(f"[OK]   {item['id']} ({dest.stat().st_size / 1e6:.1f} MB in {dt:.1f}s)", flush=True)

    return {
        "id": item["id"],
        "category": item["category"],
        "license": item["license"],
        "source_url": f"https://huggingface.co/datasets/{item['repo_id']}/blob/main/{item['filename']}",
        "local_path": str(dest.resolve()),
        "bytes": dest.stat().st_size,
        "sha256": sha256_file(dest),
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def download_hf_snapshot(item: dict) -> dict:
    dest_dir = RAW_DIR / item["subdir"]
    dest_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[HFS]  {item['id']} ({item['repo_id']}) -> {dest_dir}", flush=True)
    snapshot_download(
        repo_id=item["repo_id"],
        repo_type="dataset",
        local_dir=str(dest_dir),
        cache_dir=str(HF_CACHE / "hub"),
    )
    files = sorted(p for p in dest_dir.rglob("*") if p.is_file() and ".cache" not in p.parts)
    total_bytes = sum(p.stat().st_size for p in files)
    dt = time.time() - t0
    print(f"[OK]   {item['id']} ({len(files)} files, {total_bytes / 1e6:.1f} MB in {dt:.1f}s)", flush=True)
    return {
        "id": item["id"],
        "category": item["category"],
        "license": item["license"],
        "source_url": f"https://huggingface.co/datasets/{item['repo_id']}",
        "local_path": str(dest_dir.resolve()),
        "num_files": len(files),
        "bytes": total_bytes,
        "files": [{"relpath": str(p.relative_to(dest_dir)), "bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in files],
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    errors = []

    for item in HF_SNAPSHOT_DOWNLOADS:
        try:
            records.append(download_hf_snapshot(item))
        except Exception as e:
            print(f"[ERR]  {item['id']}: {e}", file=sys.stderr, flush=True)
            errors.append({"id": item["id"], "error": str(e)})

    for item in HF_FILE_DOWNLOADS:
        try:
            records.append(download_hf_file(item))
        except Exception as e:
            print(f"[ERR]  {item['id']}: {e}", file=sys.stderr, flush=True)
            errors.append({"id": item["id"], "error": str(e)})

    for item in HTTP_DOWNLOADS:
        try:
            records.append(download_http(item))
        except Exception as e:
            print(f"[ERR]  {item['id']}: {e}", file=sys.stderr, flush=True)
            errors.append({"id": item["id"], "error": str(e)})

    manifest = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "storage_root": str(RAW_DIR.resolve()),
        "total_bytes": sum(r.get("bytes", 0) for r in records),
        "items": records,
        "errors": errors,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n=== DONE: {len(records)} items ({manifest['total_bytes'] / 1e9:.2f} GB), {len(errors)} errors ===", flush=True)
    print(f"Manifest written to: {MANIFEST_PATH}", flush=True)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
