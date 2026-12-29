#!/usr/bin/env python3
"""Scrape clean native-German Private Equity portfolio descriptions & official PE sectors from:
  1. Deutsche Beteiligungs AG (DBAG) — 35 active private DACH PE portfolio companies (dbag.de)
  2. INDUS Holding AG — 42 active German/DACH Mittelstand holdings (indus.eu/de/)
Saves structured JSON & parquet to ./data/public_benchmarks/pe_applications/.
"""
from __future__ import annotations

import os

import concurrent.futures as cf
import json
import re
import ssl
import time
import urllib.request
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup
import pandas as pd

T18_ROOT = Path(os.environ.get("COMPANYSIM_DATA_ROOT", "."))
OUT_DIR = T18_ROOT / "data/public_benchmarks/pe_applications"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CTX = ssl.create_default_context()
HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) CompanySimAcademicResearch/1.0"}


def fetch(url: str, timeout: int = 20) -> str:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, context=CTX, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="ignore")


def clean_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def scrape_dbag() -> list[dict[str, Any]]:
    print("=== Scraping DBAG (dbag.de, native German) ===", flush=True)
    html = fetch("https://www.dbag.de/portfolio/portfoliounternehmen/")
    paths = sorted(set(re.findall(r'(/portfolio/(?:aktuelle-)?portfoliounternehmen/[a-z0-9\-]+/)', html)))

    # Parse exact sector, tagline, deal type, and entry year from <div class="box-content"> on index page
    soup_idx = BeautifulSoup(html, "html.parser")
    idx_meta: dict[str, dict[str, str]] = {}
    for box in soup_idx.select("div.box-content"):
        a = box.find("a", href=True)
        if not a:
            continue
        href = a["href"]
        if href not in paths:
            continue
        parts = [clean_ws(x) for x in box.get_text("\n", strip=True).splitlines() if clean_ws(x)]
        # Typical structure: [Sector, Company Name, Short Tagline, MBO/Wachstumsfinanzierung, seit YYYY]
        sec_str = parts[0] if len(parts) >= 1 else ""
        nm_str = parts[1] if len(parts) >= 2 else ""
        tag_str = parts[2] if len(parts) >= 3 else ""
        deal_str = " | ".join(parts[3:]) if len(parts) >= 4 else ""
        idx_meta[href] = {"sector": sec_str, "name": nm_str, "tagline": tag_str, "deal": deal_str}

    def fetch_one(path: str) -> dict[str, Any] | None:
        url = "https://www.dbag.de" + path
        meta = idx_meta.get(path, {})
        try:
            h = fetch(url)
            soup = BeautifulSoup(h, "html.parser")
            for tag in soup.select("header, nav, footer, script, style, noscript"):
                tag.decompose()
            h1 = soup.find("h1")
            name = meta.get("name") or (clean_ws(h1.get_text(" ", strip=True)) if h1 else path.strip("/").split("/")[-1])

            # Extract clean <p> paragraphs (exclude nav/footer/partner bios)
            paras = []
            for p in soup.find_all("p"):
                t = clean_ws(p.get_text(" ", strip=True))
                if len(t) < 45:
                    continue
                low = t.lower()
                if any(bad in low for bad in (
                    "cookie", "datenschutz", "impressum", "newsletter", "aktuelle mitteilungen",
                    "verfügt über", "jahre erfahrung im private-equity", "kam im", "trat im",
                    "studierte betriebswirtschaft", "studierte wirtschaftswissenschaft", "zuvor war er",
                    "zuvor war sie", "managing director", "investment manager", "dbag-team",
                    "verantwortet bei der dbag", "begleitet bei der dbag", "ist seit", "schloss sein",
                    "schloss ihr", "erfahrung im bereich", "private-equity-erfahrung",
                )):
                    continue
                if t not in paras:
                    paras.append(t)

            sector = meta.get("sector", "")
            parts_desc = ([meta["tagline"]] if meta.get("tagline") else []) + paras[:5]
            desc = " ".join(parts_desc)[:2600]
            if len(desc) < 80:
                return None

            return {
                "pe_house": "DBAG",
                "name": name,
                "url": url,
                "pe_sector_raw": sector,
                "deal_info": meta.get("deal", ""),
                "lang": "de",
                "description": desc,
            }
        except Exception as e:
            print(f"  [ERR DBAG] {path}: {e}", flush=True)
            return None

    rows = []
    with cf.ThreadPoolExecutor(max_workers=6) as ex:
        for r in ex.map(fetch_one, paths):
            if r:
                rows.append(r)
    print(f"  DBAG scraped cleanly: {len(rows)} companies", flush=True)
    return rows


def scrape_indus() -> list[dict[str, Any]]:
    print("=== Scraping INDUS Holding (indus.eu/de/, native German) ===", flush=True)
    hi = fetch("https://indus.eu/de/ueber-uns/")
    si = BeautifulSoup(hi, "html.parser")
    items = si.select("li.bricks-layout-item")
    print(f"  INDUS DE portfolio items found: {len(items)}", flush=True)

    targets = []
    for it in items:
        a = it.find("a", href=True)
        h3 = it.find("h3")
        if not a or not h3:
            continue
        classes = it.get("class") or []
        seg = ""
        for c in classes:
            if c in ("engineering", "infrastructure", "materials-solutions"):
                seg = c
                break
        tagline_el = it.select_one(".overlay-inner")
        tagline = clean_ws(tagline_el.get_text(" ", strip=True)) if tagline_el else ""
        targets.append({
            "name": clean_ws(h3.get_text(" ", strip=True)),
            "url": a["href"],
            "segment": seg,
            "tagline": tagline,
        })

    def fetch_one(t: dict[str, str]) -> dict[str, Any] | None:
        try:
            h = fetch(t["url"])
            s = BeautifulSoup(h, "html.parser")
            for tag in s.select("script, style, header, footer, nav, noscript"):
                tag.decompose()
            paras = []
            for p in s.find_all("p"):
                txt = clean_ws(p.get_text(" ", strip=True))
                if len(txt) < 40:
                    continue
                low = txt.lower()
                if any(bad in low for bad in (
                    "cookie", "datenschutz", "impressum", "indus holding ag", "© ",
                    "kontakt", "alle rechte vorbehalten", "zurück zur übersicht",
                    "weiterführende informationen", "website besuchen",
                )):
                    continue
                if txt not in paras:
                    paras.append(txt)
            parts = ([t["tagline"]] if t["tagline"] else []) + paras[:6]
            desc = " ".join(parts)[:2600]
            if len(desc) < 80:
                return None
            seg_map = {
                "engineering": "Engineering",
                "infrastructure": "Infrastructure",
                "materials-solutions": "Materials Solutions",
            }
            return {
                "pe_house": "INDUS",
                "name": t["name"],
                "url": t["url"],
                "pe_sector_raw": seg_map.get(t["segment"], t["segment"]),
                "lang": "de",
                "description": desc,
            }
        except Exception as e:
            print(f"  [ERR INDUS] {t['name']}: {e}", flush=True)
            return None

    rows = []
    with cf.ThreadPoolExecutor(max_workers=6) as ex:
        for r in ex.map(fetch_one, targets):
            if r:
                rows.append(r)
    print(f"  INDUS scraped cleanly: {len(rows)} companies", flush=True)
    return rows


def main() -> None:
    t0 = time.time()
    all_rows = scrape_dbag() + scrape_indus()
    df = pd.DataFrame(all_rows)
    (OUT_DIR / "dach_pe_portfolios_de.json").write_text(json.dumps(all_rows, indent=2, ensure_ascii=False))
    df.to_parquet(OUT_DIR / "dach_pe_portfolios_de.parquet", index=False)

    lens = df["description"].str.len()
    print(f"\nDONE in {time.time()-t0:.1f}s! Total native-German private PE companies: {len(df)}", flush=True)
    print(df.groupby(["pe_house", "pe_sector_raw"]).size().to_string())
    print(f"Description char lengths: min={lens.min()}, median={int(lens.median())}, max={lens.max()}")
    print("\nSample 6 rows:")
    for r in all_rows[:3] + all_rows[-3:]:
        print(f"  [{r['pe_house']}|{r['pe_sector_raw']}] {r['name']}: {r['description'][:170]}...")


if __name__ == "__main__":
    main()
