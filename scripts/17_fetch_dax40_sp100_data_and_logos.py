#!/usr/bin/env python3
"""Fetch current DAX 40 & S&P 100 constituents, rich Wikipedia business descriptions, and crisp official logos."""
from __future__ import annotations

import os

import io
import json
import re
import sys
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


import cairosvg
import numpy as np
import pandas as pd
import requests
from lxml import html
from PIL import Image

OUT_DIR = (Path(os.environ.get("COMPANYSIM_DATA_ROOT", ".")) / "artifacts/umap_dax40_sp100")
LOGO_DIR = OUT_DIR / "logos"
LOGO_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "CompanySimResearch/1.0 (academic-open-data@example.com)"}
SESSION = requests.Session()
SESSION.headers.update(HEADERS)


def fetch_dax40_list() -> list[dict[str, Any]]:
    r = SESSION.get("https://en.wikipedia.org/wiki/DAX", timeout=25)
    r.raise_for_status()
    doc = html.fromstring(r.text)
    rows: list[dict[str, Any]] = []
    for tbl in doc.xpath('//table[contains(@class,"wikitable")]'):
        ths = [th.text_content().strip() for th in tbl.xpath('.//tr[1]/th')]
        if any("Ticker" in h for h in ths) and any("Company" in h for h in ths):
            for tr in tbl.xpath('.//tr[position()>1]'):
                tds = tr.xpath('./td|./th')
                if len(tds) < 4:
                    continue
                ticker = tds[0].text_content().strip()
                imgs = tds[1].xpath('.//img/@src')
                logo_src = ("https:" + imgs[0]) if imgs and imgs[0].startswith("//") else (imgs[0] if imgs else "")
                a = tds[2].xpath('.//a[@href]')
                wiki_title = urllib.parse.unquote(a[0].get("href").split("/wiki/")[-1]) if a and "/wiki/" in a[0].get("href", "") else ""
                company = tds[2].text_content().strip()
                sector = tds[3].text_content().strip()
                short_sym = ticker.split(".")[0]
                rows.append({
                    "index": "DAX40",
                    "symbol": short_sym,
                    "ticker": ticker,
                    "name": company,
                    "wiki_title": wiki_title,
                    "official_sector": sector,
                    "table_logo_src": logo_src,
                })
            break
    assert len(rows) == 40, f"Expected 40 DAX constituents, got {len(rows)}"
    return rows


def fetch_sp100_list() -> list[dict[str, Any]]:
    r = SESSION.get("https://en.wikipedia.org/wiki/S%26P_100", timeout=25)
    r.raise_for_status()
    doc = html.fromstring(r.text)
    rows: list[dict[str, Any]] = []
    seen_wiki: set[str] = set()
    for tbl in doc.xpath('//table[contains(@class,"wikitable")]'):
        ths = [th.text_content().strip() for th in tbl.xpath('.//tr[1]/th')]
        if "Symbol" in ths and "Name" in ths:
            for tr in tbl.xpath('.//tr[position()>1]'):
                tds = tr.xpath('./td|./th')
                if len(tds) < 3:
                    continue
                sym = tds[0].text_content().strip().replace(".", "-")
                a = tds[1].xpath('.//a[@href]')
                wiki_title = urllib.parse.unquote(a[0].get("href").split("/wiki/")[-1]) if a and "/wiki/" in a[0].get("href", "") else ""
                name = tds[1].text_content().strip()
                # Deduplicate Alphabet Class A (GOOGL) & Class C (GOOG) -> keep GOOGL as single company
                if wiki_title in seen_wiki:
                    continue
                seen_wiki.add(wiki_title)
                name = re.sub(r"\s*\(Class [A-Z]\)\s*", "", name).strip()
                sector = tds[2].text_content().strip()
                rows.append({
                    "index": "SP100",
                    "symbol": sym,
                    "ticker": sym,
                    "name": name,
                    "wiki_title": wiki_title,
                    "official_sector": sector,
                    "table_logo_src": "",
                })
            break
    assert len(rows) == 100, f"Expected 100 unique S&P 100 firms, got {len(rows)}"
    return rows


def upscale_wikimedia_thumb(url: str, width: int = 320) -> str:
    """Convert any Wikimedia /thumb/.../50px-Foo.svg.png URL into a crisp 320px PNG URL."""
    if not url:
        return ""
    return re.sub(r"/\d+px-", f"/{width}px-", url)


def extract_infobox_logo_from_wiki(wiki_title: str) -> str:
    """Fetch Wikipedia article HTML and find the official corporate logo image in the infobox."""
    url = f"https://en.wikipedia.org/wiki/{urllib.parse.quote(wiki_title)}"
    r = SESSION.get(url, timeout=20)
    if r.status_code != 200:
        return ""
    doc = html.fromstring(r.text)
    infoboxes = doc.xpath('//table[contains(@class,"infobox")]')
    if not infoboxes:
        return ""
    ib = infoboxes[0]
    # Priority 1: logo cell (class="infobox-image logo" or first image with "logo" in src/alt)
    candidates: list[tuple[int, str]] = []
    for td in ib.xpath('.//td[contains(@class,"infobox-image") or contains(@class,"logo")]'):
        cls = (td.get("class") or "").lower()
        for img in td.xpath('.//img'):
            src = img.get("src", "")
            alt = (img.get("alt") or "").lower()
            if not src or "upload.wikimedia.org" not in src:
                continue
            low = src.lower()
            # Skip icons, arrows, flags, headquarters buildings
            if any(bad in low for bad in ["increase2", "decrease2", "steady2", "flag_of_", "commons-logo", "red_pencil", "edit-clear"]):
                continue
            score = 0
            if "logo" in cls:
                score += 50
            if "logo" in low or "wordmark" in low or "emblem" in low:
                score += 40
            if ".svg" in low:
                score += 25
            if any(b in low or b in alt for b in ["headquarters", "hq", "building", "tower", "campus", "store", "office"]):
                score -= 60
            full = ("https:" + src) if src.startswith("//") else src
            candidates.append((score, full))
    if not candidates:
        return ""
    candidates.sort(key=lambda x: -x[0])
    return upscale_wikimedia_thumb(candidates[0][1], width=320)


def fetch_wikidata_logo_url(wiki_title: str) -> str:
    """Fallback: query Wikidata P154 (logo image) via MediaWiki API + Wikimedia Commons imageinfo."""
    api = "https://en.wikipedia.org/w/api.php"
    r = SESSION.get(api, params={
        "action": "query", "titles": wiki_title, "prop": "pageprops",
        "ppprop": "wikibase_item", "redirects": 1, "format": "json"
    }, timeout=20)
    if r.status_code != 200:
        return ""
    pages = r.json().get("query", {}).get("pages", {})
    qid = ""
    for p in pages.values():
        qid = p.get("pageprops", {}).get("wikibase_item", "")
    if not qid:
        return ""
    rw = SESSION.get(f"https://www.wikidata.org/wiki/Special:EntityData/{qid}.json", timeout=20)
    if rw.status_code != 200:
        return ""
    claims = rw.json().get("entities", {}).get(qid, {}).get("claims", {})
    p154 = claims.get("P154", [])
    if not p154:
        return ""
    fname = p154[0].get("mainsnak", {}).get("datavalue", {}).get("value", "")
    if not fname:
        return ""
    rc = SESSION.get("https://commons.wikimedia.org/w/api.php", params={
        "action": "query", "titles": f"File:{fname}", "prop": "imageinfo",
        "iiprop": "url", "iiurlwidth": 320, "format": "json"
    }, timeout=20)
    if rc.status_code != 200:
        return ""
    cpages = rc.json().get("query", {}).get("pages", {})
    for cp in cpages.values():
        ii = cp.get("imageinfo", [])
        if ii:
            return ii[0].get("thumburl") or ii[0].get("url", "")
    return ""


def fetch_wiki_business_texts(titles: list[str]) -> dict[str, str]:
    """Batch-fetch clean plaintext extracts from English Wikipedia API (20 titles/request)."""
    out: dict[str, str] = {}
    api = "https://en.wikipedia.org/w/api.php"
    for i in range(0, len(titles), 15):
        batch = titles[i : i + 15]
        r = SESSION.get(api, params={
            "action": "query",
            "titles": "|".join(batch),
            "prop": "extracts",
            "explaintext": 1,
            "exsectionformat": "plain",
            "redirects": 1,
            "format": "json",
        }, timeout=30)
        r.raise_for_status()
        data = r.json().get("query", {})
        # Build normalization + redirect mapping back to input title
        norm_map = {n["from"]: n["to"] for n in data.get("normalized", [])}
        redir_map = {rd["from"]: rd["to"] for rd in data.get("redirects", [])}
        page_by_title = {p.get("title", ""): p.get("extract", "") for p in data.get("pages", {}).values()}

        for raw_t in batch:
            t = raw_t.replace("_", " ")
            t = norm_map.get(t, t)
            t = redir_map.get(t, t)
            txt = page_by_title.get(t, "")
            # Keep lead + business/operations/products sections (skip History/Controversies/References noise)
            cleaned = clean_company_extract(txt)
            out[raw_t] = cleaned
        time.sleep(0.15)
    return out


def clean_company_extract(txt: str) -> str:
    """Keep lead paragraphs + high-signal business-model sections (up to ~4,200 chars)."""
    if not txt:
        return ""
    parts = re.split(r"\n(?=[A-Z][^\n]{1,60}\n)", txt)
    # Simpler: split by double newlines and filter out History / References / External links
    lines = txt.split("\n")
    kept: list[str] = []
    skip_section = False
    good_headers = ("operations", "products", "services", "business", "divisions", "segments", "brands", "subsidiaries", "overview", "activities", "portfolio", "markets", "technology")
    bad_headers = ("history", "controvers", "criticism", "legal", "lawsuit", "sponsorship", "philanthrop", "see also", "references", "external links", "further reading", "notes", "bibliography", "corporate governance", "board of directors", "leadership", "headquarters", "stock", "shareholders", "ownership", "awards", "acquisitions")
    in_lead = True
    for line in lines:
        s = line.strip()
        if not s:
            continue
        # Detect plain section heading (short line without terminal period)
        if len(s) < 55 and not s.endswith((".", ":", ";", ")", "\"")) and len(s.split()) <= 6:
            low = s.lower()
            in_lead = False
            if any(b in low for b in bad_headers):
                skip_section = True
                continue
            elif any(g in low for g in good_headers):
                skip_section = False
                kept.append(s + ":")
                continue
            else:
                # Unknown section after lead: skip to keep description tightly focused on business model
                skip_section = True
                continue
        if in_lead or not skip_section:
            kept.append(s)
        if sum(len(x) for x in kept) > 4200:
            break
    res = " ".join(kept)
    res = re.sub(r"\s+", " ", res).strip()
    # Fallback to raw lead if section filter was too aggressive
    if len(res) < 350:
        res = re.sub(r"\s+", " ", txt).strip()[:4000]
    return res[:4200]


def download_and_normalize_logo(item: dict[str, Any]) -> dict[str, Any]:
    """Download logo, convert SVG if needed, trim transparent margins, and inspect brightness."""
    key = f"{item['index']}_{item['symbol']}"
    out_png = LOGO_DIR / f"{key}.png"

    urls_to_try: list[str] = []
    if item.get("table_logo_src"):
        urls_to_try.append(upscale_wikimedia_thumb(item["table_logo_src"], 320))
        urls_to_try.append(item["table_logo_src"])
    # Always prepare infobox & wikidata fallback
    ib_url = extract_infobox_logo_from_wiki(item["wiki_title"])
    if ib_url:
        urls_to_try.append(ib_url)
    # Try downloading in priority order
    img: Image.Image | None = None
    used_url = ""
    for u in urls_to_try:
        img = _fetch_image(u)
        if img is not None:
            used_url = u
            break
    if img is None:
        wd_url = fetch_wikidata_logo_url(item["wiki_title"])
        if wd_url:
            img = _fetch_image(wd_url)
            if img is not None:
                used_url = wd_url

    if img is None:
        return {"key": key, "ok": False, "url": "", "is_light": False, "size": [0, 0]}

    # Normalize RGBA & trim padding
    img = img.convert("RGBA")
    arr = np.array(img)
    alpha = arr[:, :, 3]
    # If image has opaque white background (no transparency), make near-white corners transparent!
    if alpha.min() > 245:
        corners = np.vstack([arr[0, 0, :3], arr[0, -1, :3], arr[-1, 0, :3], arr[-1, -1, :3]])
        if corners.mean() > 240:
            white_mask = (arr[:, :, 0] > 242) & (arr[:, :, 1] > 242) & (arr[:, :, 2] > 242)
            arr[white_mask, 3] = 0
            img = Image.fromarray(arr)
            alpha = arr[:, :, 3]

    # Trim transparent bounding box
    ys, xs = np.where(alpha > 15)
    if len(xs) > 0 and len(ys) > 0:
        x0, x1 = max(0, int(xs.min()) - 2), min(img.width, int(xs.max()) + 3)
        y0, y1 = max(0, int(ys.min()) - 2), min(img.height, int(ys.max()) + 3)
        img = img.crop((x0, y0, x1, y1))

    # Resize cleanly so max dimension is 280px (high-res crisp badges)
    img.thumbnail((280, 280), Image.Resampling.LANCZOS)

    # Check if opaque pixels are mostly very light (white logo designed for dark background)
    arr2 = np.array(img)
    vis = arr2[:, :, 3] > 30
    is_light = False
    if vis.any():
        lum = 0.299 * arr2[vis, 0] + 0.587 * arr2[vis, 1] + 0.114 * arr2[vis, 2]
        if float(lum.mean()) > 225.0:
            is_light = True

    img.save(out_png)
    return {
        "key": key,
        "ok": True,
        "url": used_url,
        "path": str(out_png),
        "is_light": is_light,
        "size": [img.width, img.height],
    }


def _fetch_image(url: str) -> Image.Image | None:
    if not url:
        return None
    for attempt in range(3):
        try:
            r = SESSION.get(url, timeout=20)
            if r.status_code == 429:
                time.sleep(1.5 * (attempt + 1))
                continue
            if r.status_code != 200 or len(r.content) < 100:
                return None
            ctype = (r.headers.get("Content-Type") or "").lower()
            if "svg" in ctype or url.lower().endswith(".svg"):
                png_bytes = cairosvg.svg2png(bytestring=r.content, output_width=300)
                return Image.open(io.BytesIO(png_bytes))
            return Image.open(io.BytesIO(r.content))
        except Exception:
            time.sleep(0.5)
    return None


def main() -> None:
    print("1. Fetching DAX 40 and S&P 100 constituent lists...")
    dax = fetch_dax40_list()
    sp100 = fetch_sp100_list()
    all_firms = dax + sp100
    print(f"   Loaded {len(dax)} DAX 40 + {len(sp100)} S&P 100 = {len(all_firms)} unique companies.")

    print("2. Fetching rich Wikipedia business descriptions...")
    titles = [f["wiki_title"] for f in all_firms]
    texts = fetch_wiki_business_texts(titles)
    for f in all_firms:
        t = texts.get(f["wiki_title"], "")
        # Prepend clean company header so entity + core sector context is unambiguous
        f["description"] = f"{f['name']}. {t}".strip()
        f["desc_chars"] = len(f["description"])
    short = [f for f in all_firms if f["desc_chars"] < 300]
    print(f"   Descriptions fetched! Median chars={int(np.median([f['desc_chars'] for f in all_firms]))}, <300 chars={len(short)}")
    for s in short:
        print(f"     [SHORT] {s['index']} {s['symbol']} {s['name']}: {s['desc_chars']} chars")

    print("3. Downloading & normalizing official logos (rate-limited polite workers)...")
    logo_results: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(download_and_normalize_logo, f): f for f in all_firms}
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            logo_results[res["key"]] = res
            done += 1
            if done % 20 == 0 or done == len(all_firms):
                ok_n = sum(1 for v in logo_results.values() if v["ok"])
                print(f"   Logos: {done}/{len(all_firms)} processed ({ok_n} OK)")

    missing = []
    light_logos = []
    for f in all_firms:
        key = f"{f['index']}_{f['symbol']}"
        lr = logo_results[key]
        f["logo_ok"] = lr["ok"]
        f["logo_path"] = lr.get("path", "")
        f["logo_url"] = lr.get("url", "")
        f["logo_is_light"] = lr.get("is_light", False)
        f["logo_size"] = lr.get("size", [0, 0])
        if not lr["ok"]:
            missing.append(f"{f['index']} {f['symbol']} ({f['name']})")
        if lr.get("is_light"):
            light_logos.append(f"{f['index']} {f['symbol']} ({f['name']})")

    out_json = OUT_DIR / "constituents_and_logos.json"
    out_json.write_text(json.dumps(all_firms, indent=2, ensure_ascii=False))
    print(f"\nSaved metadata -> {out_json}")
    print(f"Logo coverage: {sum(f['logo_ok'] for f in all_firms)}/{len(all_firms)}")
    if missing:
        print("MISSING LOGOS:", missing)
    if light_logos:
        print("LIGHT/WHITE LOGOS (will auto-render on dark pill):", light_logos)


if __name__ == "__main__":
    main()
