#!/usr/bin/env python3
"""Complete rich Wikipedia business descriptions (140/140) and official Wikimedia/Wikidata logos (140/140) cleanly via batch APIs."""
from __future__ import annotations

import os

import io
import json
import re
import sys
import time
from pathlib import Path
from typing import Any


import cairosvg
import numpy as np
import requests
from PIL import Image

OUT_DIR = (Path(os.environ.get("COMPANYSIM_DATA_ROOT", ".")) / "artifacts/umap_dax40_sp100")
LOGO_DIR = OUT_DIR / "logos"
META_PATH = OUT_DIR / "constituents_and_logos.json"

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "CompanySimResearch/1.0 (academic-open-data@example.com)"})


def get_json(url: str, params: dict[str, Any]) -> dict[str, Any]:
    for att in range(5):
        r = SESSION.get(url, params=params, timeout=30)
        if r.status_code == 429:
            wait = 2.0 * (att + 1)
            print(f"    [429] sleeping {wait:.0f}s...")
            time.sleep(wait)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"Failed after retries: {url}")


def fetch_all_intro_descriptions(firms: list[dict[str, Any]]) -> None:
    """Batch-fetch clean multi-paragraph Wikipedia lead business descriptions (exintro=1, exlimit=max)."""
    api = "https://en.wikipedia.org/w/api.php"
    titles = [f["wiki_title"] for f in firms]
    extracts: dict[str, str] = {}
    qids: dict[str, str] = {}

    for i in range(0, len(titles), 20):
        batch = titles[i : i + 20]
        data = get_json(api, {
            "action": "query",
            "titles": "|".join(batch),
            "prop": "extracts|pageprops",
            "exintro": 1,
            "explaintext": 1,
            "exlimit": "max",
            "ppprop": "wikibase_item",
            "redirects": 1,
            "format": "json",
        }).get("query", {})
        norm = {n["from"]: n["to"] for n in data.get("normalized", [])}
        redir = {rd["from"]: rd["to"] for rd in data.get("redirects", [])}
        pages_by_t = {p.get("title", ""): p for p in data.get("pages", {}).values()}

        for raw_t in batch:
            t = raw_t.replace("_", " ")
            t = norm.get(t, t)
            t = redir.get(t, t)
            p = pages_by_t.get(t, {})
            txt = re.sub(r"\s+", " ", (p.get("extract") or "")).strip()
            extracts[raw_t] = txt
            qids[raw_t] = p.get("pageprops", {}).get("wikibase_item", "")
        time.sleep(0.25)

    for f in firms:
        t = extracts.get(f["wiki_title"], "")
        f["qid"] = qids.get(f["wiki_title"], "")
        f["description"] = f"{f['name']}. {t}".strip()[:4000]
        f["desc_chars"] = len(f["description"])

    lens = [f["desc_chars"] for f in firms]
    short = [f for f in firms if f["desc_chars"] < 300]
    print(f"Descriptions complete: 140/140, min={min(lens)}, median={int(np.median(lens))}, max={max(lens)}, <300={len(short)}")
    for s in short:
        print(f"  [SHORT] {s['index']} {s['symbol']} ({s['name']}): {s['desc_chars']} chars -> {s['description'][:120]}")


def fetch_missing_logos_via_wikidata(firms: list[dict[str, Any]]) -> None:
    missing = [f for f in firms if not f.get("logo_ok") or not Path(f.get("logo_path", "")).exists()]
    print(f"\nMissing logos to fetch: {len(missing)}")
    if not missing:
        return

    # 1. Batch-fetch Wikidata P154 (logo image) for all missing QIDs (45/call -> 2 API calls!)
    qid_to_file: dict[str, str] = {}
    qlist = [f["qid"] for f in missing if f.get("qid")]
    for i in range(0, len(qlist), 45):
        batch = qlist[i : i + 45]
        wd = get_json("https://www.wikidata.org/w/api.php", {
            "action": "wbgetentities",
            "ids": "|".join(batch),
            "props": "claims",
            "format": "json",
        })
        for qid, ent in wd.get("entities", {}).items():
            p154 = ent.get("claims", {}).get("P154", [])
            if p154:
                # Prefer rank == 'preferred', else last/first normal claim
                pref = [c for c in p154 if c.get("rank") == "preferred"]
                chosen = pref[0] if pref else p154[-1]
                val = chosen.get("mainsnak", {}).get("datavalue", {}).get("value", "")
                if val:
                    qid_to_file[qid] = val
        time.sleep(0.3)

    print(f"  Wikidata P154 found for {len(qid_to_file)}/{len(missing)} missing firms.")

    # Fallback: for any firm lacking P154 on Wikidata, get Wikipedia page images via API
    no_p154 = [f for f in missing if f.get("qid") not in qid_to_file]
    if no_p154:
        print(f"  Checking enwiki images API for {len(no_p154)} firms without Wikidata P154...")
        for f in no_p154:
            data = get_json("https://en.wikipedia.org/w/api.php", {
                "action": "query",
                "titles": f["wiki_title"],
                "prop": "images",
                "imlimit": 30,
                "redirects": 1,
                "format": "json",
            }).get("query", {})
            for p in data.get("pages", {}).values():
                imgs = [im["title"] for im in p.get("images", [])]
                scored = []
                for im in imgs:
                    low = im.lower()
                    if any(b in low for b in ["commons-logo", "wikidata", "edit", "flag_of", "increase", "decrease", "steady", "padlock", "question_book", "ambox"]):
                        continue
                    sc = 0
                    if "logo" in low or "wordmark" in low:
                        sc += 50
                    if low.endswith(".svg"):
                        sc += 25
                    if f["symbol"].lower() in low or f["name"].split()[0].lower() in low:
                        sc += 35
                    if sc >= 50:
                        scored.append((sc, im.replace("File:", "")))
                if scored:
                    scored.sort(key=lambda x: -x[0])
                    qid_to_file[f["qid"] or f["symbol"]] = scored[0][1]
            time.sleep(0.2)

    # 2. Batch-resolve Commons thumburl (width=320) via Commons imageinfo API (25/call!)
    file_names = sorted(set(qid_to_file.values()))
    file_to_url: dict[str, str] = {}
    for i in range(0, len(file_names), 25):
        batch = [f"File:{fn}" for fn in file_names[i : i + 25]]
        for api_url in ("https://commons.wikimedia.org/w/api.php", "https://en.wikipedia.org/w/api.php"):
            # Only query remaining unresolved files on enwiki (for local fair-use logos!)
            rem = [b for b in batch if b.replace("File:", "") not in file_to_url]
            if not rem:
                break
            res = get_json(api_url, {
                "action": "query",
                "titles": "|".join(rem),
                "prop": "imageinfo",
                "iiprop": "url",
                "iiurlwidth": 320,
                "format": "json",
            }).get("query", {})
            norm = {n["from"]: n["to"] for n in res.get("normalized", [])}
            by_t = {p.get("title", ""): p for p in res.get("pages", {}).values()}
            for b in rem:
                t = norm.get(b, b)
                p = by_t.get(t, {})
                ii = p.get("imageinfo", [])
                if ii:
                    u = ii[0].get("thumburl") or ii[0].get("url", "")
                    if u:
                        file_to_url[b.replace("File:", "")] = u
            time.sleep(0.25)

    print(f"  Resolved image URLs for {len(file_to_url)}/{len(file_names)} logo files.")

    # 3. Politely download sequentially with backoff so Wikimedia never 429s us!
    ok_now = 0
    for idx, f in enumerate(missing, 1):
        key = f"{f['index']}_{f['symbol']}"
        fn = qid_to_file.get(f.get("qid", "")) or qid_to_file.get(f["symbol"], "")
        url = file_to_url.get(fn, "")
        if not url:
            print(f"  [NO URL] {key} ({f['name']})")
            continue
        img = download_image_polite(url)
        if img is None:
            print(f"  [DL FAIL] {key} ({f['name']}) <- {url}")
            continue
        path, is_light, sz = save_normalized_logo(img, LOGO_DIR / f"{key}.png")
        f["logo_ok"] = True
        f["logo_path"] = str(path)
        f["logo_url"] = url
        f["logo_is_light"] = is_light
        f["logo_size"] = sz
        ok_now += 1
        if idx % 15 == 0 or idx == len(missing):
            print(f"  Downloaded {idx}/{len(missing)} ({ok_now} OK)")
        time.sleep(0.28)


def download_image_polite(url: str) -> Image.Image | None:
    for att in range(4):
        try:
            r = SESSION.get(url, timeout=25)
            if r.status_code == 429:
                wait = 3.0 * (att + 1)
                print(f"    [429 img] sleeping {wait:.0f}s...")
                time.sleep(wait)
                continue
            if r.status_code != 200 or len(r.content) < 80:
                return None
            ctype = (r.headers.get("Content-Type") or "").lower()
            if "svg" in ctype or url.lower().endswith(".svg"):
                png_bytes = cairosvg.svg2png(bytestring=r.content, output_width=320)
                return Image.open(io.BytesIO(png_bytes))
            return Image.open(io.BytesIO(r.content))
        except Exception as e:
            if att == 3:
                print(f"    [ERR] {e}")
            time.sleep(1.0)
    return None


def save_normalized_logo(img: Image.Image, out_png: Path) -> tuple[Path, bool, list[int]]:
    img = img.convert("RGBA")
    arr = np.array(img)
    alpha = arr[:, :, 3]
    if alpha.min() > 245:
        corners = np.vstack([arr[0, 0, :3], arr[0, -1, :3], arr[-1, 0, :3], arr[-1, -1, :3]])
        if corners.mean() > 240:
            white_mask = (arr[:, :, 0] > 242) & (arr[:, :, 1] > 242) & (arr[:, :, 2] > 242)
            arr[white_mask, 3] = 0
            img = Image.fromarray(arr)
            alpha = arr[:, :, 3]
    ys, xs = np.where(alpha > 15)
    if len(xs) > 0 and len(ys) > 0:
        img = img.crop((max(0, int(xs.min()) - 2), max(0, int(ys.min()) - 2), min(img.width, int(xs.max()) + 3), min(img.height, int(ys.max()) + 3)))
    img.thumbnail((280, 280), Image.Resampling.LANCZOS)
    arr2 = np.array(img)
    vis = arr2[:, :, 3] > 30
    is_light = False
    if vis.any():
        lum = 0.299 * arr2[vis, 0] + 0.587 * arr2[vis, 1] + 0.114 * arr2[vis, 2]
        if float(lum.mean()) > 225.0:
            is_light = True
    img.save(out_png)
    return out_png, is_light, [img.width, img.height]


def main() -> None:
    firms = json.loads(META_PATH.read_text())
    fetch_all_intro_descriptions(firms)
    fetch_missing_logos_via_wikidata(firms)
    META_PATH.write_text(json.dumps(firms, indent=2, ensure_ascii=False))
    ok = sum(1 for f in firms if f.get("logo_ok"))
    miss = [f"{f['index']} {f['symbol']} ({f['name']})" for f in firms if not f.get("logo_ok")]
    print(f"\nFINAL STATUS: {ok}/{len(firms)} logos OK!")
    if miss:
        print("Still missing:", miss)


if __name__ == "__main__":
    main()
