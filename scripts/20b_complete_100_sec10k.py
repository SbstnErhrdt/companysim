#!/usr/bin/env python3
"""Complete the 6 integrated-format SEC 10-Ks (C, COP, GE, INTC, MCD, MS) and strip leading
forward-looking boilerplate on (USB, AMZN, DE, AMD) -> 100/100 spotless SEC 10-K Item 1 Business texts."""
from __future__ import annotations

import os

import importlib.util
import json
import re
import time
from pathlib import Path

import requests

spec = importlib.util.spec_from_file_location("m20", str(Path(__file__).resolve().parent / "20_fetch_rich_texts_sec10k_and_wiki.py"))
m20 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m20)

OUT_DIR = (Path(os.environ.get("COMPANYSIM_DATA_ROOT", ".")) / "artifacts/umap_dax40_sp100")
SEC_CACHE = OUT_DIR / "sec10k_cache_v2"
SEC_HEADERS = {"User-Agent": "CompanySimResearch/1.0 (your-email@example.com)", "Accept-Encoding": "gzip, deflate"}

# Exact business-section start anchors for integrated-format 10-Ks & forward-looking trims
ANCHOR_PATTERNS: dict[str, str] = {
    "C": r"(?i)^overview$",
    "COP": r"(?i)^items?\s+1\s+and\s+2\.\s+business\s+and\s+properties",
    "GE": r"(?i)^about\s+ge\s+aerospace",
    "INTC": r"(?i)^our\s+business$",
    "MCD": r"(?i)^general$",
    "MS": r"(?i)^overview$",
    "USB": r"(?i)^general\s+business\s+description$",
    "AMZN": r"(?i)^general$|we\s+seek\s+to\s+be\s+earth",
    "DE": r"(?i)^general$|^overview$|deere\s+&\s+company\s+is\s+a\s+world\s+leader|our\s+business",
    "AMD": r"(?i)^general$|^overview$|advanced\s+micro\s+devices.*global\s+semiconductor",
}

MIN_LINE_IDX: dict[str, int] = {
    "C": 100,
    "COP": 135,
    "GE": 105,
    "INTC": 150,
    "MCD": 60,
    "MS": 185,
    "USB": 85,
    "AMZN": 40,
    "DE": 40,
    "AMD": 40,
}


def extract_from_anchor(lines: list[str], pat: str, min_idx: int) -> str:
    rx = re.compile(pat)
    start_i = None
    for i in range(min_idx, min(len(lines), 1200)):
        if rx.search(lines[i]):
            # Ensure prose follows (not a short TOC row)
            nxt = " ".join(lines[i : i + 12])
            if len(nxt) > 350 and not re.search(r"(?i)table\s+of\s+contents", lines[i]):
                start_i = i
                break
    if start_i is None:
        return ""
    out_lines: list[str] = []
    for k in range(start_i, min(len(lines), start_i + 350)):
        ln = lines[k]
        if k > start_i + 5 and re.match(r"(?i)^item\s+(?:1a|1b|2)\b", ln) and len(ln) < 90:
            break
        alpha = sum(c.isalpha() for c in ln)
        if len(ln) > 15 and alpha / len(ln) < 0.48:
            continue
        if len(ln) < 4:
            continue
        # Drop repeated running headers like "Business and PropertiesTable of Contents"
        if re.search(r"(?i)table\s+of\s+contents$", ln) and len(ln) < 70:
            continue
        out_lines.append(ln)
        if sum(len(x) for x in out_lines) > 7200:
            break
    return m20.truncate_sentences("\n".join(out_lines), max_chars=5350)


def main() -> None:
    sess = requests.Session()
    sess.headers.update(SEC_HEADERS)
    firms = json.loads((OUT_DIR / "constituents_v2_rich.json").read_text())
    fmap = {f["symbol"]: f for f in firms if f["index"] == "SP100"}

    for sym, pat in ANCHOR_PATTERNS.items():
        cp = SEC_CACHE / f"{sym}.json"
        rec = json.loads(cp.read_text())
        time.sleep(0.15)
        raw = sess.get(rec["doc_url"], headers=SEC_HEADERS, timeout=45).content
        lines = m20.html_to_clean_lines(raw)
        txt = extract_from_anchor(lines, pat, MIN_LINE_IDX[sym])
        if len(txt) < 1000:
            print(f"[WARN] {sym}: only {len(txt)} chars with pat={pat}!", flush=True)
            continue
        rec["text"] = txt
        rec["chars"] = len(txt)
        rec["status"] = "ok"
        cp.write_text(json.dumps(rec, indent=2, ensure_ascii=False))

        f = fmap[sym]
        f["rich_text"] = f"{f['name']} ({sym}). " + txt
        f["rich_source"] = f"SEC {rec['form']} Item 1 ({rec['filing_date']})"
        f["sec_filing_date"] = rec["filing_date"]
        f["sec_form"] = rec["form"]
        f["sec_cik"] = rec["cik"]
        f["rich_chars"] = len(f["rich_text"])
        print(f"[FIXED] {sym:6s} ({rec['filing_date']}) -> {len(txt):4d}c | {txt[:95].replace(chr(10), ' ')}", flush=True)

    (OUT_DIR / "constituents_v2_rich.json").write_text(json.dumps(firms, indent=2, ensure_ascii=False))
    sp = [f for f in firms if f["index"] == "SP100"]
    sec_ok = sum(1 for f in sp if f["rich_source"].startswith("SEC "))
    dates = sorted(f.get("sec_filing_date", "") for f in sp)
    print(f"\nFINAL S&P 100 SEC 10-K coverage: {sec_ok}/100 | filing dates: {dates[0]} to {dates[-1]} | min_chars={min(f['rich_chars'] for f in sp)}")


if __name__ == "__main__":
    main()
