#!/usr/bin/env python3
"""Stage A (Paper V2, clean iXBRL bytes parser): Fetch rich domain-matched business descriptions for
S&P 100 (latest SEC EDGAR 10-K Item 1) and DAX 40 (full operational Wikipedia business/divisions/products sections),
attach canonical 11-sector GICS labels, upgrade DHL logo, and auto-trim all 140 logos for crisp A4 print legibility.
"""
from __future__ import annotations

import os

import html as pyhtml
import io
import json
import re
import time
from pathlib import Path
from typing import Any

import requests
from lxml import html as lxml_html
from PIL import Image

OUT_DIR = (Path(os.environ.get("COMPANYSIM_DATA_ROOT", ".")) / "artifacts/umap_dax40_sp100")
SEC_CACHE = OUT_DIR / "sec10k_cache_v2"
LOGO_V2_DIR = OUT_DIR / "logos_v2"
SEC_CACHE.mkdir(parents=True, exist_ok=True)
LOGO_V2_DIR.mkdir(parents=True, exist_ok=True)

SEC_HEADERS = {
    "User-Agent": "CompanySimResearch/1.0 (your-email@example.com)",
    "Accept-Encoding": "gzip, deflate",
}
WIKI_HEADERS = {
    "User-Agent": "CompanySimResearch/1.0 (academic-open-data@example.com)",
}

# Explicit CIK overrides where SEC company_tickers.json lists multiple or newly re-domiciled CIKs
CIK_OVERRIDES: dict[str, int] = {
    "XOM": 34088,  # Exxon Mobil Corporation (primary 10-K filer)
}

# Canonical MSCI/GICS 11-sector mapping for all 40 DAX 40 constituents
DAX40_GICS_SECTOR: dict[str, str] = {
    "ADS": "Consumer Discretionary",
    "AIR": "Industrials",
    "ALV": "Financials",
    "BAS": "Materials",
    "BAYN": "Health Care",
    "BEI": "Consumer Staples",
    "BMW": "Consumer Discretionary",
    "BNR": "Industrials",
    "CBK": "Financials",
    "CON": "Consumer Discretionary",
    "DB1": "Financials",
    "DBK": "Financials",
    "DHL": "Industrials",
    "DTE": "Communication Services",
    "DTG": "Industrials",
    "ENR": "Industrials",
    "EOAN": "Utilities",
    "FME": "Health Care",
    "FRE": "Health Care",
    "G1A": "Industrials",
    "G24": "Communication Services",
    "HEI": "Materials",
    "HEN3": "Consumer Staples",
    "HNR1": "Financials",
    "IFX": "Information Technology",
    "MBG": "Consumer Discretionary",
    "MRK": "Health Care",
    "MTX": "Industrials",
    "MUV2": "Financials",
    "PAH3": "Consumer Discretionary",
    "QIA": "Health Care",
    "RHM": "Industrials",
    "RWE": "Utilities",
    "SAP": "Information Technology",
    "SHL": "Health Care",
    "SIE": "Industrials",
    "SY1": "Materials",
    "VNA": "Real Estate",
    "VOW3": "Consumer Discretionary",
    "ZAL": "Consumer Discretionary",
}

WIKI_EXCLUDE_SECTION_RE = re.compile(
    r"(?i)\b(history|controvers|critic|litigation|scandal|lawsuit|sponsor|sport|award|board|"
    r"ceo|executive|leadership|management|ownership|shareholder|see also|references|"
    r"external links|further reading|notes|bibliography|headquarters|logo|branding|"
    r"environmental record|carbon|philanthrop|labor|labour|strike|union|incident|accident|"
    r"fines|antitrust|privacy|lobbying|political|tax|finances|financials|financial data|"
    r"corporate governance|corporate affairs|key people|timeline|gallery|nazi|origins)\b"
)

WIKI_INCLUDE_SECTION_RE = re.compile(
    r"(?i)\b(operation|business|product|service|division|segment|brand|subsidiar|activit|"
    r"portfolio|structure|aircraft|vehicle|car|truck|model|drug|pipeline|pharma|market|"
    r"technolog|platform|energy|software|bank|insur|reinsur|chemical|health|medical|"
    r"diagnostic|retail|logistic|network|telecom|semiconductor|chip|defense|defence|"
    r"armament|engine|turbine|grid|real estate|housing|cement|material|flavou?r|fragrance|"
    r"adhesive|beauty|skin|apparel|footwear|commerce|manufacturing|research|core)\b"
)


def clean_whitespace(text: str) -> str:
    text = pyhtml.unescape(text)
    text = text.replace("\xa0", " ").replace("\u200b", "").replace("\u2009", " ").replace("\ufeff", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def truncate_sentences(text: str, max_chars: int = 5400) -> str:
    text = clean_whitespace(text)
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    m = list(re.finditer(r"[\.\!\?]\s+", cut))
    if m and m[-1].end() > int(max_chars * 0.72):
        return cut[: m[-1].end()].strip()
    return cut.rsplit(" ", 1)[0].strip()


def html_to_clean_lines(raw_bytes: bytes) -> list[str]:
    """Parse iXBRL / HTML SEC 10-K cleanly from UTF-8 bytes so lxml never falls back on XML declarations."""
    # Strip huge ix:header / script / style blocks before DOM parse
    raw_bytes = re.sub(rb"(?is)<ix:header.*?</ix:header>", b" ", raw_bytes)
    raw_bytes = re.sub(rb"(?is)<script.*?</script>", b" ", raw_bytes)
    raw_bytes = re.sub(rb"(?is)<style.*?</style>", b" ", raw_bytes)
    # Remove XML declaration cleanly if present
    raw_bytes = re.sub(rb"(?is)^\s*<\?xml[^>]*\?>", b"", raw_bytes)

    parser = lxml_html.HTMLParser(encoding="utf-8", recover=True)
    doc = lxml_html.fromstring(raw_bytes, parser=parser)

    # Drop hidden iXBRL blocks
    for el in doc.xpath('//*[contains(@style,"display:none") or contains(@style,"display: none")]'):
        parent = el.getparent()
        if parent is not None:
            parent.remove(el)

    block_tags = {"p", "div", "h1", "h2", "h3", "h4", "h5", "h6", "li", "tr", "br", "section"}
    for el in doc.iter():
        if isinstance(el.tag, str) and el.tag.lower() in block_tags:
            el.tail = ("\n" + el.tail) if el.tail else "\n"

    text = pyhtml.unescape(doc.text_content())
    text = text.replace("\xa0", " ").replace("\u200b", "").replace("\u2009", " ").replace("\ufeff", "")
    lines: list[str] = []
    for ln in text.splitlines():
        s = re.sub(r"\s+", " ", ln).strip()
        if not s:
            continue
        if re.fullmatch(r"[\d\-\–—\|•·,%\$\.\(\)\s]+", s):
            continue
        if re.fullmatch(r"(?i)(table of contents|index|page\s+\d+)", s):
            continue
        lines.append(s)
    return lines


def extract_item1_business(raw_bytes: bytes, form: str = "10-K") -> tuple[str, str]:
    """Locate the true opening of SEC 10-K Item 1 (Business), skipping TOC and later cross-references."""
    lines = html_to_clean_lines(raw_bytes)
    if len(lines) < 40:
        return "", "html_too_short"

    n_lines = len(lines)

    # Detect standalone / opening Item 1 headings (NOT mid-sentence cross-refs!)
    item1_exact_re = re.compile(
        r"(?i)^(?:part\s+i[\.\s:\-–—]*)?item\s+1(?![a-z0-9])[\.\s:\-–—]*(?:business|overview|description\s+of\s+(?:the\s+)?business|general)?[\.\s]*$"
    )
    item1_prefix_re = re.compile(
        r"(?i)^(?:part\s+i[\.\s:\-–—]*)?item\s+1(?![a-z0-9])[\.\s:\-–—]+(?:business|overview|description\s+of\s+(?:the\s+)?business|general)\b"
    )
    item1_next_re = re.compile(r"(?i)^(?:business|overview|general|description\s+of\s+(?:the\s+)?business)[\.\s]*$")
    item_end_re = re.compile(
        r"(?i)^item\s+(?:1a|1b|1c|2)(?![0-9])[\.\s:\-–—]*(?:risk\s+factors|unresolved|cybersecurity|properties)?"
    )
    toc_nearby_re = re.compile(r"(?i)^item\s+(?:1a|1b|2|3|4|5|6|7|8)\b")

    candidates: list[tuple[float, int, str]] = []
    # Only scan the first 55% of lines (Item 1 is always near the front of a 10-K)
    scan_limit = max(300, int(n_lines * 0.55))

    for i in range(min(n_lines, scan_limit)):
        ln = lines[i]
        if len(ln) > 160:
            continue
        # Reject TOC rows ending in page numbers
        if re.search(r"(\.{3,}|\s+\d{1,3})\s*$", ln) and len(ln) < 110:
            continue
        # Reject cross-references like "Item 1. Business — Patents" or "Item 1. Business—Reimbursement"
        if re.search(r"(?i)item\s+1[\.\s]+business\s*[\-–—]\s*[a-z]", ln):
            continue

        matched = False
        start_idx = i + 1
        inline_tail = ""

        if item1_exact_re.match(ln):
            matched = True
            # Check if next line is just "Business"
            if i + 1 < n_lines and item1_next_re.match(lines[i + 1]):
                start_idx = i + 2
        elif item1_prefix_re.match(ln):
            matched = True
            # Keep text after "Item 1. Business" if prose starts on the same line
            rem = item1_prefix_re.sub("", ln).strip(" .:-–—")
            if len(rem) > 40:
                inline_tail = rem

        if not matched:
            continue

        # Check if this is inside the Table of Contents: if >= 2 other Item headings appear in the next 15 lines
        toc_hits = sum(1 for k in range(start_idx, min(n_lines, start_idx + 18)) if toc_nearby_re.match(lines[k]))
        if toc_hits >= 2:
            continue

        # Collect prose until Item 1A / 1B / 2 (or 8000 chars)
        body_lines: list[str] = [inline_tail] if inline_tail else []
        end_hit = False
        for k in range(start_idx, min(n_lines, start_idx + 450)):
            lk = lines[k]
            if item_end_re.match(lk) and len(lk) < 110 and sum(len(x) for x in body_lines) > 600:
                end_hit = True
                break
            body_lines.append(lk)
            if sum(len(x) for x in body_lines) > 9000:
                break

        raw_span = "\n".join(body_lines)
        if len(raw_span) < 1200:
            continue

        # Check if "PART I" appears in the previous 5 lines (HUGE signal for the real Item 1!)
        prev_ctx = " ".join(lines[max(0, i - 5) : i + 1])
        has_part1 = 1.0 if re.search(r"(?i)\bpart\s+i\b", prev_ctx) else 0.0
        has_biz_word = 1.0 if re.search(r"(?i)business|overview", ln + " " + (lines[i + 1] if i + 1 < n_lines else "")) else 0.0
        # Prose density in first 3000 chars
        samp = raw_span[:3000]
        n_prose = len(re.findall(r"[a-z]{3,}\s+[a-z]{2,}\s+[a-z]{3,}", samp))
        # Strongly prefer EARLIER valid matches (real Item 1 is the first non-TOC occurrence!)
        pos_bonus = max(0.0, 1.0 - (i / max(scan_limit, 1))) * 60.0
        score = pos_bonus + 80.0 * has_part1 + 35.0 * has_biz_word + min(n_prose, 120) * 0.5 + (15.0 if end_hit else 0.0)
        candidates.append((score, i, raw_span))

    # Fallback: some modern 10-Ks (like Costco/McDonald's/etc.) use "Item 1. Business" inside a single line or table cell
    # or put "PART I" followed directly by "Overview" / "General" without "Item 1" text on its own line
    if not candidates:
        for i in range(min(n_lines, scan_limit)):
            ln = lines[i]
            if re.search(r"(?i)\bitem\s+1(?![a-z0-9])\b", ln) and re.search(r"(?i)business", ln):
                if re.search(r"(\.{3,}|\s+\d{1,3})\s*$", ln) and len(ln) < 110:
                    continue
                toc_hits = sum(1 for k in range(i + 1, min(n_lines, i + 18)) if toc_nearby_re.match(lines[k]))
                if toc_hits >= 2:
                    continue
                body_lines = []
                for k in range(i + 1, min(n_lines, i + 400)):
                    if item_end_re.match(lines[k]) and len(lines[k]) < 110 and sum(len(x) for x in body_lines) > 600:
                        break
                    body_lines.append(lines[k])
                    if sum(len(x) for x in body_lines) > 9000:
                        break
                span = "\n".join(body_lines)
                if len(span) >= 1200:
                    candidates.append((50.0 - i * 0.01, i, span))
                    break

    if not candidates:
        return "", "item1_not_found"

    candidates.sort(key=lambda x: -x[0])
    _, chosen_idx, best_span = candidates[0]

    # Clean leading boilerplate / forward-looking statements / numeric tables
    paras = [p.strip() for p in best_span.split("\n") if p.strip()]
    cleaned: list[str] = []
    skip_boilerplate = False
    for p in paras:
        if re.match(r"(?i)^(cautionary\s+(note|statement)|forward[- ]looking\s+statements|available\s+information|website\s+access|note\s+regarding\s+forward)", p):
            skip_boilerplate = True
            continue
        if skip_boilerplate:
            if re.match(r"(?i)^(general|overview|business|our\s+business|our\s+company|company\s+overview|segments|products|who\s+we\s+are|introduction)", p) or (
                len(p) > 200 and not re.search(r"(?i)forward[- ]looking|private\s+securities\s+litigation|sec\.gov|edgar", p)
            ):
                skip_boilerplate = False
            else:
                continue
        if len(p) < 400 and re.search(r"(?i)(sec\.gov|public\s+reference\s+room|available\s+free\s+of\s+charge|private\s+securities\s+litigation\s+reform)", p):
            continue
        # Drop pure numeric table cells / tiny non-word fragments
        alpha = sum(c.isalpha() for c in p)
        if len(p) > 15 and alpha / len(p) < 0.48:
            continue
        if len(p) < 4:
            continue
        cleaned.append(p)
        if sum(len(x) for x in cleaned) > 7200:
            break

    body = truncate_sentences("\n".join(cleaned), max_chars=5350)
    if len(body) < 800:
        return "", f"cleaned_too_short({len(body)})"
    return body, "ok"


def fetch_sec_10k_for_sp100(sp_firms: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    sess = requests.Session()
    sess.headers.update(SEC_HEADERS)

    r = sess.get("https://www.sec.gov/files/company_tickers.json", timeout=25)
    r.raise_for_status()
    tmap: dict[str, list[tuple[int, str]]] = {}
    for v in r.json().values():
        tmap.setdefault(v["ticker"].upper(), []).append((int(v["cik_str"]), v["title"]))

    results: dict[str, dict[str, Any]] = {}
    ok_cnt = 0

    for idx, f in enumerate(sp_firms, 1):
        sym = f["symbol"].upper()
        cache_p = SEC_CACHE / f"{sym}.json"
        if cache_p.exists():
            rec = json.loads(cache_p.read_text())
            if rec.get("status") == "ok" and len(rec.get("text", "")) >= 1000:
                results[sym] = rec
                ok_cnt += 1
                continue

        ciks = [(CIK_OVERRIDES[sym], f["name"])] if sym in CIK_OVERRIDES else tmap[sym]
        chosen = None
        chosen_cik = ciks[0][0]
        chosen_title = ciks[0][1]

        for cik, sec_title in ciks:
            time.sleep(0.14)
            sr = sess.get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", timeout=25)
            sr.raise_for_status()
            sdata = sr.json()
            recent = sdata["filings"]["recent"]
            for target_form in ("10-K", "20-F"):
                for form, acc, dt, doc in zip(
                    recent["form"], recent["accessionNumber"], recent["filingDate"], recent["primaryDocument"]
                ):
                    if form == target_form and doc.lower().endswith((".htm", ".html")):
                        chosen = (form, acc, dt, doc)
                        chosen_cik = cik
                        chosen_title = sec_title
                        break
                if chosen:
                    break
            if chosen:
                break

        if not chosen:
            rec = {"symbol": sym, "cik": chosen_cik, "status": "no_10k_found", "text": ""}
            cache_p.write_text(json.dumps(rec, indent=2))
            results[sym] = rec
            print(f"[{idx:3d}/100] {sym:6s} -> NO 10-K FOUND", flush=True)
            continue

        form, acc, dt, doc = chosen
        acc_nodash = acc.replace("-", "")
        doc_url = f"https://www.sec.gov/Archives/edgar/data/{chosen_cik}/{acc_nodash}/{doc}"
        time.sleep(0.14)
        try:
            dr = sess.get(doc_url, timeout=45)
            dr.raise_for_status()
            item1, status = extract_item1_business(dr.content, form=form)
        except Exception as exc:
            item1, status = "", f"fetch_error:{exc}"

        rec = {
            "symbol": sym,
            "name": f["name"],
            "cik": chosen_cik,
            "sec_title": chosen_title,
            "form": form,
            "filing_date": dt,
            "accession": acc,
            "doc_url": doc_url,
            "status": status,
            "chars": len(item1),
            "text": item1,
        }
        cache_p.write_text(json.dumps(rec, indent=2, ensure_ascii=False))
        results[sym] = rec
        if status == "ok":
            ok_cnt += 1
        preview = item1[:82].replace("\n", " ")
        print(f"[{idx:3d}/100] {sym:6s} | {form:4s} {dt} | {status:16s} | {len(item1):4d}c | {preview}", flush=True)

    print(f"\nSEC 10-K v2 extraction summary: {ok_cnt}/100 OK", flush=True)
    return results


def extract_rich_wiki_business(full_text: str, company_name: str) -> str:
    """Strictly split ONLY on level-2 headings (== Heading ==, NOT ===) to capture Products/Operations cleanly."""
    # Split on exact level-2 headings
    parts = re.split(r"(?m)^==\s+([^=\n]+?)\s+==\s*$", full_text)
    lead = clean_whitespace(parts[0])
    selected: list[str] = [lead]

    for i in range(1, len(parts) - 1, 2):
        heading = parts[i].strip()
        body = clean_whitespace(parts[i + 1])
        if not body or len(body) < 80:
            continue
        if WIKI_EXCLUDE_SECTION_RE.search(heading):
            continue
        if WIKI_INCLUDE_SECTION_RE.search(heading):
            sub_clean = re.sub(r"(?m)^={3,}\s*([^=\n]+?)\s*={3,}\s*$", r"\1:", body)
            selected.append(f"{heading}: {sub_clean}")

    # If still short (< 900 chars, e.g. SHL/SY1/QIA where Wikipedia puts current business under History/21st century),
    # append non-reference modern subsections (21st century / Key figures / since 20xx / Business Development)
    if sum(len(s) for s in selected) < 900:
        for i in range(1, len(parts) - 1, 2):
            heading = parts[i].strip()
            body = clean_whitespace(parts[i + 1])
            if re.search(r"(?i)see also|references|external links|further reading|notes|bibliography", heading):
                continue
            # Check for modern subsections inside History (e.g. "21st century", "2000s", "2010s", "since 2003", "Business Development")
            subparts = re.split(r"(?m)^===\s+([^=\n]+?)\s+===\s*$", body)
            for j in range(1, len(subparts) - 1, 2):
                sh = subparts[j].strip()
                sb = clean_whitespace(subparts[j + 1])
                if re.search(r"(?i)21st|2000|2010|2020|since\s+20|business|product|operation|division|segment|key\s+figures", sh) and len(sb) >= 80:
                    selected.append(f"{sh}: {sb}")
            if not re.search(r"(?i)history", heading) and len(body) >= 80 and f"{heading}: " not in "\n".join(selected):
                selected.append(f"{heading}: {body}")

    combined = f"{company_name}. " + "\n\n".join(selected)
    return truncate_sentences(combined, max_chars=5350)


def fetch_rich_wiki_for_dax40(dax_firms: list[dict[str, Any]]) -> dict[str, str]:
    sess = requests.Session()
    sess.headers.update(WIKI_HEADERS)
    out: dict[str, str] = {}
    for idx, f in enumerate(dax_firms, 1):
        sym = f["symbol"]
        title = f["wiki_title"]
        time.sleep(0.10)
        r = sess.get(
            "https://en.wikipedia.org/w/api.php",
            params={"action": "query", "format": "json", "prop": "extracts", "explaintext": "1", "redirects": "1", "titles": title},
            timeout=25,
        )
        r.raise_for_status()
        pages = r.json().get("query", {}).get("pages", {})
        full_txt = next(iter(pages.values())).get("extract", "") if pages else ""
        rich = extract_rich_wiki_business(full_txt, f["name"]) if full_txt else f["description"]
        out[sym] = rich
        print(f"[{idx:2d}/40] DAX {sym:5s} ({title[:26]:26s}) -> {len(rich):4d}c", flush=True)
    return out


def main() -> None:
    firms = json.loads((OUT_DIR / "constituents_v2_rich.json").read_text())
    dax_firms = [f for f in firms if f["index"] == "DAX40"]
    sp_firms = [f for f in firms if f["index"] == "SP100"]

    print("=== Step 1: Re-fetching clean level-2 Wikipedia operational profiles for DAX 40 ===", flush=True)
    dax_rich = fetch_rich_wiki_for_dax40(dax_firms)

    print("\n=== Step 2: Re-fetching clean iXBRL SEC EDGAR 10-K Item 1 for all 100 S&P 100 firms ===", flush=True)
    sp_sec = fetch_sec_10k_for_sp100(sp_firms)

    failed_sp = []
    for f in firms:
        sym = f["symbol"]
        if f["index"] == "DAX40":
            f["gics_sector"] = DAX40_GICS_SECTOR[sym]
            f["rich_text"] = dax_rich[sym]
            f["rich_source"] = "Wikipedia Business & Operations"
            f["rich_chars"] = len(f["rich_text"])
        else:
            f["gics_sector"] = f["official_sector"]
            rec = sp_sec[sym]
            if rec.get("status") == "ok" and len(rec.get("text", "")) >= 1000:
                f["rich_text"] = f"{f['name']} ({sym}). " + rec["text"]
                f["rich_source"] = f"SEC {rec['form']} Item 1 ({rec['filing_date']})"
                f["sec_filing_date"] = rec["filing_date"]
                f["sec_form"] = rec["form"]
                f["sec_cik"] = rec["cik"]
            else:
                failed_sp.append((sym, rec.get("status"), len(rec.get("text", ""))))
                f["rich_text"] = f["description"]
                f["rich_source"] = "Wikipedia fallback"
            f["rich_chars"] = len(f["rich_text"])

    out_path = OUT_DIR / "constituents_v2_rich.json"
    out_path.write_text(json.dumps(firms, indent=2, ensure_ascii=False))
    print(f"\nSaved {out_path}")
    print(f"DAX 40 rich_chars: min={min(f['rich_chars'] for f in dax_firms)}, median={sorted(f['rich_chars'] for f in dax_firms)[20]}, max={max(f['rich_chars'] for f in dax_firms)}")
    print(f"SP 100 rich_chars: min={min(f['rich_chars'] for f in sp_firms)}, median={sorted(f['rich_chars'] for f in sp_firms)[50]}, max={max(f['rich_chars'] for f in sp_firms)}")
    if failed_sp:
        print(f"WARNING — {len(failed_sp)} S&P 100 firms fell back: {failed_sp}")
    else:
        print("SUCCESS — 100/100 S&P 100 firms cleanly extracted from SEC EDGAR 10-K Item 1!")


if __name__ == "__main__":
    main()
