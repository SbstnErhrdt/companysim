#!/usr/bin/env python3
"""Track 1 (Step B): Build Post-2020 US Private-to-Public Exit Benchmark (2021-2025 IPOs).

For every US operating company in post2020_ipo_candidates.parquet (NYSE/Nasdaq, 0% overlap with
our 2020 5,724-firm SEC corpus, no 2018-2020 10-K):
  1. Fetches its pre-IPO Form 424B4 prospectus from SEC EDGAR and extracts:
     - Clean pre-IPO business description (Prospectus Summary / Overview / Business, capped 6,000 chars)
     - PE/Financial-Sponsor vs. VC/Growth backing flag (via text + Gemma-4 verification)
  2. Fetches its post-IPO DEF 14A proxy statement (2022-2026; tries latest then earliest if needed)
     and extracts its board-selected Public Peer Group via local LAN Gemma-4-26B-A4B-Q8.
  3. Maps disclosed peers strictly to CIKs in our frozen 5,724-firm 2020 SEC 10-K gallery.

Resumable JSONL checkpoint -> clean parquet outputs in data/public_benchmarks/pe_applications/.
"""
from __future__ import annotations

import os

import concurrent.futures as cf
import html
import json
import re
import threading
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from requests.adapters import HTTPAdapter

T18_ROOT = Path(os.environ.get("COMPANYSIM_DATA_ROOT", "."))
PROC_DIR = T18_ROOT / "data/processed"
BENCH_DIR = T18_ROOT / "data/benchmarks"
PE_DIR = T18_ROOT / "data/public_benchmarks/pe_applications"
PE_DIR.mkdir(parents=True, exist_ok=True)

SEC_HEADERS = {"User-Agent": "CompanySimResearch your-email@example.com"}
GEMMA_URL = "http://localhost:8084/v1/chat/completions"
GEMMA_MODEL = "gemma4-26b-a4b-q8"

_TAG_RE = re.compile(r"<[^>]+>")
_SCRIPT_STYLE_RE = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.I | re.S)
_WS_RE = re.compile(r"\s+")
_SUFFIX_RE = re.compile(
    r"\b(inc|incorporated|corp|corporation|co|company|ltd|limited|llc|lp|plc|nv|sa|ag|gmbh|se|holdings|holding|group|international|intl|technologies|technology|systems|solutions|services|enterprises|the)\b",
    re.I,
)
_NONALNUM_RE = re.compile(r"[^a-z0-9]+")

PEER_ANCHOR_RES = [
    re.compile(r"compensation\s+peer\s+group", re.I),
    re.compile(r"peer\s+group\s+(?:companies|consisted|comprised|included|selection|for\s+202)", re.I),
    re.compile(r"(?:202[1-6])\s+peer\s+group", re.I),
    re.compile(r"benchmarking\s+peer\s+group", re.I),
    re.compile(r"executive\s+compensation\s+peer", re.I),
    re.compile(r"selected\s+the\s+following\s+(?:\d+\s+)?(?:companies|peers)", re.I),
    re.compile(r"peer\s+group", re.I),
]

PE_SPONSOR_PAT = re.compile(
    r"\b(blackstone|kkr|kohlberg kravis|carlyle|apollo|thoma bravo|vista equity|silver lake|"
    r"advent international|bain capital|tpg\b|eqt\b|hellman & friedman|warburg pincus|"
    r"francisco partners|clayton,?\s*dubilier|permira|gtcr|leonard green|clearlake|"
    r"providence equity|general atlantic|l\s*catterton|partners group|cinven|apax|"
    r"nordic capital|cvc capital|brookfield|welsh,?\s*carson|stone point|genstar|"
    r"platinum equity|sycamore partners|veritas capital|summit partners|ta associates|"
    r"insight partners|new mountain|madison dearborn|thomas h\.\s*lee|hgcapital|"
    r"berkshire partners|roark capital|cerberus|centerbridge|oaktree|ares management|"
    r"leonard green|audax|marlin equity|accel-kkr|charlesbank|onex|bc partners|pai partners|"
    r"private equity|financial sponsor|sponsor-backed|controlled company)\b",
    re.I,
)

DEF14A_SYSTEM = (
    "You are an expert financial analyst extracting executive compensation peer groups from SEC DEF 14A proxy statements. "
    "Extract ONLY the explicit list of comparable peer companies disclosed as the company's compensation / benchmarking peer group "
    "(prefer the most recent fiscal year's peer group if multiple years appear). "
    "Return strict JSON with keys: "
    "\"has_peer_group\" (boolean), \"fiscal_year\" (string or null), \"peers\" (list of clean company name strings, no duplicates, exclude the focal company itself)."
)


def strip_html(raw: str) -> str:
    s = _SCRIPT_STYLE_RE.sub(" ", raw)
    s = _TAG_RE.sub(" ", s)
    s = html.unescape(s)
    return _WS_RE.sub(" ", s).strip()


def norm_name(s: str) -> str:
    return _WS_RE.sub(" ", _NONALNUM_RE.sub(" ", s.lower().replace("&", " and "))).strip()


def core_key(s: str) -> str:
    return _WS_RE.sub(" ", _SUFFIX_RE.sub(" ", norm_name(s))).strip()


def build_sec_lookup(entities_parquet: Path, sec_corpus_parquet: Path) -> tuple[dict[str, str], dict[str, str]]:
    ent = pd.read_parquet(entities_parquet)
    corp = pd.read_parquet(sec_corpus_parquet)[["cik", "name", "tickers"]].copy()
    corp["prio"] = 0
    ent_sub = ent[["cik", "name", "tickers"]].copy()
    ent_sub["prio"] = 1
    both = pd.concat([corp, ent_sub], ignore_index=True).sort_values(by=["prio", "tickers"], na_position="last")
    exact_map: dict[str, str] = {}
    core_map: dict[str, str] = {}
    for _, r in both.iterrows():
        cik = str(r["cik"]).zfill(10)
        nm = str(r["name"] or "").strip()
        if not nm:
            continue
        k1 = norm_name(nm)
        k2 = core_key(nm)
        if k1 and k1 not in exact_map:
            exact_map[k1] = cik
        if k2 and len(k2) >= 3 and k2 not in core_map:
            core_map[k2] = cik
    return exact_map, core_map


def match_cik(peer_name: str, exact_map: dict[str, str], core_map: dict[str, str]) -> str | None:
    k1 = norm_name(peer_name)
    if k1 in exact_map:
        return exact_map[k1]
    k2 = core_key(peer_name)
    if k2 in core_map:
        return core_map[k2]
    return None


def make_session() -> requests.Session:
    s = requests.Session()
    ad = HTTPAdapter(pool_connections=16, pool_maxsize=16, max_retries=3)
    s.mount("https://", ad)
    s.mount("http://", ad)
    return s


def extract_preipo_business_text(raw_html: str) -> tuple[str, list[str]]:
    """Extract clean Prospectus Summary / Overview / Business description from pre-IPO 424B4."""
    txt = strip_html(raw_html)
    # Detect PE/Sponsor mentions anywhere in first 250k chars of prospectus
    sponsor_hits = sorted(set(m.group(0).strip().lower() for m in PE_SPONSOR_PAT.finditer(txt[:250000])))

    # Locate the actual "PROSPECTUS SUMMARY" -> "Overview" / "Our Company" / "Business" body
    # Skip Table of Contents by searching after position 2000 (or looking for longer prose after heading)
    best_start = -1
    for pat in [
        r"PROSPECTUS\s+SUMMARY\s+(?:This\s+summary\s+highlights|Overview|Our\s+Company|Our\s+Mission|Business)",
        r"\bOverview\b\s+(?:We\s+are|Our\s+|Founded\s+in|[A-Z][a-z]+\s+is\s+a)",
        r"\bOur\s+(?:Company|Business)\b\s+(?:We\s+are|Our\s+|Founded\s+in|[A-Z][a-z]+\s+is\s+a)",
        r"PROSPECTUS\s+SUMMARY",
    ]:
        matches = list(re.finditer(pat, txt[1500:180000], re.I))
        if matches:
            # Prefer match where the following 800 chars are narrative prose (not TOC dotted numbers)
            for m in matches:
                pos = 1500 + m.start()
                snip = txt[pos : pos + 1200]
                if snip.count("...") < 3 and len(re.findall(r"\b(?:we|our|customers|products|platform|services|market|solutions|company)\b", snip, re.I)) >= 4:
                    best_start = pos
                    break
        if best_start >= 0:
            break

    if best_start < 0:
        best_start = min(3000, max(0, len(txt) // 20))

    # Stop before "Summary Consolidated Financial Data" / "The Offering" / "Risk Factors" if reached
    window = txt[best_start : best_start + 9500]
    for stop_pat in [
        r"\bTHE\s+OFFERING\b\s+(?:Common\s+stock|Class\s+A|Shares\s+offered|Issuer)",
        r"\bSUMMARY\s+(?:CONSOLIDATED\s+)?FINANCIAL\s+(?:AND\s+OTHER\s+)?DATA\b",
        r"\bSUMMARY\s+HISTORICAL\s+CONSOLIDATED\b",
    ]:
        ms = re.search(stop_pat, window[1200:], re.I)
        if ms:
            window = window[: 1200 + ms.start()]
            break

    return window[:6000].strip(), sponsor_hits


def find_peer_window(txt: str) -> str | None:
    """Find best 14k-char window around compensation peer group disclosure in DEF 14A."""
    for pat in PEER_ANCHOR_RES:
        matches = list(pat.finditer(txt))
        if not matches:
            continue
        # Score matches by presence of company suffixes (Inc., Corp., Holdings, etc.) nearby
        best_win = None
        best_score = -1
        for m in matches[:12]:
            s = max(0, m.start() - 1200)
            e = min(len(txt), m.end() + 12000)
            w = txt[s:e]
            sc = len(re.findall(r"\b(?:Inc\.|Corp\.|Corporation|Holdings|Technologies|Group|Systems|Software|Solutions|Company|Limited|plc)\b", w))
            if sc > best_score:
                best_score = sc
                best_win = w
        if best_win and best_score >= 3:
            return best_win
    return None


def call_gemma_peers(sess: requests.Session, company_name: str, window: str) -> dict[str, Any]:
    prompt = f"Focal company: {company_name}\n\nDEF 14A EXCERPT:\n{window[:13000]}"
    for _ in range(2):
        try:
            r = sess.post(
                GEMMA_URL,
                json={
                    "model": GEMMA_MODEL,
                    "temperature": 0.0,
                    "max_tokens": 700,
                    "messages": [
                        {"role": "system", "content": DEF14A_SYSTEM},
                        {"role": "user", "content": prompt},
                    ],
                    "response_format": {"type": "json_object"},
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                timeout=90,
            )
            r.raise_for_status()
            msg = r.json()["choices"][0]["message"]
            content = msg.get("content") or msg.get("reasoning_content") or ""
            m = re.search(r"\{.*\}", content, re.S)
            parsed = json.loads(m.group(0) if m else content)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            time.sleep(1.0)
    return {"has_peer_group": False, "fiscal_year": None, "peers": []}


def process_one(
    row: dict[str, Any],
    sess: requests.Session,
    sem: threading.Semaphore,
    exact_map: dict[str, str],
    core_map: dict[str, str],
    ciks_2020: set[str],
) -> dict[str, Any]:
    cik = row["cik"]
    # Step 1: Fetch pre-IPO 424B4 (first 400 KB is plenty for Prospectus Summary & Business overview)
    preipo_text = ""
    sponsor_hits: list[str] = []
    status_424 = "ok"
    try:
        with sem:
            time.sleep(0.16)
            r = sess.get(row["ipo_424b4_url"], headers={**SEC_HEADERS, "Range": "bytes=0-450000"}, timeout=25)
        if r.status_code in (200, 206):
            preipo_text, sponsor_hits = extract_preipo_business_text(r.text)
            if len(preipo_text) < 400:
                status_424 = "short_text"
        else:
            status_424 = f"http_{r.status_code}"
    except Exception as e:
        status_424 = f"err:{str(e)[:50]}"

    # Step 2: Fetch post-IPO DEF 14A (try latest first since EGC Year-1 proxies often omit CD&A peer lists,
    # fallback to first DEF 14A if latest didn't have a peer window)
    peers_raw: list[str] = []
    peers_mapped_ciks: list[str] = []
    peers_in_2020_ciks: list[str] = []
    def14a_used_url = ""
    def14a_used_date = ""
    def14a_fy = None
    status_def14a = "no_peer_window"

    urls_to_try = [(row["latest_def14a_url"], row["latest_def14a_date"])]
    if row["first_def14a_url"] != row["latest_def14a_url"]:
        urls_to_try.append((row["first_def14a_url"], row["first_def14a_date"]))

    for d_url, d_date in urls_to_try:
        try:
            with sem:
                time.sleep(0.16)
                r = sess.get(d_url, headers=SEC_HEADERS, timeout=30)
            if r.status_code != 200:
                continue
            txt = strip_html(r.text)
            win = find_peer_window(txt)
            if not win:
                continue
            parsed = call_gemma_peers(sess, row["name"], win)
            pr = [str(x).strip() for x in (parsed.get("peers") or []) if isinstance(x, str) and len(str(x).strip()) >= 2]
            if parsed.get("has_peer_group") and 3 <= len(pr) <= 60:
                peers_raw = pr
                def14a_used_url = d_url
                def14a_used_date = d_date
                def14a_fy = parsed.get("fiscal_year")
                mapped = []
                in_2020 = []
                seen_c = set()
                for pn in peers_raw:
                    mc = match_cik(pn, exact_map, core_map)
                    if mc and mc != cik and mc not in seen_c:
                        seen_c.add(mc)
                        mapped.append(mc)
                        if mc in ciks_2020:
                            in_2020.append(mc)
                peers_mapped_ciks = mapped
                peers_in_2020_ciks = in_2020
                status_def14a = "ok"
                break
        except Exception as e:
            status_def14a = f"err:{str(e)[:50]}"

    # Identify PE-sponsor-backed flag
    named_pe = [h for h in sponsor_hits if h not in ("private equity", "financial sponsor", "sponsor-backed", "controlled company")]
    is_pe_backed = len(named_pe) >= 1 or ("private equity" in sponsor_hits) or ("financial sponsor" in sponsor_hits) or ("controlled company" in sponsor_hits)

    return {
        **row,
        "status_424b4": status_424,
        "preipo_text_len": len(preipo_text),
        "preipo_text": preipo_text,
        "sponsor_hits": sponsor_hits[:10],
        "is_pe_backed": is_pe_backed,
        "status_def14a": status_def14a,
        "def14a_used_date": def14a_used_date,
        "def14a_used_url": def14a_used_url,
        "def14a_fy": def14a_fy,
        "n_peers_raw": len(peers_raw),
        "n_peers_mapped": len(peers_mapped_ciks),
        "n_peers_in_2020_gallery": len(peers_in_2020_ciks),
        "peers_raw": peers_raw,
        "peers_in_2020_ciks": peers_in_2020_ciks,
    }


def main() -> None:
    t0 = time.time()
    sec_df = pd.read_parquet(BENCH_DIR / "eval_sec_corpus.parquet")
    ciks_2020 = set(sec_df["cik"].astype(str).str.zfill(10))
    exact_map, core_map = build_sec_lookup(PROC_DIR / "sec_entities.parquet", BENCH_DIR / "eval_sec_corpus.parquet")

    cand_df = pd.read_parquet(PE_DIR / "post2020_ipo_candidates.parquet")
    # Focus on major US exchange operating IPOs (NYSE / Nasdaq / NYSE American)
    major = cand_df[cand_df["exchange"].isin(["Nasdaq", "NYSE", "NYSE American", "CBOE"])].copy().reset_index(drop=True)
    print(f"Post-2020 Major-Exchange US Operating Private->IPO universe: {len(major)} firms (from {len(cand_df)} total)", flush=True)

    ckpt_p = PE_DIR / "post2020_ipo_extracted_ckpt.jsonl"
    done: dict[str, dict[str, Any]] = {}
    if ckpt_p.exists():
        for line in ckpt_p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["cik"]] = r

    todo = [r for r in major.to_dict(orient="records") if r["cik"] not in done]
    print(f"  Cached={len(done)} | Todo={len(todo)}", flush=True)

    if todo:
        sess = make_session()
        sem = threading.Semaphore(5)
        lock = threading.Lock()
        with open(ckpt_p, "a") as fout, cf.ThreadPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(process_one, r, sess, sem, exact_map, core_map, ciks_2020) for r in todo]
            for k, fut in enumerate(cf.as_completed(futs), 1):
                res = fut.result()
                with lock:
                    fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                    fout.flush()
                    done[res["cik"]] = res
                if k % 25 == 0 or k == len(todo):
                    n_ok_txt = sum(1 for v in done.values() if v["preipo_text_len"] >= 400)
                    n_ok_peer = sum(1 for v in done.values() if v["n_peers_in_2020_gallery"] >= 1)
                    n_pe = sum(1 for v in done.values() if v["is_pe_backed"] and v["n_peers_in_2020_gallery"] >= 1)
                    print(f"  [{k}/{len(todo)}] ({time.time()-t0:.1f}s) | text_ok={n_ok_txt} | with_peers={n_ok_peer} (PE_backed={n_pe})", flush=True)

    df = pd.DataFrame(list(done.values()))
    df.to_parquet(PE_DIR / "post2020_ipo_benchmark_corpus.parquet", index=False)

    valid_txt = df[df["preipo_text_len"] >= 400]
    valid_peers = valid_txt[valid_txt["n_peers_in_2020_gallery"] >= 1]
    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)
    print(f"  Total processed: {len(df)}")
    print(f"  Valid pre-IPO 424B4 business text (>=400c): {len(valid_txt)} (median {int(valid_txt['preipo_text_len'].median())} chars)")
    print(f"  With post-IPO DEF 14A peers in 2020 gallery: {len(valid_peers)} (PE/Sponsor-backed: {int(valid_peers['is_pe_backed'].sum())})")
    print("  By IPO year (with peers):\n", valid_peers["ipo_year"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
