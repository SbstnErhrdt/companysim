#!/usr/bin/env python3
"""Build Zero-Shot Out-of-Domain Investment-Banker M&A Fairness Opinion Benchmark.

Implements the public SEC EDGAR methodology of Eaton, Guo, Liu & Officer (2022, JFE),
"Peer Selection and Valuation in Mergers and Acquisitions":
  1. Scans our local SEC submissions.zip (1.5 GB) for all DEFM14A and SC 14D-9 merger
     filings (2017-2026) filed by companies in eval_sec_corpus.parquet (5,724 SEC 2020 10-K firms).
  2. Fetches each merger proxy / tender recommendation HTML from SEC EDGAR (polite 6 req/s).
  3. Locates the Investment Banker Fairness Opinion's "Selected Public Companies Analysis" /
     "Comparable Companies Analysis" / "Public Trading Multiples" section.
  4. Extracts structured JSON (financial_advisor, selected_public_companies) using local
     Gemma-4-26B-A4B-Q8 (http://localhost:8084/v1/chat/completions) — zero GPU contention.
  5. Maps extracted banker peer names strictly to canonical SEC CIKs (same strict lookup as
     scripts/vast_01_extract_def14a_vllm.py) and saves:
       - data/public_benchmarks/defm14a_fairness_opinions.parquet
       - data/public_benchmarks/defm14a_fairness_opinion_edges.parquet

Note on Zero-Leakage: ZERO DEFM14A or SC 14D-9 filings were ever used in CompanySim training!
"""
from __future__ import annotations

import os

import concurrent.futures as cf
import html
import json
import re
import threading
import time
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from requests.adapters import HTTPAdapter

T18_ROOT = Path(os.environ.get("COMPANYSIM_DATA_ROOT", "."))
RAW_DIR = T18_ROOT / "data/raw"
PROC_DIR = T18_ROOT / "data/processed"
BENCH_DIR = T18_ROOT / "data/benchmarks"
OUT_DIR = T18_ROOT / "data/public_benchmarks"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEC_HEADERS = {"User-Agent": "CompanySimResearch your-email@example.com"}
GEMMA_URL = "http://localhost:8084/v1/chat/completions"
GEMMA_MODEL = "gemma4-26b-a4b-q8"

_TAG_RE = re.compile(r"<[^>]+>")
_SCRIPT_STYLE_RE = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_WS_RE = re.compile(r"\s+")
_SUFFIX_RE = re.compile(
    r"\b(inc|incorporated|corp|corporation|co|company|ltd|limited|llc|lp|plc|nv|sa|ag|gmbh|se|holdings|holding|group|international|intl|technologies|technology|systems|solutions|services|enterprises|the)\b",
    re.IGNORECASE,
)
_NONALNUM_RE = re.compile(r"[^a-z0-9]+")

# Anchor phrases that mark Investment Banker comparable-company valuation tables in Fairness Opinions
FO_ANCHOR_RES = [
    re.compile(r"selected\s+public(?:ly\s+traded)?\s+compan(?:y|ies)\s+analysis", re.I),
    re.compile(r"selected\s+compan(?:y|ies)\s+analysis", re.I),
    re.compile(r"comparable\s+(?:public\s+)?compan(?:y|ies)\s+analysis", re.I),
    re.compile(r"public\s+trading\s+(?:multiples|comparables|benchmarks)", re.I),
    re.compile(r"trading\s+comparables\s+analysis", re.I),
    re.compile(r"selected\s+peer\s+group\s+analysis", re.I),
    re.compile(r"selected\s+publicly\s+traded\s+(?:companies|peers)", re.I),
    re.compile(r"comparable\s+companies\s+(?:trading|valuation)", re.I),
]

FAIRNESS_SYSTEM = (
    "You are an expert M&A investment banking analyst reading an SEC merger proxy (DEFM14A) or "
    "tender-offer recommendation (SC 14D-9) Fairness Opinion excerpt. "
    "Extract ONLY the explicit list of publicly traded comparable peer companies selected by the "
    "financial advisor(s) in their 'Selected Public Companies Analysis' / 'Comparable Companies Analysis' "
    "(trading multiples valuation). "
    "DO NOT extract precedent M&A transactions (acquired target/acquirer pairs) — ONLY publicly traded "
    "trading-multiple peer companies! Exclude the focal target company itself and exclude the acquirer unless "
    "explicitly listed inside the selected public companies table. "
    "Return strict JSON with keys: "
    "\"has_selected_public_companies\" (boolean), "
    "\"financial_advisor\" (string or null), "
    "\"selected_public_companies\" (list of clean company name strings, no duplicates)."
)


def norm_name(s: str) -> str:
    return _WS_RE.sub(" ", _NONALNUM_RE.sub(" ", s.lower().replace("&", " and "))).strip()


def core_key(s: str) -> str:
    return _WS_RE.sub(" ", _SUFFIX_RE.sub(" ", norm_name(s))).strip()


def build_sec_lookup(entities_parquet: Path, sec_corpus_parquet: Path) -> tuple[dict[str, str], dict[str, str]]:
    ent = pd.read_parquet(entities_parquet)
    corp = pd.read_parquet(sec_corpus_parquet)[["cik", "name", "tickers"]]
    # Prioritize companies inside our 5,724 10-K corpus first, then all 15,200 SEC entities
    corp["prio"] = 0
    ent_sub = ent[["cik", "name", "tickers"]].copy()
    ent_sub["prio"] = 1
    both = pd.concat([corp, ent_sub], ignore_index=True)
    both = both.sort_values(by=["prio", "tickers"], na_position="last")
    exact_map: dict[str, str] = {}
    core_map: dict[str, str] = {}
    for _, r in both.iterrows():
        cik = str(r["cik"])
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


def scan_submissions_for_ma_filings(sec_df: pd.DataFrame) -> pd.DataFrame:
    cache_p = OUT_DIR / "defm14a_candidates.parquet"
    if cache_p.exists() and cache_p.stat().st_size > 5000:
        df = pd.read_parquet(cache_p)
        print(f"  [cache] {cache_p.name}: {len(df)} candidate M&A filings", flush=True)
        return df

    sub_zip = RAW_DIR / "sec_edgar/submissions.zip"
    target_ciks = set(sec_df["cik"])
    cik_meta = sec_df.set_index("cik")[["name", "sic4", "split"]].to_dict(orient="index")
    target_forms = {"DEFM14A", "SC 14D9", "SC 14D-9", "PREM14A"}
    form_prio = {"DEFM14A": 0, "SC 14D9": 1, "SC 14D-9": 1, "PREM14A": 2}

    rows = []
    t0 = time.time()
    with zipfile.ZipFile(sub_zip) as zf:
        names = set(zf.namelist())
        for cik in sorted(target_ciks):
            fname = f"CIK{cik}.json"
            if fname not in names:
                continue
            try:
                data = json.loads(zf.read(fname))
            except Exception:
                continue
            rec = (data.get("filings") or {}).get("recent") or {}
            forms = rec.get("form") or []
            dates = rec.get("filingDate") or []
            accs = rec.get("accessionNumber") or []
            docs = rec.get("primaryDocument") or []
            cands = []
            for fm, dt, ac, doc in zip(forms, dates, accs, docs):
                fm_u = str(fm).strip().upper()
                if fm_u in target_forms and dt >= "2018-01-01" and doc:
                    cands.append((form_prio.get(fm_u, 9), dt, fm_u, ac, doc))
            if cands:
                # Prefer DEFM14A over SC 14D9 over PREM14A, then most recent date
                cands.sort(key=lambda x: (x[0], -int(x[1].replace("-", ""))))
                _, dt, fm_u, ac, doc = cands[0]
                meta = cik_meta[cik]
                rows.append(
                    {
                        "cik": cik,
                        "name": meta["name"],
                        "sic4": meta["sic4"],
                        "split": meta["split"],
                        "form": fm_u,
                        "filing_date": dt,
                        "accession": ac,
                        "primary_doc": doc,
                        "sec_url": f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{ac.replace('-', '')}/{doc}",
                    }
                )
    df = pd.DataFrame(rows)
    df.to_parquet(cache_p, index=False)
    print(
        f"  Scanned submissions.zip in {time.time()-t0:.1f}s -> found {len(df)} M&A target filings "
        f"(forms={df['form'].value_counts().to_dict()}, splits={df['split'].value_counts().to_dict()})",
        flush=True,
    )
    return df


def extract_fo_excerpt(raw_html: str) -> str | None:
    # Strip scripts/styles and HTML tags cleanly
    txt = _SCRIPT_STYLE_RE.sub(" ", raw_html)
    txt = _TAG_RE.sub("\n", txt)
    txt = html.unescape(txt)
    txt = re.sub(r"[ \t]+", " ", txt)
    txt = re.sub(r"\n{3,}", "\n\n", txt)

    # Find all matches of Selected Public Companies Analysis (skip Table of Contents hits in first 12% if later hit exists)
    hits = []
    n = len(txt)
    for rx in FO_ANCHOR_RES:
        for m in rx.finditer(txt):
            pos = m.start()
            # Score: prefer body hits (pos > 0.08 * n) where EV/EBITDA or Enterprise Value or multiples appear nearby
            window = txt[pos : min(n, pos + 10000)]
            has_mult = bool(re.search(r"(?:EV\s*/|Enterprise\s+Value|EBITDA|P/E|Revenue|multiple|selected\s+companies)", window, re.I))
            is_body = pos > min(30000, int(0.08 * n))
            hits.append((0 if (is_body and has_mult) else (1 if has_mult else 2), pos))

    if not hits:
        return None

    hits.sort(key=lambda x: (x[0], x[1]))
    # Take up to 2 non-overlapping windows (in case there are 2 financial advisors or split sections)
    windows = []
    used_spans: list[tuple[int, int]] = []
    for _, pos in hits:
        if any(a <= pos <= b for a, b in used_spans):
            continue
        start = max(0, pos - 600)
        end = min(n, pos + 9500)
        windows.append(txt[start:end].strip())
        used_spans.append((start, end))
        if len(windows) >= 2:
            break
    combined = "\n\n---\n\n".join(windows)
    return combined[:18000]


class RateLimiter:
    def __init__(self, rate_per_sec: float = 6.0):
        self.min_interval = 1.0 / rate_per_sec
        self.lock = threading.Lock()
        self.last = 0.0

    def wait(self) -> None:
        with self.lock:
            now = time.time()
            gap = now - self.last
            if gap < self.min_interval:
                time.sleep(self.min_interval - gap)
            self.last = time.time()


def call_gemma_fo(sess: requests.Session, company_name: str, form: str, filing_date: str, excerpt: str) -> dict[str, Any]:
    user_msg = (
        f"Target company: {company_name}\n"
        f"Filing: {form} ({filing_date})\n\n"
        f"Fairness Opinion Excerpt:\n{excerpt}"
    )
    payload = {
        "model": GEMMA_MODEL,
        "temperature": 0.1,
        "max_tokens": 900,
        "response_format": {"type": "json_object"},
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": FAIRNESS_SYSTEM},
            {"role": "user", "content": user_msg},
        ],
    }
    for attempt in range(3):
        try:
            r = sess.post(GEMMA_URL, json=payload, timeout=180)
            r.raise_for_status()
            msg = r.json()["choices"][0]["message"]
            content = (msg.get("content") or msg.get("reasoning_content") or "").strip()
            content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.I)
            try:
                parsed = json.loads(content)
            except Exception:
                m = re.search(r"\{.*\}", content, re.DOTALL)
                parsed = json.loads(m.group(0)) if m else None
            if isinstance(parsed, dict):
                return {"ok": True, "parsed": parsed}
        except Exception as e:
            if attempt == 2:
                return {"ok": False, "error": str(e)[:200]}
            time.sleep(2.0 * (attempt + 1))
    return {"ok": False, "error": "parse_failed"}


def main() -> None:
    sec_df = pd.read_parquet(BENCH_DIR / "eval_sec_corpus.parquet")
    cands = scan_submissions_for_ma_filings(sec_df)
    if cands.empty:
        print("No M&A candidate filings found!", flush=True)
        return

    ckpt_p = OUT_DIR / "defm14a_extraction_ckpt.jsonl"
    done_ciks: set[str] = set()
    if ckpt_p.exists():
        with open(ckpt_p) as f:
            for line in f:
                if line.strip():
                    done_ciks.add(json.loads(line)["cik"])
        print(f"  [resume] {len(done_ciks)}/{len(cands)} M&A filings already processed", flush=True)

    todo_df = cands[~cands["cik"].isin(done_ciks)].copy()
    split_prio = {"test": 0, "val": 1, "train": 2}
    todo_df["_sp"] = todo_df["split"].map(split_prio).fillna(9)
    todo_df = todo_df.sort_values(["_sp", "filing_date"], ascending=[True, False]).drop(columns=["_sp"])
    todo = todo_df.to_dict(orient="records")
    print(
        f"  Processing {len(todo)} M&A filings (priority: test -> val -> train) "
        f"via SEC EDGAR + local Gemma-4 ({GEMMA_URL})...",
        flush=True,
    )

    limiter = RateLimiter(rate_per_sec=6.0)
    sec_sess = requests.Session()
    sec_sess.headers.update(SEC_HEADERS)
    adapter = HTTPAdapter(pool_connections=8, pool_maxsize=8)
    sec_sess.mount("https://", adapter)

    llm_sess = requests.Session()
    llm_sess.mount("http://", HTTPAdapter(pool_connections=8, pool_maxsize=8))

    def process_one(row: dict[str, Any]) -> dict[str, Any]:
        limiter.wait()
        try:
            r = sec_sess.get(row["sec_url"], timeout=35)
            if r.status_code != 200:
                return {**row, "status": f"http_{r.status_code}", "peers_raw": [], "advisor": None}
            excerpt = extract_fo_excerpt(r.text)
            if not excerpt:
                return {**row, "status": "no_fo_section", "peers_raw": [], "advisor": None}
        except Exception as e:
            return {**row, "status": f"fetch_err:{str(e)[:80]}", "peers_raw": [], "advisor": None}

        res = call_gemma_fo(llm_sess, row["name"], row["form"], row["filing_date"], excerpt)
        if not res["ok"]:
            return {**row, "status": f"llm_err:{res.get('error')}", "peers_raw": [], "advisor": None}
        p = res["parsed"]
        peers = p.get("selected_public_companies") or []
        if not isinstance(peers, list):
            peers = []
        peers = [str(x).strip() for x in peers if str(x).strip()]
        adv = p.get("financial_advisor")
        if isinstance(adv, list):
            adv = "; ".join(str(x).strip() for x in adv if str(x).strip())
        elif adv is not None:
            adv = str(adv).strip()
        return {
            **row,
            "status": "ok" if p.get("has_selected_public_companies") and peers else "no_peers",
            "advisor": adv,
            "peers_raw": peers,
        }

    def export_tables() -> None:
        exact_map, core_map = build_sec_lookup(PROC_DIR / "sec_entities.parquet", BENCH_DIR / "eval_sec_corpus.parquet")
        sec_ciks = set(sec_df["cik"])
        cik_to_split = dict(zip(sec_df["cik"], sec_df["split"]))
        cik_to_sic4 = dict(zip(sec_df["cik"], sec_df["sic4"]))

        records = []
        with open(ckpt_p) as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))

        fo_rows = []
        edge_rows = []
        for rec in records:
            peers = rec.get("peers_raw") or []
            if rec.get("status") != "ok" or len(peers) < 3 or len(peers) > 40:
                continue
            src_cik = rec["cik"]
            src_sic = cik_to_sic4.get(src_cik)
            adv_raw = rec.get("advisor")
            adv_str = "; ".join(str(x) for x in adv_raw) if isinstance(adv_raw, list) else (str(adv_raw) if adv_raw else None)
            seen_tgt = set()
            mapped_cnt = 0
            for pname in peers:
                tgt_cik = match_cik(pname, exact_map, core_map)
                if not tgt_cik or tgt_cik == src_cik or tgt_cik in seen_tgt:
                    continue
                seen_tgt.add(tgt_cik)
                in_both = tgt_cik in sec_ciks
                if in_both:
                    mapped_cnt += 1
                tgt_sic = cik_to_sic4.get(tgt_cik)
                edge_rows.append(
                    {
                        "source_cik": src_cik,
                        "target_cik": tgt_cik,
                        "source_name": rec["name"],
                        "raw_peer_name": pname,
                        "advisor": adv_str,
                        "form": rec["form"],
                        "filing_date": rec["filing_date"],
                        "in_10k_both": in_both,
                        "is_cross_sic4": bool(src_sic and tgt_sic and src_sic != tgt_sic),
                        "source_split": cik_to_split.get(src_cik),
                        "target_split": cik_to_split.get(tgt_cik),
                    }
                )
            fo_rows.append(
                {
                    "cik": src_cik,
                    "name": rec["name"],
                    "form": rec["form"],
                    "filing_date": rec["filing_date"],
                    "advisor": adv_str,
                    "split": cik_to_split.get(src_cik),
                    "n_peers_raw": len(peers),
                    "n_peers_in_10k": mapped_cnt,
                }
            )

        fo_df = pd.DataFrame(fo_rows)
        edge_df = pd.DataFrame(edge_rows)
        fo_df.to_parquet(OUT_DIR / "defm14a_fairness_opinions.parquet", index=False)
        edge_df.to_parquet(OUT_DIR / "defm14a_fairness_opinion_edges.parquet", index=False)

        in_10k = edge_df[edge_df["in_10k_both"]] if len(edge_df) else edge_df
        xsic_pct = 100.0 * in_10k["is_cross_sic4"].mean() if len(in_10k) else 0.0
        print(
            f"  [EXPORT] deals={len(fo_df)} | edges={len(edge_df)} (in_10k={len(in_10k)}, "
            f"targets_in_10k={in_10k['source_cik'].nunique() if len(in_10k) else 0}, "
            f"cross_sic4={xsic_pct:.1f}%) | splits={fo_df['split'].value_counts().to_dict() if len(fo_df) else {}}",
            flush=True,
        )

    t0 = time.time()
    n_ok = 0
    with open(ckpt_p, "a") as fout:
        with cf.ThreadPoolExecutor(max_workers=4) as ex:
            for i, out_rec in enumerate(ex.map(process_one, todo), 1):
                fout.write(json.dumps(out_rec) + "\n")
                if out_rec["status"] == "ok":
                    n_ok += 1
                if i % 20 == 0 or i == len(todo):
                    fout.flush()
                    print(
                        f"  [DEFM14A/14D9] {i}/{len(todo)} done | extracted_with_peers={n_ok} | elapsed={time.time()-t0:.1f}s",
                        flush=True,
                    )
                if i % 100 == 0:
                    export_tables()

    export_tables()
    print("\n=== DEFM14A/SC14D-9 FAIRNESS OPINIONS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
