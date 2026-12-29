#!/usr/bin/env python3
"""Politely fetch public SEC DEF 14A proxy filings and extract high-signal CD&A peer-group windows.

Source: 100% US Government Public Domain (SEC EDGAR).
Rate limit: <= 5 requests/sec (polite SEC Fair Access compliance, single session + exponential backoff).
Storage: Resumable SQLite WAL (data/processed/sec_def14a_windows.sqlite) + Parquet export
         (data/processed/sec_def14a_windows.parquet) on ./.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import re
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = REPO_ROOT / "data" / "processed"
PILOT_HTML_DIR = REPO_ROOT / "data" / "raw" / "sec_def14a_pilot"
SQLITE_PATH = PROC_DIR / "sec_def14a_windows.sqlite"
PARQUET_PATH = PROC_DIR / "sec_def14a_windows.parquet"

SEC_HEADERS = {
    "User-Agent": "CompanySimResearch your-email@example.com",
    "Accept-Encoding": "gzip, deflate",
}

_WS_RE = re.compile(r"\s+")
_TAG_RE = re.compile(r"<[^>]+>")
_SCRIPT_STYLE_RE = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_SUFFIX_RE = re.compile(
    r"\b(inc|incorporated|corp|corporation|co|company|ltd|limited|llc|lp|plc|nv|sa|ag|gmbh|se|holdings|holding|group|international|intl|technologies|technology|systems|solutions|services|enterprises|the)\b",
    re.IGNORECASE,
)
_NONALNUM_RE = re.compile(r"[^a-z0-9]+")
_CAP_ENT_RE = re.compile(r"\b[A-Z][A-Za-z0-9&\.\-\']+(?:\s+[A-Z][A-Za-z0-9&\.\-\']+){0,4}")
_PEER_KW_RE = re.compile(
    r"\b(peer\s+group|peer\s+companies|comparator\s+group|benchmarking\s+group|compensation\s+peers?|selected\s+peers?)\b",
    re.IGNORECASE,
)


def clean_core(name: str) -> str:
    s = _NONALNUM_RE.sub(" ", name.lower().replace("&", " and "))
    s = _SUFFIX_RE.sub(" ", s)
    return _WS_RE.sub(" ", s).strip()


def html_to_clean_text(raw_html: str) -> str:
    s = _SCRIPT_STYLE_RE.sub(" ", raw_html)
    s = re.sub(r"</?(tr|p|div|li|br|h[1-6])[^>]*>", "\n", s, flags=re.IGNORECASE)
    s = re.sub(r"</?(td|th)[^>]*>", " | ", s, flags=re.IGNORECASE)
    s = _TAG_RE.sub(" ", s)
    s = html.unescape(s)
    lines = [_WS_RE.sub(" ", ln).strip() for ln in s.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def extract_best_peer_window(
    clean_text: str, focal_core: str, core_set: set[str], window_before: int = 1000, window_after: int = 9000
) -> tuple[int, int, str]:
    """Score sliding windows around peer-group keywords by unique listed SEC entity hits."""
    matches = list(_PEER_KW_RE.finditer(clean_text))
    if not matches:
        return 0, 0, ""

    best_hits = -1
    best_chunk = ""
    last_pos = -10_000
    for m in matches:
        if m.start() - last_pos < 1500:
            continue
        last_pos = m.start()
        start = max(0, m.start() - window_before)
        end = min(len(clean_text), m.start() + window_after)
        chunk = clean_text[start:end]
        hits = set()
        for em in _CAP_ENT_RE.finditer(chunk):
            c = clean_core(em.group(0))
            if len(c) >= 5 and c != focal_core and c in core_set:
                hits.add(c)
        if len(hits) > best_hits:
            best_hits = len(hits)
            best_chunk = chunk
    return len(matches), max(best_hits, 0), best_chunk


def init_db(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS def14a_windows (
            cik TEXT PRIMARY KEY,
            name TEXT,
            tickers TEXT,
            exchanges TEXT,
            sic TEXT,
            sic_description TEXT,
            in_2020_10k INTEGER,
            def14a_date TEXT,
            def14a_url TEXT,
            http_status INTEGER,
            html_bytes INTEGER,
            html_sha256 TEXT,
            text_chars INTEGER,
            kw_matches INTEGER,
            sec_entity_hits INTEGER,
            window_text TEXT,
            fetched_at_utc TEXT,
            error TEXT
        )
        """
    )
    conn.commit()


def export_parquet(conn: sqlite3.Connection) -> int:
    df = pd.read_sql_query("SELECT * FROM def14a_windows", conn)
    tmp = PARQUET_PATH.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(PARQUET_PATH)
    return len(df)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="Optional cap for testing (0 = all)")
    parser.add_argument("--min-interval", type=float, default=0.18, help="Min seconds between SEC HTTP calls (~5.5 req/s)")
    args = parser.parse_args()

    sec_ent = pd.read_parquet(PROC_DIR / "sec_entities.parquet")
    sec_10k = pd.read_parquet(PROC_DIR / "sec_edgar_2020_10k.parquet", columns=["cik"])
    ciks_2020 = set(sec_10k["cik"].astype(str))

    listed_names = sec_ent[sec_ent["tickers"].notna()]["name"].dropna().tolist()
    core_set = {clean_core(n) for n in listed_names if len(clean_core(n)) >= 5}
    print(f"Loaded SEC entity lookup: {len(core_set):,} distinctive listed core names", flush=True)

    # Target all firms with BOTH an annual 10-K/20-F AND a DEF 14A (7,170 firms)
    targets = sec_ent[sec_ent["latest_annual_path"].notna() & sec_ent["latest_def14a_path"].notna()].copy()
    targets["in_2020_10k"] = targets["cik"].isin(ciks_2020).astype(int)
    targets["is_major_exch"] = targets["exchanges"].fillna("").str.contains("NYSE|Nasdaq", case=False).astype(int)
    # Prioritize firms already in our 2020 10-K corpus & major exchanges first!
    targets = targets.sort_values(by=["in_2020_10k", "is_major_exch", "latest_def14a_date"], ascending=[False, False, False]).reset_index(drop=True)
    if args.limit > 0:
        targets = targets.head(args.limit)

    conn = sqlite3.connect(SQLITE_PATH, timeout=60)
    init_db(conn)
    done_ciks = {row[0] for row in conn.execute("SELECT cik FROM def14a_windows WHERE http_status = 200 OR http_status = 404")}
    todo = targets[~targets["cik"].isin(done_ciks)].reset_index(drop=True)
    print(f"Total targets={len(targets):,}, already done={len(done_ciks):,}, remaining={len(todo):,}", flush=True)

    session = requests.Session()
    session.headers.update(SEC_HEADERS)

    t0 = time.time()
    last_req_ts = 0.0
    fetched = 0
    with_hits_ge2 = 0

    for idx, r in todo.iterrows():
        cik = str(r["cik"])
        cik_nolead = str(int(cik))
        rel_path = str(r["latest_def14a_path"])
        url = f"https://www.sec.gov/Archives/edgar/data/{cik_nolead}/{rel_path}"

        raw_html = None
        status = 0
        err = None

        pilot_cache = PILOT_HTML_DIR / f"{cik}_def14a.html"
        if pilot_cache.exists() and pilot_cache.stat().st_size > 1000:
            raw_html = pilot_cache.read_text(encoding="utf-8", errors="ignore")
            status = 200
        else:
            for attempt in range(3):
                wait = args.min_interval - (time.time() - last_req_ts)
                if wait > 0:
                    time.sleep(wait)
                last_req_ts = time.time()
                try:
                    resp = session.get(url, timeout=30)
                    status = resp.status_code
                    if status == 200:
                        raw_html = resp.text
                        break
                    elif status in (429, 500, 502, 503, 504):
                        time.sleep(2.0 * (attempt + 1))
                    else:
                        err = f"HTTP {status}"
                        break
                except Exception as e:
                    err = str(e)[:200]
                    time.sleep(2.0 * (attempt + 1))

        if raw_html:
            raw_bytes = raw_html.encode("utf-8", errors="ignore")
            sha = hashlib.sha256(raw_bytes).hexdigest()
            clean = html_to_clean_text(raw_html)
            kw_m, ent_hits, win = extract_best_peer_window(clean, clean_core(str(r["name"] or "")), core_set)
            if ent_hits >= 2:
                with_hits_ge2 += 1
        else:
            raw_bytes = b""
            sha = None
            clean = ""
            kw_m, ent_hits, win = 0, 0, ""

        conn.execute(
            """
            INSERT OR REPLACE INTO def14a_windows (
                cik, name, tickers, exchanges, sic, sic_description, in_2020_10k,
                def14a_date, def14a_url, http_status, html_bytes, html_sha256,
                text_chars, kw_matches, sec_entity_hits, window_text, fetched_at_utc, error
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                cik, str(r["name"] or ""), r["tickers"], r["exchanges"], r["sic"], r["sic_description"],
                int(r["in_2020_10k"]), r["latest_def14a_date"], url, status, len(raw_bytes), sha,
                len(clean), kw_m, ent_hits, win, datetime.now(timezone.utc).isoformat(), err,
            ),
        )
        fetched += 1

        if fetched % 50 == 0:
            conn.commit()
        if fetched % 250 == 0:
            n_exp = export_parquet(conn)
            dt = time.time() - t0
            rate = fetched / max(dt, 0.1)
            eta_m = (len(todo) - fetched) / max(rate, 0.01) / 60.0
            print(
                f"  [{fetched:5d}/{len(todo):5d}] rate={rate:.2f}/s | ETA={eta_m:.1f}m | "
                f"hits>=2: {with_hits_ge2}/{fetched} ({100*with_hits_ge2/fetched:.1f}%) | exported={n_exp:,}",
                flush=True,
            )

    conn.commit()
    n_final = export_parquet(conn)
    tot_ge2 = conn.execute("SELECT count(*) FROM def14a_windows WHERE sec_entity_hits >= 2").fetchone()[0]
    conn.close()
    print(f"\n=== DONE DEF 14A FETCH: {n_final:,} total rows, {tot_ge2:,} with sec_entity_hits >= 2, saved to {PARQUET_PATH} ===", flush=True)


if __name__ == "__main__":
    main()
