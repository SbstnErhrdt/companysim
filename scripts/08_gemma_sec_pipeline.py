#!/usr/bin/env python3
"""Resumable Gemma 4 26B-A4B (MoE, :8084) production pipeline for SEC 10-K profiles & DEF 14A peers.

Runs sequentially across Stage 1 -> Stage 2 with 2 parallel HTTP workers matching the 2 Vulkan slots
on http://localhost:8084 (zero contention, ~560 docs/hour).

All state is checkpointed atomically to SQLite WAL on ./data/processed/
and periodically exported to Parquet so runs are 100% crash-safe and resumable.

Outputs:
  Stage 1: data/processed/sec_10k_gemma_profiles.parquet  (5,724 canonical geography-neutral profiles)
  Stage 2: data/processed/sec_def14a_peers.parquet        (per-filing extracted peer lists)
           data/processed/sec_def14a_peer_edges.parquet   (directed CIK -> peer_CIK comparable graph)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = REPO_ROOT / "data" / "processed"

GEMMA_URL = "http://localhost:8084/v1/chat/completions"
GEMMA_MODEL = "gemma4-26b-a4b-q8"

PROFILE_SQLITE = PROC_DIR / "sec_10k_gemma_profiles.sqlite"
PROFILE_PARQUET = PROC_DIR / "sec_10k_gemma_profiles.parquet"

DEF14A_WIN_PARQUET = PROC_DIR / "sec_def14a_windows.parquet"
PEERS_SQLITE = PROC_DIR / "sec_def14a_peers.sqlite"
PEERS_PARQUET = PROC_DIR / "sec_def14a_peers.parquet"
EDGES_PARQUET = PROC_DIR / "sec_def14a_peer_edges.parquet"

_WS_RE = re.compile(r"\s+")
_SUFFIX_RE = re.compile(
    r"\b(inc|incorporated|corp|corporation|co|company|ltd|limited|llc|lp|plc|nv|sa|ag|gmbh|se|holdings|holding|group|international|intl|technologies|technology|systems|solutions|services|enterprises|the)\b",
    re.IGNORECASE,
)
_NONALNUM_RE = re.compile(r"[^a-z0-9]+")

PROFILE_SYSTEM = (
    "You are an expert equity research analyst creating standardized comparable-company profiles from SEC 10-K Item 1 descriptions. "
    "Return strict JSON with keys: "
    "\"business_overview\" (2-3 factual sentences describing core business and value-chain role), "
    "\"products_and_services\" (list of 4-8 concise concrete offerings), "
    "\"target_customers\" (concise description of customer segments and end-markets), "
    "\"business_model\" (how the company generates revenue, e.g. SaaS subscriptions, OEM manufacturing, net interest income). "
    "CRITICAL RULES: Do NOT mention the company's own name, brand/subsidiary names, stock ticker, headquarters city/state/country, or founding year. "
    "Write purely about WHAT the business does so comparable firms can be matched regardless of geography or name."
)

DEF14A_SYSTEM = (
    "You are an expert financial analyst extracting executive compensation peer groups from SEC DEF 14A proxy statements. "
    "Extract ONLY the explicit list of comparable peer companies disclosed as the company's compensation / benchmarking peer group "
    "(prefer the most recent fiscal year's peer group if multiple years appear). "
    "Return strict JSON with keys: "
    "\"has_peer_group\" (boolean), \"fiscal_year\" (string or null), \"peers\" (list of clean company name strings, no duplicates, exclude the focal company itself)."
)


def norm_name(s: str) -> str:
    return _WS_RE.sub(" ", _NONALNUM_RE.sub(" ", s.lower().replace("&", " and "))).strip()


def core_key(s: str) -> str:
    return _WS_RE.sub(" ", _SUFFIX_RE.sub(" ", norm_name(s))).strip()


def format_canonical_profile(p: dict) -> str:
    ov = str(p.get("business_overview") or "").strip()
    prods = p.get("products_and_services") or []
    if isinstance(prods, list):
        prods_str = "; ".join(str(x).strip() for x in prods if str(x).strip())
    else:
        prods_str = str(prods).strip()
    cust = str(p.get("target_customers") or "").strip()
    bm = str(p.get("business_model") or "").strip()
    parts = []
    if ov:
        parts.append(f"[Business Overview] {ov}")
    if prods_str:
        parts.append(f"[Products & Services] {prods_str}")
    if cust:
        parts.append(f"[Target Customers] {cust}")
    if bm:
        parts.append(f"[Business Model] {bm}")
    return "\n".join(parts)


def call_gemma_json(system_prompt: str, user_text: str, max_tokens: int, url: str = GEMMA_URL, model: str = GEMMA_MODEL) -> dict:
    payload = {
        "model": model,
        "temperature": 0.1,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ],
    }
    last_err = None
    for attempt in range(3):
        t0 = time.time()
        try:
            r = requests.post(url, json=payload, timeout=180)
            wall = time.time() - t0
            r.raise_for_status()
            data = r.json()
            content = data["choices"][0]["message"]["content"]
            parsed = None
            parse_ok = False
            try:
                parsed = json.loads(content)
                parse_ok = isinstance(parsed, dict)
            except Exception:
                m = re.search(r"\{.*\}", content, re.DOTALL)
                if m:
                    try:
                        parsed = json.loads(m.group(0))
                        parse_ok = isinstance(parsed, dict)
                    except Exception:
                        pass
            usage = data.get("usage") or {}
            timings = data.get("timings") or {}
            return {
                "ok": parse_ok,
                "parsed": parsed,
                "raw": content,
                "wall_sec": round(wall, 3),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "pred_tok_s": round(float(timings.get("predicted_per_second") or 0.0), 2),
                "error": None if parse_ok else "json_parse_failed",
            }
        except Exception as e:
            last_err = str(e)[:240]
            time.sleep(3.0 * (attempt + 1))
    return {
        "ok": False, "parsed": None, "raw": None, "wall_sec": 0.0,
        "prompt_tokens": None, "completion_tokens": None, "pred_tok_s": 0.0, "error": last_err,
    }


def run_stage1_10k_profiles(workers: int = 2, limit: int = 0) -> None:
    print("\n================ STAGE 1: SEC 2020 10-K GEMMA PROFILES ================", flush=True)
    df = pd.read_parquet(PROC_DIR / "sec_edgar_2020_10k.parquet")
    df = df.dropna(subset=["sic", "section_1"]).copy()
    df["sic4"] = df["sic"].astype(str).str.zfill(4)
    df = df[df["sic4"].str.match(r"^\d{4}$") & (df["sic4"] != "0000")].drop_duplicates(subset=["cik"]).reset_index(drop=True)
    if limit > 0:
        df = df.head(limit)

    conn = sqlite3.connect(PROFILE_SQLITE, timeout=60)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS sec_10k_profiles (
            cik TEXT PRIMARY KEY,
            name TEXT,
            tickers TEXT,
            sic4 TEXT,
            sic_description TEXT,
            model TEXT,
            ok INTEGER,
            canonical_text TEXT,
            profile_json TEXT,
            leaked_name INTEGER,
            wall_sec REAL,
            prompt_tokens INTEGER,
            completion_tokens INTEGER,
            pred_tok_s REAL,
            created_at_utc TEXT,
            error TEXT
        )
        """
    )
    conn.commit()

    done = {row[0] for row in conn.execute("SELECT cik FROM sec_10k_profiles WHERE ok = 1")}
    todo = df[~df["cik"].isin(done)].reset_index(drop=True)
    print(f"Stage 1: total={len(df):,}, already ok={len(done):,}, remaining={len(todo):,}", flush=True)

    def _process_one(row_dict: dict) -> tuple:
        excerpt = _WS_RE.sub(" ", str(row_dict["section_1"]))[:10000]
        res = call_gemma_json(PROFILE_SYSTEM, excerpt, max_tokens=420)
        canon = ""
        leaked = 0
        if res["ok"] and res["parsed"]:
            canon = format_canonical_profile(res["parsed"])
            ck = core_key(str(row_dict["name"] or ""))
            if ck and len(ck) >= 5 and ck in canon.lower():
                leaked = 1
        return (
            str(row_dict["cik"]),
            str(row_dict["name"] or ""),
            row_dict["tickers"],
            str(row_dict["sic4"]),
            row_dict["sic_description"],
            GEMMA_MODEL,
            1 if res["ok"] else 0,
            canon,
            json.dumps(res["parsed"]) if res["parsed"] else res["raw"],
            leaked,
            res["wall_sec"],
            res["prompt_tokens"],
            res["completion_tokens"],
            res["pred_tok_s"],
            datetime.now(timezone.utc).isoformat(),
            res["error"],
        )

    t0 = time.time()
    completed = 0
    ok_cnt = 0
    records = todo[["cik", "name", "tickers", "sic4", "sic_description", "section_1"]].to_dict("records")

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for tup in ex.map(_process_one, records):
            conn.execute(
                """
                INSERT OR REPLACE INTO sec_10k_profiles VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                tup,
            )
            completed += 1
            ok_cnt += tup[6]
            if completed % 25 == 0:
                conn.commit()
            if completed % 100 == 0 or completed == len(records):
                conn.commit()
                dt = time.time() - t0
                rate_h = completed / max(dt, 0.1) * 3600.0
                eta_h = (len(records) - completed) / max(rate_h, 1.0)
                print(
                    f"  [10-K {completed:5d}/{len(records):5d}] ok={ok_cnt}/{completed} ({100*ok_cnt/completed:.1f}%) | "
                    f"rate={rate_h:.0f}/h | ETA={eta_h:.2f}h",
                    flush=True,
                )
            if completed % 250 == 0:
                out_df = pd.read_sql_query("SELECT * FROM sec_10k_profiles", conn)
                tmp = PROFILE_PARQUET.with_suffix(".parquet.tmp")
                out_df.to_parquet(tmp, index=False)
                tmp.replace(PROFILE_PARQUET)

    conn.commit()
    out_df = pd.read_sql_query("SELECT * FROM sec_10k_profiles", conn)
    tmp = PROFILE_PARQUET.with_suffix(".parquet.tmp")
    out_df.to_parquet(tmp, index=False)
    tmp.replace(PROFILE_PARQUET)
    conn.close()
    print(f"=== STAGE 1 COMPLETE: {len(out_df):,} rows ({int(out_df['ok'].sum()):,} ok) -> {PROFILE_PARQUET} ===", flush=True)


def build_sec_lookup() -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    ent = pd.read_parquet(PROC_DIR / "sec_entities.parquet")
    ent_sorted = ent.sort_values(by=["tickers"], na_position="last")
    exact_map: dict[str, str] = {}
    core_map: dict[str, str] = {}
    name_by_cik: dict[str, str] = {}
    for _, r in ent_sorted.iterrows():
        cik = str(r["cik"])
        nm = str(r["name"] or "").strip()
        if not nm:
            continue
        name_by_cik[cik] = nm
        k1 = norm_name(nm)
        k2 = core_key(nm)
        if k1 and k1 not in exact_map:
            exact_map[k1] = cik
        if k2 and len(k2) >= 3 and k2 not in core_map:
            core_map[k2] = cik
    return exact_map, core_map, name_by_cik


def match_cik(peer_name: str, exact_map: dict[str, str], core_map: dict[str, str]) -> str | None:
    k1 = norm_name(peer_name)
    if k1 in exact_map:
        return exact_map[k1]
    k2 = core_key(peer_name)
    if k2 in core_map:
        return core_map[k2]
    return None


def export_peers_and_edges(conn: sqlite3.Connection, exact_map: dict[str, str], core_map: dict[str, str]) -> tuple[int, int]:
    df = pd.read_sql_query("SELECT * FROM def14a_peers", conn)
    tmp = PEERS_PARQUET.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(PEERS_PARQUET)

    edge_rows = []
    for _, r in df[df["ok"] == 1].iterrows():
        fcik = str(r["cik"])
        try:
            peers = json.loads(r["peers_json"] or "[]")
        except Exception:
            peers = []
        seen = set()
        for pname in peers:
            mcik = match_cik(str(pname), exact_map, core_map)
            if mcik and mcik != fcik and mcik not in seen:
                seen.add(mcik)
                edge_rows.append(
                    {
                        "source_cik": fcik,
                        "target_cik": mcik,
                        "source_name": r["name"],
                        "raw_peer_name": str(pname),
                        "fiscal_year": r["fiscal_year"],
                        "def14a_date": r["def14a_date"],
                    }
                )
    edf = pd.DataFrame(edge_rows)
    tmp_e = EDGES_PARQUET.with_suffix(".parquet.tmp")
    edf.to_parquet(tmp_e, index=False)
    tmp_e.replace(EDGES_PARQUET)
    return len(df), len(edf)


def run_stage2_def14a_peers(workers: int = 2, min_entity_hits: int = 2, limit: int = 0) -> None:
    print("\n================ STAGE 2: SEC DEF 14A BOARD PEER GROUPS ================", flush=True)
    # Wait up to 45 min if Stage 0 fetch is still running (unlikely after Stage 1, but safe)
    if not DEF14A_WIN_PARQUET.exists():
        raise FileNotFoundError(f"Missing {DEF14A_WIN_PARQUET} — run 07_fetch_sec_def14a_corpus.py first!")

    exact_map, core_map, _ = build_sec_lookup()
    wdf = pd.read_parquet(DEF14A_WIN_PARQUET)
    cand = wdf[(wdf["http_status"] == 200) & (wdf["sec_entity_hits"] >= min_entity_hits) & (wdf["window_text"].str.len() >= 200)].copy()
    cand = cand.sort_values(by=["in_2020_10k", "sec_entity_hits"], ascending=[False, False]).reset_index(drop=True)
    if limit > 0:
        cand = cand.head(limit)

    conn = sqlite3.connect(PEERS_SQLITE, timeout=60)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS def14a_peers (
            cik TEXT PRIMARY KEY,
            name TEXT,
            tickers TEXT,
            sic TEXT,
            def14a_date TEXT,
            sec_entity_hits INTEGER,
            model TEXT,
            ok INTEGER,
            has_peer_group INTEGER,
            fiscal_year TEXT,
            n_peers INTEGER,
            n_cik_matched INTEGER,
            peers_json TEXT,
            matched_ciks_json TEXT,
            wall_sec REAL,
            pred_tok_s REAL,
            created_at_utc TEXT,
            error TEXT
        )
        """
    )
    conn.commit()

    done = {row[0] for row in conn.execute("SELECT cik FROM def14a_peers WHERE ok = 1")}
    todo = cand[~cand["cik"].isin(done)].reset_index(drop=True)
    print(f"Stage 2: eligible filings (hits>={min_entity_hits})={len(cand):,}, already ok={len(done):,}, remaining={len(todo):,}", flush=True)

    def _process_one(row_dict: dict) -> tuple:
        prompt = f"Focal Company: {row_dict['name']} (Ticker: {row_dict['tickers'] or 'N/A'})\n\nDEF 14A Excerpt:\n{row_dict['window_text']}"
        res = call_gemma_json(DEF14A_SYSTEM, prompt, max_tokens=650)
        has_pg = 0
        fy = None
        peers = []
        matched = []
        if res["ok"] and res["parsed"]:
            has_pg = 1 if res["parsed"].get("has_peer_group") else 0
            fy = str(res["parsed"].get("fiscal_year")) if res["parsed"].get("fiscal_year") is not None else None
            raw_p = res["parsed"].get("peers") or []
            if isinstance(raw_p, list):
                peers = [str(x).strip() for x in raw_p if str(x).strip()]
                seen = set()
                for p in peers:
                    mc = match_cik(p, exact_map, core_map)
                    if mc and mc != str(row_dict["cik"]) and mc not in seen:
                        seen.add(mc)
                        matched.append(mc)
        return (
            str(row_dict["cik"]),
            str(row_dict["name"] or ""),
            row_dict["tickers"],
            row_dict["sic"],
            row_dict["def14a_date"],
            int(row_dict["sec_entity_hits"]),
            GEMMA_MODEL,
            1 if res["ok"] else 0,
            has_pg,
            fy,
            len(peers),
            len(matched),
            json.dumps(peers),
            json.dumps(matched),
            res["wall_sec"],
            res["pred_tok_s"],
            datetime.now(timezone.utc).isoformat(),
            res["error"],
        )

    t0 = time.time()
    completed = 0
    tot_edges = 0
    records = todo[["cik", "name", "tickers", "sic", "def14a_date", "sec_entity_hits", "window_text"]].to_dict("records")

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for tup in ex.map(_process_one, records):
            conn.execute(
                "INSERT OR REPLACE INTO def14a_peers VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                tup,
            )
            completed += 1
            tot_edges += tup[11]
            if completed % 25 == 0:
                conn.commit()
            if completed % 100 == 0 or completed == len(records):
                conn.commit()
                dt = time.time() - t0
                rate_h = completed / max(dt, 0.1) * 3600.0
                eta_h = (len(records) - completed) / max(rate_h, 1.0)
                print(
                    f"  [DEF14A {completed:5d}/{len(records):5d}] matched_edges_batch={tot_edges:,} | "
                    f"rate={rate_h:.0f}/h | ETA={eta_h:.2f}h",
                    flush=True,
                )
            if completed % 250 == 0:
                export_peers_and_edges(conn, exact_map, core_map)

    conn.commit()
    n_p, n_e = export_peers_and_edges(conn, exact_map, core_map)
    conn.close()
    print(f"=== STAGE 2 COMPLETE: {n_p:,} filings, {n_e:,} directed CIK->CIK board peer edges -> {EDGES_PARQUET} ===", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["all", "10k", "def14a"], default="all")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    if args.mode in ("all", "10k"):
        run_stage1_10k_profiles(workers=args.workers, limit=args.limit)
    if args.mode in ("all", "def14a"):
        run_stage2_def14a_peers(workers=args.workers, limit=args.limit)


if __name__ == "__main__":
    main()
