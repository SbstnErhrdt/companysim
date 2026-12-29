#!/usr/bin/env python3
"""Build a strictly point-in-time Pre-2021 DEF 14A compensation-peer training set (C1).

Steps (all resumable under COMPANYSIM_DATA_ROOT/):
  1. Fetch CD&A peer-group text windows from SEC EDGAR for all 2,911 train CIKs that filed
     a DEF 14A on or before 2020-12-31 (manifest: sec_def14a_pre2021_manifest.parquet).
     Polite SEC rate limit (~6 req/s, User-Agent header).
  2. Extract explicit compensation peer lists with OpenAI gpt-4.1-mini (16 concurrent threads,
     strict JSON, key loaded from repo .env, never logged).
  3. Link extracted peer names to our 5,724 SEC 10-K entities (strictly train -> train) and
     build train_query_groups_pre2021.parquet where Pillar 1 contains 100% pre-2021 DEF 14A
     links (0% post-2020 labels) and SEC negative pools use only pre-2021 peer exclusions.
"""
from __future__ import annotations

import concurrent.futures as cf
import html
import json
import os
import re
import sqlite3
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
T18_ROOT = Path(os.environ.get("COMPANYSIM_DATA_ROOT", "."))
PROC_DIR = T18_ROOT / "data/processed"
BENCH_DIR = T18_ROOT / "data/benchmarks"

MANIFEST_PATH = PROC_DIR / "sec_def14a_pre2021_manifest.parquet"
WIN_DB = PROC_DIR / "sec_def14a_pre2021_windows.sqlite"
EXT_DB = PROC_DIR / "sec_def14a_pre2021_peers.sqlite"
EDGES_OUT = PROC_DIR / "sec_def14a_pre2021_edges.parquet"
TRAIN_OUT = BENCH_DIR / "train_query_groups_pre2021.parquet"
SUMMARY_OUT = PROC_DIR / "sec_def14a_pre2021_summary.json"

SEC_HEADERS = {
    "User-Agent": "CompanySimResearch research@erhardt.net",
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
            c = core_key(em.group(0))
            if len(c) >= 5 and c != focal_core and c in core_set:
                hits.add(c)
        if len(hits) > best_hits:
            best_hits = len(hits)
            best_chunk = chunk
    return len(matches), max(best_hits, 0), best_chunk


def load_openai_key() -> str:
    k = os.environ.get("OPENAI_API_KEY", "").strip()
    if k:
        return k
    env_p = REPO_ROOT / ".env"
    if env_p.exists():
        for ln in env_p.read_text(encoding="utf-8").splitlines():
            if ln.startswith("OPENAI_API_KEY="):
                return ln.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("OPENAI_API_KEY not found in env or .env")


def step1_fetch_windows(sec_df: pd.DataFrame) -> pd.DataFrame:
    man = pd.read_parquet(MANIFEST_PATH)
    # Build lookup of SEC entity names
    ent_df = pd.read_parquet(PROC_DIR / "sec_entities.parquet")
    name_by_cik = dict(zip(sec_df["cik"].astype(str).str.zfill(10), sec_df["name"].astype(str)))
    core_set = {core_key(n) for n in ent_df["name"].dropna().astype(str) if len(core_key(n)) >= 5}
    core_set |= {core_key(n) for n in sec_df["name"].dropna().astype(str) if len(core_key(n)) >= 5}

    conn = sqlite3.connect(WIN_DB)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute(
        """CREATE TABLE IF NOT EXISTS win (
            cik TEXT PRIMARY KEY, name TEXT, def14a_date TEXT, def14a_url TEXT,
            http_status INTEGER, kw_matches INTEGER, sec_entity_hits INTEGER,
            window_text TEXT, error TEXT
        )"""
    )
    conn.commit()
    done = {r[0] for r in conn.execute("SELECT cik FROM win").fetchall()}
    todo = man[~man["cik"].astype(str).isin(done)].reset_index(drop=True)
    print(f"[Step 1 Fetch] total={len(man)} done={len(done)} todo={len(todo)}", flush=True)

    sess = requests.Session()
    sess.headers.update(SEC_HEADERS)
    t0 = time.time()
    min_interval = 0.14  # ~7 req/s polite SEC rate
    last_req = 0.0

    for idx, row in todo.iterrows():
        cik = str(row["cik"]).zfill(10)
        url = str(row["def14a_url"])
        dt = str(row["def14a_date"])
        nm = name_by_cik.get(cik, "")
        fc = core_key(nm)

        wait = min_interval - (time.time() - last_req)
        if wait > 0:
            time.sleep(wait)
        last_req = time.time()

        status, kw, hits, wtxt, err = 0, 0, 0, "", ""
        for attempt in range(3):
            try:
                r = sess.get(url, timeout=25)
                status = r.status_code
                if status == 429 or status >= 500:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                if status == 200:
                    clean = html_to_clean_text(r.text)
                    kw, hits, wtxt = extract_best_peer_window(clean, fc, core_set)
                else:
                    err = f"HTTP {status}"
                break
            except Exception as e:
                err = str(e)[:120]
                time.sleep(1.0 * (attempt + 1))

        conn.execute(
            "INSERT OR REPLACE INTO win VALUES (?,?,?,?,?,?,?,?,?)",
            (cik, nm, dt, url, status, kw, hits, wtxt, err),
        )
        if (idx + 1) % 100 == 0 or (idx + 1) == len(todo):
            conn.commit()
            elapsed = time.time() - t0
            rate = (idx + 1) / max(elapsed, 0.1)
            eta = (len(todo) - idx - 1) / max(rate, 0.01)
            print(f"  [Fetch] {idx+1}/{len(todo)} ({rate:.1f}/s, ETA {eta/60:.1f}m)", flush=True)

    df = pd.read_sql_query("SELECT * FROM win", conn)
    conn.close()
    print(f"[Step 1 Done] fetched={len(df)} | with_window={(df['window_text'].str.len()>=200).sum()} | hits>=3={(df['sec_entity_hits']>=3).sum()}", flush=True)
    return df


def call_openai_extract(api_key: str, model: str, company_name: str, filing_date: str, window_text: str) -> tuple[bool, dict, str]:
    user_msg = (
        f"Focal company: {company_name}\n"
        f"DEF 14A filing date: {filing_date}\n\n"
        f"Excerpt:\n{window_text[:9500]}"
    )
    body = json.dumps({
        "model": model,
        "temperature": 0.0,
        "max_tokens": 900,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": DEF14A_SYSTEM},
            {"role": "user", "content": user_msg},
        ],
    }).encode("utf-8")
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                content = data["choices"][0]["message"]["content"]
                parsed = json.loads(content)
                if isinstance(parsed, dict):
                    return True, parsed, ""
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503):
                time.sleep(1.5 * (attempt + 1))
                continue
            return False, {}, f"HTTP {e.code}"
        except Exception as e:
            time.sleep(1.0 * (attempt + 1))
            last = str(e)[:120]
    return False, {}, "failed_retries"


def step2_extract_peers(win_df: pd.DataFrame) -> pd.DataFrame:
    api_key = load_openai_key()
    model = "gpt-4.1-mini"
    # Filter to rows with actual peer window (kw_matches >= 1 and window >= 200 chars)
    cand = win_df[(win_df["kw_matches"] >= 1) & (win_df["window_text"].str.len() >= 200)].reset_index(drop=True)

    conn = sqlite3.connect(EXT_DB)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute(
        """CREATE TABLE IF NOT EXISTS peers (
            cik TEXT PRIMARY KEY, name TEXT, def14a_date TEXT, ok INTEGER,
            has_peer_group INTEGER, fiscal_year TEXT, n_peers INTEGER,
            peers_json TEXT, error TEXT
        )"""
    )
    conn.commit()
    done = {r[0] for r in conn.execute("SELECT cik FROM peers").fetchall()}
    todo = cand[~cand["cik"].astype(str).isin(done)].reset_index(drop=True)
    print(f"[Step 2 Extract] candidates={len(cand)} done={len(done)} todo={len(todo)} via {model}", flush=True)

    t0 = time.time()
    def _work(rec):
        cik, nm, dt, wt = rec
        ok, parsed, err = call_openai_extract(api_key, model, nm, dt, wt)
        has_pg = 1 if (ok and parsed.get("has_peer_group")) else 0
        fy = str(parsed.get("fiscal_year") or "") if ok else ""
        plist = parsed.get("peers") if (ok and isinstance(parsed.get("peers"), list)) else []
        plist = [str(x).strip() for x in plist if isinstance(x, str) and len(str(x).strip()) >= 2]
        return (cik, nm, dt, 1 if ok else 0, has_pg, fy, len(plist), json.dumps(plist), err)

    recs = [(str(r["cik"]), str(r["name"]), str(r["def14a_date"]), str(r["window_text"])) for _, r in todo.iterrows()]
    done_cnt = 0
    with cf.ThreadPoolExecutor(max_workers=16) as ex:
        for res in ex.map(_work, recs):
            conn.execute("INSERT OR REPLACE INTO peers VALUES (?,?,?,?,?,?,?,?,?)", res)
            done_cnt += 1
            if done_cnt % 100 == 0 or done_cnt == len(recs):
                conn.commit()
                elapsed = time.time() - t0
                rate = done_cnt / max(elapsed, 0.1)
                print(f"  [Extract] {done_cnt}/{len(recs)} ({rate:.1f}/s)", flush=True)

    df = pd.read_sql_query("SELECT * FROM peers", conn)
    conn.close()
    print(f"[Step 2 Done] total={len(df)} | has_peer_group={(df['has_peer_group']==1).sum()} | 3<=n<=40={((df['has_peer_group']==1)&(df['n_peers']>=3)&(df['n_peers']<=40)).sum()}", flush=True)
    return df


def step3_build_pre2021_parquet(sec_df: pd.DataFrame, peers_df: pd.DataFrame) -> None:
    # Build CIK resolver matching 08_gemma_sec_pipeline.py
    sec_df = sec_df.copy()
    sec_df["cik"] = sec_df["cik"].astype(str).str.zfill(10)
    sec_by_cik = {r["cik"]: i for i, r in sec_df.iterrows()}
    sec_split = dict(zip(sec_df["cik"], sec_df["split"]))
    sec_gid = dict(zip(sec_df["cik"], sec_df["corporate_group_id"]))

    exact_map: dict[str, str] = {}
    core_map: dict[str, list[str]] = {}
    for _, r in sec_df.iterrows():
        c = r["cik"]
        n = str(r["name"])
        exact_map[norm_name(n)] = c
        ck = core_key(n)
        if len(ck) >= 3:
            core_map.setdefault(ck, []).append(c)

    # Also add aliases from sec_entities.parquet if mapped to a corpus CIK
    ent_df = pd.read_parquet(PROC_DIR / "sec_entities.parquet")
    for _, r in ent_df.iterrows():
        c = str(r["cik"]).zfill(10)
        if c not in sec_by_cik:
            continue
        n = str(r["name"])
        exact_map.setdefault(norm_name(n), c)
        ck = core_key(n)
        if len(ck) >= 3 and c not in core_map.get(ck, []):
            core_map.setdefault(ck, []).append(c)

    def resolve_cik(raw_name: str) -> str | None:
        nn = norm_name(raw_name)
        if nn in exact_map:
            return exact_map[nn]
        ck = core_key(raw_name)
        cands = core_map.get(ck, [])
        if len(cands) == 1:
            return cands[0]
        return None

    # Link pre-2021 peer edges (strictly 3 <= n_peers <= 40, filing_date <= 2020-12-31)
    edge_rows = []
    valid = peers_df[(peers_df["ok"] == 1) & (peers_df["has_peer_group"] == 1) & (peers_df["n_peers"] >= 3) & (peers_df["n_peers"] <= 40)]
    for _, r in valid.iterrows():
        scik = str(r["cik"]).zfill(10)
        if sec_split.get(scik) != "train":
            continue
        s_gid = sec_gid[scik]
        dt = str(r["def14a_date"])
        assert dt <= "2020-12-31", f"Temporal violation: {dt}"
        seen_t = set()
        for raw_p in json.loads(r["peers_json"]):
            tcik = resolve_cik(raw_p)
            if tcik is None or tcik == scik or tcik in seen_t:
                continue
            if sec_split.get(tcik) != "train":
                continue
            if sec_gid.get(tcik) == s_gid:
                continue
            seen_t.add(tcik)
            edge_rows.append({
                "source_cik": scik,
                "target_cik": tcik,
                "raw_peer_name": raw_p,
                "def14a_date": dt,
                "source_split": "train",
                "target_split": "train",
            })

    edges_df = pd.DataFrame(edge_rows)
    edges_df.to_parquet(EDGES_OUT, index=False)
    print(f"[Step 3 Edges] strict pre-2021 train->train edges={len(edges_df):,} across {edges_df['source_cik'].nunique():,} focal firms", flush=True)
    print("  Pre-2021 filing years:", edges_df["def14a_date"].str[:4].value_counts().sort_index().to_dict(), flush=True)

    # Load base train_query_groups and reuse P2, P3, P4, P5, P6 (filtering out any pre-2021 peers from P5 negatives? Even better: re-mine SEC hard negatives using ONLY pre-2021 peers as exclusions!)
    base_tr = pd.read_parquet(BENCH_DIR / "train_query_groups.parquet")

    # Build pre-2021 peer exclusion dict
    pre_excl: dict[str, set[str]] = {}
    for s, t in zip(edges_df["source_cik"], edges_df["target_cik"]):
        pre_excl.setdefault(s, set()).add(t)
        pre_excl.setdefault(t, set()).add(s)

    # Mine SEC hard negatives using ONLY pre-2021 peer exclusions + cached Qwen3-8B base embeddings
    qwen_cache = T18_ROOT / "artifacts/public_firm_cache/A0_qwen3_8b.npz"
    if qwen_cache.exists():
        emb = np.load(qwen_cache)["sec_raw_d"][:, :1024].astype(np.float32)
        emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
        train_idx = np.flatnonzero((sec_df["split"] == "train").to_numpy())
        ciks = sec_df["cik"].tolist()
        gids = sec_df["corporate_group_id"].astype(str).tolist()
        sic4s = sec_df["sic4"].astype(str).tolist()
        sic2s = sec_df["sic2"].astype(str).tolist()
        sims = emb[train_idx] @ emb[train_idx].T
        hard_map: dict[str, list[int]] = {}
        for local_i, qi in enumerate(train_idx):
            qc, qg, qs4 = ciks[qi], gids[qi], sic4s[qi]
            excl = pre_excl.get(qc, set())
            order = np.argsort(-sims[local_i])[:120]
            pool = []
            for local_j in order:
                qj = int(train_idx[local_j])
                if qj == qi or gids[qj] == qg or sic4s[qj] == qs4 or ciks[qj] in excl:
                    continue
                pool.append(qj)
                if len(pool) >= 40:
                    break
            hard_map[qc] = pool
    else:
        raise FileNotFoundError(f"Expected Qwen3 base cache at {qwen_cache}")

    rng = np.random.default_rng(42)
    def pick_sec_text(row_i: int, mode: str) -> str:
        raw_t = str(sec_df.at[row_i, "raw_text"])
        gem_t = str(sec_df.at[row_i, "gemma_text"])
        return gem_t if (mode == "gemma" and len(gem_t) >= 80) else raw_t

    def make_row(q_id, q_gid, q_ind, q_txt, p_id, p_gid, p_ind, p_txt, neg_tuple, pillar, weight):
        nid, ngid, nind, ntxt = neg_tuple
        return {
            "query_id": q_id, "query_group_id": q_gid, "query_industry": q_ind, "query_text": q_txt,
            "pos_id": p_id, "pos_group_id": p_gid, "pos_industry": p_ind, "pos_text": p_txt,
            "neg_ids_json": json.dumps([nid]), "neg_group_ids_json": json.dumps([ngid]),
            "neg_industries_json": json.dumps([nind]), "neg_texts_json": json.dumps([ntxt]),
            "pillar": pillar, "weight": float(weight),
            "has_teacher_margin": False, "teacher_pos_score": np.nan, "teacher_neg_scores_json": "[]",
        }

    p1_rows = []
    cross_sic = 0
    for _, er in edges_df.iterrows():
        sc, tc = er["source_cik"], er["target_cik"]
        si, ti = sec_by_cik[sc], sec_by_cik[tc]
        if str(sec_df.at[si, "sic4"]) != str(sec_df.at[ti, "sic4"]):
            cross_sic += 1
        u = float(rng.random())
        q_mode = "gemma" if (u < 0.35 or u >= 0.85) else "raw"
        p_mode = "gemma" if (u < 0.35 or (0.70 <= u < 0.85)) else "raw"
        negs = hard_map.get(sc, [])
        if not negs:
            continue
        ni = int(negs[int(rng.integers(0, len(negs)))])
        p1_rows.append(
            make_row(
                f"SEC:{sc}", str(sec_df.at[si, "corporate_group_id"]), f"SIC:{sec_df.at[si, 'sic4']}", pick_sec_text(si, q_mode),
                f"SEC:{tc}", str(sec_df.at[ti, "corporate_group_id"]), f"SIC:{sec_df.at[ti, 'sic4']}", pick_sec_text(ti, p_mode),
                (f"SEC:{sec_df.at[ni, 'cik']}", str(sec_df.at[ni, "corporate_group_id"]), f"SIC:{sec_df.at[ni, 'sic4']}", pick_sec_text(ni, p_mode)),
                "def14a_board_peer", 2.0,
            )
        )

    # Also rebuild P2 and P5 negatives using strictly pre-2021 peer exclusions (zero post-2020 leak even in negative exclusions!)
    other_tr = base_tr[base_tr["pillar"] != "def14a_board_peer"].copy()
    for pil in ["multiview_10k_gemma", "sec_sic4"]:
        mask = other_tr["pillar"] == pil
        idxs = other_tr.index[mask].to_numpy()
        for i in idxs:
            qid = str(other_tr.at[i, "query_id"])
            sc = qid.split(":")[1]
            negs = hard_map.get(sc, [])
            if not negs:
                continue
            ni = int(negs[int(rng.integers(0, len(negs)))])
            # Match format of pos_text length (gemma ~960 chars vs raw ~5000 chars)
            mode = "gemma" if len(str(other_tr.at[i, "pos_text"])) < 1600 else "raw"
            other_tr.at[i, "neg_ids_json"] = json.dumps([f"SEC:{sec_df.at[ni, 'cik']}"])
            other_tr.at[i, "neg_group_ids_json"] = json.dumps([str(sec_df.at[ni, "corporate_group_id"])])
            other_tr.at[i, "neg_industries_json"] = json.dumps([f"SIC:{sec_df.at[ni, 'sic4']}"])
            other_tr.at[i, "neg_texts_json"] = json.dumps([pick_sec_text(ni, mode)])

    p1_df = pd.DataFrame(p1_rows)
    full_pre = pd.concat([p1_df, other_tr], ignore_index=True)
    full_pre.to_parquet(TRAIN_OUT, index=False)

    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_train_ciks_with_pre2021_def14a": int(len(pd.read_parquet(MANIFEST_PATH))),
        "valid_peer_groups_extracted": int(len(valid)),
        "strict_pre2021_train_train_edges": int(len(edges_df)),
        "strict_pre2021_focal_train_firms": int(edges_df["source_cik"].nunique()),
        "strict_pre2021_cross_sic_pct": round(cross_sic / max(len(edges_df), 1) * 100, 2),
        "filing_years": {str(k): int(v) for k, v in edges_df["def14a_date"].str[:4].value_counts().sort_index().items()},
        "max_def14a_filing_date": str(edges_df["def14a_date"].max()),
        "total_train_groups_pre2021": int(len(full_pre)),
        "pillar_counts": {str(k): int(v) for k, v in full_pre["pillar"].value_counts().items()},
    }
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2))
    print(f"\n=== PRE-2021 TRAINING SET READY: {TRAIN_OUT} ===")
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    sec_df = pd.read_parquet(BENCH_DIR / "eval_sec_corpus.parquet")
    win_df = step1_fetch_windows(sec_df)
    peers_df = step2_extract_peers(win_df)
    step3_build_pre2021_parquet(sec_df, peers_df)


if __name__ == "__main__":
    main()
