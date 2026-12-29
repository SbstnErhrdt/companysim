#!/usr/bin/env python3
"""C2: Independent Dual-Audit of ALL 120 held-out M&A Fairness-Opinion Test Targets.

Fetches the original SEC EDGAR DEFM14A/SC 14D-9/PREM14A HTML filings for all 120 test targets,
builds broad multi-anchor valuation-section windows (capturing multiple peer subgroups and
multiple financial advisors), and performs an independent second extraction using OpenAI gpt-4.1
with strict separation of Selected Public (Trading) Comparables vs. Precedent Transactions.

Measures:
  - Extraction precision, recall, and F1 of original Gemma-4 labels vs. audited consensus
  - CIK-linking ambiguity & resolution audit
  - Inter-extractor agreement (edge Jaccard, F1, Cohen's kappa over candidate pool)
  - SPAC shell-target mismatch rate
  - Full sensitivity analysis of model rankings (CompanySim-N, CompanySim-Q, ETNIC-3, TNIC-3,
    Base-N, Base-Q, TaxOnly-Q, OpenAI-3-L) before vs. after dual-audit correction and without SPACs.

Saves:
  COMPANYSIM_DATA_ROOT/data/public_benchmarks/defm14a_test120_dual_audit.parquet
  COMPANYSIM_DATA_ROOT/artifacts/benchmarks/public_firms/stage2_c2_ma120_dual_audit.json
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
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
T18 = Path(os.environ.get("COMPANYSIM_DATA_ROOT", "."))
PUB_DIR = T18 / "data/public_benchmarks"
BENCH_DIR = T18 / "data/benchmarks"
PROC_DIR = T18 / "data/processed"
CACHE_DIR = T18 / "artifacts/public_firm_cache"
AUDIT_DB = PUB_DIR / "defm14a_test120_dual_audit.sqlite"
OUT_PQ = PUB_DIR / "defm14a_test120_dual_audit.parquet"
OUT_JSON = T18 / "artifacts/benchmarks/public_firms/stage2_c2_ma120_dual_audit.json"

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

_ANCHOR_RE = re.compile(
    r"(selected\s+(?:public(?:ly)?\s+traded\s+|comparable\s+|peer\s+)?compan(?:y|ies)\s+analysis"
    r"|selected\s+public\s+compan(?:y|ies)"
    r"|comparable\s+(?:public\s+)?compan(?:y|ies)\s+analysis"
    r"|public\s+trading\s+(?:multiples|comparables)"
    r"|trading\s+comparables\s+analysis"
    r"|guideline\s+public\s+compan(?:y|ies)"
    r"|selected\s+peers?\s+analysis"
    r"|financial\s+analyses\s+of\s+the\s+financial\s+advisor)",
    re.IGNORECASE,
)

AUDIT_SYSTEM = """You are a senior M&A financial analyst auditing SEC fairness-opinion disclosures (DEFM14A / SC 14D-9 / PREM14A).
Your task is to extract EVERY publicly traded comparable company ("Selected Public Companies" / "Trading Comparables" / "Guideline Public Companies") used by the target company's financial advisor(s) to value the TARGET company.

CRITICAL AUDIT RULES:
1. Extract ONLY Selected Public / Trading Comparable Companies used to value the target company.
2. DO NOT include companies from "Selected Precedent Transactions" / "Selected M&A Transactions" (acquirers or past M&A targets) UNLESS they are explicitly listed in the Selected Public Companies / Trading Comparables table.
3. DO NOT include the target company itself or the acquirer (unless the advisor explicitly includes the acquirer inside the selected public companies peer table).
4. CAPTURE ALL SUBGROUPS: If the advisor splits comparable companies into multiple tiers or subgroups (e.g. "High-Growth SaaS" and "Productivity Software", or "Large-Cap" and "Mid-Cap", or "Environmental Services" and "IPPs"), extract EVERY company from EVERY subgroup.
5. CAPTURE ALL TARGET ADVISORS: If two financial advisors gave fairness opinions for the target, include peers from both target-side selected public companies tables.
6. Flag `is_spac_despac_mismatch` = true ONLY if the filing is a blank-check SPAC (de-SPAC merger) where the fairness opinion values a private operating merger partner (e.g., Swvl, Joby, etc.) rather than the SPAC shell itself.
7. Flag `contains_precedent_tx_only` = true if the excerpt ONLY has precedent M&A transactions and NO selected public trading comparables table.

Return strict JSON with keys:
- "advisors": list of advisor name strings
- "subgroups": list of objects {"subgroup_name": str, "peers": [clean company names verbatim from filing]}
- "trading_peers_all": flat deduplicated list of ALL verbatim company names across all subgroups
- "is_spac_despac_mismatch": boolean
- "contains_precedent_tx_only": boolean
- "notes": short 1-sentence audit note
"""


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


def extract_multi_windows(clean_text: str, max_total_chars: int = 28000) -> str:
    """Gather up to 3 distinct valuation-section windows (covering multiple subgroups/advisors)."""
    matches = list(_ANCHOR_RE.finditer(clean_text))
    if not matches:
        # Fallback to 'opinion of' or 'fairness'
        fb = list(re.finditer(r"opinion\s+of|comparable\s+compan|peer\s+group", clean_text, re.IGNORECASE))
        matches = fb[:3]
    spans: list[tuple[int, int]] = []
    for m in matches:
        # Skip TOC occurrences in first 12,000 chars if later matches exist
        if m.start() < 12000 and any(x.start() >= 12000 for x in matches):
            continue
        s = max(0, m.start() - 1200)
        e = min(len(clean_text), m.start() + 11000)
        # Merge overlapping spans
        if spans and s <= spans[-1][1] + 500:
            spans[-1] = (spans[-1][0], max(spans[-1][1], e))
        else:
            spans.append((s, e))
        if sum(b - a for a, b in spans) >= max_total_chars:
            break
    if not spans:
        return clean_text[:max_total_chars]
    chunks = [clean_text[a:b] for a, b in spans]
    out = "\n\n[...NEXT VALUATION EXCERPT...]\n\n".join(chunks)
    return out[:max_total_chars]


def load_openai_key() -> str:
    k = os.environ.get("OPENAI_API_KEY", "").strip()
    if k:
        return k
    env_p = REPO_ROOT / ".env"
    if env_p.exists():
        for ln in env_p.read_text(encoding="utf-8").splitlines():
            if ln.startswith("OPENAI_API_KEY="):
                return ln.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("OPENAI_API_KEY not found")


def call_openai_audit(api_key: str, model: str, name: str, form: str, fdate: str, sic4: str, excerpt: str) -> tuple[bool, dict, str]:
    user_msg = (
        f"Target company: {name} (SIC-4: {sic4})\n"
        f"SEC Form: {form} | Filing date: {fdate}\n\n"
        f"Valuation excerpts:\n{excerpt}"
    )
    body = json.dumps({
        "model": model,
        "temperature": 0.0,
        "max_tokens": 1600,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": AUDIT_SYSTEM},
            {"role": "user", "content": user_msg},
        ],
    }).encode("utf-8")
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=body,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                parsed = json.loads(data["choices"][0]["message"]["content"])
                if isinstance(parsed, dict):
                    return True, parsed, ""
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503):
                time.sleep(2.0 * (attempt + 1))
                continue
            return False, {}, f"HTTP {e.code}"
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return False, {}, "failed_retries"


def build_disambiguated_resolver(sec_df: pd.DataFrame, ent_df: pd.DataFrame):
    sec_df = sec_df.copy()
    sec_df["cik10"] = sec_df["cik"].astype(str).str.zfill(10)
    in_sec = set(sec_df["cik10"])
    sic2_by_cik = dict(zip(sec_df["cik10"], sec_df["sic4"].astype(str).str[:2]))
    name_by_cik = dict(zip(sec_df["cik10"], sec_df["name"].astype(str)))

    exact_map: dict[str, str] = {}
    core_map: dict[str, list[str]] = {}
    for _, r in sec_df.iterrows():
        c = r["cik10"]
        n = str(r["name"])
        exact_map[norm_name(n)] = c
        ck = core_key(n)
        if len(ck) >= 3:
            core_map.setdefault(ck, []).append(c)
    for _, r in ent_df.iterrows():
        c = str(r["cik"]).zfill(10)
        if c not in in_sec:
            continue
        n = str(r["name"])
        exact_map.setdefault(norm_name(n), c)
        ck = core_key(n)
        if len(ck) >= 3 and c not in core_map.get(ck, []):
            core_map.setdefault(ck, []).append(c)

    # Known manual disambiguations discovered in forensic spot-checks (e.g. Comerica)
    manual_fixes = {
        "citizens bank": "0000759944",          # Citizens Financial Group (CFG), NOT Citizens Community Bancorp
        "citizens financial": "0000759944",
        "citizens financial group": "0000759944",
    }

    def resolve(raw_name: str, target_sic2: str) -> tuple[str | None, str]:
        nn = norm_name(raw_name)
        if nn in manual_fixes and manual_fixes[nn] in in_sec:
            return manual_fixes[nn], "manual_disambig"
        if nn in exact_map:
            return exact_map[nn], "exact"
        ck = core_key(raw_name)
        if ck in manual_fixes and manual_fixes[ck] in in_sec:
            return manual_fixes[ck], "manual_disambig"
        cands = core_map.get(ck, [])
        if len(cands) == 1:
            return cands[0], "core_unique"
        if len(cands) > 1:
            # Disambiguate by same 2-digit SIC as target if unique!
            s2_hits = [c for c in cands if sic2_by_cik.get(c) == target_sic2]
            if len(s2_hits) == 1:
                return s2_hits[0], "core_sic2_disambig"
            # Try token-overlap with full corpus name
            raw_toks = set(nn.split())
            scored = sorted(cands, key=lambda c: len(raw_toks & set(norm_name(name_by_cik[c]).split())), reverse=True)
            if len(raw_toks & set(norm_name(name_by_cik[scored[0]]).split())) > len(raw_toks & set(norm_name(name_by_cik[scored[1]]).split())):
                return scored[0], "core_tok_disambig"
            return None, "ambiguous_dropped"
        return None, "unmatched"

    return resolve


def ndcg_at_k(ranked_indices: np.ndarray, rel_set: set[int], k: int = 10) -> float:
    if not rel_set:
        return 0.0
    dcg = 0.0
    for rank, idx in enumerate(ranked_indices[:k], start=1):
        if int(idx) in rel_set:
            dcg += 1.0 / np.log2(rank + 1.0)
    idcg = sum(1.0 / np.log2(r + 1.0) for r in range(1, min(k, len(rel_set)) + 1))
    return dcg / idcg if idcg > 0 else 0.0


def deterministic_top10(Q: np.ndarray, D: np.ndarray, self_indices: np.ndarray, excl_sets: list[set[int]]) -> np.ndarray:
    """Strictly deterministic top-10 with explicit index tie-breaking (lexicographic on corpus index)."""
    Q = Q.astype(np.float64)
    D = D.astype(np.float64)
    Q = Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-12)
    D = D / np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-12)
    sims = Q @ D.T
    N = sims.shape[0]
    M = sims.shape[1]
    idx_arr = np.arange(M, dtype=np.int32)
    out = np.empty((N, 10), dtype=np.int32)
    for i in range(N):
        row = sims[i].copy()
        row[int(self_indices[i])] = -np.inf
        for ex in excl_sets[i]:
            row[ex] = -np.inf
        # lexsort sorts ascending by last key first -> (-row, idx_arr) breaks ties by smallest corpus index!
        order = np.lexsort((idx_arr, -row))
        out[i] = order[:10]
    return out


def main() -> None:
    sec_df = pd.read_parquet(BENCH_DIR / "eval_sec_corpus.parquet").copy()
    sec_df["cik10"] = sec_df["cik"].astype(str).str.zfill(10)
    idx_by_cik = {c: i for i, c in enumerate(sec_df["cik10"])}
    gid_by_idx = sec_df["corporate_group_id"].astype(str).tolist()
    group_members: dict[str, set[int]] = {}
    for i, g in enumerate(gid_by_idx):
        group_members.setdefault(g, set()).add(i)

    fo = pd.read_parquet(PUB_DIR / "defm14a_fairness_opinions.parquet").copy()
    fo["cik10"] = fo["cik"].astype(str).str.zfill(10)
    fo_e = pd.read_parquet(PUB_DIR / "defm14a_fairness_opinion_edges.parquet").copy()
    fo_e["source_cik"] = fo_e["source_cik"].astype(str).str.zfill(10)
    fo_e["target_cik"] = fo_e["target_cik"].astype(str).str.zfill(10)
    cands = pd.read_parquet(PUB_DIR / "defm14a_candidates.parquet").copy()
    cands["cik10"] = cands["cik"].astype(str).str.zfill(10)

    test_ciks = set(sec_df.loc[sec_df["split"] == "test", "cik10"])
    fo_test = fo[fo["cik10"].isin(test_ciks) & (fo["n_peers_in_10k"] >= 1)].copy()
    fo_test = fo_test.merge(cands[["cik10", "sic4", "accession", "sec_url"]], on="cik10", how="left")
    fo_test = fo_test.sort_values("cik10").reset_index(drop=True)
    assert len(fo_test) == 120, f"Expected 120 test targets, got {len(fo_test)}"

    # Init SQLite cache
    conn = sqlite3.connect(AUDIT_DB)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute(
        """CREATE TABLE IF NOT EXISTS audit120 (
            cik10 TEXT PRIMARY KEY, name TEXT, form TEXT, filing_date TEXT, accession TEXT, sec_url TEXT,
            http_status INTEGER, excerpt_chars INTEGER, ok INTEGER,
            advisors_json TEXT, subgroups_json TEXT, trading_peers_json TEXT,
            is_spac INTEGER, precedent_tx_only INTEGER, notes TEXT,
            verbatim_hits INTEGER, verbatim_total INTEGER, err TEXT
        )"""
    )
    conn.commit()
    done = {r[0] for r in conn.execute("SELECT cik10 FROM audit120 WHERE ok=1").fetchall()}
    todo = fo_test[~fo_test["cik10"].isin(done)].reset_index(drop=True)
    print(f"[C2 Dual Audit] total=120 done={len(done)} todo={len(todo)}", flush=True)

    # Fetch original SEC filings politely & run gpt-4.1 independent extraction
    if len(todo) > 0:
        sess = requests.Session()
        sess.headers.update(SEC_HEADERS)
        excerpts: dict[str, tuple[int, str, str]] = {}
        last_req = 0.0
        for idx, r in todo.iterrows():
            cik = r["cik10"]
            url = str(r["sec_url"])
            wait = 0.16 - (time.time() - last_req)
            if wait > 0:
                time.sleep(wait)
            last_req = time.time()
            st, clean, ex = 0, "", ""
            for attempt in range(3):
                try:
                    resp = sess.get(url, timeout=30)
                    st = resp.status_code
                    if st == 200:
                        clean = html_to_clean_text(resp.text)
                        ex = extract_multi_windows(clean, max_total_chars=28000)
                        break
                    elif st in (429, 500, 502, 503):
                        time.sleep(1.5 * (attempt + 1))
                except Exception:
                    time.sleep(1.0 * (attempt + 1))
            excerpts[cik] = (st, clean, ex)
            if (idx + 1) % 30 == 0 or (idx + 1) == len(todo):
                print(f"  [SEC Fetch] {idx+1}/{len(todo)}", flush=True)

        api_key = load_openai_key()
        model = "gpt-4.1"

        def _audit_one(r):
            cik = r["cik10"]
            st, clean, ex = excerpts[cik]
            if st != 200 or len(ex) < 200:
                return (cik, r["name"], r["form"], r["filing_date"], r["accession"], r["sec_url"], st, len(ex), 0, "[]", "[]", "[]", 0, 0, "", 0, 0, f"fetch_status={st}")
            ok, parsed, err = call_openai_audit(api_key, model, str(r["name"]), str(r["form"]), str(r["filing_date"]), str(r["sic4"]), ex)
            if not ok:
                return (cik, r["name"], r["form"], r["filing_date"], r["accession"], r["sec_url"], st, len(ex), 0, "[]", "[]", "[]", 0, 0, "", 0, 0, err)
            advs = parsed.get("advisors") or []
            sgrps = parsed.get("subgroups") or []
            # Union of trading_peers_all and subgroup peers
            raw_list = []
            seen_l = set()
            for p in (parsed.get("trading_peers_all") or []):
                if isinstance(p, str) and p.strip():
                    k = norm_name(p)
                    if k and k not in seen_l:
                        seen_l.add(k)
                        raw_list.append(p.strip())
            for sg in sgrps:
                if isinstance(sg, dict):
                    for p in (sg.get("peers") or []):
                        if isinstance(p, str) and p.strip():
                            k = norm_name(p)
                            if k and k not in seen_l:
                                seen_l.add(k)
                                raw_list.append(p.strip())
            # Verify verbatim text presence in full clean filing text
            clean_low = clean.lower()
            vhits = 0
            for p in raw_list:
                ck = core_key(p)
                if p.lower() in clean_low or (len(ck) >= 4 and ck in clean_low):
                    vhits += 1
            return (
                cik, str(r["name"]), str(r["form"]), str(r["filing_date"]), str(r["accession"]), str(r["sec_url"]),
                st, len(ex), 1,
                json.dumps(advs), json.dumps(sgrps), json.dumps(raw_list),
                1 if parsed.get("is_spac_despac_mismatch") else 0,
                1 if parsed.get("contains_precedent_tx_only") else 0,
                str(parsed.get("notes") or ""),
                vhits, len(raw_list), "",
            )

        rows_in = [r for _, r in todo.iterrows()]
        with cf.ThreadPoolExecutor(max_workers=10) as pool:
            for k_done, tup in enumerate(pool.map(_audit_one, rows_in), 1):
                conn.execute("INSERT OR REPLACE INTO audit120 VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", tup)
                if k_done % 20 == 0 or k_done == len(rows_in):
                    conn.commit()
                    print(f"  [gpt-4.1 Dual Audit] {k_done}/{len(rows_in)}", flush=True)

    aud_df = pd.read_sql_query("SELECT * FROM audit120 ORDER BY cik10", conn)
    conn.close()

    # Resolve audited peers to 2020 SEC corpus CIKs
    ent_df = pd.read_parquet(PROC_DIR / "sec_entities.parquet")
    resolve = build_disambiguated_resolver(sec_df, ent_df)
    sic2_by_cik = dict(zip(sec_df["cik10"], sec_df["sic4"].astype(str).str[:2]))

    # Compare Extractor 1 (Gemma-4 original edges) vs Extractor 2 (gpt-4.1 independent audit)
    orig_edges_by_src: dict[str, set[str]] = {}
    for _, r in fo_e[fo_e["in_10k_both"] == True].iterrows():
        s, t = r["source_cik"], r["target_cik"]
        if s in set(fo_test["cik10"]):
            orig_edges_by_src.setdefault(s, set()).add(t)

    aud_edges_by_src: dict[str, set[str]] = {}
    resolution_stats: dict[str, int] = {}
    out_rows = []
    tot_orig, tot_aud, tot_inter, tot_union = 0, 0, 0, 0
    n_multi_subgroup = 0
    n_gemma_missed_any = 0
    n_gemma_extra_any = 0
    n_spac = 0
    n_prec_only = 0

    for _, r in aud_df.iterrows():
        scik = r["cik10"]
        tsic2 = sic2_by_cik.get(scik, "")
        raw_peers = json.loads(r["trading_peers_json"])
        sgrps = json.loads(r["subgroups_json"])
        if len(sgrps) >= 2:
            n_multi_subgroup += 1
        if int(r["is_spac"]) == 1:
            n_spac += 1
        if int(r["precedent_tx_only"]) == 1:
            n_prec_only += 1
        mapped_ciks = set()
        for pn in raw_peers:
            mc, how = resolve(pn, tsic2)
            resolution_stats[how] = resolution_stats.get(how, 0) + 1
            if mc and mc != scik:
                mapped_ciks.add(mc)
        aud_edges_by_src[scik] = mapped_ciks
        orig_set = orig_edges_by_src.get(scik, set())
        inter = orig_set & mapped_ciks
        union = orig_set | mapped_ciks
        tot_orig += len(orig_set)
        tot_aud += len(mapped_ciks)
        tot_inter += len(inter)
        tot_union += len(union)
        if len(mapped_ciks - orig_set) > 0:
            n_gemma_missed_any += 1
        if len(orig_set - mapped_ciks) > 0:
            n_gemma_extra_any += 1
        out_rows.append({
            "cik10": scik,
            "name": r["name"],
            "form": r["form"],
            "filing_date": r["filing_date"],
            "accession": r["accession"],
            "is_spac": int(r["is_spac"]),
            "precedent_tx_only": int(r["precedent_tx_only"]),
            "n_subgroups": len(sgrps),
            "verbatim_hits": int(r["verbatim_hits"]),
            "verbatim_total": int(r["verbatim_total"]),
            "n_orig_in10k": len(orig_set),
            "n_audit_in10k": len(mapped_ciks),
            "n_inter": len(inter),
            "n_added_by_audit": len(mapped_ciks - orig_set),
            "n_removed_by_audit": len(orig_set - mapped_ciks),
            "orig_ciks_json": json.dumps(sorted(orig_set)),
            "audit_ciks_json": json.dumps(sorted(mapped_ciks)),
            "notes": r["notes"],
        })

    out_df = pd.DataFrame(out_rows)
    out_df.to_parquet(OUT_PQ, index=False)

    # Edge-level Precision / Recall / F1 / Jaccard / Cohen's kappa (over 120 * 5723 possible pairs or top-500 pool)
    prec_gemma = tot_inter / max(tot_orig, 1)
    rec_gemma = tot_inter / max(tot_aud, 1)
    f1_gemma = 2 * prec_gemma * rec_gemma / max(prec_gemma + rec_gemma, 1e-12)
    jacc = tot_inter / max(tot_union, 1)
    # Cohen's kappa over all 120 * 5723 directed pairs
    N_pairs = 120 * (len(sec_df) - 1)
    tp = tot_inter
    fp = tot_orig - tot_inter
    fn = tot_aud - tot_inter
    tn = N_pairs - tp - fp - fn
    po = (tp + tn) / N_pairs
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (N_pairs * N_pairs)
    kappa = (po - pe) / max(1.0 - pe, 1e-12)

    # Sensitivity analysis of model rankings BEFORE vs AFTER dual-audit correction!
    hp_etnic = pd.read_parquet(PUB_DIR / "hp_etnic3_2020.parquet")
    hp_tnic = pd.read_parquet(PUB_DIR / "hp_tnic3_2020.parquet")

    def build_hp_top10(hp_df: pd.DataFrame) -> tuple[dict[str, list[int]], set[str]]:
        nbrs: dict[str, list[tuple[float, int]]] = {}
        for c1, c2, s in zip(hp_df["cik1"].astype(str), hp_df["cik2"].astype(str), hp_df["score"]):
            c1 = c1.zfill(10)
            c2 = c2.zfill(10)
            if c1 in idx_by_cik and c2 in idx_by_cik and c1 != c2:
                i1, i2 = idx_by_cik[c1], idx_by_cik[c2]
                if gid_by_idx[i1] != gid_by_idx[i2]:
                    nbrs.setdefault(c1, []).append((float(s), i2))
        top10 = {}
        for c1, lst in nbrs.items():
            lst.sort(key=lambda x: (-x[0], x[1]))
            top10[c1] = [x[1] for x in lst[:10]]
        return top10, set(top10.keys())

    etnic_top10, etnic_cov = build_hp_top10(hp_etnic)
    tnic_top10, tnic_cov = build_hp_top10(hp_tnic)

    # Load cached embeddings for key models
    model_specs = [
        ("CompanySim-N (1024d)", CACHE_DIR / "A5_nemotron3_8b.npz", 1024),
        ("CompanySim-Q (1024d)", CACHE_DIR / "A3_qwen3_8b.npz", 1024),
        ("Base-N (1024d)", CACHE_DIR / "A0_nemotron3_8b.npz", 1024),
        ("Base-Q (1024d)", CACHE_DIR / "A0_qwen3_8b.npz", 1024),
        ("TaxOnly-Q (1024d)", CACHE_DIR / "A1_qwen3_8b_tax.npz", 1024),
        ("OpenAI-3-L (1024d)", CACHE_DIR / "openai_3_large.npz", 1024),
        ("OpenAI-3-L (3072d)", CACHE_DIR / "openai_3_large.npz", 3072),
    ]

    q_ciks = out_df["cik10"].tolist()
    q_indices = np.array([idx_by_cik[c] for c in q_ciks], dtype=np.int32)
    q_excl = [group_members[gid_by_idx[i]] for i in q_indices]

    top10_by_model: dict[str, list[list[int]]] = {}
    top10_by_model["ETNIC-3"] = [etnic_top10.get(c, []) for c in q_ciks]
    top10_by_model["TNIC-3"] = [tnic_top10.get(c, []) for c in q_ciks]

    for mname, path, dim in model_specs:
        z = np.load(path)
        Q_all = z["sec_raw_q"][:, :dim]
        D_all = z["sec_raw_d"][:, :dim]
        t10 = deterministic_top10(Q_all[q_indices], D_all, q_indices, q_excl)
        top10_by_model[mname] = [row.tolist() for row in t10]

    def score_subset(label_col: str, mask: np.ndarray) -> dict[str, Any]:
        idxs = np.flatnonzero(mask)
        res = {"N": int(len(idxs)), "models": {}, "paired_vs_etnic": {}}
        per_m: dict[str, np.ndarray] = {}
        for mname, t10_list in top10_by_model.items():
            vals = []
            for i in idxs:
                rel_ciks = json.loads(out_df.at[i, label_col])
                rel_idx = {idx_by_cik[c] for c in rel_ciks if c in idx_by_cik}
                vals.append(100.0 * ndcg_at_k(np.array(t10_list[i], dtype=np.int32), rel_idx, k=10))
            arr = np.array(vals, dtype=np.float64)
            per_m[mname] = arr
            res["models"][mname] = round(float(arr.mean()), 2)
        for mname in ["CompanySim-N (1024d)", "CompanySim-Q (1024d)", "OpenAI-3-L (1024d)"]:
            diff = per_m[mname] - per_m["ETNIC-3"]
            t_stat, p_val = stats.ttest_rel(per_m[mname], per_m["ETNIC-3"])
            res["paired_vs_etnic"][mname] = {
                "delta_pp": round(float(diff.mean()), 2),
                "t": round(float(t_stat), 2),
                "p": float(p_val),
            }
        # Also CompanySim-N vs OpenAI-3-L
        diff_oa = per_m["CompanySim-N (1024d)"] - per_m["OpenAI-3-L (1024d)"]
        t_oa, p_oa = stats.ttest_rel(per_m["CompanySim-N (1024d)"], per_m["OpenAI-3-L (1024d)"])
        res["companysim_n_vs_openai_3l"] = {"delta_pp": round(float(diff_oa.mean()), 2), "t": round(float(t_oa), 2), "p": float(p_oa)}
        return res

    is_etnic = np.array([c in etnic_cov for c in q_ciks], dtype=bool)
    is_joint_hp = np.array([(c in etnic_cov) and (c in tnic_cov) for c in q_ciks], dtype=bool)
    has_audit_peer = (out_df["n_audit_in10k"] >= 1).to_numpy()
    non_spac = (out_df["is_spac"] == 0).to_numpy()
    non_prec = (out_df["precedent_tx_only"] == 0).to_numpy()

    sensitivity = {
        "orig_all_120": score_subset("orig_ciks_json", np.ones(120, dtype=bool)),
        "orig_etnic_106": score_subset("orig_ciks_json", is_etnic),
        "orig_joint_hp_95": score_subset("orig_ciks_json", is_joint_hp),
        "audit_all_valid_trading": score_subset("audit_ciks_json", has_audit_peer & non_prec),
        "audit_all_valid_no_spac": score_subset("audit_ciks_json", has_audit_peer & non_prec & non_spac),
        "audit_etnic_covered_no_spac": score_subset("audit_ciks_json", has_audit_peer & non_prec & non_spac & is_etnic),
        "audit_joint_hp_no_spac": score_subset("audit_ciks_json", has_audit_peer & non_prec & non_spac & is_joint_hp),
    }

    summary = {
        "n_test_targets_audited": int(len(out_df)),
        "ok_audited": int((aud_df["ok"] == 1).sum()),
        "verbatim_text_presence": {
            "hits": int(out_df["verbatim_hits"].sum()),
            "total": int(out_df["verbatim_total"].sum()),
            "pct": round(100.0 * out_df["verbatim_hits"].sum() / max(out_df["verbatim_total"].sum(), 1), 2),
        },
        "filing_diagnostics": {
            "multi_subgroup_filings": int(n_multi_subgroup),
            "spac_despac_mismatches": int(n_spac),
            "precedent_tx_only_filings": int(n_prec_only),
            "targets_with_audit_valid_trading_peers": int((has_audit_peer & non_prec).sum()),
            "targets_where_gemma_missed_peers": int(n_gemma_missed_any),
            "targets_where_gemma_had_extra_edges": int(n_gemma_extra_any),
        },
        "edge_level_agreement_gemma_vs_gpt41": {
            "orig_gemma_edges": int(tot_orig),
            "audit_gpt41_edges": int(tot_aud),
            "intersection_edges": int(tot_inter),
            "union_edges": int(tot_union),
            "gemma_precision_vs_audit": round(100.0 * prec_gemma, 2),
            "gemma_recall_vs_audit": round(100.0 * rec_gemma, 2),
            "gemma_f1_vs_audit": round(100.0 * f1_gemma, 2),
            "edge_jaccard": round(100.0 * jacc, 2),
            "cohens_kappa": round(float(kappa), 4),
        },
        "cik_resolution_breakdown": resolution_stats,
        "ranking_sensitivity": sensitivity,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print("\n=== C2 DUAL AUDIT SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
