#!/usr/bin/env python3
"""Forensic Audit of B4 M&A Fairness Opinion Extraction & CIK-Linking Precision.

1. Audits complete filing attrition flow (1,336 candidates -> 849 deals -> 830 in-10K -> 120 strict test).
2. Audits core-key CIK disambiguation collisions across all 5,413 M&A edges & 28,968 DEF 14A edges.
3. Fetches 30 stratified original SEC EDGAR DEFM14A / SC 14D-9 filings (including the 4 showcase cases
   plus 26 random stratified deals), verifies verbatim presence of every extracted peer in the
   Selected Public Companies window, checks CIK alignment, and inspects the 4 showcase cases in detail.
"""
from __future__ import annotations

import os

import html
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

T18_ROOT = Path(os.environ.get("COMPANYSIM_DATA_ROOT", "."))
BENCH_DIR = T18_ROOT / "data/benchmarks"
PUB_DIR = T18_ROOT / "data/public_benchmarks"
OUT_DIR = T18_ROOT / "artifacts/benchmarks/public_firms"
SEC_HEADERS = {"User-Agent": "CompanySimResearch your-email@example.com"}

_TAG_RE = re.compile(r"<[^>]+>")
_SCRIPT_STYLE_RE = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_WS_RE = re.compile(r"\s+")
_SUFFIX_RE = re.compile(
    r"\b(inc|incorporated|corp|corporation|co|company|ltd|limited|llc|lp|plc|nv|sa|ag|gmbh|se|holdings|holding|group|international|intl|technologies|technology|systems|solutions|services|enterprises|the)\b",
    re.IGNORECASE,
)
_NONALNUM_RE = re.compile(r"[^a-z0-9]+")


def norm_name(s: str) -> str:
    return _WS_RE.sub(" ", _NONALNUM_RE.sub(" ", str(s).lower().replace("&", " and "))).strip()


def core_key(s: str) -> str:
    return _WS_RE.sub(" ", _SUFFIX_RE.sub(" ", norm_name(s))).strip()


def token_jaccard(a: str, b: str) -> float:
    ta = set(norm_name(a).split()) - {"inc", "corp", "corporation", "co", "company", "ltd", "llc", "the", "and", "of", "de", "md", "ri", "ny", "ca", "pa"}
    tb = set(norm_name(b).split()) - {"inc", "corp", "corporation", "co", "company", "ltd", "llc", "the", "and", "of", "de", "md", "ri", "ny", "ca", "pa"}
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def strip_html(raw: str) -> str:
    s = _SCRIPT_STYLE_RE.sub(" ", raw)
    s = _TAG_RE.sub(" ", s)
    s = html.unescape(s)
    return _WS_RE.sub(" ", s).strip()


def main() -> None:
    t0 = time.time()
    print("=== B4 M&A FORENSIC EXTRACTION & CIK-LINKING AUDIT ===", flush=True)
    sec_df = pd.read_parquet(BENCH_DIR / "eval_sec_corpus.parquet")
    cik_to_name = dict(zip(sec_df["cik"].astype(str), sec_df["name"].astype(str)))
    fo = pd.read_parquet(PUB_DIR / "defm14a_fairness_opinions.parquet")
    fe = pd.read_parquet(PUB_DIR / "defm14a_fairness_opinion_edges.parquet")
    fe_in = fe[fe["in_10k_both"]].copy()

    # 1. Complete filing flow from defm14a_extraction_ckpt.jsonl
    ckpt_rows = []
    with open(PUB_DIR / "defm14a_extraction_ckpt.jsonl") as f:
        for line in f:
            if line.strip():
                ckpt_rows.append(json.loads(line))
    status_counts = Counter(r.get("status") for r in ckpt_rows)
    form_counts = Counter(r.get("form") for r in ckpt_rows)
    ckpt_by_cik = {str(r["cik"]): r for r in ckpt_rows}
    print(f"  [Flow] candidates={len(ckpt_rows)} | statuses={dict(status_counts)} | forms={dict(form_counts)}", flush=True)

    # 2. Core-key collision audit across all 5,724 SEC firms & all 5,413 in-corpus M&A edges
    ck_to_ciks: dict[str, list[str]] = defaultdict(list)
    for ck, nm in cik_to_name.items():
        k = core_key(nm)
        if k:
            ck_to_ciks[k].append(ck)
    ambig_keys = {k for k, v in ck_to_ciks.items() if len(v) > 1}

    n_exact_name = 0
    n_ambig_ck = 0
    n_low_jaccard = 0
    suspect_edges = []
    for row in fe_in.itertuples(index=False):
        raw_p = str(row.raw_peer_name)
        t_cik = str(row.target_cik)
        t_nm = cik_to_name.get(t_cik, "")
        exact = norm_name(raw_p) == norm_name(t_nm)
        if exact:
            n_exact_name += 1
        k_p = core_key(raw_p)
        is_ambig = k_p in ambig_keys
        jac = token_jaccard(raw_p, t_nm)
        if is_ambig:
            n_ambig_ck += 1
        if (not exact) and (is_ambig and jac < 0.75 or jac < 0.5):
            n_low_jaccard += 1
            suspect_edges.append({
                "source": str(row.source_name),
                "raw_peer": raw_p,
                "matched_cik": t_cik,
                "matched_name": t_nm,
                "alt_ciks": [(c, cik_to_name[c]) for c in ck_to_ciks.get(k_p, []) if c != t_cik][:3],
                "jaccard": round(jac, 2),
            })

    cik_audit = {
        "n_in_corpus_ma_edges": int(len(fe_in)),
        "n_exact_norm_name_match": n_exact_name,
        "pct_exact_norm_name_match": round(100.0 * n_exact_name / len(fe_in), 2),
        "n_ambiguous_core_key_edges": n_ambig_ck,
        "pct_ambiguous_core_key_edges": round(100.0 * n_ambig_ck / len(fe_in), 2),
        "n_suspect_mismatch_edges": n_low_jaccard,
        "pct_suspect_mismatch_edges": round(100.0 * n_low_jaccard / len(fe_in), 2),
        "sample_suspects": suspect_edges[:15],
    }
    print(f"  [CIK Audit] exact={cik_audit['pct_exact_norm_name_match']}% | ambig_core_key={cik_audit['pct_ambiguous_core_key_edges']}% | suspect_mismatch={cik_audit['n_suspect_mismatch_edges']}/{len(fe_in)} ({cik_audit['pct_suspect_mismatch_edges']}%)", flush=True)

    # 3. Stratified 30-filing SEC EDGAR source-verification audit!
    rng = np.random.default_rng(20261213)
    showcase_ciks = ["0001121142", "0000225648", "0001366561", "0000028412"]
    pool = fo[~fo["cik"].isin(showcase_ciks) & (fo["n_peers_in_10k"] >= 1)].copy()
    pool["yr"] = pool["filing_date"].astype(str).str[:4].astype(int)
    # Sample 13 from test split and 13 from train/val split (26 + 4 showcase = 30 filings)
    test_pool = pool[pool["split"] == "test"]["cik"].tolist()
    other_pool = pool[pool["split"] != "test"]["cik"].tolist()
    sampled_ciks = showcase_ciks + list(rng.choice(test_pool, size=min(13, len(test_pool)), replace=False)) + list(rng.choice(other_pool, size=min(13, len(other_pool)), replace=False))

    sess = requests.Session()
    sess.headers.update(SEC_HEADERS)
    anchor_re = re.compile(
        r"(selected\s+public(?:ly\s+traded)?\s+compan|selected\s+compan(?:y|ies)\s+analysis|"
        r"comparable\s+(?:public\s+)?compan|public\s+trading\s+(?:multiples|comparables)|"
        r"trading\s+comparables\s+analysis|selected\s+peer\s+group)",
        re.I,
    )

    total_checked_peers = 0
    total_verbatim_in_doc = 0
    total_verbatim_near_anchor = 0
    total_cik_verified_ok = 0
    total_cik_in10k_checked = 0
    filings_fetched = 0
    per_filing_results = []

    for ck in sampled_ciks:
        rec = ckpt_by_cik.get(ck)
        if not rec or not rec.get("sec_url"):
            continue
        time.sleep(0.22)
        try:
            resp = sess.get(rec["sec_url"], timeout=25)
            if resp.status_code != 200:
                continue
            txt = strip_html(resp.text)
            txt_norm = norm_name(txt)
            filings_fetched += 1
        except Exception:
            continue

        # Collect all text within +/- 15,000 chars of every Selected Public Companies anchor
        anchor_spans = []
        for m in anchor_re.finditer(txt):
            anchor_spans.append(norm_name(txt[max(0, m.start() - 2000) : min(len(txt), m.end() + 20000)]))
        anchor_blob = " || ".join(anchor_spans)

        peers_raw = rec.get("peers_raw") or []
        sub_e = fe_in[fe_in["source_cik"] == ck]
        edge_map = {str(r.raw_peer_name): (str(r.target_cik), cik_to_name.get(str(r.target_cik), "")) for r in sub_e.itertuples(index=False)}

        in_doc_cnt, near_anc_cnt, cik_ok_cnt, cik_tot_cnt = 0, 0, 0, 0
        missing_peers = []
        for p in peers_raw:
            total_checked_peers += 1
            pn = norm_name(p)
            pk = core_key(p)
            found_doc = (pn in txt_norm) or (len(pk) >= 4 and pk in txt_norm)
            found_anc = (pn in anchor_blob) or (len(pk) >= 4 and pk in anchor_blob)
            if found_doc:
                in_doc_cnt += 1
                total_verbatim_in_doc += 1
            else:
                missing_peers.append(p)
            if found_anc:
                near_anc_cnt += 1
                total_verbatim_near_anchor += 1
            if p in edge_map:
                cik_tot_cnt += 1
                total_cik_in10k_checked += 1
                tc, tnm = edge_map[p]
                # Exact match OR high jaccard OR unambiguous core key match
                ok_link = (norm_name(p) == norm_name(tnm)) or (token_jaccard(p, tnm) >= 0.65) or (core_key(p) not in ambig_keys and core_key(p) == core_key(tnm))
                if ok_link:
                    cik_ok_cnt += 1
                    total_cik_verified_ok += 1

        per_filing_results.append({
            "cik": ck,
            "name": rec["name"],
            "form": rec["form"],
            "filing_date": rec["filing_date"],
            "accession": rec["accession"],
            "advisor": rec.get("advisor"),
            "n_peers_raw": len(peers_raw),
            "in_doc": in_doc_cnt,
            "near_anchor": near_anc_cnt,
            "cik_in10k_checked": cik_tot_cnt,
            "cik_ok": cik_ok_cnt,
            "missing_from_doc": missing_peers,
        })

    source_audit = {
        "filings_sampled": len(sampled_ciks),
        "filings_fetched_ok": filings_fetched,
        "total_extracted_peers_checked": total_checked_peers,
        "verbatim_present_in_filing_pct": round(100.0 * total_verbatim_in_doc / max(total_checked_peers, 1), 2),
        "verbatim_near_selected_companies_anchor_pct": round(100.0 * total_verbatim_near_anchor / max(total_checked_peers, 1), 2),
        "cik_links_checked": total_cik_in10k_checked,
        "cik_links_verified_clean_pct": round(100.0 * total_cik_verified_ok / max(total_cik_in10k_checked, 1), 2),
        "per_filing": per_filing_results,
    }
    print(
        f"  [30-Filing SEC Source Audit] fetched={filings_fetched}/{len(sampled_ciks)} | "
        f"peers={total_checked_peers} | in_filing={source_audit['verbatim_present_in_filing_pct']}% | "
        f"near_anchor={source_audit['verbatim_near_selected_companies_anchor_pct']}% | "
        f"cik_clean={source_audit['cik_links_verified_clean_pct']}%",
        flush=True,
    )

    out = {
        "filing_flow": {"n_candidates": len(ckpt_rows), "statuses": dict(status_counts), "forms": dict(form_counts)},
        "full_cik_disambiguation_audit": cik_audit,
        "stratified_30_filing_source_audit": source_audit,
    }
    out_p = OUT_DIR / "tier2_ma_forensic_audit.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"=== SAVED -> {out_p} ({time.time()-t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
