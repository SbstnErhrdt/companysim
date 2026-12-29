#!/usr/bin/env python3
"""Track 3: Classify existing M&A Fairness Opinion filings (held-out test N=120 & full HP-covered N=678)
into Private Equity Financial-Sponsor Take-Private Buyouts (LBOs) vs. Strategic Corporate M&A,
using SEC EDGAR filing headers + SC 13E3 co-filing flags + local Gemma-4-26B classification,
and evaluate CompanySim-N / CompanySim-Q vs. ETNIC-3 / TNIC-3 / Base / TaxOnly-Q separately on PE Buyouts.
"""
from __future__ import annotations

import os

import concurrent.futures as cf
import html
import importlib.util
import json
import re
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from scipy import stats

T18_ROOT = Path(os.environ.get("COMPANYSIM_DATA_ROOT", "."))
BENCH_DIR = T18_ROOT / "data/benchmarks"
PUB_DIR = T18_ROOT / "data/public_benchmarks"
CACHE_DIR = T18_ROOT / "artifacts/public_firm_cache"
PE_DIR = PUB_DIR / "pe_applications"
PE_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR = T18_ROOT / "artifacts/benchmarks/public_firms"

SEC_HEADERS = {"User-Agent": "CompanySimResearch your-email@example.com"}
GEMMA_URL = "http://localhost:8084/v1/chat/completions"
GEMMA_MODEL = "gemma4-26b-a4b-q8"

_TAG_RE = re.compile(r"<[^>]+>")
_SCRIPT_STYLE_RE = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.I | re.S)
_WS_RE = re.compile(r"\s+")

SYSTEM_PROMPT = (
    "You are an expert M&A and Private Equity analyst reading the opening summary of an SEC merger proxy "
    "(DEFM14A / PREM14A) or tender-offer recommendation (SC 14D-9). "
    "Determine whether the acquirer is a PRIVATE EQUITY / FINANCIAL SPONSOR buyout (including LBOs, "
    "PE-backed holding vehicles, buyout funds, infrastructure funds, sovereign/pension PE co-investors, "
    "management buyouts, or sponsor-owned portfolio platforms clearly backed by a PE firm named in the text), "
    "a STRATEGIC corporate acquirer (operating company), or a SPAC de-SPAC business combination. "
    "Return strict JSON with keys: "
    "\"deal_type\" (one of \"pe_buyout\", \"strategic\", \"spac\", \"unknown\"), "
    "\"acquirer_or_sponsor\" (short string, e.g., \"Thoma Bravo\", \"Advent International\", \"Cisco Systems\"), "
    "\"confidence\" (\"high\" or \"medium\" or \"low\"), "
    "\"evidence\" (1 short phrase copied/paraphrased from the excerpt)."
)


def strip_html(raw: str) -> str:
    s = _SCRIPT_STYLE_RE.sub(" ", raw)
    s = _TAG_RE.sub(" ", s)
    s = html.unescape(s)
    return _WS_RE.sub(" ", s).strip()


def make_session() -> requests.Session:
    s = requests.Session()
    ad = HTTPAdapter(pool_connections=16, pool_maxsize=16, max_retries=3)
    s.mount("https://", ad)
    s.mount("http://", ad)
    return s


def classify_one(row: dict[str, Any], sess: requests.Session, sem: threading.Semaphore, has_13e3: bool) -> dict[str, Any]:
    url = row["sec_url"]
    cik = row["cik"]
    # Fetch first 90 KB of the filing (cover letter + Summary Term Sheet)
    try:
        with sem:
            time.sleep(0.14)
            r = sess.get(url, headers={**SEC_HEADERS, "Range": "bytes=0-110000"}, timeout=20)
        if r.status_code not in (200, 206):
            return {**row, "deal_type": "unknown", "acquirer_or_sponsor": "", "confidence": "low", "evidence": f"HTTP {r.status_code}", "has_sc13e3": has_13e3}
        txt = strip_html(r.text)
    except Exception as e:
        return {**row, "deal_type": "unknown", "acquirer_or_sponsor": "", "confidence": "low", "evidence": str(e)[:80], "has_sc13e3": has_13e3}

    # Keep the most informative 6,500 chars starting near "Dear Stockholder" / "SUMMARY" / start
    start = 0
    for pat in [r"Dear\s+(?:Stockholder|Shareholder)", r"MERGER\s+PROPOSED", r"SUMMARY\s+TERM\s+SHEET", r"Item\s+1\.\s+Subject\s+Company"]:
        m = re.search(pat, txt, re.I)
        if m and m.start() < 25000:
            start = max(0, m.start() - 300)
            break
    excerpt = txt[start : start + 6500]

    prompt = (
        f"Target company: {row['name']} (CIK {cik}, SIC {row['sic4']})\n"
        f"Form: {row['form']} | Filing date: {row['filing_date']} | Co-filed SC 13E3 going-private: {has_13e3}\n\n"
        f"FILING OPENING EXCERPT:\n{excerpt}"
    )

    try:
        resp = sess.post(
            GEMMA_URL,
            json={
                "model": GEMMA_MODEL,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.0,
                "max_tokens": 220,
                "response_format": {"type": "json_object"},
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout=120,
        )
        content = resp.json()["choices"][0]["message"]["content"]
        # Strip thinking or markdown fences if any
        m_j = re.search(r"\{.*\}", content, re.S)
        parsed = json.loads(m_j.group(0) if m_j else content)
        dt = str(parsed.get("deal_type", "unknown")).lower().strip()
        if dt not in ("pe_buyout", "strategic", "spac", "unknown"):
            dt = "unknown"
        return {
            **row,
            "deal_type": dt,
            "acquirer_or_sponsor": str(parsed.get("acquirer_or_sponsor", "") or "").strip()[:120],
            "confidence": str(parsed.get("confidence", "medium") or "medium").lower(),
            "evidence": str(parsed.get("evidence", "") or "").strip()[:240],
            "has_sc13e3": has_13e3,
        }
    except Exception as e:
        return {**row, "deal_type": "unknown", "acquirer_or_sponsor": "", "confidence": "low", "evidence": f"LLM err: {str(e)[:80]}", "has_sc13e3": has_13e3}


def ndcg_at_k(ranked: np.ndarray, rel: set[int], k: int = 10) -> float:
    if not rel:
        return 0.0
    dcg = 0.0
    for r, idx in enumerate(ranked[:k]):
        if int(idx) in rel:
            dcg += 1.0 / np.log2(r + 2)
    n_rel = min(len(rel), k)
    idcg = sum(1.0 / np.log2(r + 2) for r in range(n_rel))
    return dcg / idcg if idcg > 0 else 0.0


def paired_stats(a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 42) -> dict[str, Any]:
    diff = (a - b) * 100.0
    n = len(diff)
    if n < 3:
        return {"n": n, "mean_a": float(a.mean()*100) if n else 0.0, "mean_b": float(b.mean()*100) if n else 0.0, "delta": float(diff.mean()) if n else 0.0}
    t_stat, p_val = stats.ttest_rel(a, b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "n": int(n),
        "mean_a": round(float(a.mean() * 100), 2),
        "mean_b": round(float(b.mean() * 100), 2),
        "delta": round(float(diff.mean()), 2),
        "ci95": [round(float(lo), 2), round(float(hi), 2)],
        "t": round(float(t_stat), 3),
        "p": float(p_val),
        "win_pct": round(float((diff > 1e-12).mean() * 100), 1),
    }


def main() -> None:
    t0 = time.time()
    sec_df = pd.read_parquet(BENCH_DIR / "eval_sec_corpus.parquet")
    ciks = sec_df["cik"].astype(str).str.zfill(10).tolist()
    cik_to_idx = {c: i for i, c in enumerate(ciks)}
    groups = sec_df["corporate_group_id"].fillna("").astype(str).values
    sic4 = sec_df["sic4"].fillna("").astype(str).values
    n = len(sec_df)

    fo_df = pd.read_parquet(PUB_DIR / "defm14a_fairness_opinions.parquet")
    cand_df = pd.read_parquet(PUB_DIR / "defm14a_candidates.parquet")[["cik", "accession", "sec_url", "sic4"]]
    fo_df["cik"] = fo_df["cik"].astype(str).str.zfill(10)
    cand_df["cik"] = cand_df["cik"].astype(str).str.zfill(10)
    fo_merged = fo_df.merge(cand_df.drop_duplicates("cik"), on="cik", how="left")

    sc13e3_p = PE_DIR / "fo_sc13e3_flags.json"
    sc13e3 = json.loads(sc13e3_p.read_text()) if sc13e3_p.exists() else {}

    ckpt_p = PE_DIR / "fo_pe_classification_ckpt.jsonl"
    done: dict[str, dict[str, Any]] = {}
    if ckpt_p.exists():
        for line in ckpt_p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("deal_type") != "unknown" or not str(r.get("evidence", "")).startswith("LLM err"):
                    done[r["cik"]] = r

    # Classify ALL 849 fairness opinion filings (prioritizing held-out test first!)
    fo_sorted = fo_merged.assign(_p=(fo_merged["split"] != "test").astype(int)).sort_values("_p").drop(columns=["_p"])
    todo = [r for r in fo_sorted.to_dict(orient="records") if r["cik"] not in done and pd.notna(r.get("sec_url"))]
    print(f"M&A FO PE-Buyout Classification: total={len(fo_merged)} | cached={len(done)} | todo={len(todo)}", flush=True)

    if todo:
        sess = make_session()
        sem = threading.Semaphore(3)
        lock = threading.Lock()
        with open(ckpt_p, "a") as fout, cf.ThreadPoolExecutor(max_workers=2) as ex:
            futs = [ex.submit(classify_one, r, sess, sem, bool(sc13e3.get(r["cik"], {}).get("has_sc13e3", False))) for r in todo]
            for k, fut in enumerate(cf.as_completed(futs), 1):
                res = fut.result()
                with lock:
                    fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                    fout.flush()
                    done[res["cik"]] = res
                if k % 50 == 0 or k == len(todo):
                    n_pe = sum(1 for v in done.values() if v["deal_type"] == "pe_buyout")
                    n_st = sum(1 for v in done.values() if v["deal_type"] == "strategic")
                    print(f"  [{k}/{len(todo)}] classified ({time.time()-t0:.1f}s) | PE={n_pe}, Strategic={n_st}", flush=True)

    cls_df = pd.DataFrame(list(done.values()))
    cls_df.to_parquet(PE_DIR / "fo_pe_classification.parquet", index=False)

    print("\n=== Classification Summary (All vs Test) ===")
    print(pd.crosstab(cls_df["split"], cls_df["deal_type"], margins=True).to_string())
    print("\nTop PE Sponsors in dataset:")
    pe_only = cls_df[cls_df["deal_type"] == "pe_buyout"]
    print(pe_only["acquirer_or_sponsor"].value_counts().head(20).to_string())

    # Now evaluate retrieval NDCG@10 by deal_type on:
    #   (1) Held-out test targets (N=120 total; split into PE Buyout vs Strategic)
    #   (2) Held-out test HP-covered targets (N=106 total)
    #   (3) All HP-covered targets (N=678 total)
    spec15 = importlib.util.spec_from_file_location("eval15", str(Path(__file__).resolve().parent / "15_eval_public_firm_benchmarks.py"))
    eval15 = importlib.util.module_from_spec(spec15)
    spec15.loader.exec_module(eval15)

    fo_e = pd.read_parquet(PUB_DIR / "defm14a_fairness_opinion_edges.parquet")
    fo_in = fo_e[fo_e["in_10k_both"]].copy()
    fo_peers: dict[int, set[int]] = defaultdict(set)
    for r in fo_in.itertuples(index=False):
        si = cik_to_idx.get(str(r.source_cik).zfill(10))
        ti = cik_to_idx.get(str(r.target_cik).zfill(10))
        if si is not None and ti is not None and si != ti:
            fo_peers[si].add(ti)

    hp_tnic_mat, hp_tnic_cov = eval15.build_hp_matrix(PUB_DIR / "hp_tnic3_2020.parquet", cik_to_idx, n)
    hp_etnic_mat, hp_etnic_cov = eval15.build_hp_matrix(PUB_DIR / "hp_etnic3_2020.parquet", cik_to_idx, n)

    # Load 1024d embeddings for all models
    models_npz = {
        "CompanySim-N": "A5_nemotron3_8b.npz",
        "Base-N": "A0_nemotron3_8b.npz",
        "CompanySim-Q": "A3_qwen3_8b.npz",
        "Base-Q": "A0_qwen3_8b.npz",
        "TaxOnly-Q": "A1_qwen3_8b_tax.npz",
        "bge-m3": "bge_m3.npz",
    }

    def topk_from_emb(q_emb: np.ndarray, d_emb: np.ndarray, q_indices: list[int], k: int = 10) -> dict[int, np.ndarray]:
        q_sub = q_emb[q_indices].astype(np.float32)
        q_sub = q_sub / np.linalg.norm(q_sub, axis=1, keepdims=True).clip(min=1e-8)
        d_f = d_emb.astype(np.float32)
        d_f = d_f / np.linalg.norm(d_f, axis=1, keepdims=True).clip(min=1e-8)
        sims = q_sub @ d_f.T
        out = {}
        for row_i, qi in enumerate(q_indices):
            sc = sims[row_i].copy()
            sc[qi] = -1e9
            g = groups[qi]
            if g:
                sc[groups == g] = -1e9
            top = np.argpartition(-sc, k)[:k]
            top = top[np.argsort(-sc[top])]
            out[qi] = top
        return out

    def topk_from_hp(mat, q_indices: list[int], k: int = 10) -> dict[int, np.ndarray]:
        out = {}
        for qi in q_indices:
            row = mat.getrow(qi)
            cols, vals = row.indices, row.data
            if len(cols) == 0:
                out[qi] = np.array([], dtype=np.int32)
                continue
            g = groups[qi]
            keep = [c != qi and (not g or groups[c] != g) for c in cols]
            cols, vals = cols[keep], vals[keep]
            order = np.argsort(-vals)[:k]
            out[qi] = cols[order]
        return out

    # Gather all valid query indices
    cls_map = {str(r["cik"]).zfill(10): r["deal_type"] for r in cls_df.to_dict(orient="records")}
    all_q = sorted([qi for qi in fo_peers if len(fo_peers[qi]) > 0])
    test_q = [qi for qi in all_q if sec_df.iloc[qi]["split"] == "test"]

    ranks: dict[str, dict[int, np.ndarray]] = {}
    for mname, fn in models_npz.items():
        d = np.load(CACHE_DIR / fn)
        dim = min(1024, d["sec_raw_q"].shape[1])
        ranks[mname] = topk_from_emb(d["sec_raw_q"][:, :dim], d["sec_raw_d"][:, :dim], all_q, k=10)
    ranks["ETNIC-3"] = topk_from_hp(hp_etnic_mat, all_q, k=10)
    ranks["TNIC-3"] = topk_from_hp(hp_tnic_mat, all_q, k=10)

    # Compute per-query NDCG@10
    scores: dict[str, dict[int, float]] = {
        m: {qi: ndcg_at_k(ranks[m][qi], fo_peers[qi], 10) for qi in all_q}
        for m in ranks
    }

    report: dict[str, Any] = {"counts": {}, "slices": {}}
    slices = {
        "test_all_pe_buyout": [qi for qi in test_q if cls_map.get(ciks[qi]) == "pe_buyout"],
        "test_all_strategic": [qi for qi in test_q if cls_map.get(ciks[qi]) == "strategic"],
        "test_hp_pe_buyout": [qi for qi in test_q if cls_map.get(ciks[qi]) == "pe_buyout" and qi in hp_etnic_cov],
        "test_hp_strategic": [qi for qi in test_q if cls_map.get(ciks[qi]) == "strategic" and qi in hp_etnic_cov],
        "all_hp_pe_buyout": [qi for qi in all_q if cls_map.get(ciks[qi]) == "pe_buyout" and qi in hp_etnic_cov],
        "all_hp_strategic": [qi for qi in all_q if cls_map.get(ciks[qi]) == "strategic" and qi in hp_etnic_cov],
    }

    print("\n=== PE Buyout vs. Strategic M&A Fairness Opinion NDCG@10 (1,024d) ===")
    for sname, qlist in slices.items():
        report["counts"][sname] = len(qlist)
        if not qlist:
            continue
        row_scores = {m: round(float(np.mean([scores[m][qi] for qi in qlist]) * 100), 2) for m in ranks}
        a_csn = np.array([scores["CompanySim-N"][qi] for qi in qlist])
        a_csq = np.array([scores["CompanySim-Q"][qi] for qi in qlist])
        a_et = np.array([scores["ETNIC-3"][qi] for qi in qlist])
        a_bn = np.array([scores["Base-N"][qi] for qi in qlist])
        a_tq = np.array([scores["TaxOnly-Q"][qi] for qi in qlist])
        a_bq = np.array([scores["Base-Q"][qi] for qi in qlist])
        report["slices"][sname] = {
            "n": len(qlist),
            "means": row_scores,
            "CompanySim-N_vs_ETNIC-3": paired_stats(a_csn, a_et),
            "CompanySim-Q_vs_ETNIC-3": paired_stats(a_csq, a_et),
            "CompanySim-N_vs_Base-N": paired_stats(a_csn, a_bn),
            "TaxOnly-Q_vs_Base-Q": paired_stats(a_tq, a_bq),
        }
        print(f"\n[{sname}] N={len(qlist)}:")
        print("  Means:", row_scores)
        print("  CompanySim-N vs ETNIC-3:", report["slices"][sname]["CompanySim-N_vs_ETNIC-3"])
        print("  CompanySim-Q vs ETNIC-3:", report["slices"][sname]["CompanySim-Q_vs_ETNIC-3"])
        print("  TaxOnly-Q vs Base-Q:    ", report["slices"][sname]["TaxOnly-Q_vs_Base-Q"])

    # Save sample test PE buyouts for inspection
    test_pe_examples = []
    for qi in slices["test_all_pe_buyout"]:
        r = done[ciks[qi]]
        test_pe_examples.append({
            "cik": ciks[qi], "name": r["name"], "sic4": r["sic4"], "filing_date": r["filing_date"],
            "sponsor": r["acquirer_or_sponsor"], "advisor": r["advisor"], "has_sc13e3": r["has_sc13e3"],
            "n_peers_in_10k": len(fo_peers[qi]),
            "ndcg_CompanySimN": round(scores["CompanySim-N"][qi] * 100, 1),
            "ndcg_CompanySimQ": round(scores["CompanySim-Q"][qi] * 100, 1),
            "ndcg_ETNIC3": round(scores["ETNIC-3"][qi] * 100, 1),
        })
    report["test_pe_buyout_examples"] = sorted(test_pe_examples, key=lambda x: -x["ndcg_CompanySimN"])

    (OUT_DIR / "pe_lbo_fairness_slice.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nSaved {OUT_DIR / 'pe_lbo_fairness_slice.json'} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
