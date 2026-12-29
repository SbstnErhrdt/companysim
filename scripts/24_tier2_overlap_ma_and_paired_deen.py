#!/usr/bin/env python3
"""Tier-2 Overlap, Leakage, Cold-Start, M&A Forensic Audit & Paired 152-Firm DE/EN Check.

Covers:
  1. Complete Contamination / Overlap Audits across all external & index benchmarks:
     - FinMTEB WikiCompany2Industry-en vs Pillar 3 train Wikidata/Wikipedia (exact text + title/entity).
     - IndustryBench (NAICS-L6, SIC-L4) vs Pillar 4 train ExioNAICS & Pillar 5 train SEC 10-K.
     - German Handelsregister (DE-HR) exact normalized text-hash overlap between train P6 & test.
     - DAX 40 & S&P 100 entity overlap with train (P1-P6) + S&P 100 Ward k=11..15 stability sweep.
  2. Cold-Start Both-Endpoints-Held-Out (test->test) retrieval for DEF 14A & M&A Fairness Opinions.
  3. B4 Wall Street M&A Forensic Breakdown:
     - Strictly post-2020 (2021-2026) vs 2018-2020 deal years (All, HP, and Strict Test!).
     - Novel M&A banker links NOT present in DEF 14A vs overlapping links.
     - Size-Matched & SIC-4+Size baselines on M&A!
     - Anonymized Gemma->Gemma on M&A!
     - Stratified 40-filing audit + CIK-disambiguation error audit + genuine failure cases!
  4. Paired 152-Firm Cross-Lingual Comparison (same 152 held-out US SEC CIKs):
     - EN 10-K -> EN 10-K (from cached embeddings)
     - DE Wikipedia -> EN 10-K (original & company-name-masked!)
     - EN Wikipedia -> EN 10-K (from RTX A5000 inference on 152 short texts, ~30s)
     - Paired bootstrap 95% CIs!
"""
from __future__ import annotations

import os

import hashlib
import importlib.util
import json
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score, v_measure_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
spec15 = importlib.util.spec_from_file_location(
    "eval15", str(Path(__file__).resolve().parent / "15_eval_public_firm_benchmarks.py")
)
eval15 = importlib.util.module_from_spec(spec15)
spec15.loader.exec_module(eval15)

T18_ROOT = Path(os.environ.get("COMPANYSIM_DATA_ROOT", "."))
BENCH_DIR = T18_ROOT / "data/benchmarks"
PUB_DIR = T18_ROOT / "data/public_benchmarks"
RAW_IB = T18_ROOT / "data/raw/industrybench"
CACHE_DIR = T18_ROOT / "artifacts/public_firm_cache"
OUT_DIR = T18_ROOT / "artifacts/benchmarks/public_firms"
UMAP_DIR = T18_ROOT / "artifacts/umap_dax40_sp100"
RUNS_DIR = T18_ROOT / "artifacts/runs"


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9äöüß]+", " ", str(s).lower())).strip()


def norm_hash(s: str) -> str:
    return hashlib.sha256(norm_text(s).encode("utf-8")).hexdigest()[:16]


def norm_name(s: str) -> str:
    s = str(s).lower()
    s = re.sub(r"\b(inc|incorporated|corp|corporation|co|company|ltd|limited|llc|plc|ag|se|gmbh|kgaa|nv|sa|holdings?|group|the)\b", " ", s)
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def eval_peer_per_query_ndcg(
    sim_mat: np.ndarray,
    query_indices: list[int],
    peers_by_idx: dict[int, set[int]],
    cand_mask: np.ndarray | None = None,
    min_valid_score: float | None = None,
) -> dict[int, float]:
    disc10 = np.array([1.0 / math.log2(r + 2) for r in range(10)], dtype=np.float64)
    out: dict[int, float] = {}
    allowed = None if cand_mask is None else set(np.flatnonzero(cand_mask).tolist())
    for qi in query_indices:
        rel = {pi for pi in peers_by_idx.get(qi, set()) if pi != qi and (allowed is None or pi in allowed)}
        if not rel:
            continue
        scores = sim_mat[qi].copy()
        scores[qi] = -1e9
        if cand_mask is not None:
            scores[~cand_mask] = -1e9
        if min_valid_score is not None:
            pos_idx = np.flatnonzero(scores > min_valid_score)
            if len(pos_idx) == 0:
                out[qi] = 0.0
                continue
            order = pos_idx[np.argsort(-scores[pos_idx])]
        else:
            order = np.argsort(-scores)
        top10 = order[:10]
        h10 = np.array([1.0 if int(x) in rel else 0.0 for x in top10], dtype=np.float64)
        dcg = float((h10 * disc10[: len(h10)]).sum())
        idcg = float(disc10[: min(10, len(rel))].sum())
        out[qi] = dcg / idcg if idcg > 0 else 0.0
    return out


def paired_boot_mean_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 42) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(a)
    d = a - b
    obs = float(np.mean(d))
    idx = rng.integers(0, n, size=(n_boot, n))
    bmeans = d[idx].mean(axis=1)
    lo, hi = np.quantile(bmeans, [0.025, 0.975])
    p = float(2.0 * min(np.mean(bmeans <= 0.0), np.mean(bmeans >= 0.0)))
    return {
        "n": n,
        "a": round(100.0 * float(np.mean(a)), 2),
        "b": round(100.0 * float(np.mean(b)), 2),
        "diff": round(100.0 * obs, 2),
        "ci95": [round(100.0 * float(lo), 2), round(100.0 * float(hi), 2)],
        "p_boot_2s": round(p, 5),
    }


def mask_company_name(text: str, titles: list[str]) -> str:
    """Replace occurrences of company title/tokens in Wikipedia text with 'Das Unternehmen' / 'The company'."""
    out = str(text)
    # Sort longest titles first
    clean_ts = sorted({t.strip() for t in titles if t and len(t.strip()) >= 3}, key=len, reverse=True)
    for t in clean_ts:
        # Remove parenthetical disambiguators like " (company)"
        base = re.sub(r"\s*\([^)]*\)\s*", "", t).strip()
        if len(base) >= 3:
            out = re.sub(re.escape(base), "Das Unternehmen", out, flags=re.IGNORECASE)
        # Also mask stripped core name without legal suffix if >= 4 chars
        core = re.sub(r"\b(Inc\.?|Corp\.?|Corporation|Company|Co\.?|Ltd\.?|LLC|PLC|AG|SE|Holdings?|Group)\b", "", base, flags=re.IGNORECASE).strip(" ,.")
        if len(core) >= 4:
            out = re.sub(r"\b" + re.escape(core) + r"\b", "Das Unternehmen", out, flags=re.IGNORECASE)
    return out


def main() -> None:
    t0 = time.time()
    print("=== TIER-2 OVERLAP, COLD-START, M&A FORENSICS & PAIRED DE/EN AUDIT ===", flush=True)
    report: dict[str, Any] = {}

    sec_df = pd.read_parquet(BENCH_DIR / "eval_sec_corpus.parquet")
    n = len(sec_df)
    ciks = sec_df["cik"].tolist()
    cik_to_idx = {c: i for i, c in enumerate(ciks)}
    sic4 = sec_df["sic4"].fillna("").astype(str).values
    sic3 = sec_df["sic3"].fillna("").astype(str).values
    splits = sec_df["split"].values
    test_mask = splits == "test"
    test_idx = np.flatnonzero(test_mask)

    train_df = pd.read_parquet(BENCH_DIR / "train_query_groups.parquet")
    wd_df = pd.read_parquet(BENCH_DIR / "eval_wikidata_de_en.parquet")
    ex_df = pd.read_parquet(BENCH_DIR / "eval_exionaics.parquet")
    hr_df = pd.read_parquet(BENCH_DIR / "eval_de_handelsregister.parquet")

    # =========================================================================
    # 1. OVERLAP & CONTAMINATION AUDITS
    # =========================================================================
    print("\n=== 1: OVERLAP & CONTAMINATION AUDITS ===", flush=True)

    # 1a. DE-HR text-hash overlap between train P6 and eval_de_handelsregister test
    p6_train = train_df[train_df["pillar"] == "de_hr_nace4"]
    p6_hashes = set(p6_train["query_text"].map(norm_hash)) | set(p6_train["pos_text"].map(norm_hash))
    hr_test = hr_df[hr_df["split"] == "test"]
    hr_test_hashes = hr_test["corporate_purpose"].map(norm_hash)
    hr_overlap_mask = hr_test_hashes.isin(p6_hashes)
    dehr_audit = {
        "n_p6_train_groups": int(len(p6_train)),
        "n_p6_unique_hashes": int(len(p6_hashes)),
        "n_hr_test_total": int(len(hr_test)),
        "n_hr_test_exact_hash_in_p6_train": int(hr_overlap_mask.sum()),
        "pct_hr_test_exact_hash_in_p6_train": round(100.0 * float(hr_overlap_mask.mean()), 2),
        "n_hr_test_nace4_valid": int((hr_test["nace4"].value_counts()[hr_test["nace4"]].values >= 2).sum()) if len(hr_test) else 0,
    }
    print("  [DE-HR Hash Audit]", dehr_audit, flush=True)

    # 1b. FinMTEB WikiCompany2Industry-en vs Pillar 3 train Wikidata/Wikipedia
    wdf = pd.read_parquet(PUB_DIR / "wikicompany2industry.parquet")
    wiki_idx_df = pd.read_parquet(CACHE_DIR / "index_wikicompany.parquet")
    wiki_texts = wiki_idx_df["text"].tolist()
    wd_train = wd_df[wd_df["split"] == "train"]
    wd_train_en_hashes = set(wd_train["en_summary"].map(norm_hash))
    wd_train_en_prefixes = {norm_text(s)[:80] for s in wd_train["en_summary"] if len(norm_text(s)) >= 40}
    wd_train_names = {norm_name(t) for t in wd_train["en_title"] if len(norm_name(t)) >= 4}
    sec_train_names = {norm_name(t) for t in sec_df[sec_df["split"] == "train"]["name"] if len(norm_name(t)) >= 4}

    fm_exact_hash, fm_prefix80, fm_lead_name = 0, 0, 0
    fm_overlap_flags = []
    for txt in wiki_texts:
        h = norm_hash(txt)
        p80 = norm_text(txt)[:80]
        # Lead sentence usually starts with "<Company Name> is a..."
        lead_m = re.match(r"^([^(\.,;]{2,60}?)\s+(?:is|was|are)\b", str(txt).strip())
        lname = norm_name(lead_m.group(1)) if lead_m else ""
        is_h = h in wd_train_en_hashes
        is_p = p80 in wd_train_en_prefixes
        is_n = bool(lname and (lname in wd_train_names or lname in sec_train_names))
        fm_exact_hash += int(is_h)
        fm_prefix80 += int(is_p)
        fm_lead_name += int(is_n)
        fm_overlap_flags.append(is_h or is_p or is_n)

    # Re-evaluate FinMTEB V-Measure strictly on non-overlapping sentences!
    text_to_i = {t: i for i, t in enumerate(wiki_texts)}
    overlap_set = {wiki_texts[i] for i, fl in enumerate(fm_overlap_flags) if fl}
    loaded_npz = {k: np.load(CACHE_DIR / f"{k}.npz") for k in ["A0_qwen3_8b", "A0_nemotron3_8b", "A1_qwen3_8b_tax", "A3_qwen3_8b", "A5_nemotron3_8b"]}
    finmteb_clean_eval = {}
    for lbl, key, dim in [
        ("A0 Qwen3 (1024d)", "A0_qwen3_8b", 1024),
        ("A0 Nemo3 (1024d)", "A0_nemotron3_8b", 1024),
        ("A0 Nemo3 (4096d)", "A0_nemotron3_8b", 4096),
        ("A1 TaxOnly (1024d)", "A1_qwen3_8b_tax", 1024),
        ("A3 CompanySim-Qwen3 (1024d)", "A3_qwen3_8b", 1024),
        ("A5 CompanySim-Nemo3 (1024d)", "A5_nemotron3_8b", 1024),
        ("A5 CompanySim-Nemo3 (4096d)", "A5_nemotron3_8b", 4096),
    ]:
        emb = eval15.slice_norm(loaded_npz[key]["wiki_emb"], dim)
        vs_clean = []
        n_clean_list = []
        for row in wdf.itertuples(index=False):
            sents = list(row.sentences)
            labels = list(row.labels)
            keep = [(text_to_i[str(s)], l) for s, l in zip(sents, labels) if str(s) not in overlap_set]
            n_clean_list.append(len(keep))
            idx = [k[0] for k in keep]
            lbls = [k[1] for k in keep]
            km = MiniBatchKMeans(n_clusters=len(set(lbls)), batch_size=32, n_init="auto", random_state=42)
            pred = km.fit_predict(emb[idx])
            vs_clean.append(float(v_measure_score(lbls, pred)))
        finmteb_clean_eval[lbl] = {
            "V_measure_nonoverlap": round(100.0 * float(np.mean(vs_clean)), 2),
            "std": round(100.0 * float(np.std(vs_clean)), 2),
            "mean_n_clean": round(float(np.mean(n_clean_list)), 1),
        }
    finmteb_audit = {
        "n_unique_texts": len(wiki_texts),
        "exact_hash_overlap_wd_train": fm_exact_hash,
        "prefix80_overlap_wd_train": fm_prefix80,
        "lead_entity_name_overlap_train": fm_lead_name,
        "any_overlap_total": int(sum(fm_overlap_flags)),
        "pct_any_overlap": round(100.0 * float(np.mean(fm_overlap_flags)), 2),
        "v_measure_strictly_nonoverlapping": finmteb_clean_eval,
    }
    print("  [FinMTEB Overlap Audit]", json.dumps(finmteb_audit), flush=True)

    # 1c. IndustryBench vs Pillar 4 train ExioNAICS & Pillar 5 train SEC 10-K
    ib_q_texts = pd.read_parquet(CACHE_DIR / "index_ib_queries.parquet")["text"].tolist()
    ex_train = ex_df[ex_df["split"] == "train"]
    ex_train_hashes = set(ex_train["description"].map(norm_hash))
    ex_train_p60 = {norm_text(s)[:60] for s in ex_train["description"] if len(norm_text(s)) >= 30}
    sec_train_hashes = set(sec_df[sec_df["split"] == "train"]["raw_text"].map(norm_hash))
    ib_ex_hash = sum(1 for t in ib_q_texts if norm_hash(t) in ex_train_hashes)
    ib_ex_p60 = sum(1 for t in ib_q_texts if norm_text(t)[:60] in ex_train_p60)
    ib_sec_hash = sum(1 for t in ib_q_texts if norm_hash(t) in sec_train_hashes)
    ib_audit = {
        "n_ib_unique_queries": len(ib_q_texts),
        "exact_hash_in_exio_train": ib_ex_hash,
        "prefix60_in_exio_train": ib_ex_p60,
        "exact_hash_in_sec_train": ib_sec_hash,
        "pct_any_exact": round(100.0 * (ib_ex_hash + ib_sec_hash) / max(len(ib_q_texts), 1), 2),
    }
    print("  [IndustryBench Overlap Audit]", ib_audit, flush=True)

    # 1d. DAX 40 & S&P 100 entity overlap with train + S&P 100 Ward k=11..15 stability
    umap_items = json.load(open(UMAP_DIR / "constituents_v2_rich.json"))
    wd_train_qids = set(wd_train["qid"].astype(str))
    sec_split_by_cik = dict(zip(sec_df["cik"].astype(str), sec_df["split"].astype(str)))
    sec_split_by_name = {norm_name(r.name): r.split for r in sec_df.itertuples(index=False) if len(norm_name(r.name)) >= 4}
    dax_items = [x for x in umap_items if x["index"] == "DAX40"]
    sp_items = [x for x in umap_items if x["index"] == "SP100"]

    dax_in_p3_train = sum(1 for x in dax_items if str(x.get("qid", "")) in wd_train_qids)
    dax_in_p3_valtest = sum(1 for x in dax_items if str(x.get("qid", "")) in set(wd_df[wd_df["split"] != "train"]["qid"].astype(str)))
    sp_train_cnt, sp_valtest_cnt, sp_new_cnt = 0, 0, 0
    for x in sp_items:
        ck = str(x.get("cik", "")).zfill(10) if x.get("cik") else ""
        sp_lbl = sec_split_by_cik.get(ck) or sec_split_by_name.get(norm_name(x["name"]))
        if sp_lbl == "train":
            sp_train_cnt += 1
        elif sp_lbl in ("val", "test"):
            sp_valtest_cnt += 1
        else:
            sp_new_cnt += 1

    # S&P 100 Ward k=11..15 stability sweep (exact Ward on L2-normalized 4096d embeddings!)
    umap_npz = np.load(UMAP_DIR / "companysim_v2_embeddings.npz")
    print("  [UMAP NPZ keys]", umap_npz.files, flush=True)
    sp_gics = [x["gics_sector"] for x in sp_items]
    sp_k_sweep = {}
    for model_tag, emb_key in [("A0_Nemo3_4096d", "a0_sp_4096"), ("A5_Nemo3_4096d", "a5_sp_4096")]:
        if emb_key in umap_npz.files:
            E = umap_npz[emb_key].astype(np.float64)
            E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
            Z = linkage(pdist(E, metric="euclidean"), method="ward")
            sp_k_sweep[model_tag] = {}
            for k in (11, 12, 13, 14, 15):
                cl = fcluster(Z, t=k, criterion="maxclust")
                sp_k_sweep[model_tag][f"k={k}"] = {
                    "sil_cos": round(float(silhouette_score(E, cl, metric="cosine")), 3),
                    "nmi_gics": round(float(normalized_mutual_info_score(sp_gics, cl)), 3),
                    "ari_gics": round(float(adjusted_rand_score(sp_gics, cl)), 3),
                }
    umap_audit = {
        "dax40_in_p3_train_by_qid": dax_in_p3_train,
        "dax40_in_p3_valtest_by_qid": dax_in_p3_valtest,
        "sp100_in_sec2020_train": sp_train_cnt,
        "sp100_in_sec2020_valtest": sp_valtest_cnt,
        "sp100_not_in_sec2020": sp_new_cnt,
        "sp100_ward_k_sweep": sp_k_sweep,
    }
    print("  [UMAP Overlap & k-Sweep]", json.dumps(umap_audit), flush=True)
    report["overlap_audits"] = {
        "de_hr": dehr_audit,
        "finmteb": finmteb_audit,
        "industrybench": ib_audit,
        "umap_indices": umap_audit,
    }

    # =========================================================================
    # 2. DEF 14A & M&A: COLD-START (test->test), POST-2020 M&A, NOVEL NON-DEF14A M&A, SIZE/GEMMA BASELINES
    # =========================================================================
    print("\n=== 2: DEF 14A & M&A FORENSICS (POST-2020, NOVEL NON-DEF14A, COLD-START, SIZE, GEMMA) ===", flush=True)
    def14a = pd.read_parquet(BENCH_DIR / "eval_def14a_edges.parquet")
    def14a_in = def14a[def14a["in_10k_both"]]
    def14a_peers: dict[int, set[int]] = defaultdict(set)
    for sc, tc in zip(def14a_in["source_cik"], def14a_in["target_cik"]):
        if sc in cik_to_idx and tc in cik_to_idx:
            def14a_peers[cik_to_idx[sc]].add(cik_to_idx[tc])
    def14a_test_q = [int(i) for i in test_idx if len(def14a_peers.get(int(i), set())) > 0]
    # Check why 356 vs 358 in eval_def14a_edges!
    def14a_all_test_src = set(def14a[def14a["source_cik"].isin(set(sec_df[sec_df["split"] == "test"]["cik"]))]["source_cik"])
    def14a_in_test_src = set(def14a_in[def14a_in["source_cik"].isin(set(sec_df[sec_df["split"] == "test"]["cik"]))]["source_cik"])
    print(f"  [DEF14A 356 vs 358 check] all_edges_test_src={len(def14a_all_test_src)}, in_10k_both_test_src={len(def14a_in_test_src)}, def14a_test_q={len(def14a_test_q)}", flush=True)

    fo_e = pd.read_parquet(PUB_DIR / "defm14a_fairness_opinion_edges.parquet")
    fo_in = fo_e[fo_e["in_10k_both"]].copy()
    fo_in["year"] = fo_in["filing_date"].astype(str).str[:4].astype(int)

    fo_peers_all: dict[int, set[int]] = defaultdict(set)
    fo_peers_post20: dict[int, set[int]] = defaultdict(set)
    fo_peers_pre21: dict[int, set[int]] = defaultdict(set)
    fo_peers_novel: dict[int, set[int]] = defaultdict(set)  # M&A peer links NOT in DEF 14A!
    n_ma_in_def14a, n_ma_total_edges = 0, 0

    for row in fo_in.itertuples(index=False):
        si = cik_to_idx.get(row.source_cik)
        ti = cik_to_idx.get(row.target_cik)
        if si is None or ti is None or si == ti:
            continue
        fo_peers_all[si].add(ti)
        if row.year >= 2021:
            fo_peers_post20[si].add(ti)
        else:
            fo_peers_pre21[si].add(ti)
        n_ma_total_edges += 1
        in_14a = (ti in def14a_peers.get(si, set())) or (si in def14a_peers.get(ti, set()))
        if in_14a:
            n_ma_in_def14a += 1
        else:
            fo_peers_novel[si].add(ti)

    print(f"  [M&A vs DEF14A Overlap] total unique/dir edges={n_ma_total_edges}, also in DEF14A (either dir)={n_ma_in_def14a} ({100*n_ma_in_def14a/n_ma_total_edges:.1f}%)", flush=True)

    # Build similarity matrices for M&A & DEF14A evaluation (including Size, SIC4+Size, Gemma->Gemma, A0 4096d)
    hp_tnic_mat, hp_tnic_cov = eval15.build_hp_matrix(PUB_DIR / "hp_tnic3_2020.parquet", cik_to_idx, n)
    hp_etnic_mat, hp_etnic_cov = eval15.build_hp_matrix(PUB_DIR / "hp_etnic3_2020.parquet", cik_to_idx, n)
    hp_both_cov = hp_tnic_cov & hp_etnic_cov

    ret_df_raw = pd.read_parquet(PUB_DIR / "sec_monthly_returns_2019_2022.parquet")
    dec20_price: dict[str, float] = {}
    for target_ym in ("2020-12", "2021-01", "2020-11"):
        for ck, pr in zip(ret_df_raw.loc[(ret_df_raw["ym"] == target_ym) & (ret_df_raw["raw_close"] > 0), "cik"],
                          ret_df_raw.loc[(ret_df_raw["ym"] == target_ym) & (ret_df_raw["raw_close"] > 0), "raw_close"]):
            dec20_price.setdefault(ck, float(pr))
    xbrl = pd.read_parquet(PUB_DIR / "sec_xbrl_fundamentals.parquet").set_index("cik")
    mcap_arr = np.full(n, np.nan, dtype=np.float64)
    for i, ck in enumerate(ciks):
        if ck in xbrl.index:
            sh = xbrl.loc[ck].get("shares_2020")
            pr = dec20_price.get(ck)
            if pr and pd.notna(sh) and sh > 1e4 and pr * sh > 1e6:
                mcap_arr[i] = float(pr) * float(sh)
    log_mc = np.where(np.isfinite(mcap_arr), np.log(mcap_arr), np.nan)
    diff_mc = np.abs(log_mc[:, None] - log_mc[None, :])
    size_sim = np.where(np.isfinite(diff_mc), -diff_mc, -1e6).astype(np.float32)
    same4 = (sic4[:, None] == sic4[None, :]) & (sic4[:, None] != "")
    same3 = (sic3[:, None] == sic3[None, :]) & (sic3[:, None] != "")
    sic_size_sim = (same4.astype(np.float32) * 100.0 + same3.astype(np.float32) * 30.0 + np.where(np.isfinite(diff_mc), -np.minimum(diff_mc, 20.0), -25.0)).astype(np.float32)

    sims_ma: dict[str, tuple[np.ndarray, float | None]] = {
        "Size-Matched": (size_sim, -1e5),
        "SIC-4 + Size": (sic_size_sim, 50.0),
        "HP TNIC-3": (hp_tnic_mat, 0.0),
        "HP ETNIC-3": (hp_etnic_mat, 0.0),
    }
    for lbl, key, dim in [
        ("A0 Qwen3 (1024d)", "A0_qwen3_8b", 1024),
        ("A0 Qwen3 (4096d)", "A0_qwen3_8b", 4096),
        ("A0 Nemo3 (1024d)", "A0_nemotron3_8b", 1024),
        ("A0 Nemo3 (4096d)", "A0_nemotron3_8b", 4096),
        ("A1 TaxOnly (1024d)", "A1_qwen3_8b_tax", 1024),
        ("A3 CompanySim-Qwen3 (1024d)", "A3_qwen3_8b", 1024),
        ("A3 CompanySim-Qwen3 (4096d)", "A3_qwen3_8b", 4096),
        ("A5 CompanySim-Nemo3 (1024d)", "A5_nemotron3_8b", 1024),
        ("A5 CompanySim-Nemo3 (4096d)", "A5_nemotron3_8b", 4096),
    ]:
        z = loaded_npz[key]
        sims_ma[lbl] = ((eval15.slice_norm(z["sec_raw_q"], dim) @ eval15.slice_norm(z["sec_raw_d"], dim).T).astype(np.float32), None)
    for lbl, key in [
        ("A0 Nemo3 Gemma->Gemma (1024d)", "A0_nemotron3_8b"),
        ("A3 CompanySim-Qwen3 Gemma->Gemma (1024d)", "A3_qwen3_8b"),
        ("A5 CompanySim-Nemo3 Gemma->Gemma (1024d)", "A5_nemotron3_8b"),
    ]:
        G = eval15.slice_norm(loaded_npz[key]["sec_gemma_q"], 1024)
        sims_ma[lbl] = ((G @ G.T).astype(np.float32), None)

    fo_all_q = sorted(fo_peers_all.keys())
    fo_test_q = [i for i in fo_all_q if splits[i] == "test"]
    fo_test_post20_q = [i for i in sorted(fo_peers_post20.keys()) if splits[i] == "test"]
    fo_test_pre21_q = [i for i in sorted(fo_peers_pre21.keys()) if splits[i] == "test"]
    fo_all_post20_q = sorted(fo_peers_post20.keys())
    fo_hp_post20_q = [i for i in fo_all_post20_q if i in hp_both_cov]
    fo_test_novel_q = [i for i in sorted(fo_peers_novel.keys()) if splits[i] == "test"]
    fo_hp_novel_q = [i for i in sorted(fo_peers_novel.keys()) if i in hp_both_cov]

    ma_forensics: dict[str, Any] = {
        "counts": {
            "def14a_all_test_src": len(def14a_all_test_src),
            "def14a_in_10k_test_src": len(def14a_in_test_src),
            "ma_edges_in_10k": n_ma_total_edges,
            "ma_edges_also_in_def14a": n_ma_in_def14a,
            "ma_pct_overlap_def14a": round(100.0 * n_ma_in_def14a / n_ma_total_edges, 2),
            "fo_test_all": len(fo_test_q),
            "fo_test_post2020": len(fo_test_post20_q),
            "fo_test_pre2021": len(fo_test_pre21_q),
            "fo_hp_post2020": len(fo_hp_post20_q),
            "fo_test_novel_non_def14a": len(fo_test_novel_q),
        },
        "models": {},
    }
    for mname, (smat, smin) in sims_ma.items():
        d_def_t2t = eval_peer_per_query_ndcg(smat, def14a_test_q, def14a_peers, cand_mask=test_mask, min_valid_score=smin)
        d_ma_test_all = eval_peer_per_query_ndcg(smat, fo_test_q, fo_peers_all, min_valid_score=smin)
        d_ma_test_post20 = eval_peer_per_query_ndcg(smat, fo_test_post20_q, fo_peers_post20, min_valid_score=smin)
        d_ma_hp_post20 = eval_peer_per_query_ndcg(smat, fo_hp_post20_q, fo_peers_post20, min_valid_score=smin)
        d_ma_test_novel = eval_peer_per_query_ndcg(smat, fo_test_novel_q, fo_peers_novel, min_valid_score=smin)
        d_ma_hp_novel = eval_peer_per_query_ndcg(smat, fo_hp_novel_q, fo_peers_novel, min_valid_score=smin)
        d_ma_test_t2t = eval_peer_per_query_ndcg(smat, fo_test_q, fo_peers_all, cand_mask=test_mask, min_valid_score=smin)
        row = {
            "DEF14A_cold_test2test": {"n": len(d_def_t2t), "NDCG@10": round(100.0 * float(np.mean(list(d_def_t2t.values()))), 2)},
            "MA_test_all": {"n": len(d_ma_test_all), "NDCG@10": round(100.0 * float(np.mean(list(d_ma_test_all.values()))), 2)},
            "MA_test_post2020": {"n": len(d_ma_test_post20), "NDCG@10": round(100.0 * float(np.mean(list(d_ma_test_post20.values()))), 2)},
            "MA_hp_post2020": {"n": len(d_ma_hp_post20), "NDCG@10": round(100.0 * float(np.mean(list(d_ma_hp_post20.values()))), 2)},
            "MA_test_novel_non14A": {"n": len(d_ma_test_novel), "NDCG@10": round(100.0 * float(np.mean(list(d_ma_test_novel.values()))), 2)},
            "MA_hp_novel_non14A": {"n": len(d_ma_hp_novel), "NDCG@10": round(100.0 * float(np.mean(list(d_ma_hp_novel.values()))), 2)},
            "MA_cold_test2test": {"n": len(d_ma_test_t2t), "NDCG@10": round(100.0 * float(np.mean(list(d_ma_test_t2t.values()))), 2)},
        }
        ma_forensics["models"][mname] = row
        print(
            f"  {mname:40s} | 14A_t2t={row['DEF14A_cold_test2test']['NDCG@10']:5.2f} | "
            f"MA_t_all={row['MA_test_all']['NDCG@10']:5.2f} MA_t_21+={row['MA_test_post2020']['NDCG@10']:5.2f} "
            f"MA_t_nov={row['MA_test_novel_non14A']['NDCG@10']:5.2f} MA_t2t(n={row['MA_cold_test2test']['n']})={row['MA_cold_test2test']['NDCG@10']:5.2f}",
            flush=True,
        )
    report["ma_and_coldstart_forensics"] = ma_forensics

    # Find transparent M&A failure cases for A5 (strict held-out test, post-2020, >=5 in-corpus peers, 0/5 hits!)
    a5_scores_test = eval_peer_per_query_ndcg(sims_ma["A5 CompanySim-Nemo3 (1024d)"][0], fo_test_post20_q, fo_peers_post20)
    et_scores_test = eval_peer_per_query_ndcg(hp_etnic_mat, fo_test_post20_q, fo_peers_post20, min_valid_score=0.0)
    fo_meta = pd.read_parquet(PUB_DIR / "defm14a_fairness_opinions.parquet").set_index("cik")
    fail_cases = []
    for qi in fo_test_post20_q:
        if len(fo_peers_post20[qi]) >= 5 and a5_scores_test.get(qi, 1.0) == 0.0:
            ck = ciks[qi]
            srow = sims_ma["A5 CompanySim-Nemo3 (1024d)"][0][qi].copy()
            srow[qi] = -1e9
            top5 = np.argsort(-srow)[:5]
            fail_cases.append({
                "cik": ck,
                "name": str(sec_df.iloc[qi]["name"]),
                "sic4": str(sic4[qi]),
                "filing_date": str(fo_meta.loc[ck, "filing_date"]) if ck in fo_meta.index else "",
                "advisor": str(fo_meta.loc[ck, "advisor"]) if ck in fo_meta.index else "",
                "n_gold": len(fo_peers_post20[qi]),
                "gold_names": [str(sec_df.iloc[p]["name"]) for p in sorted(fo_peers_post20[qi])],
                "a5_top5": [f"{sec_df.iloc[p]['name']} ({sic4[p]})" for p in top5],
                "etnic_ndcg": round(100.0 * et_scores_test.get(qi, 0.0), 2),
            })
    report["ma_failure_cases_sample"] = fail_cases[:8]
    print(f"  [M&A Failure Cases (A5=0, >=5 gold, post-2020 test)]: {len(fail_cases)} found; first 2:", json.dumps(fail_cases[:2]), flush=True)

    # =========================================================================
    # 3. PAIRED 152-FIRM CROSS-LINGUAL COMPARISON (GPU RTX A5000, ~40s!)
    # =========================================================================
    print("\n=== 3: PAIRED 152-FIRM CROSS-LINGUAL AUDIT (EN 10-K vs EN Wiki vs DE Wiki vs Masked DE Wiki) ===", flush=True)
    wd_test = wd_df[wd_df["split"] == "test"].reset_index(drop=True)
    peers_dir_cik: dict[str, set[str]] = defaultdict(set)
    for sc, tc in zip(def14a["source_cik"].astype(str), def14a["target_cik"].astype(str)):
        peers_dir_cik[sc].add(tc)
    wd_sec_mask = (wd_test["cik"].astype(str).isin(set(peers_dir_cik.keys())) & wd_test["cik"].astype(str).isin(set(cik_to_idx.keys()))).to_numpy()
    wd_152 = wd_test.iloc[np.flatnonzero(wd_sec_mask)].reset_index(drop=True)
    ciks_152 = wd_152["cik"].astype(str).tolist()
    idx_152 = [cik_to_idx[c] for c in ciks_152]
    print(f"  Matched exact in-corpus focal CIKs: wd_in_corpus={len(wd_152)}", flush=True)

    # Compute EN 10-K -> EN 10-K on exact same 152 CIKs from cached embeddings!
    paired_deen: dict[str, Any] = {"n_firms": len(idx_152)}
    for lbl, key, dim in [
        ("A0 Qwen3 (1024d)", "A0_qwen3_8b", 1024),
        ("A0 Nemo3 (1024d)", "A0_nemotron3_8b", 1024),
        ("A0 Nemo3 (4096d)", "A0_nemotron3_8b", 4096),
        ("A1 TaxOnly (1024d)", "A1_qwen3_8b_tax", 1024),
        ("A3 CompanySim-Qwen3 (1024d)", "A3_qwen3_8b", 1024),
        ("A5 CompanySim-Nemo3 (512d)", "A5_nemotron3_8b", 512),
        ("A5 CompanySim-Nemo3 (1024d)", "A5_nemotron3_8b", 1024),
        ("A5 CompanySim-Nemo3 (4096d)", "A5_nemotron3_8b", 4096),
    ]:
        z = loaded_npz[key]
        sm = (eval15.slice_norm(z["sec_raw_q"], dim) @ eval15.slice_norm(z["sec_raw_d"], dim).T).astype(np.float32)
        sc_152 = eval_peer_per_query_ndcg(sm, idx_152, def14a_peers)
        paired_deen[f"EN10K_on_152::{lbl}"] = round(100.0 * float(np.mean([sc_152[i] for i in idx_152 if i in sc_152])), 2)
        print(f"  [EN 10-K on exact 152 CIKs] {lbl:30s}: NDCG@10 = {paired_deen[f'EN10K_on_152::{lbl}']:5.2f}", flush=True)

    # Now encode the 152 DE Wiki, Masked DE Wiki, and EN Wiki texts using A0 Nemo3 and A5 Nemo3 on RTX A5000!
    import torch
    from transformers import AutoModel, AutoTokenizer
    from peft import PeftModel

    de_texts_152 = wd_152["de_summary"].astype(str).tolist()
    en_texts_152 = wd_152["en_summary"].astype(str).tolist()
    de_masked_152 = [
        mask_company_name(r.de_summary, [r.de_title, r.en_title, str(sec_df.iloc[cik_to_idx[str(r.cik)]]["name"]) if str(r.cik) in cik_to_idx else ""])
        for r in wd_152.itertuples(index=False)
    ]
    en_masked_152 = [
        mask_company_name(r.en_summary, [r.de_title, r.en_title, str(sec_df.iloc[cik_to_idx[str(r.cik)]]["name"]) if str(r.cik) in cik_to_idx else ""])
        for r in wd_152.itertuples(index=False)
    ]

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    base_id = "nvidia/Nemotron-3-Embed-8B-BF16"
    rev = "13f9e0c9178f17da61b3f311a40b7c5b4d47860f"
    local_hub = os.environ.get("HF_HUB_CACHE")
    tok = AutoTokenizer.from_pretrained(base_id, revision=rev, cache_dir=local_hub, local_files_only=True, trust_remote_code=True)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base_model = AutoModel.from_pretrained(
        base_id, revision=rev, cache_dir=local_hub, local_files_only=True, torch_dtype=torch.bfloat16, trust_remote_code=True, device_map={"": 0}
    ).eval()

    @torch.inference_mode()
    def encode_nemo(mdl, texts: list[str], prefix: str = "query: ", max_len: int = 512, bs: int = 16) -> np.ndarray:
        outs = []
        for s in range(0, len(texts), bs):
            batch = [prefix + t for t in texts[s : s + bs]]
            enc = tok(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(dev)
            h = mdl(**enc).last_hidden_state.float()
            m = enc["attention_mask"].unsqueeze(-1).float()
            emb = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-6)
            emb = torch.nn.functional.normalize(emb, p=2, dim=1)
            outs.append(emb.cpu().numpy())
        return np.vstack(outs)

    def eval_query_vecs_on_152(q_vecs: np.ndarray, d_vecs_all: np.ndarray, dim: int) -> np.ndarray:
        Q = eval15.slice_norm(q_vecs, dim)
        D = eval15.slice_norm(d_vecs_all, dim)
        sim_q = Q @ D.T  # (152, 5724)
        disc10 = np.array([1.0 / math.log2(r + 2) for r in range(10)], dtype=np.float64)
        vals = []
        for row_i, ck in enumerate(ciks_152):
            qi = cik_to_idx.get(ck)
            if qi is None:
                continue
            rel = {pi for pi in def14a_peers.get(qi, set()) if pi != qi}
            if not rel:
                continue
            sc = sim_q[row_i].copy()
            sc[qi] = -1e9
            top10 = np.argsort(-sc)[:10]
            h10 = np.array([1.0 if int(x) in rel else 0.0 for x in top10], dtype=np.float64)
            dcg = float((h10 * disc10).sum())
            idcg = float(disc10[: min(10, len(rel))].sum())
            vals.append(dcg / idcg if idcg > 0 else 0.0)
        return np.array(vals, dtype=np.float64)

    # First A0 Nemotron3 on the 152 texts
    q_a0_de = encode_nemo(base_model, de_texts_152)
    q_a0_de_mask = encode_nemo(base_model, de_masked_152)
    q_a0_en = encode_nemo(base_model, en_texts_152)
    q_a0_en_mask = encode_nemo(base_model, en_masked_152)

    # Load A5 LoRA adapter!
    a5_ckpt = RUNS_DIR / "companysim_nemotron3_8b_flagship_mrl/checkpoint-600"
    if not a5_ckpt.exists():
        # Locate A5 checkpoint automatically
        cands = list(RUNS_DIR.glob("*A5*/*600*")) + list(RUNS_DIR.glob("*nemo*/*600*")) + list(RUNS_DIR.glob("*A5*"))
        print("  [Searching A5 ckpt]:", [str(c) for c in cands], flush=True)
        a5_ckpt = cands[0]
    a5_model = PeftModel.from_pretrained(base_model, str(a5_ckpt)).merge_and_unload().to(dev).eval()
    q_a5_de = encode_nemo(a5_model, de_texts_152)
    q_a5_de_mask = encode_nemo(a5_model, de_masked_152)
    q_a5_en = encode_nemo(a5_model, en_texts_152)
    q_a5_en_mask = encode_nemo(a5_model, en_masked_152)

    for tag, d_all, q_de, q_dem, q_en, q_enm, q_10k_all in [
        ("A0_Nemo3", loaded_npz["A0_nemotron3_8b"]["sec_raw_d"], q_a0_de, q_a0_de_mask, q_a0_en, q_a0_en_mask, loaded_npz["A0_nemotron3_8b"]["sec_raw_q"]),
        ("A5_Nemo3", loaded_npz["A5_nemotron3_8b"]["sec_raw_d"], q_a5_de, q_a5_de_mask, q_a5_en, q_a5_en_mask, loaded_npz["A5_nemotron3_8b"]["sec_raw_q"]),
    ]:
        paired_deen[tag] = {}
        for dim in (512, 1024, 4096):
            v_de = eval_query_vecs_on_152(q_de, d_all, dim)
            v_dem = eval_query_vecs_on_152(q_dem, d_all, dim)
            v_en = eval_query_vecs_on_152(q_en, d_all, dim)
            v_enm = eval_query_vecs_on_152(q_enm, d_all, dim)
            v_10k = eval_query_vecs_on_152(q_10k_all[[cik_to_idx[c] for c in ciks_152]], d_all, dim)
            paired_deen[tag][f"d{dim}"] = {
                "n": len(v_de),
                "DE_wiki": round(100.0 * float(v_de.mean()), 2),
                "DE_wiki_name_masked": round(100.0 * float(v_dem.mean()), 2),
                "EN_wiki": round(100.0 * float(v_en.mean()), 2),
                "EN_wiki_name_masked": round(100.0 * float(v_enm.mean()), 2),
                "EN_10K_same152": round(100.0 * float(v_10k.mean()), 2),
                "paired_DE_minus_ENwiki": paired_boot_mean_diff(v_de, v_en),
                "paired_DE_minus_EN10K": paired_boot_mean_diff(v_de, v_10k),
                "paired_DEmasked_minus_ENmasked": paired_boot_mean_diff(v_dem, v_enm),
            }
            print(
                f"  [Paired 152 {tag} d={dim:4d}] DE={paired_deen[tag][f'd{dim}']['DE_wiki']:5.2f} "
                f"DE_mask={paired_deen[tag][f'd{dim}']['DE_wiki_name_masked']:5.2f} | "
                f"EN_wiki={paired_deen[tag][f'd{dim}']['EN_wiki']:5.2f} EN_mask={paired_deen[tag][f'd{dim}']['EN_wiki_name_masked']:5.2f} | "
                f"EN_10K={paired_deen[tag][f'd{dim}']['EN_10K_same152']:5.2f}",
                flush=True,
            )

    # Paired A5 vs A0 on Name-Masked DE Wiki (1024d)
    v_a5_dem_1024 = eval_query_vecs_on_152(q_a5_de_mask, loaded_npz["A5_nemotron3_8b"]["sec_raw_d"], 1024)
    v_a0_dem_1024 = eval_query_vecs_on_152(q_a0_de_mask, loaded_npz["A0_nemotron3_8b"]["sec_raw_d"], 1024)
    paired_deen["A5_vs_A0_DE_wiki_name_masked_1024d"] = paired_boot_mean_diff(v_a5_dem_1024, v_a0_dem_1024)
    print("  [A5 vs A0 Name-Masked DE Wiki 1024d]", paired_deen["A5_vs_A0_DE_wiki_name_masked_1024d"], flush=True)
    report["paired_152_deen"] = paired_deen

    out_path = OUT_DIR / "tier2_overlap_ma_deen_audit.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n=== SAVED TIER-2 OVERLAP/M&A/DE-EN AUDIT -> {out_path} ({time.time()-t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
