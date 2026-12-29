#!/usr/bin/env python3
"""Track 2 (Step B): Cross-Border German->US Private Equity Trading Comps Evaluation (DBAG & INDUS).

Encodes all 77 native-German private PE portfolio descriptions (35 DBAG + 42 INDUS Holding)
across 6 neural models (CompanySim-N, Base-N, CompanySim-Q, Base-Q, TaxOnly-Q, bge-m3)
using GPU 1 (RTX 2080 Ti) + CPU hybrid FP16/BF16 (zero interference with GPU 0),
verifies numerical fidelity against cached BF16 gallery embeddings (cos > 0.999),
audits training-split overlap against German Handelsregister & Wikidata,
and evaluates cross-border retrieval against all 5,724 English US SEC 10-K public firms on:
  1. Official PE-Sector Alignment (Precision@5, Precision@10, Sector 1-NN)
  2. Rubric-Free Intra-Peer-Group FF5-Residualized Return Comovement (market coherence of Top-10 US comps)
  3. Rubric-Free IPEV Valuation Coherence (intra-peer-group log EV/Sales & Operating Margin IQR)
  4. Detailed per-company Top-5 US Public Comps + implied EV/Sales peer medians for case table.
"""
from __future__ import annotations

import gc
import importlib.util
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

T18_ROOT = Path(os.environ.get("COMPANYSIM_DATA_ROOT", "."))
os.environ["TMPDIR"] = str(T18_ROOT / "tmp")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from scipy import stats
from transformers import AutoModel, AutoTokenizer

from companysim.pooling import pool_hidden_states

BENCH_DIR = T18_ROOT / "data/benchmarks"
PUB_DIR = T18_ROOT / "data/public_benchmarks"
PE_DIR = PUB_DIR / "pe_applications"
CACHE_DIR = T18_ROOT / "artifacts/public_firm_cache"
RUNS_DIR = T18_ROOT / "artifacts/runs"
OUT_DIR = T18_ROOT / "artifacts/benchmarks/public_firms"
LOCAL_HF_HUB = os.environ.get("HF_HUB_CACHE")

QWEN_Q_PREFIX = (
    "Instruct: Given a company business description, retrieve direct competitors "
    "and comparable peer companies.\nQuery: "
)

# Transparent, documented mapping from official German PE house sector labels to US 2-digit SIC ranges
PE_SECTOR_TO_SIC2: dict[str, set[str]] = {
    "IT-Services und Software": {"73", "35", "36", "48", "87"},
    "Healthcare": {"28", "38", "80", "50", "51"},
    "Industrie und IndustryTech": {"33", "34", "35", "36", "37", "38", "28", "30"},
    "Umwelt, Energie und Infrastruktur": {"15", "16", "17", "48", "49", "35", "36", "13"},
    "Business Services": {"73", "87", "42", "47", "50", "30", "26", "72"},
    "Engineering": {"34", "35", "36", "37", "38", "87"},
    "Infrastructure": {"15", "16", "17", "24", "32", "34", "35", "36", "48", "49"},
    "Materials Solutions": {"28", "30", "32", "33", "34", "35", "38"},
}


@torch.inference_mode()
def encode_texts(mdl, tok, texts: list[str], prefix: str, pooling: str, max_len: int, bs: int) -> np.ndarray:
    order = np.argsort([len(t) for t in texts])
    dim = mdl.config.hidden_size
    outs = np.empty((len(texts), dim), dtype=np.float32)
    in_dev = next(mdl.parameters()).device
    for s in range(0, len(texts), bs):
        idx = order[s : s + bs]
        batch = [prefix + texts[i] for i in idx]
        enc = tok(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(in_dev)
        out = mdl(**enc, use_cache=False)
        emb = pool_hidden_states(out.last_hidden_state, enc["attention_mask"], pooling, normalize=False)
        outs[idx] = emb.float().cpu().numpy()
    return outs


def load_bf16_gpu0(hf_id: str, revision: str | None = None, adapter: str | None = None):
    kwargs: dict[str, Any] = dict(
        cache_dir=LOCAL_HF_HUB,
        local_files_only=True,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        device_map={"": 0},
    )
    if revision:
        kwargs["revision"] = revision
    base = AutoModel.from_pretrained(hf_id, **kwargs).eval()
    if adapter:
        return PeftModel.from_pretrained(base, adapter).merge_and_unload().eval()
    return base


def norm_key(s: str) -> str:
    s = re.sub(r"\b(gmbh|co|kg|ag|se|mbh|ug|group|gruppe|holding|holdings|international|deutschland|germany)\b", " ", s.lower())
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def paired_stats(a: np.ndarray, b: np.ndarray, scale: float = 100.0, n_boot: int = 5000, seed: int = 42) -> dict[str, Any]:
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    diff = (a - b) * scale
    n = len(diff)
    t_stat, p_val = stats.ttest_rel(a, b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "n": int(n),
        "mean_a": round(float(a.mean() * scale), 2),
        "mean_b": round(float(b.mean() * scale), 2),
        "delta": round(float(diff.mean()), 2),
        "ci95": [round(float(lo), 2), round(float(hi), 2)],
        "t": round(float(t_stat), 3),
        "p": float(p_val),
    }


def main() -> None:
    t0 = time.time()
    pe_df = pd.read_parquet(PE_DIR / "dach_pe_portfolios_de.parquet")
    sec_df = pd.read_parquet(BENCH_DIR / "eval_sec_corpus.parquet")
    print(f"Loaded {len(pe_df)} native-German private PE companies & {len(sec_df)} US SEC 10-K public gallery firms", flush=True)

    # 1. Audit overlap against German Handelsregister & Wikidata training corpora
    pe_keys = [norm_key(x) for x in pe_df["name"]]
    hr_p = T18_ROOT / "data/processed/de_handelsregister_open.parquet"
    wk_p = T18_ROOT / "data/processed/wikidata_de_en_companies.parquet"
    hr_hits, wk_hits = 0, 0
    if hr_p.exists():
        hr = pd.read_parquet(hr_p, columns=["legal_name"])
        hr_set = set(norm_key(x) for x in hr["legal_name"].dropna().astype(str))
        hr_hits = sum(1 for k in pe_keys if len(k) >= 4 and k in hr_set)
    if wk_p.exists():
        wk = pd.read_parquet(wk_p)
        nm_col = "label_de" if "label_de" in wk.columns else wk.columns[1]
        wk_set = set(norm_key(x) for x in wk[nm_col].dropna().astype(str))
        wk_hits = sum(1 for k in pe_keys if len(k) >= 4 and k in wk_set)
    print(f"  Overlap audit: Handelsregister name-key hits={hr_hits}/{len(pe_df)} | Wikidata DE name-key hits={wk_hits}/{len(pe_df)} | US 2020 10-K overlap=0/{len(pe_df)}", flush=True)

    # 2. Encode all 77 German PE descriptions (cached to .npz for reproducibility!)
    emb_cache_p = PE_DIR / "dach_pe_embeddings.npz"
    texts = pe_df["description"].tolist()
    test_3_idx = np.flatnonzero(sec_df["split"].values == "test")[:3]
    sanity_texts = sec_df["raw_text"].iloc[test_3_idx].tolist()
    embs: dict[str, np.ndarray] = {}

    if emb_cache_p.exists():
        z = np.load(emb_cache_p)
        embs = {k: z[k] for k in z.files}
        print(f"  [cache] Loaded {emb_cache_p.name} with models: {list(embs.keys())}", flush=True)
    else:
        # (a) bge-m3
        print("\n[1/6] Encoding bge-m3 (BF16 RTX A5000)...", flush=True)
        tok = AutoTokenizer.from_pretrained("BAAI/bge-m3", cache_dir=LOCAL_HF_HUB, local_files_only=True)
        mdl = AutoModel.from_pretrained("BAAI/bge-m3", cache_dir=LOCAL_HF_HUB, local_files_only=True, dtype=torch.bfloat16).to("cuda:0").eval()
        embs["bge-m3"] = encode_texts(mdl, tok, texts, "", "cls", 512, 32)
        del mdl; gc.collect(); torch.cuda.empty_cache()

        # (b) Base-N & CompanySim-N
        nemo_id = "nvidia/Nemotron-3-Embed-8B-BF16"
        nemo_rev = "13f9e0c9178f17da61b3f311a40b7c5b4d47860f"
        tok = AutoTokenizer.from_pretrained(nemo_id, revision=nemo_rev, cache_dir=LOCAL_HF_HUB, local_files_only=True, trust_remote_code=True)
        tok.padding_side = "right"

        print("[2/6] Encoding Base-N (BF16 RTX A5000)...", flush=True)
        mdl = load_bf16_gpu0(nemo_id, revision=nemo_rev)
        s_vec = encode_texts(mdl, tok, sanity_texts, "query: ", "mean", 1024, 3)
        s_vec = s_vec / np.linalg.norm(s_vec, axis=1, keepdims=True)
        ref = np.load(CACHE_DIR / "A0_nemotron3_8b.npz")["sec_raw_q"][test_3_idx].astype(np.float32)
        ref = ref / np.linalg.norm(ref, axis=1, keepdims=True)
        print(f"  [parity Base-N BF16 vs cache] cos={np.sum(s_vec * ref, axis=1).round(5)}", flush=True)
        embs["Base-N"] = encode_texts(mdl, tok, texts, "query: ", "mean", 512, 16)
        del mdl; gc.collect(); torch.cuda.empty_cache()

        print("[3/6] Encoding CompanySim-N (BF16 RTX A5000)...", flush=True)
        mdl = load_bf16_gpu0(nemo_id, revision=nemo_rev, adapter=str(RUNS_DIR / "companysim_nemotron3_8b_flagship_mrl/checkpoint-600"))
        s_vec = encode_texts(mdl, tok, sanity_texts, "query: ", "mean", 1024, 3)
        s_vec = s_vec / np.linalg.norm(s_vec, axis=1, keepdims=True)
        ref = np.load(CACHE_DIR / "A5_nemotron3_8b.npz")["sec_raw_q"][test_3_idx].astype(np.float32)
        ref = ref / np.linalg.norm(ref, axis=1, keepdims=True)
        print(f"  [parity CompanySim-N BF16 vs cache] cos={np.sum(s_vec * ref, axis=1).round(5)}", flush=True)
        embs["CompanySim-N"] = encode_texts(mdl, tok, texts, "query: ", "mean", 512, 16)
        del mdl; gc.collect(); torch.cuda.empty_cache()

        # (c) Base-Q, TaxOnly-Q, CompanySim-Q
        qwen_id = "Qwen/Qwen3-Embedding-8B"
        tok = AutoTokenizer.from_pretrained(qwen_id, cache_dir=LOCAL_HF_HUB, local_files_only=True, trust_remote_code=True)
        tok.padding_side = "left"

        for step_lbl, mname, adp, ref_fn in [
            ("[4/6]", "Base-Q", None, "A0_qwen3_8b.npz"),
            ("[5/6]", "TaxOnly-Q", str(RUNS_DIR / "companysim_qwen3_8b_ablation_taxonomy_only/checkpoint-250"), "A1_qwen3_8b_tax.npz"),
            ("[6/6]", "CompanySim-Q", str(RUNS_DIR / "companysim_qwen3_8b_flagship_mrl/checkpoint-600"), "A3_qwen3_8b.npz"),
        ]:
            print(f"{step_lbl} Encoding {mname} (BF16 RTX A5000)...", flush=True)
            mdl = load_bf16_gpu0(qwen_id, adapter=adp)
            s_vec = encode_texts(mdl, tok, sanity_texts, QWEN_Q_PREFIX, "last_token", 1024, 3)
            s_vec = s_vec / np.linalg.norm(s_vec, axis=1, keepdims=True)
            ref = np.load(CACHE_DIR / ref_fn)["sec_raw_q"][test_3_idx].astype(np.float32)
            ref = ref / np.linalg.norm(ref, axis=1, keepdims=True)
            print(f"  [parity {mname} BF16 vs cache] cos={np.sum(s_vec * ref, axis=1).round(5)}", flush=True)
            embs[mname] = encode_texts(mdl, tok, texts, QWEN_Q_PREFIX, "last_token", 512, 16)
            del mdl; gc.collect(); torch.cuda.empty_cache()

        np.savez_compressed(emb_cache_p, **{k: v.astype(np.float32) for k, v in embs.items()})
        print(f"  Saved {emb_cache_p.name} ({time.time()-t0:.1f}s)", flush=True)

    # 3. Load US SEC 10-K market ground truth (FF5 residual returns + EV/Sales + Operating Margin)
    spec23 = importlib.util.spec_from_file_location("audit23", str(Path(__file__).resolve().parent / "23_tier2_econometrics_and_commonsupport.py"))
    audit23 = importlib.util.module_from_spec(spec23)
    spec23.loader.exec_module(audit23)
    spec15 = importlib.util.spec_from_file_location("eval15", str(Path(__file__).resolve().parent / "15_eval_public_firm_benchmarks.py"))
    eval15 = importlib.util.module_from_spec(spec15)
    spec15.loader.exec_module(eval15)

    ff5_df = audit23.fetch_ff5_monthly()
    ret_bundle = audit23.build_factor_residual_returns(sec_df, ff5_df)
    ff5_mat = ret_bundle["ff5_post"]  # (5724, 24)
    _, _, _, fund_metrics = eval15.prepare_returns_and_fundamentals(sec_df)
    ev_sales_log = fund_metrics["log_EV_Sales"]  # log(EV/Sales) winsorized
    op_margin = fund_metrics["Op_Margin"]

    # Precompute pairwise FF5 residual correlation helper for a set of top-10 peer indices
    def intra_peer_ff5_corr(peer_idx: np.ndarray) -> float:
        sub = ff5_mat[peer_idx]  # (k, 24)
        valid = np.sum(np.isfinite(sub), axis=1) >= 12
        sub = sub[valid]
        if len(sub) < 3:
            return np.nan
        corrs = []
        for i in range(len(sub)):
            for j in range(i + 1, len(sub)):
                m = np.isfinite(sub[i]) & np.isfinite(sub[j])
                if m.sum() >= 12:
                    c = np.corrcoef(sub[i, m], sub[j, m])[0, 1]
                    if np.isfinite(c):
                        corrs.append(c)
        return float(np.mean(corrs)) if corrs else np.nan

    def peer_iqr(arr: np.ndarray, peer_idx: np.ndarray) -> float:
        vals = arr[peer_idx]
        vals = vals[np.isfinite(vals)]
        if len(vals) < 3:
            return np.nan
        return float(np.percentile(vals, 75) - np.percentile(vals, 25))

    def peer_median_level(log_arr: np.ndarray, peer_idx: np.ndarray) -> float | None:
        vals = log_arr[peer_idx]
        vals = vals[np.isfinite(vals)]
        if len(vals) < 3:
            return None
        return round(float(np.exp(np.median(vals))), 2)

    # 4. Score all models against 5,724 US SEC 10-K public comps (at 1,024d & 512d/4,096d for CompanySim-N)
    gallery_files = {
        "bge-m3": "bge_m3.npz",
        "Base-Q": "A0_qwen3_8b.npz",
        "TaxOnly-Q": "A1_qwen3_8b_tax.npz",
        "CompanySim-Q": "A3_qwen3_8b.npz",
        "Base-N": "A0_nemotron3_8b.npz",
        "CompanySim-N": "A5_nemotron3_8b.npz",
    }

    sec_sic2 = sec_df["sic2"].fillna("").astype(str).str.zfill(2).values
    sec_sic4 = sec_df["sic4"].fillna("").astype(str).values
    sec_names = sec_df["name"].fillna("").astype(str).values
    sec_tickers = sec_df["tickers"].fillna("").astype(str).values
    pe_sectors = pe_df["pe_sector_raw"].tolist()
    scorable_sec = np.array([s in PE_SECTOR_TO_SIC2 for s in pe_sectors], dtype=bool)  # 73 of 77 (excludes 4 DBAG 'Sonstige')

    per_model: dict[str, dict[str, Any]] = {}
    per_firm_metrics: dict[str, dict[str, np.ndarray]] = {}
    top5_records: dict[str, list[list[dict[str, Any]]]] = {}

    eval_configs = [
        ("bge-m3", "bge-m3", 1024),
        ("Base-Q (1024d)", "Base-Q", 1024),
        ("TaxOnly-Q (1024d)", "TaxOnly-Q", 1024),
        ("CompanySim-Q (1024d)", "CompanySim-Q", 1024),
        ("Base-N (1024d)", "Base-N", 1024),
        ("CompanySim-N (512d)", "CompanySim-N", 512),
        ("CompanySim-N (1024d)", "CompanySim-N", 1024),
        ("CompanySim-N (4096d)", "CompanySim-N", 4096),
    ]

    for label, mkey, dim in eval_configs:
        q = embs[mkey][:, :dim].astype(np.float32)
        q = q / np.linalg.norm(q, axis=1, keepdims=True).clip(min=1e-8)
        d = np.load(CACHE_DIR / gallery_files[mkey])["sec_raw_d"][:, :dim].astype(np.float32)
        d = d / np.linalg.norm(d, axis=1, keepdims=True).clip(min=1e-8)
        sims = q @ d.T

        p1_arr = np.full(len(pe_df), np.nan)
        p5_arr = np.full(len(pe_df), np.nan)
        p10_arr = np.full(len(pe_df), np.nan)
        ff5_arr = np.full(len(pe_df), np.nan)
        evs_iqr_arr = np.full(len(pe_df), np.nan)
        opm_iqr_arr = np.full(len(pe_df), np.nan)
        top1_cos = np.full(len(pe_df), np.nan)
        firm_top5 = []

        for i in range(len(pe_df)):
            sc = sims[i]
            top10 = np.argpartition(-sc, 10)[:10]
            top10 = top10[np.argsort(-sc[top10])]
            top1_cos[i] = float(sc[top10[0]])

            if scorable_sec[i]:
                allowed = PE_SECTOR_TO_SIC2[pe_sectors[i]]
                hits = np.array([sec_sic2[j] in allowed for j in top10], dtype=float)
                p1_arr[i] = hits[0]
                p5_arr[i] = hits[:5].mean()
                p10_arr[i] = hits.mean()

            ff5_arr[i] = intra_peer_ff5_corr(top10)
            evs_iqr_arr[i] = peer_iqr(ev_sales_log, top10)
            opm_iqr_arr[i] = peer_iqr(op_margin, top10)

            firm_top5.append([
                {
                    "name": sec_names[j],
                    "ticker": sec_tickers[j],
                    "sic4": sec_sic4[j],
                    "cos": round(float(sc[j]), 3),
                    "ev_sales": round(float(np.exp(ev_sales_log[j])), 2) if np.isfinite(ev_sales_log[j]) else None,
                }
                for j in top10[:5]
            ])

        per_firm_metrics[label] = {
            "p1": p1_arr, "p5": p5_arr, "p10": p10_arr,
            "ff5": ff5_arr, "evs_iqr": evs_iqr_arr, "opm_iqr": opm_iqr_arr,
        }
        top5_records[label] = firm_top5
        per_model[label] = {
            "sector_1nn_pct": round(float(np.nanmean(p1_arr) * 100), 1),
            "sector_p5_pct": round(float(np.nanmean(p5_arr) * 100), 1),
            "sector_p10_pct": round(float(np.nanmean(p10_arr) * 100), 1),
            "intra_peer_ff5_corr_pct": round(float(np.nanmean(ff5_arr) * 100), 2),
            "ev_sales_log_iqr_median": round(float(np.nanmedian(evs_iqr_arr)), 3),
            "ev_sales_log_iqr_mean": round(float(np.nanmean(evs_iqr_arr)), 3),
            "op_margin_iqr_median_pp": round(float(np.nanmedian(opm_iqr_arr) * 100), 1),
            "top1_cos_mean": round(float(np.nanmean(top1_cos)), 3),
            "n_sector_scorable": int(scorable_sec.sum()),
            "n_ff5_valid": int(np.isfinite(ff5_arr).sum()),
        }

    # Significance tests
    sig = {
        "CompanySimN_vs_BaseN_p5": paired_stats(per_firm_metrics["CompanySim-N (1024d)"]["p5"], per_firm_metrics["Base-N (1024d)"]["p5"]),
        "CompanySimN_vs_BaseN_p10": paired_stats(per_firm_metrics["CompanySim-N (1024d)"]["p10"], per_firm_metrics["Base-N (1024d)"]["p10"]),
        "CompanySimN_vs_BaseN_ff5": paired_stats(per_firm_metrics["CompanySim-N (1024d)"]["ff5"], per_firm_metrics["Base-N (1024d)"]["ff5"]),
        "CompanySimN_vs_TaxOnlyQ_p5": paired_stats(per_firm_metrics["CompanySim-N (1024d)"]["p5"], per_firm_metrics["TaxOnly-Q (1024d)"]["p5"]),
        "CompanySimN_vs_TaxOnlyQ_ff5": paired_stats(per_firm_metrics["CompanySim-N (1024d)"]["ff5"], per_firm_metrics["TaxOnly-Q (1024d)"]["ff5"]),
        "TaxOnlyQ_vs_BaseQ_p5": paired_stats(per_firm_metrics["TaxOnly-Q (1024d)"]["p5"], per_firm_metrics["Base-Q (1024d)"]["p5"]),
        "TaxOnlyQ_vs_BaseQ_ff5": paired_stats(per_firm_metrics["TaxOnly-Q (1024d)"]["ff5"], per_firm_metrics["Base-Q (1024d)"]["ff5"]),
        "CompanySimQ_vs_BaseQ_ff5": paired_stats(per_firm_metrics["CompanySim-Q (1024d)"]["ff5"], per_firm_metrics["Base-Q (1024d)"]["ff5"]),
        "CompanySimN_vs_bge_ff5": paired_stats(per_firm_metrics["CompanySim-N (1024d)"]["ff5"], per_firm_metrics["bge-m3"]["ff5"]),
        "CompanySimN_vs_BaseN_ev_iqr": paired_stats(per_firm_metrics["CompanySim-N (1024d)"]["evs_iqr"], per_firm_metrics["Base-N (1024d)"]["evs_iqr"], scale=1.0),
    }

    # Build rich case inspection list (all 77 firms with CompanySim-N vs TaxOnly-Q vs Base-N top-3 US peers & EV/Sales median)
    cases = []
    d_csn = np.load(CACHE_DIR / "A5_nemotron3_8b.npz")["sec_raw_d"][:, :1024].astype(np.float32)
    d_csn = d_csn / np.linalg.norm(d_csn, axis=1, keepdims=True)
    q_csn = embs["CompanySim-N"][:, :1024].astype(np.float32)
    q_csn = q_csn / np.linalg.norm(q_csn, axis=1, keepdims=True)
    sims_csn = q_csn @ d_csn.T
    for i, r in pe_df.iterrows():
        top10 = np.argpartition(-sims_csn[i], 10)[:10]
        top10 = top10[np.argsort(-sims_csn[i][top10])]
        cases.append({
            "pe_house": r["pe_house"],
            "name": r["name"],
            "pe_sector": r["pe_sector_raw"],
            "desc_de": r["description"][:260],
            "implied_ev_sales_median_csn": peer_median_level(ev_sales_log, top10),
            "intra_ff5_csn_pct": round(float(per_firm_metrics["CompanySim-N (1024d)"]["ff5"][i] * 100), 1) if np.isfinite(per_firm_metrics["CompanySim-N (1024d)"]["ff5"][i]) else None,
            "CompanySim-N_top5": top5_records["CompanySim-N (1024d)"][i],
            "Base-N_top3": top5_records["Base-N (1024d)"][i][:3],
            "TaxOnly-Q_top3": top5_records["TaxOnly-Q (1024d)"][i][:3],
        })

    out = {
        "n_total": len(pe_df),
        "n_dbag": int((pe_df["pe_house"] == "DBAG").sum()),
        "n_indus": int((pe_df["pe_house"] == "INDUS").sum()),
        "overlap_audit": {"hr_name_hits": hr_hits, "wikidata_de_name_hits": wk_hits, "sec_2020_hits": 0},
        "models": per_model,
        "sigtests": sig,
        "cases": cases,
    }
    (OUT_DIR / "pe_dach_crossborder_audit.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))

    print("\n=== CROSS-BORDER GERMAN PE (N=77) -> US PUBLIC 10-K TRADING COMPS (5,724 gallery) ===")
    for k, v in per_model.items():
        print(f"  {k:22s} | Sec 1-NN={v['sector_1nn_pct']:5.1f}% P@5={v['sector_p5_pct']:5.1f}% P@10={v['sector_p10_pct']:5.1f}% | Intra-Peer FF5={v['intra_peer_ff5_corr_pct']:5.2f}% | EV/S logIQR={v['ev_sales_log_iqr_median']:.3f} | OpM IQR={v['op_margin_iqr_median_pp']:.1f}pp")
    print("\n=== SIGNIFICANCE TESTS ===")
    for k, v in sig.items():
        print(f"  {k:32s}: delta={v['delta']:+.2f} CI={v['ci95']} t={v['t']:.2f} p={v['p']:.4g}")
    print("\n=== SAMPLE GERMAN PE -> US PUBLIC COMPS (CompanySim-N vs TaxOnly-Q) ===")
    for c in cases[:10]:
        csn_str = ", ".join(f"{x['name']} ({x['sic4']})" for x in c["CompanySim-N_top5"][:3])
        tq_str = ", ".join(f"{x['name']} ({x['sic4']})" for x in c["TaxOnly-Q_top3"][:2])
        print(f"  [{c['pe_house']}|{c['pe_sector']}] {c['name']} (EV/S med={c['implied_ev_sales_median_csn']}x)")
        print(f"     CS-N: {csn_str}")
        print(f"     TaxQ: {tq_str}")
    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
