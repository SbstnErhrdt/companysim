#!/usr/bin/env python3
"""Tier-2 Anonymized Gemma->Gemma Capital-Market Shortcut Diagnostic & A5 Step-200 Val Point.

Encodes ALL 5,724 name- & geography-stripped Gemma-4 canonical profiles (query: and passage:)
using A0 Nemotron3-8B and A5 CompanySim-Nemotron3-8B on local RTX A5000 (~90s total),
and evaluates strictly anonymized Gemma->Gemma retrieval across:
  - B1: Post-2020 EW-Demeaned & FF5-Residualized Stock Returns (exact common support N=312/286)
  - B2: Valuation Multiples (EV/Sales, P/B on exact common support)
  - B3: Held-out DEF 14A Board Peers
  - B4: Strict Held-Out Test M&A Fairness Opinions (N=120 all / post-2020)
  - B5: Institutional 13F Co-Holdings (exact common support)

Also evaluates A5 checkpoint-200 on validation DEF 14A (1024d) to complete Figure 5(a).
"""
from __future__ import annotations

import os

import importlib.util
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from transformers import AutoModel, AutoTokenizer
from peft import PeftModel

spec15 = importlib.util.spec_from_file_location(
    "eval15", str(Path(__file__).resolve().parent / "15_eval_public_firm_benchmarks.py")
)
eval15 = importlib.util.module_from_spec(spec15)
spec15.loader.exec_module(eval15)

spec23 = importlib.util.spec_from_file_location(
    "audit23", str(Path(__file__).resolve().parent / "23_tier2_econometrics_and_commonsupport.py")
)
audit23 = importlib.util.module_from_spec(spec23)
spec23.loader.exec_module(audit23)

T18_ROOT = Path(os.environ.get("COMPANYSIM_DATA_ROOT", "."))
BENCH_DIR = T18_ROOT / "data/benchmarks"
PUB_DIR = T18_ROOT / "data/public_benchmarks"
OUT_DIR = T18_ROOT / "artifacts/benchmarks/public_firms"
RUNS_DIR = T18_ROOT / "artifacts/runs"


@torch.inference_mode()
def encode_nemo(mdl, tok, texts: list[str], prefix: str, max_len: int, bs: int, dev: torch.device) -> np.ndarray:
    # Sort by length for ~2x speedup, then restore order!
    order = np.argsort([len(t) for t in texts])
    outs = np.empty((len(texts), 4096), dtype=np.float32)
    for s in range(0, len(texts), bs):
        idx = order[s : s + bs]
        batch = [prefix + texts[i] for i in idx]
        enc = tok(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(dev)
        h = mdl(**enc).last_hidden_state.float()
        m = enc["attention_mask"].unsqueeze(-1).float()
        emb = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-6)
        emb = torch.nn.functional.normalize(emb, p=2, dim=1)
        outs[idx] = emb.cpu().numpy()
    return outs


def main() -> None:
    t0 = time.time()
    print("=== TIER-2 ANONYMIZED GEMMA->GEMMA CAPITAL-MARKET DIAGNOSTIC + A5 STEP-200 VAL ===", flush=True)
    sec_df = pd.read_parquet(BENCH_DIR / "eval_sec_corpus.parquet")
    n = len(sec_df)
    ciks = sec_df["cik"].tolist()
    cik_to_idx = {c: i for i, c in enumerate(ciks)}
    sic4 = sec_df["sic4"].fillna("").astype(str).values
    groups = sec_df["corporate_group_id"].fillna("").astype(str).values
    splits = sec_df["split"].values
    test_idx = np.flatnonzero(splits == "test")
    val_idx = np.flatnonzero(splits == "val")

    raw_texts = sec_df["raw_text"].fillna("").astype(str).tolist()
    gemma_raw = sec_df["gemma_text"].fillna("").astype(str).tolist()
    has_gemma = np.array([len(g.strip()) >= 80 for g in gemma_raw], dtype=bool)
    gemma_texts = [g if ok else r for g, r, ok in zip(gemma_raw, raw_texts, has_gemma)]
    print(f"  SEC firms={n} | genuine Gemma profiles (>=80c)={int(has_gemma.sum())}/{n}", flush=True)

    # Prepare financial benchmarks
    ff5_df = audit23.fetch_ff5_monthly()
    ret_bundle = audit23.build_factor_residual_returns(sec_df, ff5_df)
    ret_mat, ex_ret_mat, has_ret_mask, fund_metrics = eval15.prepare_returns_and_fundamentals(sec_df)
    hp_tnic_mat, hp_tnic_cov = eval15.build_hp_matrix(PUB_DIR / "hp_tnic3_2020.parquet", cik_to_idx, n)
    hp_etnic_mat, hp_etnic_cov = eval15.build_hp_matrix(PUB_DIR / "hp_etnic3_2020.parquet", cik_to_idx, n)
    hp_both_cov = hp_tnic_cov & hp_etnic_cov
    test_hp_idx = np.array([int(i) for i in test_idx if int(i) in hp_both_cov], dtype=np.int32)

    def14a = pd.read_parquet(BENCH_DIR / "eval_def14a_edges.parquet")
    def14a_in = def14a[def14a["in_10k_both"]]
    def14a_peers: dict[int, set[int]] = defaultdict(set)
    for sc, tc in zip(def14a_in["source_cik"], def14a_in["target_cik"]):
        if sc in cik_to_idx and tc in cik_to_idx:
            def14a_peers[cik_to_idx[sc]].add(cik_to_idx[tc])
    def14a_val_q = [int(i) for i in val_idx if len(def14a_peers.get(int(i), set())) > 0]
    def14a_test_hp_q = [int(i) for i in test_hp_idx if len(def14a_peers.get(int(i), set())) > 0]

    fo_e = pd.read_parquet(PUB_DIR / "defm14a_fairness_opinion_edges.parquet")
    fo_in = fo_e[fo_e["in_10k_both"]].copy()
    fo_in["yr"] = fo_in["filing_date"].astype(str).str[:4].astype(int)
    fo_peers: dict[int, set[int]] = defaultdict(set)
    fo_peers_post20: dict[int, set[int]] = defaultdict(set)
    for r in fo_in.itertuples(index=False):
        si, ti = cik_to_idx.get(r.source_cik), cik_to_idx.get(r.target_cik)
        if si is not None and ti is not None and si != ti:
            fo_peers[si].add(ti)
            if r.yr >= 2021:
                fo_peers_post20[si].add(ti)
    fo_test_q = sorted([i for i in fo_peers if splits[i] == "test"])
    fo_test_post20_q = sorted([i for i in fo_peers_post20 if splits[i] == "test"])
    fo_hp_q = sorted([i for i in fo_peers if i in hp_both_cov])

    h13f_mat = sparse.load_npz(PUB_DIR / "sec_13f_holdings_matrix.npz")
    h13f_ciks = json.loads((PUB_DIR / "sec_13f_ciks.json").read_text())["ciks"]
    h13f_map = {c: i for i, c in enumerate(h13f_ciks)}
    h13f_mat = h13f_mat[[h13f_map[c] for c in ciks]].tocsr()

    # Load Nemotron-3-Embed-8B once on RTX A5000
    dev = torch.device("cuda:0")
    base_id = "nvidia/Nemotron-3-Embed-8B-BF16"
    rev = "13f9e0c9178f17da61b3f311a40b7c5b4d47860f"
    local_hub = os.environ.get("HF_HUB_CACHE")
    tok = AutoTokenizer.from_pretrained(base_id, revision=rev, cache_dir=local_hub, local_files_only=True, trust_remote_code=True)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def eval_sim_bundle(label: str, sim_mat: np.ndarray) -> dict[str, Any]:
        q_ret = test_hp_idx[has_ret_mask[test_hp_idx]]
        nb5 = eval15.get_topk_neighbors(sim_mat, q_ret, has_ret_mask, groups, k=5)
        nb10 = eval15.get_topk_neighbors(sim_mat, q_ret, has_ret_mask, groups, k=10)
        b1 = eval15.eval_b1_return_comovement(nb5, nb10, ret_mat, ex_ret_mat)
        # FF5 residual correlation
        q_ff = [int(i) for i in q_ret if ret_bundle["has_ff_pre"][i]]
        nb10_ff = {i: nb10[i] for i in q_ff}
        c_ff5 = audit23.compute_pairwise_corr_panel(nb10_ff, ret_bundle["ff5_post"], min_obs=12)
        b1["ff5_res_corr@10"] = round(100.0 * float(np.mean(list(c_ff5.values()))), 2)
        b2 = eval15.eval_b2_fundamentals_and_multiples(sim_mat, test_hp_idx, groups, fund_metrics, k=10)
        b3 = eval15.eval_peer_retrieval_from_sim(sim_mat, def14a_test_hp_q, def14a_peers, sic4)
        b4_t = eval15.eval_peer_retrieval_from_sim(sim_mat, fo_test_q, fo_peers, sic4)
        b4_tp = eval15.eval_peer_retrieval_from_sim(sim_mat, fo_test_post20_q, fo_peers_post20, sic4)
        b4_hp = eval15.eval_peer_retrieval_from_sim(sim_mat, fo_hp_q, fo_peers, sic4)
        b5 = eval15.eval_b5_13f_coholdings(sim_mat, test_hp_idx, groups, h13f_mat)
        res = {
            "B1_returns_hp": b1,
            "B2_EV_Sales_hp": b2["log_EV_Sales"],
            "B2_PB_hp": b2["log_PB"],
            "B3_def14a_hp": b3["NDCG@10"],
            "B4_ma_test": b4_t["NDCG@10"],
            "B4_ma_test_post20": b4_tp["NDCG@10"],
            "B4_ma_hp": b4_hp["NDCG@10"],
            "B5_13f_hp": b5["graded_NDCG@10"],
        }
        print(
            f"  [{label:30s}] EW_Ret={b1['excess_corr@10']:5.2f} FF5={b1['ff5_res_corr@10']:5.2f} FM_R2={b1['fm_R2@10']:5.2f} | "
            f"EV/S={b2['log_EV_Sales']['R2']:5.2f} (MdAPE={b2['log_EV_Sales']['MdAPE']:4.1f}) PB={b2['log_PB']['R2']:5.2f} | "
            f"14A={b3['NDCG@10']:5.2f} | MA_test={b4_t['NDCG@10']:5.2f} (21+:{b4_tp['NDCG@10']:5.2f}) MA_hp={b4_hp['NDCG@10']:5.2f} | "
            f"13F={b5['graded_NDCG@10']:5.2f}",
            flush=True,
        )
        return res

    out: dict[str, Any] = {"gemma_to_gemma": {}, "a5_step200_val": {}}

    # 1) A0 Nemotron3 on all 5,724 Gemma profiles (query + passage)
    print("  Loading A0 Nemotron-3-Embed-8B...", flush=True)
    base_model = AutoModel.from_pretrained(
        base_id, revision=rev, cache_dir=local_hub, local_files_only=True, torch_dtype=torch.bfloat16, trust_remote_code=True, device_map={"": 0}
    ).eval()
    t1 = time.time()
    q_a0 = encode_nemo(base_model, tok, gemma_texts, "query: ", max_len=384, bs=48, dev=dev)
    d_a0 = encode_nemo(base_model, tok, gemma_texts, "passage: ", max_len=384, bs=48, dev=dev)
    print(f"  Encoded 5,724x2 Gemma profiles with A0 Nemo3 in {time.time()-t1:.1f}s", flush=True)
    for dim in (512, 1024, 4096):
        sm = (eval15.slice_norm(q_a0, dim) @ eval15.slice_norm(d_a0, dim).T).astype(np.float32)
        out["gemma_to_gemma"][f"A0_Nemo3_d{dim}"] = eval_sim_bundle(f"A0 Nemo3 Gemma->Gemma ({dim}d)", sm)

    # 2) A5 step-200 validation DEF 14A (1024d) for Figure 5(a)
    print("  Evaluating A5 checkpoint-200 on validation DEF 14A...", flush=True)
    m200 = PeftModel.from_pretrained(base_model, str(RUNS_DIR / "companysim_nemotron3_8b_flagship_mrl/checkpoint-200")).to(dev).eval()
    t2 = time.time()
    q_val_200 = encode_nemo(m200, tok, [raw_texts[i] for i in def14a_val_q], "query: ", max_len=1024, bs=16, dev=dev)
    d_all_200 = encode_nemo(m200, tok, raw_texts, "passage: ", max_len=1024, bs=16, dev=dev)
    # Build full sim only for val queries
    for dim in (512, 1024, 4096):
        Q = eval15.slice_norm(q_val_200, dim)
        D = eval15.slice_norm(d_all_200, dim)
        sim_v = Q @ D.T
        disc10 = np.array([1.0 / math.log2(r + 2) for r in range(10)], dtype=np.float64)
        ndcgs, hits = [], []
        for row_i, qi in enumerate(def14a_val_q):
            rel = {pi for pi in def14a_peers[qi] if pi != qi}
            if not rel:
                continue
            sc = sim_v[row_i].copy()
            sc[qi] = -1e9
            top10 = np.argsort(-sc)[:10]
            h10 = np.array([1.0 if int(x) in rel else 0.0 for x in top10], dtype=np.float64)
            ndcgs.append(float((h10 * disc10).sum()) / float(disc10[: min(10, len(rel))].sum()))
            hits.append(1.0 if h10.sum() > 0 else 0.0)
        out["a5_step200_val"][f"d{dim}"] = {
            "n_val_queries": len(ndcgs),
            "NDCG@10": round(100.0 * float(np.mean(ndcgs)), 2),
            "Hit@10": round(100.0 * float(np.mean(hits)), 2),
        }
    print(f"  [A5 step-200 val] {out['a5_step200_val']} ({time.time()-t2:.1f}s)", flush=True)
    del m200
    torch.cuda.empty_cache()

    # 3) A5 step-600 on all 5,724 Gemma profiles (query + passage)
    print("  Loading A5 checkpoint-600...", flush=True)
    # Reload fresh base to avoid any PEFT residual state
    del base_model
    torch.cuda.empty_cache()
    base_model2 = AutoModel.from_pretrained(
        base_id, revision=rev, cache_dir=local_hub, local_files_only=True, torch_dtype=torch.bfloat16, trust_remote_code=True, device_map={"": 0}
    ).eval()
    a5_model = PeftModel.from_pretrained(base_model2, str(RUNS_DIR / "companysim_nemotron3_8b_flagship_mrl/checkpoint-600")).merge_and_unload().to(dev).eval()
    t3 = time.time()
    q_a5 = encode_nemo(a5_model, tok, gemma_texts, "query: ", max_len=384, bs=48, dev=dev)
    d_a5 = encode_nemo(a5_model, tok, gemma_texts, "passage: ", max_len=384, bs=48, dev=dev)
    print(f"  Encoded 5,724x2 Gemma profiles with A5 Nemo3 in {time.time()-t3:.1f}s", flush=True)
    for dim in (512, 1024, 4096):
        sm = (eval15.slice_norm(q_a5, dim) @ eval15.slice_norm(d_a5, dim).T).astype(np.float32)
        out["gemma_to_gemma"][f"A5_Nemo3_d{dim}"] = eval_sim_bundle(f"A5 Nemo3 Gemma->Gemma ({dim}d)", sm)

    out_p = OUT_DIR / "tier2_anonymized_gemma_audit.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\n=== SAVED -> {out_p} ({time.time()-t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
