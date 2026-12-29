#!/usr/bin/env python3
"""Evaluate S&P 500 GICS (all + held-out test), FinMTEB WikiCompany2Industry, IndustryBench,
and Validation DEF 14A compensation-peer NDCG@10 (N=253) across all existing & Stage-2 cached models.

Run with `~/anaconda3/envs/gpu/bin/python` (sklearn 1.3.2 with MiniBatchKMeans n_init='auto').
"""
from __future__ import annotations

import json
import os
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import v_measure_score

T18 = Path(os.environ.get("COMPANYSIM_DATA_ROOT", "."))
BENCH_DIR = T18 / "data/benchmarks"
PUB_DIR = T18 / "data/public_benchmarks"
RAW_IB = T18 / "data/raw/industrybench"
PF_CACHE = T18 / "artifacts/public_firm_cache"
OUT_JSON = T18 / "artifacts/benchmarks/public_firms/stage2_external_and_val.json"


def norm_slice(X: np.ndarray, dim: int) -> np.ndarray:
    V = X[:, :dim].astype(np.float32, copy=True)
    V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
    return V


def eval_sp500(sim: np.ndarray, sp_idx: np.ndarray, gsec: np.ndarray, gsub: np.ndarray, q_sub: np.ndarray) -> dict[str, Any]:
    disc10 = np.array([1.0 / math.log2(r + 2) for r in range(10)], dtype=np.float64)
    sub_ndcgs, sub_1nn, sec_1nn = [], [], []
    for qi in q_sub:
        cands = sp_idx[sp_idx != qi]
        sc = sim[qi, cands]
        order = cands[np.lexsort((cands, -sc))]
        sec_1nn.append(1.0 if gsec[order[0]] == gsec[qi] else 0.0)
        n_rel = int((gsub[sp_idx] == gsub[qi]).sum()) - 1
        if n_rel >= 1:
            sub_1nn.append(1.0 if gsub[order[0]] == gsub[qi] else 0.0)
            h10 = np.array([1.0 if gsub[x] == gsub[qi] else 0.0 for x in order[:10]])
            dcg = float((h10 * disc10[: len(h10)]).sum())
            idcg = float(disc10[: min(10, n_rel)].sum())
            sub_ndcgs.append(dcg / idcg)
    return {
        "n_sec": len(sec_1nn),
        "n_sub": len(sub_1nn),
        "sec_1nn": round(100.0 * float(np.mean(sec_1nn)), 2),
        "sub_1nn": round(100.0 * float(np.mean(sub_1nn)), 2),
        "sub_ndcg10": round(100.0 * float(np.mean(sub_ndcgs)), 2),
    }


def eval_finmteb(wiki_emb: np.ndarray, wiki_texts: list[str], wdf: pd.DataFrame) -> dict[str, float]:
    t2i = {t: i for i, t in enumerate(wiki_texts)}
    vs = []
    for row in wdf.itertuples(index=False):
        sents = list(row.sentences)
        labels = list(row.labels)
        X = wiki_emb[[t2i[str(s)] for s in sents]]
        km = MiniBatchKMeans(n_clusters=len(set(labels)), batch_size=32, n_init="auto", random_state=42)
        vs.append(float(v_measure_score(labels, km.fit_predict(X))))
    return {"v_measure": round(100.0 * float(np.mean(vs)), 2), "std": round(100.0 * float(np.std(vs)), 2)}


def eval_ib(Q_all: np.ndarray, C: np.ndarray, q_t2i: dict[str, int], ib_dir: Path) -> float:
    c_df = pd.read_parquet(ib_dir / "data/corpus/corpus.parquet")
    q_df = pd.read_parquet(ib_dir / "data/queries/test.parquet")
    qr_df = pd.read_parquet(ib_dir / "data/qrels/test.parquet")
    cid2i = {str(cid): i for i, cid in enumerate(c_df["_id"])}
    qrels: dict[str, dict[int, float]] = defaultdict(dict)
    for qid, cid, sc in zip(qr_df["query-id"], qr_df["corpus-id"], qr_df["score"]):
        ci = cid2i.get(str(cid))
        if ci is not None and float(sc) > 0:
            qrels[str(qid)][ci] = float(sc)
    qids = q_df["_id"].astype(str).tolist()
    Q = Q_all[np.array([q_t2i[str(t)] for t in q_df["text"]], dtype=np.int32)]
    disc10 = np.array([1.0 / math.log2(r + 2) for r in range(10)], dtype=np.float64)
    ndcgs = []
    for s in range(0, len(qids), 1024):
        sc = Q[s : s + 1024] @ C.T
        top10 = np.argpartition(-sc, 9, axis=1)[:, :10]
        for r_i in range(top10.shape[0]):
            rm = qrels.get(qids[s + r_i])
            if not rm:
                continue
            rt = top10[r_i]
            rt = rt[np.argsort(-sc[r_i, rt])]
            g = np.array([rm.get(int(c), 0.0) for c in rt], dtype=np.float64)
            dcg = float(((np.power(2.0, g) - 1.0) * disc10).sum())
            ideal = np.sort(np.array(list(rm.values()), dtype=np.float64))[::-1][:10]
            idcg = float(((np.power(2.0, ideal) - 1.0) * disc10[: len(ideal)]).sum())
            if idcg > 0:
                ndcgs.append(dcg / idcg)
    return round(100.0 * float(np.mean(ndcgs)), 2)


def main() -> None:
    sec = pd.read_parquet(BENCH_DIR / "eval_sec_corpus.parquet")
    ciks = sec["cik"].astype(str).str.zfill(10).tolist()
    c2i = {c: i for i, c in enumerate(ciks)}
    splits = sec["split"].tolist()
    gids = sec["corporate_group_id"].astype(str).tolist()
    excl = [{j for j, g in enumerate(gids) if g == gids[i]} | {i} for i in range(len(sec))]

    sp = pd.read_parquet(PUB_DIR / "sp500_gics.parquet")
    sp = sp[sp["in_sec_10k"]].drop_duplicates("cik")
    sp_idx = np.array([c2i[str(c).zfill(10)] for c in sp["cik"] if str(c).zfill(10) in c2i], dtype=np.int32)
    gsec = np.full(len(sec), "", dtype=object)
    gsub = np.full(len(sec), "", dtype=object)
    for r in sp.itertuples(index=False):
        c10 = str(r.cik).zfill(10)
        if c10 in c2i:
            gsec[c2i[c10]] = r.gics_sector
            gsub[c2i[c10]] = r.gics_sub_industry
    sp_test = np.array([i for i in sp_idx if splits[i] == "test"], dtype=np.int32)

    # Validation DEF 14A compensation peers (N=253)
    def_e = pd.read_parquet(BENCH_DIR / "eval_def14a_edges.parquet")
    val_rel: dict[int, set[int]] = defaultdict(set)
    for s, t in zip(def_e["source_cik"].astype(str), def_e["target_cik"].astype(str)):
        s10, t10 = s.zfill(10), t.zfill(10)
        if s10 in c2i and t10 in c2i and splits[c2i[s10]] == "val" and c2i[t10] not in excl[c2i[s10]]:
            val_rel[c2i[s10]].add(c2i[t10])
    val_qs = sorted(val_rel.keys())
    disc10 = np.array([1.0 / math.log2(r + 2) for r in range(10)], dtype=np.float64)

    wdf = pd.read_parquet(PUB_DIR / "wikicompany2industry.parquet")
    wiki_texts = pd.read_parquet(PF_CACHE / "index_wikicompany.parquet")["text"].astype(str).tolist()
    ib_uniq = pd.read_parquet(PF_CACHE / "index_ib_queries.parquet")["text"].astype(str).tolist()
    ib_t2i = {t: i for i, t in enumerate(ib_uniq)}

    specs = [
        ("Base-Q", "A0_qwen3_8b.npz", 1024),
        ("Base-N", "A0_nemotron3_8b.npz", 1024),
        ("TaxOnly-Q@250", "A1_qwen3_8b_tax.npz", 1024),
        ("TaxOnly-Q@500", "A1_qwen3_8b_tax_500.npz", 1024),
        ("CompanySim-Q", "A3_qwen3_8b.npz", 1024),
        ("CompanySim-N", "A5_nemotron3_8b.npz", 1024),
        ("TaxOnly-N@200", "S2_taxonly_n_200.npz", 1024),
        ("TaxOnly-N@600", "S2_taxonly_n_600.npz", 1024),
        ("NoTax-N@600", "S2_notax_n_600.npz", 1024),
        ("TaxOnly-Q-RandNeg@250", "S2_taxonly_q_randneg_250.npz", 1024),
        ("TaxOnly-Q-RandNeg@500", "S2_taxonly_q_randneg_500.npz", 1024),
        ("TaxOnly-Q-RandNeg@600", "S2_taxonly_q_randneg_600.npz", 1024),
        ("CompanySim-N-Pre2021", "S2_pre2021_n_600.npz", 1024),
    ]

    out: dict[str, Any] = {"N_val_comp": len(val_qs), "models": {}}
    idx_all = np.arange(len(sec), dtype=np.int32)
    for name, fn, dim in specs:
        p = PF_CACHE / fn
        if not p.exists():
            continue
        z = np.load(p)
        Q = norm_slice(z["sec_raw_q"], dim)
        D = norm_slice(z["sec_raw_d"], dim)
        sim = Q @ D.T

        # Validation DEF 14A NDCG@10
        val_sc = []
        for qi in val_qs:
            row = sim[qi].copy()
            for ex in excl[qi]:
                row[ex] = -np.inf
            t10 = np.lexsort((idx_all, -row))[:10]
            rel = val_rel[qi]
            h = np.array([1.0 if int(x) in rel else 0.0 for x in t10])
            val_sc.append(float((h * disc10).sum() / disc10[: min(10, len(rel))].sum()))

        sp_all_r = eval_sp500(sim, sp_idx, gsec, gsub, sp_idx)
        sp_test_r = eval_sp500(sim, sp_idx, gsec, gsub, sp_test)
        fm_r = eval_finmteb(norm_slice(z["wiki_emb"], dim), wiki_texts, wdf)
        ib_naics = eval_ib(norm_slice(z["ib_uniq_q"], dim), norm_slice(z["ib_naics_c"], dim), ib_t2i, RAW_IB / "naics-l6-graded")
        ib_sic = eval_ib(norm_slice(z["ib_uniq_q"], dim), norm_slice(z["ib_sic_c"], dim), ib_t2i, RAW_IB / "sic-l4-graded")

        out["models"][name] = {
            "val_comp_ndcg10": round(100.0 * float(np.mean(val_sc)), 2),
            "sp500_all": sp_all_r,
            "sp500_test": sp_test_r,
            "finmteb": fm_r,
            "ib_naics_l6": ib_naics,
            "ib_sic_l4": ib_sic,
        }
        print(
            f"  {name:24s} | ValComp={out['models'][name]['val_comp_ndcg10']:5.2f} | "
            f"SP500_Test(Sub1NN/NDCG)={sp_test_r['sub_1nn']:5.1f}/{sp_test_r['sub_ndcg10']:5.1f} | "
            f"FinMTEB={fm_r['v_measure']:5.2f}±{fm_r['std']:.1f} | IB(N6/S4)={ib_naics:5.1f}/{ib_sic:5.1f}",
            flush=True,
        )

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
