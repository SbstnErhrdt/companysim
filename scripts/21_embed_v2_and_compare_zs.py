#!/usr/bin/env python3
"""Stage B (Paper V2): Encode rich DAX 40 (Wikipedia Business & Operations) and S&P 100 (latest SEC EDGAR 10-K Item 1)
descriptions with BOTH zero-shot A0 Nemotron-3-Embed-8B AND fine-tuned flagship A5 CompanySim-Nemotron3-8B,
and produce comprehensive unsupervised clustering & GICS alignment diagnostics.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

T18_ROOT = Path(os.environ.get("COMPANYSIM_DATA_ROOT", "."))
os.environ["TMPDIR"] = str(T18_ROOT / "tmp")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import networkx as nx
import numpy as np
import torch
from peft import PeftModel
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from transformers import AutoModel, AutoTokenizer

from companysim.pooling import pool_hidden_states

OUT_DIR = T18_ROOT / "artifacts/umap_dax40_sp100"
LOCAL_HF_HUB = os.environ.get("HF_HUB_CACHE")
RUNS_DIR = T18_ROOT / "artifacts/runs"


@torch.inference_mode()
def encode_texts(
    model,
    tokenizer,
    texts: list[str],
    prefix: str = "passage: ",
    max_length: int = 1024,
    batch_size: int = 6,
) -> np.ndarray:
    device = next(model.parameters()).device
    lens = np.array([len(t) for t in texts])
    order = np.argsort(lens)
    out = [None] * len(texts)
    for s in range(0, len(texts), batch_size):
        idx = order[s : s + batch_size]
        batch = [prefix + texts[i] for i in idx]
        toks = tokenizer(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
        res = model(**toks, use_cache=False)
        emb = pool_hidden_states(res.last_hidden_state, toks["attention_mask"], "mean", normalize=False)
        arr = emb.float().cpu().numpy()
        for j, orig_i in enumerate(idx):
            out[orig_i] = arr[j]
    return np.vstack(out).astype(np.float32)


def l2_norm(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def eval_embedding_space(firms: list[dict[str, Any]], emb: np.ndarray, k_range: range, label: str) -> dict[str, Any]:
    sim = emb @ emb.T
    dist = np.clip(1.0 - sim, 0.0, 2.0)
    np.fill_diagonal(dist, 0.0)
    sectors = [f["gics_sector"] for f in firms]
    n = len(firms)

    # 1-NN GICS sector accuracy (excluding singleton sectors from denom if any, report both all & non-singleton)
    sec_counts = {s: sectors.count(s) for s in set(sectors)}
    nn_hits_all, nn_hits_ns, ns_total = 0, 0, 0
    for i in range(n):
        s = sim[i].copy()
        s[i] = -2.0
        j = int(np.argmax(s))
        hit = sectors[j] == sectors[i]
        nn_hits_all += int(hit)
        if sec_counts[sectors[i]] > 1:
            ns_total += 1
            nn_hits_ns += int(hit)
    acc_all = nn_hits_all / n
    acc_ns = nn_hits_ns / max(ns_total, 1)

    # Intra- vs inter-sector cosine separation
    same_vals, diff_vals = [], []
    for i in range(n):
        for j in range(i + 1, n):
            if sectors[i] == sectors[j]:
                same_vals.append(float(sim[i, j]))
            else:
                diff_vals.append(float(sim[i, j]))
    intra_mean = float(np.mean(same_vals))
    inter_mean = float(np.mean(diff_vals))
    gap = intra_mean - inter_mean

    # GICS sector silhouette (excluding singleton sectors)
    ns_idx = [i for i in range(n) if sec_counts[sectors[i]] > 1]
    gics_sil = float(silhouette_score(dist[np.ix_(ns_idx, ns_idx)], [sectors[i] for i in ns_idx], metric="precomputed"))

    # Ward clustering scan across k
    Z = linkage(emb, method="ward")
    ward_scan: dict[str, dict[str, Any]] = {}
    best_k, best_sil = k_range[0], -1.0
    for k in k_range:
        cl = fcluster(Z, t=k, criterion="maxclust") - 1
        sil = float(silhouette_score(dist, cl, metric="precomputed"))
        nmi = float(normalized_mutual_info_score(sectors, cl))
        ari = float(adjusted_rand_score(sectors, cl))
        groups: dict[str, list[str]] = {}
        for i, c in enumerate(cl):
            groups.setdefault(str(int(c)), []).append(f"{firms[i]['symbol']} ({firms[i]['name']} | {sectors[i]})")
        ward_scan[str(k)] = {
            "silhouette": round(sil, 4),
            "nmi_gics": round(nmi, 4),
            "ari_gics": round(ari, 4),
            "groups": groups,
        }
        if sil > best_sil:
            best_sil = sil
            best_k = k

    # Louvain kNN graph communities (symmetric kNN weighted by cosine^2)
    louvain_scan: dict[str, dict[str, Any]] = {}
    k_nn = 6 if n <= 50 else 8
    G = nx.Graph()
    for i in range(n):
        G.add_node(i)
    for i in range(n):
        s = sim[i].copy()
        s[i] = -2.0
        for j in np.argsort(-s)[:k_nn]:
            w = max(0.0, float(sim[i, j])) ** 2
            if G.has_edge(i, int(j)):
                G[i][int(j)]["weight"] = max(G[i][int(j)]["weight"], w)
            else:
                G.add_edge(i, int(j), weight=w)
    for res in (0.9, 1.1, 1.3, 1.5, 1.8):
        comms = nx.community.louvain_communities(G, weight="weight", resolution=res, seed=42)
        cl = np.zeros(n, dtype=int)
        for cid, members in enumerate(sorted(comms, key=lambda c: -len(c))):
            for m in members:
                cl[m] = cid
        sil = float(silhouette_score(dist, cl, metric="precomputed")) if len(comms) > 1 else -1.0
        nmi = float(normalized_mutual_info_score(sectors, cl))
        ari = float(adjusted_rand_score(sectors, cl))
        groups = {}
        for i, c in enumerate(cl):
            groups.setdefault(str(int(c)), []).append(f"{firms[i]['symbol']} ({firms[i]['name']} | {sectors[i]})")
        louvain_scan[f"res_{res:.1f}"] = {
            "n_clusters": len(comms),
            "silhouette": round(sil, 4),
            "nmi_gics": round(nmi, 4),
            "ari_gics": round(ari, 4),
            "groups": groups,
        }

    # Top-5 neighbors per firm + cross-sector discovery flags
    top_neighbors: dict[str, list[dict[str, Any]]] = {}
    cross_sector_discoveries: list[dict[str, Any]] = []
    for i, f in enumerate(firms):
        s = sim[i].copy()
        s[i] = -2.0
        top5 = np.argsort(-s)[:5]
        nlist = [
            {
                "symbol": firms[j]["symbol"],
                "name": firms[j]["name"],
                "gics": sectors[j],
                "cos": round(float(s[j]), 4),
            }
            for j in top5
        ]
        top_neighbors[f["symbol"]] = nlist
        # Flag if top-1 or >=2 of top-3 neighbors are outside own GICS sector (and not singleton)
        diff_top3 = sum(1 for x in nlist[:3] if x["gics"] != sectors[i])
        if diff_top3 >= 2 or nlist[0]["gics"] != sectors[i]:
            cross_sector_discoveries.append(
                {
                    "symbol": f["symbol"],
                    "name": f["name"],
                    "own_gics": sectors[i],
                    "top3": nlist[:3],
                }
            )

    print(
        f"[{label}] 1-NN GICS={acc_all*100:.1f}% (non-sing={acc_ns*100:.1f}%) | "
        f"GICS-Sil={gics_sil:.4f} | Intra={intra_mean:.3f} vs Inter={inter_mean:.3f} (gap=+{gap:.3f}) | "
        f"Best Ward k={best_k} Sil={best_sil:.4f} NMI={ward_scan[str(best_k)]['nmi_gics']:.3f} ARI={ward_scan[str(best_k)]['ari_gics']:.3f}",
        flush=True,
    )
    return {
        "gics_1nn_all": round(acc_all, 4),
        "gics_1nn_nonsingleton": round(acc_ns, 4),
        "gics_silhouette": round(gics_sil, 4),
        "intra_sector_cos": round(intra_mean, 4),
        "inter_sector_cos": round(inter_mean, 4),
        "sector_cos_gap": round(gap, 4),
        "best_ward_k": best_k,
        "best_ward_sil": round(best_sil, 4),
        "ward_scan": ward_scan,
        "louvain_scan": louvain_scan,
        "top_neighbors": top_neighbors,
        "cross_sector_discoveries": cross_sector_discoveries,
    }


def main() -> None:
    firms = json.loads((OUT_DIR / "constituents_v2_rich.json").read_text())
    dax_firms = [f for f in firms if f["index"] == "DAX40"]
    sp_firms = [f for f in firms if f["index"] == "SP100"]
    assert len(dax_firms) == 40 and len(sp_firms) == 100

    dax_texts = [f["rich_text"] for f in dax_firms]
    sp_texts = [f["rich_text"] for f in sp_firms]

    hf_id = "nvidia/Nemotron-3-Embed-8B-BF16"
    rev = "13f9e0c9178f17da61b3f311a40b7c5b4d47860f"
    adapter = str(RUNS_DIR / "companysim_nemotron3_8b_flagship_mrl/checkpoint-600")

    t0 = time.time()
    print(f"Loading base A0 Nemotron-3-Embed-8B on CUDA:0...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(hf_id, revision=rev, cache_dir=LOCAL_HF_HUB, local_files_only=True, trust_remote_code=True)
    tokenizer.padding_side = "right"
    base = AutoModel.from_pretrained(
        hf_id,
        revision=rev,
        cache_dir=LOCAL_HF_HUB,
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
    )
    base.eval()
    print(f"Base loaded in {time.time()-t0:.1f}s. Encoding A0 Zero-Shot...", flush=True)

    t1 = time.time()
    a0_dax_raw = encode_texts(base, tokenizer, dax_texts, prefix="passage: ", max_length=1024, batch_size=6)
    a0_sp_raw = encode_texts(base, tokenizer, sp_texts, prefix="passage: ", max_length=1024, batch_size=6)
    print(f"A0 Zero-Shot encoded in {time.time()-t1:.1f}s.", flush=True)

    t2 = time.time()
    print(f"Merging flagship LoRA A5 from {adapter}...", flush=True)
    model = PeftModel.from_pretrained(base, adapter).merge_and_unload()
    model.eval()
    a5_dax_raw = encode_texts(model, tokenizer, dax_texts, prefix="passage: ", max_length=1024, batch_size=6)
    a5_sp_raw = encode_texts(model, tokenizer, sp_texts, prefix="passage: ", max_length=1024, batch_size=6)
    print(f"A5 CompanySim encoded in {time.time()-t2:.1f}s.", flush=True)

    a0_dax_4096 = l2_norm(a0_dax_raw)
    a0_sp_4096 = l2_norm(a0_sp_raw)
    a5_dax_4096 = l2_norm(a5_dax_raw)
    a5_dax_1024 = l2_norm(a5_dax_raw[:, :1024])
    a5_dax_512 = l2_norm(a5_dax_raw[:, :512])
    a5_sp_4096 = l2_norm(a5_sp_raw)
    a5_sp_1024 = l2_norm(a5_sp_raw[:, :1024])
    a5_sp_512 = l2_norm(a5_sp_raw[:, :512])

    np.savez_compressed(
        OUT_DIR / "companysim_v2_embeddings.npz",
        a0_dax_4096=a0_dax_4096.astype(np.float32),
        a0_sp_4096=a0_sp_4096.astype(np.float32),
        a5_dax_4096=a5_dax_4096.astype(np.float32),
        a5_dax_1024=a5_dax_1024.astype(np.float32),
        a5_dax_512=a5_dax_512.astype(np.float32),
        a5_sp_4096=a5_sp_4096.astype(np.float32),
        a5_sp_1024=a5_sp_1024.astype(np.float32),
        a5_sp_512=a5_sp_512.astype(np.float32),
    )

    print("\n================ QUANTITATIVE COMPARISON: A0 ZERO-SHOT vs A5 COMPANYSIM ================", flush=True)
    rep: dict[str, Any] = {
        "A0_dax40_4096": eval_embedding_space(dax_firms, a0_dax_4096, range(7, 13), "A0 Zero-Shot | DAX 40 (4096d)"),
        "A5_dax40_4096": eval_embedding_space(dax_firms, a5_dax_4096, range(7, 13), "A5 CompanySim | DAX 40 (4096d)"),
        "A5_dax40_512": eval_embedding_space(dax_firms, a5_dax_512, range(7, 13), "A5 CompanySim | DAX 40 (512d) "),
        "A0_sp100_4096": eval_embedding_space(sp_firms, a0_sp_4096, range(9, 16), "A0 Zero-Shot | S&P 100 (4096d)"),
        "A5_sp100_4096": eval_embedding_space(sp_firms, a5_sp_4096, range(9, 16), "A5 CompanySim | S&P 100 (4096d)"),
        "A5_sp100_512": eval_embedding_space(sp_firms, a5_sp_512, range(9, 16), "A5 CompanySim | S&P 100 (512d) "),
    }

    # Cross-index DAX -> SP100 matches in A5 4096d
    cross_sim = a5_dax_4096 @ a5_sp_4096.T
    cross_matches = {}
    for i, df in enumerate(dax_firms):
        top3 = np.argsort(-cross_sim[i])[:3]
        cross_matches[df["symbol"]] = [
            {"symbol": sp_firms[j]["symbol"], "name": sp_firms[j]["name"], "gics": sp_firms[j]["gics_sector"], "cos": round(float(cross_sim[i, j]), 4)}
            for j in top3
        ]
    rep["A5_dax_to_sp100_4096"] = cross_matches

    (OUT_DIR / "v2_analysis_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    print(f"\nSaved v2 embeddings & analysis report to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
