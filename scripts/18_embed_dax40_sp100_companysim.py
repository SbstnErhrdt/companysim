#!/usr/bin/env python3
"""Encode DAX 40 & S&P 100 business descriptions with flagship A5 CompanySim-Nemotron3-8B (RTX A5000)."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

T18_ROOT = Path(os.environ.get("COMPANYSIM_DATA_ROOT", "."))
os.environ["TMPDIR"] = str(T18_ROOT / "tmp")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import torch
from peft import PeftModel
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import silhouette_score
from transformers import AutoModel, AutoTokenizer

from companysim.pooling import pool_hidden_states

OUT_DIR = T18_ROOT / "artifacts/umap_dax40_sp100"
LOCAL_HF_HUB = os.environ.get("HF_HUB_CACHE")
RUNS_DIR = T18_ROOT / "artifacts/runs"


@torch.inference_mode()
def encode_texts(model, tokenizer, texts: list[str], prefix: str = "passage: ", max_length: int = 1024, batch_size: int = 8) -> np.ndarray:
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


def analyze_clusters(firms: list[dict], emb_norm: np.ndarray, k_range: range, label: str) -> dict:
    sim = emb_norm @ emb_norm.T
    dist = np.clip(1.0 - sim, 0.0, 2.0)
    np.fill_diagonal(dist, 0.0)
    # Ward on L2-normalized vectors minimizes cosine variance cleanly!
    Z = linkage(emb_norm, method="ward")
    print(f"\n=== {label} Unsupervised Cosine-Ward Silhouette Scan ===")
    best_k, best_sil = k_range[0], -1.0
    sils = {}
    for k in k_range:
        cl = fcluster(Z, t=k, criterion="maxclust") - 1
        sil = float(silhouette_score(dist, cl, metric="precomputed"))
        sils[k] = round(sil, 4)
        print(f"  k={k:2d} -> cosine silhouette = {sil:.4f}")
        if sil > best_sil:
            best_sil = sil
            best_k = k

    # Report top-3 nearest neighbors per firm
    nns = {}
    for i, f in enumerate(firms):
        s = sim[i].copy()
        s[i] = -1.0
        top3 = np.argsort(-s)[:3]
        nns[f["symbol"]] = [{"symbol": firms[j]["symbol"], "name": firms[j]["name"], "cos": round(float(s[j]), 3)} for j in top3]

    # Print member lists for candidate k values
    clusters_by_k = {}
    for k in k_range:
        cl = fcluster(Z, t=k, criterion="maxclust") - 1
        groups = {}
        for i, c in enumerate(cl):
            groups.setdefault(int(c), []).append(f"{firms[i]['symbol']} ({firms[i]['name']})")
        clusters_by_k[str(k)] = groups

    print(f"\nBest silhouette k={best_k} ({best_sil:.4f}) for {label}:")
    for cid, members in sorted(clusters_by_k[str(best_k)].items()):
        print(f"  Cluster {cid} ({len(members):2d}): {', '.join(members)}")

    return {"best_k": best_k, "silhouettes": sils, "clusters_by_k": clusters_by_k, "top3_neighbors": nns}


def main() -> None:
    meta_path = OUT_DIR / "constituents_and_logos.json"
    firms = json.loads(meta_path.read_text())
    dax_firms = [f for f in firms if f["index"] == "DAX40"]
    sp_firms = [f for f in firms if f["index"] == "SP100"]
    assert len(dax_firms) == 40 and len(sp_firms) == 100

    min_len = min(len(f["description"]) for f in firms)
    print(f"Loaded {len(dax_firms)} DAX 40 + {len(sp_firms)} S&P 100 firms (min desc={min_len} chars).")
    assert min_len >= 120, f"Descriptions too short (min={min_len}); re-fetch descriptions first!"

    t0 = time.time()
    hf_id = "nvidia/Nemotron-3-Embed-8B-BF16"
    rev = "13f9e0c9178f17da61b3f311a40b7c5b4d47860f"
    adapter = str(RUNS_DIR / "companysim_nemotron3_8b_flagship_mrl/checkpoint-600")
    print(f"Loading flagship A5 CompanySim-Nemotron3-8B from {adapter}...")
    tokenizer = AutoTokenizer.from_pretrained(hf_id, revision=rev, cache_dir=LOCAL_HF_HUB, local_files_only=True, trust_remote_code=True)
    tokenizer.padding_side = "right"
    base = AutoModel.from_pretrained(hf_id, revision=rev, cache_dir=LOCAL_HF_HUB, local_files_only=True, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map={"": 0})
    model = PeftModel.from_pretrained(base, adapter)
    model = model.merge_and_unload()
    model.eval()
    print(f"Model loaded on CUDA:0 in {time.time() - t0:.1f}s.")

    t1 = time.time()
    dax_texts = [f["description"] for f in dax_firms]
    sp_texts = [f["description"] for f in sp_firms]
    dax_raw = encode_texts(model, tokenizer, dax_texts, prefix="passage: ", max_length=1024, batch_size=8)
    sp_raw = encode_texts(model, tokenizer, sp_texts, prefix="passage: ", max_length=1024, batch_size=8)
    print(f"Encoded 140 firms in {time.time() - t1:.1f}s -> DAX {dax_raw.shape}, SP100 {sp_raw.shape}")

    dax_1024 = l2_norm(dax_raw[:, :1024])
    dax_4096 = l2_norm(dax_raw)
    sp_1024 = l2_norm(sp_raw[:, :1024])
    sp_4096 = l2_norm(sp_raw)

    np.savez_compressed(
        OUT_DIR / "companysim_a5_embeddings.npz",
        dax_raw=dax_raw.astype(np.float16),
        sp_raw=sp_raw.astype(np.float16),
        dax_1024=dax_1024.astype(np.float32),
        dax_4096=dax_4096.astype(np.float32),
        sp_1024=sp_1024.astype(np.float32),
        sp_4096=sp_4096.astype(np.float32),
    )

    rep = {
        "dax40": analyze_clusters(dax_firms, dax_1024, range(5, 11), "DAX 40 (A5 1024d)"),
        "sp100": analyze_clusters(sp_firms, sp_1024, range(7, 14), "S&P 100 (A5 1024d)"),
    }
    (OUT_DIR / "clusters_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    print(f"\nSaved embeddings + cluster report to {OUT_DIR}")


if __name__ == "__main__":
    main()
