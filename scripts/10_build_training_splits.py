#!/usr/bin/env python3
"""Phase 1 Leakage-Free Corporate-Group Splits & Multi-Pillar Training Set Builder.

Enforces ZERO leakage across ALL open corpora via deterministic GLEIF corporate-group
hashing (train=75%, val=10%, test=15%) with automated post-build leakage verification!

Inputs (all 100% open/reproducible in data/processed/):
  - sec_edgar_2020_10k.parquet         (5,724 US 10-K Item 1 descriptions + SIC-4)
  - sec_10k_gemma_profiles.parquet     (5,724 Gemma-4-26B-A4B canonical profiles)
  - sec_def14a_peers.parquet & _edges  (3,212 clean Board-Selected Peer Groups, 45,337 edges)
  - wikidata_de_en_companies.parquet   (parallel DE<->EN Wikipedia summaries + LEI/CIK)
  - exionaics_clean.parquet            (14,000+ short company descriptions + NAICS-6)
  - de_handelsregister_open.parquet    (public DE Handelsregister Unternehmensgegenstand)
  - gleif_entities.parquet             (3.52M LEIs & Level-2 corporate consolidation groups)

Outputs (data/benchmarks/):
  - split_manifest.json                (exact counts, SHA-256 hashes, leakage audit = 0)
  - train_query_groups.parquet         (6-pillar contrastive query groups strictly inside train)
  - eval_sec_corpus.parquet            (5,724 SEC 10-K firms with split, raw_text, gemma_text, sic4)
  - eval_def14a_edges.parquet          (clean 3..40 DEF 14A board peer edges with src/tgt splits)
  - eval_wikidata_de_en.parquet        (held-out val/test DE<->EN parallel evaluation pairs)
  - eval_exionaics.parquet             (full ExioNAICS corpus with train/val/test split labels)
  - eval_de_handelsregister.parquet    (balanced operating DE Handelsregister val/test benchmark)
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = REPO_ROOT / "data" / "processed"
BENCH_DIR = REPO_ROOT / "data" / "benchmarks"
EMB_DIR = REPO_ROOT / "artifacts" / "benchmarks" / "vast_sprint_20261210"

_WS_RE = re.compile(r"\s+")
_NONALNUM_RE = re.compile(r"[^a-z0-9äöüß]+")
SPLIT_SEED = "companysim_v1_20261211"


def norm_name(s: str) -> str:
    return _WS_RE.sub(" ", _NONALNUM_RE.sub(" ", str(s or "").lower().replace("&", " and "))).strip()


def text_sha1(s: str) -> str:
    return hashlib.sha1(_WS_RE.sub(" ", str(s or "").strip().lower()).encode("utf-8")).hexdigest()[:16]


def assign_split(group_id: str) -> str:
    """Deterministic corporate-group / equivalence-component split: 75% train, 10% val, 15% test."""
    h = int(hashlib.sha256(f"{SPLIT_SEED}:{group_id}".encode("utf-8")).hexdigest()[:12], 16)
    u = (h % 10000) / 10000.0
    if u < 0.75:
        return "train"
    if u < 0.85:
        return "val"
    return "test"


def unify_group_ids_by_text(df: pd.DataFrame, text_cols: list[str], gid_col: str = "corporate_group_id") -> pd.Series:
    """Union-Find closure merging entities that share either corporate_group_id OR identical normalized text.

    Guarantees mathematically ZERO exact-text leakage between train, val, and test (even for
    unlinked subsidiaries, dual-listed classes, or SPACs sharing boilerplate descriptions).
    """
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    gids = df[gid_col].astype(str).tolist()
    text_owner: dict[str, str] = {}
    for col in text_cols:
        vals = df[col].fillna("").astype(str).tolist()
        for gid, txt in zip(gids, vals):
            if len(txt) < 30:
                continue
            th = text_sha1(txt)
            prev = text_owner.get(th)
            if prev is None:
                text_owner[th] = gid
            else:
                union(prev, gid)
    return pd.Series([find(g) for g in gids], index=df.index)


def file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_unified_sec_table() -> pd.DataFrame:
    """Load all 5,724 SEC 2020 10-K firms + Gemma profiles + GLEIF corporate groups."""
    raw = pd.read_parquet(PROC_DIR / "sec_edgar_2020_10k.parquet")
    raw = raw.dropna(subset=["sic", "section_1"]).copy()
    raw["sic4"] = raw["sic"].astype(str).str.zfill(4)
    raw = raw[raw["sic4"].str.match(r"^\d{4}$") & (raw["sic4"] != "0000")].copy()
    raw["raw_text"] = raw["section_1"].str[:6000].map(lambda s: _WS_RE.sub(" ", s).strip())
    raw = raw[raw["raw_text"].str.len() >= 200].drop_duplicates(subset=["cik"]).reset_index(drop=True)

    prof = pd.read_parquet(PROC_DIR / "sec_10k_gemma_profiles.parquet")
    prof_ok = prof[(prof["ok"] == 1) & (prof["canonical_text"].str.len() >= 80)]
    prof_map = dict(zip(prof_ok["cik"].astype(str), prof_ok["canonical_text"].astype(str)))
    raw["gemma_text"] = raw["cik"].astype(str).map(prof_map).fillna("")

    # Link GLEIF corporate group via normalized legal name + Wikidata CIK->LEI
    g = pd.read_parquet(PROC_DIR / "gleif_entities.parquet", columns=["lei", "legal_name", "corporate_group_id"])
    lei_to_grp = dict(zip(g["lei"].astype(str), g["corporate_group_id"].astype(str)))
    grp_sizes = g["corporate_group_id"].value_counts()
    g["grp_size"] = g["corporate_group_id"].map(grp_sizes)
    name_to_grp: dict[str, str] = {}
    for nm, gid in zip(g.sort_values("grp_size", ascending=False)["legal_name"].astype(str), g.sort_values("grp_size", ascending=False)["corporate_group_id"].astype(str)):
        k = norm_name(nm)
        if k and len(k) >= 4 and k not in name_to_grp:
            name_to_grp[k] = gid

    cik_to_grp: dict[str, str] = {}
    wpath = PROC_DIR / "wikidata_de_en_companies.parquet"
    if wpath.exists():
        wdf = pd.read_parquet(wpath, columns=["cik", "lei", "corporate_group_id"])
        for _, r in wdf.dropna(subset=["cik"]).iterrows():
            c = str(r["cik"])
            if pd.notna(r["lei"]) and str(r["lei"]) in lei_to_grp:
                cik_to_grp[c] = lei_to_grp[str(r["lei"])]
            elif pd.notna(r["corporate_group_id"]):
                cik_to_grp[c] = str(r["corporate_group_id"])

    gids = []
    gleif_hits = 0
    for c, nm in zip(raw["cik"].astype(str), raw["name"].astype(str)):
        gid = cik_to_grp.get(c) or name_to_grp.get(norm_name(nm))
        if gid:
            gleif_hits += 1
        else:
            gid = f"CIK:{c}"
        gids.append(gid)
    raw["corporate_group_id"] = gids
    raw["corporate_group_id"] = unify_group_ids_by_text(raw, ["raw_text", "gemma_text"])
    raw["sic2"] = raw["sic4"].str[:2]
    raw["sic3"] = raw["sic4"].str[:3]
    raw["split"] = raw["corporate_group_id"].map(assign_split)

    keep = raw[["cik", "name", "tickers", "sic4", "sic3", "sic2", "sic_description", "corporate_group_id", "split", "raw_text", "gemma_text"]].copy()
    print(
        f"[SEC 10-K] {len(keep):,} firms (Gemma ok={(keep['gemma_text'].str.len()>=80).sum():,}, "
        f"GLEIF/WD grouped={gleif_hits:,}) | splits={keep['split'].value_counts().to_dict()}",
        flush=True,
    )
    return keep


def mine_sec_hard_negatives(
    sec_df: pd.DataFrame,
    peers_dir: dict[str, set[str]],
    rng: np.random.Generator,
) -> dict[str, list[int]]:
    """Build positive-aware hard negative pool (indices in sec_df) strictly inside train.

    Uses Zero-Shot Qwen3-8B embeddings (if available) to pick Top-40 nearest train neighbors
    that are NOT in the focal company's DEF 14A peer group, NOT same corporate group, and
    NOT same SIC-4 — with same-SIC-2 fallback!
    """
    train_mask = (sec_df["split"] == "train").to_numpy()
    train_idx = np.flatnonzero(train_mask)
    ciks = sec_df["cik"].astype(str).tolist()
    gids = sec_df["corporate_group_id"].astype(str).tolist()
    sic4s = sec_df["sic4"].astype(str).tolist()
    sic2s = sec_df["sic2"].astype(str).tolist()

    # Build symmetric peer exclusion sets
    peer_excl: dict[str, set[str]] = {}
    for s, ts in peers_dir.items():
        peer_excl.setdefault(s, set()).update(ts)
        for t in ts:
            peer_excl.setdefault(t, set()).add(s)

    by_sic2: dict[str, list[int]] = {}
    for i in train_idx:
        by_sic2.setdefault(sic2s[i], []).append(int(i))

    # Optional dense hard-negative mining from cached Qwen3-8B Zero-Shot raw 10-K embeddings
    emb_path = EMB_DIR / "emb_raw10k_5724_qwen3-8b.npy"
    dense_top: dict[int, list[int]] = {}
    if emb_path.exists():
        emb = np.load(emb_path).astype(np.float32)
        if emb.shape[0] == len(sec_df):
            emb = emb[:, :1024]
            emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
            T_emb = emb[train_idx]
            # Chunked cosine similarity on CPU (~1.5s total for 4,300 x 4,300!)
            bs = 512
            for start in range(0, len(train_idx), bs):
                sub_idx = train_idx[start : start + bs]
                sims = emb[sub_idx] @ T_emb.T
                k = min(60, len(train_idx))
                top_local = np.argpartition(-sims, k - 1, axis=1)[:, :k]
                for r_i, qi in enumerate(sub_idx):
                    order = top_local[r_i][np.argsort(-sims[r_i, top_local[r_i]])]
                    qc, qg, qs4 = ciks[qi], gids[qi], sic4s[qi]
                    excl = peer_excl.get(qc, set())
                    # Skip ranks 0..4 (too likely unlabeled true competitors!) -> positive-aware window [5..55]
                    cands = []
                    for rank_pos, ti_local in enumerate(order):
                        ti = int(train_idx[ti_local])
                        if ti == qi or gids[ti] == qg or ciks[ti] in excl or sic4s[ti] == qs4:
                            continue
                        if rank_pos >= 4:
                            cands.append(ti)
                        if len(cands) >= 12:
                            break
                    dense_top[int(qi)] = cands
            print(f"[HardNeg SEC] Mined positive-aware dense hard negatives for {len(dense_top):,} train firms via Qwen3-8B", flush=True)

    hard_map: dict[str, list[int]] = {}
    for qi in train_idx:
        qc, qg, qs4, qs2 = ciks[qi], gids[qi], sic4s[qi], sic2s[qi]
        excl = peer_excl.get(qc, set())
        pool = list(dense_top.get(int(qi), []))
        if len(pool) < 6:
            # Same-SIC-2 different-SIC-4 fallback
            s2_cands = [j for j in by_sic2.get(qs2, []) if j != qi and gids[j] != qg and sic4s[j] != qs4 and ciks[j] not in excl]
            if s2_cands:
                rng.shuffle(s2_cands)
                pool.extend(s2_cands[: 8 - len(pool)])
        if not pool:
            # Global train fallback
            for _ in range(20):
                j = int(rng.choice(train_idx))
                if j != qi and gids[j] != qg and sic4s[j] != qs4 and ciks[j] not in excl:
                    pool.append(j)
                    if len(pool) >= 4:
                        break
        hard_map[qc] = pool
    return hard_map


def make_group_row(
    *,
    q_id: str, q_gid: str, q_ind: str, q_txt: str,
    p_id: str, p_gid: str, p_ind: str, p_txt: str,
    neg_list: list[tuple[str, str, str, str]],
    pillar: str,
    weight: float,
) -> dict:
    return {
        "query_id": q_id,
        "query_group_id": q_gid,
        "query_industry": q_ind,
        "query_text": q_txt,
        "pos_id": p_id,
        "pos_group_id": p_gid,
        "pos_industry": p_ind,
        "pos_text": p_txt,
        "neg_ids_json": json.dumps([x[0] for x in neg_list]),
        "neg_group_ids_json": json.dumps([x[1] for x in neg_list]),
        "neg_industries_json": json.dumps([x[2] for x in neg_list]),
        "neg_texts_json": json.dumps([x[3] for x in neg_list]),
        "pillar": pillar,
        "weight": float(weight),
        "has_teacher_margin": False,
        "teacher_pos_score": 0.0,
        "teacher_neg_scores_json": "[]",
    }


def main() -> None:
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    # 1) Unified SEC 10-K table
    sec_df = build_unified_sec_table()
    sec_by_cik = {str(r["cik"]): i for i, r in sec_df.iterrows()}
    sec_split_by_cik = dict(zip(sec_df["cik"].astype(str), sec_df["split"]))
    sec_gid_by_cik = dict(zip(sec_df["cik"].astype(str), sec_df["corporate_group_id"]))

    # 2) Clean DEF 14A Board Peer Graph (3 <= n_peers <= 40)
    pm = pd.read_parquet(PROC_DIR / "sec_def14a_peers.parquet")
    valid_f = set(pm[(pm["ok"] == 1) & (pm["has_peer_group"] == 1) & (pm["n_peers"] >= 3) & (pm["n_peers"] <= 40)]["cik"].astype(str))
    edges = pd.read_parquet(PROC_DIR / "sec_def14a_peer_edges.parquet")
    edges = edges[edges["source_cik"].astype(str).isin(valid_f)].copy()
    edges["source_cik"] = edges["source_cik"].astype(str)
    edges["target_cik"] = edges["target_cik"].astype(str)
    edges["in_10k_both"] = edges["source_cik"].isin(sec_by_cik) & edges["target_cik"].isin(sec_by_cik)
    edges["source_split"] = edges["source_cik"].map(sec_split_by_cik)
    edges["target_split"] = edges["target_cik"].map(sec_split_by_cik)

    peers_dir: dict[str, set[str]] = {}
    for s, t in zip(edges["source_cik"], edges["target_cik"]):
        peers_dir.setdefault(s, set()).add(t)

    print(
        f"[DEF 14A Clean Edges] total={len(edges):,} | in_10k_both={int(edges['in_10k_both'].sum()):,} | "
        f"strict_train_both={int(((edges['source_split']=='train') & (edges['target_split']=='train')).sum()):,} | "
        f"val_queries={edges[edges['source_split']=='val']['source_cik'].nunique():,} | "
        f"test_queries={edges[edges['source_split']=='test']['source_cik'].nunique():,}",
        flush=True,
    )

    sec_hard_negs = mine_sec_hard_negatives(sec_df, peers_dir, rng)
    train_rows: list[dict] = []

    def pick_sec_text(row_i: int, mode: str) -> str:
        raw_t = sec_df.at[row_i, "raw_text"]
        gem_t = sec_df.at[row_i, "gemma_text"]
        if mode == "gemma" and len(gem_t) >= 80:
            return gem_t
        return raw_t

    # --- PILLAR 1: DEF 14A Board-Selected Comparable Peers (STRICTLY train -> train!) ---
    p1_cnt = 0
    tr_edges = edges[(edges["source_split"] == "train") & (edges["target_split"] == "train")]
    for _, er in tr_edges.iterrows():
        s_cik, t_cik = er["source_cik"], er["target_cik"]
        si, ti = sec_by_cik[s_cik], sec_by_cik[t_cik]
        if sec_df.at[si, "corporate_group_id"] == sec_df.at[ti, "corporate_group_id"]:
            continue
        # Sample mixed formats: 35% gemma->gemma, 35% raw->raw, 15% raw->gemma, 15% gemma->raw
        u = float(rng.random())
        q_mode = "gemma" if (u < 0.35 or u >= 0.85) else "raw"
        p_mode = "gemma" if (u < 0.35 or (0.70 <= u < 0.85)) else "raw"
        negs = sec_hard_negs.get(s_cik, [])
        if not negs:
            continue
        ni = int(negs[int(rng.integers(0, len(negs)))])
        neg_t = pick_sec_text(ni, p_mode)
        train_rows.append(
            make_group_row(
                q_id=f"SEC:{s_cik}", q_gid=sec_df.at[si, "corporate_group_id"], q_ind=f"SIC:{sec_df.at[si, 'sic4']}",
                q_txt=pick_sec_text(si, q_mode),
                p_id=f"SEC:{t_cik}", p_gid=sec_df.at[ti, "corporate_group_id"], p_ind=f"SIC:{sec_df.at[ti, 'sic4']}",
                p_txt=pick_sec_text(ti, p_mode),
                neg_list=[(f"SEC:{sec_df.at[ni, 'cik']}", sec_df.at[ni, "corporate_group_id"], f"SIC:{sec_df.at[ni, 'sic4']}", neg_t)],
                pillar="def14a_board_peer",
                weight=2.0,
            )
        )
        p1_cnt += 1
    print(f"  [Pillar 1: def14a_board_peer] {p1_cnt:,} train query groups", flush=True)

    # --- PILLAR 2: Multi-View Self-Supervision (Raw 10-K <-> Gemma Canonical Profile, strictly train) ---
    p2_cnt = 0
    for si in np.flatnonzero((sec_df["split"] == "train").to_numpy()):
        s_cik = sec_df.at[si, "cik"]
        gem_t = sec_df.at[si, "gemma_text"]
        if len(gem_t) < 80:
            continue
        negs = sec_hard_negs.get(s_cik, [])
        if not negs:
            continue
        ni1 = int(negs[int(rng.integers(0, len(negs)))])
        ni2 = int(negs[int(rng.integers(0, len(negs)))])
        # Raw -> Gemma
        train_rows.append(
            make_group_row(
                q_id=f"SEC:{s_cik}:raw", q_gid=sec_df.at[si, "corporate_group_id"], q_ind=f"SIC:{sec_df.at[si, 'sic4']}",
                q_txt=sec_df.at[si, "raw_text"],
                p_id=f"SEC:{s_cik}:gemma", p_gid=sec_df.at[si, "corporate_group_id"], p_ind=f"SIC:{sec_df.at[si, 'sic4']}",
                p_txt=gem_t,
                neg_list=[(f"SEC:{sec_df.at[ni1, 'cik']}", sec_df.at[ni1, "corporate_group_id"], f"SIC:{sec_df.at[ni1, 'sic4']}", pick_sec_text(ni1, "gemma"))],
                pillar="multiview_10k_gemma",
                weight=1.2,
            )
        )
        # Gemma -> Raw
        train_rows.append(
            make_group_row(
                q_id=f"SEC:{s_cik}:gemma", q_gid=sec_df.at[si, "corporate_group_id"], q_ind=f"SIC:{sec_df.at[si, 'sic4']}",
                q_txt=gem_t,
                p_id=f"SEC:{s_cik}:raw", p_gid=sec_df.at[si, "corporate_group_id"], p_ind=f"SIC:{sec_df.at[si, 'sic4']}",
                p_txt=sec_df.at[si, "raw_text"],
                neg_list=[(f"SEC:{sec_df.at[ni2, 'cik']}", sec_df.at[ni2, "corporate_group_id"], f"SIC:{sec_df.at[ni2, 'sic4']}", sec_df.at[ni2, "raw_text"])],
                pillar="multiview_10k_gemma",
                weight=1.2,
            )
        )
        p2_cnt += 2
    print(f"  [Pillar 2: multiview_10k_gemma] {p2_cnt:,} train query groups", flush=True)

    # --- PILLAR 3: Cross-Lingual DE <-> EN Parallel Companies (Wikidata/Wikipedia, strictly train) ---
    p3_cnt = 0
    wdf = pd.read_parquet(PROC_DIR / "wikidata_de_en_companies.parquet")
    # Sync corporate_group_id with SEC table whenever CIK matches!
    wdf["corporate_group_id"] = [
        sec_gid_by_cik[str(c)] if (pd.notna(c) and str(c) in sec_gid_by_cik) else str(g)
        for c, g in zip(wdf["cik"], wdf["corporate_group_id"])
    ]
    wdf["corporate_group_id"] = unify_group_ids_by_text(wdf, ["de_summary", "en_summary"])
    wdf["split"] = wdf["corporate_group_id"].map(assign_split)
    w_tr = wdf[wdf["split"] == "train"].reset_index(drop=True)
    w_tr_idx = np.arange(len(w_tr))
    for i in range(len(w_tr)):
        r = w_tr.iloc[i]
        gid = str(r["corporate_group_id"])
        ind = f"SIC:{r['sic4']}" if pd.notna(r["sic4"]) else ""
        # Pick random non-same-group negative in train
        for _ in range(10):
            j = int(rng.choice(w_tr_idx))
            if j != i and str(w_tr.at[j, "corporate_group_id"]) != gid:
                break
        neg_en_ind = f"SIC:{w_tr.at[j, 'sic4']}" if pd.notna(w_tr.at[j, "sic4"]) else ""
        # DE -> EN
        train_rows.append(
            make_group_row(
                q_id=f"WD:{r['qid']}:de", q_gid=gid, q_ind=ind, q_txt=str(r["de_summary"]),
                p_id=f"WD:{r['qid']}:en", p_gid=gid, p_ind=ind, p_txt=str(r["en_summary"]),
                neg_list=[(f"WD:{w_tr.at[j, 'qid']}:en", str(w_tr.at[j, "corporate_group_id"]), neg_en_ind, str(w_tr.at[j, "en_summary"]))],
                pillar="crosslingual_de_en",
                weight=1.5,
            )
        )
        # EN -> DE
        train_rows.append(
            make_group_row(
                q_id=f"WD:{r['qid']}:en", q_gid=gid, q_ind=ind, q_txt=str(r["en_summary"]),
                p_id=f"WD:{r['qid']}:de", p_gid=gid, p_ind=ind, p_txt=str(r["de_summary"]),
                neg_list=[(f"WD:{w_tr.at[j, 'qid']}:de", str(w_tr.at[j, "corporate_group_id"]), neg_en_ind, str(w_tr.at[j, "de_summary"]))],
                pillar="crosslingual_de_en",
                weight=1.5,
            )
        )
        p3_cnt += 2
        # Bonus bridge: if this train Wikidata firm also has a train SEC 10-K, bridge DE Wikipedia -> EN 10-K/Gemma!
        if pd.notna(r["cik"]) and str(r["cik"]) in sec_by_cik:
            si = sec_by_cik[str(r["cik"])]
            if sec_df.at[si, "split"] == "train":
                negs = sec_hard_negs.get(str(r["cik"]), [])
                if negs:
                    ni = int(negs[int(rng.integers(0, len(negs)))])
                    train_rows.append(
                        make_group_row(
                            q_id=f"WD:{r['qid']}:de", q_gid=gid, q_ind=f"SIC:{sec_df.at[si, 'sic4']}", q_txt=str(r["de_summary"]),
                            p_id=f"SEC:{r['cik']}", p_gid=gid, p_ind=f"SIC:{sec_df.at[si, 'sic4']}",
                            p_txt=pick_sec_text(si, "gemma" if rng.random() < 0.5 else "raw"),
                            neg_list=[(f"SEC:{sec_df.at[ni, 'cik']}", sec_df.at[ni, "corporate_group_id"], f"SIC:{sec_df.at[ni, 'sic4']}", pick_sec_text(ni, "gemma"))],
                            pillar="crosslingual_de_en",
                            weight=1.5,
                        )
                    )
                    p3_cnt += 1
    print(f"  [Pillar 3: crosslingual_de_en] {p3_cnt:,} train query groups (total WD={len(wdf):,}, splits={wdf['split'].value_counts().to_dict()})", flush=True)

    # --- PILLAR 4: ExioNAICS Short Descriptions (NAICS-6 positives + same-NAICS-2/3 hard negs, strictly train) ---
    p4_cnt = 0
    ex = pd.read_parquet(PROC_DIR / "exionaics_clean.parquet")
    # Also ensure any ExioNAICS company matching a SEC name inherits its SEC group_id for zero cross-corpus leakage!
    sec_norm_to_gid = {norm_name(nm): g for nm, g in zip(sec_df["name"].astype(str), sec_df["corporate_group_id"].astype(str))}
    ex["corporate_group_id"] = [
        sec_norm_to_gid.get(norm_name(nm), g) for nm, g in zip(ex["company_name"].astype(str), ex["corporate_group_id"].astype(str))
    ]
    ex["corporate_group_id"] = unify_group_ids_by_text(ex, ["description"])
    ex["split"] = ex["corporate_group_id"].map(assign_split)
    ex_tr = ex[ex["split"] == "train"].reset_index(drop=True)
    by_n6: dict[str, list[int]] = {}
    by_n3: dict[str, list[int]] = {}
    by_n2: dict[str, list[int]] = {}
    for i, (n6, n3, n2) in enumerate(zip(ex_tr["naics6"], ex_tr["naics3"], ex_tr["naics2"])):
        by_n6.setdefault(n6, []).append(i)
        by_n3.setdefault(n3, []).append(i)
        by_n2.setdefault(n2, []).append(i)

    ex_n6 = ex_tr["naics6"].tolist()
    ex_n3 = ex_tr["naics3"].tolist()
    ex_n2 = ex_tr["naics2"].tolist()
    ex_gid = ex_tr["corporate_group_id"].tolist()
    ex_id = ex_tr["exio_id"].tolist()
    ex_desc = ex_tr["description"].tolist()
    for i in range(len(ex_tr)):
        n6, n3, n2, gid = ex_n6[i], ex_n3[i], ex_n2[i], ex_gid[i]
        pos_pool = [j for j in by_n6[n6] if j != i and ex_gid[j] != gid]
        if not pos_pool:
            continue
        # Hierarchical hard negative: same NAICS-3 diff NAICS-6, else same NAICS-2 diff NAICS-6
        neg_pool = [j for j in by_n3[n3] if ex_n6[j] != n6 and ex_gid[j] != gid]
        if not neg_pool:
            neg_pool = [j for j in by_n2[n2] if ex_n6[j] != n6 and ex_gid[j] != gid]
        if not neg_pool:
            continue
        k_pos = min(2, len(pos_pool))
        chosen_pos = rng.choice(pos_pool, size=k_pos, replace=False)
        for pj in chosen_pos:
            pj = int(pj)
            nj = int(rng.choice(neg_pool))
            train_rows.append(
                make_group_row(
                    q_id=str(ex_id[i]), q_gid=str(gid), q_ind=f"NAICS:{n6}", q_txt=str(ex_desc[i]),
                    p_id=str(ex_id[pj]), p_gid=str(ex_gid[pj]), p_ind=f"NAICS:{n6}", p_txt=str(ex_desc[pj]),
                    neg_list=[(str(ex_id[nj]), str(ex_gid[nj]), f"NAICS:{ex_n6[nj]}", str(ex_desc[nj]))],
                    pillar="exionaics_naics6",
                    weight=1.0,
                )
            )
            p4_cnt += 1
    print(f"  [Pillar 4: exionaics_naics6] {p4_cnt:,} train query groups (total Exio={len(ex):,}, splits={ex['split'].value_counts().to_dict()})", flush=True)

    # --- PILLAR 5: SEC 10-K SIC-4 Peers (coverage for non-DEF14A train firms, mixed Raw/Gemma) ---
    p5_cnt = 0
    sec_tr_idx = np.flatnonzero((sec_df["split"] == "train").to_numpy())
    by_s4: dict[str, list[int]] = {}
    for i in sec_tr_idx:
        by_s4.setdefault(sec_df.at[i, "sic4"], []).append(int(i))
    for qi in sec_tr_idx:
        s4, gid, q_cik = sec_df.at[qi, "sic4"], sec_df.at[qi, "corporate_group_id"], sec_df.at[qi, "cik"]
        pos_pool = [j for j in by_s4[s4] if j != qi and sec_df.at[j, "corporate_group_id"] != gid]
        negs = sec_hard_negs.get(q_cik, [])
        if not pos_pool or not negs:
            continue
        k_pos = min(2, len(pos_pool))
        for pj in rng.choice(pos_pool, size=k_pos, replace=False):
            pj = int(pj)
            ni = int(negs[int(rng.integers(0, len(negs)))])
            mode = "gemma" if rng.random() < 0.6 else "raw"
            train_rows.append(
                make_group_row(
                    q_id=f"SEC:{q_cik}", q_gid=gid, q_ind=f"SIC:{s4}", q_txt=pick_sec_text(int(qi), mode),
                    p_id=f"SEC:{sec_df.at[pj, 'cik']}", p_gid=sec_df.at[pj, "corporate_group_id"], p_ind=f"SIC:{s4}", p_txt=pick_sec_text(pj, mode),
                    neg_list=[(f"SEC:{sec_df.at[ni, 'cik']}", sec_df.at[ni, "corporate_group_id"], f"SIC:{sec_df.at[ni, 'sic4']}", pick_sec_text(ni, mode))],
                    pillar="sec_sic4",
                    weight=0.8,
                )
            )
            p5_cnt += 1
    print(f"  [Pillar 5: sec_sic4] {p5_cnt:,} train query groups", flush=True)

    # --- PILLAR 6: Public German Handelsregister (operating non-shell, balanced per NACE-4) ---
    p6_cnt = 0
    hr = pd.read_parquet(PROC_DIR / "de_handelsregister_open.parquet")
    hr = hr[(~hr["is_holding_shell"]) & (hr["nace4"].notna()) & (hr["corporate_purpose"].str.len() >= 80)].copy()
    # Deduplicate exact corporate_purpose boilerplate strings
    hr["purpose_hash"] = hr["corporate_purpose"].map(text_sha1)
    hr = hr.drop_duplicates(subset=["purpose_hash"]).reset_index(drop=True)
    hr["split"] = hr["corporate_group_id"].map(assign_split)
    hr["nace2"] = hr["nace4"].str[:2]

    hr_tr = hr[hr["split"] == "train"].reset_index(drop=True)
    # Cap at 60 companies per NACE-4 class for balanced German industry diversity (~14,000 firms)
    hr_tr_bal = hr_tr.groupby("nace4", group_keys=False).apply(lambda g: g.sample(n=min(len(g), 60), random_state=42)).reset_index(drop=True)
    by_de_n4: dict[str, list[int]] = {}
    by_de_n2: dict[str, list[int]] = {}
    for i, (n4, n2) in enumerate(zip(hr_tr_bal["nace4"], hr_tr_bal["nace2"])):
        by_de_n4.setdefault(n4, []).append(i)
        by_de_n2.setdefault(n2, []).append(i)

    hr_n4 = hr_tr_bal["nace4"].tolist()
    hr_n2 = hr_tr_bal["nace2"].tolist()
    hr_gid = hr_tr_bal["corporate_group_id"].tolist()
    hr_id = hr_tr_bal["hr_id"].tolist()
    hr_purp = hr_tr_bal["corporate_purpose"].tolist()

    for i in range(len(hr_tr_bal)):
        n4, n2, gid = hr_n4[i], hr_n2[i], hr_gid[i]
        pos_pool = [j for j in by_de_n4[n4] if j != i and hr_gid[j] != gid]
        if not pos_pool:
            continue
        # Fast rejection sampling from same-NACE-2 pool (O(1) instead of O(|NACE-2|) scan!)
        n2_pool = by_de_n2[n2]
        nj = -1
        for _ in range(25):
            cand = n2_pool[int(rng.integers(0, len(n2_pool)))]
            if hr_n4[cand] != n4 and hr_gid[cand] != gid:
                nj = cand
                break
        if nj < 0:
            continue
        pj = int(pos_pool[int(rng.integers(0, len(pos_pool)))])
        train_rows.append(
            make_group_row(
                q_id=f"DEHR:{hr_id[i]}", q_gid=str(gid), q_ind=f"NACE:{n4}", q_txt=str(hr_purp[i]),
                p_id=f"DEHR:{hr_id[pj]}", p_gid=str(hr_gid[pj]), p_ind=f"NACE:{n4}", p_txt=str(hr_purp[pj]),
                neg_list=[(f"DEHR:{hr_id[nj]}", str(hr_gid[nj]), f"NACE:{hr_n4[nj]}", str(hr_purp[nj]))],
                pillar="de_hr_nace4",
                weight=0.6,
            )
        )
        p6_cnt += 1
    print(f"  [Pillar 6: de_hr_nace4] {p6_cnt:,} train query groups (operating unique DE HR={len(hr):,})", flush=True)

    # Shuffle & save train_query_groups.parquet
    train_df = pd.DataFrame(train_rows).sample(frac=1.0, random_state=42).reset_index(drop=True)
    train_path = BENCH_DIR / "train_query_groups.parquet"
    train_df.to_parquet(train_path, index=False)

    # Save frozen evaluation benchmark tables
    sec_eval_path = BENCH_DIR / "eval_sec_corpus.parquet"
    sec_df.to_parquet(sec_eval_path, index=False)

    edges_eval_path = BENCH_DIR / "eval_def14a_edges.parquet"
    edges.to_parquet(edges_eval_path, index=False)

    wd_eval_path = BENCH_DIR / "eval_wikidata_de_en.parquet"
    wdf.to_parquet(wd_eval_path, index=False)

    ex_eval_path = BENCH_DIR / "eval_exionaics.parquet"
    ex.to_parquet(ex_eval_path, index=False)

    # Balanced operating German Handelsregister eval pool (val + test, max 40/class, ~5,000 firms)
    hr_eval = hr[hr["split"].isin(["val", "test"])].groupby("nace4", group_keys=False).apply(
        lambda g: g.sample(n=min(len(g), 40), random_state=42)
    ).reset_index(drop=True)
    hr_eval_path = BENCH_DIR / "eval_de_handelsregister.parquet"
    hr_eval[["hr_id", "legal_name", "nace4", "nace2", "nace_title_de", "corporate_group_id", "split", "corporate_purpose"]].to_parquet(
        hr_eval_path, index=False
    )

    # === STRICT ZERO-LEAKAGE AUDIT ===
    print("\n=== RUNNING AUTOMATED ZERO-LEAKAGE AUDIT ===", flush=True)
    tr_gids = set(train_df["query_group_id"]) | set(train_df["pos_group_id"])
    for js in train_df["neg_group_ids_json"]:
        tr_gids.update(json.loads(js))

    val_test_gids = (
        set(sec_df[sec_df["split"] != "train"]["corporate_group_id"])
        | set(wdf[wdf["split"] != "train"]["corporate_group_id"])
        | set(ex[ex["split"] != "train"]["corporate_group_id"])
        | set(hr_eval["corporate_group_id"])
    )
    gid_overlap = tr_gids & val_test_gids
    assert len(gid_overlap) == 0, f"LEAKAGE DETECTED! {len(gid_overlap)} corporate_group_ids overlap train and val/test!"

    # Text-hash leakage check on SEC & ExioNAICS & Wikidata
    tr_hashes = set(train_df["query_text"].map(text_sha1)) | set(train_df["pos_text"].map(text_sha1))
    vt_sec_hashes = set(sec_df[sec_df["split"] != "train"]["raw_text"].map(text_sha1)) | set(sec_df[(sec_df["split"] != "train") & (sec_df["gemma_text"].str.len() >= 80)]["gemma_text"].map(text_sha1))
    vt_ex_hashes = set(ex[ex["split"] != "train"]["description"].map(text_sha1))
    vt_wd_hashes = set(wdf[wdf["split"] != "train"]["de_summary"].map(text_sha1)) | set(wdf[wdf["split"] != "train"]["en_summary"].map(text_sha1))
    text_overlap_sec = len(tr_hashes & vt_sec_hashes)
    text_overlap_ex = len(tr_hashes & vt_ex_hashes)
    text_overlap_wd = len(tr_hashes & vt_wd_hashes)
    print(f"  corporate_group_id overlap (train vs val/test): {len(gid_overlap)}  [PASS]")
    print(f"  exact text_hash overlap: SEC={text_overlap_sec}, ExioNAICS={text_overlap_ex}, Wikidata={text_overlap_wd}")
    assert text_overlap_sec == 0 and text_overlap_ex == 0 and text_overlap_wd == 0, (
        f"TEXT LEAKAGE DETECTED! SEC={text_overlap_sec}, Exio={text_overlap_ex}, WD={text_overlap_wd}"
    )

    manifest = {
        "split_seed": SPLIT_SEED,
        "split_ratios": {"train": 0.75, "val": 0.10, "test": 0.15},
        "total_train_query_groups": int(len(train_df)),
        "train_by_pillar": train_df["pillar"].value_counts().to_dict(),
        "eval_corpora": {
            "sec_10k_total": int(len(sec_df)),
            "sec_10k_splits": sec_df["split"].value_counts().to_dict(),
            "def14a_val_queries": int(edges[edges["source_split"] == "val"]["source_cik"].nunique()),
            "def14a_test_queries": int(edges[edges["source_split"] == "test"]["source_cik"].nunique()),
            "wikidata_de_en_total": int(len(wdf)),
            "wikidata_de_en_splits": wdf["split"].value_counts().to_dict(),
            "exionaics_total": int(len(ex)),
            "exionaics_splits": ex["split"].value_counts().to_dict(),
            "de_handelsregister_eval": int(len(hr_eval)),
            "de_handelsregister_eval_splits": hr_eval["split"].value_counts().to_dict(),
        },
        "leakage_audit": {
            "corporate_group_overlap": len(gid_overlap),
            "sec_text_hash_overlap": text_overlap_sec,
            "exionaics_text_hash_overlap": text_overlap_ex,
            "wikidata_text_hash_overlap": text_overlap_wd,
        },
        "sha256": {
            p.name: file_sha256(p)
            for p in [train_path, sec_eval_path, edges_eval_path, wd_eval_path, ex_eval_path, hr_eval_path]
        },
    }
    manifest_path = BENCH_DIR / "split_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"\n=== SPLIT MANIFEST WRITTEN -> {manifest_path} ===", flush=True)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
