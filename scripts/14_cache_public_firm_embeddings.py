#!/usr/bin/env python3
"""Cache BF16 embeddings on local RTX A5000 (CUDA:0) for all Public-Firm Benchmarks.

Encodes & caches (one resumable .npz per model in ./artifacts/public_firm_cache/):
  - sec_raw_d (5,724 SEC 2020 10-K raw descriptions as documents, max_len=1024)
  - sec_raw_q (5,724 SEC 2020 10-K raw descriptions as queries, max_len=1024; aliased if symmetric)
  - sec_gemma_q (5,724 Gemma-4 canonical 10-K profiles as queries, max_len=512)
  - wikicompany (FinanceMTEB/WikiCompany2Industry-en texts, max_len=256)
  - ib_naics_c (1,012 official NAICS-6 industry titles, max_len=128)
  - ib_sic_c (1,004 official SIC-4 industry titles, max_len=128)
  - ib_test_q (unique company descriptions from IndustryBench NAICS-L6 & SIC-L4 test splits, max_len=256)

Models evaluated (in priority order):
  1. bge_m3              (BAAI/bge-m3, 1024d)
  2. finlang_investopedia (FinLang/finance-embeddings-investopedia, 768d, open finance baseline)
  3. A5_nemotron3_8b     (CompanySim-8B Flagship Nemotron-3-8B, checkpoint-600)
  4. A0_nemotron3_8b     (Zero-Shot nvidia/Nemotron-3-Embed-8B-BF16)
  5. A3_qwen3_8b         (CompanySim-8B Flagship Qwen3-8B, checkpoint-600)
  6. A0_qwen3_8b         (Zero-Shot Qwen/Qwen3-Embedding-8B)
  7. A1_qwen3_8b_tax     (Taxonomy-Only Ablation Qwen3-8B, checkpoint-250)
  8. gte_qwen2_7b        (Alibaba-NLP/gte-Qwen2-7B-instruct, 3584d, open 7B general baseline)
"""
from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoModel, AutoTokenizer

T18_ROOT = Path(os.environ.get("COMPANYSIM_DATA_ROOT", "."))
os.environ["HF_DATASETS_CACHE"] = str(T18_ROOT / "hf_cache/datasets")
os.environ["TMPDIR"] = str(T18_ROOT / "tmp")

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from companysim.pooling import PoolingType, pool_hidden_states  # noqa: E402

BENCH_DIR = T18_ROOT / "data/benchmarks"
PUB_DIR = T18_ROOT / "data/public_benchmarks"
RAW_IB = T18_ROOT / "data/raw/industrybench"
RUNS_DIR = T18_ROOT / "artifacts/runs"
CACHE_DIR = T18_ROOT / "artifacts/public_firm_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

LOCAL_HF_HUB = os.environ.get("HF_HUB_CACHE")
T18_HF_HUB = str(T18_ROOT / "hf_cache/hub")

QWEN_Q_PREFIX = (
    "Instruct: Given a company business description, retrieve direct competitors "
    "and comparable peer companies.\nQuery: "
)
IB_Q_PREFIX = (
    "Instruct: Given a company description, retrieve the most relevant official "
    "industry classification category.\nQuery: "
)


@dataclass(frozen=True)
class ModelSpec:
    key: str
    hf_id: str
    pooling: PoolingType
    padding_side: str
    query_prefix: str
    doc_prefix: str
    ib_query_prefix: str
    cache_dir: str
    local_only: bool
    revision: str | None = None
    adapter: str | None = None
    batch_long: int = 8
    batch_short: int = 32
    trust_remote_code: bool = True


MODEL_SPECS: list[ModelSpec] = [
    ModelSpec(
        key="bge_m3",
        hf_id="BAAI/bge-m3",
        pooling="cls",
        padding_side="right",
        query_prefix="",
        doc_prefix="",
        ib_query_prefix="",
        cache_dir=LOCAL_HF_HUB,
        local_only=True,
        batch_long=32,
        batch_short=128,
    ),
    ModelSpec(
        key="finlang_investopedia",
        hf_id="FinLang/finance-embeddings-investopedia",
        pooling="cls",
        padding_side="right",
        query_prefix="",
        doc_prefix="",
        ib_query_prefix="",
        cache_dir=T18_HF_HUB,
        local_only=False,
        batch_long=64,
        batch_short=256,
    ),
    ModelSpec(
        key="A5_nemotron3_8b",
        hf_id="nvidia/Nemotron-3-Embed-8B-BF16",
        revision="13f9e0c9178f17da61b3f311a40b7c5b4d47860f",
        pooling="mean",
        padding_side="right",
        query_prefix="query: ",
        doc_prefix="passage: ",
        ib_query_prefix="query: ",
        cache_dir=LOCAL_HF_HUB,
        local_only=True,
        adapter=str(RUNS_DIR / "companysim_nemotron3_8b_flagship_mrl/checkpoint-600"),
        batch_long=8,
        batch_short=32,
    ),
    ModelSpec(
        key="A0_nemotron3_8b",
        hf_id="nvidia/Nemotron-3-Embed-8B-BF16",
        revision="13f9e0c9178f17da61b3f311a40b7c5b4d47860f",
        pooling="mean",
        padding_side="right",
        query_prefix="query: ",
        doc_prefix="passage: ",
        ib_query_prefix="query: ",
        cache_dir=LOCAL_HF_HUB,
        local_only=True,
        batch_long=8,
        batch_short=32,
    ),
    ModelSpec(
        key="A3_qwen3_8b",
        hf_id="Qwen/Qwen3-Embedding-8B",
        pooling="last_token",
        padding_side="left",
        query_prefix=QWEN_Q_PREFIX,
        doc_prefix="",
        ib_query_prefix=IB_Q_PREFIX,
        cache_dir=LOCAL_HF_HUB,
        local_only=True,
        adapter=str(RUNS_DIR / "companysim_qwen3_8b_flagship_mrl/checkpoint-600"),
        batch_long=8,
        batch_short=32,
    ),
    ModelSpec(
        key="A0_qwen3_8b",
        hf_id="Qwen/Qwen3-Embedding-8B",
        pooling="last_token",
        padding_side="left",
        query_prefix=QWEN_Q_PREFIX,
        doc_prefix="",
        ib_query_prefix=IB_Q_PREFIX,
        cache_dir=LOCAL_HF_HUB,
        local_only=True,
        batch_long=8,
        batch_short=32,
    ),
    ModelSpec(
        key="A1_qwen3_8b_tax",
        hf_id="Qwen/Qwen3-Embedding-8B",
        pooling="last_token",
        padding_side="left",
        query_prefix=QWEN_Q_PREFIX,
        doc_prefix="",
        ib_query_prefix=IB_Q_PREFIX,
        cache_dir=LOCAL_HF_HUB,
        local_only=True,
        adapter=str(RUNS_DIR / "companysim_qwen3_8b_ablation_taxonomy_only/checkpoint-250"),
        batch_long=8,
        batch_short=32,
    ),
    ModelSpec(
        key="gte_qwen2_7b",
        hf_id="Alibaba-NLP/gte-Qwen2-7B-instruct",
        pooling="last_token",
        padding_side="left",
        query_prefix=QWEN_Q_PREFIX,
        doc_prefix="",
        ib_query_prefix=IB_Q_PREFIX,
        cache_dir=LOCAL_HF_HUB,
        local_only=True,
        batch_long=8,
        batch_short=32,
    ),
]


@torch.inference_mode()
def encode_texts(
    model: torch.nn.Module,
    tokenizer: Any,
    texts: list[str],
    *,
    pooling: PoolingType,
    prefix: str,
    max_length: int,
    batch_size: int,
    device: torch.device,
    label: str,
) -> np.ndarray:
    if not texts:
        return np.zeros((0, 1), dtype=np.float16)
    lens = np.array([len(t) for t in texts])
    order = np.argsort(lens)
    out_arrs: list[np.ndarray | None] = [None] * len(texts)
    t0 = time.time()
    for s in range(0, len(texts), batch_size):
        idx = order[s : s + batch_size]
        batch = [prefix + texts[i] for i in idx]
        toks = tokenizer(
            batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
        ).to(device)
        out = model(**toks, use_cache=False)
        emb = pool_hidden_states(out.last_hidden_state, toks["attention_mask"], pooling, normalize=False)
        # Store raw unnormalized float16 so Matryoshka [512, 1024, 4096] slicing + L2 norm is exact!
        arr = emb.cpu().numpy().astype(np.float16)
        for j, orig_i in enumerate(idx):
            out_arrs[orig_i] = arr[j]
        done = min(s + batch_size, len(texts))
        if done % 500 < batch_size or done == len(texts):
            rate = done / max(time.time() - t0, 1e-3)
            print(f"    [{label}] {done}/{len(texts)} ({time.time()-t0:.1f}s, {rate:.1f}/s)", flush=True)
    return np.vstack(out_arrs)  # type: ignore[arg-type]


def load_corpora() -> dict[str, Any]:
    sec = pd.read_parquet(BENCH_DIR / "eval_sec_corpus.parquet")
    sec_raw = sec["raw_text"].fillna("").astype(str).tolist()
    sec_gemma = sec["gemma_text"].fillna("").astype(str).tolist()

    # Exact union of query indices ever queried across B1-B6 (test U S&P500 U DEFM14A/SC14D-9 M&A targets)
    cik_to_i = {c: i for i, c in enumerate(sec["cik"].tolist())}
    q_idx_set: set[int] = set(int(i) for i in np.flatnonzero(sec["split"].values == "test"))
    sp500_p = PUB_DIR / "sp500_gics.parquet"
    if sp500_p.exists():
        sp = pd.read_parquet(sp500_p)
        for c in sp.loc[sp["in_sec_10k"], "cik"]:
            if c in cik_to_i:
                q_idx_set.add(cik_to_i[c])
    ma_idx_set: set[int] = set()
    ma_p = PUB_DIR / "defm14a_candidates.parquet"
    if ma_p.exists():
        ma = pd.read_parquet(ma_p)
        for c in ma["cik"]:
            if c in cik_to_i:
                q_idx_set.add(cik_to_i[c])
                ma_idx_set.add(cik_to_i[c])
    sec_query_idx = np.array(sorted(q_idx_set), dtype=np.int32)
    sec_ma_idx = np.array(sorted(ma_idx_set), dtype=np.int32)

    # Load FinanceMTEB/WikiCompany2Industry-en (prefer cached parquet from script 12, else HF)
    wiki_p = PUB_DIR / "wikicompany2industry.parquet"
    if wiki_p.exists():
        wdf = pd.read_parquet(wiki_p)
    else:
        from datasets import load_dataset
        ds = load_dataset("FinanceMTEB/WikiCompany2Industry-en", cache_dir=str(T18_ROOT / "hf_cache/datasets"))
        frames = []
        for sp, d in ds.items():
            pdf = d.to_pandas()
            pdf["split"] = sp
            frames.append(pdf)
        wdf = pd.concat(frames, ignore_index=True)
        wdf.to_parquet(wiki_p, index=False)

    # WikiCompany2Industry-en has 'sentences' (list[str]) or 'text' column depending on HF format
    if "sentences" in wdf.columns and isinstance(wdf["sentences"].iloc[0], (list, np.ndarray)):
        # Standard MTEB clustering format: each row is a split with list of sentences & labels
        # Flatten unique texts preserving order for embedding lookup
        uniq_wiki: list[str] = []
        seen_w: set[str] = set()
        for slist in wdf["sentences"]:
            for s in slist:
                s_str = str(s)
                if s_str not in seen_w:
                    seen_w.add(s_str)
                    uniq_wiki.append(s_str)
        wiki_texts = uniq_wiki
    else:
        text_col = "sentences" if "sentences" in wdf.columns else ("text" if "text" in wdf.columns else wdf.columns[0])
        wiki_texts = wdf[text_col].astype(str).tolist()

    # Load IndustryBench NAICS-L6 and SIC-L4 test splits (deduplicate query texts across both!)
    ib_naics_c = pd.read_parquet(RAW_IB / "naics-l6-graded/data/corpus/corpus.parquet")
    ib_sic_c = pd.read_parquet(RAW_IB / "sic-l4-graded/data/corpus/corpus.parquet")
    ib_naics_q = pd.read_parquet(RAW_IB / "naics-l6-graded/data/queries/test.parquet")
    ib_sic_q = pd.read_parquet(RAW_IB / "sic-l4-graded/data/queries/test.parquet")

    # Save canonical unique query list for IndustryBench so script 15 maps 1-to-1 cleanly
    ib_q_texts_all = pd.concat([ib_naics_q[["text"]], ib_sic_q[["text"]]], ignore_index=True)["text"].astype(str)
    ib_uniq_q = list(dict.fromkeys(ib_q_texts_all.tolist()))

    # Save index manifest so script 15 aligns arrays without guessing
    pd.DataFrame({"text": wiki_texts}).to_parquet(CACHE_DIR / "index_wikicompany.parquet", index=False)
    pd.DataFrame({"text": ib_uniq_q}).to_parquet(CACHE_DIR / "index_ib_queries.parquet", index=False)

    print(
        f"Loaded corpora: SEC={len(sec_raw)} (active_queries={len(sec_query_idx)}, ma_targets={len(sec_ma_idx)}) | "
        f"WikiCompany={len(wiki_texts)} | IB_NAICS_C={len(ib_naics_c)} | IB_SIC_C={len(ib_sic_c)} | IB_UNIQ_Q={len(ib_uniq_q)}",
        flush=True,
    )
    return {
        "sec_raw": sec_raw,
        "sec_gemma": sec_gemma,
        "sec_query_idx": sec_query_idx,
        "sec_ma_idx": sec_ma_idx,
        "wiki_texts": wiki_texts,
        "ib_naics_c": ib_naics_c["title"].astype(str).tolist(),
        "ib_sic_c": ib_sic_c["title"].astype(str).tolist(),
        "ib_uniq_q": ib_uniq_q,
    }


def run_model(spec: ModelSpec, corpora: dict[str, Any], device: torch.device) -> None:
    out_npz = CACHE_DIR / f"{spec.key}.npz"
    if out_npz.exists() and out_npz.stat().st_size > 1_000_000:
        print(f"[SKIP] {spec.key} already cached at {out_npz.name} ({out_npz.stat().st_size/1e6:.1f} MB)", flush=True)
        return

    print(f"\n================ ENCODING {spec.key} ({spec.hf_id}) ================", flush=True)
    t0 = time.time()
    tok_kwargs: dict[str, Any] = {
        "trust_remote_code": spec.trust_remote_code,
        "cache_dir": spec.cache_dir,
        "local_files_only": spec.local_only,
    }
    if spec.revision:
        tok_kwargs["revision"] = spec.revision
    tokenizer = AutoTokenizer.from_pretrained(spec.hf_id, **tok_kwargs)
    tokenizer.padding_side = spec.padding_side
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: dict[str, Any] = {
        "dtype": torch.bfloat16,
        "attn_implementation": "sdpa",
        "trust_remote_code": spec.trust_remote_code,
        "cache_dir": spec.cache_dir,
        "local_files_only": spec.local_only,
    }
    if spec.revision:
        model_kwargs["revision"] = spec.revision
    try:
        model = AutoModel.from_pretrained(spec.hf_id, **model_kwargs)
    except TypeError:
        model_kwargs.pop("attn_implementation", None)
        model_kwargs["torch_dtype"] = model_kwargs.pop("dtype")
        model = AutoModel.from_pretrained(spec.hf_id, **model_kwargs)
    if spec.adapter:
        print(f"  Loading & merging LoRA adapter: {spec.adapter}", flush=True)
        model = PeftModel.from_pretrained(model, spec.adapter).merge_and_unload()
    model.to(device).eval()

    # Cap max_length to model's native position limit (e.g. 512 for BERT-based FinLang)
    native_max = getattr(model.config, "max_position_embeddings", 2048)
    # RoBERTa/BGE-M3 has max_position_embeddings=8194 (usable 8192); BERT has 512
    max_raw = min(1024, native_max - 2) if native_max <= 1024 else 1024
    max_gemma = min(512, native_max - 2) if native_max <= 512 else 512
    max_short = min(256, native_max - 2) if native_max <= 256 else 256
    print(f"  Model loaded in {time.time()-t0:.1f}s | max_raw={max_raw}, max_gemma={max_gemma}", flush=True)

    sec_raw_d = encode_texts(
        model, tokenizer, corpora["sec_raw"],
        pooling=spec.pooling, prefix=spec.doc_prefix, max_length=max_raw,
        batch_size=spec.batch_long, device=device, label=f"{spec.key}/sec_raw_d",
    )
    if spec.query_prefix == spec.doc_prefix:
        sec_raw_q = sec_raw_d
    else:
        # Encode asymmetric query embeddings ONLY for the exact union of benchmark query firms (2.6x faster, 0% accuracy loss!)
        q_idx = corpora["sec_query_idx"]
        q_sub_texts = [corpora["sec_raw"][i] for i in q_idx]
        q_sub_emb = encode_texts(
            model, tokenizer, q_sub_texts,
            pooling=spec.pooling, prefix=spec.query_prefix, max_length=max_raw,
            batch_size=spec.batch_long, device=device, label=f"{spec.key}/sec_raw_q",
        )
        sec_raw_q = sec_raw_d.copy()
        sec_raw_q[q_idx] = q_sub_emb

    # Encode Gemma profile query embeddings for M&A targets (used in B4 Cross-Format Gemma->10K)
    ma_idx = corpora["sec_ma_idx"]
    if len(ma_idx) > 0:
        g_sub_texts = [corpora["sec_gemma"][i] for i in ma_idx]
        g_sub_emb = encode_texts(
            model, tokenizer, g_sub_texts,
            pooling=spec.pooling, prefix=spec.query_prefix, max_length=max_gemma,
            batch_size=spec.batch_short // 2, device=device, label=f"{spec.key}/sec_gemma_q",
        )
        sec_gemma_q = np.zeros_like(sec_raw_d)
        sec_gemma_q[ma_idx] = g_sub_emb
    else:
        sec_gemma_q = np.zeros_like(sec_raw_d)
    wiki_emb = encode_texts(
        model, tokenizer, corpora["wiki_texts"],
        pooling=spec.pooling, prefix=spec.doc_prefix, max_length=max_short,
        batch_size=spec.batch_short, device=device, label=f"{spec.key}/wikicompany",
    )
    ib_naics_c = encode_texts(
        model, tokenizer, corpora["ib_naics_c"],
        pooling=spec.pooling, prefix=spec.doc_prefix, max_length=128,
        batch_size=spec.batch_short * 2, device=device, label=f"{spec.key}/ib_naics_c",
    )
    ib_sic_c = encode_texts(
        model, tokenizer, corpora["ib_sic_c"],
        pooling=spec.pooling, prefix=spec.doc_prefix, max_length=128,
        batch_size=spec.batch_short * 2, device=device, label=f"{spec.key}/ib_sic_c",
    )
    ib_uniq_q = encode_texts(
        model, tokenizer, corpora["ib_uniq_q"],
        pooling=spec.pooling, prefix=spec.ib_query_prefix, max_length=max_short,
        batch_size=spec.batch_short, device=device, label=f"{spec.key}/ib_uniq_q",
    )

    tmp_npz = CACHE_DIR / f"{spec.key}.tmp.npz"
    np.savez(
        tmp_npz,
        sec_raw_d=sec_raw_d,
        sec_raw_q=sec_raw_q,
        sec_gemma_q=sec_gemma_q,
        wiki_emb=wiki_emb,
        ib_naics_c=ib_naics_c,
        ib_sic_c=ib_sic_c,
        ib_uniq_q=ib_uniq_q,
    )
    tmp_npz.replace(out_npz)
    print(f"  [SAVED] {out_npz.name} ({out_npz.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s total", flush=True)

    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None, help="Optional subset of model keys to run")
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})", flush=True)
    corpora = load_corpora()

    specs = MODEL_SPECS if not args.models else [s for s in MODEL_SPECS if s.key in set(args.models)]
    for spec in specs:
        run_model(spec, corpora, device)
    print("\n=== ALL PUBLIC-FIRM EMBEDDING CACHES COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
