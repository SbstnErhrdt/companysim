#!/usr/bin/env python3
"""Cache BF16 embeddings on local RTX A5000 (CUDA:0) for all Stage-2 adapters across all 16 corpora.

Uses the exact same prefixes, pooling, token caps, and .npz schema as:
  1. COMPANYSIM_DATA_ROOT/artifacts/public_firm_cache/{key}.npz
  2. COMPANYSIM_DATA_ROOT/artifacts/stage2_cache/{key}_extra.npz

Can be called for any subset of models via `--keys`. Fully resumable (skips already-cached .npz).
"""
from __future__ import annotations

import argparse
import gc
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

T18_ROOT = Path(os.environ.get("COMPANYSIM_DATA_ROOT", "."))
sys.path.insert(0, str(T18_ROOT / "pylibs_t5"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch
from peft import PeftModel
from transformers import AutoModel, AutoTokenizer
from companysim.pooling import pool_hidden_states

BENCH_DIR = T18_ROOT / "data/benchmarks"
PUB_DIR = T18_ROOT / "data/public_benchmarks"
PE_DIR = PUB_DIR / "pe_applications"
RAW_IB = T18_ROOT / "data/raw/industrybench"
RUNS_DIR = T18_ROOT / "artifacts/runs"
PF_CACHE = T18_ROOT / "artifacts/public_firm_cache"
S2_CACHE = T18_ROOT / "artifacts/stage2_cache"
S2_CACHE.mkdir(parents=True, exist_ok=True)
LOCAL_HF_HUB = "~/.cache/huggingface/hub"

QWEN_Q_PREFIX = (
    "Instruct: Given a company business description, retrieve direct competitors "
    "and comparable peer companies.\nQuery: "
)
IB_Q_PREFIX = (
    "Instruct: Given a company business description, retrieve the matching industry "
    "classification.\nQuery: "
)

_SUFFIX_EN = re.compile(
    r"\b(inc\.?|incorporated|corp\.?|corporation|co\.?|company|ltd\.?|limited|llc|lp|plc|nv|sa|ag|gmbh|se|holdings?|group|international|intl|technologies|technology|therapeutics|biosciences|pharmaceuticals|financial|bancorp|solutions|systems|services|enterprises|brands|partners|industries|global|the)\b",
    re.IGNORECASE,
)


def mask_company_text(text: str, name: str, ticker: str = "", lang: str = "en") -> str:
    placeholder = "Das Unternehmen" if lang == "de" else "The company"
    out = str(text)
    variants: list[str] = []
    if name:
        n_clean = re.sub(r"\s+", " ", str(name)).strip()
        variants.append(n_clean)
        no_paren = re.sub(r"\([^)]*\)", "", n_clean).strip()
        if len(no_paren) >= 3:
            variants.append(no_paren)
        core = _SUFFIX_EN.sub(" ", no_paren)
        core = re.sub(r"[,/&\-]+", " ", core)
        core = re.sub(r"\s+", " ", core).strip()
        if len(core) >= 3:
            variants.append(core)
            if len(core.split()) >= 2 and len(core.split()[0]) >= 5:
                variants.append(core.split()[0])
    seen = set()
    ordered = []
    for v in sorted(variants, key=len, reverse=True):
        vl = v.lower()
        if len(v) >= 3 and vl not in seen:
            seen.add(vl)
            ordered.append(v)
    for v in ordered:
        out = re.compile(r"(?<!\w)" + re.escape(v) + r"(?!\w)", re.IGNORECASE).sub(placeholder, out)
    if ticker and len(str(ticker).strip()) >= 2:
        t = str(ticker).strip()
        out = re.compile(r"(?<!\w)[\(\[\"]?" + re.escape(t) + r"[\)\]\"]?(?!\w)").sub("[TICKER]", out)
    return out


@dataclass
class AdapterSpec:
    key: str
    preset: str  # "nemotron" or "qwen3"
    adapter: str | None


ALL_SPECS = [
    # Existing models that lacked _extra.npz (for unified deterministic C7 pipeline!)
    AdapterSpec("A5_nemotron3_8b", "nemotron", str(RUNS_DIR / "companysim_nemotron3_8b_flagship_mrl/checkpoint-600")),
    AdapterSpec("A0_nemotron3_8b", "nemotron", None),
    AdapterSpec("A3_qwen3_8b", "qwen3", str(RUNS_DIR / "companysim_qwen3_8b_flagship_mrl/checkpoint-600")),
    AdapterSpec("A0_qwen3_8b", "qwen3", None),
    AdapterSpec("A1_qwen3_8b_tax", "qwen3", str(RUNS_DIR / "companysim_qwen3_8b_ablation_taxonomy_only/checkpoint-250")),
    AdapterSpec("A1_qwen3_8b_tax_500", "qwen3", str(RUNS_DIR / "companysim_qwen3_8b_ablation_taxonomy_only/checkpoint-500")),
    # New Stage-2 models
    AdapterSpec("S2_taxonly_n_200", "nemotron", str(RUNS_DIR / "stage2_taxonly_nemotron_600/checkpoint-200")),
    AdapterSpec("S2_taxonly_n_600", "nemotron", str(RUNS_DIR / "stage2_taxonly_nemotron_600/checkpoint-600")),
    AdapterSpec("S2_notax_n_600", "nemotron", str(RUNS_DIR / "stage2_notax_nemotron_600/checkpoint-600")),
    AdapterSpec("S2_taxonly_q_randneg_250", "qwen3", str(RUNS_DIR / "stage2_taxonly_qwen3_randneg_600/checkpoint-250")),
    AdapterSpec("S2_taxonly_q_randneg_500", "qwen3", str(RUNS_DIR / "stage2_taxonly_qwen3_randneg_600/checkpoint-500")),
    AdapterSpec("S2_taxonly_q_randneg_600", "qwen3", str(RUNS_DIR / "stage2_taxonly_qwen3_randneg_600/checkpoint-600")),
    AdapterSpec("S2_pre2021_n_600", "nemotron", str(RUNS_DIR / "stage2_companysim_nemotron_pre2021/checkpoint-600")),
    AdapterSpec("S2_seed123_n_600", "nemotron", str(RUNS_DIR / "stage2_companysim_nemotron_seed123/checkpoint-600")),
]


def load_corpora() -> dict[str, object]:
    sec = pd.read_parquet(BENCH_DIR / "eval_sec_corpus.parquet")
    sec_raw = [str(t)[:6000] for t in sec["raw_text"]]
    sec_gemma = [str(t) if len(str(t)) >= 80 else str(r)[:6000] for t, r in zip(sec["gemma_text"], sec["raw_text"])]

    # Active SEC query union (test U val U sp500 U M&A targets) — exact match to script 14 + val curve
    cik_to_i = {str(c).zfill(10): i for i, c in enumerate(sec["cik"].tolist())}
    q_idx_set: set[int] = set(int(i) for i in np.flatnonzero(sec["split"].isin(["test", "val"]).values))
    sp500_p = PUB_DIR / "sp500_gics.parquet"
    if sp500_p.exists():
        sp = pd.read_parquet(sp500_p)
        for c in sp.loc[sp["in_sec_10k"], "cik"]:
            c10 = str(c).zfill(10)
            if c10 in cik_to_i:
                q_idx_set.add(cik_to_i[c10])
    ma_p = PUB_DIR / "defm14a_candidates.parquet"
    if ma_p.exists():
        ma = pd.read_parquet(ma_p)
        for c in ma["cik"]:
            c10 = str(c).zfill(10)
            if c10 in cik_to_i:
                q_idx_set.add(cik_to_i[c10])
    sec_q_idx = np.array(sorted(q_idx_set), dtype=np.int32)
    sec_test_idx = np.flatnonzero(sec["split"].values == "test").astype(np.int32)

    wiki_txt = pd.read_parquet(PF_CACHE / "index_wikicompany.parquet")["text"].astype(str).tolist()
    uniq_q = pd.read_parquet(PF_CACHE / "index_ib_queries.parquet")["text"].astype(str).tolist()
    ib_naics = pd.read_parquet(RAW_IB / "naics-l6-graded/data/corpus/corpus.parquet")
    ib_sic = pd.read_parquet(RAW_IB / "sic-l4-graded/data/corpus/corpus.parquet")

    exio = pd.read_parquet(BENCH_DIR / "eval_exionaics.parquet")
    exio_test_idx = np.flatnonzero(exio["split"].values == "test").astype(np.int32)
    de_hr = pd.read_parquet(BENCH_DIR / "eval_de_handelsregister.parquet")
    de_hr_test_idx = np.flatnonzero(de_hr["split"].values == "test").astype(np.int32)
    wd = pd.read_parquet(BENCH_DIR / "eval_wikidata_de_en.parquet")
    wd_test = wd[wd["split"] == "test"].reset_index(drop=True)

    # Deduplicated 116 SEC-test parallel DE/EN Wikipedia rows (same logic as 24 & 36a)
    sec_test_ciks = set(sec.loc[sec["split"] == "test", "cik"].astype(str).str.zfill(10))
    wd_sec = wd[wd["cik"].astype(str).str.zfill(10).isin(sec_test_ciks)].drop_duplicates("cik").reset_index(drop=True)
    # Also load full 152 rows (wiki split==test & cik in eval_def14a_edges)
    def_e = pd.read_parquet(BENCH_DIR / "eval_def14a_edges.parquet")
    def_src = set(def_e["source_cik"].astype(str).str.zfill(10))
    wd_152 = wd[(wd["split"] == "test") & (wd["cik"].astype(str).str.zfill(10).isin(def_src))].reset_index(drop=True)

    # Masked paired 116
    wd_116_de_raw = wd_sec["de_summary"].astype(str).tolist()
    wd_116_en_raw = wd_sec["en_summary"].astype(str).tolist()
    wd_116_de_mask = [mask_company_text(t, n, "", "de") for t, n in zip(wd_116_de_raw, wd_sec["de_title"].astype(str))]
    wd_116_en_mask = [mask_company_text(t, n, "", "en") for t, n in zip(wd_116_en_raw, wd_sec["en_title"].astype(str))]

    ipo = pd.read_parquet(PE_DIR / "post2020_ipo_benchmark_corpus.parquet")
    ipo_raw = [str(t)[:6000] for t in ipo["preipo_text"]]
    ipo_masked = [mask_company_text(t, n, tk, "en") for t, n, tk in zip(ipo_raw, ipo["name"].astype(str), ipo["ticker"].astype(str))]

    dach = pd.read_parquet(PE_DIR / "dach_pe_portfolios_de.parquet")
    dach_raw = [str(t) for t in dach["description"]]
    dach_masked = [mask_company_text(t, n, "", "de") for t, n in zip(dach_raw, dach["name"].astype(str))]

    return {
        "sec_raw": sec_raw,
        "sec_gemma": sec_gemma,
        "sec_q_idx": sec_q_idx,
        "sec_test_idx": sec_test_idx,
        "wiki": wiki_txt,
        "ib_naics_c": [str(t) for t in ib_naics["title"]],
        "ib_sic_c": [str(t) for t in ib_sic["title"]],
        "ib_uniq_q": uniq_q,
        "exio": [str(t) for t in exio["description"]],
        "exio_test_idx": exio_test_idx,
        "de_hr": [str(t) for t in de_hr["corporate_purpose"]],
        "de_hr_test_idx": de_hr_test_idx,
        "wd_test_de": [str(t) for t in wd_test["de_summary"]],
        "wd_test_en": [str(t) for t in wd_test["en_summary"]],
        "wd_152_de": [str(t) for t in wd_152["de_summary"]],
        "wd_116_de_raw": wd_116_de_raw,
        "wd_116_en_raw": wd_116_en_raw,
        "wd_116_de_masked": wd_116_de_mask,
        "wd_116_en_masked": wd_116_en_mask,
        "ipo_raw": ipo_raw,
        "ipo_masked": ipo_masked,
        "dach_raw": dach_raw,
        "dach_masked": dach_masked,
    }


@torch.inference_mode()
def encode_list(mdl, tok, texts: list[str], prefix: str, pooling: str, max_len: int, bs: int) -> np.ndarray:
    order = np.argsort([len(t) for t in texts])
    dim = mdl.config.hidden_size
    out_arr = np.empty((len(texts), dim), dtype=np.float16)
    dev = next(mdl.parameters()).device
    for s in range(0, len(texts), bs):
        idx = order[s : s + bs]
        batch = [prefix + texts[i] for i in idx]
        enc = tok(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(dev)
        out = mdl(**enc, use_cache=False)
        emb = pool_hidden_states(out.last_hidden_state, enc["attention_mask"], pooling, normalize=False)
        out_arr[idx] = emb.float().cpu().numpy().astype(np.float16)
    return out_arr


def load_model(spec: AdapterSpec):
    if spec.preset == "nemotron":
        hf_id = "nvidia/Nemotron-3-Embed-8B-BF16"
        rev = "13f9e0c9178f17da61b3f311a40b7c5b4d47860f"
        pooling, pad_side = "mean", "right"
        q_pref, d_pref, ib_pref = "query: ", "passage: ", "query: "
    else:
        hf_id = "Qwen/Qwen3-Embedding-8B"
        rev = None
        pooling, pad_side = "last_token", "left"
        q_pref, d_pref, ib_pref = QWEN_Q_PREFIX, "", IB_Q_PREFIX

    kw = {"cache_dir": LOCAL_HF_HUB, "local_files_only": True, "trust_remote_code": True}
    if rev:
        kw["revision"] = rev
    tok = AutoTokenizer.from_pretrained(hf_id, **kw)
    tok.padding_side = pad_side
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mdl = AutoModel.from_pretrained(hf_id, dtype=torch.bfloat16, **kw).to("cuda:0")
    if spec.adapter:
        mdl = PeftModel.from_pretrained(mdl, spec.adapter)
        mdl = mdl.merge_and_unload()
    mdl.eval()
    return mdl, tok, pooling, q_pref, d_pref, ib_pref


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", type=str, default="", help="Comma-separated adapter keys (default: all available on disk)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    wanted = {k.strip() for k in args.keys.split(",") if k.strip()} if args.keys else None
    corpora = load_corpora()

    for spec in ALL_SPECS:
        if wanted is not None and spec.key not in wanted:
            continue
        if spec.adapter and not (Path(spec.adapter) / "adapter_model.safetensors").exists():
            print(f"[SKIP] {spec.key}: adapter not found at {spec.adapter}", flush=True)
            continue
        pf_path = PF_CACHE / f"{spec.key}.npz"
        ex_path = S2_CACHE / f"{spec.key}_extra.npz"
        need_pf = args.force or not pf_path.exists()
        need_ex = args.force or not ex_path.exists()
        if not need_pf and not need_ex:
            print(f"[CACHED] {spec.key}: both main & extra .npz exist", flush=True)
            continue

        t0 = time.time()
        print(f"\n=== ENCODING {spec.key} (preset={spec.preset}, need_pf={need_pf}, need_ex={need_ex}) ===", flush=True)
        mdl, tok, pooling, qp, dp, ibp = load_model(spec)

        if need_pf:
            sec_raw_d = encode_list(mdl, tok, corpora["sec_raw"], dp, pooling, 1024, 8)
            sec_q_idx = corpora["sec_q_idx"]
            sec_raw_q = sec_raw_d.copy()
            sec_raw_q[sec_q_idx] = encode_list(mdl, tok, [corpora["sec_raw"][i] for i in sec_q_idx], qp, pooling, 1024, 8)
            sec_gemma_q = np.zeros_like(sec_raw_d)
            sec_gemma_q[sec_q_idx] = encode_list(mdl, tok, [corpora["sec_gemma"][i] for i in sec_q_idx], qp, pooling, 512, 16)
            wiki_emb = encode_list(mdl, tok, corpora["wiki"], dp, pooling, 256, 32)
            ib_naics_c = encode_list(mdl, tok, corpora["ib_naics_c"], dp, pooling, 128, 64)
            ib_sic_c = encode_list(mdl, tok, corpora["ib_sic_c"], dp, pooling, 128, 64)
            ib_uniq_q = encode_list(mdl, tok, corpora["ib_uniq_q"], ibp, pooling, 256, 32)
            np.savez(
                pf_path,
                sec_raw_d=sec_raw_d, sec_raw_q=sec_raw_q, sec_gemma_q=sec_gemma_q,
                wiki_emb=wiki_emb, ib_naics_c=ib_naics_c, ib_sic_c=ib_sic_c, ib_uniq_q=ib_uniq_q,
            )
            print(f"  saved {pf_path} ({(time.time()-t0)/60:.1f}m)", flush=True)

        if need_ex:
            ex_d = encode_list(mdl, tok, corpora["exio"], dp, pooling, 256, 48)
            ex_q = np.zeros_like(ex_d)
            ex_tidx = corpora["exio_test_idx"]
            ex_q[ex_tidx] = encode_list(mdl, tok, [corpora["exio"][i] for i in ex_tidx], qp, pooling, 256, 48)
            hr_d = encode_list(mdl, tok, corpora["de_hr"], dp, pooling, 384, 32)
            hr_q = np.zeros_like(hr_d)
            hr_tidx = corpora["de_hr_test_idx"]
            hr_q[hr_tidx] = encode_list(mdl, tok, [corpora["de_hr"][i] for i in hr_tidx], qp, pooling, 384, 32)
            wd_test_de = encode_list(mdl, tok, corpora["wd_test_de"], qp, pooling, 512, 24)
            wd_test_en = encode_list(mdl, tok, corpora["wd_test_en"], dp, pooling, 512, 24)
            wd_152_de = encode_list(mdl, tok, corpora["wd_152_de"], qp, pooling, 512, 24)
            wd_116_de_raw = encode_list(mdl, tok, corpora["wd_116_de_raw"], qp, pooling, 512, 24)
            wd_116_en_raw = encode_list(mdl, tok, corpora["wd_116_en_raw"], qp, pooling, 512, 24)
            wd_116_de_masked = encode_list(mdl, tok, corpora["wd_116_de_masked"], qp, pooling, 512, 24)
            wd_116_en_masked = encode_list(mdl, tok, corpora["wd_116_en_masked"], qp, pooling, 512, 24)
            ipo_raw = encode_list(mdl, tok, corpora["ipo_raw"], qp, pooling, 1024, 8)
            ipo_masked = encode_list(mdl, tok, corpora["ipo_masked"], qp, pooling, 1024, 8)
            dach_raw = encode_list(mdl, tok, corpora["dach_raw"], qp, pooling, 512, 24)
            dach_masked = encode_list(mdl, tok, corpora["dach_masked"], qp, pooling, 512, 24)
            # Cache test sec_gemma_q for Profile->10-K retrieval (fast: 832 rows!)
            sec_tidx = corpora["sec_test_idx"]
            sec_gemma_q = np.zeros((len(corpora["sec_gemma"]), ex_d.shape[1]), dtype=np.float16)
            sec_gemma_q[sec_tidx] = encode_list(mdl, tok, [corpora["sec_gemma"][i] for i in sec_tidx], qp, pooling, 512, 24)
            np.savez(
                ex_path,
                exio_q=ex_q, exio_d=ex_d, de_hr_q=hr_q, de_hr_d=hr_d,
                wd_test_de=wd_test_de, wd_test_en=wd_test_en, wd_152_de=wd_152_de,
                wd_116_de_raw=wd_116_de_raw, wd_116_en_raw=wd_116_en_raw,
                wd_116_de_masked=wd_116_de_masked, wd_116_en_masked=wd_116_en_masked,
                ipo_raw=ipo_raw, ipo_masked=ipo_masked,
                dach_raw=dach_raw, dach_masked=dach_masked,
                sec_gemma_q=sec_gemma_q,
            )
            print(f"  saved {ex_path} ({(time.time()-t0)/60:.1f}m total)", flush=True)

        del mdl, tok
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
