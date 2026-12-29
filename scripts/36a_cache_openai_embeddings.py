#!/usr/bin/env python3
"""Cache OpenAI text-embedding-3-large (3072d) & text-embedding-3-small (1536d) embeddings
across every CompanySim benchmark corpus.

Reads OPENAI_API_KEY from environment or repo .env (never logs or writes the secret).
Saves per-array resumable .npy files under $COMPANYSIM_DATA_ROOT/artifacts/openai_cache/,
then writes:
  1. $COMPANYSIM_DATA_ROOT/artifacts/public_firm_cache/{key}.npz
     (exact schema of 14_cache_public_firm_embeddings.py)
  2. $COMPANYSIM_DATA_ROOT/artifacts/openai_cache/{key}_extra.npz
     (exio, wd_test_de, wd_test_en, wd_152_de_masked, wd_152_en_masked,
      de_hr, ipo_raw, ipo_masked, dach_raw, dach_masked)
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
T18_ROOT = Path(os.environ.get("COMPANYSIM_DATA_ROOT", "."))
BENCH_DIR = T18_ROOT / "data/benchmarks"
PUB_DIR = T18_ROOT / "data/public_benchmarks"
PE_DIR = PUB_DIR / "pe_applications"
RAW_IB = T18_ROOT / "data/raw/industrybench"
PF_CACHE_DIR = T18_ROOT / "artifacts/public_firm_cache"
OA_CACHE_DIR = T18_ROOT / "artifacts/openai_cache"
OA_CACHE_DIR.mkdir(parents=True, exist_ok=True)

_SUFFIX_EN = re.compile(
    r"\b(inc\.?|incorporated|corp\.?|corporation|co\.?|company|ltd\.?|limited|llc|lp|plc|nv|sa|ag|gmbh|se|holdings?|group|international|intl|technologies|technology|therapeutics|biosciences|pharmaceuticals|financial|bancorp|solutions|systems|services|enterprises|brands|partners|industries|global|the)\b",
    re.I,
)
_SUFFIX_DE = re.compile(
    r"\b(gmbh|co\.?|kg|ag|se|mbh|ug|ohg|kgaa|group|gruppe|holding|holdings|international|deutschland|germany|technology|technologies|systems|solutions|services|bau|holding)\b",
    re.I,
)


def mask_company_text(text: str, name: str, ticker: str = "", lang: str = "en") -> tuple[str, int]:
    """Exact masking function from 34_pe_blind_teaser_and_spotcheck.py."""
    placeholder = "The Company" if lang == "en" else "Das Unternehmen"
    cands: list[str] = []
    nm_clean = re.sub(r"\s+", " ", (name or "").strip())
    if nm_clean:
        cands.append(nm_clean)
        nm_slash = re.sub(r"\s*/\s*[A-Z]{2,3}\b", "", nm_clean).strip()
        if nm_slash:
            cands.append(nm_slash)
        suf = _SUFFIX_EN if lang == "en" else _SUFFIX_DE
        core = re.sub(r"[^A-Za-z0-9ÄÖÜäöüß&\-\s]", " ", suf.sub(" ", nm_slash))
        core = re.sub(r"\s+", " ", core).strip()
        if len(core) >= 3:
            cands.append(core)
        toks = [t for t in core.split() if len(t) >= 4]
        if toks:
            cands.append(toks[0])
    if ticker and len(ticker.strip()) >= 2:
        cands.append(ticker.strip())
    cands = sorted(set(c for c in cands if len(c) >= 2), key=len, reverse=True)
    out = text
    n_subs = 0
    for c in cands:
        flags = 0 if (c == ticker.strip() and len(c) <= 3) else re.I
        pat = re.compile(r"(?<![A-Za-z0-9ÄÖÜäöüß])" + re.escape(c) + r"(?![A-Za-z0-9ÄÖÜäöüß])", flags)
        out, k = pat.subn(placeholder, out)
        n_subs += k
    out = re.sub(rf"(?:{re.escape(placeholder)}[\s,.'’\-]*){{2,}}", placeholder + " ", out)
    return out, n_subs


def load_api_key() -> str:
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if key:
        return key
    env_p = REPO_ROOT / ".env"
    if env_p.exists():
        for line in env_p.read_text().splitlines():
            line = line.strip()
            if line.startswith("OPENAI_API_KEY="):
                val = line.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    return val
    raise RuntimeError("OPENAI_API_KEY not found in environment or .env")


def mask_wiki_name(text: str, names: list[str], placeholder: str) -> str:
    """Exact same company-name masking logic as 24_tier2_overlap_ma_and_paired_deen.py."""
    cands: list[str] = []
    suf = re.compile(
        r"\b(inc\.?|incorporated|corp\.?|corporation|co\.?|company|ltd\.?|limited|llc|lp|plc|nv|sa|ag|gmbh|se|holdings?|group|international|the)\b",
        re.I,
    )
    for nm in names:
        nm = re.sub(r"\s*\([^)]*\)\s*", " ", str(nm or "")).strip()
        if len(nm) >= 3:
            cands.append(nm)
            core = re.sub(r"[^A-Za-z0-9ÄÖÜäöüß&\-\s]", " ", suf.sub(" ", nm))
            core = re.sub(r"\s+", " ", core).strip()
            if len(core) >= 3:
                cands.append(core)
    out = str(text or "")
    for c in sorted(set(cands), key=len, reverse=True):
        pat = re.compile(r"(?<![A-Za-z0-9ÄÖÜäöüß])" + re.escape(c) + r"(?![A-Za-z0-9ÄÖÜäöüß])", re.I)
        out = pat.sub(placeholder, out)
    return out


def sanitize_text(t: Any, max_chars: int = 20000) -> str:
    s = str(t if t is not None else "").replace("\x00", " ").strip()
    if not s:
        return " "
    if len(s) > max_chars:
        s = s[:max_chars]
    return s


def call_openai_batch(
    api_key: str,
    model: str,
    batch_texts: list[str],
    max_retries: int = 8,
) -> tuple[np.ndarray, int]:
    """Call OpenAI embeddings endpoint with exponential backoff and safe length-fallback."""
    payload = json.dumps({"model": model, "input": batch_texts}).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    for attempt in range(max_retries):
        req = urllib.request.Request(
            "https://api.openai.com/v1/embeddings",
            data=payload,
            headers=headers,
        )
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            data = sorted(body["data"], key=lambda x: x["index"])
            arr = np.asarray([d["embedding"] for d in data], dtype=np.float32)
            toks = int(body.get("usage", {}).get("total_tokens", 0))
            return arr, toks
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="ignore")
            if e.code == 400 and "maximum context length" in err_body.lower():
                # Truncate texts more aggressively and retry
                batch_texts = [t[: max(1000, int(len(t) * 0.65))] for t in batch_texts]
                payload = json.dumps({"model": model, "input": batch_texts}).encode("utf-8")
                continue
            if e.code in (429, 500, 502, 503, 504):
                wait = min(30.0, (1.6 ** attempt) + 0.5)
                time.sleep(wait)
                continue
            raise RuntimeError(f"OpenAI HTTP {e.code}: {err_body[:300]}")
        except Exception as e:
            if attempt == max_retries - 1:
                raise
            time.sleep(min(20.0, 1.5 ** attempt))
    raise RuntimeError(f"OpenAI failed after {max_retries} retries")


def embed_corpus(
    api_key: str,
    model: str,
    texts: list[str],
    out_npy: Path,
    label: str,
    max_workers: int = 8,
) -> tuple[np.ndarray, int]:
    if out_npy.exists():
        arr = np.load(out_npy)
        if arr.shape[0] == len(texts):
            print(f"  [cache] {label}: {arr.shape} ({out_npy.name})", flush=True)
            return arr, 0

    clean = [sanitize_text(t) for t in texts]
    # Build token-safe batches (max 48,000 chars or 96 texts per HTTP request)
    batches: list[tuple[int, int, list[str]]] = []
    cur: list[str] = []
    cur_chars = 0
    start_i = 0
    for i, s in enumerate(clean):
        if cur and (len(cur) >= 96 or cur_chars + len(s) > 48000):
            batches.append((start_i, i, cur))
            cur = []
            cur_chars = 0
            start_i = i
        cur.append(s)
        cur_chars += len(s)
    if cur:
        batches.append((start_i, len(clean), cur))

    t0 = time.time()
    results: list[np.ndarray | None] = [None] * len(batches)
    total_tokens = 0
    done_items = 0

    with cf.ThreadPoolExecutor(max_workers=max_workers) as ex:
        fut_to_bi = {
            ex.submit(call_openai_batch, api_key, model, b_texts): (bi, b_end - b_start)
            for bi, (b_start, b_end, b_texts) in enumerate(batches)
        }
        for fut in cf.as_completed(fut_to_bi):
            bi, b_cnt = fut_to_bi[fut]
            arr_b, toks_b = fut.result()
            results[bi] = arr_b
            total_tokens += toks_b
            done_items += b_cnt
            if done_items == len(clean) or done_items % 2000 < b_cnt:
                dt = time.time() - t0
                print(
                    f"    [{label}] {done_items:,}/{len(clean):,} docs | {total_tokens:,} tok | {dt:.1f}s",
                    flush=True,
                )

    full = np.vstack(results).astype(np.float32)  # type: ignore[arg-type]
    assert full.shape[0] == len(texts), f"Shape mismatch {full.shape} vs {len(texts)}"
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_npy.with_suffix(".tmp.npy")
    np.save(tmp, full)
    tmp.replace(out_npy)
    print(f"  [saved] {label}: shape={full.shape}, tokens={total_tokens:,}, elapsed={time.time()-t0:.1f}s", flush=True)
    return full, total_tokens


def load_all_corpora() -> dict[str, list[str]]:
    sec = pd.read_parquet(BENCH_DIR / "eval_sec_corpus.parquet")
    sec_raw = sec["raw_text"].fillna("").astype(str).tolist()
    sec_gem = [
        g if len(g) >= 80 else r
        for g, r in zip(sec["gemma_text"].fillna("").astype(str), sec_raw)
    ]

    wiki_texts = pd.read_parquet(PF_CACHE_DIR / "index_wikicompany.parquet")["text"].astype(str).tolist()
    ib_uniq_q = pd.read_parquet(PF_CACHE_DIR / "index_ib_queries.parquet")["text"].astype(str).tolist()
    ib_naics_c = pd.read_parquet(RAW_IB / "naics-l6-graded/data/corpus/corpus.parquet")["title"].astype(str).tolist()
    ib_sic_c = pd.read_parquet(RAW_IB / "sic-l4-graded/data/corpus/corpus.parquet")["title"].astype(str).tolist()

    exio = pd.read_parquet(BENCH_DIR / "eval_exionaics.parquet")["description"].astype(str).tolist()
    hr = pd.read_parquet(BENCH_DIR / "eval_de_handelsregister.parquet")["corporate_purpose"].astype(str).tolist()

    wd = pd.read_parquet(BENCH_DIR / "eval_wikidata_de_en.parquet")
    wd_test = wd[wd["split"] == "test"].reset_index(drop=True)
    wd_test_de = wd_test["de_summary"].astype(str).tolist()
    wd_test_en = wd_test["en_summary"].astype(str).tolist()

    # Exact 152 Wikipedia-to-SEC subset + masked DE/EN for paired comparison
    def14a = pd.read_parquet(BENCH_DIR / "eval_def14a_edges.parquet")
    src_ciks = set(def14a["source_cik"].astype(str))
    sec_ciks_map = {c: str(n) for c, n in zip(sec["cik"].astype(str), sec["name"].astype(str))}
    wd_152 = wd_test[
        wd_test["cik"].astype(str).isin(src_ciks) & wd_test["cik"].astype(str).isin(sec_ciks_map)
    ].reset_index(drop=True)
    wd_152_de_masked = [
        mask_wiki_name(r.de_summary, [r.de_title, r.en_title, sec_ciks_map.get(str(r.cik), "")], "Das Unternehmen")
        for r in wd_152.itertuples(index=False)
    ]
    wd_152_en_masked = [
        mask_wiki_name(r.en_summary, [r.de_title, r.en_title, sec_ciks_map.get(str(r.cik), "")], "The company")
        for r in wd_152.itertuples(index=False)
    ]

    # PE Post-2020 US IPOs (raw + masked blind teasers)
    ipo_raw_df = pd.read_parquet(PE_DIR / "post2020_ipo_benchmark_corpus.parquet")
    ipo_df = ipo_raw_df[ipo_raw_df["preipo_text_len"] >= 400].copy().reset_index(drop=True)
    ipo_raw = ipo_df["preipo_text"].astype(str).tolist()
    ipo_masked = [
        mask_company_text(str(r["preipo_text"]), str(r["name"]), str(r["ticker"] or ""), lang="en")[0]
        for _, r in ipo_df.iterrows()
    ]

    # PE German Mittelstand DACH (raw + masked blind teasers)
    dach_df = pd.read_parquet(PE_DIR / "dach_pe_portfolios_de.parquet")
    dach_raw = dach_df["description"].astype(str).tolist()
    dach_masked = [
        mask_company_text(str(r["description"]), str(r["name"]), "", lang="de")[0]
        for _, r in dach_df.iterrows()
    ]

    corpora = {
        "sec_raw": sec_raw,
        "sec_gemma": sec_gem,
        "wiki_emb": wiki_texts,
        "ib_naics_c": ib_naics_c,
        "ib_sic_c": ib_sic_c,
        "ib_uniq_q": ib_uniq_q,
        "exio": exio,
        "de_hr": hr,
        "wd_test_de": wd_test_de,
        "wd_test_en": wd_test_en,
        "wd_152_de_masked": wd_152_de_masked,
        "wd_152_en_masked": wd_152_en_masked,
        "ipo_raw": ipo_raw,
        "ipo_masked": ipo_masked,
        "dach_raw": dach_raw,
        "dach_masked": dach_masked,
    }
    print("Loaded all 16 corpora:", {k: len(v) for k, v in corpora.items()}, flush=True)
    return corpora


def main() -> None:
    api_key = load_api_key()
    corpora = load_all_corpora()

    models = [
        ("openai_3_large", "text-embedding-3-large", 0.13),
        ("openai_3_small", "text-embedding-3-small", 0.02),
    ]
    usage_summary: dict[str, Any] = {}

    for key, api_model, price_per_1m in models:
        print(f"\n================ CACHING {key} ({api_model}) ================", flush=True)
        mdir = OA_CACHE_DIR / key
        mdir.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {}
        tok_by_corpus: dict[str, int] = {}

        for cname, texts in corpora.items():
            arr, toks = embed_corpus(
                api_key, api_model, texts, mdir / f"{cname}.npy", label=f"{key}/{cname}", max_workers=8
            )
            arrays[cname] = arr
            tok_by_corpus[cname] = toks

        # Assemble exact public_firm_cache/{key}.npz (matching 14_cache_public_firm_embeddings.py)
        pf_out = PF_CACHE_DIR / f"{key}.npz"
        tmp_pf = PF_CACHE_DIR / f"{key}.tmp.npz"
        np.savez(
            tmp_pf,
            sec_raw_d=arrays["sec_raw"],
            sec_raw_q=arrays["sec_raw"],
            sec_gemma_q=arrays["sec_gemma"],
            wiki_emb=arrays["wiki_emb"],
            ib_naics_c=arrays["ib_naics_c"],
            ib_sic_c=arrays["ib_sic_c"],
            ib_uniq_q=arrays["ib_uniq_q"],
        )
        tmp_pf.replace(pf_out)
        print(f"  [ASSEMBLED] {pf_out.name} ({pf_out.stat().st_size / 1e6:.1f} MB)", flush=True)

        # Assemble openai_cache/{key}_extra.npz
        ex_out = OA_CACHE_DIR / f"{key}_extra.npz"
        tmp_ex = OA_CACHE_DIR / f"{key}_extra.tmp.npz"
        np.savez(
            tmp_ex,
            exio=arrays["exio"],
            de_hr=arrays["de_hr"],
            wd_test_de=arrays["wd_test_de"],
            wd_test_en=arrays["wd_test_en"],
            wd_152_de_masked=arrays["wd_152_de_masked"],
            wd_152_en_masked=arrays["wd_152_en_masked"],
            ipo_raw=arrays["ipo_raw"],
            ipo_masked=arrays["ipo_masked"],
            dach_raw=arrays["dach_raw"],
            dach_masked=arrays["dach_masked"],
        )
        tmp_ex.replace(ex_out)
        print(f"  [ASSEMBLED] {ex_out.name} ({ex_out.stat().st_size / 1e6:.1f} MB)", flush=True)

        tot_tok = sum(tok_by_corpus.values())
        est_usd = tot_tok / 1e6 * price_per_1m
        usage_summary[key] = {
            "api_model": api_model,
            "dim": int(arrays["sec_raw"].shape[1]),
            "tokens_new_api_calls": tot_tok,
            "est_usd_new_calls": round(est_usd, 4),
            "tokens_by_corpus": tok_by_corpus,
        }
        print(f"  [COST] {key}: {tot_tok:,} new tokens (~${est_usd:.3f})", flush=True)

    (OA_CACHE_DIR / "openai_caching_summary.json").write_text(json.dumps(usage_summary, indent=2))
    print("\n=== ALL OPENAI EMBEDDING CACHES COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
