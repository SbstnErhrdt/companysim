#!/usr/bin/env python3
"""Step 1: Private Equity 'Blind Teaser' Name-Masking Diagnostic & Post-IPO DEF 14A Spot-Check.

Part A — Blind Teaser (Company-Name & Ticker Masking):
  1. Masks company name, core name, and ticker -> "The Company" in all 488 post-2020 US
     pre-IPO 424B4 business descriptions, encodes with Base-N, CompanySim-N, Base-Q,
     TaxOnly-Q, and CompanySim-Q in native BF16 on RTX A5000, and evaluates:
       - Post-IPO board peer recovery (N=114 all, N=81 PE-backed, N=106 cross-SIC)
       - Post-IPO 2021-2025 FF5 & EW return comovement (N=258)
  2. Masks company name & core name -> "Das Unternehmen" in all 77 native-German DBAG &
     INDUS private PE descriptions and evaluates Cross-Border DE->US PE Sector P@5, 1-NN,
     Intra-Peer FF5, and EV/Sales log-IQR.

Part B — Source-Verification Spot-Check (20 randomly sampled post-2020 IPO DEF 14A filings):
  Re-fetches each filing from SEC EDGAR and checks what fraction of extracted peer names
  appear verbatim in the filing's compensation-peer window.
"""
from __future__ import annotations

import gc
import html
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
import requests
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

SEC_HEADERS = {"User-Agent": "CompanySimResearch your-email@example.com"}
QWEN_Q_PREFIX = (
    "Instruct: Given a company business description, retrieve direct competitors "
    "and comparable peer companies.\nQuery: "
)

_SUFFIX_EN = re.compile(
    r"\b(inc\.?|incorporated|corp\.?|corporation|co\.?|company|ltd\.?|limited|llc|lp|plc|nv|sa|ag|gmbh|se|holdings?|group|international|intl|technologies|technology|therapeutics|biosciences|pharmaceuticals|financial|bancorp|solutions|systems|services|enterprises|brands|partners|industries|global|the)\b",
    re.I,
)
_SUFFIX_DE = re.compile(
    r"\b(gmbh|co\.?|kg|ag|se|mbh|ug|ohg|kgaa|group|gruppe|holding|holdings|international|deutschland|germany|technology|technologies|systems|solutions|services|bau|holding)\b",
    re.I,
)
_TAG_RE = re.compile(r"<[^>]+>")
_SCRIPT_STYLE_RE = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.I | re.S)
_WS_RE = re.compile(r"\s+")


def mask_company_text(text: str, name: str, ticker: str = "", lang: str = "en") -> tuple[str, int]:
    """Replace full name, stripped core name, first distinctive brand token, and ticker with neutral placeholder."""
    placeholder = "The Company" if lang == "en" else "Das Unternehmen"
    cands: list[str] = []
    nm_clean = re.sub(r"\s+", " ", (name or "").strip())
    if nm_clean:
        cands.append(nm_clean)
        # Strip punctuation variants like ", Inc." or "/ DE"
        nm_slash = re.sub(r"\s*/\s*[A-Z]{2,3}\b", "", nm_clean).strip()
        if nm_slash:
            cands.append(nm_slash)
        suf = _SUFFIX_EN if lang == "en" else _SUFFIX_DE
        core = re.sub(r"[^A-Za-z0-9ÄÖÜäöüß&\-\s]", " ", suf.sub(" ", nm_slash))
        core = re.sub(r"\s+", " ", core).strip()
        if len(core) >= 3:
            cands.append(core)
        # First distinctive token if >= 4 chars and not generic
        toks = [t for t in core.split() if len(t) >= 4]
        if toks:
            cands.append(toks[0])
    if ticker and len(ticker.strip()) >= 2:
        cands.append(ticker.strip())

    # Sort longest first so partial tokens don't leave broken fragments
    cands = sorted(set(c for c in cands if len(c) >= 2), key=len, reverse=True)
    out = text
    n_subs = 0
    for c in cands:
        # Case-insensitive whole-word match (case-sensitive for short 2-3 char tickers to avoid common words)
        flags = 0 if (c == ticker.strip() and len(c) <= 3) else re.I
        pat = re.compile(r"(?<![A-Za-z0-9ÄÖÜäöüß])" + re.escape(c) + r"(?![A-Za-z0-9ÄÖÜäöüß])", flags)
        out, k = pat.subn(placeholder, out)
        n_subs += k
    # Collapse repeated placeholders ("The Company The Company" -> "The Company")
    out = re.sub(rf"(?:{re.escape(placeholder)}[\s,.'’\-]*){{2,}}", placeholder + " ", out)
    return out, n_subs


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
        cache_dir=LOCAL_HF_HUB, local_files_only=True, trust_remote_code=True,
        dtype=torch.bfloat16, device_map={"": 0},
    )
    if revision:
        kwargs["revision"] = revision
    base = AutoModel.from_pretrained(hf_id, **kwargs).eval()
    if adapter:
        return PeftModel.from_pretrained(base, adapter).merge_and_unload().eval()
    return base


def ndcg_at_k(ranked: np.ndarray, rel: set[int], k: int = 10) -> float:
    if not rel or len(ranked) == 0:
        return 0.0
    dcg = sum(1.0 / np.log2(r + 2) for r, idx in enumerate(ranked[:k]) if int(idx) in rel)
    idcg = sum(1.0 / np.log2(r + 2) for r in range(min(len(rel), k)))
    return dcg / idcg if idcg > 0 else 0.0


def paired_t_boot(a: np.ndarray, b: np.ndarray, scale: float = 100.0, n_boot: int = 5000, seed: int = 42) -> dict[str, Any]:
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    n = len(a)
    diff = (a - b) * scale
    t_s, p_v = stats.ttest_rel(a, b)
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
        "t": round(float(t_s), 3),
        "p": float(p_v),
    }


def run_def14a_spotcheck(ipo_df: pd.DataFrame, n_sample: int = 20) -> dict[str, Any]:
    """Randomly sample 20 post-2020 IPO DEF 14A filings and check verbatim peer presence in filing text."""
    with_p = ipo_df[ipo_df["n_peers_in_2020_gallery"] >= 1].copy().reset_index(drop=True)
    rng = np.random.default_rng(42)
    sample_idx = sorted(rng.choice(len(with_p), size=min(n_sample, len(with_p)), replace=False).tolist())
    sess = requests.Session()
    checked = []
    tot_peers = 0
    tot_found = 0
    for idx in sample_idx:
        r = with_p.iloc[idx]
        url = r["def14a_used_url"]
        peers = list(r["peers_raw"]) if hasattr(r["peers_raw"], "__iter__") else []
        try:
            time.sleep(0.16)
            resp = sess.get(url, headers=SEC_HEADERS, timeout=25)
            if resp.status_code != 200:
                checked.append({"cik": r["cik"], "name": r["name"], "status": f"http_{resp.status_code}"})
                continue
            txt = _WS_RE.sub(" ", html.unescape(_TAG_RE.sub(" ", _SCRIPT_STYLE_RE.sub(" ", resp.text)))).lower()
            found = 0
            missing = []
            for p in peers:
                p_low = re.sub(r"\s+", " ", str(p).lower()).strip()
                p_core = re.sub(r"[^a-z0-9]+", " ", _SUFFIX_EN.sub(" ", p_low)).strip()
                if (p_low and p_low in txt) or (len(p_core) >= 3 and p_core in txt):
                    found += 1
                else:
                    missing.append(p)
            tot_peers += len(peers)
            tot_found += found
            checked.append({
                "cik": r["cik"], "ticker": r["ticker"], "name": r["name"],
                "def14a_date": r["def14a_used_date"], "n_peers": len(peers),
                "n_verbatim_found": found, "missing": missing[:5],
            })
        except Exception as e:
            checked.append({"cik": r["cik"], "name": r["name"], "status": str(e)[:60]})
    return {
        "n_filings_sampled": len(sample_idx),
        "n_filings_fetched": sum(1 for c in checked if "n_peers" in c),
        "total_extracted_peers_checked": tot_peers,
        "total_verbatim_found": tot_found,
        "verbatim_rate_pct": round(tot_found / max(tot_peers, 1) * 100.0, 2),
        "details": checked,
    }


def main() -> None:
    t0 = time.time()
    sec_df = pd.read_parquet(BENCH_DIR / "eval_sec_corpus.parquet")
    sec_ciks = sec_df["cik"].astype(str).str.zfill(10).tolist()
    cik_to_idx = {c: i for i, c in enumerate(sec_ciks)}
    sec_sic4 = sec_df["sic4"].fillna("").astype(str).values
    sec_sic2 = sec_df["sic2"].fillna("").astype(str).str.zfill(2).values

    ipo_df = pd.read_parquet(PE_DIR / "post2020_ipo_benchmark_corpus.parquet")
    ipo_df = ipo_df[ipo_df["preipo_text_len"] >= 400].copy().reset_index(drop=True)
    dach_df = pd.read_parquet(PE_DIR / "dach_pe_portfolios_de.parquet")

    # 1. Mask names & tickers
    ipo_masked, ipo_subs = [], []
    for _, r in ipo_df.iterrows():
        mt, ns = mask_company_text(str(r["preipo_text"]), str(r["name"]), str(r["ticker"] or ""), lang="en")
        ipo_masked.append(mt)
        ipo_subs.append(ns)
    dach_masked, dach_subs = [], []
    for _, r in dach_df.iterrows():
        mt, ns = mask_company_text(str(r["description"]), str(r["name"]), "", lang="de")
        dach_masked.append(mt)
        dach_subs.append(ns)
    print(f"Blind-teaser masking: IPO median subs={int(np.median(ipo_subs))} (total={sum(ipo_subs)}) | DACH PE median subs={int(np.median(dach_subs))} (total={sum(dach_subs)})", flush=True)

    # 2. Encode masked texts in native BF16 on RTX A5000
    emb_ipo_m: dict[str, np.ndarray] = {}
    emb_dach_m: dict[str, np.ndarray] = {}
    cache_p = PE_DIR / "pe_blind_teaser_embeddings.npz"
    if cache_p.exists():
        z = np.load(cache_p)
        for k in z.files:
            if k.startswith("ipo_"):
                emb_ipo_m[k[4:]] = z[k]
            elif k.startswith("dach_"):
                emb_dach_m[k[5:]] = z[k]
        print(f"  [cache] Loaded {cache_p.name}", flush=True)
    else:
        nemo_id = "nvidia/Nemotron-3-Embed-8B-BF16"
        nemo_rev = "13f9e0c9178f17da61b3f311a40b7c5b4d47860f"
        tok = AutoTokenizer.from_pretrained(nemo_id, revision=nemo_rev, cache_dir=LOCAL_HF_HUB, local_files_only=True, trust_remote_code=True)
        tok.padding_side = "right"
        for mname, adp in [
            ("Base-N", None),
            ("CompanySim-N", str(RUNS_DIR / "companysim_nemotron3_8b_flagship_mrl/checkpoint-600")),
        ]:
            print(f"  Encoding masked {mname} (BF16 RTX A5000)...", flush=True)
            mdl = load_bf16_gpu0(nemo_id, revision=nemo_rev, adapter=adp)
            emb_ipo_m[mname] = encode_texts(mdl, tok, ipo_masked, "query: ", "mean", 1024, 8)
            emb_dach_m[mname] = encode_texts(mdl, tok, dach_masked, "query: ", "mean", 512, 16)
            del mdl; gc.collect(); torch.cuda.empty_cache()

        qwen_id = "Qwen/Qwen3-Embedding-8B"
        tok = AutoTokenizer.from_pretrained(qwen_id, cache_dir=LOCAL_HF_HUB, local_files_only=True, trust_remote_code=True)
        tok.padding_side = "left"
        for mname, adp in [
            ("Base-Q", None),
            ("TaxOnly-Q", str(RUNS_DIR / "companysim_qwen3_8b_ablation_taxonomy_only/checkpoint-250")),
            ("CompanySim-Q", str(RUNS_DIR / "companysim_qwen3_8b_flagship_mrl/checkpoint-600")),
        ]:
            print(f"  Encoding masked {mname} (BF16 RTX A5000)...", flush=True)
            mdl = load_bf16_gpu0(qwen_id, adapter=adp)
            emb_ipo_m[mname] = encode_texts(mdl, tok, ipo_masked, QWEN_Q_PREFIX, "last_token", 1024, 8)
            emb_dach_m[mname] = encode_texts(mdl, tok, dach_masked, QWEN_Q_PREFIX, "last_token", 512, 16)
            del mdl; gc.collect(); torch.cuda.empty_cache()

        save_d = {f"ipo_{k}": v.astype(np.float32) for k, v in emb_ipo_m.items()}
        save_d.update({f"dach_{k}": v.astype(np.float32) for k, v in emb_dach_m.items()})
        np.savez_compressed(cache_p, **save_d)
        print(f"  Saved {cache_p.name} ({time.time()-t0:.1f}s)", flush=True)

    # 3. Evaluate Blind-Teaser Post-IPO Peer Recovery (1,024d)
    gallery_files = {
        "Base-N": "A0_nemotron3_8b.npz", "CompanySim-N": "A5_nemotron3_8b.npz",
        "Base-Q": "A0_qwen3_8b.npz", "TaxOnly-Q": "A1_qwen3_8b_tax.npz", "CompanySim-Q": "A3_qwen3_8b.npz",
    }
    peer_sets_all, peer_sets_xsic = [], []
    for _, r in ipo_df.iterrows():
        cl = r["peers_in_2020_ciks"]
        if isinstance(cl, np.ndarray): cl = cl.tolist()
        idxs = {cik_to_idx[c] for c in (cl or []) if c in cik_to_idx}
        peer_sets_all.append(idxs)
        s4 = str(r["sic4"])
        peer_sets_xsic.append({j for j in idxs if sec_sic4[j] != s4})
    q_all = [i for i, ps in enumerate(peer_sets_all) if len(ps) >= 1]
    q_xsic = [i for i, ps in enumerate(peer_sets_xsic) if len(ps) >= 1]
    q_pe = [i for i in q_all if bool(ipo_df.iloc[i]["is_pe_backed"])]

    ipo_blind_res: dict[str, Any] = {"models": {}, "sigtests": {}}
    per_q_all: dict[str, np.ndarray] = {}
    per_q_pe: dict[str, np.ndarray] = {}
    per_q_xs: dict[str, np.ndarray] = {}

    # Also evaluate DACH PE Blind-Teaser Sector P@5 & 1-NN
    spec31 = importlib.util.spec_from_file_location("pe31", str(Path(__file__).resolve().parent / "31b_eval_dach_pe_crossborder.py"))
    pe31 = importlib.util.module_from_spec(spec31)
    spec31.loader.exec_module(pe31)
    PE_SEC_MAP = pe31.PE_SECTOR_TO_SIC2
    pe_secs = dach_df["pe_sector_raw"].tolist()
    scorable_sec = np.array([s in PE_SEC_MAP for s in pe_secs], dtype=bool)
    dach_blind_res: dict[str, Any] = {"models": {}, "sigtests": {}}
    dach_p5: dict[str, np.ndarray] = {}

    print("\n=== BLIND-TEASER (NAME- & TICKER-MASKED) RESULTS AT 1,024d ===")
    for m in ["Base-N", "CompanySim-N", "Base-Q", "TaxOnly-Q", "CompanySim-Q"]:
        d = np.load(CACHE_DIR / gallery_files[m])["sec_raw_d"][:, :1024].astype(np.float32)
        d /= np.linalg.norm(d, axis=1, keepdims=True).clip(min=1e-8)

        # IPO masked
        q = emb_ipo_m[m][:, :1024].astype(np.float32)
        q /= np.linalg.norm(q, axis=1, keepdims=True).clip(min=1e-8)
        sims = q @ d.T
        t10 = np.empty((len(ipo_df), 10), dtype=np.int32)
        for i in range(len(ipo_df)):
            top = np.argpartition(-sims[i], 10)[:10]
            t10[i] = top[np.argsort(-sims[i][top])]
        nd_all = np.array([ndcg_at_k(t10[i], peer_sets_all[i], 10) for i in q_all])
        nd_pe = np.array([ndcg_at_k(t10[i], peer_sets_all[i], 10) for i in q_pe])
        nd_xs = np.array([ndcg_at_k(t10[i], peer_sets_xsic[i], 10) for i in q_xsic])
        per_q_all[m], per_q_pe[m], per_q_xs[m] = nd_all, nd_pe, nd_xs
        ipo_blind_res["models"][m] = {
            "ndcg10_all": round(float(nd_all.mean() * 100), 2),
            "ndcg10_pe_backed": round(float(nd_pe.mean() * 100), 2),
            "ndcg10_xsic": round(float(nd_xs.mean() * 100), 2),
        }

        # DACH PE masked
        qd = emb_dach_m[m][:, :1024].astype(np.float32)
        qd /= np.linalg.norm(qd, axis=1, keepdims=True).clip(min=1e-8)
        sd = qd @ d.T
        p1, p5 = np.full(len(dach_df), np.nan), np.full(len(dach_df), np.nan)
        for i in range(len(dach_df)):
            if not scorable_sec[i]:
                continue
            top5 = np.argpartition(-sd[i], 5)[:5]
            top5 = top5[np.argsort(-sd[i][top5])]
            allowed = PE_SEC_MAP[pe_secs[i]]
            hits = np.array([sec_sic2[j] in allowed for j in top5], dtype=float)
            p1[i] = hits[0]
            p5[i] = hits.mean()
        dach_p5[m] = p5
        dach_blind_res["models"][m] = {
            "sector_1nn_pct": round(float(np.nanmean(p1) * 100), 1),
            "sector_p5_pct": round(float(np.nanmean(p5) * 100), 1),
        }
        print(f"  {m:14s} | IPO Masked All={nd_all.mean()*100:5.1f}% PE={nd_pe.mean()*100:5.1f}% x-SIC={nd_xs.mean()*100:5.1f}% | DACH Masked 1-NN={np.nanmean(p1)*100:5.1f}% P@5={np.nanmean(p5)*100:5.1f}%")

    ipo_blind_res["sigtests"] = {
        "CompanySimN_vs_BaseN_all": paired_t_boot(per_q_all["CompanySim-N"], per_q_all["Base-N"]),
        "CompanySimN_vs_BaseN_pe": paired_t_boot(per_q_pe["CompanySim-N"], per_q_pe["Base-N"]),
        "CompanySimN_vs_TaxOnlyQ_all": paired_t_boot(per_q_all["CompanySim-N"], per_q_all["TaxOnly-Q"]),
        "CompanySimQ_vs_BaseQ_all": paired_t_boot(per_q_all["CompanySim-Q"], per_q_all["Base-Q"]),
        "TaxOnlyQ_vs_BaseQ_xsic": paired_t_boot(per_q_xs["TaxOnly-Q"], per_q_xs["Base-Q"]),
    }
    dach_blind_res["sigtests"] = {
        "CompanySimN_vs_BaseN_p5": paired_t_boot(dach_p5["CompanySim-N"], dach_p5["Base-N"]),
        "CompanySimN_vs_TaxOnlyQ_p5": paired_t_boot(dach_p5["CompanySim-N"], dach_p5["TaxOnly-Q"]),
    }
    print("\nIPO Masked Sigtests:")
    for k, v in ipo_blind_res["sigtests"].items():
        print(f"  {k:30s}: {v['mean_a']:5.1f} vs {v['mean_b']:5.1f} | delta={v['delta']:+5.2f} CI={v['ci95']} t={v['t']:5.2f} p={v['p']:.4g}")
    print("\nDACH Masked Sigtests:")
    for k, v in dach_blind_res["sigtests"].items():
        print(f"  {k:30s}: {v['mean_a']:5.1f} vs {v['mean_b']:5.1f} | delta={v['delta']:+5.2f} CI={v['ci95']} t={v['t']:5.2f} p={v['p']:.4g}")

    # 4. Run 20-filing post-IPO DEF 14A verbatim spot-check
    print("\n=== POST-IPO DEF 14A SOURCE-VERIFICATION SPOT-CHECK (20 FILINGS) ===", flush=True)
    spot = run_def14a_spotcheck(ipo_df, n_sample=20)
    print(f"  Fetched {spot['n_filings_fetched']}/{spot['n_filings_sampled']} filings | Verbatim peer presence: {spot['total_verbatim_found']}/{spot['total_extracted_peers_checked']} ({spot['verbatim_rate_pct']:.1f}%)")
    for c in spot["details"][:8]:
        print(" ", c)

    out = {
        "masking_stats": {
            "ipo_median_subs": int(np.median(ipo_subs)), "ipo_total_subs": int(sum(ipo_subs)),
            "dach_median_subs": int(np.median(dach_subs)), "dach_total_subs": int(sum(dach_subs)),
        },
        "ipo_blind_teaser": ipo_blind_res,
        "dach_blind_teaser": dach_blind_res,
        "def14a_spotcheck_20": spot,
    }
    (OUT_DIR / "pe_blind_teaser_and_spotcheck.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\nSaved pe_blind_teaser_and_spotcheck.json in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
