#!/usr/bin/env python3
"""C6: Blinded Multi-Criteria Rubric Evaluation of German-Language PE Portfolio Comps (77 DBAG/INDUS firms).

Evaluates anonymized, position-randomized Top-5 US public trading comparables from 4 models at 1,024d:
  - CompanySim-N (1024d)
  - CompanySim-Q (1024d)
  - Base-N (1024d)
  - OpenAI-3-L (1024d)

Each portfolio company's 4 candidate peer sets are labeled System A/B/C/D in a deterministic
per-firm random permutation (zero model names visible) and scored 1-5 on four IPEV-aligned
economic comparability dimensions by an independent LLM judge (OpenAI gpt-4.1-mini):
  1. product_similarity
  2. business_model_value_chain
  3. end_markets
  4. trading_comp_suitability

Also exports the complete author-defined sector-to-SIC-2 mapping table (A9) for Appendix reporting.

Saves:
  COMPANYSIM_DATA_ROOT/artifacts/benchmarks/public_firms/stage2_c6_dach_pe_blind_eval.json
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
T18 = Path(os.environ.get("COMPANYSIM_DATA_ROOT", "."))
BENCH_DIR = T18 / "data/benchmarks"
PE_DIR = T18 / "data/public_benchmarks/pe_applications"
CACHE_DIR = T18 / "artifacts/public_firm_cache"
OA_DIR = T18 / "artifacts/openai_cache"
OUT_JSON = T18 / "artifacts/benchmarks/public_firms/stage2_c6_dach_pe_blind_eval.json"

PE_SECTOR_TO_SIC2 = {
    "IT-Services und Software": sorted(["73", "35", "36", "48", "87"]),
    "Healthcare": sorted(["28", "38", "80", "50", "51"]),
    "Industrie und IndustryTech": sorted(["33", "34", "35", "36", "37", "38", "28", "30"]),
    "Umwelt, Energie und Infrastruktur": sorted(["15", "16", "17", "48", "49", "35", "36", "13"]),
    "Business Services": sorted(["73", "87", "42", "47", "50", "30", "26", "72"]),
    "Engineering": sorted(["34", "35", "36", "37", "38", "87"]),
    "Infrastructure": sorted(["15", "16", "17", "24", "32", "34", "35", "36", "48", "49"]),
    "Materials Solutions": sorted(["28", "30", "32", "33", "34", "35", "38"]),
}

JUDGE_SYSTEM = """You are a senior European Private Equity valuation specialist conducting a blind comparison of four peer-retrieval systems (System A, System B, System C, System D).
Given a German-language description of an unlisted portfolio company held by a European private-equity firm, each system proposes 5 US public companies (with their SEC SIC description and a short snippet of their Form 10-K business description) as potential public trading comparables under IPEV / ASC 820 valuation guidelines.

Score EACH system (A, B, C, D) independently from 1 (poor/irrelevant) to 5 (excellent pure-play comparable set) on four criteria:
1. "product_similarity": How closely do the retrieved US companies' core products/services match the portfolio company?
2. "business_model_value_chain": How closely do they match the business model and value-chain position (e.g., B2B SaaS, specialty OEM manufacturing, clinical healthcare operator, industrial distribution)?
3. "end_markets": How closely do they serve the same end customers and demand drivers?
4. "trading_comp_suitability": Overall suitability of this 5-company peer group as a starting point for IPEV / ASC 820 public trading-multiple benchmarking?

Also pick "best_system" (one of "A", "B", "C", "D", or "TIE").
Be strict, analytical, and unbiased by system letter order. Return strict JSON:
{
  "scores": {
    "A": {"product_similarity": int, "business_model_value_chain": int, "end_markets": int, "trading_comp_suitability": int},
    "B": {...},
    "C": {...},
    "D": {...}
  },
  "best_system": "A" | "B" | "C" | "D" | "TIE"
}
"""


def load_openai_key() -> str:
    k = os.environ.get("OPENAI_API_KEY", "").strip()
    if k:
        return k
    for ln in (REPO_ROOT / ".env").read_text(encoding="utf-8").splitlines():
        if ln.startswith("OPENAI_API_KEY="):
            return ln.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("OPENAI_API_KEY missing")


def l2_norm(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def det_top5(Q: np.ndarray, D: np.ndarray) -> np.ndarray:
    sims = l2_norm(Q) @ l2_norm(D).T
    idx = np.arange(D.shape[0], dtype=np.int32)
    out = np.empty((Q.shape[0], 5), dtype=np.int32)
    for i in range(Q.shape[0]):
        order = np.lexsort((idx, -sims[i]))
        out[i] = order[:5]
    return out


def call_judge(api_key: str, prompt: str, model: str = "gpt-4.1-mini") -> dict | None:
    body = json.dumps({
        "model": model,
        "temperature": 0.0,
        "max_tokens": 500,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": prompt},
        ],
    }).encode("utf-8")
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=body,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return json.loads(data["choices"][0]["message"]["content"])
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503):
                time.sleep(1.5 * (attempt + 1))
                continue
            return None
        except Exception:
            time.sleep(1.0 * (attempt + 1))
    return None


def main() -> None:
    dach = pd.read_parquet(PE_DIR / "dach_pe_portfolios_de.parquet").reset_index(drop=True)
    sec = pd.read_parquet(BENCH_DIR / "eval_sec_corpus.parquet").reset_index(drop=True)
    z_dach = np.load(PE_DIR / "dach_pe_embeddings.npz")
    z_oa_ex = np.load(OA_DIR / "openai_3_large_extra.npz")

    # Load 1024d gallery embeddings
    def load_gal(npz_path: Path, dim: int = 1024) -> np.ndarray:
        z = np.load(npz_path)
        return z["sec_raw_d"][:, :dim]

    models = {
        "CompanySim-N": (z_dach["CompanySim-N"][:, :1024], load_gal(CACHE_DIR / "A5_nemotron3_8b.npz")),
        "CompanySim-Q": (z_dach["CompanySim-Q"][:, :1024], load_gal(CACHE_DIR / "A3_qwen3_8b.npz")),
        "Base-N": (z_dach["Base-N"][:, :1024], load_gal(CACHE_DIR / "A0_nemotron3_8b.npz")),
        "OpenAI-3-L": (z_oa_ex["dach_raw"][:, :1024], load_gal(CACHE_DIR / "openai_3_large.npz")),
    }
    top5_by_model = {m: det_top5(Q, D) for m, (Q, D) in models.items()}

    # Format concise peer snippet using Gemma profile if available else first 220 chars of raw text
    sec_snips = []
    for _, r in sec.iterrows():
        gt = str(r.get("gemma_text") or "")
        if len(gt) >= 80:
            # First line of Business Overview
            ov = gt.splitlines()[0].replace("[Business Overview]", "").strip()[:220]
        else:
            ov = str(r.get("raw_text") or "")[:220].replace("\n", " ")
        sec_snips.append(f"{r['name']} (SIC {r['sic4']}: {r.get('sic_description', '')}) -- {ov}")

    rng = np.random.default_rng(2026)
    m_names = ["CompanySim-N", "CompanySim-Q", "Base-N", "OpenAI-3-L"]
    letters = ["A", "B", "C", "D"]

    tasks = []
    for i, r in dach.iterrows():
        perm = rng.permutation(4).tolist()
        letter_to_model = {letters[pos]: m_names[perm[pos]] for pos in range(4)}
        lines = [
            f"Portfolio Company: {r['name']} (PE House: {r['pe_house']}; Reported Sector: {r['pe_sector_raw']})",
            f"German Description:\n{str(r['description'])[:1400]}",
            "",
        ]
        for L in letters:
            m = letter_to_model[L]
            lines.append(f"=== System {L} ===")
            for rank, gi in enumerate(top5_by_model[m][i], 1):
                lines.append(f"  {rank}. {sec_snips[int(gi)]}")
        tasks.append((i, str(r["name"]), str(r["pe_house"]), letter_to_model, "\n".join(lines)))

    api_key = load_openai_key()
    print(f"[C6 Blind Eval] Scoring {len(tasks)} portfolio firms x 4 anonymized systems via gpt-4.1-mini...", flush=True)

    def _run(t):
        i, nm, ph, l2m, prompt = t
        res = call_judge(api_key, prompt, model="gpt-4.1-mini")
        return i, nm, ph, l2m, res

    dims = ["product_similarity", "business_model_value_chain", "end_markets", "trading_comp_suitability"]
    scores_by_model = {m: {d: [] for d in dims + ["overall_mean"]} for m in m_names}
    wins = {m: 0 for m in m_names}
    ties = 0
    per_firm = []
    ok_cnt = 0

    with cf.ThreadPoolExecutor(max_workers=12) as pool:
        for i, nm, ph, l2m, res in pool.map(_run, tasks):
            if not res or "scores" not in res:
                continue
            ok_cnt += 1
            sc_map = res["scores"]
            row_out = {"idx": i, "name": nm, "pe_house": ph, "model_scores": {}}
            for L, m in l2m.items():
                d_sc = sc_map.get(L, {})
                vals = [float(d_sc.get(d, 0)) for d in dims]
                if any(v <= 0 for v in vals):
                    continue
                for d, v in zip(dims, vals):
                    scores_by_model[m][d].append(v)
                ov = float(np.mean(vals))
                scores_by_model[m]["overall_mean"].append(ov)
                row_out["model_scores"][m] = {**{d: v for d, v in zip(dims, vals)}, "overall_mean": round(ov, 3)}
            best_L = str(res.get("best_system", "TIE")).strip().upper()
            if best_L in l2m:
                wins[l2m[best_L]] += 1
                row_out["best_model"] = l2m[best_L]
            else:
                ties += 1
                row_out["best_model"] = "TIE"
            per_firm.append(row_out)

    # Compute summary means + paired t-tests (CompanySim-N vs Base-N, OpenAI-3-L, CompanySim-Q)
    summary_means = {}
    for m in m_names:
        summary_means[m] = {d: round(float(np.mean(scores_by_model[m][d])), 3) for d in dims + ["overall_mean"]}
        summary_means[m]["best_system_wins"] = wins[m]
        summary_means[m]["best_system_win_pct"] = round(100.0 * wins[m] / max(ok_cnt, 1), 1)

    paired_tests = {}
    for base_m in ["Base-N", "OpenAI-3-L", "CompanySim-Q"]:
        paired_tests[f"CompanySim-N_vs_{base_m}"] = {}
        for d in dims + ["overall_mean"]:
            a = np.array(scores_by_model["CompanySim-N"][d])
            b = np.array(scores_by_model[base_m][d])
            if len(a) == len(b) and len(a) >= 10:
                t_val, p_val = stats.ttest_rel(a, b)
                paired_tests[f"CompanySim-N_vs_{base_m}"][d] = {
                    "n": int(len(a)),
                    "delta": round(float(np.mean(a - b)), 3),
                    "t": round(float(t_val), 2),
                    "p": float(p_val),
                    "strict_win_pct": round(100.0 * float(np.mean(a > b)), 1),
                    "strict_loss_pct": round(100.0 * float(np.mean(a < b)), 1),
                }

    out = {
        "n_evaluated": ok_cnt,
        "judge_model": "gpt-4.1-mini (blinded A/B/C/D randomized order, temperature=0)",
        "ties": ties,
        "summary_by_model": summary_means,
        "paired_tests": paired_tests,
        "author_defined_sector_to_sic2_mapping": PE_SECTOR_TO_SIC2,
        "per_firm_sample_first10": per_firm[:10],
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print("\n=== C6 BLIND EVALUATION SUMMARY ===")
    print(json.dumps({k: v for k, v in out.items() if k != "per_firm_sample_first10"}, indent=2))


if __name__ == "__main__":
    main()
