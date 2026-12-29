#!/usr/bin/env python3
"""Controlled A/B Benchmark: Gemma 4 31B Dense (:8083) vs Gemma 4 26B-A4B MoE (:8084).

Runs sequentially (no Vulkan contention!) on TWO core Phase-1 tasks using 100% public SEC EDGAR data:
  Task A: DEF 14A Proxy Statement -> Board-Selected Comparable Peer Group extraction (JSON + CIK matching)
  Task B: SEC 10-K Item 1 -> Canonical, geography- & name-neutral Comparable Business Profile (JSON)

Also benchmarks 2-slot concurrency on Gemma 4 26B-A4B (:8084) for bulk throughput planning.
All downloaded DEF 14A HTMLs are cached under COMPANYSIM_DATA_ROOT (data/raw/sec_def14a_pilot/).
"""
from __future__ import annotations

import concurrent.futures
import html
import json
import re
import time
from pathlib import Path

import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = REPO_ROOT / "data" / "processed"
DEF14A_DIR = REPO_ROOT / "data" / "raw" / "sec_def14a_pilot"
OUT_DIR = REPO_ROOT / "artifacts" / "benchmarks"
DEF14A_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEC_HEADERS = {"User-Agent": "CompanySimResearch your-email@example.com"}

MODELS = {
    "gemma4-31b": {
        "url": "http://localhost:8083/v1/chat/completions",
        "model": "gemma4-31b-q8-comparison",
    },
    "gemma4-26b-a4b": {
        "url": "http://localhost:8084/v1/chat/completions",
        "model": "gemma4-26b-a4b-q8",
    },
}

_TAG_RE = re.compile(r"<[^>]+>")
_SCRIPT_STYLE_RE = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_WS_RE = re.compile(r"\s+")
_SUFFIX_RE = re.compile(
    r"\b(inc|incorporated|corp|corporation|co|company|ltd|limited|llc|lp|plc|nv|sa|ag|gmbh|se|holdings|holding|group|international|intl|technologies|technology|systems|solutions|services|enterprises|the)\b",
    re.IGNORECASE,
)
_NONALNUM_RE = re.compile(r"[^a-z0-9]+")


def html_to_clean_text(raw_html: str) -> str:
    s = _SCRIPT_STYLE_RE.sub(" ", raw_html)
    # Preserve table cell / row breaks lightly so peer lists stay separated
    s = re.sub(r"</?(tr|p|div|li|br|h[1-6])[^>]*>", "\n", s, flags=re.IGNORECASE)
    s = re.sub(r"</?(td|th)[^>]*>", " | ", s, flags=re.IGNORECASE)
    s = _TAG_RE.sub(" ", s)
    s = html.unescape(s)
    lines = [_WS_RE.sub(" ", ln).strip() for ln in s.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def extract_peer_group_window(text: str, window_chars: int = 10000) -> str | None:
    """Locate the highest-signal CD&A compensation peer group excerpt in a DEF 14A."""
    pattern = re.compile(
        r"(compensation\s+peer\s+group|benchmarking\s+peer\s+group|peer\s+group\s+companies|comparator\s+group|selected\s+peer\s+group|our\s+peer\s+group|peer\s+group\s+consisted|peer\s+group\s+for\s+20\d\d|peer\s+group\s+used)",
        re.IGNORECASE,
    )
    matches = list(pattern.finditer(text))
    if not matches:
        # Fallback: simpler "peer group" search
        matches = list(re.finditer(r"\bpeer\s+group\b", text, re.IGNORECASE))
    if not matches:
        return None

    # Score candidate windows by count of company-like suffixes / list separators after match
    best_score = -1
    best_snippet = None
    suffix_pat = re.compile(r"\b(Inc\.|Corp\.|Corporation|Company|Ltd\.|PLC|Technologies|Group|Holdings|Systems|Bancorp|Financial|Energy|Therapeutics|Pharmaceuticals)\b")
    for m in matches[:25]:
        start = max(0, m.start() - 600)
        end = min(len(text), m.start() + window_chars)
        chunk = text[start:end]
        score = len(suffix_pat.findall(chunk))
        if score > best_score:
            best_score = score
            best_snippet = chunk
    return best_snippet if best_score >= 3 else (best_snippet or text[max(0, matches[0].start() - 500) : matches[0].start() + window_chars])


def norm_company_name(name: str) -> str:
    s = name.lower().replace("&", " and ")
    s = _NONALNUM_RE.sub(" ", s)
    s = _WS_RE.sub(" ", s).strip()
    return s


def core_company_key(name: str) -> str:
    s = norm_company_name(name)
    s = _SUFFIX_RE.sub(" ", s)
    return _WS_RE.sub(" ", s).strip()


def build_sec_name_lookup(sec_ent: pd.DataFrame) -> tuple[dict[str, str], dict[str, str]]:
    exact_map: dict[str, str] = {}
    core_map: dict[str, str] = {}
    # Prefer listed companies (with tickers) first on collision
    ent_sorted = sec_ent.sort_values(by=["tickers"], na_position="last")
    for _, r in ent_sorted.iterrows():
        nm = str(r["name"] or "").strip()
        cik = str(r["cik"])
        if not nm:
            continue
        k1 = norm_company_name(nm)
        k2 = core_company_key(nm)
        if k1 and k1 not in exact_map:
            exact_map[k1] = cik
        if k2 and len(k2) >= 3 and k2 not in core_map:
            core_map[k2] = cik
    return exact_map, core_map


def match_peer_to_cik(peer_name: str, exact_map: dict[str, str], core_map: dict[str, str]) -> str | None:
    k1 = norm_company_name(peer_name)
    if k1 in exact_map:
        return exact_map[k1]
    k2 = core_company_key(peer_name)
    if k2 in core_map:
        return core_map[k2]
    return None


def call_gemma(model_key: str, system_prompt: str, user_text: str, max_tokens: int = 512) -> dict:
    spec = MODELS[model_key]
    payload = {
        "model": spec["model"],
        "temperature": 0.1,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ],
    }
    t0 = time.time()
    r = requests.post(spec["url"], json=payload, timeout=180)
    wall = time.time() - t0
    r.raise_for_status()
    data = r.json()
    content = data["choices"][0]["message"]["content"]
    parsed = None
    parse_ok = False
    try:
        parsed = json.loads(content)
        parse_ok = True
    except Exception:
        # Try extracting JSON block if wrapped
        m = re.search(r"\{.*\}", content, re.DOTALL)
        if m:
            try:
                parsed = json.loads(m.group(0))
                parse_ok = True
            except Exception:
                pass
    timings = data.get("timings") or {}
    return {
        "wall_sec": round(wall, 3),
        "parse_ok": parse_ok,
        "parsed": parsed,
        "raw": content if not parse_ok else None,
        "prompt_tokens": (data.get("usage") or {}).get("prompt_tokens"),
        "completion_tokens": (data.get("usage") or {}).get("completion_tokens"),
        "pred_tok_s": round(float(timings.get("predicted_per_second") or 0.0), 2),
        "prompt_tok_s": round(float(timings.get("prompt_per_second") or 0.0), 2),
    }


DEF14A_SYSTEM = (
    "You are an expert financial analyst extracting executive compensation peer groups from SEC DEF 14A proxy statements. "
    "Extract ONLY the explicit list of comparable peer companies disclosed as the company's compensation / benchmarking peer group "
    "(prefer the most recent fiscal year's peer group if multiple years appear). "
    "Return strict JSON with keys: "
    "\"has_peer_group\" (boolean), \"fiscal_year\" (string or null), \"peers\" (list of clean company name strings, no duplicates, exclude the focal company itself)."
)

PROFILE_SYSTEM = (
    "You are an expert equity research analyst creating standardized comparable-company profiles from SEC 10-K Item 1 descriptions. "
    "Return strict JSON with keys: "
    "\"business_overview\" (2-3 factual sentences describing core business and value-chain role), "
    "\"products_and_services\" (list of 4-8 concise concrete offerings), "
    "\"target_customers\" (concise description of customer segments and end-markets), "
    "\"business_model\" (how the company generates revenue, e.g. SaaS subscriptions, OEM manufacturing, net interest income). "
    "CRITICAL RULES: Do NOT mention the company's own name, brand/subsidiary names, stock ticker, headquarters city/state/country, or founding year. "
    "Write purely about WHAT the business does so comparable firms can be matched regardless of geography or name."
)


def fetch_pilot_def14a(sec_ent: pd.DataFrame, sec_10k: pd.DataFrame, target_n: int = 15) -> list[dict]:
    # Pick diverse NYSE/NASDAQ listed firms present in BOTH sec_entities (with DEF 14A) and sec_edgar_2020_10k
    joined = sec_10k.merge(
        sec_ent[["cik", "latest_def14a_date", "latest_def14a_path"]],
        on="cik",
        how="inner",
    )
    cand = joined[
        joined["latest_def14a_path"].notna()
        & joined["tickers"].notna()
        & joined["sic"].notna()
        & joined["exchanges"].fillna("").str.contains("NYSE|Nasdaq", case=False)
    ].copy()
    cand["sic2"] = cand["sic"].astype(str).str.zfill(4).str[:2]
    # Diversify across 2-digit SIC sectors
    cand = cand.sort_values(["sic2", "cik"]).groupby("sic2", as_index=False).first()
    cand = cand.sample(frac=1.0, random_state=42).reset_index(drop=True)

    pilot_items = []
    for _, r in cand.iterrows():
        if len(pilot_items) >= target_n:
            break
        cik = str(r["cik"])
        cik_nolead = str(int(cik))
        rel_path = str(r["latest_def14a_path"])
        cache_file = DEF14A_DIR / f"{cik}_def14a.html"

        if cache_file.exists() and cache_file.stat().st_size > 1000:
            raw_html = cache_file.read_text(encoding="utf-8", errors="ignore")
        else:
            url = f"https://www.sec.gov/Archives/edgar/data/{cik_nolead}/{rel_path}"
            time.sleep(0.22)  # polite <= 4.5 req/s to SEC EDGAR
            try:
                resp = requests.get(url, headers=SEC_HEADERS, timeout=30)
                if resp.status_code != 200 or len(resp.text) < 2000:
                    continue
                raw_html = resp.text
                cache_file.write_text(raw_html, encoding="utf-8", errors="ignore")
            except Exception as e:
                print(f"  [skip] {cik} {r['name']}: {e}", flush=True)
                continue

        clean = html_to_clean_text(raw_html)
        window = extract_peer_group_window(clean, window_chars=10000)
        if not window:
            continue

        pilot_items.append(
            {
                "cik": cik,
                "name": str(r["name"]),
                "tickers": str(r["tickers"]),
                "sic": str(r["sic"]).zfill(4),
                "sic_description": str(r["sic_description"]),
                "def14a_date": str(r["latest_def14a_date"]),
                "def14a_window": window,
                "section_1_excerpt": _WS_RE.sub(" ", str(r["section_1"]))[:10000],
            }
        )
        print(f"  [ready {len(pilot_items):2d}/{target_n}] {cik} | {r['tickers']:6s} | SIC {str(r['sic']).zfill(4)} | {r['name'][:40]} (win={len(window):,} ch)", flush=True)

    return pilot_items


def main() -> None:
    print("Loading SEC metadata & 2020 10-K tables...", flush=True)
    sec_ent = pd.read_parquet(PROC_DIR / "sec_entities.parquet")
    sec_10k = pd.read_parquet(PROC_DIR / "sec_edgar_2020_10k.parquet")
    exact_map, core_map = build_sec_name_lookup(sec_ent)

    print("\n=== Step 1: Fetching 15 diverse public SEC DEF 14A + 10-K pairs ===", flush=True)
    items = fetch_pilot_def14a(sec_ent, sec_10k, target_n=15)
    print(f"Prepared {len(items)} diverse companies across {len({x['sic'][:2] for x in items})} 2-digit SIC sectors.\n", flush=True)

    summary = {"n_companies": len(items), "task_a_def14a": {}, "task_b_10k_profile": {}, "concurrency_test": {}, "details": []}

    # Run sequentially per model (ZERO Vulkan contention between 31B and 26B-A4B!)
    per_item_a = {m: [] for m in MODELS}
    per_item_b = {m: [] for m in MODELS}

    for model_key in ["gemma4-26b-a4b", "gemma4-31b"]:
        print(f"=== Running Task A (DEF 14A Peer Extraction) with {model_key} ===", flush=True)
        t_all = time.time()
        for idx, it in enumerate(items, start=1):
            prompt = f"Focal Company: {it['name']} (Ticker: {it['tickers']})\n\nDEF 14A Excerpt:\n{it['def14a_window']}"
            res = call_gemma(model_key, DEF14A_SYSTEM, prompt, max_tokens=600)
            peers = []
            matched_ciks = []
            if res["parse_ok"] and isinstance(res["parsed"], dict):
                raw_peers = res["parsed"].get("peers") or []
                if isinstance(raw_peers, list):
                    peers = [str(p).strip() for p in raw_peers if str(p).strip()]
                    for p in peers:
                        mc = match_peer_to_cik(p, exact_map, core_map)
                        if mc and mc != it["cik"]:
                            matched_ciks.append(mc)
            res["peers"] = peers
            res["matched_ciks"] = sorted(set(matched_ciks))
            per_item_a[model_key].append(res)
            print(f"  [{idx:2d}/{len(items)}] {it['tickers']:6s} | {res['wall_sec']:5.1f}s ({res['pred_tok_s']:4.1f} tok/s) | ok={res['parse_ok']} | peers={len(peers):2d} | cik_matched={len(res['matched_ciks']):2d}", flush=True)

        total_a = time.time() - t_all
        n_ok = sum(r["parse_ok"] for r in per_item_a[model_key])
        tot_peers = sum(len(r["peers"]) for r in per_item_a[model_key])
        tot_matched = sum(len(r["matched_ciks"]) for r in per_item_a[model_key])
        summary["task_a_def14a"][model_key] = {
            "total_wall_sec": round(total_a, 1),
            "mean_wall_sec": round(total_a / len(items), 2),
            "mean_pred_tok_s": round(sum(r["pred_tok_s"] for r in per_item_a[model_key]) / len(items), 2),
            "json_valid_pct": round(100.0 * n_ok / len(items), 1),
            "total_peers_extracted": tot_peers,
            "mean_peers_per_firm": round(tot_peers / len(items), 2),
            "cik_match_rate_pct": round(100.0 * tot_matched / max(tot_peers, 1), 1),
        }

        print(f"\n=== Running Task B (SEC 10-K Profile Compression) with {model_key} ===", flush=True)
        t_all = time.time()
        for idx, it in enumerate(items, start=1):
            res = call_gemma(model_key, PROFILE_SYSTEM, it["section_1_excerpt"], max_tokens=400)
            leaked_name = False
            leaked_ticker = False
            text_out = ""
            if res["parse_ok"] and isinstance(res["parsed"], dict):
                text_out = json.dumps(res["parsed"]).lower()
                core_nm = core_company_key(it["name"])
                if core_nm and len(core_nm) >= 5 and core_nm in text_out:
                    leaked_name = True
                for tk in it["tickers"].split(","):
                    tk = tk.strip().lower()
                    if len(tk) >= 3 and re.search(rf"\b{re.escape(tk)}\b", text_out):
                        leaked_ticker = True
            res["leaked_name"] = leaked_name
            res["leaked_ticker"] = leaked_ticker
            res["profile_chars"] = len(text_out)
            per_item_b[model_key].append(res)
            print(f"  [{idx:2d}/{len(items)}] {it['tickers']:6s} | {res['wall_sec']:5.1f}s ({res['pred_tok_s']:4.1f} tok/s) | ok={res['parse_ok']} | chars={res['profile_chars']:4d} | leak_name={leaked_name}", flush=True)

        total_b = time.time() - t_all
        n_ok_b = sum(r["parse_ok"] for r in per_item_b[model_key])
        summary["task_b_10k_profile"][model_key] = {
            "total_wall_sec": round(total_b, 1),
            "mean_wall_sec": round(total_b / len(items), 2),
            "mean_pred_tok_s": round(sum(r["pred_tok_s"] for r in per_item_b[model_key]) / len(items), 2),
            "json_valid_pct": round(100.0 * n_ok_b / len(items), 1),
            "name_leak_rate_pct": round(100.0 * sum(r["leaked_name"] for r in per_item_b[model_key]) / len(items), 1),
            "ticker_leak_rate_pct": round(100.0 * sum(r["leaked_ticker"] for r in per_item_b[model_key]) / len(items), 1),
            "mean_profile_chars": round(sum(r["profile_chars"] for r in per_item_b[model_key]) / len(items), 0),
        }

    # Agreement between 31B and 26B-A4B on DEF 14A CIK sets
    jaccards = []
    f1s = []
    for i in range(len(items)):
        s31 = set(per_item_a["gemma4-31b"][i]["matched_ciks"])
        s26 = set(per_item_a["gemma4-26b-a4b"][i]["matched_ciks"])
        if not s31 and not s26:
            jaccards.append(1.0)
            f1s.append(1.0)
        else:
            inter = len(s31 & s26)
            union = len(s31 | s26)
            jaccards.append(inter / union if union else 0.0)
            f1s.append(2 * inter / (len(s31) + len(s26)) if (len(s31) + len(s26)) else 0.0)
    summary["def14a_31b_vs_26b_agreement"] = {
        "mean_cik_jaccard": round(100.0 * sum(jaccards) / len(jaccards), 1),
        "mean_cik_f1": round(100.0 * sum(f1s) / len(f1s), 1),
    }

    # Quick 2-slot parallel throughput test on gemma4-26b-a4b (10 10-Ks in parallel with 2 workers)
    print("\n=== Step 3: 2-Slot Parallel Throughput Test on gemma4-26b-a4b (:8084) ===", flush=True)
    t_par = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(call_gemma, "gemma4-26b-a4b", PROFILE_SYSTEM, it["section_1_excerpt"], 400) for it in items[:10]]
        par_res = [f.result() for f in futs]
    wall_par = time.time() - t_par
    summary["concurrency_test"]["gemma4-26b-a4b_parallel2_10profiles"] = {
        "total_wall_sec": round(wall_par, 1),
        "sec_per_profile_effective": round(wall_par / 10.0, 2),
        "est_profiles_per_hour": round(3600.0 / (wall_par / 10.0), 0),
        "est_profiles_per_day": round(86400.0 / (wall_par / 10.0), 0),
        "json_valid": sum(r["parse_ok"] for r in par_res),
    }
    print(f"  2-slot parallel: 10 profiles in {wall_par:.1f}s -> {wall_par/10:.2f}s/profile (~{86400/(wall_par/10):,.0f} profiles/day!)", flush=True)

    for i, it in enumerate(items):
        summary["details"].append(
            {
                "cik": it["cik"],
                "name": it["name"],
                "tickers": it["tickers"],
                "sic": it["sic"],
                "sic_description": it["sic_description"],
                "def14a_31b": per_item_a["gemma4-31b"][i],
                "def14a_26b": per_item_a["gemma4-26b-a4b"][i],
                "profile_31b": per_item_b["gemma4-31b"][i],
                "profile_26b": per_item_b["gemma4-26b-a4b"][i],
            }
        )

    out_path = OUT_DIR / "gemma_ab_pilot.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "details"}, indent=2), flush=True)
    print(f"\nSaved full A/B report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
