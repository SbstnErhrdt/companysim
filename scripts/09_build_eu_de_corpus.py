#!/usr/bin/env python3
"""Phase 1 Open Multilingual DE<->EN & EU Corpus Builder (100% open/reproducible provenance).

Builds three processed tables on ./data/processed/:
  1. wikidata_de_en_companies.parquet
       - Wikidata entities (CC0) with BOTH German and English Wikipedia articles (CC BY-SA 4.0)
         having LEI (P1278), SEC CIK (P5531), ISIN (P946), or business/public-company + industry (P452).
       - Batch-fetches clean German & English Wikipedia lead summaries via official MediaWiki API.
       - Joins official GLEIF corporate_group_id (via LEI) & SEC CIK / SIC (via CIK).
  2. de_handelsregister_open.parquet
       - Public German Handelsregister (Unternehmensgegenstand) from a public Handelsregister CSV dump
         (public statutory German Handelsregister fields only).
       - Links GLEIF corporate_group_id via LEI & legal-name normalization for leakage-free splits.
  3. exionaics_clean.parquet
       - Deduplicated Yvnminc/ExioNAICS (Apache 2.0, arXiv:2502.06874) company descriptions
         with normalized 2022 NAICS-6/5/4/3/2 hierarchy and GLEIF corporate_group_id linkage.
"""
from __future__ import annotations

import os

import json
import re
import subprocess
import time
from pathlib import Path

import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"
PROC_DIR = REPO_ROOT / "data" / "processed"

UA = "CompanySimResearch/1.0 (https://github.com/companysim; open academic benchmark)"
_WS_RE = re.compile(r"\s+")
_NONALNUM_RE = re.compile(r"[^a-z0-9äöüß]+")
_LEGAL_SUFFIX_RE = re.compile(
    r"\b(inc|incorporated|corp|corporation|co|company|ltd|limited|llc|lp|plc|nv|sa|ag|gmbh|ug|se|kg|ohg|kgaa|mbh|holdings|holding|group|international|intl|the)\b",
    re.IGNORECASE,
)


def norm_name(s: str) -> str:
    return _WS_RE.sub(" ", _NONALNUM_RE.sub(" ", str(s or "").lower().replace("&", " and "))).strip()


def core_name(s: str) -> str:
    return _WS_RE.sub(" ", _LEGAL_SUFFIX_RE.sub(" ", norm_name(s))).strip()


def load_gleif_maps() -> tuple[dict[str, str], dict[str, str]]:
    """Return (lei -> corporate_group_id, normalized_legal_name -> corporate_group_id)."""
    g = pd.read_parquet(PROC_DIR / "gleif_entities.parquet", columns=["lei", "legal_name", "corporate_group_id"])
    lei_to_grp = dict(zip(g["lei"].astype(str), g["corporate_group_id"].astype(str)))
    # Prefer multi-entity group IDs when legal names collide
    grp_sizes = g["corporate_group_id"].value_counts()
    g["grp_size"] = g["corporate_group_id"].map(grp_sizes)
    g_sorted = g.sort_values(by="grp_size", ascending=False)
    name_to_grp: dict[str, str] = {}
    for nm, gid in zip(g_sorted["legal_name"].astype(str), g_sorted["corporate_group_id"].astype(str)):
        k = norm_name(nm)
        if k and len(k) >= 4 and k not in name_to_grp:
            name_to_grp[k] = gid
    print(f"[GLEIF maps] {len(lei_to_grp):,} LEIs, {len(name_to_grp):,} normalized legal names", flush=True)
    return lei_to_grp, name_to_grp


def run_sparql(query: str, label: str) -> list[dict]:
    for attempt in range(4):
        try:
            r = requests.get(
                "https://query.wikidata.org/sparql",
                params={"query": query, "format": "json"},
                headers={"User-Agent": UA, "Accept": "application/sparql-results+json"},
                timeout=90,
            )
            if r.status_code == 200:
                rows = json.loads(r.text, strict=False)["results"]["bindings"]
                print(f"  [SPARQL {label}] returned {len(rows):,} bindings", flush=True)
                return rows
            print(f"  [SPARQL {label}] HTTP {r.status_code}, retrying...", flush=True)
        except Exception as e:
            print(f"  [SPARQL {label}] err={e}, retrying...", flush=True)
        time.sleep(5 * (attempt + 1))
    return []


def fetch_wiki_extracts(lang: str, titles: list[str], batch_size: int = 20) -> dict[str, str]:
    """Batch-fetch plain-text Wikipedia lead extracts (exintro&explaintext)."""
    uniq = sorted({t for t in titles if t})
    out: dict[str, str] = {}
    sess = requests.Session()
    sess.headers.update({"User-Agent": UA})
    url = f"https://{lang}.wikipedia.org/w/api.php"
    t0 = time.time()
    for i in range(0, len(uniq), batch_size):
        chunk = uniq[i : i + batch_size]
        params = {
            "action": "query",
            "format": "json",
            "prop": "extracts",
            "exintro": "1",
            "explaintext": "1",
            "redirects": "1",
            "exlimit": str(len(chunk)),
            "titles": "|".join(chunk),
        }
        for attempt in range(3):
            try:
                r = sess.get(url, params=params, timeout=30)
                if r.status_code == 200:
                    data = r.json().get("query", {})
                    # Map normalized/redirected titles back to requested titles
                    norm_map = {x["to"]: x["from"] for x in data.get("normalized", [])}
                    redir_map = {x["to"]: x["from"] for x in data.get("redirects", [])}
                    for pg in (data.get("pages") or {}).values():
                        ttl = pg.get("title")
                        ext = _WS_RE.sub(" ", str(pg.get("extract") or "")).strip()
                        if ttl and ext:
                            out[ttl] = ext
                            if ttl in redir_map:
                                orig = redir_map[ttl]
                                out[orig] = ext
                                if orig in norm_map:
                                    out[norm_map[orig]] = ext
                            if ttl in norm_map:
                                out[norm_map[ttl]] = ext
                    break
            except Exception:
                time.sleep(2 * (attempt + 1))
        if (i // batch_size) % 50 == 0 and i > 0:
            print(f"    [{lang}.wiki] {i}/{len(uniq)} titles fetched ({len(out):,} non-empty, {time.time()-t0:.1f}s)", flush=True)
        time.sleep(0.08)
    print(f"  [{lang}.wiki] DONE: {len(out):,}/{len(uniq):,} extracts in {time.time()-t0:.1f}s", flush=True)
    return out


def build_wikidata_de_en(lei_to_grp: dict[str, str], name_to_grp: dict[str, str]) -> pd.DataFrame:
    print("\n=== 1. BUILDING WIKIDATA / WIKIPEDIA DE<->EN PARALLEL COMPANY CORPUS ===", flush=True)
    # Query 1: Companies with SEC CIK (P5531) and BOTH de+en Wikipedia
    q_cik = """
    SELECT ?item ?cik ?lei ?isin ?countryCode ?deTitle ?enTitle WHERE {
      ?item wdt:P5531 ?cik .
      ?deArticle schema:about ?item ; schema:isPartOf <https://de.wikipedia.org/> ; schema:name ?deTitle .
      ?enArticle schema:about ?item ; schema:isPartOf <https://en.wikipedia.org/> ; schema:name ?enTitle .
      OPTIONAL { ?item wdt:P1278 ?lei . }
      OPTIONAL { ?item wdt:P946 ?isin . }
      OPTIONAL { ?item wdt:P17 ?c . ?c wdt:P297 ?countryCode . }
    }
    """
    # Query 2: Companies with LEI (P1278) and BOTH de+en Wikipedia
    q_lei = """
    SELECT ?item ?cik ?lei ?isin ?countryCode ?deTitle ?enTitle WHERE {
      ?item wdt:P1278 ?lei .
      ?deArticle schema:about ?item ; schema:isPartOf <https://de.wikipedia.org/> ; schema:name ?deTitle .
      ?enArticle schema:about ?item ; schema:isPartOf <https://en.wikipedia.org/> ; schema:name ?enTitle .
      OPTIONAL { ?item wdt:P5531 ?cik . }
      OPTIONAL { ?item wdt:P946 ?isin . }
      OPTIONAL { ?item wdt:P17 ?c . ?c wdt:P297 ?countryCode . }
    }
    """
    # Query 3: Public companies (Q891723) or enterprises (Q6881511) with ISIN (P946) and BOTH de+en Wikipedia
    q_isin = """
    SELECT ?item ?cik ?lei ?isin ?countryCode ?deTitle ?enTitle WHERE {
      ?item wdt:P946 ?isin .
      ?deArticle schema:about ?item ; schema:isPartOf <https://de.wikipedia.org/> ; schema:name ?deTitle .
      ?enArticle schema:about ?item ; schema:isPartOf <https://en.wikipedia.org/> ; schema:name ?enTitle .
      OPTIONAL { ?item wdt:P5531 ?cik . }
      OPTIONAL { ?item wdt:P1278 ?lei . }
      OPTIONAL { ?item wdt:P17 ?c . ?c wdt:P297 ?countryCode . }
    }
    """
    # Query 4: German/Austrian/Swiss/EU companies (instance of business/enterprise) with industry (P452) and BOTH de+en Wikipedia
    q_dach = """
    SELECT ?item ?cik ?lei ?isin ?countryCode ?deTitle ?enTitle WHERE {
      VALUES ?cls { wd:Q4830453 wd:Q891723 wd:Q6881511 }
      VALUES ?c { wd:Q183 wd:Q40 wd:Q39 wd:Q142 wd:Q145 wd:Q55 wd:Q38 }
      ?item wdt:P31 ?cls ; wdt:P17 ?c ; wdt:P452 ?ind .
      ?c wdt:P297 ?countryCode .
      ?deArticle schema:about ?item ; schema:isPartOf <https://de.wikipedia.org/> ; schema:name ?deTitle .
      ?enArticle schema:about ?item ; schema:isPartOf <https://en.wikipedia.org/> ; schema:name ?enTitle .
      OPTIONAL { ?item wdt:P5531 ?cik . }
      OPTIONAL { ?item wdt:P1278 ?lei . }
      OPTIONAL { ?item wdt:P946 ?isin . }
    }
    LIMIT 15000
    """

    entities: dict[str, dict] = {}
    for label, q in [("cik", q_cik), ("lei", q_lei), ("isin", q_isin), ("eu_dach", q_dach)]:
        rows = run_sparql(q, label)
        for row in rows:
            qid = row["item"]["value"].rsplit("/", 1)[-1]
            rec = entities.setdefault(
                qid,
                {
                    "qid": qid,
                    "cik": None,
                    "lei": None,
                    "isin": None,
                    "country_code": None,
                    "de_title": row["deTitle"]["value"],
                    "en_title": row["enTitle"]["value"],
                    "sources": set(),
                },
            )
            rec["sources"].add(label)
            if "cik" in row and not rec["cik"]:
                digits = re.sub(r"\D", "", row["cik"]["value"])
                if digits:
                    rec["cik"] = digits.zfill(10)
            if "lei" in row and not rec["lei"]:
                rec["lei"] = row["lei"]["value"].strip().upper()
            if "isin" in row and not rec["isin"]:
                rec["isin"] = row["isin"]["value"].strip().upper()
            if "countryCode" in row and not rec["country_code"]:
                rec["country_code"] = row["countryCode"]["value"].strip().upper()

    print(f"  Unique Wikidata DE<->EN companies: {len(entities):,}", flush=True)
    if not entities:
        return pd.DataFrame()

    # Also fetch Wikidata P452 industry QIDs/labels for our collected entities? Optional — fetch Wikipedia summaries first!
    de_titles = [e["de_title"] for e in entities.values()]
    en_titles = [e["en_title"] for e in entities.values()]
    de_exts = fetch_wiki_extracts("de", de_titles)
    en_exts = fetch_wiki_extracts("en", en_titles)

    # Link SEC SIC where CIK exists
    sec = pd.read_parquet(PROC_DIR / "sec_entities.parquet", columns=["cik", "sic", "sic_description", "tickers"])
    sec_sic = dict(zip(sec["cik"].astype(str), sec["sic"].astype(str)))
    sec_name_to_cik = {}
    sec_full = pd.read_parquet(PROC_DIR / "sec_entities.parquet", columns=["cik", "name"])
    for c, nm in zip(sec_full["cik"].astype(str), sec_full["name"].astype(str)):
        k = core_name(nm)
        if k and len(k) >= 4 and k not in sec_name_to_cik:
            sec_name_to_cik[k] = c

    rows_out = []
    for qid, e in entities.items():
        de_txt = de_exts.get(e["de_title"], "")
        en_txt = en_exts.get(e["en_title"], "")
        if len(de_txt) < 120 or len(en_txt) < 120:
            continue
        cik = e["cik"]
        if not cik:
            ck = core_name(e["en_title"])
            if ck in sec_name_to_cik:
                cik = sec_name_to_cik[ck]
        gid = None
        if e["lei"] and e["lei"] in lei_to_grp:
            gid = lei_to_grp[e["lei"]]
        elif norm_name(e["en_title"]) in name_to_grp:
            gid = name_to_grp[norm_name(e["en_title"])]
        elif norm_name(e["de_title"]) in name_to_grp:
            gid = name_to_grp[norm_name(e["de_title"])]
        if not gid:
            gid = f"QID:{qid}"

        sic4 = None
        if cik and cik in sec_sic and re.match(r"^\d{3,4}$", str(sec_sic[cik])):
            s = str(sec_sic[cik]).zfill(4)
            if s != "0000":
                sic4 = s

        rows_out.append(
            {
                "qid": qid,
                "cik": cik,
                "lei": e["lei"],
                "isin": e["isin"],
                "country_code": e["country_code"],
                "sic4": sic4,
                "corporate_group_id": gid,
                "de_title": e["de_title"],
                "en_title": e["en_title"],
                "de_summary": de_txt[:4000],
                "en_summary": en_txt[:4000],
                "de_len": len(de_txt),
                "en_len": len(en_txt),
                "wikidata_sources": ",".join(sorted(e["sources"])),
            }
        )

    wdf = pd.DataFrame(rows_out)
    out_path = PROC_DIR / "wikidata_de_en_companies.parquet"
    wdf.to_parquet(out_path, index=False)
    print(
        f"=== SAVED {out_path.name}: {len(wdf):,} parallel DE<->EN companies "
        f"(with CIK={wdf['cik'].notna().sum():,}, with LEI={wdf['lei'].notna().sum():,}, "
        f"with SIC4={wdf['sic4'].notna().sum():,}, DE-domiciled={(wdf['country_code']=='DE').sum():,}) ===",
        flush=True,
    )
    return wdf


def build_de_handelsregister(lei_to_grp: dict[str, str], name_to_grp: dict[str, str]) -> pd.DataFrame:
    print("\n=== 2. EXTRACTING PUBLIC GERMAN HANDELSREGISTER (public statutory CSV) ===", flush=True)
    # Read user-supplied public statutory German Handelsregister CSV dump (columns:
    # hr_id, legal_name, legal_form, register_court, register_type, register_number,
    # euid, lei_code, city, postal_code, state_province, website_url,
    # corporate_purpose, nace_code, nace_section, nace_title_de, nace_model).
    tmp_csv = Path(os.environ.get("HANDELSREGISTER_CSV", str(RAW_DIR / "de_handelsregister_public.csv")))
    if not tmp_csv.exists():
        raise FileNotFoundError(f"Provide public Handelsregister CSV via HANDELSREGISTER_CSV: {tmp_csv}")
    t0 = time.time()
    df = pd.read_csv(tmp_csv, dtype=str, low_memory=False)
    print(f"  Pulled {len(df):,} public DE Handelsregister rows in {time.time()-t0:.1f}s", flush=True)

    # Clean whitespace & deduplicate exact corporate_purpose boilerplate (e.g. generic Vermögensverwaltung shells)
    df["corporate_purpose"] = df["corporate_purpose"].fillna("").map(lambda s: _WS_RE.sub(" ", s).strip())
    df = df[df["corporate_purpose"].str.len() >= 60].copy()

    # Flag pure shell/holding boilerplate so training doesn't overfit on "Verwaltung eigenen Vermögens"
    shell_pat = re.compile(
        r"^(gegenstand des unternehmens ist )?(das )?(halten|verwalten|erwerb|verwaltung)\b.{0,120}(eigenen vermögens|beteiligungen|persönlich haftende gesellschafterin)",
        re.IGNORECASE,
    )
    df["is_holding_shell"] = df["corporate_purpose"].map(lambda s: bool(shell_pat.search(s)) and len(s) < 260)

    # Attach GLEIF corporate_group_id (LEI first, then exact normalized legal_name, else unique HR id)
    gids = []
    gleif_linked = 0
    for lei, nm, hid in zip(df["lei_code"].fillna(""), df["legal_name"].fillna(""), df["hr_id"].astype(str)):
        gid = None
        if lei and lei in lei_to_grp:
            gid = lei_to_grp[lei]
            gleif_linked += 1
        else:
            k = norm_name(nm)
            if k in name_to_grp:
                gid = name_to_grp[k]
                gleif_linked += 1
        gids.append(gid if gid else f"DEHR:{hid}")
    df["corporate_group_id"] = gids

    # Normalize NACE-4 (digits like 62.01 -> 6201)
    df["nace4"] = df["nace_code"].fillna("").map(lambda s: re.sub(r"[^0-9]", "", s)[:4])
    df.loc[df["nace4"].str.len() != 4, "nace4"] = None

    out_path = PROC_DIR / "de_handelsregister_open.parquet"
    df.to_parquet(out_path, index=False)
    n_non_shell = int((~df["is_holding_shell"]).sum())
    print(
        f"=== SAVED {out_path.name}: {len(df):,} public DE firms "
        f"(operating non-shell={n_non_shell:,}, GLEIF-linked={gleif_linked:,}, unique NACE-4={df['nace4'].nunique():,}) ===",
        flush=True,
    )
    return df


def build_exionaics_clean(name_to_grp: dict[str, str]) -> pd.DataFrame:
    print("\n=== 3. BUILDING DEDUPLICATED EXIONAICS TABLE (Apache 2.0) WITH GLEIF GROUPS ===", flush=True)
    df = pd.read_csv(RAW_DIR / "exionaics" / "ExioNAICS.csv", low_memory=False)
    df["Company Description"] = df["Company Description"].fillna("").map(lambda s: _WS_RE.sub(" ", s).strip())
    df = df[df["Company Description"].str.len() >= 30].copy()
    df["naics6"] = df["2022 NAICS Code"].fillna(df["NAICS Code"]).astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
    df = df[df["naics6"].str.match(r"^\d{6}$")].copy()
    df["naics4"] = df["naics6"].str[:4]
    df["naics3"] = df["naics6"].str[:3]
    df["naics2"] = df["naics6"].str[:2]
    df["norm_company"] = df["Company Name"].map(norm_name)
    # Deduplicate same company across years/regions (keep longest description)
    df["desc_len"] = df["Company Description"].str.len()
    df = df.sort_values(by="desc_len", ascending=False).drop_duplicates(subset=["norm_company"]).reset_index(drop=True)

    gids = []
    gleif_linked = 0
    for idx, (nm, norm_nm) in enumerate(zip(df["Company Name"].astype(str), df["norm_company"])):
        gid = name_to_grp.get(norm_nm)
        if gid:
            gleif_linked += 1
        else:
            gid = f"EXIO:{idx}"
        gids.append(gid)
    df["corporate_group_id"] = gids

    keep = pd.DataFrame(
        {
            "exio_id": [f"EXIO:{i}" for i in range(len(df))],
            "company_name": df["Company Name"].astype(str),
            "description": df["Company Description"].astype(str),
            "naics6": df["naics6"],
            "naics4": df["naics4"],
            "naics3": df["naics3"],
            "naics2": df["naics2"],
            "naics6_title": df["2022 NAICS Title"].fillna(df["NAICS Title"]).astype(str),
            "region": df["region"].fillna("").astype(str),
            "corporate_group_id": df["corporate_group_id"],
        }
    )
    out_path = PROC_DIR / "exionaics_clean.parquet"
    keep.to_parquet(out_path, index=False)
    print(
        f"=== SAVED {out_path.name}: {len(keep):,} unique companies across {keep['naics6'].nunique():,} NAICS-6 classes "
        f"(GLEIF-linked={gleif_linked:,}, regions={keep['region'].nunique()}) ===",
        flush=True,
    )
    return keep


def main() -> None:
    lei_to_grp, name_to_grp = load_gleif_maps()
    wdf = build_wikidata_de_en(lei_to_grp, name_to_grp)
    hrdf = build_de_handelsregister(lei_to_grp, name_to_grp)
    exdf = build_exionaics_clean(name_to_grp)

    summary = {
        "wikidata_de_en_companies": int(len(wdf)),
        "wikidata_with_cik": int(wdf["cik"].notna().sum()) if len(wdf) else 0,
        "wikidata_with_lei": int(wdf["lei"].notna().sum()) if len(wdf) else 0,
        "wikidata_de_domiciled": int((wdf["country_code"] == "DE").sum()) if len(wdf) else 0,
        "de_handelsregister_total": int(len(hrdf)),
        "de_handelsregister_non_shell": int((~hrdf["is_holding_shell"]).sum()),
        "exionaics_unique_companies": int(len(exdf)),
        "exionaics_naics6_classes": int(exdf["naics6"].nunique()),
    }
    (PROC_DIR / "eu_de_corpus_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== ALL EU/DE OPEN CORPUS TABLES COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
