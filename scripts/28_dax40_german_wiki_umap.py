#!/usr/bin/env python3
"""Fetch native German Wikipedia Business & Operations profiles for all 40 DAX constituents via Wikidata QIDs,
encode with A0 (zero-shot) and A5 (CompanySim-Nemotron3-8B), and compare DE vs EN clustering & cross-lingual DE->EN
matching against 2025-2026 US S&P 100 SEC 10-K filings.
"""
from __future__ import annotations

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
import requests
import torch
from peft import PeftModel
from transformers import AutoModel, AutoTokenizer

import importlib.util
spec21 = importlib.util.spec_from_file_location("embed21", str(Path(__file__).resolve().parent / "21_embed_v2_and_compare_zs.py"))
embed21 = importlib.util.module_from_spec(spec21)
spec21.loader.exec_module(embed21)

OUT_DIR = T18_ROOT / "artifacts/umap_dax40_sp100"
LOCAL_HF_HUB = os.environ.get("HF_HUB_CACHE")
RUNS_DIR = T18_ROOT / "artifacts/runs"

WIKI_HEADERS = {
    "User-Agent": "CompanySimResearchBot/1.0 (https://github.com/companysim; academic research)"
}

SKIP_SECTIONS_DE = re.compile(
    r"(?i)^(siehe auch|weblinks|einzelnachweise|literatur|quellen|anmerkungen|fußnoten|"
    r"kritik|kontroversen|skandal|ermittlungen|rechtsstreit|kartell|bußgeld|"
    r"sponsoring|engagement|stiftungen|kultur|kunst|sport|auszeichnungen|preise|"
    r"vorstand|aufsichtsrat|unternehmensleitung|management|persönlichkeiten|mitarbeiter|"
    r"aktionärsstruktur|aktie|börse|kennzahlen|finanzdaten|geschäftszahlen|umsatz|"
    r"geschichte|historie|entstehung|gründung|zeit des nationalsozialismus|ns-zeit|"
    r"unternehmensgeschichte|entwicklung|chronik|logo|name|markenzeichen|hq|zentrale|"
    r"standorte|niederlassungen|sonstiges|trivia|filme|dokumentationen)$"
)

KEEP_SECTIONS_DE = re.compile(
    r"(?i)(geschäft|konzernstruktur|unternehmensstruktur|struktur|segment|division|sparte|"
    r"produkt|marken|portfolio|tätigkeit|aktivität|angebot|dienstleistung|branche|"
    r"unternehmen|profil|arbeitsgebiet|kerngeschäft|wertschöpfung|technologie|forschung|"
    r"flotte|netz|kraftwerk|produktion|vertrieb|plattform|beteiligung|tochtergesellschaft|markenwelt)"
)

EXCLUDE_SUB_DE = re.compile(
    r"(?i)(kritik|kontrovers|skandal|nationalsozialis|ns-zeit|zwangsarbeit|sponsoring|"
    r"stiftung|kunst|sport|vorstand|aufsichtsrat|aktionär|aktie|börse|dividende|"
    r"einzelnachweis|weblink|literatur|siehe auch|geschichte|historie|gründung|chronik|"
    r"auszeichnung|streik|tarif|umwelt|nachhaltigkeit|corrupt|bestechung|abgas|diesel)"
)


def clean_ws(s: str) -> str:
    s = re.sub(r"\[\d+\]", "", s)
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def truncate_sentences(text: str, max_chars: int = 5350) -> str:
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    m = re.search(r"[.!?](?=[^.!?]*$)", cut)
    if m and m.start() > max_chars * 0.65:
        return cut[: m.end()].strip()
    return cut.rsplit(" ", 1)[0].strip()


def extract_rich_german_wiki(full_txt: str, company_name: str) -> str:
    """Extract German lead + business/operations/segments/products sections cleanly."""
    parts = re.split(r"(?m)^==\s+([^=\n]+?)\s+==\s*$", full_txt)
    lead = clean_ws(parts[0]) if parts else ""
    selected: list[str] = []
    if lead:
        selected.append(lead)

    # First pass: explicitly relevant business/operations/segment/product sections
    for i in range(1, len(parts) - 1, 2):
        heading = parts[i].strip()
        body = clean_ws(parts[i + 1])
        if not body or len(body) < 60:
            continue
        if EXCLUDE_SUB_DE.search(heading) or SKIP_SECTIONS_DE.match(heading):
            continue
        if KEEP_SECTIONS_DE.search(heading):
            # Clean level-3 subsections inside kept section
            subparts = re.split(r"(?m)^===\s+([^=\n]+?)\s+===\s*$", body)
            kept_body = []
            if clean_ws(subparts[0]):
                kept_body.append(clean_ws(subparts[0]))
            for j in range(1, len(subparts) - 1, 2):
                sh = subparts[j].strip()
                sb = clean_ws(subparts[j + 1])
                if not EXCLUDE_SUB_DE.search(sh) and len(sb) >= 40:
                    kept_body.append(f"{sh}: {sb}")
            joined = "\n".join(kept_body).strip()
            if len(joined) >= 60:
                selected.append(f"{heading}: {joined}")

    # Second pass: if text is still short (< 1400 chars), include non-excluded neutral level-2 sections
    if sum(len(x) for x in selected) < 1400:
        already = "\n".join(selected)
        for i in range(1, len(parts) - 1, 2):
            heading = parts[i].strip()
            body = clean_ws(parts[i + 1])
            if len(body) < 80:
                continue
            if EXCLUDE_SUB_DE.search(heading) or SKIP_SECTIONS_DE.match(heading):
                continue
            if f"{heading}: " not in already:
                selected.append(f"{heading}: {body}")
                if sum(len(x) for x in selected) >= 2800:
                    break

    combined = "\n\n".join(selected)
    if not combined.lower().startswith(company_name.lower().split()[0]):
        combined = f"{company_name}. {combined}"
    return truncate_sentences(combined, max_chars=5350)


def resolve_dewiki_titles(qids: list[str]) -> dict[str, str]:
    sess = requests.Session()
    sess.headers.update(WIKI_HEADERS)
    r = sess.get(
        "https://www.wikidata.org/w/api.php",
        params={
            "action": "wbgetentities",
            "ids": "|".join(qids),
            "props": "sitelinks",
            "sitefilter": "dewiki",
            "format": "json",
        },
        timeout=30,
    )
    r.raise_for_status()
    entities = r.json().get("entities", {})
    out = {}
    for q in qids:
        sl = entities.get(q, {}).get("sitelinks", {}).get("dewiki", {})
        if sl and sl.get("title"):
            out[q] = sl["title"]
    return out


def fetch_de_wiki_texts(dax_firms: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    qids = [f["qid"] for f in dax_firms]
    de_titles = resolve_dewiki_titles(qids)
    assert len(de_titles) == 40, f"Expected 40 dewiki titles, got {len(de_titles)}"

    sess = requests.Session()
    sess.headers.update(WIKI_HEADERS)
    out: dict[str, dict[str, Any]] = {}
    for idx, f in enumerate(dax_firms, 1):
        sym = f["symbol"]
        qid = f["qid"]
        de_title = de_titles[qid]
        time.sleep(0.08)
        r = sess.get(
            "https://de.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "format": "json",
                "prop": "extracts",
                "explaintext": "1",
                "redirects": "1",
                "titles": de_title,
            },
            timeout=25,
        )
        r.raise_for_status()
        pages = r.json().get("query", {}).get("pages", {})
        full_txt = next(iter(pages.values())).get("extract", "") if pages else ""
        de_rich = extract_rich_german_wiki(full_txt, f["name"])
        out[sym] = {
            "de_wiki_title": de_title,
            "de_rich_text": de_rich,
            "de_rich_chars": len(de_rich),
        }
        print(f"[{idx:2d}/40] DAX {sym:5s} ({de_title[:32]:32s}) -> {len(de_rich):4d}c", flush=True)
    return out


def main() -> None:
    v3_path = OUT_DIR / "constituents_v3_dax_de.json"
    if v3_path.exists():
        firms = json.loads(v3_path.read_text())
        dax_firms = [f for f in firms if f["index"] == "DAX40"]
        sp_firms = [f for f in firms if f["index"] == "SP100"]
        print("=== Step 1: Loaded cached native German DAX 40 Wikipedia profiles ===", flush=True)
    else:
        firms = json.loads((OUT_DIR / "constituents_v2_rich.json").read_text())
        dax_firms = [f for f in firms if f["index"] == "DAX40"]
        sp_firms = [f for f in firms if f["index"] == "SP100"]
        assert len(dax_firms) == 40 and len(sp_firms) == 100
        print("=== Step 1: Fetching native German Wikipedia Business & Operations profiles for DAX 40 ===", flush=True)
        de_data = fetch_de_wiki_texts(dax_firms)
        for f in dax_firms:
            sym = f["symbol"]
            f["de_wiki_title"] = de_data[sym]["de_wiki_title"]
            f["de_rich_text"] = de_data[sym]["de_rich_text"]
            f["de_rich_chars"] = de_data[sym]["de_rich_chars"]
            f["en_rich_text"] = f["rich_text"]
            f["en_rich_chars"] = f["rich_chars"]
        v3_path.write_text(json.dumps(firms, indent=2, ensure_ascii=False))

    de_lens = sorted(f["de_rich_chars"] for f in dax_firms)
    print(
        f"DAX 40 DE chars: min={de_lens[0]}, median={(de_lens[19]+de_lens[20])//2}, max={de_lens[-1]} "
        f"(vs EN median={sorted(f['en_rich_chars'] for f in dax_firms)[20]})",
        flush=True,
    )

    print("\n=== Step 2: Encoding DAX 40 (German) with A0 Zero-Shot & A5 CompanySim-Nemotron3-8B ===", flush=True)
    dax_de_texts = [f["de_rich_text"] for f in dax_firms]
    v2_npz = np.load(OUT_DIR / "companysim_v2_embeddings.npz")
    a0_sp_4096 = v2_npz["a0_sp_4096"]
    a5_sp_4096 = v2_npz["a5_sp_4096"]

    hf_id = "nvidia/Nemotron-3-Embed-8B-BF16"
    rev = "13f9e0c9178f17da61b3f311a40b7c5b4d47860f"
    adapter = str(RUNS_DIR / "companysim_nemotron3_8b_flagship_mrl/checkpoint-600")

    tokenizer = AutoTokenizer.from_pretrained(hf_id, revision=rev, cache_dir=LOCAL_HF_HUB, local_files_only=True, trust_remote_code=True)
    tokenizer.padding_side = "right"
    base = AutoModel.from_pretrained(
        hf_id, revision=rev, cache_dir=LOCAL_HF_HUB, local_files_only=True, trust_remote_code=True,
        dtype=torch.bfloat16, device_map={"": 0}
    ).eval()

    a0_dax_de_p = embed21.encode_texts(base, tokenizer, dax_de_texts, prefix="passage: ", max_length=1024, batch_size=6)
    a0_dax_de_q = embed21.encode_texts(base, tokenizer, dax_de_texts, prefix="query: ", max_length=1024, batch_size=6)

    model = PeftModel.from_pretrained(base, adapter).merge_and_unload().eval()
    a5_dax_de_p = embed21.encode_texts(model, tokenizer, dax_de_texts, prefix="passage: ", max_length=1024, batch_size=6)
    a5_dax_de_q = embed21.encode_texts(model, tokenizer, dax_de_texts, prefix="query: ", max_length=1024, batch_size=6)

    a0_de_4096 = embed21.l2_norm(a0_dax_de_p)
    a0_de_q_4096 = embed21.l2_norm(a0_dax_de_q)
    a5_de_4096 = embed21.l2_norm(a5_dax_de_p)
    a5_de_q_4096 = embed21.l2_norm(a5_dax_de_q)
    a5_de_1024 = embed21.l2_norm(a5_dax_de_p[:, :1024])
    a5_de_512 = embed21.l2_norm(a5_dax_de_p[:, :512])

    np.savez_compressed(
        OUT_DIR / "companysim_v3_dax_de_embeddings.npz",
        a0_dax_de_4096=a0_de_4096.astype(np.float32),
        a0_dax_de_q_4096=a0_de_q_4096.astype(np.float32),
        a5_dax_de_4096=a5_de_4096.astype(np.float32),
        a5_dax_de_q_4096=a5_de_q_4096.astype(np.float32),
        a5_dax_de_1024=a5_de_1024.astype(np.float32),
        a5_dax_de_512=a5_de_512.astype(np.float32),
    )

    print("\n=== Step 3: Quantitative Comparison (German DAX 40 vs English DAX 40) ===", flush=True)
    rep_de = {
        "de_chars_summary": {"min": de_lens[0], "median": (de_lens[19] + de_lens[20]) // 2, "max": de_lens[-1]},
        "A0_dax40_de_4096": embed21.eval_embedding_space(dax_firms, a0_de_4096, range(7, 14), "A0 Zero-Shot | DAX 40 DE (4096d)"),
        "A5_dax40_de_4096": embed21.eval_embedding_space(dax_firms, a5_de_4096, range(7, 14), "A5 CompanySim | DAX 40 DE (4096d)"),
        "A5_dax40_de_1024": embed21.eval_embedding_space(dax_firms, a5_de_1024, range(7, 14), "A5 CompanySim | DAX 40 DE (1024d)"),
        "A5_dax40_de_512": embed21.eval_embedding_space(dax_firms, a5_de_512, range(7, 14), "A5 CompanySim | DAX 40 DE (512d) "),
    }

    # Check DE vs EN self-alignment cosine for the 40 DAX firms
    a0_en_4096 = v2_npz["a0_dax_4096"]
    a5_en_4096 = v2_npz["a5_dax_4096"]
    sim_de_en_a0 = a0_de_4096 @ a0_en_4096.T
    sim_de_en_a5 = a5_de_4096 @ a5_en_4096.T
    r1_a0 = float(np.mean(np.argmax(sim_de_en_a0, axis=1) == np.arange(40)))
    r1_a5 = float(np.mean(np.argmax(sim_de_en_a5, axis=1) == np.arange(40)))
    diag_a0 = float(np.mean(np.diag(sim_de_en_a0)))
    diag_a5 = float(np.mean(np.diag(sim_de_en_a5)))
    print(f"\n[DAX 40 DE <-> EN Alignment] A0: R@1={100*r1_a0:.1f}%, mean_cos={diag_a0:.3f} | A5: R@1={100*r1_a5:.1f}%, mean_cos={diag_a5:.3f}", flush=True)
    rep_de["de_en_alignment"] = {
        "A0_R1": round(100 * r1_a0, 2), "A0_mean_cos": round(diag_a0, 4),
        "A5_R1": round(100 * r1_a5, 2), "A5_mean_cos": round(diag_a5, 4),
    }

    # True Cross-Lingual DE (DAX 40) -> EN (S&P 100 2025-2026 10-Ks) matching!
    # Check both passage-to-passage AND query-to-passage!
    for tag, qm, dm in [
        ("A0_de_q_to_sp_en", a0_de_q_4096, a0_sp_4096),
        ("A5_de_q_to_sp_en", a5_de_q_4096, a5_sp_4096),
        ("A5_de_p_to_sp_en", a5_de_4096, a5_sp_4096),
    ]:
        cs = qm @ dm.T
        matches = {}
        sec_hits = 0
        for i, df in enumerate(dax_firms):
            top3 = np.argsort(-cs[i])[:3]
            if sp_firms[top3[0]]["gics_sector"] == df["gics_sector"]:
                sec_hits += 1
            matches[df["symbol"]] = [
                {"symbol": sp_firms[j]["symbol"], "name": sp_firms[j]["name"], "gics": sp_firms[j]["gics_sector"], "cos": round(float(cs[i, j]), 4)}
                for j in top3
            ]
        rep_de[tag] = {"gics_1nn_crosslingual": round(100 * sec_hits / 40, 1), "top3": matches}
        print(f"  [Cross-Lingual {tag}] Transatlantic GICS Sector 1-NN = {sec_hits}/40 ({100*sec_hits/40:.1f}%)", flush=True)

    print("\n=== Top Cross-Lingual Pairs (DAX 40 DE query -> S&P 100 2025/26 EN 10-K, A5 4096d) ===", flush=True)
    for sym in ["QIA", "BAYN", "SAP", "IFX", "AIR", "DBK", "ENR", "BMW", "MBG", "ALV", "MUV2", "DTE", "DHL", "ADS", "SHL", "FRE", "RHM", "EOAN", "BAS"]:
        t3 = rep_de["A5_de_q_to_sp_en"]["top3"][sym]
        t3_str = ", ".join(f"{x['symbol']} ({x['name']}, {x['cos']:.2f})" for x in t3[:2])
        print(f"  {sym:5s} -> {t3_str}", flush=True)

    print("\n=== Ward k=11 & k=12 clusters for A5 DAX 40 DE (4096d) ===", flush=True)
    for k in ("10", "11", "12"):
        w = rep_de["A5_dax40_de_4096"]["ward_scan"][k]
        print(f"\n--- k={k} (Sil={w['silhouette']:.4f}, NMI={w['nmi_gics']:.4f}, ARI={w['ari_gics']:.4f}) ---", flush=True)
        for cid, members in sorted(w["groups"].items(), key=lambda kv: -len(kv[1])):
            syms = [m.split(" ")[0] for m in members]
            print(f"  C{cid:2s} ({len(syms):2d}): {', '.join(syms)}", flush=True)

    (OUT_DIR / "v3_dax_de_analysis_report.json").write_text(json.dumps(rep_de, indent=2, ensure_ascii=False))
    print("\nSaved v3_dax_de_analysis_report.json!", flush=True)


if __name__ == "__main__":
    main()
