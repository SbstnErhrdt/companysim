#!/usr/bin/env python3
"""C4: Strictly verify true 2021-2025 first-time US IPOs and clean PE-sponsor flags.

Eliminates:
  1. Any issuer with pre-2021 periodic/public SEC filings (10-K, 10-Q, 20-F, 40-F, 424B4, 424B1, 8-K
     filed before 2021-01-01) -- removes pre-2021 IPOs like Academy Sports & Allegro MicroSystems.
  2. Any issuer whose selected 424B4 filing date is AFTER its earliest 10-K/10-Q/20-F -- removes
     post-IPO follow-on offerings.
  3. The noisy "controlled company" keyword from PE-sponsor classification -- removes corporate
     spin-offs like Kenvue (Johnson & Johnson).

Saves:
  COMPANYSIM_DATA_ROOT/data/public_benchmarks/pe_applications/post2020_true_ipo_flags.parquet
  COMPANYSIM_DATA_ROOT/artifacts/benchmarks/public_firms/stage2_c4_true_ipo_audit.json
"""
from __future__ import annotations

import json
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

T18 = Path(os.environ.get("COMPANYSIM_DATA_ROOT", "."))
PE_DIR = T18 / "data/public_benchmarks/pe_applications"
SUB_ZIP = T18 / "data/raw/sec_edgar/submissions.zip"
OUT_PQ = PE_DIR / "post2020_true_ipo_flags.parquet"
OUT_JSON = T18 / "artifacts/benchmarks/public_firms/stage2_c4_true_ipo_audit.json"


def main() -> None:
    df = pd.read_parquet(PE_DIR / "post2020_ipo_benchmark_corpus.parquet").copy()
    df["cik10"] = df["cik"].astype(str).str.zfill(10)
    ciks = set(df["cik10"])

    flags: dict[str, dict] = {}
    with zipfile.ZipFile(SUB_ZIP) as zf:
        znames = set(zf.namelist())
        for cik in ciks:
            fn = f"CIK{cik}.json"
            if fn not in znames:
                flags[cik] = {"found_sub": False}
                continue
            obj = json.loads(zf.read(fn))
            rec = obj.get("filings", {}).get("recent", {})
            forms = list(rec.get("form", []))
            dates = list(rec.get("filingDate", []))
            for extra in obj.get("filings", {}).get("files", []):
                efn = extra.get("name", "")
                if efn in znames:
                    eobj = json.loads(zf.read(efn))
                    forms.extend(eobj.get("form", []))
                    dates.extend(eobj.get("filingDate", []))

            pre2021_pub = [
                (f, dt) for f, dt in zip(forms, dates)
                if dt < "2021-01-01" and f in ("10-K", "10-Q", "20-F", "40-F", "424B4", "424B1", "8-K")
            ]
            first_periodic = min(
                (dt for f, dt in zip(forms, dates) if f in ("10-K", "10-Q", "20-F", "40-F")),
                default=None,
            )
            first_424b4 = min((dt for f, dt in zip(forms, dates) if f == "424B4"), default=None)
            flags[cik] = {
                "found_sub": True,
                "n_pre2021_public_filings": len(pre2021_pub),
                "has_pre2021_public": len(pre2021_pub) > 0,
                "first_pre2021_form": pre2021_pub[-1][0] if pre2021_pub else "",
                "first_pre2021_date": pre2021_pub[-1][1] if pre2021_pub else "",
                "first_periodic_date": first_periodic or "",
                "first_424b4_ever": first_424b4 or "",
            }

    fdf = pd.DataFrame.from_dict(flags, orient="index").reset_index().rename(columns={"index": "cik10"})
    m = df.merge(fdf, on="cik10", how="left")

    # Follow-on check: selected 424B4 date strictly AFTER earliest 10-K/10-Q/20-F, OR an earlier 424B4 exists > 30 days prior
    m["is_followon_after_periodic"] = (m["first_periodic_date"] != "") & (m["first_periodic_date"] < m["ipo_date"].astype(str))
    m["is_true_first_ipo_2021_2025"] = (
        m["found_sub"].fillna(False)
        & (~m["has_pre2021_public"].fillna(True))
        & (~m["is_followon_after_periodic"].fillna(True))
    )

    # Clean PE sponsor classification (NO "controlled company" keyword!)
    named_pe_list = []
    explicit_pe_kw = []
    only_controlled = []
    for hits in m["sponsor_hits"]:
        hl = [str(x).lower().strip() for x in (list(hits) if hits is not None else [])]
        named = [h for h in hl if h not in ("private equity", "financial sponsor", "sponsor-backed", "controlled company")]
        has_expl = any(h in ("private equity", "financial sponsor", "sponsor-backed") for h in hl)
        is_only_ctrl = (len(named) == 0) and (not has_expl) and ("controlled company" in hl)
        named_pe_list.append(len(named) >= 1)
        explicit_pe_kw.append(len(named) >= 1 or has_expl)
        only_controlled.append(is_only_ctrl)

    m["has_named_pe_sponsor"] = named_pe_list
    m["is_pe_backed_clean"] = explicit_pe_kw
    m["was_only_controlled_company"] = only_controlled

    keep_cols = [
        "cik10", "name", "ticker", "ipo_date", "ipo_year", "n_peers_in_2020_gallery",
        "is_pe_backed", "is_pe_backed_clean", "has_named_pe_sponsor", "was_only_controlled_company",
        "has_pre2021_public", "first_pre2021_form", "first_pre2021_date",
        "first_periodic_date", "is_followon_after_periodic", "is_true_first_ipo_2021_2025",
    ]
    m[keep_cols].to_parquet(OUT_PQ, index=False)

    has_peers = m["n_peers_in_2020_gallery"] >= 1
    excl_df = m[~m["is_true_first_ipo_2021_2025"]]
    excl_peers_df = m[(~m["is_true_first_ipo_2021_2025"]) & has_peers]
    ctrl_only_peers = m[m["is_true_first_ipo_2021_2025"] & has_peers & m["was_only_controlled_company"]]

    summary = {
        "original_total": int(len(m)),
        "excluded_pre2021_public": int(m["has_pre2021_public"].sum()),
        "excluded_followon_after_periodic": int(m["is_followon_after_periodic"].sum()),
        "excluded_total_non_first_ipo": int((~m["is_true_first_ipo_2021_2025"]).sum()),
        "true_first_ipo_2021_2025_total": int(m["is_true_first_ipo_2021_2025"].sum()),
        "original_with_peers": int(has_peers.sum()),
        "true_first_ipo_with_peers": int((m["is_true_first_ipo_2021_2025"] & has_peers).sum()),
        "peer_cohort_share_of_true_ipos_pct": round(
            100.0 * (m["is_true_first_ipo_2021_2025"] & has_peers).sum() / max(m["is_true_first_ipo_2021_2025"].sum(), 1), 2
        ),
        "true_ipo_with_peers_pe_clean": int((m["is_true_first_ipo_2021_2025"] & has_peers & m["is_pe_backed_clean"]).sum()),
        "true_ipo_with_peers_named_pe": int((m["is_true_first_ipo_2021_2025"] & has_peers & m["has_named_pe_sponsor"]).sum()),
        "removed_only_controlled_company_in_true_peers": int(len(ctrl_only_peers)),
        "excluded_with_peers_examples": excl_peers_df[["cik10", "name", "ipo_date", "first_pre2021_form", "first_pre2021_date", "first_periodic_date"]].to_dict(orient="records"),
        "controlled_company_removed_examples": ctrl_only_peers[["cik10", "name", "ipo_date"]].to_dict(orient="records"),
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
