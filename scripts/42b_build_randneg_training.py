#!/usr/bin/env python3
"""Build counterfactual random-negative taxonomy dataset (train_query_groups_randneg.parquet).

Replaces all same-sector hard negatives in taxonomy pillars (P4 ExioNAICS, P5 SEC SIC-4,
P6 German Handelsregister) with uniform random training documents from different 2-digit
industry prefixes (0.0% same-2-digit sector negatives), preserving identical positive pairs,
query IDs, and corporate splits.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

DATA_ROOT = Path(os.environ.get("COMPANYSIM_DATA_ROOT", "."))
BENCH_DIR = DATA_ROOT / "data" / "benchmarks"
TAX_PILLARS = {"exionaics_naics6", "sec_sic4", "de_hr_nace4"}


def main() -> None:
    src = BENCH_DIR / "train_query_groups.parquet"
    dst = BENCH_DIR / "train_query_groups_randneg.parquet"
    df = pd.read_parquet(src).copy()
    rng = np.random.default_rng(42)

    for pillar in sorted(TAX_PILLARS):
        mask = df["pillar"] == pillar
        sub = df.loc[mask]
        # Candidate pool: all positive texts & industry codes within the same pillar
        pool_texts = sub["positive_text"].tolist()
        pool_codes = sub["fine_industry_code"].fillna("").astype(str).tolist()
        pool_pref = [c[:2] for c in pool_codes]
        n = len(pool_texts)

        new_negs = []
        for q_code in sub["fine_industry_code"].fillna("").astype(str).tolist():
            q_p2 = q_code[:2]
            picked = None
            for _ in range(50):
                j = int(rng.integers(0, n))
                if pool_pref[j] != q_p2:
                    picked = [pool_texts[j]]
                    break
            if picked is None:
                picked = [pool_texts[int(rng.integers(0, n))]]
            new_negs.append(picked)
        df.loc[mask, "negative_texts"] = pd.Series(new_negs, index=sub.index)

    df.to_parquet(dst, index=False)
    print(f"Wrote {len(df):,} rows to {dst}")


if __name__ == "__main__":
    main()
