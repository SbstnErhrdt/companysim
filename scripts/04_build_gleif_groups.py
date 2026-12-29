#!/usr/bin/env python3
"""Build CC0 GLEIF corporate-group closure & registry-ID linkage table under COMPANYSIM_DATA_ROOT.

Inputs (CC0 1.0 Public Domain):
  - data/raw/gleif/gleif_goldencopy_lei2_20261209.csv.zip
  - data/raw/gleif/gleif_goldencopy_rr_20261209.csv.zip

Outputs (data/processed/):
  - gleif_entities.parquet : Compact LEI table with legal_name, country, reg_auth_id, reg_entity_id,
                             status, and Union-Find corporate_group_id (from Level 2 consolidation edges).
"""
from __future__ import annotations

import csv
import io
import time
import zipfile
from collections import Counter
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
GLEIF_DIR = REPO_ROOT / "data" / "raw" / "gleif"
PROC_DIR = REPO_ROOT / "data" / "processed"
PROC_DIR.mkdir(parents=True, exist_ok=True)

CONSOLIDATION_TYPES = {
    "IS_DIRECTLY_CONSOLIDATED_BY",
    "IS_ULTIMATELY_CONSOLIDATED_BY",
    "IS_INTERNATIONAL_BRANCH_OF",
}


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        p = self.parent.get(x, x)
        if p != x:
            p = self.find(p)
            self.parent[x] = p
        return p

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def main() -> None:
    t0 = time.time()
    rr_zip = sorted(GLEIF_DIR.glob("*_rr_*.zip"))[-1]
    lei_zip = sorted(GLEIF_DIR.glob("*_lei2_*.zip"))[-1]

    # 1. Parse Level 2 consolidation edges into Union-Find corporate groups
    uf = UnionFind()
    rel_counts: Counter[str] = Counter()
    active_edges = 0
    with zipfile.ZipFile(rr_zip) as zf:
        with zf.open(zf.infolist()[0]) as raw:
            reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8"))
            for row in reader:
                rtype = row.get("Relationship.RelationshipType", "")
                status = row.get("Relationship.RelationshipStatus", "")
                rel_counts[rtype] += 1
                if rtype in CONSOLIDATION_TYPES and status == "ACTIVE":
                    s = (row.get("Relationship.StartNode.NodeID") or "").strip()
                    e = (row.get("Relationship.EndNode.NodeID") or "").strip()
                    if s and e:
                        uf.union(s, e)
                        active_edges += 1
    print(f"GLEIF L2: active consolidation edges={active_edges:,}, rel_types={dict(rel_counts.most_common(6))} ({time.time()-t0:.1f}s)", flush=True)

    # 2. Stream Level 1 entities into compact Parquet
    rows = []
    with zipfile.ZipFile(lei_zip) as zf:
        with zf.open(zf.infolist()[0]) as raw:
            reader = csv.reader(io.TextIOWrapper(raw, encoding="utf-8"))
            hdr = next(reader)
            idx = {h: i for i, h in enumerate(hdr)}
            i_lei = idx["LEI"]
            i_name = idx["Entity.LegalName"]
            i_lc = idx["Entity.LegalAddress.Country"]
            i_hc = idx["Entity.HeadquartersAddress.Country"]
            i_ra = idx["Entity.RegistrationAuthority.RegistrationAuthorityID"]
            i_re = idx["Entity.RegistrationAuthority.RegistrationAuthorityEntityID"]
            i_st = idx["Entity.EntityStatus"]

            for n, row in enumerate(reader, start=1):
                lei = row[i_lei].strip()
                if not lei:
                    continue
                rows.append(
                    (
                        lei,
                        row[i_name].strip(),
                        row[i_hc].strip() or row[i_lc].strip() or None,
                        row[i_ra].strip() or None,
                        row[i_re].strip() or None,
                        row[i_st].strip() or None,
                        uf.find(lei),
                    )
                )
                if n % 1_000_000 == 0:
                    print(f"  parsed {n:,} GLEIF L1 rows ({time.time()-t0:.1f}s)", flush=True)

    df = pd.DataFrame(
        rows,
        columns=["lei", "legal_name", "country", "reg_authority_id", "reg_entity_id", "entity_status", "corporate_group_id"],
    )
    out = PROC_DIR / "gleif_entities.parquet"
    df.to_parquet(out, index=False)
    multi_groups = (df.groupby("corporate_group_id").size() > 1).sum()
    print(
        f"Wrote {out}: {len(df):,} LEIs, unique corporate groups={df['corporate_group_id'].nunique():,}, "
        f"multi-entity groups={multi_groups:,}, top countries={df['country'].value_counts().head(8).to_dict()} "
        f"({time.time()-t0:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
