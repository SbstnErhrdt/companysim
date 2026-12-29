"""Query-grouped multi-pillar contrastive dataset & collator for CompanySim-8B."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import Dataset

from companysim.grad_cache import (
    CandidateMeta,
    ObservedPeerIndex,
    QueryGroupMeta,
    normalized_text_hash,
)


@dataclass(frozen=True)
class QueryGroupRow:
    query_id: str
    query_group_id: str
    query_industry: str
    query_text: str
    pos_id: str
    pos_group_id: str
    pos_industry: str
    pos_text: str
    neg_ids: tuple[str, ...]
    neg_group_ids: tuple[str, ...]
    neg_industries: tuple[str, ...]
    neg_texts: tuple[str, ...]
    pillar: str
    weight: float
    has_teacher_margin: bool = False
    teacher_pos_score: float = 0.0
    teacher_neg_scores: tuple[float, ...] = ()


class CompanyQueryGroupDataset(Dataset):
    """Parquet-backed dataset of query groups (1 anchor + 1 positive + K explicit hard negatives)."""

    def __init__(
        self,
        parquet_path: str | Path,
        *,
        allowed_pillars: set[str] | None = None,
        max_negatives: int = 1,
        pillar_weights: dict[str, float] | None = None,
    ) -> None:
        df = pd.read_parquet(parquet_path)
        if allowed_pillars:
            df = df[df["pillar"].isin(allowed_pillars)].reset_index(drop=True)

        p_weights = pillar_weights or {}
        self.rows: list[QueryGroupRow] = []
        self._peer_pairs: list[tuple[str, str, str, str]] = []

        for _, r in df.iterrows():
            pillar = str(r["pillar"])
            w = float(p_weights.get(pillar, r.get("weight", 1.0)))

            neg_ids = json.loads(r["neg_ids_json"]) if pd.notna(r.get("neg_ids_json")) else []
            neg_gids = json.loads(r["neg_group_ids_json"]) if pd.notna(r.get("neg_group_ids_json")) else []
            neg_inds = json.loads(r["neg_industries_json"]) if pd.notna(r.get("neg_industries_json")) else []
            neg_txts = json.loads(r["neg_texts_json"]) if pd.notna(r.get("neg_texts_json")) else []
            k = min(max_negatives, len(neg_ids), len(neg_txts))

            has_tm = bool(r.get("has_teacher_margin", False))
            t_pos = float(r.get("teacher_pos_score", 0.0) or 0.0)
            t_negs_raw = json.loads(r["teacher_neg_scores_json"]) if pd.notna(r.get("teacher_neg_scores_json")) else []
            t_negs = tuple(float(x) for x in t_negs_raw[:k])

            q_id = str(r["query_id"])
            q_gid = str(r["query_group_id"])
            p_id = str(r["pos_id"])
            p_gid = str(r["pos_group_id"])

            self.rows.append(
                QueryGroupRow(
                    query_id=q_id,
                    query_group_id=q_gid,
                    query_industry=str(r.get("query_industry") or ""),
                    query_text=str(r["query_text"]),
                    pos_id=p_id,
                    pos_group_id=p_gid,
                    pos_industry=str(r.get("pos_industry") or ""),
                    pos_text=str(r["pos_text"]),
                    neg_ids=tuple(str(x) for x in neg_ids[:k]),
                    neg_group_ids=tuple(str(x) for x in neg_gids[:k]),
                    neg_industries=tuple(str(x) for x in neg_inds[:k]),
                    neg_texts=tuple(str(x) for x in neg_txts[:k]),
                    pillar=pillar,
                    weight=w,
                    has_teacher_margin=has_tm and len(t_negs) == k and k > 0,
                    teacher_pos_score=t_pos,
                    teacher_neg_scores=t_negs,
                )
            )
            self._peer_pairs.append((q_id, q_gid, p_id, p_gid))

    def build_observed_peer_index(self) -> ObservedPeerIndex:
        return ObservedPeerIndex.from_pairs(self._peer_pairs)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> QueryGroupRow:
        return self.rows[idx]


class CompanyCollator:
    """Tokenizes a chunk of QueryGroupRows into GradCache-ready tensors & collision metadata."""

    def __init__(
        self,
        tokenizer: Any,
        *,
        query_prefix: str = "",
        doc_prefix: str = "",
        max_length: int = 1024,
    ) -> None:
        self.tokenizer = tokenizer
        self.query_prefix = query_prefix
        self.doc_prefix = doc_prefix
        self.max_length = int(max_length)

    def __call__(self, batch: list[QueryGroupRow]) -> dict[str, Any]:
        q_texts: list[str] = []
        c_texts: list[str] = []
        groups: list[QueryGroupMeta] = []
        candidates: list[CandidateMeta] = []

        for g_idx, row in enumerate(batch):
            q_texts.append(self.query_prefix + row.query_text)
            col_start = len(c_texts)
            pos_col = col_start

            # Positive candidate first
            c_texts.append(self.doc_prefix + row.pos_text)
            candidates.append(
                CandidateMeta(
                    owner_group=g_idx,
                    company_id=row.pos_id,
                    group_id=row.pos_group_id,
                    industry=row.pos_industry,
                    text_hash=normalized_text_hash(row.pos_text),
                )
            )
            # Explicit hard negative(s) next
            for nid, ngid, nind, ntxt in zip(row.neg_ids, row.neg_group_ids, row.neg_industries, row.neg_texts):
                c_texts.append(self.doc_prefix + ntxt)
                candidates.append(
                    CandidateMeta(
                        owner_group=g_idx,
                        company_id=nid,
                        group_id=ngid,
                        industry=nind,
                        text_hash=normalized_text_hash(ntxt),
                    )
                )
            col_end = len(c_texts)

            groups.append(
                QueryGroupMeta(
                    query_id=row.query_id,
                    query_group_id=row.query_group_id,
                    query_industry=row.query_industry,
                    query_text_hash=normalized_text_hash(row.query_text),
                    pos_col=pos_col,
                    own_col_start=col_start,
                    own_col_end=col_end,
                    weight=row.weight,
                    pillar=row.pillar,
                    has_teacher_margin=row.has_teacher_margin,
                    teacher_pos_score=row.teacher_pos_score,
                    teacher_neg_scores=row.teacher_neg_scores,
                )
            )

        q_tok = self.tokenizer(
            q_texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        c_tok = self.tokenizer(
            c_texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "q_input_ids": q_tok["input_ids"],
            "q_attention_mask": q_tok["attention_mask"],
            "c_input_ids": c_tok["input_ids"],
            "c_attention_mask": c_tok["attention_mask"],
            "groups": groups,
            "candidates": candidates,
        }


class CompanySuperBatchCollator:
    """Assembles a full super-batch of raw prefixed strings + collision metadata without premature padding."""

    def __init__(self, *, query_prefix: str = "", doc_prefix: str = "") -> None:
        self.query_prefix = query_prefix
        self.doc_prefix = doc_prefix

    def __call__(self, batch: list[QueryGroupRow]) -> dict[str, Any]:
        q_texts: list[str] = []
        c_texts: list[str] = []
        groups: list[QueryGroupMeta] = []
        candidates: list[CandidateMeta] = []

        for g_idx, row in enumerate(batch):
            q_texts.append(self.query_prefix + row.query_text)
            col_start = len(c_texts)
            pos_col = col_start

            c_texts.append(self.doc_prefix + row.pos_text)
            candidates.append(
                CandidateMeta(
                    owner_group=g_idx,
                    company_id=row.pos_id,
                    group_id=row.pos_group_id,
                    industry=row.pos_industry,
                    text_hash=normalized_text_hash(row.pos_text),
                )
            )
            for nid, ngid, nind, ntxt in zip(row.neg_ids, row.neg_group_ids, row.neg_industries, row.neg_texts):
                c_texts.append(self.doc_prefix + ntxt)
                candidates.append(
                    CandidateMeta(
                        owner_group=g_idx,
                        company_id=nid,
                        group_id=ngid,
                        industry=nind,
                        text_hash=normalized_text_hash(ntxt),
                    )
                )
            col_end = len(c_texts)
            groups.append(
                QueryGroupMeta(
                    query_id=row.query_id,
                    query_group_id=row.query_group_id,
                    query_industry=row.query_industry,
                    query_text_hash=normalized_text_hash(row.query_text),
                    pos_col=pos_col,
                    own_col_start=col_start,
                    own_col_end=col_end,
                    weight=row.weight,
                    pillar=row.pillar,
                    has_teacher_margin=row.has_teacher_margin,
                    teacher_pos_score=row.teacher_pos_score,
                    teacher_neg_scores=row.teacher_neg_scores,
                )
            )
        return {"q_texts": q_texts, "c_texts": c_texts, "groups": groups, "candidates": candidates}
