"""Exact numerical equivalence & collision-masking invariant unit tests for CompanySim GradCache."""
from __future__ import annotations

import unittest

import torch
import torch.nn as nn

from companysim.grad_cache import (
    CandidateMeta,
    GradCacheConfig,
    ObservedPeerIndex,
    QueryGroupMeta,
    build_company_collision_mask,
    company_masked_mrl_loss,
    run_grad_cache_step,
)
from companysim.pooling import pool_hidden_states


class _ToyEncoder(nn.Module):
    def __init__(self, vocab: int = 128, dim: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.drop = nn.Dropout(dropout)
        self.proj = nn.Linear(dim, dim)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, use_cache: bool = False):
        x = self.drop(self.emb(input_ids))
        h = self.proj(x)

        class _Out:
            last_hidden_state = h

        return _Out()


class TestCompanyGradCache(unittest.TestCase):
    def test_collision_mask_invariants(self) -> None:
        groups = [
            QueryGroupMeta("C1", "G_A", "NAICS:541511", "h_q1", pos_col=0, own_col_start=0, own_col_end=2, weight=1.0, pillar="def14a"),
            QueryGroupMeta("C2", "G_B", "NAICS:541511", "h_q2", pos_col=2, own_col_start=2, own_col_end=4, weight=1.0, pillar="def14a"),
            QueryGroupMeta("C3", "G_C", "NAICS:311111", "h_q3", pos_col=4, own_col_start=4, own_col_end=6, weight=1.0, pillar="exionaics"),
        ]
        cands = [
            CandidateMeta(0, "C1_POS", "G_P1", "NAICS:541512", "h_p1"),
            CandidateMeta(0, "C1_NEG", "G_N1", "NAICS:541511", "h_n1"),  # explicit hard neg of G0 -> MUST stay allowed for G0!
            CandidateMeta(1, "C_SIB_A", "G_A", "NAICS:999999", "h_sib"),  # same GLEIF group as Q0 -> MUST mask for Q0!
            CandidateMeta(1, "C_PEER_OF_C1", "G_X", "NAICS:222222", "h_peer"),  # observed positive of C1 -> MUST mask for Q0!
            CandidateMeta(2, "C_SAME_IND", "G_Z", "NAICS:541511", "h_ind"),  # same NAICS-6 as Q0 -> MUST mask for Q0!
            CandidateMeta(2, "C_SAFE_NEG", "G_SAFE", "NAICS:722511", "h_safe"),  # totally unrelated -> MUST stay allowed!
        ]
        obs = ObservedPeerIndex.from_pairs([("C1", "G_A", "C_PEER_OF_C1", "G_X")])
        cfg = GradCacheConfig(
            mask_same_corporate_group=True,
            mask_same_text=True,
            mask_observed_positives=True,
            mask_same_fine_industry=True,
            mask_duplicate_candidates=True,
        )
        allowed, stats = build_company_collision_mask(groups, cands, config=cfg, observed_peers=obs)
        # Row 0 checks:
        self.assertTrue(bool(allowed[0, 0]))   # own positive
        self.assertTrue(bool(allowed[0, 1]))   # own explicit hard neg (even though same NAICS-6!)
        self.assertFalse(bool(allowed[0, 2]))  # masked: same_corporate_group (G_A)
        self.assertFalse(bool(allowed[0, 3]))  # masked: observed_positive
        self.assertFalse(bool(allowed[0, 4]))  # masked: same_fine_industry
        self.assertTrue(bool(allowed[0, 5]))   # allowed safe cross-query negative
        self.assertEqual(stats["masked_by_reason"]["same_corporate_group"], 1)
        self.assertEqual(stats["masked_by_reason"]["observed_positive"], 1)

    def test_grad_cache_exact_equivalence_with_dropout_mrl_and_margin_mse(self) -> None:
        torch.manual_seed(1234)
        device = torch.device("cpu")
        cfg = GradCacheConfig(
            temperature=0.05,
            super_batch_chunks=2,
            query_micro_batch_size=2,
            candidate_micro_batch_size=3,
            matryoshka_dims=(16, 32, 64),
            matryoshka_weights=(0.2, 0.4, 0.4),
            margin_mse_coeff=0.25,
            margin_mse_teacher_scale=0.15,
        )

        # Build 2 chunks × 3 query groups × 2 candidates (1 pos + 1 neg)
        chunks = []
        for ch in range(2):
            q_ids = torch.randint(1, 100, (3, 10))
            q_mask = torch.ones((3, 10), dtype=torch.long)
            c_ids = torch.randint(1, 100, (6, 12))
            c_mask = torch.ones((6, 12), dtype=torch.long)
            groups = []
            cands = []
            for g in range(3):
                gid = ch * 3 + g
                groups.append(
                    QueryGroupMeta(
                        query_id=f"Q{gid}",
                        query_group_id=f"GQ{gid}",
                        query_industry=f"SIC:{1000 + gid}",
                        query_text_hash=f"hq{gid}",
                        pos_col=2 * g,
                        own_col_start=2 * g,
                        own_col_end=2 * g + 2,
                        weight=1.0 + 0.2 * g,
                        pillar="def14a",
                        has_teacher_margin=(g % 2 == 0),
                        teacher_pos_score=2.5,
                        teacher_neg_scores=(-1.2,),
                    )
                )
                cands.append(CandidateMeta(g, f"P{gid}", f"GP{gid}", f"SIC:{2000 + gid}", f"hp{gid}"))
                cands.append(CandidateMeta(g, f"N{gid}", f"GN{gid}", f"SIC:{3000 + gid}", f"hn{gid}"))
            chunks.append(
                {
                    "q_input_ids": q_ids,
                    "q_attention_mask": q_mask,
                    "c_input_ids": c_ids,
                    "c_attention_mask": c_mask,
                    "groups": groups,
                    "candidates": cands,
                }
            )

        # Model A: 3-pass GradCache (with dropout!)
        torch.manual_seed(999)
        m_gc = _ToyEncoder(dropout=0.15)
        m_gc.train()

        # Model B: Exact clone, uncached forward in same micro-chunk RNG sequence
        m_ref = _ToyEncoder(dropout=0.15)
        m_ref.load_state_dict(m_gc.state_dict())
        m_ref.train()

        torch.manual_seed(777)
        res = run_grad_cache_step(
            model=m_gc,
            super_batch_chunks=chunks,
            config=cfg,
            observed_peers=None,
            pooling="mean",
            device=device,
        )
        self.assertTrue(res.finite)

        # Replay exact uncached reference with identical RNG seed & subchunk order
        torch.manual_seed(777)
        all_a, all_b, all_g, all_c = [], [], [], []
        for ch in chunks:
            g_off, c_off = len(all_g), len(all_c)
            for g in ch["groups"]:
                all_g.append(
                    QueryGroupMeta(
                        g.query_id, g.query_group_id, g.query_industry, g.query_text_hash,
                        c_off + g.pos_col, c_off + g.own_col_start, c_off + g.own_col_end,
                        g.weight, g.pillar, g.has_teacher_margin, g.teacher_pos_score, g.teacher_neg_scores,
                    )
                )
            for c in ch["candidates"]:
                all_c.append(CandidateMeta(g_off + c.owner_group, c.company_id, c.group_id, c.industry, c.text_hash))
            for s in range(0, 3, 2):
                out = m_ref(ch["q_input_ids"][s : s + 2], ch["q_attention_mask"][s : s + 2])
                all_a.append(pool_hidden_states(out.last_hidden_state, ch["q_attention_mask"][s : s + 2], "mean"))
            for s in range(0, 6, 3):
                out = m_ref(ch["c_input_ids"][s : s + 3], ch["c_attention_mask"][s : s + 3])
                all_b.append(pool_hidden_states(out.last_hidden_state, ch["c_attention_mask"][s : s + 3], "mean"))

        loss_ref, _ = company_masked_mrl_loss(
            torch.cat(all_a, dim=0),
            torch.cat(all_b, dim=0),
            groups=all_g,
            candidates=all_c,
            config=cfg,
            observed_peers=None,
        )
        loss_ref.backward()

        self.assertAlmostEqual(res.loss_value, float(loss_ref.item()), places=5)
        for (n1, p1), (n2, p2) in zip(m_gc.named_parameters(), m_ref.named_parameters()):
            self.assertEqual(n1, n2)
            max_diff = float((p1.grad - p2.grad).abs().max().item())
            self.assertLess(max_diff, 1e-5, f"Grad mismatch on {n1}: max_diff={max_diff}")

    def test_dataset_collator_and_end_to_end_step(self) -> None:
        import json, tempfile
        from pathlib import Path
        import pandas as pd
        from companysim.dataset import CompanyCollator, CompanyQueryGroupDataset

        class _DummyTok:
            def __call__(self, texts, padding=True, truncation=True, max_length=64, return_tensors="pt"):
                seqs = [[(ord(ch) % 90) + 1 for ch in t[:max_length]] or [1] for t in texts]
                ml = max(len(s) for s in seqs)
                ids = torch.zeros((len(seqs), ml), dtype=torch.long)
                mask = torch.zeros((len(seqs), ml), dtype=torch.long)
                for i, s in enumerate(seqs):
                    ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
                    mask[i, : len(s)] = 1
                return {"input_ids": ids, "attention_mask": mask}

        rows = []
        for i in range(6):
            rows.append(
                {
                    "query_id": f"Q{i}",
                    "query_group_id": f"GQ{i}",
                    "query_industry": f"SIC:{1000 + i}",
                    "query_text": f"Company {i} develops cloud analytics software for enterprises.",
                    "pos_id": f"P{i}",
                    "pos_group_id": f"GP{i}",
                    "pos_industry": f"SIC:{1000 + i}",
                    "pos_text": f"Peer {i} sells enterprise SaaS business intelligence platforms.",
                    "neg_ids_json": json.dumps([f"N{i}"]),
                    "neg_group_ids_json": json.dumps([f"GN{i}"]),
                    "neg_industries_json": json.dumps([f"SIC:{5000 + i}"]),
                    "neg_texts_json": json.dumps([f"Unrelated {i} operates regional grocery stores."]),
                    "pillar": "def14a_board_peer" if i % 2 == 0 else "crosslingual_de_en",
                    "weight": 2.0 if i % 2 == 0 else 1.5,
                    "has_teacher_margin": False,
                    "teacher_pos_score": 0.0,
                    "teacher_neg_scores_json": "[]",
                }
            )
        with tempfile.TemporaryDirectory() as td:
            pq = Path(td) / "train.parquet"
            pd.DataFrame(rows).to_parquet(pq, index=False)
            ds = CompanyQueryGroupDataset(pq, max_negatives=1)
            self.assertEqual(len(ds), 6)
            obs = ds.build_observed_peer_index()
            self.assertEqual(obs.positive_edges, 6)
            col = CompanyCollator(_DummyTok(), query_prefix="Q: ", doc_prefix="D: ", max_length=32)
            ch1 = col([ds[0], ds[1], ds[2]])
            ch2 = col([ds[3], ds[4], ds[5]])
            model = _ToyEncoder(vocab=128, dim=64, dropout=0.05)
            cfg = GradCacheConfig(
                super_batch_chunks=2,
                query_micro_batch_size=2,
                candidate_micro_batch_size=3,
                matryoshka_dims=(16, 32, 64),
                matryoshka_weights=(0.2, 0.4, 0.4),
            )
            res = run_grad_cache_step(
                model=model,
                super_batch_chunks=[ch1, ch2],
                config=cfg,
                observed_peers=obs,
                pooling="last_token",
                device=torch.device("cpu"),
            )
            self.assertTrue(res.finite)
            self.assertGreater(res.stats["mean_effective_negatives"], 5.0)
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_length_sorted_token_budgeted_grad_cache_exact_equivalence(self) -> None:
        from companysim.dataset import CompanySuperBatchCollator, QueryGroupRow
        from companysim.grad_cache import _pack_length_sorted_microbatches, run_grad_cache_step_sorted

        class _VarLenTok:
            def __call__(self, texts, padding=False, truncation=True, max_length=64, return_tensors=None):
                seqs = [[(ord(ch) % 90) + 1 for ch in t[:max_length]] or [1] for t in texts]
                return {"input_ids": seqs}

            def pad(self, d, padding=True, return_tensors="pt"):
                seqs = d["input_ids"]
                ml = max(len(s) for s in seqs)
                ids = torch.zeros((len(seqs), ml), dtype=torch.long)
                mask = torch.zeros((len(seqs), ml), dtype=torch.long)
                for i, s in enumerate(seqs):
                    ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
                    mask[i, : len(s)] = 1
                return {"input_ids": ids, "attention_mask": mask}

        tok = _VarLenTok()
        # Deliberately mix very short (8 chars) and long (55 chars) texts to stress sorting + unscrambling!
        lengths = [52, 9, 44, 11, 58, 13, 28, 7]
        rows = []
        for i, L in enumerate(lengths):
            rows.append(
                QueryGroupRow(
                    query_id=f"Q{i}",
                    query_group_id=f"GQ{i}",
                    query_industry=f"SIC:{1000 + i}",
                    query_text=("A" * L) + str(i),
                    pos_id=f"P{i}",
                    pos_group_id=f"GP{i}",
                    pos_industry=f"SIC:{1000 + i}",
                    pos_text=("B" * (60 - L)) + str(i),
                    neg_ids=(f"N{i}",),
                    neg_group_ids=(f"GN{i}",),
                    neg_industries=(f"SIC:{5000 + i}",),
                    neg_texts=(("C" * (L // 2 + 5)) + str(i),),
                    pillar="def14a",
                    weight=1.0 + 0.1 * i,
                    has_teacher_margin=(i % 2 == 0),
                    teacher_pos_score=2.1,
                    teacher_neg_scores=(-0.8,),
                )
            )
        sb = CompanySuperBatchCollator(query_prefix="q:", doc_prefix="d:")(rows)
        cfg = GradCacheConfig(
            temperature=0.05,
            max_tokens_per_microbatch=100,
            max_seqs_per_microbatch=4,
            matryoshka_dims=(16, 32, 64),
            matryoshka_weights=(0.2, 0.4, 0.4),
            margin_mse_coeff=0.2,
        )

        torch.manual_seed(42)
        m_gc = _ToyEncoder(vocab=128, dim=64, dropout=0.12)
        m_ref = _ToyEncoder(vocab=128, dim=64, dropout=0.12)
        m_ref.load_state_dict(m_gc.state_dict())
        m_gc.train()
        m_ref.train()

        torch.manual_seed(314)
        res = run_grad_cache_step_sorted(
            model=m_gc,
            super_batch=sb,
            tokenizer=tok,
            max_length=64,
            config=cfg,
            observed_peers=None,
            pooling="mean",
            device=torch.device("cpu"),
        )
        self.assertTrue(res.finite)

        # Replay exact uncached forward in the same sorted micro-batch order & RNG seed
        torch.manual_seed(314)
        q_ord, q_bs = _pack_length_sorted_microbatches(sb["q_texts"], tok, max_length=64, max_tokens_per_mb=100, max_seqs_per_mb=4)
        c_ord, c_bs = _pack_length_sorted_microbatches(sb["c_texts"], tok, max_length=64, max_tokens_per_mb=100, max_seqs_per_mb=4)
        qa = [pool_hidden_states(m_ref(i, m).last_hidden_state, m, "mean") for i, m in q_bs]
        cb = [pool_hidden_states(m_ref(i, m).last_hidden_state, m, "mean") for i, m in c_bs]
        inv_q = [0] * len(q_ord)
        for p, o in enumerate(q_ord):
            inv_q[o] = p
        inv_c = [0] * len(c_ord)
        for p, o in enumerate(c_ord):
            inv_c[o] = p
        ea = torch.cat(qa, dim=0).index_select(0, torch.tensor(inv_q))
        eb = torch.cat(cb, dim=0).index_select(0, torch.tensor(inv_c))
        loss_ref, _ = company_masked_mrl_loss(ea, eb, groups=sb["groups"], candidates=sb["candidates"], config=cfg)
        loss_ref.backward()

        self.assertAlmostEqual(res.loss_value, float(loss_ref.item()), places=5)
        for (n1, p1), (n2, p2) in zip(m_gc.named_parameters(), m_ref.named_parameters()):
            max_diff = float((p1.grad - p2.grad).abs().max().item())
            self.assertLess(max_diff, 1e-5, f"Sorted GradCache grad mismatch on {n1}: max_diff={max_diff}")


if __name__ == "__main__":
    unittest.main()
