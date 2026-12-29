"""Company-Aware 3-Pass GradCache with Corporate-Group/Industry Collision Masking,
Matryoshka (MRL) Nested Supervision, and Optional Cross-Encoder MarginMSE Distillation.

Ported and extended from PatentSim's verified 3-pass GradCache (Gao et al., 2021):
  1. Pass 1 (no_grad): encode unique query and candidate micro-chunks while capturing
     per-chunk CPU+CUDA RNG states so dropout masks match identically in Pass 3.
  2. Pass 2 (leaf autograd in FP32): compute the full super-batch cosine matrix [Q, C]
     with strict company-aware false-negative collision masking:
       - self_id (same company)
       - own_group_doc (duplicate within own query group)
       - same_corporate_group (same GLEIF Level-2 corporate group / parent-subsidiary!)
       - same_text (duplicate normalized text hash)
       - observed_positive (known DEF 14A board peer or multi-view equivalent in training graph)
       - same_fine_industry (same NAICS-6 or SIC-4 cross-query false-negative guard)
       - duplicate_candidate (deduplicate popular companies across super-batch columns)
     Compute weighted InfoNCE across Matryoshka dimensions (e.g. [512, 1024, 4096]),
     plus optional MarginMSE distillation from Qwen3-Reranker-4B teacher margins.
  3. Pass 3 (enable_grad): replay each micro-chunk with its saved RNG state and
     backpropagate `(emb * cached_grad).sum()` into model/LoRA parameters.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import hashlib
import re
from typing import Any

import torch
import torch.nn.functional as F

from companysim.pooling import PoolingType, pool_hidden_states

_WS_RE = re.compile(r"\s+")

MASK_REASONS: tuple[str, ...] = (
    "self_id",
    "own_group_doc",
    "same_corporate_group",
    "same_text",
    "observed_positive",
    "same_fine_industry",
    "duplicate_candidate",
)


def normalized_text_hash(text: str) -> str:
    clean = _WS_RE.sub(" ", str(text or "").strip().lower())
    if not clean:
        return ""
    return hashlib.sha1(clean.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class GradCacheConfig:
    temperature: float = 0.04
    super_batch_chunks: int = 8
    query_micro_batch_size: int = 16
    candidate_micro_batch_size: int = 16
    max_tokens_per_microbatch: int = 8192
    max_seqs_per_microbatch: int = 64
    mask_same_corporate_group: bool = True
    mask_same_text: bool = True
    mask_observed_positives: bool = True
    mask_same_fine_industry: bool = True
    mask_duplicate_candidates: bool = True
    matryoshka_dims: tuple[int, ...] = (512, 1024, 4096)
    matryoshka_weights: tuple[float, ...] = (0.2, 0.4, 0.4)
    margin_mse_coeff: float = 0.0
    margin_mse_teacher_scale: float = 0.15


@dataclass(frozen=True)
class QueryGroupMeta:
    query_id: str
    query_group_id: str
    query_industry: str
    query_text_hash: str
    pos_col: int
    own_col_start: int
    own_col_end: int
    weight: float
    pillar: str
    has_teacher_margin: bool = False
    teacher_pos_score: float = 0.0
    teacher_neg_scores: tuple[float, ...] = ()


@dataclass(frozen=True)
class CandidateMeta:
    owner_group: int
    company_id: str
    group_id: str
    industry: str
    text_hash: str


class ObservedPeerIndex:
    """Symmetric adjacency index of known positive company peers in the training split.

    Masks cross-query in-batch candidates that are known positives (DEF 14A board peers,
    multi-view equivalents, or corporate-group siblings of known peers) for another query
    in the same GradCache super-batch.
    """

    def __init__(self, adjacency: dict[str, set[str]], positive_edges: int) -> None:
        self._adj = adjacency
        self.positive_edges = int(positive_edges)

    @classmethod
    def from_pairs(cls, pairs: Iterable[tuple[str, str, str, str]]) -> ObservedPeerIndex:
        """Build from iterable of (a_company_id, a_group_id, b_company_id, b_group_id)."""
        adj: dict[str, set[str]] = {}
        n = 0
        for a_id, a_grp, b_id, b_grp in pairs:
            n += 1
            a_toks = {t for t in (f"c:{a_id}" if a_id else "", f"g:{a_grp}" if a_grp else "") if t}
            b_toks = {t for t in (f"c:{b_id}" if b_id else "", f"g:{b_grp}" if b_grp else "") if t}
            for k in a_toks:
                adj.setdefault(k, set()).update(b_toks)
            for k in b_toks:
                adj.setdefault(k, set()).update(a_toks)
        return cls(adj, n)

    def matches(self, query: QueryGroupMeta, cand: CandidateMeta) -> bool:
        if not self._adj:
            return False
        cand_toks = {t for t in (f"c:{cand.company_id}" if cand.company_id else "", f"g:{cand.group_id}" if cand.group_id else "") if t}
        if not cand_toks:
            return False
        for k in (f"c:{query.query_id}" if query.query_id else "", f"g:{query.query_group_id}" if query.query_group_id else ""):
            if not k:
                continue
            targets = self._adj.get(k)
            if targets and (targets & cand_toks):
                return True
        return False


def build_company_collision_mask(
    groups: Sequence[QueryGroupMeta],
    candidates: Sequence[CandidateMeta],
    *,
    config: GradCacheConfig,
    observed_peers: ObservedPeerIndex | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Build boolean [Q, C] mask (True = allowed in InfoNCE softmax denominator).

    Hard invariants:
      - Own positive `pos_col` is ALWAYS allowed.
      - Own explicit hard negatives (`cand.owner_group == i`) are ALWAYS allowed.
      - Cross-query false-negative collisions are strictly masked out.
    """
    q_count = len(groups)
    c_count = len(candidates)
    allowed = torch.ones((q_count, c_count), dtype=torch.bool)
    reason_counts = {r: 0 for r in MASK_REASONS}
    total_cross = 0
    masked_cross = 0

    for i, grp in enumerate(groups):
        pos_cand = candidates[grp.pos_col]
        own_ids = {
            candidates[j].company_id
            for j in range(grp.own_col_start, grp.own_col_end)
            if candidates[j].company_id
        }
        blocked_groups = {g for g in (grp.query_group_id, pos_cand.group_id) if g}
        blocked_hashes = {h for h in (grp.query_text_hash, pos_cand.text_hash) if h}
        blocked_inds = {ind for ind in (grp.query_industry, pos_cand.industry) if ind}
        seen_cross_ids: set[str] = set()

        for j, cand in enumerate(candidates):
            if cand.owner_group == i:
                continue
            total_cross += 1
            reason: str | None = None
            if cand.company_id and cand.company_id == grp.query_id:
                reason = "self_id"
            elif cand.company_id and cand.company_id in own_ids:
                reason = "own_group_doc"
            elif config.mask_same_corporate_group and cand.group_id and cand.group_id in blocked_groups:
                reason = "same_corporate_group"
            elif config.mask_same_text and cand.text_hash and cand.text_hash in blocked_hashes:
                reason = "same_text"
            elif config.mask_observed_positives and observed_peers is not None and observed_peers.matches(grp, cand):
                reason = "observed_positive"
            elif config.mask_same_fine_industry and cand.industry and cand.industry in blocked_inds:
                reason = "same_fine_industry"
            elif config.mask_duplicate_candidates and cand.company_id and cand.company_id in seen_cross_ids:
                reason = "duplicate_candidate"

            if reason is not None:
                allowed[i, j] = False
                reason_counts[reason] += 1
                masked_cross += 1
            elif cand.company_id:
                seen_cross_ids.add(cand.company_id)

        allowed[i, grp.pos_col] = True

    eff_negs = (allowed.sum(dim=1).float() - 1.0).mean().item() if q_count else 0.0
    stats = {
        "queries": q_count,
        "candidates": c_count,
        "total_cross_pairs": total_cross,
        "masked_cross_pairs": masked_cross,
        "masked_by_reason": reason_counts,
        "mean_effective_negatives": round(float(eff_negs), 2),
    }
    return allowed, stats


def _single_dim_infonce(
    emb_a: torch.Tensor,
    emb_b: torch.Tensor,
    *,
    allowed_mask: torch.Tensor,
    pos_cols: torch.Tensor,
    query_weights: torch.Tensor,
    temperature: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    sims = emb_a @ emb_b.T
    logits = sims / float(temperature)
    masked_logits = logits.masked_fill(~allowed_mask, float("-inf"))
    per_q = F.cross_entropy(masked_logits, pos_cols, reduction="none")
    loss = (per_q * query_weights).sum() / query_weights.sum().clamp_min(1e-6)

    with torch.no_grad():
        row_idx = torch.arange(emb_a.shape[0], device=emb_a.device)
        pos_sims = sims[row_idx, pos_cols]
        neg_mask = allowed_mask.clone()
        neg_mask[row_idx, pos_cols] = False
        has_neg = neg_mask.any(dim=1)
        hardest_neg = torch.where(has_neg, sims.masked_fill(~neg_mask, float("-inf")).max(dim=1).values, torch.zeros_like(pos_sims))
        top1 = (masked_logits.argmax(dim=1) == pos_cols).float().mean().item() if emb_a.shape[0] else 0.0
        diag = {
            "pos_sim_mean": round(float(pos_sims.mean().item()), 4) if emb_a.shape[0] else 0.0,
            "hardest_neg_sim_mean": round(float(hardest_neg[has_neg].mean().item()), 4) if has_neg.any() else 0.0,
            "inbatch_top1_acc": round(float(top1), 4),
        }
    return loss, diag


def _margin_mse_loss(
    emb_a: torch.Tensor,
    emb_b: torch.Tensor,
    groups: Sequence[QueryGroupMeta],
    teacher_scale: float,
) -> torch.Tensor:
    """Compute MarginMSE loss on query groups that carry cross-encoder teacher margins."""
    losses: list[torch.Tensor] = []
    for i, grp in enumerate(groups):
        if not grp.has_teacher_margin or not grp.teacher_neg_scores:
            continue
        q = emb_a[i]
        s_pos = (q * emb_b[grp.pos_col]).sum()
        neg_cols = [c for c in range(grp.own_col_start, grp.own_col_end) if c != grp.pos_col]
        for col, t_neg in zip(neg_cols, grp.teacher_neg_scores):
            s_neg = (q * emb_b[col]).sum()
            pred_margin = s_pos - s_neg
            target_margin = torch.tensor(
                max(-1.0, min(1.0, float(teacher_scale) * (grp.teacher_pos_score - t_neg))),
                dtype=torch.float32,
                device=emb_a.device,
            )
            losses.append(F.mse_loss(pred_margin, target_margin))
    if not losses:
        return torch.tensor(0.0, device=emb_a.device, dtype=torch.float32)
    return torch.stack(losses).mean()


def company_masked_mrl_loss(
    emb_a: torch.Tensor,
    emb_b: torch.Tensor,
    *,
    groups: Sequence[QueryGroupMeta],
    candidates: Sequence[CandidateMeta],
    config: GradCacheConfig,
    observed_peers: ObservedPeerIndex | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute Matryoshka masked in-batch InfoNCE + optional MarginMSE loss in FP32."""
    if not groups:
        return torch.tensor(0.0, device=emb_a.device, dtype=torch.float32), {"queries": 0}

    a_fp32 = emb_a.float()
    b_fp32 = emb_b.float()
    allowed_cpu, mask_stats = build_company_collision_mask(
        groups, candidates, config=config, observed_peers=observed_peers
    )
    allowed_mask = allowed_cpu.to(device=a_fp32.device)
    pos_cols = torch.tensor([g.pos_col for g in groups], dtype=torch.long, device=a_fp32.device)
    query_weights = torch.tensor([g.weight for g in groups], dtype=torch.float32, device=a_fp32.device)

    full_dim = int(a_fp32.shape[-1])
    dims = tuple(d for d in config.matryoshka_dims if d <= full_dim) if config.matryoshka_dims else (full_dim,)
    weights = config.matryoshka_weights[: len(dims)] if config.matryoshka_dims else (1.0,)
    w_sum = sum(weights)

    mrl_losses: list[torch.Tensor] = []
    full_diag: dict[str, float] = {}
    for dim, w in zip(dims, weights):
        a_sl = F.normalize(a_fp32[:, :dim], p=2, dim=-1, eps=1e-6)
        b_sl = F.normalize(b_fp32[:, :dim], p=2, dim=-1, eps=1e-6)
        d_loss, d_diag = _single_dim_infonce(
            a_sl,
            b_sl,
            allowed_mask=allowed_mask,
            pos_cols=pos_cols,
            query_weights=query_weights,
            temperature=config.temperature,
        )
        mrl_losses.append(d_loss * (w / w_sum))
        if dim == max(dims):
            full_diag = d_diag

    total = torch.stack(mrl_losses).sum()
    margin_val = 0.0
    if config.margin_mse_coeff > 0.0:
        a_full = F.normalize(a_fp32, p=2, dim=-1, eps=1e-6)
        b_full = F.normalize(b_fp32, p=2, dim=-1, eps=1e-6)
        mmse = _margin_mse_loss(a_full, b_full, groups, config.margin_mse_teacher_scale)
        total = total + config.margin_mse_coeff * mmse
        margin_val = float(mmse.detach().item())

    return total, {**mask_stats, **full_diag, "margin_mse": round(margin_val, 5)}


class RandContext:
    """Capture and replay CPU + CUDA RNG states so Pass 1 and Pass 3 dropout match bit-for-bit."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.cpu_state = torch.get_rng_state()
        self.cuda_state = (
            torch.cuda.get_rng_state(device)
            if device.type == "cuda" and torch.cuda.is_available()
            else None
        )

    @contextmanager
    def fork(self):
        devices = [self.device] if self.cuda_state is not None else []
        with torch.random.fork_rng(devices=devices, enabled=True):
            torch.set_rng_state(self.cpu_state)
            if self.cuda_state is not None:
                torch.cuda.set_rng_state(self.cuda_state, self.device)
            yield


@dataclass
class GradCacheStepResult:
    finite: bool
    loss_value: float
    stats: dict[str, Any]


def _encode_chunk(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    pooling: PoolingType,
    device: torch.device,
) -> torch.Tensor:
    ids = input_ids.to(device, non_blocking=True)
    mask = attention_mask.to(device, non_blocking=True)
    out = model(input_ids=ids, attention_mask=mask, use_cache=False)
    return pool_hidden_states(out.last_hidden_state, mask, pooling, normalize=True)


def run_grad_cache_step(
    *,
    model: torch.nn.Module,
    super_batch_chunks: Sequence[dict[str, Any]],
    config: GradCacheConfig,
    observed_peers: ObservedPeerIndex | None,
    pooling: PoolingType,
    device: torch.device,
    backward_fn: Callable[[torch.Tensor], None] | None = None,
) -> GradCacheStepResult:
    """Execute one mathematically exact 3-pass GradCache super-batch step.

    Each element in `super_batch_chunks` is a collated dict produced by `CompanyCollator`
    containing tokenized `q_input_ids`, `q_attention_mask`, `c_input_ids`, `c_attention_mask`,
    and `groups` / `candidates` metadata lists (local offsets shifted automatically here).
    """
    if backward_fn is None:
        backward_fn = lambda t: t.backward()

    groups: list[QueryGroupMeta] = []
    candidates: list[CandidateMeta] = []
    q_subchunks: list[tuple[torch.Tensor, torch.Tensor, RandContext]] = []
    c_subchunks: list[tuple[torch.Tensor, torch.Tensor, RandContext]] = []
    cached_a: list[torch.Tensor] = []
    cached_b: list[torch.Tensor] = []

    q_mb = max(1, int(config.query_micro_batch_size))
    c_mb = max(1, int(config.candidate_micro_batch_size))

    # --- Pass 1: No-grad forward + save RNG state per micro-chunk ---
    with torch.no_grad():
        for chunk in super_batch_chunks:
            g_off = len(groups)
            c_off = len(candidates)
            for g in chunk["groups"]:
                groups.append(
                    QueryGroupMeta(
                        query_id=g.query_id,
                        query_group_id=g.query_group_id,
                        query_industry=g.query_industry,
                        query_text_hash=g.query_text_hash,
                        pos_col=c_off + g.pos_col,
                        own_col_start=c_off + g.own_col_start,
                        own_col_end=c_off + g.own_col_end,
                        weight=g.weight,
                        pillar=g.pillar,
                        has_teacher_margin=g.has_teacher_margin,
                        teacher_pos_score=g.teacher_pos_score,
                        teacher_neg_scores=g.teacher_neg_scores,
                    )
                )
            for c in chunk["candidates"]:
                candidates.append(
                    CandidateMeta(
                        owner_group=g_off + c.owner_group,
                        company_id=c.company_id,
                        group_id=c.group_id,
                        industry=c.industry,
                        text_hash=c.text_hash,
                    )
                )

            q_ids_cpu = chunk["q_input_ids"].detach().cpu()
            q_mask_cpu = chunk["q_attention_mask"].detach().cpu()
            for s in range(0, q_ids_cpu.shape[0], q_mb):
                sub_ids, sub_mask = q_ids_cpu[s : s + q_mb], q_mask_cpu[s : s + q_mb]
                rng = RandContext(device)
                emb = _encode_chunk(model, sub_ids, sub_mask, pooling=pooling, device=device)
                cached_a.append(emb.detach())
                q_subchunks.append((sub_ids, sub_mask, rng))

            c_ids_cpu = chunk["c_input_ids"].detach().cpu()
            c_mask_cpu = chunk["c_attention_mask"].detach().cpu()
            for s in range(0, c_ids_cpu.shape[0], c_mb):
                sub_ids, sub_mask = c_ids_cpu[s : s + c_mb], c_mask_cpu[s : s + c_mb]
                rng = RandContext(device)
                emb = _encode_chunk(model, sub_ids, sub_mask, pooling=pooling, device=device)
                cached_b.append(emb.detach())
                c_subchunks.append((sub_ids, sub_mask, rng))

    # --- Pass 2: Full super-batch masked Matryoshka loss on leaf embeddings ---
    emb_a_leaf = torch.cat(cached_a, dim=0).detach().requires_grad_(True)
    emb_b_leaf = torch.cat(cached_b, dim=0).detach().requires_grad_(True)
    loss, stats = company_masked_mrl_loss(
        emb_a_leaf,
        emb_b_leaf,
        groups=groups,
        candidates=candidates,
        config=config,
        observed_peers=observed_peers,
    )
    if not bool(torch.isfinite(loss).item()):
        return GradCacheStepResult(finite=False, loss_value=float("nan"), stats=stats)

    loss.backward()
    grad_a = emb_a_leaf.grad
    grad_b = emb_b_leaf.grad
    if grad_a is None or grad_b is None or not bool(torch.isfinite(grad_a).all().item()) or not bool(torch.isfinite(grad_b).all().item()):
        return GradCacheStepResult(finite=False, loss_value=float(loss.detach().item()), stats=stats)

    grad_a_det = grad_a.detach()
    grad_b_det = grad_b.detach()

    # --- Pass 3: Replay forwards with grad and backprop surrogate dot product ---
    off = 0
    for sub_ids, sub_mask, rng in q_subchunks:
        n = int(sub_ids.shape[0])
        with rng.fork():
            emb = _encode_chunk(model, sub_ids, sub_mask, pooling=pooling, device=device)
        backward_fn((emb * grad_a_det[off : off + n]).sum())
        off += n

    off = 0
    for sub_ids, sub_mask, rng in c_subchunks:
        n = int(sub_ids.shape[0])
        with rng.fork():
            emb = _encode_chunk(model, sub_ids, sub_mask, pooling=pooling, device=device)
        backward_fn((emb * grad_b_det[off : off + n]).sum())
        off += n

    return GradCacheStepResult(finite=True, loss_value=float(loss.detach().item()), stats=stats)


def _pack_length_sorted_microbatches(
    texts: Sequence[str],
    tokenizer: Any,
    *,
    max_length: int,
    max_tokens_per_mb: int,
    max_seqs_per_mb: int,
) -> tuple[list[int], list[tuple[torch.Tensor, torch.Tensor]]]:
    """Tokenize without premature padding, sort by token length, and pack into homogeneous token-budgeted micro-batches."""
    raw = tokenizer(list(texts), padding=False, truncation=True, max_length=max_length)
    id_lists: list[list[int]] = raw["input_ids"]
    order = sorted(range(len(id_lists)), key=lambda i: len(id_lists[i]))

    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    cur_seqs: list[list[int]] = []
    cur_max_len = 0

    def _flush() -> None:
        nonlocal cur_seqs, cur_max_len
        if not cur_seqs:
            return
        pad_out = tokenizer.pad({"input_ids": cur_seqs}, padding=True, return_tensors="pt")
        batches.append((pad_out["input_ids"], pad_out["attention_mask"]))
        cur_seqs = []
        cur_max_len = 0

    for idx in order:
        seq = id_lists[idx]
        slen = max(1, len(seq))
        next_max = max(cur_max_len, slen)
        if cur_seqs and (len(cur_seqs) >= max_seqs_per_mb or next_max * (len(cur_seqs) + 1) > max_tokens_per_mb):
            _flush()
            next_max = slen
        cur_seqs.append(seq)
        cur_max_len = next_max
    _flush()
    return order, batches


def run_grad_cache_step_sorted(
    *,
    model: torch.nn.Module,
    super_batch: Mapping[str, Any],
    tokenizer: Any,
    max_length: int,
    config: GradCacheConfig,
    observed_peers: ObservedPeerIndex | None,
    pooling: PoolingType,
    device: torch.device,
    backward_fn: Callable[[torch.Tensor], None] | None = None,
) -> GradCacheStepResult:
    """Exact 3-pass GradCache with within-superbatch length-sorted, token-budgeted micro-batching.

    Mathematically identical gradients to full-superbatch contrastive backprop, while eliminating
    ~70-80% padding waste on mixed-length multi-pillar corpora (3-5x wall-clock speedup).
    """
    if backward_fn is None:
        backward_fn = lambda t: t.backward()

    groups: list[QueryGroupMeta] = super_batch["groups"]
    candidates: list[CandidateMeta] = super_batch["candidates"]

    q_order, q_batches = _pack_length_sorted_microbatches(
        super_batch["q_texts"],
        tokenizer,
        max_length=max_length,
        max_tokens_per_mb=config.max_tokens_per_microbatch,
        max_seqs_per_mb=config.max_seqs_per_microbatch,
    )
    c_order, c_batches = _pack_length_sorted_microbatches(
        super_batch["c_texts"],
        tokenizer,
        max_length=max_length,
        max_tokens_per_mb=config.max_tokens_per_microbatch,
        max_seqs_per_mb=config.max_seqs_per_microbatch,
    )

    q_subchunks: list[tuple[torch.Tensor, torch.Tensor, RandContext]] = []
    c_subchunks: list[tuple[torch.Tensor, torch.Tensor, RandContext]] = []
    cached_a_sorted: list[torch.Tensor] = []
    cached_b_sorted: list[torch.Tensor] = []

    # --- Pass 1: No-grad forward on length-sorted micro-batches + save RNG states ---
    with torch.no_grad():
        for sub_ids, sub_mask in q_batches:
            rng = RandContext(device)
            emb = _encode_chunk(model, sub_ids, sub_mask, pooling=pooling, device=device)
            cached_a_sorted.append(emb.detach())
            q_subchunks.append((sub_ids, sub_mask, rng))

        for sub_ids, sub_mask in c_batches:
            rng = RandContext(device)
            emb = _encode_chunk(model, sub_ids, sub_mask, pooling=pooling, device=device)
            cached_b_sorted.append(emb.detach())
            c_subchunks.append((sub_ids, sub_mask, rng))

    # Scatter embeddings back into original super-batch order [0..Q-1], [0..C-1]
    cat_a_sorted = torch.cat(cached_a_sorted, dim=0)
    cat_b_sorted = torch.cat(cached_b_sorted, dim=0)

    inv_q = [0] * len(q_order)
    for pos, orig in enumerate(q_order):
        inv_q[orig] = pos
    inv_c = [0] * len(c_order)
    for pos, orig in enumerate(c_order):
        inv_c[orig] = pos

    inv_q_t = torch.tensor(inv_q, dtype=torch.long, device=device)
    inv_c_t = torch.tensor(inv_c, dtype=torch.long, device=device)
    q_order_t = torch.tensor(q_order, dtype=torch.long, device=device)
    c_order_t = torch.tensor(c_order, dtype=torch.long, device=device)

    emb_a_leaf = cat_a_sorted.index_select(0, inv_q_t).detach().requires_grad_(True)
    emb_b_leaf = cat_b_sorted.index_select(0, inv_c_t).detach().requires_grad_(True)

    # --- Pass 2: Full super-batch masked Matryoshka loss ---
    loss, stats = company_masked_mrl_loss(
        emb_a_leaf,
        emb_b_leaf,
        groups=groups,
        candidates=candidates,
        config=config,
        observed_peers=observed_peers,
    )
    if not bool(torch.isfinite(loss).item()):
        return GradCacheStepResult(finite=False, loss_value=float("nan"), stats=stats)

    loss.backward()
    grad_a = emb_a_leaf.grad
    grad_b = emb_b_leaf.grad
    if grad_a is None or grad_b is None or not bool(torch.isfinite(grad_a).all().item()) or not bool(torch.isfinite(grad_b).all().item()):
        return GradCacheStepResult(finite=False, loss_value=float(loss.detach().item()), stats=stats)

    # Permute cached gradients back into length-sorted order for Pass 3 replay
    grad_a_sorted = grad_a.detach().index_select(0, q_order_t)
    grad_b_sorted = grad_b.detach().index_select(0, c_order_t)

    # --- Pass 3: Replay length-sorted forwards with grad + saved RNG states ---
    off = 0
    for sub_ids, sub_mask, rng in q_subchunks:
        n = int(sub_ids.shape[0])
        with rng.fork():
            emb = _encode_chunk(model, sub_ids, sub_mask, pooling=pooling, device=device)
        backward_fn((emb * grad_a_sorted[off : off + n]).sum())
        off += n

    off = 0
    for sub_ids, sub_mask, rng in c_subchunks:
        n = int(sub_ids.shape[0])
        with rng.fork():
            emb = _encode_chunk(model, sub_ids, sub_mask, pooling=pooling, device=device)
        backward_fn((emb * grad_b_sorted[off : off + n]).sum())
        off += n

    stats["padded_tokens_step"] = int(
        sum(int(ids.numel()) for ids, _ in q_batches) + sum(int(ids.numel()) for ids, _ in c_batches)
    )
    return GradCacheStepResult(finite=True, loss_value=float(loss.detach().item()), stats=stats)


def config_to_dict(cfg: GradCacheConfig) -> dict[str, Any]:
    return asdict(cfg)
