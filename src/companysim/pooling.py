"""FP32 sequence pooling and backbone presets for CompanySim-8B."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F

PoolingType = Literal["last_token", "mean", "cls"]


@dataclass(frozen=True)
class BackbonePreset:
    name: str
    hf_id: str
    pooling: PoolingType
    padding_side: Literal["left", "right"]
    query_prefix: str
    doc_prefix: str
    default_dim: int
    revision: str | None = None
    lora_targets: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")


BACKBONE_PRESETS: dict[str, BackbonePreset] = {
    "qwen3-8b": BackbonePreset(
        name="qwen3-8b",
        hf_id="Qwen/Qwen3-Embedding-8B",
        pooling="last_token",
        padding_side="left",
        query_prefix=(
            "Instruct: Given a company business description, retrieve direct competitors "
            "and comparable peer companies.\nQuery: "
        ),
        doc_prefix="",
        default_dim=4096,
        lora_targets=("q_proj", "k_proj", "v_proj", "o_proj"),
    ),
    "qwen3-4b": BackbonePreset(
        name="qwen3-4b",
        hf_id="Qwen/Qwen3-Embedding-4B",
        pooling="last_token",
        padding_side="left",
        query_prefix=(
            "Instruct: Given a company business description, retrieve direct competitors "
            "and comparable peer companies.\nQuery: "
        ),
        doc_prefix="",
        default_dim=2560,
        lora_targets=("q_proj", "k_proj", "v_proj", "o_proj"),
    ),
    "nemotron-3-8b": BackbonePreset(
        name="nemotron-3-8b",
        hf_id="nvidia/Nemotron-3-Embed-8B-BF16",
        revision="13f9e0c9178f17da61b3f311a40b7c5b4d47860f",
        pooling="mean",
        padding_side="right",
        query_prefix="query: ",
        doc_prefix="passage: ",
        default_dim=4096,
        lora_targets=("q_proj", "k_proj", "v_proj", "o_proj"),
    ),
    "bge-m3": BackbonePreset(
        name="bge-m3",
        hf_id="BAAI/bge-m3",
        pooling="cls",
        padding_side="right",
        query_prefix="",
        doc_prefix="",
        default_dim=1024,
        lora_targets=("query", "key", "value", "dense"),
    ),
}


def pool_hidden_states(
    last_hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
    pooling: PoolingType,
    *,
    normalize: bool = True,
) -> torch.Tensor:
    """Pool token states in FP32 to avoid BF16 precision drift before L2 normalization."""
    hidden = last_hidden_state.to(torch.float32)
    mask = attention_mask.to(device=hidden.device)

    if pooling == "mean":
        m = mask.unsqueeze(-1).to(torch.float32)
        pooled = (hidden * m).sum(dim=1) / m.sum(dim=1).clamp_min(1e-6)
    elif pooling == "cls":
        pooled = hidden[:, 0]
    elif pooling == "last_token":
        # Works identically for left-padded and right-padded sequences
        left_padded = bool((mask[:, -1].sum() == mask.shape[0]).item())
        if left_padded:
            pooled = hidden[:, -1]
        else:
            seq_lens = mask.sum(dim=1).clamp_min(1) - 1
            pooled = hidden[torch.arange(hidden.shape[0], device=hidden.device), seq_lens]
    else:
        raise ValueError(f"Unsupported pooling={pooling!r}")

    if normalize:
        pooled = F.normalize(pooled, p=2, dim=-1, eps=1e-6)
    return pooled
