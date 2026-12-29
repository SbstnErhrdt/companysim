"""Single source of truth for per-model colors across all CompanySim paper figures.

Every model uses one invariant hex color across every plot (fig2, fig3, fig4, fig5, fig8)
so readers can visually track any baseline or adapted model throughout the manuscript.
"""
from __future__ import annotations

MODEL_COLORS: dict[str, str] = {
    # Adapted CompanySim models (hero colors)
    "CompanySim": "#1B3A5C",             # Deep Navy (primary model, Nemotron-3-Embed-8B)
    "CompanySim-Pre2021": "#3876A8",     # Cerulean Navy (pre-2021 P1 peer-label replication)
    "CompanySim-Qwen": "#1F8A8C",        # Forest Teal (Apache-2.0 variant, Qwen3-Embedding-8B)
    "CompanySim-NoTaxo": "#2E7D6F",      # Deep Sage-Emerald (P1-P3 ablation without taxonomy)
    # Taxonomy-only ablations (coral/terracotta family)
    "TaxoOnly-Q": "#D95F02",             # Burnt Coral (Qwen3 taxonomy-only)
    "TaxoOnly-Q-RandNeg": "#F2994A",     # Warm Amber (Qwen3 taxonomy-only, random negatives)
    "TaxoOnly-N": "#B83B28",             # Deep Crimson-Terracotta (Nemotron taxonomy-only)
    # Unadapted 8B base models (cool slate-blue family, clearly distinct)
    "Base-N": "#4F6D8A",                 # Medium Steel Blue
    "Base-Q": "#9BB0C1",                 # Cool Silver-Slate
    # Hoberg-Phillips text-based networks (gold family)
    "ETNIC-3": "#D49B1A",                # Rich Gold
    "TNIC-3": "#E8C56B",                 # Warm Sand Gold
    # Classical & compact retrieval baselines (muted, each unique)
    "bge-m3": "#8C7284",                 # Muted Dusty Plum
    "BM25": "#A68A6D",                   # Warm Taupe
    "SIC-4+Size": "#7D868C",             # Medium Neutral Gray
    "SIC-4": "#CBD5DE",                  # Pale Mist Gray
    # Proprietary API baselines (plum/orchid family)
    "OpenAI-3-L": "#7B3F8C",             # Royal Plum (text-embedding-3-large)
    "OpenAI-3-S": "#B48AC0",             # Soft Orchid (text-embedding-3-small)
    # Legacy aliases for backwards compatibility with older audit scripts
    "CompanySim-N": "#1B3A5C",
    "CompanySim-N-Pre2021": "#3876A8",
    "CompanySim-Q": "#1F8A8C",
    "NoTax-N": "#2E7D6F",
    "TaxOnly-Q": "#D95F02",
    "TaxOnly-Q-RandNeg": "#F2994A",
    "TaxOnly-N": "#B83B28",
}
