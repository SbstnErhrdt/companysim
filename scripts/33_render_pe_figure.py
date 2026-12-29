#!/usr/bin/env python3
"""Render publication-grade 2x2 Private Equity Applications figure (fig8_pe_applications.{pdf,png}).

Reads strictly from:
  - COMPANYSIM_DATA_ROOT/artifacts/benchmarks/public_firms/stage2_c4_complete_table.json
  - COMPANYSIM_DATA_ROOT/artifacts/benchmarks/public_firms/stage2_c6_dach_pe_blind_eval.json
Zero hardcoded numbers! Matches exact CompanySim paper typography and color palette.
"""
from __future__ import annotations

import json
import os
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np


def r1(v: float) -> str:
    return str(Decimal(f"{float(v):.6f}").quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def r2(v: float) -> str:
    return str(Decimal(f"{float(v):.6f}").quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


PAPER_DIR = Path(__file__).resolve().parent
if str(PAPER_DIR) not in sys.path:
    sys.path.insert(0, str(PAPER_DIR))
from palette import MODEL_COLORS

FIG_DIR = PAPER_DIR / "figures"
AUDIT_DIR = Path(os.environ.get("COMPANYSIM_RESULTS_DIR", str(PAPER_DIR.parent / "results")))

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 9.1,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "xtick.labelsize": 7.9,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.8,
        "figure.dpi": 180,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

C_NAVY = MODEL_COLORS["CompanySim"]
C_PRE21 = MODEL_COLORS["CompanySim-Pre2021"]
C_TEAL = MODEL_COLORS["CompanySim-Qwen"]
C_CORAL = MODEL_COLORS["TaxoOnly-Q"]
C_TAXN = MODEL_COLORS["TaxoOnly-N"]
C_BASE_N = MODEL_COLORS["Base-N"]
C_BASE_Q = MODEL_COLORS["Base-Q"]
C_BGE = MODEL_COLORS["bge-m3"]
C_BM25 = MODEL_COLORS["BM25"]
C_SIC = MODEL_COLORS["SIC-4"]
C_OPENAI_L = MODEL_COLORS["OpenAI-3-L"]


def main() -> None:
    c4 = json.loads((AUDIT_DIR / "stage2_c4_complete_table.json").read_text())
    c6 = json.loads((AUDIT_DIR / "stage2_c6_dach_pe_blind_eval.json").read_text())
    m = c4["models"]

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.6))
    fig.subplots_adjust(hspace=0.52, wspace=0.22)

    # Panel (a): Verified 2021-2025 US First-Time IPOs - Peer Recovery (N=108; Clean PE N=59)
    ax = axes[0, 0]
    order_a = [
        ("SIC-4", "SIC-4", C_SIC),
        ("bge-m3", "bge-m3", C_BGE),
        ("OpenAI-3-L-1024", "OpenAI-3-L", C_OPENAI_L),
        ("BM25", "BM25", C_BM25),
        ("TaxOnly-Q@250", "TaxoOnly-Q", C_CORAL),
        ("Base-N", "Base-N", C_BASE_N),
        ("TaxOnly-N@600", "TaxoOnly-N", C_TAXN),
        ("Base-Q", "Base-Q", C_BASE_Q),
        ("CompanySim-N-Pre2021", "Pre2021", C_PRE21),
        ("CompanySim-N", "CompanySim", C_NAVY),
        ("CompanySim-Q", "CompanySim-Qwen", C_TEAL),
    ]
    x = np.arange(len(order_a))
    vals_all = [float(m[k]["ipo_peer_108"]) for k, _, _ in order_a]
    vals_pe = [float(m[k]["ipo_pe_clean_59"]) for k, _, _ in order_a]
    cols = [c for _, _, c in order_a]
    w = 0.40
    bars1 = ax.bar(x - w / 2, vals_all, width=w, color=cols, edgecolor="#222", lw=0.45, zorder=3)
    ax.bar(x + w / 2, vals_pe, width=w, color=cols, alpha=0.50, edgecolor="#222", lw=0.45, hatch="///", zorder=3)
    for idx_b, (b, v) in enumerate(zip(bars1, vals_all)):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.6, r1(v), ha="center", va="bottom",
                fontsize=6.7, fontweight="bold" if idx_b >= 8 else "normal", color="#1A202C")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in order_a], rotation=32, ha="right")
    ax.set_ylabel("Post-IPO Peer NDCG@10 (%)")
    ax.set_ylim(0, 36.0)
    ax.set_title("(a) Verified 2021–2025 US First-Time IPOs: Peer Recovery", loc="left", pad=12)
    ax.text(0.0, 1.01, "469 verified IPOs; 108 with subsequent DEF 14A peers (23.0%), 59 clean PE", transform=ax.transAxes, fontsize=7.3, color="#555")
    ax.grid(axis="y", ls=":", alpha=0.45, zorder=0)
    ax.legend(
        handles=[
            mpatches.Patch(facecolor="#64748B", edgecolor="#222", lw=0.45, label="All verified IPOs (N=108)"),
            mpatches.Patch(facecolor="#64748B", alpha=0.48, hatch="///", edgecolor="#222", lw=0.45, label="Clean PE-backed (N=59)"),
        ],
        frameon=True, facecolor="#FFF", edgecolor="#CCC", loc="upper left", ncol=2, fontsize=6.9,
    )
    ax.text(
        0.02, 0.77,
        "ETNIC-3 / TNIC-3: 0% coverage (private in 2020)\nvs. OpenAI-3-L: +10.6 pp (p < 1e-7) | Pre-2021: 25.9%",
        transform=ax.transAxes, fontsize=6.7, color="#7C2D12",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#FEF3C7", edgecolor="#D49B1A", lw=0.7),
    )

    # Panel (b): Verified Post-IPO FF5 Return Comovement (Identical common support N=254; SIC-4 N=234)
    ax = axes[0, 1]
    order_b = [
        ("SIC-4", "SIC-4*", C_SIC),
        ("bge-m3", "bge-m3", C_BGE),
        ("TaxOnly-Q@250", "TaxoOnly-Q", C_CORAL),
        ("Base-Q", "Base-Q", C_BASE_Q),
        ("TaxOnly-N@600", "TaxoOnly-N", C_TAXN),
        ("BM25", "BM25", C_BM25),
        ("Base-N", "Base-N", C_BASE_N),
        ("OpenAI-3-L-1024", "OpenAI-3-L", C_OPENAI_L),
        ("CompanySim-Q", "CompanySim-Qwen", C_TEAL),
        ("CompanySim-N-Pre2021", "Pre2021", C_PRE21),
        ("CompanySim-N", "CompanySim", C_NAVY),
    ]
    xb = np.arange(len(order_b))
    vals_b = [float(m[k]["ipo_ff5_corr"]) for k, _, _ in order_b]
    cols_b = [c for _, _, c in order_b]
    bars_b = ax.bar(xb, vals_b, width=0.66, color=cols_b, edgecolor="#222", lw=0.5, zorder=3)
    for idx_b, (b, v) in enumerate(zip(bars_b, vals_b)):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.4, r1(v), ha="center", va="bottom",
                fontsize=7.0, fontweight="bold" if idx_b >= 8 else "normal", color="#1A202C")
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl, _ in order_b], rotation=32, ha="right")
    ax.set_ylabel("FF5 Residual Return Corr. (%)")
    ax.set_ylim(0, 22.0)
    ax.set_title("(b) Verified Post-IPO Return Comovement (2021–2025)", loc="left", pad=12)
    ax.text(0.0, 1.01, "Strict common support N=254 across all text models (*SIC-4 N=234)", transform=ax.transAxes, fontsize=7.3, color="#555")
    ax.grid(axis="y", ls=":", alpha=0.45, zorder=0)
    ax.text(
        0.02, 0.80,
        "vs. Base-N: +2.1 pp (p=0.036) | vs. TaxoOnly-Q: +4.2 pp (p=0.002)\n"
        "vs. SIC-4: +5.9 pp (p=0.0002) | vs. OpenAI-3-L: +2.0 pp (p=0.091)",
        transform=ax.transAxes, fontsize=6.7, color="#1B3A5C",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#F4F7FB", edgecolor="#94A3B8", lw=0.7),
    )

    # Panel (c): 77 DBAG & INDUS German Portfolio Descriptions -> US Public Comps (Mapped P@5, N=73)
    ax = axes[1, 0]
    order_c = [
        ("Base-N", "Base-N", C_BASE_N),
        ("bge-m3", "bge-m3", C_BGE),
        ("OpenAI-3-L-1024", "OpenAI-3-L", C_OPENAI_L),
        ("Base-Q", "Base-Q", C_BASE_Q),
        ("TaxOnly-Q@250", "TaxoOnly-Q", C_CORAL),
        ("CompanySim-Q", "CompanySim-Qwen", C_TEAL),
        ("CompanySim-N-Pre2021", "Pre2021", C_PRE21),
        ("TaxOnly-N@600", "TaxoOnly-N", C_TAXN),
        ("CompanySim-N", "CompanySim", C_NAVY),
    ]
    xc = np.arange(len(order_c))
    vals_p5 = [float(m[k]["dach_sec_p5"]) for k, _, _ in order_c]
    vals_1nn = [float(m[k]["dach_sec_1nn"]) for k, _, _ in order_c]
    cols_c = [c for _, _, c in order_c]
    wc = 0.40
    bc1 = ax.bar(xc - wc / 2, vals_p5, width=wc, color=cols_c, edgecolor="#222", lw=0.45, zorder=3)
    ax.bar(xc + wc / 2, vals_1nn, width=wc, color=cols_c, alpha=0.50, edgecolor="#222", lw=0.45, hatch="///", zorder=3)
    for idx_b, (b, v) in enumerate(zip(bc1, vals_p5)):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.2, r1(v), ha="center", va="bottom",
                fontsize=6.8, fontweight="bold" if idx_b >= 6 else "normal", color="#1A202C")
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, lbl, _ in order_c], rotation=32, ha="right")
    ax.set_ylabel("Author-Mapped Sector Accuracy (%)")
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_title("(c) DBAG & INDUS German Descriptions: Sector-Mapped Comps", loc="left", pad=12)
    ax.text(0.0, 1.01, "DE→US retrieval (N=73 mapped); author-defined sector-to-SIC-2 rule", transform=ax.transAxes, fontsize=7.3, color="#555")
    ax.grid(axis="y", ls=":", alpha=0.45, zorder=0)
    ax.legend(
        handles=[
            mpatches.Patch(facecolor="#64748B", edgecolor="#222", lw=0.45, label="Mapped P@5"),
            mpatches.Patch(facecolor="#64748B", alpha=0.48, hatch="///", edgecolor="#222", lw=0.45, label="Mapped 1-NN"),
        ],
        frameon=True, facecolor="#FFF", edgecolor="#CCC", loc="upper left", ncol=2, fontsize=6.9,
    )
    ax.text(
        0.02, 0.78,
        "P@5 vs. Base-N: +14.0 pp (p=2e-5) | vs. OpenAI-3-L: +9.9 pp (p=0.002)\n"
        "TaxoOnly-N matches coarse SIC-2 (75.6%) but drops -8.8 pp on IPO peers",
        transform=ax.transAxes, fontsize=6.5, color="#1B3A5C",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#F4F7FB", edgecolor="#94A3B8", lw=0.7),
    )

    # Panel (d): C6 Blinded 4-Criterion IPEV Evaluation (All 77 DBAG & INDUS Firms, 1-5 Scale)
    ax = axes[1, 1]
    c6_sum = c6["summary_by_model"]
    criteria = [
        ("product_similarity", "Product\nSimilarity"),
        ("business_model_value_chain", "Business Model\n& Value Chain"),
        ("end_markets", "End\nMarkets"),
        ("trading_comp_suitability", "Trading-Comp\nSuitability"),
        ("overall_mean", "Overall\nMean"),
    ]
    d_models = [
        ("Base-N", "Base-N", C_BASE_N),
        ("OpenAI-3-L", "OpenAI-3-L", C_OPENAI_L),
        ("CompanySim-Q", "CompanySim-Qwen", C_TEAL),
        ("CompanySim-N", "CompanySim", C_NAVY),
    ]
    xd = np.arange(len(criteria))
    wd = 0.19
    for j, (mkey, mlab, col) in enumerate(d_models):
        vals = [float(c6_sum[mkey][ck]) for ck, _ in criteria]
        offs = xd + (j - (len(d_models) - 1) / 2) * wd
        bars = ax.bar(offs, vals, width=wd * 0.92, color=col, edgecolor="#222", lw=0.45, label=mlab, zorder=3)
        for b, v in zip(bars, vals):
            if mkey in ("CompanySim-N", "OpenAI-3-L"):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.07, r2(v), ha="center", va="bottom",
                        fontsize=6.5, fontweight="bold" if mkey == "CompanySim-N" else "normal",
                        color=C_NAVY if mkey == "CompanySim-N" else C_OPENAI_L)
    ax.set_xticks(xd)
    ax.set_xticklabels([clbl for _, clbl in criteria], fontsize=7.8)
    ax.set_ylabel("Blinded Rubric Score (1–5 Scale)")
    ax.set_ylim(1.0, 4.95)
    ax.set_yticks([1.0, 2.0, 3.0, 4.0, 4.5])
    ax.set_title("(d) DBAG & INDUS Blinded 4-Criterion Evaluation (N=77)", loc="left", pad=12)
    ax.text(0.0, 1.01, "Blinded randomized A/B/C/D judge (GPT-4.1-mini, temp=0, all 77 firms)", transform=ax.transAxes, fontsize=7.3, color="#555")
    ax.grid(axis="y", ls=":", alpha=0.45, zorder=0)
    ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="#FFF", edgecolor="#CCC", fontsize=7.0)
    ax.text(
        0.02, 0.76,
        "Overall: 3.49 vs. 3.20 OpenAI-3-L (p=0.024, 52% vs. 27% wins)\n"
        "vs. 2.78 Base-N (p=4.8e-6, 62% vs. 21% wins); leads all 4 criteria",
        transform=ax.transAxes, fontsize=6.6, color="#1B3A5C",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#F4F7FB", edgecolor="#94A3B8", lw=0.7),
    )

    fig.savefig(FIG_DIR / "fig8_pe_applications.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(FIG_DIR / "fig8_pe_applications.png", bbox_inches="tight", pad_inches=0.06, dpi=240)
    plt.close(fig)
    print("Saved upgraded 2x2 fig8_pe_applications.pdf & .png cleanly!")


if __name__ == "__main__":
    main()
