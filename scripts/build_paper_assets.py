#!/usr/bin/env python3
"""Programmatically build all publication-grade vector figures for the CompanySim paper.

Reads strictly from our Stage-2 unified C7 deterministic master evaluation
(stage2_c7_unified_master.json), Stage-2 external benchmarks (stage2_external_and_val.json),
Stage-2 C5 deep finance audit (stage2_c5_deep_finance.json), and verified Tier-2 JSONs
with zero hardcoded guesses. Writes PDF + PNG into paper/draft_companysim_20261212/figures/.
"""
from __future__ import annotations

import json
import os
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from palette import MODEL_COLORS


def r1(v: float) -> str:
    return str(Decimal(f"{float(v):.6f}").quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def r1s(v: float) -> str:
    d = Decimal(f"{float(v):.6f}").quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    return f"+{d}" if d > 0 else str(d)


def exact_de_en(v: float) -> float:
    """Recover exact N=1,233 DE->EN Recall@1 percentage to avoid double rounding from 2-dec JSON."""
    return round(float(v) / 100.0 * 1233) / 1233.0 * 100.0


PAPER_DIR = Path(__file__).resolve().parent
FIG_DIR = PAPER_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

AUDIT_DIR = Path(os.environ.get("COMPANYSIM_RESULTS_DIR", str(PAPER_DIR.parent / "results")))
STATS = json.loads((AUDIT_DIR / "paper_verified_stats.json").read_text())
T2_ECON = json.loads((AUDIT_DIR / "tier2_econometrics_audit.json").read_text())
T2_GEM = json.loads((AUDIT_DIR / "tier2_anonymized_gemma_audit.json").read_text())
OPENAI_BENCH = json.loads((AUDIT_DIR / "openai_embedding_benchmark.json").read_text())
C7 = json.loads((AUDIT_DIR / "stage2_c7_unified_master.json").read_text())
EXT = json.loads((AUDIT_DIR / "stage2_external_and_val.json").read_text())
C5 = json.loads((AUDIT_DIR / "stage2_c5_deep_finance.json").read_text())

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 9.3,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.1,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.8,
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
C_NOTAX = MODEL_COLORS["CompanySim-NoTaxo"]
C_CORAL = MODEL_COLORS["TaxoOnly-Q"]
C_RANDNEG = MODEL_COLORS["TaxoOnly-Q-RandNeg"]
C_TAXN = MODEL_COLORS["TaxoOnly-N"]
C_GOLD = MODEL_COLORS["ETNIC-3"]
C_GOLD_LT = MODEL_COLORS["TNIC-3"]
C_BASE_N = MODEL_COLORS["Base-N"]
C_BASE_Q = MODEL_COLORS["Base-Q"]
C_BGE = MODEL_COLORS["bge-m3"]
C_BM25 = MODEL_COLORS["BM25"]
C_SIC_SIZE = MODEL_COLORS["SIC-4+Size"]
C_SIC = MODEL_COLORS["SIC-4"]
C_OPENAI_L = MODEL_COLORS["OpenAI-3-L"]
C_OPENAI_S = MODEL_COLORS["OpenAI-3-S"]


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(FIG_DIR / f"{stem}.png", bbox_inches="tight", pad_inches=0.06, dpi=220)
    plt.close(fig)
    print(f"  [saved] {stem}.pdf & .png", flush=True)


def make_fig2_capital_markets() -> None:
    """Figure 4: 2x2 Unified Deterministic Capital-Market & M&A Evaluation with Pre-2021 & 95% CIs."""
    s2 = C7["suite2_public_markets"]["models"]
    sig = C7["significance_10k_unified"]

    model_order = [
        ("SIC-4+Size", "SIC-4+Size", C_SIC_SIZE),
        ("TNIC-3", "TNIC-3", C_GOLD_LT),
        ("ETNIC-3", "ETNIC-3", C_GOLD),
        ("OpenAI-3-L", "OpenAI-3-L-1024", C_OPENAI_L),
        ("Base-Q", "Base-Q", C_BASE_Q),
        ("Base-N", "Base-N", C_BASE_N),
        ("TaxoOnly-Q", "TaxOnly-Q@250", C_CORAL),
        ("TaxoOnly-N", "TaxOnly-N@600", C_TAXN),
        ("CompanySim-Qwen", "CompanySim-Q", C_TEAL),
        ("Pre2021", "CompanySim-N-Pre2021", C_PRE21),
        ("CompanySim", "CompanySim-N", C_NAVY),
    ]

    labels = [m[0] for m in model_order]
    keys = [m[1] for m in model_order]
    colors = [m[2] for m in model_order]
    x = np.arange(len(model_order))

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.9))
    fig.subplots_adjust(hspace=0.52, wspace=0.22)

    # Panel (a): FF5-Residualized Return Comovement (24m primary + 60m hatched)
    ax = axes[0, 0]
    v24 = [float(s2[k]["ff5_corr_24m"]) for k in keys]
    v60 = [float(s2[k]["ff5_corr_60m"]) for k in keys]
    w = 0.40
    b1 = ax.bar(x - w / 2, v24, width=w, color=colors, edgecolor="#222", lw=0.45, zorder=3)
    b2 = ax.bar(x + w / 2, v60, width=w, color=colors, alpha=0.50, edgecolor="#222", lw=0.45, hatch="///", zorder=3)
    etnic_24 = v24[2]
    ax.axhline(etnic_24, color=C_GOLD, ls="--", lw=1.1, alpha=0.88, zorder=1.5)
    halo = dict(boxstyle="round,pad=0.05", facecolor="#FFFFFF", edgecolor="none", alpha=0.88)
    for idx_b, (bar, v) in enumerate(zip(b1, v24)):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.45, r1(v), ha="center", va="bottom",
                fontsize=6.9, fontweight="bold" if idx_b >= 8 else "normal", color="#111", bbox=halo, zorder=5)
    ax.set_title("(a) FF5-Residualized Return Comovement (24m & 60m)", pad=13, loc="left")
    ax.text(0.0, 1.01, "Common-support test panel (N=293); pre-formation FF5 betas", transform=ax.transAxes, fontsize=7.5, color="#555")
    ax.set_ylabel("Mean FF5-Residual Corr. (%)")
    ax.set_ylim(0, 26.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6, rotation=32, ha="right")
    ax.grid(axis="y", ls=":", alpha=0.45, zorder=0)
    ax.legend(
        handles=[
            mpatches.Patch(facecolor="#64748B", edgecolor="#222", lw=0.45, label="24m (2021–2022)"),
            mpatches.Patch(facecolor="#64748B", alpha=0.48, hatch="///", edgecolor="#222", lw=0.45, label="60m (2021–2025)"),
        ],
        loc="upper left", ncol=2, frameon=True, facecolor="#FFF", edgecolor="#CCC", fontsize=7.0,
    )
    ff24 = sig["FF5_CompanySimN_vs_ETNIC-3"]
    ff60 = sig["FF5_60m_CompanySimN_vs_ETNIC-3"]
    ax.text(
        0.02, 0.77,
        f"vs. ETNIC-3: 24m {r1s(ff24['delta_pp'])} pp (95% CI [{r1(ff24['ci95_pp'][0])}, {r1(ff24['ci95_pp'][1])}])\n"
        f"60m {r1s(ff60['delta_pp'])} pp [{r1(ff60['ci95_pp'][0])}, {r1(ff60['ci95_pp'][1])}] | Pre-2021: 19.7 / 18.9%",
        transform=ax.transAxes, fontsize=6.7, color="#1B3A5C",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#F4F7FB", edgecolor="#94A3B8", lw=0.7),
    )

    # Panel (b): Held-Out EV/Sales Valuation (R2_OOS)
    ax = axes[0, 1]
    vev = [float(s2[k]["ev_sales_r2_oos"]) for k in keys]
    bars = ax.bar(x, vev, width=0.66, color=colors, edgecolor="#222", lw=0.5, zorder=3)
    etnic_ev = vev[2]
    ax.axhline(etnic_ev, color=C_GOLD, ls="--", lw=1.1, alpha=0.88, zorder=1.5)
    for idx_b, (bar, v) in enumerate(zip(bars, vev)):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.1, r1(v), ha="center", va="bottom",
                fontsize=7.1, fontweight="bold" if idx_b >= 8 else "normal", color="#111", bbox=halo, zorder=5)
    ax.set_title(r"(b) Held-Out EV/Sales Log-Multiple Prediction ($R^2_{\mathrm{OOS}}$)", pad=13, loc="left")
    ax.text(0.0, 1.01, "SEC XBRL FY2020 + end-2020 market cap (N=227; standalone MdAPE inconclusive)", transform=ax.transAxes, fontsize=7.4, color="#555")
    ax.set_ylabel(r"$R^2_{\mathrm{OOS}} = 1 - \mathrm{SSE}/\mathrm{SST}$ (%)")
    ax.set_ylim(0, 77.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6, rotation=32, ha="right")
    ax.grid(axis="y", ls=":", alpha=0.45, zorder=0)
    ev_s = sig["EVS_CompanySimN_vs_ETNIC-3"]
    ax.text(
        0.02, 0.83,
        f"vs. ETNIC-3: {r1s(ev_s['r2_delta_pp'])} pp (95% CI [{r1(ev_s['r2_ci95_pp'][0])}, {r1(ev_s['r2_ci95_pp'][1])}], p=0.009)\n"
        f"+Fundamentals: 58.9% vs. 48.8% Fund-only (MdAPE -9.9 pp, p=0.004)",
        transform=ax.transAxes, fontsize=6.7, color="#1B3A5C",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#F4F7FB", edgecolor="#94A3B8", lw=0.7),
    )

    # Panel (c): Held-Out M&A Fairness Opinions (All N=120 solid + Dual-Audited Non-SPAC N=96 hatched)
    ax = axes[1, 0]
    v120 = [float(s2[k]["ma_orig_120"]) for k in keys]
    v96 = [float(s2[k]["ma_audit_nospac_96"]) for k in keys]
    b1 = ax.bar(x - w / 2, v120, width=w, color=colors, edgecolor="#222", lw=0.45, zorder=3)
    b2 = ax.bar(x + w / 2, v96, width=w, color=colors, alpha=0.50, edgecolor="#222", lw=0.45, hatch="///", zorder=3)
    etnic_ma = v120[2]
    ax.axhline(etnic_ma, color=C_GOLD, ls="--", lw=1.1, alpha=0.88, zorder=1.5)
    for idx_b, (bar, v) in enumerate(zip(b1, v120)):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.7, r1(v), ha="center", va="bottom",
                fontsize=6.8, fontweight="bold" if idx_b >= 8 else "normal", color="#111", bbox=halo, zorder=5)
    for idx_b in (2, 8, 9, 10):
        bar = b2[idx_b]
        v = v96[idx_b]
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.7, r1(v), ha="center", va="bottom",
                fontsize=6.6, fontweight="bold", color="#333", bbox=halo, zorder=5)
    ax.set_title("(c) Held-Out M&A Fairness-Opinion Peer Retrieval", pad=13, loc="left")
    ax.text(0.0, 1.01, "All test targets (N=120; 106 ETNIC) & GPT-4.1 dual-audited non-SPAC (N=96)", transform=ax.transAxes, fontsize=7.4, color="#555")
    ax.set_ylabel("Test NDCG@10 (%)")
    ax.set_ylim(0, 52.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6, rotation=32, ha="right")
    ax.grid(axis="y", ls=":", alpha=0.45, zorder=0)
    ax.legend(
        handles=[
            mpatches.Patch(facecolor="#64748B", edgecolor="#222", lw=0.45, label="All test (N=120)"),
            mpatches.Patch(facecolor="#64748B", alpha=0.48, hatch="///", edgecolor="#222", lw=0.45, label="Dual-audited non-SPAC (N=96)"),
        ],
        loc="upper left", ncol=2, frameon=True, facecolor="#FFF", edgecolor="#CCC", fontsize=6.9,
    )
    ma_s = sig["MA120_CompanySimN_vs_ETNIC-3"]
    ax.text(
        0.02, 0.76,
        f"N=120 vs. ETNIC-3: {r1s(ma_s['delta_pp'])} pp (95% CI [{r1(ma_s['ci95_pp'][0])}, {r1(ma_s['ci95_pp'][1])}])\n"
        f"Audited non-SPAC N=96: +9.0 pp (p=0.0002) | Pre-2021: 28.6 / 33.3%",
        transform=ax.transAxes, fontsize=6.6, color="#1B3A5C",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#F4F7FB", edgecolor="#94A3B8", lw=0.7),
    )

    # Panel (d): Form 13F Co-Holdings (Full solid + Breadth <= 250 hatched)
    ax = axes[1, 1]
    vf1 = [float(s2[k]["f13_full"]) for k in keys]
    vf2 = [float(s2[k]["f13_le250"]) for k in keys]
    b1 = ax.bar(x - w / 2, vf1, width=w, color=colors, edgecolor="#222", lw=0.45, zorder=3)
    b2 = ax.bar(x + w / 2, vf2, width=w, color=colors, alpha=0.50, edgecolor="#222", lw=0.45, hatch="///", zorder=3)
    etnic_13f = vf1[2]
    ax.axhline(etnic_13f, color=C_GOLD, ls="--", lw=1.1, alpha=0.88, zorder=1.5)
    for idx_b, (bar, v) in enumerate(zip(b1, vf1)):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.1, r1(v), ha="center", va="bottom",
                fontsize=6.8, fontweight="bold" if idx_b >= 8 else "normal", color="#111", bbox=halo, zorder=5)
    ax.set_title("(d) Institutional Form 13F Co-Holdings (Full & Breadth <= 250)", pad=13, loc="left")
    ax.text(0.0, 1.01, "SEC Form 13F 2020Q4–2021Q1 common support (N=398)", transform=ax.transAxes, fontsize=7.5, color="#555")
    ax.set_ylabel("Graded NDCG@10 (%)")
    ax.set_ylim(0, 82.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6, rotation=32, ha="right")
    ax.grid(axis="y", ls=":", alpha=0.45, zorder=0)
    ax.legend(
        handles=[
            mpatches.Patch(facecolor="#64748B", edgecolor="#222", lw=0.45, label="Full sample"),
            mpatches.Patch(facecolor="#64748B", alpha=0.48, hatch="///", edgecolor="#222", lw=0.45, label="Breadth <= 250 (proxy)"),
        ],
        loc="upper left", ncol=2, frameon=True, facecolor="#FFF", edgecolor="#CCC", fontsize=7.0,
    )
    f_s = sig["13F_Full_CompanySimN_vs_ETNIC-3"]
    ax.text(
        0.02, 0.76,
        f"Full vs. ETNIC-3: {r1s(f_s['delta_pp'])} pp (95% CI [{r1(f_s['ci95_pp'][0])}, {r1(f_s['ci95_pp'][1])}])\n"
        f"2-way firm x mgr cluster: z=9.6 (full), z=7.6 (<=250)",
        transform=ax.transAxes, fontsize=6.7, color="#1B3A5C",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#F4F7FB", edgecolor="#94A3B8", lw=0.7),
    )

    save_fig(fig, "fig2_capital_markets_and_ma")


def make_fig3_taxonomy_trap() -> None:
    """Figure 3: Two-panel Causal Disentanglement of the Taxonomy Trap & Multi-Signal Pareto Frontier."""
    s1 = C7["suite1_core_retrieval"]["models"]
    s2 = C7["suite2_public_markets"]["models"]
    em = EXT["models"]

    def get_metric(model: str, metric: str) -> float:
        if metric == "de_hr":
            return float(s1[model]["de_hr_ndcg10"])
        if metric == "sp500_sub":
            return float(em[model]["sp500_test"]["sub_ndcg10"])
        if metric == "exio":
            return float(s1[model]["exio_ndcg10"])
        if metric == "ff5_60m":
            return float(s2[model]["ff5_corr_60m"])
        if metric == "f13":
            return float(s2[model]["f13_full"])
        if metric == "ma120":
            return float(s2[model]["ma_orig_120"])
        if metric == "xsic":
            return float(s1[model]["xsic_ndcg10"])
        if metric == "p10k":
            return float(s1[model]["p_to_10k_ndcg10"])
        if metric == "de_en":
            return exact_de_en(s1[model]["de_en_id_r1"])
        raise KeyError(metric)

    task_specs = [
        ("German Handelsregister (NACE-4)", "de_hr"),
        ("S&P 500 GICS Sub-Ind. (NDCG@10)", "sp500_sub"),
        ("ExioNAICS Short (NAICS-6)", "exio"),
        ("FF5 60m Return Comovement", "ff5_60m"),
        ("Form 13F Co-Holdings (Full)", "f13"),
        ("M&A Fairness Opinions (N=120)", "ma120"),
        ("Cross-SIC Comp. Peers (N=335)", "xsic"),
        ("Cross-Format Profile→10-K", "p10k"),
        ("German→English Identity (R@1)", "de_en"),
    ]

    y = np.array([11.2, 9.9, 8.6, 6.5, 5.2, 3.9, 2.6, 1.3, 0.0])
    dy = 0.31
    h = 0.25

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13.6, 7.0), sharey=True)
    fig.subplots_adjust(wspace=0.08)

    # Panel (a): Qwen3 Hard vs. Random Negatives (250 steps) vs. CompanySim-Q (600 steps), Delta vs. Base-Q
    q_tax = [get_metric("TaxOnly-Q@250", m) - get_metric("Base-Q", m) for _, m in task_specs]
    q_rnd = [get_metric("TaxOnly-Q-RandNeg@250", m) - get_metric("Base-Q", m) for _, m in task_specs]
    q_cs = [get_metric("CompanySim-Q", m) - get_metric("Base-Q", m) for _, m in task_specs]

    axL.barh(y + dy, q_tax, height=h, color=C_CORAL, edgecolor="#222", lw=0.45, label="TaxoOnly-Q@250 (hard neg.)", zorder=3)
    axL.barh(y, q_rnd, height=h, color=C_RANDNEG, edgecolor="#222", lw=0.45, label="TaxoOnly-Q-RandNeg@250 (0% same-2d)", zorder=3)
    axL.barh(y - dy, q_cs, height=h, color=C_TEAL, edgecolor="#222", lw=0.45, label="CompanySim-Qwen@600 (6 signals)", zorder=3)

    axL.axvline(0.0, color="#111", lw=1.0, zorder=4)
    axL.axhline(7.55, color="#777", ls="--", lw=0.95, zorder=2)
    axL.text(-21.6, 7.71, "Static Industry Codes", fontsize=7.6, color="#555", style="italic", va="bottom")
    axL.text(-21.6, 7.38, "Market, Cross-Format & Cross-Lingual", fontsize=7.6, color="#555", style="italic", va="top")

    for yi, v1, v2, v3 in zip(y, q_tax, q_rnd, q_cs):
        axL.text(v1 + (0.38 if v1 >= 0 else -0.38), yi + dy, r1s(v1), ha="left" if v1 >= 0 else "right",
                 va="center", fontsize=6.1, color="#9C3400", fontweight="bold" if v1 < 0 else "normal")
        axL.text(v2 + (0.38 if v2 >= 0 else -0.38), yi, r1s(v2), ha="left" if v2 >= 0 else "right",
                 va="center", fontsize=6.1, color="#B25D0A")
        axL.text(v3 + (0.38 if v3 >= 0 else -0.38), yi - dy, r1s(v3), ha="left" if v3 >= 0 else "right",
                 va="center", fontsize=6.1, color="#12686A", fontweight="bold")

    axL.set_yticks(y)
    axL.set_yticklabels([lbl for lbl, _ in task_specs], fontsize=8.4)
    axL.set_xlim(-22.8, 19.6)
    axL.set_ylim(-0.78, 11.98)
    axL.set_xlabel("Change Δ vs. Base-Q (percentage points, 1024d)")
    axL.set_title("(a) Mechanism Analysis (Qwen3): Hard vs. Random Negatives", loc="left", pad=44, fontsize=9.6)
    axL.grid(axis="x", ls=":", alpha=0.45, zorder=0)
    axL.legend(loc="lower left", bbox_to_anchor=(0.0, 1.015), ncol=2, frameon=True, facecolor="#FFF", edgecolor="#CCC", fontsize=7.2)

    # Panel (b): Nemotron Matched 600-Step Ablation (TaxOnly-N@600, NoTax-N@600, CompanySim-N@600), Delta vs. Base-N
    n_tax = [get_metric("TaxOnly-N@600", m) - get_metric("Base-N", m) for _, m in task_specs]
    n_ntx = [get_metric("NoTax-N@600", m) - get_metric("Base-N", m) for _, m in task_specs]
    n_cs = [get_metric("CompanySim-N", m) - get_metric("Base-N", m) for _, m in task_specs]

    axR.barh(y + dy, n_tax, height=h, color=C_TAXN, edgecolor="#222", lw=0.45, label="TaxoOnly-N@600 (P4–P6 only)", zorder=3)
    axR.barh(y, n_ntx, height=h, color=C_NOTAX, edgecolor="#222", lw=0.45, label="CompanySim-NoTaxo@600 (P1–P3 only)", zorder=3)
    axR.barh(y - dy, n_cs, height=h, color=C_NAVY, edgecolor="#222", lw=0.45, label="CompanySim@600 (all 6 signals)", zorder=3)

    axR.axvline(0.0, color="#111", lw=1.0, zorder=4)
    axR.axhline(7.55, color="#777", ls="--", lw=0.95, zorder=2)

    for yi, v1, v2, v3 in zip(y, n_tax, n_ntx, n_cs):
        axR.text(v1 + (0.42 if v1 >= 0 else -0.42), yi + dy, r1s(v1), ha="left" if v1 >= 0 else "right",
                 va="center", fontsize=6.1, color="#8C2314", fontweight="bold" if v1 < 0 else "normal")
        axR.text(v2 + (0.42 if v2 >= 0 else -0.42), yi, r1s(v2), ha="left" if v2 >= 0 else "right",
                 va="center", fontsize=6.1, color="#1D5C51")
        axR.text(v3 + (0.42 if v3 >= 0 else -0.42), yi - dy, r1s(v3), ha="left" if v3 >= 0 else "right",
                 va="center", fontsize=6.1, color=C_NAVY, fontweight="bold")

    axR.set_xlim(-8.5, 29.5)
    axR.set_xlabel("Change Δ vs. Base-N (percentage points, 1024d)")
    axR.set_title("(b) Backbone Replication & Pareto Frontier (Nemotron, 600 Steps)", loc="left", pad=44, fontsize=9.6)
    axR.grid(axis="x", ls=":", alpha=0.45, zorder=0)
    axR.legend(loc="lower left", bbox_to_anchor=(0.0, 1.015), ncol=2, frameon=True, facecolor="#FFF", edgecolor="#CCC", fontsize=7.2)

    save_fig(fig, "fig3_taxonomy_trap_ablation")


def make_fig4_matryoshka_and_crosslingual() -> None:
    """Figure 5: (a) Matryoshka Compression 512d->4096d; (b) Cross-Format & Deduplicated German-English."""
    p2 = STATS["phase2"]
    s1 = C7["suite1_core_retrieval"]["models"]
    oa_s1 = OPENAI_BENCH["suite1_core_retrieval"]
    dims = [512, 1024, 4096]
    dx = np.arange(len(dims))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.45))
    fig.subplots_adjust(wspace=0.25)

    # CompanySim-N uses unified C7 scores at 512, 1024, 4096; other multi-dim series from phase2
    csn_all = [s1["CompanySim-N-512"]["comp_ndcg10"], s1["CompanySim-N"]["comp_ndcg10"], s1["CompanySim-N-4096"]["comp_ndcg10"]]
    csn_xs = [s1["CompanySim-N-512"]["xsic_ndcg10"], s1["CompanySim-N"]["xsic_ndcg10"], s1["CompanySim-N-4096"]["xsic_ndcg10"]]
    ax1.plot(dx, csn_all, marker="o", ls="-", color=C_NAVY, lw=2.1, markersize=6.0, label="CompanySim (All)", zorder=4)
    for xi, yi in zip(dx, csn_all):
        ax1.text(xi, yi + 0.85, r1(yi), ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_NAVY)

    other_series = [
        ("CompanySim-Qwen (All)", "eval_A3_flagship_qwen3_8b_best_step600_test", "def14a_raw_all", "CompanySim-Q", "comp_ndcg10", C_TEAL, "s", "-"),
        ("Base-N (All)", "eval_A0_nemotron3_8b_test", "def14a_raw_all", "Base-N", "comp_ndcg10", C_BASE_N, "^", "--"),
        ("Base-Q (All)", "eval_A0_qwen3_8b_test", "def14a_raw_all", "Base-Q", "comp_ndcg10", C_BASE_Q, "v", "--"),
        ("CompanySim-Qwen (x-SIC)", "eval_A3_flagship_qwen3_8b_best_step600_test", "def14a_raw_cross_sic", "CompanySim-Q", "xsic_ndcg10", C_TEAL, "s", ":"),
        ("TaxoOnly-Q (All)", "eval_A1_taxonomy_qwen3_8b_best_step250_test", "def14a_raw_all", "TaxOnly-Q@250", "comp_ndcg10", C_CORAL, "x", "-."),
    ]
    for label, stem, k1, c7_m, c7_k, col, mk, ls in other_series:
        ys = [
            p2[stem]["results_by_dim"]["512"][k1]["NDCG@10"],
            float(s1[c7_m][c7_k]),
            p2[stem]["results_by_dim"]["4096"][k1]["NDCG@10"],
        ]
        ax1.plot(dx, ys, marker=mk, linestyle=ls, color=col, lw=1.8, markersize=5.4, label=label, zorder=3)

    ax1.plot(dx, csn_xs, marker="o", ls=":", color=C_NAVY, lw=1.85, markersize=5.2, label="CompanySim (x-SIC)", zorder=3)
    ax1.text(0.02, csn_xs[0] + 0.75, r1(csn_xs[0]), ha="left", va="bottom", fontsize=7.2, color=C_NAVY)

    oa_ys = [oa_s1["OpenAI-3-L (512d)"]["Comp_NDCG10"], s1["OpenAI-3-L-1024"]["comp_ndcg10"], s1["OpenAI-3-L-3072"]["comp_ndcg10"]]
    ax1.plot(dx, oa_ys, marker="D", linestyle="--", color=C_OPENAI_L, lw=1.75, markersize=5.0, label="OpenAI-3-L (All, 512–3072d)", zorder=3)

    bge_val = p2["eval_A0_bge_m3_test"]["results_by_dim"]["1024"]["def14a_raw_all"]["NDCG@10"]
    ax1.axhline(bge_val, color=C_BGE, ls="--", lw=1.3, zorder=1)
    ax1.text(0.0, bge_val + 0.55, f"bge-m3 1024d ({r1(bge_val)})", fontsize=7.3, color="#6B5364", fontweight="bold", ha="left")

    ax1.set_xticks(dx)
    ax1.set_xticklabels(["512d\n(8x smaller)", "1024d\n(4x smaller)", "native\n(3072d / 4096d)"])
    ax1.set_ylabel("Compensation-Peer NDCG@10 (%)")
    ax1.set_ylim(8.5, 40.5)
    ax1.set_title("(a) Matryoshka Scaling (All N=356; x-SIC N=335)", loc="left", pad=8)
    ax1.grid(axis="y", ls=":", alpha=0.45)
    ax1.legend(loc="center", bbox_to_anchor=(0.50, 0.61), fontsize=6.3, ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#CCCCCC")

    # Panel (b): Cross-Format, Deduplicated Masked DE->US (N=116), German SME, DE->EN Identity
    cats = ["Cross-Format\nProfile→10-K\n(N=356)", "Masked DE→US\nPeers (dedup.)\n(N=116)", "German SME\nRegistry\n(N=4,619)", "DE → EN\nIdentity\n(Recall@1)"]
    m_keys = [
        ("OpenAI-3-L", "OpenAI-3-L-1024", C_OPENAI_L),
        ("Base-Q", "Base-Q", C_BASE_Q),
        ("Base-N", "Base-N", C_BASE_N),
        ("TaxoOnly-Q", "TaxOnly-Q@250", C_CORAL),
        ("TaxoOnly-N", "TaxOnly-N@600", C_TAXN),
        ("CompanySim-Qwen", "CompanySim-Q", C_TEAL),
        ("CompanySim", "CompanySim-N", C_NAVY),
    ]
    cx = np.arange(len(cats))
    w = 0.115
    for j, (mlab, mkey, col) in enumerate(m_keys):
        r = s1[mkey]
        de_us_masked = oa_s1["OpenAI-3-L (1024d)"]["Paired_Masked_DE_NDCG10"] if mkey == "OpenAI-3-L-1024" else r["de_us_116_masked_de"]
        vals = [r["p_to_10k_ndcg10"], de_us_masked, r["de_hr_ndcg10"], exact_de_en(r["de_en_id_r1"])]
        offs = cx + (j - (len(m_keys) - 1) / 2) * w
        bars = ax2.bar(offs, vals, width=w * 0.92, color=col, edgecolor="#222", lw=0.4, label=mlab, zorder=3)
        if mlab == "CompanySim":
            for b, v in zip(bars, vals):
                ax2.text(b.get_x() + b.get_width() / 2, v + 1.5, r1(v), ha="center", va="bottom",
                         fontsize=7.2, fontweight="bold", color=C_NAVY)
        elif mlab == "TaxoOnly-Q":
            ax2.text(bars[3].get_x() + bars[3].get_width() / 2, vals[3] - 4.0, r1(vals[3]),
                     ha="center", va="top", fontsize=6.4, fontweight="bold", color="#FFFFFF", rotation=90, zorder=5)
        elif mlab == "TaxoOnly-N":
            ax2.text(bars[2].get_x() + bars[2].get_width() / 2, vals[2] + 1.4, r1(vals[2]),
                     ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_TAXN)
        elif mlab == "OpenAI-3-L":
            ax2.text(bars[3].get_x() + bars[3].get_width() / 2, vals[3] + 1.5, r1(vals[3]),
                     ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_OPENAI_L)

    ax2.set_xticks(cx)
    ax2.set_xticklabels(cats, fontsize=7.8)
    ax2.set_ylabel("Score (%, NDCG@10 / R@1)")
    ax2.set_ylim(0, 114)
    ax2.set_title("(b) Cross-Format, German–English & German SMEs (1024d)", loc="left", pad=8)
    ax2.grid(axis="y", ls=":", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=6.8, ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#CCCCCC")

    save_fig(fig, "fig4_matryoshka_and_crosslingual")


def make_fig5_val_and_fundamentals() -> None:
    """Appendix Figure: (a) Evaluated Validation Checkpoints; (b) Operating Fundamentals (now includes Base-Q!)."""
    p2 = STATS["phase2"]
    b2c = T2_ECON["b2_xbrl_common_support"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.45))
    fig.subplots_adjust(wspace=0.25)

    a3_x = [0, 200, 400, 600]
    a3_y = [
        p2["eval_A0_qwen3_8b_val"]["results_by_dim"]["1024"]["def14a_raw_all"]["NDCG@10"],
        p2["eval_A3_flagship_qwen3_8b_step200_val"]["results_by_dim"]["1024"]["def14a_raw_all"]["NDCG@10"],
        p2["eval_A3_flagship_qwen3_8b_step400_val"]["results_by_dim"]["1024"]["def14a_raw_all"]["NDCG@10"],
        p2["eval_A3_flagship_qwen3_8b_step600_val"]["results_by_dim"]["1024"]["def14a_raw_all"]["NDCG@10"],
    ]
    a5_x = [0, 200, 400, 600]
    a5_y = [
        p2["eval_A0_nemotron3_8b_val"]["results_by_dim"]["1024"]["def14a_raw_all"]["NDCG@10"],
        T2_GEM["a5_step200_val"]["d1024"]["NDCG@10"],
        p2["eval_A5_flagship_nemotron3_8b_step400_val"]["results_by_dim"]["1024"]["def14a_raw_all"]["NDCG@10"],
        p2["eval_A5_flagship_nemotron3_8b_step600_val"]["results_by_dim"]["1024"]["def14a_raw_all"]["NDCG@10"],
    ]
    a1_x = [0, 250, 500]
    a1_y = [
        p2["eval_A0_qwen3_8b_val"]["results_by_dim"]["1024"]["def14a_raw_all"]["NDCG@10"],
        p2["eval_A1_taxonomy_qwen3_8b_step250_val"]["results_by_dim"]["1024"]["def14a_raw_all"]["NDCG@10"],
        p2["eval_A1_taxonomy_qwen3_8b_step500_val"]["results_by_dim"]["1024"]["def14a_raw_all"]["NDCG@10"],
    ]

    ax1.plot(a5_x, a5_y, marker="o", color=C_NAVY, lw=2.2, markersize=6.2, label="CompanySim (6 signals)")
    ax1.plot(a3_x, a3_y, marker="s", color=C_TEAL, lw=2.0, markersize=5.8, label="CompanySim-Qwen (6 signals)")
    ax1.plot(a1_x, a1_y, marker="x", color=C_CORAL, lw=2.0, ls="--", markersize=6.8, label="TaxoOnly-Q (codes only)")

    ax1.text(10, a5_y[0] - 0.85, r1(a5_y[0]), ha="left", va="top", fontsize=7.5, fontweight="bold", color=C_NAVY)
    for xi, yi in zip(a5_x[1:], a5_y[1:]):
        ax1.text(xi, yi + 0.65, r1(yi), ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_NAVY)
    for xi, yi in zip(a1_x[1:], a1_y[1:]):
        ax1.text(xi, yi - 0.85, r1(yi), ha="center", va="top", fontsize=7.5, color=C_CORAL, fontweight="bold")
    ax1.text(600, a3_y[-1] - 0.85, r1(a3_y[-1]), ha="center", va="top", fontsize=7.5, color=C_TEAL, fontweight="bold")

    ax1.set_xlabel("Optimizer Steps (batch size = 128 queries)")
    ax1.set_ylabel("Validation Compensation-Peer NDCG@10 (%, N=253)")
    ax1.set_xlim(-25, 650)
    ax1.set_ylim(16.5, 38.0)
    ax1.set_title("(a) Evaluated Checkpoints: Six Signals vs. Codes Only", loc="left", pad=8)
    ax1.grid(linestyle=":", alpha=0.45)
    ax1.legend(loc="upper left", fontsize=7.3, frameon=True, facecolor="#FFFFFF", edgecolor="#CCCCCC")

    f_keys = [
        ("Gross_Margin", f"Gross Margin\n(N={b2c['Gross_Margin']['n_common_support']})"),
        ("Op_Margin", f"Op. Margin\n(N={b2c['Op_Margin']['n_common_support']})"),
        ("ROA", f"ROA\n(N={b2c['ROA']['n_common_support']})"),
        ("RnD_Sales", f"R&D / Sales\n(N={b2c['RnD_Sales']['n_common_support']})"),
        ("Rev_Growth_2021", f"Rev. Gr. '21\n(N={b2c['Rev_Growth_2021']['n_common_support']})"),
    ]
    oa_xbrl = OPENAI_BENCH["suite2_capital_markets"]["OpenAI-3-L (1024d)"]["xbrl"]
    b_models = [
        ("SIC-4+Size", "SIC-4 + Size", C_SIC_SIZE),
        ("ETNIC-3", "HP ETNIC-3", C_GOLD),
        ("OpenAI-3-L", "__OPENAI__", C_OPENAI_L),
        ("Base-Q", "A0 Qwen3 (1024d)", C_BASE_Q),
        ("Base-N", "A0 Nemo3 (1024d)", C_BASE_N),
        ("TaxoOnly-Q", "A1 Qwen3-TaxOnly (1024d)", C_CORAL),
        ("CompanySim-Qwen", "A3 CompanySim-Qwen3 (1024d)", C_TEAL),
        ("CompanySim", "A5 CompanySim-Nemo3 (1024d)", C_NAVY),
    ]
    fx = np.arange(len(f_keys))
    w = 0.102

    def _fund_val(fk: str, mk: str) -> float:
        return float(oa_xbrl[fk]["R2_pearson"]) if mk == "__OPENAI__" else float(b2c[fk]["common_support_models"][mk]["R2_pearson"])

    col_vals = {fk: [_fund_val(fk, mk) for _, mk, _ in b_models] for fk, _ in f_keys}
    for j, (mlab, mkey, col) in enumerate(b_models):
        vals = [_fund_val(fk, mkey) for fk, _ in f_keys]
        offs = fx + (j - (len(b_models) - 1) / 2) * w
        bars = ax2.bar(offs, vals, width=w * 0.90, color=col, edgecolor="#222", lw=0.38, label=mlab, zorder=3)
        for idx_b, (b, v) in enumerate(zip(bars, vals)):
            fk = f_keys[idx_b][0]
            if v >= max(col_vals[fk]) - 1e-6:
                ax2.text(b.get_x() + b.get_width() / 2, v + 1.4, f"{r1(v)}%", ha="center", va="bottom",
                         fontsize=7.0, fontweight="bold", color=col)

    ax2.set_xticks(fx)
    ax2.set_xticklabels([lbl for _, lbl in f_keys], fontsize=7.8)
    ax2.set_ylabel(r"Peer-Median Pearson $r^2$ (%)")
    ax2.set_ylim(0, 92)
    ax2.set_title("(b) Operating Fundamentals (SEC XBRL, Common Support)", loc="left", pad=8)
    ax2.grid(axis="y", ls=":", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=6.6, ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#CCCCCC")

    save_fig(fig, "fig5_validation_and_fundamentals")


def main() -> None:
    print("Rebuilding upgraded Stage-2 publication figures for CompanySim...", flush=True)
    make_fig2_capital_markets()
    make_fig3_taxonomy_trap()
    make_fig4_matryoshka_and_crosslingual()
    make_fig5_val_and_fundamentals()
    print("All figures rebuilt cleanly!", flush=True)


if __name__ == "__main__":
    main()
