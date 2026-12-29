#!/usr/bin/env python3
"""Render publisher-safe, logo-free Ticker-Badge UMAP economic maps for:
  1. Native-German DAX 40 (German Wikipedia Business & Operations, k=13) -> fig6_umap_dax40_tickers.{pdf,png}
  2. Out-of-time 2025-2026 US S&P 100 (SEC EDGAR 10-K Item 1, k=15)     -> fig7_umap_sp100_tickers.{pdf,png}
Uses clean typographic ticker cards (zero third-party trademarked logos) for maximum print legibility and zero copyright risk.
"""
from __future__ import annotations

import os

import importlib.util
import json
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

spec22 = importlib.util.spec_from_file_location("plot22", str(Path(__file__).resolve().parent / "22_plot_paper_umap_v2.py"))
plot22 = importlib.util.module_from_spec(spec22)
spec22.loader.exec_module(plot22)

T18_DIR = (Path(os.environ.get("COMPANYSIM_DATA_ROOT", ".")) / "artifacts/umap_dax40_sp100")
PAPER_FIG_DIR = (Path(os.environ.get("COMPANYSIM_ROOT", ".")) / "paper/draft_companysim_20261212/figures")
OUT_FIG_DIR = (Path(os.environ.get("COMPANYSIM_ROOT", ".")) / "figures")


def render_ticker_umap(
    firms: list[dict[str, Any]],
    emb: np.ndarray,
    a0_metrics: dict[str, Any],
    a5_metrics: dict[str, Any],
    *,
    title: str,
    corpus_desc: str,
    paper_stem: str,
    n_clusters: int,
    n_neighbors_list: list[int],
    min_dist: float,
    figsize: tuple[float, float],
    card_w: float,
    card_h: float,
    box_w: float,
    box_h: float,
    show_short_name: bool,
    cluster_sig_names: dict[str, str],
    label_offsets: dict[str, tuple[float, float]] | None = None,
    voronoi_sigma: float = 0.055,
    voronoi_thresh: float = 0.24,
    knn_cos_thresh: float = 0.58,
    bridge_cos_thresh: float = 0.65,
    max_bridge_tags: int = 5,
    ylim: tuple[float, float] = (-0.02, 1.015),
) -> dict[str, Any]:
    sim = emb @ emb.T
    dist = np.clip(1.0 - sim, 0.0, 2.0)
    np.fill_diagonal(dist, 0.0)
    sectors = [f["gics_sector"] for f in firms]

    Z = linkage(emb, method="ward")
    raw_cl = fcluster(Z, t=n_clusters, criterion="maxclust") - 1
    order_c = sorted(range(n_clusters), key=lambda c: -int(np.sum(raw_cl == c)))
    remap = {old: new for new, old in enumerate(order_c)}
    clusters = np.array([remap[int(c)] for c in raw_cl], dtype=int)

    sil = float(silhouette_score(dist, clusters, metric="precomputed"))
    nmi = float(normalized_mutual_info_score(sectors, clusters))
    ari = float(adjusted_rand_score(sectors, clusters))

    c_labels = plot22.resolve_cluster_labels(firms, clusters, cluster_sig_names)
    cluster_maj_gics = {}
    for cid in range(n_clusters):
        idx = np.where(clusters == cid)[0]
        cluster_maj_gics[cid] = Counter(sectors[i] for i in idx).most_common(1)[0][0]

    anchors, rho_raw, tw, _ = plot22.compute_best_umap(emb, n_neighbors_list=n_neighbors_list, min_dist=min_dist)
    pos = plot22.resolve_box_overlaps(
        anchors, box_w=box_w, box_h=box_h, iters=1400, spring_k=0.030,
        x_bounds=(card_w * 0.68, 1.0 - card_w * 0.68), y_bounds=(max(0.038, card_h * 1.15), 0.962),
    )

    triu = np.triu_indices(len(emb), k=1)
    dx_m = pos[:, 0:1] - pos[:, 0:1].T
    dy_m = pos[:, 1:2] - pos[:, 1:2].T
    rho_layout = float(spearmanr(dist[triu], np.sqrt(dx_m * dx_m + dy_m * dy_m)[triu]).statistic)
    print(f"[{paper_stem}] Sil={sil:.3f}, NMI={nmi:.3f}, rho_raw={rho_raw:.3f}, rho_layout={rho_layout:.3f}, tw@5={tw:.3f}", flush=True)

    matplotlib.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"], "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=figsize, dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FAFBFD")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(*ylim)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#CBD5E1"); sp.set_linewidth(0.9)

    for gx in np.linspace(0.1, 0.9, 9):
        ax.axvline(gx, color="#E2E8F0", lw=0.45, alpha=0.5, zorder=0)
    for gy in np.linspace(0.1, 0.9, 9):
        ax.axhline(gy, color="#E2E8F0", lw=0.45, alpha=0.5, zorder=0)

    plot22.draw_voronoi_territories(ax, pos, clusters, n_clusters, sigma=voronoi_sigma, thresh=voronoi_thresh, zorder=1)

    # Intra-cluster and cross-cluster bridges
    drawn = set()
    bridge_candidates = []
    for i in range(len(firms)):
        s = sim[i].copy(); s[i] = -2.0
        for j in np.argsort(-s)[:2]:
            j = int(j); key = (min(i, j), max(i, j))
            if key in drawn or s[j] < knn_cos_thresh:
                continue
            drawn.add(key)
            if clusters[i] == clusters[j]:
                col = plot22.CLUSTER_PALETTE[clusters[i] % len(plot22.CLUSTER_PALETTE)]
                ax.plot([pos[i, 0], pos[j, 0]], [pos[i, 1], pos[j, 1]], color=col, lw=1.25, alpha=0.35, zorder=2.1)
            else:
                ax.plot([pos[i, 0], pos[j, 0]], [pos[i, 1], pos[j, 1]], color="#475569", lw=1.05, ls=":", alpha=0.42, zorder=2.2)
                if s[j] >= bridge_cos_thresh:
                    bridge_candidates.append((float(s[j]), i, j))

    bridge_candidates.sort(reverse=True)
    placed_tags = []
    for val, i, j in bridge_candidates:
        if len(placed_tags) >= max_bridge_tags:
            break
        mx, my = 0.5 * (pos[i, 0] + pos[j, 0]), 0.5 * (pos[i, 1] + pos[j, 1])
        hits_card = any(abs(mx - pos[k, 0]) < card_w * 0.65 and abs(my - pos[k, 1]) < card_h * 0.80 for k in range(len(firms)))
        hits_tag = any(np.hypot(mx - tx, my - ty) < 0.085 for tx, ty in placed_tags)
        edge_len = float(np.hypot(pos[i, 0] - pos[j, 0], pos[i, 1] - pos[j, 1]))
        if hits_card or hits_tag or edge_len < card_w * 1.10 or edge_len > 0.45:
            continue
        placed_tags.append((mx, my))
        ax.text(
            mx, my, f"{val:.2f}", ha="center", va="center",
            fontsize=7.2 if show_short_name else 6.6, fontweight="bold", color="#334155",
            bbox=dict(boxstyle="round,pad=0.16,rounding_size=0.25", facecolor="#FFFFFF", edgecolor="#94A3B8", lw=0.7, alpha=0.94),
            zorder=5.2,
        )

    # Clean, publisher-safe typographic ticker cards (ZERO external trademark logos!)
    for i, f in enumerate(firms):
        x, y = float(pos[i, 0]), float(pos[i, 1])
        cid = int(clusters[i])
        col = plot22.CLUSTER_PALETTE[cid % len(plot22.CLUSTER_PALETTE)]

        # Subtle drop shadow
        ax.add_patch(FancyBboxPatch(
            (x - card_w / 2 + 0.0018, y - card_h / 2 - 0.0022), card_w, card_h,
            boxstyle="round,pad=0.0022,rounding_size=0.0065",
            facecolor="#0F172A", edgecolor="none", alpha=0.08, zorder=3.0,
        ))
        # Crisp white card with cluster-colored left accent border
        ax.add_patch(FancyBboxPatch(
            (x - card_w / 2, y - card_h / 2), card_w, card_h,
            boxstyle="round,pad=0.0022,rounding_size=0.0065",
            facecolor="#FFFFFF", edgecolor=col, linewidth=1.45, alpha=0.99, zorder=3.5,
        ))

        # GICS sector marker in top-right corner (circle = cluster majority, diamond = cross-GICS)
        gics = f["gics_sector"]
        gcol = plot22.GICS_COLORS[gics]
        is_cross = gics != cluster_maj_gics[cid]
        mx_dot = x + card_w / 2 - 0.0020
        my_dot = y + card_h / 2 - 0.0020
        if is_cross:
            ax.scatter([mx_dot], [my_dot], marker="D", s=46 if show_short_name else 32,
                       facecolor=gcol, edgecolor="#0F172A", linewidth=0.95, zorder=4.8)
        else:
            ax.scatter([mx_dot], [my_dot], marker="o", s=36 if show_short_name else 24,
                       facecolor=gcol, edgecolor="#FFFFFF", linewidth=0.85, zorder=4.7)

        # Typographic Ticker + Short Company Name inside card (clean truncation!)
        sname = plot22.SHORT_NAME_OVERRIDES.get(f["name"], f["name"])
        for suf in [" Corporation", " Company (The)", " Incorporated", " Inc.", " Corp.", " Holdings", " Holding", " Company", " Group", " Technologies", " Technology"]:
            if len(sname) > (15 if show_short_name else 12) and sname.endswith(suf):
                sname = sname[: -len(suf)].strip(" ,.")
        lim = 16 if show_short_name else 13
        if len(sname) > lim:
            sname = sname[: lim - 1].rstrip(" .") + "."
        if show_short_name:
            ax.text(x, y + card_h * 0.14, f["symbol"], ha="center", va="center",
                    fontsize=10.5, fontweight="bold", color="#0F172A", zorder=4.4)
            ax.text(x, y - card_h * 0.22, sname, ha="center", va="center",
                    fontsize=7.7, color="#334155", zorder=4.4)
        else:
            ax.text(x, y + card_h * 0.14, f["symbol"], ha="center", va="center",
                    fontsize=8.8, fontweight="bold", color="#0F172A", zorder=4.4)
            ax.text(x, y - card_h * 0.24, sname, ha="center", va="center",
                    fontsize=6.1, color="#475569", zorder=4.4)

    # Collision-free cluster title pills
    pill_pos = plot22.place_cluster_pills_collision_free(
        pos, clusters, c_labels, card_w=card_w, card_h=card_h,
        char_w=0.0056 if show_short_name else 0.0046,
        pill_h=0.028 if show_short_name else 0.024,
        ylim=ylim,
    )
    for cid in range(n_clusters):
        col = plot22.CLUSTER_PALETTE[cid % len(plot22.CLUSTER_PALETTE)]
        lbl = c_labels[cid]
        lx, ly = pill_pos[cid]
        if label_offsets and lbl in label_offsets:
            lx, ly = label_offsets[lbl]
        idx = np.where(clusters == cid)[0]
        pts = pos[idx]
        min_d = float(np.hypot(pts[:, 0] - lx, pts[:, 1] - ly).min())
        if min_d > card_h * 1.45:
            nearest = pts[int(np.argmin(np.hypot(pts[:, 0] - lx, pts[:, 1] - ly)))]
            ax.plot([lx, nearest[0]], [ly, nearest[1]], color=col, lw=1.0, ls="--", alpha=0.50, zorder=2.8)
        ax.text(
            lx, ly, f" {lbl} ({len(idx)}) ", ha="center", va="center",
            fontsize=9.1 if show_short_name else 8.4, fontweight="bold", color="#FFFFFF",
            bbox=dict(boxstyle="round,pad=0.26,rounding_size=0.35", facecolor=col, edgecolor="#FFFFFF", linewidth=1.2, alpha=0.96),
            zorder=6.0,
        )

    a0_nn = a0_metrics["gics_1nn_all"] * 100
    a5_nn = a5_metrics["gics_1nn_all"] * 100
    a0_gap = a0_metrics["sector_cos_gap"]
    a5_gap = a5_metrics["sector_cos_gap"]
    fig.text(0.025, 0.972, title, fontsize=16.5 if show_short_name else 18.0, fontweight="bold", color="#0F172A", ha="left", va="top")
    fig.text(
        0.025, 0.938,
        f"{corpus_desc}  |  Ward k={n_clusters} Sil={sil:.2f} (NMI={nmi:.2f})  ·  GICS 1-NN: {a5_nn:.1f}% vs. {a0_nn:.1f}% Base-N  ·  Sector Gap: +{a5_gap:.2f} vs. +{a0_gap:.2f}  ·  2D–4096d ρ={rho_layout:.2f}",
        fontsize=9.4 if show_short_name else 10.0, color="#334155", ha="left", va="top",
    )

    present_gics = [s for s in plot22.GICS_COLORS if s in set(sectors)]
    handles = [
        Line2D([0], [0], marker="o", color="w", label=plot22.GICS_SHORT[s], markerfacecolor=plot22.GICS_COLORS[s], markeredgecolor="#FFFFFF", markersize=7.5)
        for s in present_gics
    ] + [
        Line2D([0], [0], marker="D", color="w", label="Cross-GICS Bridge", markerfacecolor="#94A3B8", markeredgecolor="#0F172A", markeredgewidth=0.9, markersize=6.8),
        Line2D([0], [0], color="#475569", lw=1.4, ls="-", label="Intra-Cluster Peer"),
        Line2D([0], [0], color="#475569", lw=1.3, ls=":", label="Cross-Cluster Bridge (4096d cos)"),
    ]
    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.50, 0.008),
        ncol=min(len(handles), 8 if show_short_name else 14),
        frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1",
        fontsize=8.2, handletextpad=0.35, columnspacing=0.95, borderpad=0.45,
    )
    plt.subplots_adjust(left=0.025, right=0.975, top=0.902, bottom=0.068 if show_short_name else 0.056)

    for target_dir in (OUT_FIG_DIR, PAPER_FIG_DIR):
        fig.savefig(target_dir / f"{paper_stem}.png", dpi=240, facecolor="#FFFFFF", bbox_inches="tight", pad_inches=0.08)
        fig.savefig(target_dir / f"{paper_stem}.pdf", facecolor="#FFFFFF", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"  [SAVED] {paper_stem}.pdf & .png", flush=True)
    return {"silhouette": round(sil, 4), "nmi": round(nmi, 4), "rho_raw": round(rho_raw, 4), "rho_layout": round(rho_layout, 4), "tw5": round(tw, 4)}


def main() -> None:
    firms = json.loads((T18_DIR / "constituents_v3_dax_de.json").read_text())
    dax_firms = [f for f in firms if f["index"] == "DAX40"]
    sp_firms = [f for f in firms if f["index"] == "SP100"]

    npz_de = np.load(T18_DIR / "companysim_v3_dax_de_embeddings.npz")
    rep_de = json.loads((T18_DIR / "v3_dax_de_analysis_report.json").read_text())
    npz_v2 = np.load(T18_DIR / "companysim_v2_embeddings.npz")
    rep_v2 = json.loads((T18_DIR / "v2_analysis_report.json").read_text())

    dax_sig = {
        "BAS": "Chemicals, Life Sciences & Care",
        "SIE": "Industrial Tech, Semis & Eng.",
        "BMW": "Automotive & Commercial Vehicles",
        "AIR": "Aerospace & Defense",
        "ALV": "Insurance & Reinsurance",
        "FRE": "Healthcare & Diagnostics",
        "DBK": "Universal Banking",
        "SAP": "Enterprise Software & Exchange",
        "DHL": "Telecom & Global Logistics",
        "EOAN": "Electric Utilities",
        "VNA": "Real Estate & Building Materials",
        "ZAL": "Digital Consumer Platforms",
        "ADS": "Athletic Apparel",
    }
    dax_offs = {
        "Real Estate & Building Materials": (0.472, 0.656),
        "Enterprise Software & Exchange": (0.598, 0.630),
        "Electric Utilities": (0.695, 0.415),
        "Telecom & Global Logistics": (0.852, 0.730),
        "Digital Consumer Platforms": (0.728, 0.762),
        "Universal Banking": (0.822, 0.496),
        "Industrial Tech, Semis & Eng.": (0.405, 0.512),
    }
    s_dax = render_ticker_umap(
        dax_firms, npz_de["a5_dax_de_4096"], rep_de["A0_dax40_de_4096"], rep_de["A5_dax40_de_4096"],
        title="DAX 40 — Exploratory Native-German Economic Map (CompanySim-N)",
        corpus_desc="40 constituents · Native German Wikipedia profiles (median 3,496 chars)",
        paper_stem="fig6_umap_dax40_tickers",
        n_clusters=13, n_neighbors_list=[8], min_dist=0.35,
        figsize=(17.6, 11.4), card_w=0.072, card_h=0.052, box_w=0.092, box_h=0.088,
        show_short_name=True, cluster_sig_names=dax_sig, label_offsets=dax_offs,
        voronoi_sigma=0.064, voronoi_thresh=0.25, knn_cos_thresh=0.58, bridge_cos_thresh=0.65, max_bridge_tags=5,
    )

    sp_sig = {
        "MSFT": "Enterprise Software & Cloud",
        "LLY": "Big Pharma & Health Plans",
        "JPM": "Banking & Asset Mgmt",
        "NVDA": "Semiconductors & Chip Equip.",
        "META": "Consumer Internet & Media",
        "LMT": "Aerospace, Defense & Machinery",
        "KO": "Consumer Brands & QSR",
        "MDT": "MedTech & Precision Tech",
        "VZ": "Telecom & Wireless Towers",
        "UPS": "Freight, Parcel & Rail",
        "WMT": "Big-Box & Home Retail",
        "V": "Payment Networks",
        "XOM": "Integrated Oil & Gas",
        "NEE": "Electric Utilities",
        "TSLA": "Automotive OEMs",
    }
    sp_offs = {
        "Big Pharma & Health Plans": (0.088, 1.008),
        "Consumer Brands & QSR": (0.222, 1.008),
        "Big-Box & Home Retail": (0.348, 1.008),
        "Enterprise Software & Cloud": (0.565, 1.008),
        "Consumer Internet & Media": (0.672, 0.660),
        "MedTech & Precision Tech": (0.072, 0.498),
        "Automotive OEMs": (0.092, 0.375),
        "Aerospace, Defense & Machinery": (0.115, -0.016),
        "Electric Utilities": (0.325, 0.088),
        "Integrated Oil & Gas": (0.455, 0.088),
        "Telecom & Wireless Towers": (0.415, 0.145),
        "Semiconductors & Chip Equip.": (0.578, 0.105),
        "Freight, Parcel & Rail": (0.445, 0.028),
    }
    s_sp = render_ticker_umap(
        sp_firms, npz_v2["a5_sp_4096"], rep_v2["A0_sp100_4096"], rep_v2["A5_sp100_4096"],
        title="S&P 100 — Exploratory Out-of-Time SEC 10-K Map (CompanySim-N)",
        corpus_desc="100 constituents · 2025–2026 SEC EDGAR 10-K Item 1 filings",
        paper_stem="fig7_umap_sp100_tickers",
        n_clusters=15, n_neighbors_list=[14], min_dist=0.38,
        figsize=(23.0, 15.0), card_w=0.0465, card_h=0.0365, box_w=0.0530, box_h=0.0545,
        show_short_name=False, cluster_sig_names=sp_sig, label_offsets=sp_offs,
        voronoi_sigma=0.046, voronoi_thresh=0.22, knn_cos_thresh=0.68, bridge_cos_thresh=0.77, max_bridge_tags=6,
    )
    print("\nSUMMARY:", json.dumps({"dax40": s_dax, "sp100": s_sp}, indent=2))


if __name__ == "__main__":
    main()
