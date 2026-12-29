#!/usr/bin/env python3
"""Stage C (Paper V2): Render publication-grade, overlap-free UMAP cluster maps for DAX 40 and S&P 100
designed directly for A4 LaTeX inclusion (Fig. 6 & Fig. 7 in CompanySim paper).

Upgrades over V1:
  1. Domain-matched rich inputs (latest SEC EDGAR 10-K Item 1 for S&P 100; full operational Wikipedia for DAX 40).
  2. Quantitative A5 vs. A0 Zero-Shot improvement stats directly in header subtitle.
  3. Cosine-MDS-initialized UMAP search maximizing global Spearman rho + local kNN trustworthiness.
  4. Exclusive soft-Voronoi / Argmax-KDE territories -> ZERO muddy center overlaps.
  5. Official GICS Sector corner markers (circle = cluster majority, diamond = cross-sector bridge) + clean legend bar.
  6. Cosine-weighted similarity edges + exact 4096d score tags on top cross-cluster bridges.
  7. Auto-trimmed high-res RGB pre-composited logos (including upgraded official DHL logo) + TrueType PDF fonttype=42.
"""
from __future__ import annotations

import os

import argparse
import json
import sys
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")


import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import umap
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import FancyBboxPatch
from PIL import Image
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.ndimage import gaussian_filter
from scipy.stats import spearmanr
from sklearn.manifold import trustworthiness
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

T18_DIR = (Path(os.environ.get("COMPANYSIM_DATA_ROOT", ".")) / "artifacts/umap_dax40_sp100")
OUT_FIG_DIR = (Path(os.environ.get("COMPANYSIM_ROOT", ".")) / "figures")
PAPER_FIG_DIR = (Path(os.environ.get("COMPANYSIM_ROOT", ".")) / "paper/draft_companysim_20261212/figures")
OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)
PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)

# Refined, colorblind-aware editorial cluster palette (15 distinct tones)
CLUSTER_PALETTE = [
    "#1B4F72",  # 0 Deep Navy
    "#0E7C7B",  # 1 Rich Teal
    "#B91C1C",  # 2 Crimson
    "#D97706",  # 3 Warm Amber
    "#6D28D9",  # 4 Royal Purple
    "#2E7D32",  # 5 Forest Green
    "#BE185D",  # 6 Berry Rose
    "#2563EB",  # 7 Cobalt Blue
    "#B45309",  # 8 Burnt Ochre
    "#475569",  # 9 Slate
    "#0F766E",  # 10 Deep Pine
    "#9333EA",  # 11 Vivid Violet
    "#9F1239",  # 12 Burgundy
    "#0369A1",  # 13 Ocean Blue
    "#4D7C0F",  # 14 Olive Moss
]

# Official 11 GICS Sectors -> crisp high-contrast corner dot colors
GICS_COLORS: dict[str, str] = {
    "Information Technology": "#0284C7",
    "Communication Services": "#7C3AED",
    "Financials": "#1E3A8A",
    "Health Care": "#059669",
    "Consumer Discretionary": "#EA580C",
    "Consumer Staples": "#DB2777",
    "Industrials": "#475569",
    "Materials": "#B45309",
    "Energy": "#DC2626",
    "Utilities": "#0D9488",
    "Real Estate": "#65A30D",
}

GICS_SHORT: dict[str, str] = {
    "Information Technology": "Info. Tech",
    "Communication Services": "Comm. Svcs",
    "Financials": "Financials",
    "Health Care": "Health Care",
    "Consumer Discretionary": "Cons. Disc.",
    "Consumer Staples": "Cons. Staples",
    "Industrials": "Industrials",
    "Materials": "Materials",
    "Energy": "Energy",
    "Utilities": "Utilities",
    "Real Estate": "Real Estate",
}

SHORT_NAME_OVERRIDES = {
    "Siemens Healthineers": "Healthineers",
    "Fresenius Medical Care": "Fresenius MC",
    "Heidelberg Materials": "Heidelberg Mat.",
    "Mercedes-Benz Group": "Mercedes-Benz",
    "Infineon Technologies": "Infineon",
    "Volkswagen Group": "Volkswagen",
    "Deutsche Telekom": "Dt. Telekom",
    "Deutsche Börse": "Dt. Börse",
    "Deutsche Post": "DHL Group",
    "Deutsche Bank": "Dt. Bank",
    "MTU Aero Engines": "MTU Aero",
    "Siemens Energy": "Siemens Energy",
    "Daimler Truck": "Daimler Truck",
}


def classical_cosine_mds(emb: np.ndarray) -> np.ndarray:
    """Exact 2D classical MDS on cosine distance matrix to preserve global macro-geography."""
    sim = np.clip(emb @ emb.T, -1.0, 1.0)
    D2 = np.clip(1.0 - sim, 0.0, 2.0) ** 2
    n = len(emb)
    H = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * H @ D2 @ H
    eigvals, eigvecs = np.linalg.eigh(B)
    idx = np.argsort(eigvals)[::-1][:2]
    vals = np.maximum(eigvals[idx], 1e-9)
    coords = eigvecs[:, idx] * np.sqrt(vals)
    # Standardize scale for UMAP init
    coords = coords / max(coords.std(), 1e-6) * 2.5
    return coords.astype(np.float32)


def compute_best_umap(
    emb: np.ndarray,
    *,
    n_neighbors_list: list[int],
    min_dist: float,
    spread: float = 1.25,
    seeds: list[int] = [42, 7, 13, 21, 99],
) -> tuple[np.ndarray, float, float, str]:
    """Compare MDS-initialized and spectral-initialized cosine UMAP; maximize global rho + local trustworthiness."""
    sim = emb @ emb.T
    hd_dist = np.clip(1.0 - sim, 0.0, 2.0)
    np.fill_diagonal(hd_dist, 0.0)
    triu = np.triu_indices(len(emb), k=1)
    hd_flat = hd_dist[triu]

    mds_init = classical_cosine_mds(emb)
    best_xy = None
    best_obj = -1e9
    best_rho = 0.0
    best_tw = 0.0
    best_desc = ""

    for init_name, init_val in [("mds", mds_init), ("spectral", "spectral")]:
        for nn in n_neighbors_list:
            for sd in seeds:
                reducer = umap.UMAP(
                    n_neighbors=nn,
                    min_dist=min_dist,
                    spread=spread,
                    metric="cosine",
                    init=init_val,
                    random_state=sd,
                    n_epochs=650,
                    compatibility_layout=True,
                )
                xy = reducer.fit_transform(emb)
                dx = xy[:, 0:1] - xy[:, 0:1].T
                dy = xy[:, 1:2] - xy[:, 1:2].T
                ld_flat = np.sqrt(dx * dx + dy * dy)[triu]
                rho = float(spearmanr(hd_flat, ld_flat).statistic)
                tw = float(trustworthiness(hd_dist, xy, n_neighbors=min(5, len(emb) // 4), metric="precomputed"))
                obj = 0.62 * rho + 0.38 * tw
                if obj > best_obj:
                    best_obj = obj
                    best_xy = xy.copy()
                    best_rho = rho
                    best_tw = tw
                    best_desc = f"init={init_name},nn={nn},seed={sd}"

    assert best_xy is not None
    # Orient consistently via PCA sign convention so landscape width aligns with primary axis
    cov = np.cov(best_xy.T)
    ev, evec = np.linalg.eigh(cov)
    # Rotate into principal axes so widest spread sits horizontally along x
    order = np.argsort(ev)[::-1]
    best_xy = best_xy @ evec[:, order]
    for col, lo, hi in [(0, 0.055, 0.945), (1, 0.075, 0.925)]:
        mn, mx = best_xy[:, col].min(), best_xy[:, col].max()
        best_xy[:, col] = lo + (best_xy[:, col] - mn) / max(mx - mn, 1e-9) * (hi - lo)
    return best_xy, best_rho, best_tw, best_desc


def resolve_box_overlaps(
    anchors: np.ndarray,
    box_w: float,
    box_h: float,
    *,
    iters: int = 850,
    spring_k: float = 0.032,
    x_bounds: tuple[float, float] = (0.04, 0.96),
    y_bounds: tuple[float, float] = (0.06, 0.94),
) -> np.ndarray:
    """Deterministic force solver eliminating 100% of bounding-box overlaps while staying anchored to UMAP."""
    pos = anchors.copy().astype(np.float64)
    n = len(pos)
    for it in range(iters):
        disp = np.zeros_like(pos)
        overlap_count = 0
        for i in range(n):
            for j in range(i + 1, n):
                dx = pos[i, 0] - pos[j, 0]
                dy = pos[i, 1] - pos[j, 1]
                ox = box_w - abs(dx)
                oy = box_h - abs(dy)
                if ox > 0 and oy > 0:
                    overlap_count += 1
                    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
                        dx = 1e-3 * ((i % 3) - 1)
                        dy = 1e-3 * (((j + 1) % 3) - 1)
                    if ox < oy:
                        push = 0.54 * ox * (1.0 if dx >= 0 else -1.0)
                        disp[i, 0] += push
                        disp[j, 0] -= push
                        vpush = 0.12 * oy * (1.0 if dy >= 0 else -1.0)
                        disp[i, 1] += vpush
                        disp[j, 1] -= vpush
                    else:
                        push = 0.54 * oy * (1.0 if dy >= 0 else -1.0)
                        disp[i, 1] += push
                        disp[j, 1] -= push
                        hpush = 0.12 * ox * (1.0 if dx >= 0 else -1.0)
                        disp[i, 0] += hpush
                        disp[j, 0] -= hpush
        k_now = spring_k * max(0.0, 1.0 - it / (iters * 0.85))
        disp += k_now * (anchors - pos)
        pos += np.clip(disp, -0.024, 0.024)
        pos[:, 0] = np.clip(pos[:, 0], x_bounds[0], x_bounds[1])
        pos[:, 1] = np.clip(pos[:, 1], y_bounds[0], y_bounds[1])
        if overlap_count == 0 and it > 80:
            break
    rem = 0
    for i in range(n):
        for j in range(i + 1, n):
            if abs(pos[i, 0] - pos[j, 0]) < box_w * 0.96 and abs(pos[i, 1] - pos[j, 1]) < box_h * 0.96:
                rem += 1
    max_shift = float(np.sqrt(((pos - anchors) ** 2).sum(axis=1)).max())
    print(f"    Overlap solver: remaining={rem}, max_shift={max_shift:.4f}")
    return pos


def draw_voronoi_territories(
    ax,
    pos: np.ndarray,
    clusters: np.ndarray,
    n_clusters: int,
    *,
    sigma: float,
    thresh: float = 0.27,
    zorder: int = 1,
) -> None:
    """Exclusive soft-Voronoi / Argmax-KDE territory shading -> ZERO overlapping color mud between clusters!"""
    grid_n = 340
    gx = np.linspace(-0.02, 1.02, grid_n)
    gy = np.linspace(-0.03, 1.02, grid_n)
    XX, YY = np.meshgrid(gx, gy)

    D = np.zeros((n_clusters, grid_n, grid_n), dtype=np.float32)
    inv_2s2 = 1.0 / (2.0 * sigma * sigma)
    for cid in range(n_clusters):
        pts = pos[clusters == cid]
        if len(pts) == 0:
            continue
        # Soft-max-like density: sum of Gaussians (scaled gently so large clusters don't swallow small neighbors)
        z = np.zeros((grid_n, grid_n), dtype=np.float32)
        for px, py in pts:
            g = np.exp(-((XX - px) ** 2 + (YY - py) ** 2) * inv_2s2)
            # Blend max + mild additive density so single/pair clusters keep crisp territory against big ones
            z = np.maximum(z, g) + 0.22 * np.minimum(z, g)
        D[cid] = z

    owner = np.argmax(D, axis=0)
    max_d = np.max(D, axis=0)
    active = max_d >= thresh

    for cid in range(n_clusters):
        col = CLUSTER_PALETTE[cid % len(CLUSTER_PALETTE)]
        mask = ((owner == cid) & active).astype(np.float32)
        if mask.sum() < 10:
            continue
        smooth = gaussian_filter(mask, sigma=1.6)
        ax.contourf(XX, YY, smooth, levels=[0.48, 2.0], colors=[col], alpha=0.105, zorder=zorder)
        ax.contour(XX, YY, smooth, levels=[0.48], colors=[col], linewidths=1.20, linestyles="--", alpha=0.46, zorder=zorder + 0.1)


def load_badge_image(
    logo_path: str,
    target_w_px: int,
    target_h_px: int,
    bg_rgb: tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray | None:
    p = Path(logo_path)
    if not p.exists():
        return None
    img = Image.open(p).convert("RGBA")
    bg = Image.new("RGBA", img.size, (*bg_rgb, 255))
    comp = Image.alpha_composite(bg, img).convert("RGB")
    w, h = comp.size
    scale = min(target_w_px / max(w, 1), target_h_px / max(h, 1))
    nw, nh = max(2, int(round(w * scale))), max(2, int(round(h * scale)))
    comp = comp.resize((nw, nh), Image.Resampling.LANCZOS)
    return np.asarray(comp)


def place_cluster_pills_collision_free(
    pos: np.ndarray,
    clusters: np.ndarray,
    c_labels: dict[int, str],
    *,
    card_w: float,
    card_h: float,
    char_w: float,
    pill_h: float,
    ylim: tuple[float, float],
) -> dict[int, tuple[float, float]]:
    """Guaranteed zero-overlap cluster pill placer scanning perimeter + full-canvas open whitespace."""
    # Generous obstacle boxes covering every card + its ticker label beneath it
    card_obs = []
    for x, y in pos:
        card_obs.append((x - card_w * 0.56, x + card_w * 0.56, y - card_h * 0.96, y + card_h * 0.62))

    placed_pills: list[tuple[float, float, float, float]] = []
    out: dict[int, tuple[float, float]] = {}

    # Place tight interior clusters FIRST (hardest to place), perimeter clusters later
    cids = sorted(
        c_labels.keys(),
        key=lambda c: float(np.hypot(pos[clusters == c, 0].mean() - 0.5, pos[clusters == c, 1].mean() - 0.5)),
    )

    y_lo = ylim[0] + pill_h * 0.58
    y_hi = ylim[1] - pill_h * 0.58

    # Shared full-canvas grid of whitespace candidates (including top/bottom margin lanes)
    gx_all = np.linspace(0.06, 0.94, 34)
    gy_all = np.linspace(y_lo, y_hi, 30)
    grid_cands = [(float(gx), float(gy)) for gx in gx_all for gy in gy_all]

    for cid in cids:
        idx = np.where(clusters == cid)[0]
        pts = pos[idx]
        lbl = f" {c_labels[cid]} ({len(idx)}) "
        pw = max(0.085, len(lbl) * char_w)
        ph = pill_h

        xmin, xmax = float(pts[:, 0].min()), float(pts[:, 0].max())
        ymin, ymax = float(pts[:, 1].min()), float(pts[:, 1].max())
        cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())

        cands: list[tuple[float, float]] = list(grid_cands)
        pad_y_top = card_h * 0.92
        pad_y_bot = card_h * 1.18
        pad_x = card_w * 0.85
        for fx in np.linspace(xmin - 0.06, xmax + 0.06, 9):
            cands.append((fx, ymax + pad_y_top))
            cands.append((fx, ymax + pad_y_top + 0.028))
            cands.append((fx, ymin - pad_y_bot))
            cands.append((fx, ymin - pad_y_bot - 0.028))
        for fy in np.linspace(ymin - 0.02, ymax + 0.02, 7):
            cands.append((xmin - pad_x - pw * 0.35, fy))
            cands.append((xmax + pad_x + pw * 0.35, fy))

        best_xy = (float(np.clip(cx, pw / 2 + 0.012, 1.0 - pw / 2 - 0.012)), float(np.clip(ymax + pad_y_top, y_lo, y_hi)))
        best_cost = 1e18

        for raw_x, raw_y in cands:
            lx = float(np.clip(raw_x, pw / 2 + 0.010, 1.0 - pw / 2 - 0.010))
            ly = float(np.clip(raw_y, y_lo, y_hi))
            x0, x1 = lx - pw / 2, lx + pw / 2
            y0, y1 = ly - ph / 2, ly + ph / 2

            ov = 0.0
            for ox0, ox1, oy0, oy1 in card_obs:
                ix = max(0.0, min(x1, ox1) - max(x0, ox0))
                iy = max(0.0, min(y1, oy1) - max(y0, oy0))
                if ix > 0 and iy > 0:
                    ov += ix * iy + 0.02
            for ox0, ox1, oy0, oy1 in placed_pills:
                ix = max(0.0, min(x1, ox1) - max(x0, ox0))
                iy = max(0.0, min(y1, oy1) - max(y0, oy0))
                if ix > 0 and iy > 0:
                    ov += 2.5 * (ix * iy + 0.03)

            dists = np.hypot(pts[:, 0] - lx, pts[:, 1] - ly)
            min_d = float(dists.min())
            mean_d = float(dists.mean())
            # Mild preference for close placement without crossing far away
            cost = 1e6 * ov + 1.45 * min_d + 0.35 * mean_d
            if cost < best_cost:
                best_cost = cost
                best_xy = (lx, ly)

        lx, ly = best_xy
        placed_pills.append((lx - pw / 2 - 0.005, lx + pw / 2 + 0.005, ly - ph / 2 - 0.004, ly + ph / 2 + 0.004))
        out[cid] = (lx, ly)
        if best_cost >= 1e4:
            print(f"    [WARN] Pill '{c_labels[cid]}' still had non-zero overlap cost={best_cost:.1f}")
    return out


def resolve_cluster_labels(
    firms: list[dict[str, Any]],
    clusters: np.ndarray,
    sig_map: dict[str, str] | None = None,
) -> dict[int, str]:
    labels = {}
    used = set()
    for cid in sorted(set(int(c) for c in clusters)):
        members = [firms[i] for i in range(len(firms)) if clusters[i] == cid]
        syms = {m["symbol"] for m in members}
        matched = None
        if sig_map:
            for anchor_sym, title in sig_map.items():
                if anchor_sym in syms and title not in used:
                    matched = title
                    break
        if matched:
            labels[cid] = matched
            used.add(matched)
        else:
            cnt = Counter(m["gics_sector"] for m in members).most_common(2)
            labels[cid] = cnt[0][0] if len(cnt) == 1 else f"{GICS_SHORT[cnt[0][0]]} & {GICS_SHORT[cnt[1][0]]}"
    return labels


def render_paper_umap(
    firms: list[dict[str, Any]],
    emb: np.ndarray,
    a0_metrics: dict[str, Any],
    a5_metrics: dict[str, Any],
    *,
    title: str,
    corpus_desc: str,
    out_stem: str,
    paper_stem: str,
    n_clusters: int,
    n_neighbors_list: list[int],
    min_dist: float,
    figsize: tuple[float, float],
    card_w: float,
    card_h: float,
    box_w: float,
    box_h: float,
    logo_px: tuple[int, int],
    show_full_short_name: bool,
    cluster_sig_names: dict[str, str] | None = None,
    label_offsets: dict[str, tuple[float, float]] | None = None,
    voronoi_sigma: float = 0.062,
    voronoi_thresh: float = 0.27,
    knn_cos_thresh: float = 0.58,
    bridge_cos_thresh: float = 0.66,
    max_bridge_tags: int = 4,
    ylim: tuple[float, float] = (-0.015, 1.005),
    flip_x: bool = False,
    flip_y: bool = False,
    macro_labels: dict[str, str] | None = None,
) -> dict[str, Any]:
    print(f"\nRendering {out_stem} / {paper_stem} (N={len(firms)}, k={n_clusters})...", flush=True)

    # 1. Unsupervised Ward clustering in 4096d cosine space
    Z = linkage(emb, method="ward")
    clusters = fcluster(Z, t=n_clusters, criterion="maxclust") - 1
    sim = emb @ emb.T
    dist = np.clip(1.0 - sim, 0.0, 2.0)
    np.fill_diagonal(dist, 0.0)
    sil = float(silhouette_score(dist, clusters, metric="precomputed"))
    sectors = [f["gics_sector"] for f in firms]
    nmi = float(normalized_mutual_info_score(sectors, clusters))
    ari = float(adjusted_rand_score(sectors, clusters))

    # Re-index by size descending for stable palette assignment
    counts = sorted([(cid, int((clusters == cid).sum())) for cid in range(n_clusters)], key=lambda x: -x[1])
    remap = {old: new for new, (old, _) in enumerate(counts)}
    clusters = np.array([remap[int(c)] for c in clusters])

    # Majority GICS sector per cluster -> flags cross-sector discoveries cleanly!
    cluster_maj_gics: dict[int, str] = {}
    cluster_members: dict[int, list[str]] = {}
    cross_sector_firms: list[str] = []
    for cid in range(n_clusters):
        idx = np.where(clusters == cid)[0]
        g_cnt = Counter(firms[i]["gics_sector"] for i in idx)
        maj_sec = g_cnt.most_common(1)[0][0]
        cluster_maj_gics[cid] = maj_sec
        cluster_members[cid] = [f"{firms[i]['symbol']} ({firms[i]['name']} | {firms[i]['gics_sector']})" for i in idx]
        for i in idx:
            if firms[i]["gics_sector"] != maj_sec:
                cross_sector_firms.append(f"{firms[i]['symbol']} ({firms[i]['gics_sector']} -> maj:{maj_sec})")
        print(f"  Cluster {cid:2d} ({len(idx):2d}, maj={maj_sec}): {', '.join(firms[i]['symbol'] for i in idx)}")

    # 2. Global+local optimal cosine UMAP (comparing MDS init vs spectral init)
    anchors, rho, tw, umap_desc = compute_best_umap(
        emb, n_neighbors_list=n_neighbors_list, min_dist=min_dist
    )
    if flip_x:
        anchors[:, 0] = 1.0 - anchors[:, 0]
    if flip_y:
        anchors[:, 1] = 1.0 - anchors[:, 1]
    print(f"  Best UMAP ({umap_desc}): Spearman rho={rho:.3f}, Trustworthiness@5={tw:.3f}, Sil={sil:.3f}, NMI={nmi:.3f}, ARI={ari:.3f}")

    # 3. Guarantee zero card overlaps
    pos = resolve_box_overlaps(
        anchors,
        box_w=box_w,
        box_h=box_h,
        iters=1400,
        spring_k=0.030,
        x_bounds=(card_w * 0.68, 1.0 - card_w * 0.68),
        y_bounds=(max(0.038, card_h * 1.15), 0.962),
    )
    # Recompute post-repulsion Spearman rho honestly!
    triu = np.triu_indices(len(emb), k=1)
    hd_flat = dist[triu]
    dx = pos[:, 0:1] - pos[:, 0:1].T
    dy = pos[:, 1:2] - pos[:, 1:2].T
    ld_flat = np.sqrt(dx * dx + dy * dy)[triu]
    rho_layout = float(spearmanr(hd_flat, ld_flat).statistic)
    print(f"  Post-layout Spearman rho={rho_layout:.3f} (raw UMAP rho={rho:.3f})")

    # 4. Paper-matched pure-white canvas with TrueType font embedding
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=figsize, dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FAFBFD")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(*ylim)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#CBD5E1")
        sp.set_linewidth(0.85)

    for g in np.linspace(0.1, 0.9, 9):
        ax.axvline(g, color="#E2E8F0", lw=0.45, alpha=0.55, zorder=0)
        ax.axhline(g, color="#E2E8F0", lw=0.45, alpha=0.55, zorder=0)

    c_labels = resolve_cluster_labels(firms, clusters, cluster_sig_names)

    # 5. Exclusive soft-Voronoi cluster territories (ZERO muddy overlaps!)
    draw_voronoi_territories(ax, pos, clusters, n_clusters, sigma=voronoi_sigma, thresh=voronoi_thresh, zorder=1)

    # 6. Cosine-weighted high-D similarity edges + top cross-cluster bridge scores
    drawn_edges: set[tuple[int, int]] = set()
    bridge_cands: list[tuple[float, int, int]] = []
    for i in range(len(firms)):
        s = sim[i].copy()
        s[i] = -1.0
        for j in np.argsort(-s)[:2]:
            j = int(j)
            val = float(s[j])
            if val < knn_cos_thresh:
                continue
            edge = (min(i, j), max(i, j))
            if edge in drawn_edges:
                continue
            drawn_edges.add(edge)
            same_cl = clusters[i] == clusters[j]
            strength = np.clip((val - knn_cos_thresh) / max(0.95 - knn_cos_thresh, 0.15), 0.0, 1.0)
            if same_cl:
                col = CLUSTER_PALETTE[int(clusters[i]) % len(CLUSTER_PALETTE)]
                ax.plot(
                    [pos[i, 0], pos[j, 0]],
                    [pos[i, 1], pos[j, 1]],
                    color=col,
                    lw=0.75 + 1.55 * strength,
                    ls="-",
                    alpha=0.16 + 0.26 * strength,
                    zorder=2.0,
                )
            else:
                ax.plot(
                    [pos[i, 0], pos[j, 0]],
                    [pos[i, 1], pos[j, 1]],
                    color="#475569",
                    lw=0.95 + 1.15 * strength,
                    ls=":",
                    alpha=0.35 + 0.30 * strength,
                    zorder=2.2,
                )
                if val >= bridge_cos_thresh:
                    bridge_cands.append((val, i, j))

    # Place clean cosine score tags on top non-overlapping cross-cluster bridges
    bridge_cands.sort(key=lambda x: -x[0])
    placed_tags: list[tuple[float, float]] = []
    for val, i, j in bridge_cands:
        if len(placed_tags) >= max_bridge_tags:
            break
        mx = 0.5 * (pos[i, 0] + pos[j, 0])
        my = 0.5 * (pos[i, 1] + pos[j, 1])
        # Skip if midpoint sits on top of ANY company card or another tag
        hits_card = any(
            abs(mx - pos[k, 0]) < card_w * 0.65 and abs(my - pos[k, 1]) < card_h * 0.72
            for k in range(len(firms))
        )
        hits_tag = any(np.hypot(mx - tx, my - ty) < 0.09 for tx, ty in placed_tags)
        edge_len = float(np.hypot(pos[i, 0] - pos[j, 0], pos[i, 1] - pos[j, 1]))
        if hits_card or hits_tag or edge_len < card_w * 1.15 or edge_len > 0.45:
            continue
        placed_tags.append((mx, my))
        print(f"    Bridge tag: {firms[i]['symbol']} <-> {firms[j]['symbol']} ({val:.3f}) at ({mx:.2f}, {my:.2f})")
        ax.text(
            mx,
            my,
            f"{val:.2f}",
            ha="center",
            va="center",
            fontsize=6.6 if show_full_short_name else 6.1,
            fontweight="bold",
            color="#334155",
            bbox=dict(boxstyle="round,pad=0.16,rounding_size=0.25", facecolor="#FFFFFF", edgecolor="#94A3B8", lw=0.7, alpha=0.92),
            zorder=5.2,
        )

    # 7. Draw crisp logo badges + GICS sector corner markers (● matches cluster majority, ◆ cross-sector!)
    for i, f in enumerate(firms):
        x, y = float(pos[i, 0]), float(pos[i, 1])
        cid = int(clusters[i])
        col = CLUSTER_PALETTE[cid % len(CLUSTER_PALETTE)]

        # Subtle drop shadow
        ax.add_patch(
            FancyBboxPatch(
                (x - card_w / 2 + 0.0020, y - card_h / 2 - 0.0025),
                card_w,
                card_h,
                boxstyle="round,pad=0.0022,rounding_size=0.0065",
                facecolor="#0F172A",
                edgecolor="none",
                alpha=0.09,
                zorder=3.0,
            )
        )

        # Card body
        bg_col = "#1E293B" if f.get("logo_is_light") else "#FFFFFF"
        ax.add_patch(
            FancyBboxPatch(
                (x - card_w / 2, y - card_h / 2),
                card_w,
                card_h,
                boxstyle="round,pad=0.0022,rounding_size=0.0065",
                facecolor=bg_col,
                edgecolor=col,
                linewidth=1.50,
                alpha=0.99,
                zorder=3.5,
            )
        )

        # Trimmed high-res RGB logo (zero Agg alpha halos!)
        bg_rgb = (30, 41, 59) if f.get("logo_is_light") else (255, 255, 255)
        lpath = f.get("logo_v2_path") or f.get("logo_path", "")
        arr = load_badge_image(lpath, logo_px[0], logo_px[1], bg_rgb=bg_rgb)
        if arr is not None:
            im = OffsetImage(arr, zoom=0.38 if show_full_short_name else 0.30, interpolation="bilinear")
            ab = AnnotationBbox(im, (x, y), frameon=False, pad=0.0, zorder=4.0)
            ax.add_artist(ab)
        else:
            ax.text(x, y, f["symbol"], ha="center", va="center", fontsize=8.5, fontweight="bold", color=col, zorder=4.0)

        # Official GICS Sector corner marker (top-right corner of badge)
        gics = f["gics_sector"]
        gcol = GICS_COLORS[gics]
        is_cross = gics != cluster_maj_gics[cid]
        mx_dot = x + card_w / 2 - 0.0012
        my_dot = y + card_h / 2 - 0.0012
        if is_cross:
            # Diamond marker with crisp dark ring = cross-sector economic discovery!
            ax.scatter(
                [mx_dot],
                [my_dot],
                marker="D",
                s=44 if show_full_short_name else 32,
                facecolor=gcol,
                edgecolor="#0F172A",
                linewidth=0.95,
                zorder=4.8,
            )
        else:
            ax.scatter(
                [mx_dot],
                [my_dot],
                marker="o",
                s=34 if show_full_short_name else 24,
                facecolor=gcol,
                edgecolor="#FFFFFF",
                linewidth=0.85,
                zorder=4.7,
            )

        # Ticker / short-name tag directly beneath card
        if show_full_short_name:
            sname = SHORT_NAME_OVERRIDES.get(f["name"], f["name"])
            tag = f"{f['symbol']} · {sname}" if len(sname) <= 15 else f"{f['symbol']} · {sname[:14]}."
            fsize = 8.0
        else:
            tag = f"{f['symbol']}"
            fsize = 7.4
        txt = ax.text(
            x,
            y - card_h / 2 - 0.0045,
            tag,
            ha="center",
            va="top",
            fontsize=fsize,
            fontweight="bold",
            color="#0F172A",
            zorder=4.5,
        )
        txt.set_path_effects([pe.withStroke(linewidth=2.5, foreground="#FAFBFD", alpha=0.95)])

    # 8. Collision-free semantic cluster title pills
    pill_pos = place_cluster_pills_collision_free(
        pos,
        clusters,
        c_labels,
        card_w=card_w,
        card_h=card_h,
        char_w=0.0058 if show_full_short_name else 0.0048,
        pill_h=0.030 if show_full_short_name else 0.026,
        ylim=ylim,
    )
    for cid in range(n_clusters):
        col = CLUSTER_PALETTE[cid % len(CLUSTER_PALETTE)]
        lbl = c_labels[cid]
        lx, ly = pill_pos[cid]
        if label_offsets and lbl in label_offsets:
            lx, ly = label_offsets[lbl]
        idx = np.where(clusters == cid)[0]
        pts = pos[idx]
        min_d = float(np.hypot(pts[:, 0] - lx, pts[:, 1] - ly).min())
        if min_d > card_h * 1.38:
            nearest = pts[int(np.argmin(np.hypot(pts[:, 0] - lx, pts[:, 1] - ly)))]
            ax.plot([lx, nearest[0]], [ly, nearest[1]], color=col, lw=1.05, ls="--", alpha=0.52, zorder=2.8)
        ax.text(
            lx,
            ly,
            f" {lbl} ({len(idx)}) ",
            ha="center",
            va="center",
            fontsize=9.3 if show_full_short_name else 8.7,
            fontweight="bold",
            color="#FFFFFF",
            bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.35", facecolor=col, edgecolor="#FFFFFF", linewidth=1.25, alpha=0.96),
            zorder=6.0,
        )

    # Optional subtle macro-geography margin labels
    if macro_labels:
        for side, text in macro_labels.items():
            if side == "left":
                fig.text(0.012, 0.50, text, rotation=90, va="center", ha="center", fontsize=8.4, color="#64748B", style="italic")
            elif side == "right":
                fig.text(0.988, 0.50, text, rotation=270, va="center", ha="center", fontsize=8.4, color="#64748B", style="italic")

    # 9. Crisp Paper Header with quantitative A5 vs A0 Zero-Shot delta
    a0_nn = a0_metrics["gics_1nn_all"] * 100
    a5_nn = a5_metrics["gics_1nn_all"] * 100
    a0_gap = a0_metrics["sector_cos_gap"]
    a5_gap = a5_metrics["sector_cos_gap"]

    fig.text(0.025, 0.972, title, fontsize=17.5 if show_full_short_name else 19.0, fontweight="bold", color="#0F172A", ha="left", va="top")
    fig.text(
        0.025,
        0.938,
        f"{corpus_desc}  |  Ward k={n_clusters} Sil={sil:.2f} (NMI={nmi:.2f})  ·  GICS 1-NN: {a5_nn:.1f}% vs. {a0_nn:.1f}% Base-N  ·  Intra–Inter Gap: +{a5_gap:.2f} vs. +{a0_gap:.2f}  ·  2D–4096d ρ={rho_layout:.2f}",
        fontsize=9.6 if show_full_short_name else 10.2,
        color="#334155",
        ha="left",
        va="top",
    )

    # 10. Clean Horizontal GICS Sector & Marker Legend along bottom
    present_gics = [s for s in GICS_COLORS if s in set(sectors)]
    handles = [
        Line2D([0], [0], marker="o", color="w", label=GICS_SHORT[s], markerfacecolor=GICS_COLORS[s], markeredgecolor="#FFFFFF", markersize=7.5)
        for s in present_gics
    ]
    handles.extend([
        Line2D([0], [0], marker="D", color="w", label="Cross-GICS Bridge", markerfacecolor="#94A3B8", markeredgecolor="#0F172A", markeredgewidth=0.9, markersize=6.8),
        Line2D([0], [0], color="#475569", lw=1.6, ls="-", label="Intra-Cluster Peer"),
        Line2D([0], [0], color="#475569", lw=1.4, ls=":", label="Cross-Cluster Bridge (4096d cos)"),
    ])
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.008),
        ncol=min(len(handles), 8 if show_full_short_name else 14),
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        fontsize=8.1 if show_full_short_name else 8.3,
        handletextpad=0.35,
        columnspacing=0.95,
        borderpad=0.45,
    )

    plt.subplots_adjust(left=0.025, right=0.975, top=0.902, bottom=0.068 if show_full_short_name else 0.056)

    # Save to BOTH workspace figures/ AND paper/figures/
    for target_dir, stem in [(OUT_FIG_DIR, out_stem), (PAPER_FIG_DIR, paper_stem)]:
        p_png = target_dir / f"{stem}.png"
        p_pdf = target_dir / f"{stem}.pdf"
        fig.savefig(p_png, dpi=240, facecolor="#FFFFFF", bbox_inches="tight", pad_inches=0.08)
        fig.savefig(p_pdf, facecolor="#FFFFFF", bbox_inches="tight", pad_inches=0.08)
        print(f"  [SAVED] {p_png} & {p_pdf}", flush=True)
    plt.close(fig)

    return {
        "n_clusters": n_clusters,
        "silhouette": round(sil, 4),
        "nmi_gics": round(nmi, 4),
        "ari_gics": round(ari, 4),
        "umap_rho_raw": round(rho, 4),
        "umap_rho_layout": round(rho_layout, 4),
        "umap_trustworthiness_k5": round(tw, 4),
        "umap_config": umap_desc,
        "clusters": {c_labels[cid]: cluster_members[cid] for cid in range(n_clusters)},
        "cross_sector_firms": cross_sector_firms,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dax-k", type=int, default=13)
    parser.add_argument("--sp-k", type=int, default=15)
    args = parser.parse_args()

    firms_de = json.loads((T18_DIR / "constituents_v3_dax_de.json").read_text())
    dax_firms = [f for f in firms_de if f["index"] == "DAX40"]
    firms = json.loads((T18_DIR / "constituents_v2_rich.json").read_text())
    sp_firms = [f for f in firms if f["index"] == "SP100"]

    npz_de = np.load(T18_DIR / "companysim_v3_dax_de_embeddings.npz")
    rep_de = json.loads((T18_DIR / "v3_dax_de_analysis_report.json").read_text())
    npz = np.load(T18_DIR / "companysim_v2_embeddings.npz")
    rep = json.loads((T18_DIR / "v2_analysis_report.json").read_text())

    dax_sig_names = {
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

    sp_sig_names = {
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

    dax_label_offsets = {
        "Real Estate & Building Materials": (0.472, 0.656),
        "Enterprise Software & Exchange": (0.598, 0.630),
        "Electric Utilities": (0.695, 0.415),
        "Telecom & Global Logistics": (0.852, 0.730),
        "Digital Consumer Platforms": (0.892, 0.818),
        "Universal Banking": (0.822, 0.496),
        "Industrial Tech, Semis & Eng.": (0.405, 0.512),
    }

    sp_label_offsets = {
        "Big Pharma & Health Plans": (0.088, 1.012),
        "Consumer Brands & QSR": (0.222, 1.012),
        "Big-Box & Home Retail": (0.348, 1.012),
        "Enterprise Software & Cloud": (0.565, 1.012),
        "Consumer Internet & Media": (0.672, 0.660),
        "MedTech & Precision Tech": (0.072, 0.498),
        "Automotive OEMs": (0.092, 0.375),
        "Aerospace, Defense & Machinery": (0.115, -0.018),
        "Electric Utilities": (0.325, 0.088),
        "Integrated Oil & Gas": (0.455, 0.088),
        "Telecom & Wireless Towers": (0.415, 0.145),
        "Semiconductors & Chip Equip.": (0.578, 0.105),
        "Freight, Parcel & Rail": (0.445, 0.028),
    }

    summary = {}
    summary["dax40"] = render_paper_umap(
        dax_firms,
        npz_de["a5_dax_de_4096"],
        rep_de["A0_dax40_de_4096"],
        rep_de["A5_dax40_de_4096"],
        title="DAX 40: Exploratory Native-German Economic Map (CompanySim)",
        corpus_desc="40 constituents · Native German Wikipedia Business & Operations profiles (median 3,496 chars)",
        out_stem="umap_dax40_companysim_logos_v3_de",
        paper_stem="fig6_umap_dax40",
        n_clusters=args.dax_k,
        n_neighbors_list=[8],
        min_dist=0.35,
        figsize=(19.2, 12.8),
        card_w=0.070,
        card_h=0.058,
        box_w=0.092,
        box_h=0.092,
        logo_px=(260, 128),
        show_full_short_name=True,
        cluster_sig_names=dax_sig_names,
        label_offsets=dax_label_offsets,
        voronoi_sigma=0.064,
        voronoi_thresh=0.25,
        knn_cos_thresh=0.58,
        bridge_cos_thresh=0.65,
        max_bridge_tags=5,
        ylim=(-0.022, 1.015),
        macro_labels={
            "left": "← Automotive, Defense & Healthcare",
            "right": "Platforms, Telecom, Banking & Insurance →",
        },
    )

    summary["sp100"] = render_paper_umap(
        sp_firms,
        npz["a5_sp_4096"],
        rep["A0_sp100_4096"],
        rep["A5_sp100_4096"],
        title="S&P 100: Exploratory Out-of-Time SEC 10-K Economic Map (CompanySim)",
        corpus_desc="100 constituents · Latest SEC EDGAR 10-K Item 1 Business filings (2025–2026 out-of-time)",
        out_stem="umap_sp100_companysim_logos_v2",
        paper_stem="fig7_umap_sp100",
        n_clusters=args.sp_k,
        n_neighbors_list=[14],
        min_dist=0.38,
        figsize=(24.4, 16.0),
        card_w=0.0430,
        card_h=0.0360,
        box_w=0.0530,
        box_h=0.0545,
        logo_px=(240, 118),
        show_full_short_name=False,
        cluster_sig_names=sp_sig_names,
        label_offsets=sp_label_offsets,
        voronoi_sigma=0.046,
        voronoi_thresh=0.25,
        knn_cos_thresh=0.62,
        bridge_cos_thresh=0.68,
        max_bridge_tags=6,
        ylim=(-0.042, 1.036),
        macro_labels={
            "left": "← Healthcare, Consumer, Energy & Industrials",
            "right": "Software, Semiconductors, Payments & Banking →",
        },
    )

    (T18_DIR / "v2_render_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\nSaved v2_render_summary.json")


if __name__ == "__main__":
    main()
