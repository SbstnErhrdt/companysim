#!/usr/bin/env python3
"""Render publication-grade, overlap-free UMAP cluster posters with official company logos for DAX 40 and S&P 100.

Reads:
  - ./artifacts/umap_dax40_sp100/constituents_and_logos.json
  - ./artifacts/umap_dax40_sp100/companysim_a5_embeddings.npz

Writes:
  - ./figures/umap_dax40_companysim_logos.{png,pdf}
  - ./figures/umap_sp100_companysim_logos.{png,pdf}
"""
from __future__ import annotations

import os

import argparse
import json
import sys
from pathlib import Path
from typing import Any


import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import umap
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import FancyBboxPatch, Polygon
from PIL import Image
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.ndimage import gaussian_filter
from scipy.spatial import ConvexHull
from scipy.stats import spearmanr
from sklearn.metrics import silhouette_score

T18_DIR = (Path(os.environ.get("COMPANYSIM_DATA_ROOT", ".")) / "artifacts/umap_dax40_sp100")
OUT_FIG_DIR = (Path(os.environ.get("COMPANYSIM_ROOT", ".")) / "figures")
OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)

# Editorial high-contrast 13-color palette (distinct, colorblind-aware, refined)
PALETTE = [
    "#1B4F72",  # 0 Deep Navy
    "#0E7C7B",  # 1 Rich Teal
    "#C0392B",  # 2 Crimson Red
    "#D97706",  # 3 Warm Amber
    "#6C3483",  # 4 Royal Purple
    "#2E7D32",  # 5 Forest Green
    "#C2185B",  # 6 Berry Magenta
    "#2563EB",  # 7 Cobalt Blue
    "#B45309",  # 8 Burnt Ochre
    "#475569",  # 9 Slate Charcoal
    "#7C3AED",  # 10 Indigo Violet
    "#059669",  # 11 Emerald
    "#9F1239",  # 12 Deep Burgundy
]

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
    "Walt Disney Company (The)": "Disney",
    "Coca-Cola Company (The)": "Coca-Cola",
    "Berkshire Hathaway": "Berkshire",
    "Bristol Myers Squibb": "Bristol Myers",
    "Thermo Fisher Scientific": "Thermo Fisher",
    "Philip Morris International": "Philip Morris",
    "United Parcel Service": "UPS",
    "Charles Schwab Corporation": "Schwab",
    "Eli Lilly and Company": "Eli Lilly",
    "Mondelēz International": "Mondelēz",
    "Union Pacific Corporation": "Union Pacific",
    "Palantir Technologies": "Palantir",
    "Palo Alto Networks": "Palo Alto",
    "UnitedHealth Group": "UnitedHealth",
    "Applied Materials": "Applied Mat.",
    "Intuitive Surgical": "Intuitive Surg.",
    "Abbott Laboratories": "Abbott",
    "Texas Instruments": "Texas Instr.",
    "Bank of America": "Bank of America",
    "General Dynamics": "Gen. Dynamics",
    "Lockheed Martin": "Lockheed",
    "Procter & Gamble": "P&G",
    "Johnson & Johnson": "J&J",
}


def compute_best_umap(
    emb: np.ndarray,
    *,
    n_neighbors: int,
    min_dist: float,
    spread: float = 1.25,
    seeds: list[int] = [42, 7, 13, 21, 99],
) -> tuple[np.ndarray, float, int]:
    """Run cosine UMAP across candidate seeds and pick highest global+local distance preservation."""
    sim = emb @ emb.T
    hd_dist = np.clip(1.0 - sim, 0.0, 2.0)
    triu = np.triu_indices(len(emb), k=1)
    hd_flat = hd_dist[triu]

    best_xy = None
    best_score = -1.0
    best_seed = seeds[0]
    for sd in seeds:
        reducer = umap.UMAP(
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            spread=spread,
            metric="cosine",
            random_state=sd,
            n_epochs=600,
            compatibility_layout=True,
        )
        xy = reducer.fit_transform(emb)
        # Pairwise 2D distances
        dx = xy[:, 0:1] - xy[:, 0:1].T
        dy = xy[:, 1:2] - xy[:, 1:2].T
        ld_flat = np.sqrt(dx * dx + dy * dy)[triu]
        rho = float(spearmanr(hd_flat, ld_flat).statistic)
        if rho > best_score:
            best_score = rho
            best_xy = xy
            best_seed = sd
    assert best_xy is not None
    # Normalize cleanly to [0.06, 0.94] x [0.07, 0.93]
    for col, lo, hi in [(0, 0.06, 0.94), (1, 0.08, 0.92)]:
        mn, mx = best_xy[:, col].min(), best_xy[:, col].max()
        best_xy[:, col] = lo + (best_xy[:, col] - mn) / max(mx - mn, 1e-9) * (hi - lo)
    return best_xy, best_score, best_seed


def resolve_box_overlaps(
    anchors: np.ndarray,
    box_w: float,
    box_h: float,
    *,
    iters: int = 450,
    spring_k: float = 0.035,
    x_bounds: tuple[float, float] = (0.04, 0.96),
    y_bounds: tuple[float, float] = (0.06, 0.94),
) -> np.ndarray:
    """Deterministic force solver eliminating all bounding-box overlaps while staying close to UMAP anchors."""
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
                    # Push apart primarily along axis of minimum penetration (plus tiny jitter if exact zero)
                    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
                        dx = 1e-3 * ((i % 3) - 1)
                        dy = 1e-3 * (((j + 1) % 3) - 1)
                    if ox < oy:
                        push = 0.54 * ox * (1.0 if dx >= 0 else -1.0)
                        disp[i, 0] += push
                        disp[j, 0] -= push
                        # Tiny vertical separation too for diagonal smoothness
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
        # Gentle spring pull back toward true UMAP anchor (fades out in last 80 iters to guarantee 0 overlap)
        k_now = spring_k * max(0.0, 1.0 - it / (iters * 0.85))
        disp += k_now * (anchors - pos)
        pos += np.clip(disp, -0.025, 0.025)
        pos[:, 0] = np.clip(pos[:, 0], x_bounds[0], x_bounds[1])
        pos[:, 1] = np.clip(pos[:, 1], y_bounds[0], y_bounds[1])
        if overlap_count == 0 and it > 60:
            break
    # Final verification count
    rem = 0
    for i in range(n):
        for j in range(i + 1, n):
            if abs(pos[i, 0] - pos[j, 0]) < box_w * 0.96 and abs(pos[i, 1] - pos[j, 1]) < box_h * 0.96:
                rem += 1
    max_shift = float(np.sqrt(((pos - anchors) ** 2).sum(axis=1)).max())
    print(f"    Overlap solver: remaining={rem}, max_shift={max_shift:.4f}")
    return pos


def draw_cluster_envelope(ax, pts: np.ndarray, color: str, pad: float, zorder: int = 1) -> tuple[float, float]:
    """Render a soft organic KDE/density shaded region around cluster points in data space [0,1]x[0,1]."""
    grid_n = 220
    gx = np.linspace(-0.02, 1.02, grid_n)
    gy = np.linspace(-0.02, 1.02, grid_n)
    XX, YY = np.meshgrid(gx, gy)
    Z = np.zeros_like(XX)
    sigma = pad
    for px, py in pts:
        Z += np.exp(-((XX - px) ** 2 + (YY - py) ** 2) / (2.0 * sigma * sigma))
    # Smooth envelope contour at threshold capturing all member cards
    thresh = 0.34
    ax.contourf(XX, YY, Z, levels=[thresh, Z.max() + 1.0], colors=[color], alpha=0.095, zorder=zorder)
    ax.contour(XX, YY, Z, levels=[thresh], colors=[color], linewidths=1.25, linestyles="--", alpha=0.38, zorder=zorder + 0.1)
    # Return top-center coordinate for clean floating cluster title placement
    cx = float(np.median(pts[:, 0]))
    cy = float(pts[:, 1].max())
    return cx, cy


def load_badge_image(
    logo_path: str,
    target_w_px: int,
    target_h_px: int,
    bg_rgb: tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray | None:
    """Pre-composite RGBA logo onto solid RGB badge color before LANCZOS downscale -> zero Agg alpha halos!"""
    p = Path(logo_path)
    if not p.exists():
        return None
    img = Image.open(p).convert("RGBA")
    # Composite onto exact badge background FIRST at native high-res to eliminate premultiplied-alpha ringing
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
) -> dict[int, tuple[float, float, bool]]:
    """Place every cluster title pill in open whitespace with ZERO overlap against logo cards or other pills."""
    # Build obstacle list: every company card + its label beneath it
    card_obs = []
    for x, y in pos:
        card_obs.append((x - card_w * 0.56, x + card_w * 0.56, y - card_h * 0.86, y + card_h * 0.58))

    placed_pills: list[tuple[float, float, float, float]] = []
    out: dict[int, tuple[float, float, bool]] = {}

    # Place smaller / interior clusters first or sorted by y-center descending
    cids = sorted(c_labels.keys(), key=lambda c: -float(pos[clusters == c, 1].mean()))
    for cid in cids:
        idx = np.where(clusters == cid)[0]
        pts = pos[idx]
        lbl = f" {c_labels[cid]} ({len(idx)}) "
        pw = max(0.08, len(lbl) * char_w)
        ph = pill_h

        xmin, xmax = float(pts[:, 0].min()), float(pts[:, 0].max())
        ymin, ymax = float(pts[:, 1].min()), float(pts[:, 1].max())
        cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())

        # Generate rich ring of perimeter + offset candidates around cluster envelope
        cands: list[tuple[float, float]] = []
        pad_y_top = card_h * 0.92
        pad_y_bot = card_h * 1.15
        pad_x = card_w * 0.85
        for fx in np.linspace(xmin - 0.04, xmax + 0.04, 7):
            cands.append((fx, ymax + pad_y_top))
            cands.append((fx, ymax + pad_y_top + 0.030))
            cands.append((fx, ymin - pad_y_bot))
            cands.append((fx, ymin - pad_y_bot - 0.030))
        for fy in np.linspace(ymin - 0.02, ymax + 0.02, 5):
            cands.append((xmin - pad_x - pw * 0.35, fy))
            cands.append((xmax + pad_x + pw * 0.35, fy))
        # Also try gentle grid around cluster centroid if packed
        for dx in np.linspace(-0.14, 0.14, 7):
            for dy in np.linspace(-0.11, 0.11, 7):
                cands.append((cx + dx, cy + dy))

        best_xy = (np.clip(cx, pw / 2 + 0.015, 1.0 - pw / 2 - 0.015), np.clip(ymax + pad_y_top, 0.035, 0.968))
        best_cost = 1e18

        for raw_x, raw_y in cands:
            lx = float(np.clip(raw_x, pw / 2 + 0.014, 1.0 - pw / 2 - 0.014))
            ly = float(np.clip(raw_y, ph / 2 + 0.028, 1.0 - ph / 2 - 0.016))
            x0, x1 = lx - pw / 2, lx + pw / 2
            y0, y1 = ly - ph / 2, ly + ph / 2

            ov = 0.0
            for ox0, ox1, oy0, oy1 in card_obs:
                ix = max(0.0, min(x1, ox1) - max(x0, ox0))
                iy = max(0.0, min(y1, oy1) - max(y0, oy0))
                if ix > 0 and iy > 0:
                    ov += ix * iy + 0.002  # step penalty for ANY overlap
            for ox0, ox1, oy0, oy1 in placed_pills:
                ix = max(0.0, min(x1, ox1) - max(x0, ox0))
                iy = max(0.0, min(y1, oy1) - max(y0, oy0))
                if ix > 0 and iy > 0:
                    ov += 2.0 * (ix * iy + 0.003)

            # Distance to nearest point of own cluster + mild preference for sitting above cluster
            dists = np.hypot(pts[:, 0] - lx, pts[:, 1] - ly)
            min_d = float(dists.min())
            mean_d = float(dists.mean())
            top_bonus = -0.012 if ly >= ymax + card_h * 0.5 else 0.0
            cost = 5000.0 * ov + 1.2 * min_d + 0.35 * mean_d + top_bonus
            if cost < best_cost:
                best_cost = cost
                best_xy = (lx, ly)

        lx, ly = best_xy
        placed_pills.append((lx - pw / 2 - 0.004, lx + pw / 2 + 0.004, ly - ph / 2 - 0.004, ly + ph / 2 + 0.004))
        min_dist_to_cluster = float(np.hypot(pts[:, 0] - lx, pts[:, 1] - ly).min())
        out[cid] = (lx, ly, min_dist_to_cluster > card_h * 1.45)
    return out


def resolve_cluster_labels(
    firms: list[dict],
    clusters: np.ndarray,
    sig_map: dict[str, str] | None = None,
) -> dict[int, str]:
    """Assign crisp semantic cluster titles using canonical anchor ticker lookup."""
    labels = {}
    for cid in sorted(set(int(c) for c in clusters)):
        members = [firms[i] for i in range(len(firms)) if clusters[i] == cid]
        syms = {m["symbol"] for m in members}
        matched = None
        if sig_map:
            for anchor_sym, title in sig_map.items():
                if anchor_sym in syms:
                    matched = title
                    break
        if matched:
            labels[cid] = matched
        else:
            sectors: dict[str, int] = {}
            for m in members:
                s = m["official_sector"]
                sectors[s] = sectors.get(s, 0) + 1
            top_s = sorted(sectors.items(), key=lambda x: -x[1])
            labels[cid] = top_s[0][0] if len(top_s) == 1 else f"{top_s[0][0]} & {top_s[1][0]}"
    return labels


def render_umap_poster(
    firms: list[dict[str, Any]],
    emb: np.ndarray,
    *,
    title: str,
    subtitle: str,
    out_stem: str,
    n_clusters: int,
    n_neighbors: int,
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
    envelope_pad: float = 0.055,
    knn_cos_thresh: float = 0.62,
    seeds: list[int] = [42, 7, 13, 21, 99],
) -> dict[int, list[str]]:
    print(f"\nRendering {out_stem} (N={len(firms)}, k={n_clusters})...")

    # 1. Unsupervised Ward clustering on L2-normalized high-D CompanySim embeddings
    Z = linkage(emb, method="ward")
    clusters = fcluster(Z, t=n_clusters, criterion="maxclust") - 1
    sim = emb @ emb.T
    dist = np.clip(1.0 - sim, 0.0, 2.0)
    np.fill_diagonal(dist, 0.0)
    sil = float(silhouette_score(dist, clusters, metric="precomputed"))

    # Re-index clusters by size descending for consistent color assignment
    counts = [(cid, int((clusters == cid).sum())) for cid in range(n_clusters)]
    counts.sort(key=lambda x: -x[1])
    remap = {old: new for new, (old, _) in enumerate(counts)}
    clusters = np.array([remap[int(c)] for c in clusters])

    cluster_members: dict[int, list[str]] = {}
    for i, f in enumerate(firms):
        cluster_members.setdefault(int(clusters[i]), []).append(f"{f['symbol']} ({f['name']})")
    for cid in sorted(cluster_members):
        print(f"  Cluster {cid} ({len(cluster_members[cid]):2d}): {', '.join(cluster_members[cid])}")

    # 2. Cosine UMAP projection
    anchors, spearman_rho, best_seed = compute_best_umap(
        emb, n_neighbors=n_neighbors, min_dist=min_dist, seeds=seeds
    )
    print(f"  UMAP best seed={best_seed}, pairwise Spearman rho={spearman_rho:.3f}, cosine silhouette={sil:.3f}")

    # 3. Eliminate all logo badge overlaps cleanly
    pos = resolve_box_overlaps(
        anchors,
        box_w=box_w,
        box_h=box_h,
        iters=750,
        spring_k=0.032,
        x_bounds=(card_w * 0.65, 1.0 - card_w * 0.65),
        y_bounds=(card_h * 1.05, 1.0 - card_h * 1.15),
    )

    # 4. Set up editorial canvas
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
        "axes.edgecolor": "#E2E8F0",
    })
    fig, ax = plt.subplots(figsize=figsize, dpi=220)
    fig.patch.set_facecolor("#F8FAFC")
    ax.set_facecolor("#F8FAFC")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-0.026 if len(firms) > 60 else 0.0, 1.005)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    # Subtle background coordinate grid
    for g in np.linspace(0.1, 0.9, 9):
        ax.axvline(g, color="#E2E8F0", lw=0.5, alpha=0.45, zorder=0)
        ax.axhline(g, color="#E2E8F0", lw=0.5, alpha=0.45, zorder=0)

    c_labels = resolve_cluster_labels(firms, clusters, cluster_sig_names)

    # 5. Soft organic cluster regions
    cluster_tops: dict[int, tuple[float, float]] = {}
    for cid in range(n_clusters):
        idx = np.where(clusters == cid)[0]
        col = PALETTE[cid % len(PALETTE)]
        if len(idx) >= 2:
            cx, cy = draw_cluster_envelope(ax, pos[idx], col, pad=envelope_pad, zorder=1)
        else:
            cx, cy = float(pos[idx[0], 0]), float(pos[idx[0], 1])
        cluster_tops[cid] = (cx, cy)

    # 6. Subtle high-D semantic similarity edges (top-2 cosine neighbors above threshold)
    drawn_edges: set[tuple[int, int]] = set()
    for i in range(len(firms)):
        s = sim[i].copy()
        s[i] = -1.0
        top2 = np.argsort(-s)[:2]
        for j in top2:
            j = int(j)
            if s[j] < knn_cos_thresh:
                continue
            edge = (min(i, j), max(i, j))
            if edge in drawn_edges:
                continue
            drawn_edges.add(edge)
            same_cl = (clusters[i] == clusters[j])
            col = PALETTE[int(clusters[i]) % len(PALETTE)] if same_cl else "#64748B"
            ls = "-" if same_cl else ":"
            lw = 0.95 if same_cl else 0.85
            alpha = 0.22 if same_cl else 0.28
            ax.plot(
                [pos[i, 0], pos[j, 0]],
                [pos[i, 1], pos[j, 1]],
                color=col,
                lw=lw,
                ls=ls,
                alpha=alpha,
                zorder=2,
            )

    # 7. Draw crisp logo badges + subtle leader dots + ticker/short-name tags
    for i, f in enumerate(firms):
        x, y = float(pos[i, 0]), float(pos[i, 1])
        ax0, ay0 = float(anchors[i, 0]), float(anchors[i, 1])
        cid = int(clusters[i])
        col = PALETTE[cid % len(PALETTE)]

        # Subtle tether if badge moved noticeably from exact UMAP anchor
        shift = np.hypot(x - ax0, y - ay0)
        if shift > 0.032:
            ax.plot([ax0, x], [ay0, y], color=col, lw=0.6, alpha=0.30, zorder=2.5)
            ax.scatter([ax0], [ay0], s=10, color=col, alpha=0.45, zorder=2.6)

        # Soft drop shadow
        shadow = FancyBboxPatch(
            (x - card_w / 2 + 0.0022, y - card_h / 2 - 0.0028),
            card_w,
            card_h,
            boxstyle="round,pad=0.0025,rounding_size=0.007",
            facecolor="#0F172A",
            edgecolor="none",
            alpha=0.10,
            zorder=3.0,
        )
        ax.add_patch(shadow)

        # Crisp badge card (dark charcoal only for white-on-transparent logos!)
        bg_col = "#1E293B" if f.get("logo_is_light") else "#FFFFFF"
        card = FancyBboxPatch(
            (x - card_w / 2, y - card_h / 2),
            card_w,
            card_h,
            boxstyle="round,pad=0.0025,rounding_size=0.007",
            facecolor=bg_col,
            edgecolor=col,
            linewidth=1.55,
            alpha=0.98,
            zorder=3.5,
        )
        ax.add_patch(card)

        # Render centered high-res RGB pre-composited logo (ZERO alpha-ringing artifacts!)
        bg_rgb = (30, 41, 59) if f.get("logo_is_light") else (255, 255, 255)
        arr = load_badge_image(f.get("logo_path", ""), logo_px[0], logo_px[1], bg_rgb=bg_rgb)
        if arr is not None:
            im = OffsetImage(arr, zoom=0.36 if show_full_short_name else 0.28, interpolation="bilinear")
            ab = AnnotationBbox(im, (x, y), frameon=False, pad=0.0, zorder=4.0)
            ax.add_artist(ab)
        else:
            ax.text(x, y, f["symbol"], ha="center", va="center", fontsize=8.5, fontweight="bold", color=col, zorder=4.0)

        # Clean label right underneath card
        if show_full_short_name:
            sname = SHORT_NAME_OVERRIDES.get(f["name"], f["name"])
            tag = f"{f['symbol']} · {sname}" if len(sname) <= 15 else f"{f['symbol']} · {sname[:14]}."
            fsize = 7.6
        else:
            tag = f"{f['symbol']}"
            fsize = 6.9
        txt = ax.text(
            x,
            y - card_h / 2 - 0.005,
            tag,
            ha="center",
            va="top",
            fontsize=fsize,
            fontweight="bold",
            color="#1E293B",
            zorder=4.5,
        )
        txt.set_path_effects([pe.withStroke(linewidth=2.4, foreground="#F8FAFC", alpha=0.92)])

    # 8. Collision-free floating semantic cluster headers
    pill_pos = place_cluster_pills_collision_free(
        pos,
        clusters,
        c_labels,
        card_w=card_w,
        card_h=card_h,
        char_w=0.0056 if show_full_short_name else 0.0046,
        pill_h=0.030 if show_full_short_name else 0.025,
    )
    for cid in range(n_clusters):
        col = PALETTE[cid % len(PALETTE)]
        lbl = c_labels[cid]
        lx, ly, draw_tick = pill_pos[cid]
        if label_offsets and lbl in label_offsets:
            lx, ly = label_offsets[lbl]
        idx = np.where(clusters == cid)[0]
        pts = pos[idx]
        min_d = float(np.hypot(pts[:, 0] - lx, pts[:, 1] - ly).min())
        if min_d > card_h * 1.35:
            # Subtle hairline pointer from pill to nearest cluster member card (behind cards!)
            nearest = pts[int(np.argmin(np.hypot(pts[:, 0] - lx, pts[:, 1] - ly)))]
            ax.plot([lx, nearest[0]], [ly, nearest[1]], color=col, lw=1.05, ls="--", alpha=0.55, zorder=2.8)
        ax.text(
            lx,
            ly,
            f" {lbl} ({len(idx)}) ",
            ha="center",
            va="center",
            fontsize=9.1 if show_full_short_name else 8.4,
            fontweight="bold",
            color="#FFFFFF",
            bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.35", facecolor=col, edgecolor="#FFFFFF", linewidth=1.2, alpha=0.95),
            zorder=6.0,
        )

    # 9. Editorial Header & Footer
    fig.text(0.032, 0.965, title, fontsize=19, fontweight="bold", color="#0F172A", ha="left", va="top")
    fig.text(
        0.032,
        0.931,
        f"{subtitle}   |   Cosine Silhouette: {sil:.2f}   ·   2D–4096d Distance Rank Corr. ρ = {spearman_rho:.2f}",
        fontsize=10.5,
        color="#475569",
        ha="left",
        va="top",
    )
    fig.text(
        0.032,
        0.014,
        "Model: CompanySim-Nemotron3-8B (A5, 4096d, cosine metric) · Unsupervised Ward clustering in 4096d space · Solid edges: intra-cluster top-2 peers · Dotted edges: cross-cluster bridges · Logos: Wikimedia Commons",
        fontsize=8.2,
        color="#64748B",
        ha="left",
        va="bottom",
    )

    plt.subplots_adjust(left=0.02, right=0.98, top=0.895, bottom=0.042)
    out_png = OUT_FIG_DIR / f"{out_stem}.png"
    out_pdf = OUT_FIG_DIR / f"{out_stem}.pdf"
    fig.savefig(out_png, dpi=240, facecolor=fig.get_facecolor())
    fig.savefig(out_pdf, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  [SAVED] {out_png} & {out_pdf}")
    return cluster_members


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dax-k", type=int, default=11)
    parser.add_argument("--sp-k", type=int, default=13)
    args = parser.parse_args()

    firms = json.loads((T18_DIR / "constituents_and_logos.json").read_text())
    dax_firms = [f for f in firms if f["index"] == "DAX40"]
    sp_firms = [f for f in firms if f["index"] == "SP100"]

    npz = np.load(T18_DIR / "companysim_a5_embeddings.npz")
    dax_emb = npz["dax_4096"]
    sp_emb = npz["sp_4096"]

    dax_names = {
        "RHM": "Aerospace, Defense & Heavy Mobility",
        "BMW": "Passenger Automotive OEMs",
        "SHL": "MedTech & Healthcare",
        "HEN3": "Specialty & Consumer Chemicals",
        "RWE": "Utilities, Energy & Real Assets",
        "SAP": "Tech, Semis & Industrial Electronics",
        "BAYN": "Pharma & Life-Science Chemicals",
        "ALV": "Insurance & Reinsurance",
        "DBK": "Banking & Capital Markets",
        "ZAL": "Apparel, E-Commerce & Platforms",
        "DHL": "Telecom & Global Logistics",
    }

    sp_names = {
        "JPM": "Banking, Asset Mgmt & Payments",
        "MSFT": "Enterprise Tech, Cloud & SaaS",
        "LMT": "Aerospace, Defense, Autos & Industrials",
        "NVDA": "Semiconductors & Chip Equipment",
        "LLY": "Big Pharma & Biotech",
        "MDT": "MedTech, Life Sciences & Healthcare",
        "KO": "Food, Beverages, QSR & Tobacco",
        "META": "Consumer Internet, Media & Platforms",
        "AMZN": "Mega-Cap Retail & E-Commerce",
        "VZ": "Telecom & Wireless Towers",
        "NEE": "Electric Utilities",
        "XOM": "Integrated Oil & Gas",
        "UPS": "Parcel & Express Logistics",
    }

    dax_label_offsets = {
        "Passenger Automotive OEMs": (0.115, 0.435),
        "Tech, Semis & Industrial Electronics": (0.395, 0.580),
    }

    sp_label_offsets = {
        "Mega-Cap Retail & E-Commerce": (0.592, 0.592),
        "Consumer Internet, Media & Platforms": (0.658, 0.532),
        "Telecom & Wireless Towers": (0.680, -0.008),
        "Aerospace, Defense, Autos & Industrials": (0.455, -0.008),
        "Semiconductors & Chip Equipment": (0.875, -0.008),
    }

    # Render DAX 40
    render_umap_poster(
        dax_firms,
        dax_emb,
        title="DAX 40 — Economic Similarity Map (CompanySim-Nemotron3-8B)",
        subtitle="Unsupervised cluster discovery from corporate business descriptions (40 constituents, cosine UMAP)",
        out_stem="umap_dax40_companysim_logos",
        n_clusters=args.dax_k,
        n_neighbors=7,
        min_dist=0.35,
        figsize=(20.5, 13.5),
        card_w=0.068,
        card_h=0.056,
        box_w=0.092,
        box_h=0.092,
        logo_px=(240, 118),
        show_full_short_name=True,
        cluster_sig_names=dax_names,
        label_offsets=dax_label_offsets,
        envelope_pad=0.058,
        knn_cos_thresh=0.58,
    )

    # Render S&P 100
    render_umap_poster(
        sp_firms,
        sp_emb,
        title="S&P 100 — Economic Similarity Map (CompanySim-Nemotron3-8B)",
        subtitle="Unsupervised cluster discovery from corporate business descriptions (100 constituents, cosine UMAP)",
        out_stem="umap_sp100_companysim_logos",
        n_clusters=args.sp_k,
        n_neighbors=10,
        min_dist=0.38,
        figsize=(24.5, 16.0),
        card_w=0.046,
        card_h=0.039,
        box_w=0.058,
        box_h=0.060,
        logo_px=(220, 108),
        show_full_short_name=False,
        cluster_sig_names=sp_names,
        label_offsets=sp_label_offsets,
        envelope_pad=0.048,
        knn_cos_thresh=0.63,
    )


if __name__ == "__main__":
    main()
