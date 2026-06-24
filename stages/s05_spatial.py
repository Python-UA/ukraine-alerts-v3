"""
Stage 05 — Spatial Synchronization + VAR / Granger Causality
Tests H04 (Moran's I), H06 (Ward k=4), H07 (Granger Frontline→Western).
All analysis on TRAIN SET ONLY.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import shapiro, spearmanr
from sklearn.metrics import silhouette_score

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    DATA_DIR, FIGURES_DIR, RESULTS_DIR, PATH_CLEAN, PATH_DAILY, PATH_SPEARMAN,
    CLUSTER_LABELS, TEXT_COL, MUTED, ACCENT, WARNING, DANGER, DARK_BG,
    CARD_BG, GRID_COL, PALETTE, RANDOM_SEED,
)
from utils import get_logger, make_fig, save_fig, style_ax, make_splits, assert_no_split_overlap
from stages.s02_preregister import verify_preregistration_unchanged
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

logger = get_logger("s05_spatial")

# ── Ukraine oblast adjacency (Queen contiguity, symmetric) ────────────────────
# 0-indexed canonical oblast list
OBLASTS_ORDERED = [
    "Cherkaska oblast", "Chernivetska oblast", "Chernihivska oblast",
    "Dnipropetrovska oblast", "Donetska oblast", "Ivano-Frankivska oblast",
    "Kharkivska oblast", "Khersonska oblast", "Khmelnytska oblast",
    "Kyiv City", "Kyivska oblast", "Kirovohradska oblast",
    "Luhanska oblast", "Lvivska oblast", "Mykolaivska oblast",
    "Odeska oblast", "Poltavska oblast", "Rivnenska oblast",
    "Sumska oblast", "Ternopilska oblast", "Vinnytska oblast",
    "Volynska oblast", "Zakarpatska oblast", "Zaporizka oblast",
    "Zhytomyrska oblast",
]

# Adjacency pairs (0-based indices into OBLASTS_ORDERED)
# Derived from geographic borders of Ukrainian oblasts
_ADJ_PAIRS = [
    (0,10),(0,11),(0,16),(0,20),           # Cherkaska
    (1,5),(1,19),(1,22),(1,20),            # Chernivetska
    (2,10),(2,18),(2,24),                  # Chernihivska
    (3,4),(3,11),(3,16),(3,23),(3,6),      # Dnipropetrovska
    (4,6),(4,12),(4,23),                   # Donetska
    (5,13),(5,19),(5,22),(5,1),            # Ivano-Frankivska
    (6,3),(6,4),(6,12),(6,16),(6,18),      # Kharkivska
    (7,14),(7,15),(7,23),                  # Khersonska
    (8,13),(8,17),(8,19),(8,20),(8,24),    # Khmelnytska
    (9,10),                                # Kyiv City
    (9,10),(10,0),(10,2),(10,11),(10,16),(10,20),(10,24),  # Kyivska
    (11,0),(11,3),(11,15),(11,20),(11,23), # Kirovohradska
    (12,4),(12,6),                         # Luhanska
    (13,5),(13,8),(13,17),(13,21),(13,22), # Lvivska
    (14,7),(14,11),(14,15),(14,23),        # Mykolaivska
    (15,7),(15,11),(15,14),                # Odeska
    (16,0),(16,3),(16,6),(16,11),(16,18),(16,10), # Poltavska
    (17,8),(17,13),(17,21),(17,24),        # Rivnenska
    (18,2),(18,6),(18,16),(18,2),          # Sumska
    (19,1),(19,5),(19,8),(19,20),          # Ternopilska
    (20,0),(20,1),(20,8),(20,10),(20,19),(20,24), # Vinnytska
    (21,13),(21,17),(21,22),(21,24),       # Volynska
    (22,1),(22,5),(22,13),(22,21),         # Zakarpatska
    (23,3),(23,4),(23,7),(23,11),(23,14),  # Zaporizka
    (24,2),(24,8),(24,10),(24,17),(24,20),(24,21), # Zhytomyrska
]


def _build_adjacency_matrix(n: int) -> np.ndarray:
    W = np.zeros((n, n))
    for i, j in _ADJ_PAIRS:
        if i < n and j < n:
            W[i, j] = 1
            W[j, i] = 1
    # Row-standardize
    row_sums = W.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    return W / row_sums


def build_oblast_daily_pivot(df_clean: pd.DataFrame, dates_train: pd.DatetimeIndex) -> pd.DataFrame:
    """
    Build (date × oblast) pivot of daily alert counts, restricted to train dates.
    Returns DataFrame with dates as index, oblasts as columns.
    """
    df = df_clean.copy()
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    elif "started_at_utc" in df.columns:
        df["date"] = pd.to_datetime(df["started_at_utc"], errors="coerce")
    elif "started_at" in df.columns:
        df["date"] = pd.to_datetime(df["started_at"], errors="coerce")
    # Strip tz if present
    if hasattr(df["date"].dtype, "tz") and df["date"].dtype.tz is not None:
        df["date"] = df["date"].dt.tz_localize(None)
    df["date"] = df["date"].dt.normalize()

    train_start = pd.Timestamp(dates_train[0]).normalize()
    train_end   = pd.Timestamp(dates_train[-1]).normalize()
    df = df[(df["date"] >= train_start) & (df["date"] <= train_end)]

    pivot = (
        df.groupby(["date", "oblast"])
        .size()
        .unstack(fill_value=0)
    )
    pivot.index = pd.DatetimeIndex(pivot.index)
    # Reindex to all train dates
    pivot = pivot.reindex(dates_train, fill_value=0)
    return pivot


def compute_spearman_matrix(pivot: pd.DataFrame) -> pd.DataFrame:
    """Compute (n_oblast × n_oblast) Spearman correlation matrix."""
    logger.info("Computing Spearman correlation matrix (%d oblasts)…", pivot.shape[1])
    corr_matrix = pivot.corr(method="spearman")
    assert np.allclose(corr_matrix.values, corr_matrix.values.T, atol=1e-10), "Symmetry check failed!"
    logger.info("Symmetry check PASSED")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    corr_matrix.to_csv(PATH_SPEARMAN)
    return corr_matrix


def ward_clustering(corr_matrix: pd.DataFrame) -> Tuple[np.ndarray, Dict]:
    """H06: Ward hierarchical clustering, silhouette for k=2..8."""
    logger.info("H06: Ward hierarchical clustering…")
    dist_matrix = 1 - corr_matrix.fillna(0).values
    np.fill_diagonal(dist_matrix, 0)
    dist_matrix = np.clip(dist_matrix, 0, None)

    condensed = squareform(dist_matrix)
    Z = linkage(condensed, method="ward")

    silhouettes = {}
    for k in range(2, 9):
        labels = fcluster(Z, t=k, criterion="maxclust")
        if len(np.unique(labels)) < 2:
            continue
        try:
            sil = silhouette_score(dist_matrix, labels, metric="precomputed")
            silhouettes[k] = round(float(sil), 4)
        except Exception:
            pass

    optimal_k = max(silhouettes, key=silhouettes.get) if silhouettes else 4
    labels_opt = fcluster(Z, t=optimal_k, criterion="maxclust") - 1  # 0-indexed

    result = {
        "H": "H06",
        "silhouette_scores": silhouettes,
        "optimal_k": int(optimal_k),
        "optimal_silhouette": silhouettes.get(optimal_k, None),
        "h06_confirmed": bool(optimal_k == 4 and silhouettes.get(optimal_k, 0) > 0.30),
        "cluster_labels": {
            col: int(lbl) for col, lbl in zip(corr_matrix.columns, labels_opt)
        },
        "cluster_interpretation": CLUSTER_LABELS if optimal_k == 4 else {},
    }
    logger.info(
        "H06: optimal k=%d  silhouette=%.3f  confirmed=%s",
        optimal_k, silhouettes.get(optimal_k, 0), result["h06_confirmed"],
    )

    with open(RESULTS_DIR / "h06_clusters.json", "w") as f:
        json.dump(result, f, indent=2)
    return Z, labels_opt, result


def moran_i(
    values: np.ndarray,
    W: np.ndarray,
    n_permutations: int = 999,
    seed: int = RANDOM_SEED,
) -> Dict:
    """
    Moran's I with permutation test.
    values: 1D array (mean daily count per oblast), W: row-standardised weights.
    """
    n = len(values)
    z = values - values.mean()
    I = (n / (z @ W @ z)) * (z @ (W @ z)) / (z @ z)

    # Permutation test
    rng = np.random.default_rng(seed)
    sim = []
    for _ in range(n_permutations):
        perm = rng.permutation(values)
        zp   = perm - perm.mean()
        Ip   = (n / (zp @ W @ zp)) * (zp @ (W @ zp)) / (zp @ zp)
        sim.append(float(Ip))
    sim = np.array(sim)

    p_sim = float((sim >= I).mean())
    z_score = float((I - sim.mean()) / (sim.std() + 1e-12))

    return {
        "I": round(float(I), 6),
        "p_sim": round(p_sim, 4),
        "z_score": round(z_score, 4),
        "n_permutations": n_permutations,
        "mean_sim_I": round(float(sim.mean()), 6),
    }


def test_h04_moran(pivot: pd.DataFrame, corr_matrix: pd.DataFrame) -> Dict:
    """H04: Moran's I on mean daily counts, using adjacency weights."""
    logger.info("H04: Moran's I with permutation test…")
    # Use oblasts present in both pivot and OBLASTS_ORDERED
    oblasts_present = [o for o in OBLASTS_ORDERED if o in pivot.columns]
    n = len(oblasts_present)

    W = _build_adjacency_matrix(len(OBLASTS_ORDERED))
    # Submatrix for present oblasts
    idx = [OBLASTS_ORDERED.index(o) for o in oblasts_present]
    W_sub = W[np.ix_(idx, idx)]
    row_sums = W_sub.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    W_sub = W_sub / row_sums

    mean_counts = pivot[oblasts_present].mean(axis=0).values

    moran = moran_i(mean_counts, W_sub)
    moran["H"] = "H04"
    moran["h04_confirmed"] = bool(moran["I"] > 0.5 and moran["p_sim"] < 0.01)
    moran["interpretation"] = (
        f"H04 confirmed: I={moran['I']:.3f}  p_sim={moran['p_sim']:.4f}"
        if moran["h04_confirmed"]
        else f"H04 not confirmed: I={moran['I']:.3f}  p_sim={moran['p_sim']:.4f}"
    )
    logger.info("H04: I=%.4f  p_sim=%.4f  z=%.2f  confirmed=%s",
                moran["I"], moran["p_sim"], moran["z_score"], moran["h04_confirmed"])

    with open(RESULTS_DIR / "h04_moran.json", "w") as f:
        json.dump(moran, f, indent=2)
    return moran


def test_h07_granger(pivot: pd.DataFrame, cluster_labels: Dict[str, int]) -> Dict:
    """H07: VAR + Granger causality for k*(k-1) cluster pairs with Bonferroni."""
    from statsmodels.tsa.stattools import grangercausalitytests
    from statsmodels.tsa.api import VAR

    logger.info("H07: VAR + Granger causality…")

    # Build cluster time series (mean of member oblasts)
    k_vals  = sorted(set(cluster_labels.values()))
    n_k     = len(k_vals)
    cluster_series: Dict[int, pd.Series] = {}

    for cid in k_vals:
        members = [o for o, c in cluster_labels.items() if c == cid and o in pivot.columns]
        if members:
            cluster_series[cid] = pivot[members].mean(axis=1)

    if len(cluster_series) < 2:
        logger.warning("H07: insufficient clusters for Granger test")
        return {"error": "insufficient clusters"}

    # VAR AIC-optimal lag
    df_var = pd.DataFrame({f"c{k}": cluster_series[k] for k in sorted(cluster_series)})
    df_var = df_var.dropna()

    try:
        var_model = VAR(df_var)
        lag_results = var_model.select_order(maxlags=14)
        p_opt = lag_results.aic
        if p_opt is None or p_opt < 1:
            p_opt = 7
    except Exception:
        p_opt = 7
    logger.info("H07: VAR optimal lag (AIC) = %d", p_opt)

    # Granger causality for all k*(k-1) pairs
    max_lag = min(7, p_opt)
    n_pairs = n_k * (n_k - 1)
    bonferroni_alpha = 0.05 / max(n_pairs, 1)

    granger_results: Dict[str, Dict] = {}
    warnings.filterwarnings("ignore")

    for cause in k_vals:
        for effect in k_vals:
            if cause == effect:
                continue
            key = f"c{cause}_causes_c{effect}"
            try:
                test_data = pd.concat([
                    cluster_series[effect],
                    cluster_series[cause],
                ], axis=1).dropna()
                gc = grangercausalitytests(test_data, maxlag=max_lag, verbose=False)
                # Best p-value across lags
                best_p = min(gc[lag][0]["ssr_ftest"][1] for lag in range(1, max_lag + 1))
                best_lag = min(
                    gc.keys(),
                    key=lambda lag: gc[lag][0]["ssr_ftest"][1]
                )
                granger_results[key] = {
                    "cause": int(cause),
                    "effect": int(effect),
                    "best_p": round(float(best_p), 6),
                    "best_lag": int(best_lag),
                    "significant_bonferroni": bool(best_p < bonferroni_alpha),
                    "significant_nominal": bool(best_p < 0.05),
                }
            except Exception as e:
                logger.warning("Granger %s failed: %s", key, e)
                granger_results[key] = {"error": str(e)}

    warnings.filterwarnings("default")

    # Check H07 specific direction: frontline cluster (1) → western cluster (0)
    fc_key = "c1_causes_c0"
    fc_result = granger_results.get(fc_key, {})
    h07_confirmed = fc_result.get("best_p", 1.0) < 0.05

    result = {
        "H": "H07",
        "var_lag": int(p_opt),
        "max_granger_lag": max_lag,
        "bonferroni_alpha": round(bonferroni_alpha, 6),
        "n_pairs": n_pairs,
        "granger_pairs": granger_results,
        "h07_confirmed": h07_confirmed,
        "frontline_to_western_p": fc_result.get("best_p", None),
    }
    logger.info("H07: Frontline→Western p=%.4f  confirmed=%s",
                fc_result.get("best_p", 999), h07_confirmed)

    with open(RESULTS_DIR / "h07_granger.json", "w") as f:
        json.dump(result, f, indent=2)
    return result


def plot_spatial(
    corr_matrix: pd.DataFrame,
    Z: np.ndarray,
    labels_opt: np.ndarray,
    h04: Dict,
    h06: Dict,
    h07: Dict,
) -> None:
    """fig04_spatial.png — dendrogram / Spearman heatmap / Moran / Granger."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(18, 14), facecolor=DARK_BG)
    fig.suptitle("Stage 05 — Spatial Analysis (H04 / H06 / H07)",
                 color=TEXT_COL, fontsize=13, fontweight="bold", y=0.99)
    gs = fig.add_gridspec(2, 3, hspace=0.4, wspace=0.35,
                           left=0.06, right=0.97, top=0.95, bottom=0.05)
    ax_dend = fig.add_subplot(gs[0, 0])
    ax_heat = fig.add_subplot(gs[0, 1:])
    ax_sil  = fig.add_subplot(gs[1, 0])
    ax_gran = fig.add_subplot(gs[1, 1])
    ax_txt  = fig.add_subplot(gs[1, 2])

    oblasts = list(corr_matrix.columns)
    n = len(oblasts)

    # ── Dendrogram ─────────────────────────────────────────────────────────────
    dend = dendrogram(Z, ax=ax_dend, labels=[o[:12] for o in oblasts],
                      color_threshold=0.6 * max(Z[:, 2]),
                      leaf_font_size=7, orientation="right",
                      above_threshold_color=MUTED)
    ax_dend.set_facecolor(CARD_BG)
    ax_dend.tick_params(colors=MUTED, labelsize=7)
    for sp in ax_dend.spines.values(): sp.set_edgecolor(GRID_COL)
    ax_dend.set_title("Ward Dendrogram", color=TEXT_COL, fontsize=10)

    # ── Spearman heatmap (cluster-sorted) ──────────────────────────────────────
    sort_idx = np.argsort(labels_opt)
    corr_sorted = corr_matrix.values[np.ix_(sort_idx, sort_idx)]
    oblasts_sorted = [oblasts[i] for i in sort_idx]

    im = ax_heat.imshow(corr_sorted, cmap="RdYlBu_r", vmin=-1, vmax=1, aspect="auto")
    ax_heat.set_xticks(range(n))
    ax_heat.set_yticks(range(n))
    ax_heat.set_xticklabels([o[:10] for o in oblasts_sorted], rotation=80, fontsize=6.5, color=MUTED)
    ax_heat.set_yticklabels([o[:10] for o in oblasts_sorted], fontsize=6.5, color=MUTED)
    ax_heat.set_facecolor(CARD_BG)
    ax_heat.set_title(f"Spearman Corr (cluster-sorted, k={h06['optimal_k']})",
                      color=TEXT_COL, fontsize=10)
    fig.colorbar(im, ax=ax_heat, fraction=0.015, pad=0.02).ax.tick_params(labelcolor=MUTED)

    # ── Silhouette scores ──────────────────────────────────────────────────────
    sil_dict = h06.get("silhouette_scores", {})
    if sil_dict:
        ks   = [int(k) for k in sil_dict]
        sils = [sil_dict[k] for k in sil_dict]
        bars = ax_sil.bar(ks, sils, color=[ACCENT if k == h06["optimal_k"] else MUTED for k in ks])
        ax_sil.axhline(0.30, color=WARNING, lw=1.5, ls="--", label="threshold 0.30")
        ax_sil.legend(fontsize=8, labelcolor=TEXT_COL)
        style_ax(ax_sil, f"Silhouette Scores (optimal k={h06['optimal_k']})",
                 xlabel="k", ylabel="Silhouette")

    # ── Granger p-value heatmap ────────────────────────────────────────────────
    pairs  = h07.get("granger_pairs", {})
    k_ids  = sorted(set(
        v.get("cause") for v in pairs.values() if isinstance(v, dict) and "cause" in v
    ))
    if k_ids:
        mat = np.ones((len(k_ids), len(k_ids)))
        for v in pairs.values():
            if isinstance(v, dict) and "cause" in v:
                i = k_ids.index(v["cause"])
                j = k_ids.index(v["effect"])
                mat[i, j] = v.get("best_p", 1.0)
        im2 = ax_gran.imshow(mat, cmap="RdYlGn_r", vmin=0, vmax=0.1, aspect="auto")
        ax_gran.set_xticks(range(len(k_ids)))
        ax_gran.set_yticks(range(len(k_ids)))
        ax_gran.set_xticklabels([f"Cluster {c}" for c in k_ids], fontsize=7.5, color=MUTED, rotation=30)
        ax_gran.set_yticklabels([f"Cluster {c}" for c in k_ids], fontsize=7.5, color=MUTED)
        ax_gran.set_xlabel("Effect", color=MUTED, fontsize=8)
        ax_gran.set_ylabel("Cause", color=MUTED, fontsize=8)
        ax_gran.set_facecolor(CARD_BG)
        ax_gran.set_title("Granger Causality p-values", color=TEXT_COL, fontsize=10)
        for sp in ax_gran.spines.values(): sp.set_edgecolor(GRID_COL)
        fig.colorbar(im2, ax=ax_gran, fraction=0.04).ax.tick_params(labelcolor=MUTED)

    # ── Summary text ───────────────────────────────────────────────────────────
    ax_txt.axis("off")
    lines = [
        "H04 — Moran's I",
        f"  I     = {h04.get('I', '?')}",
        f"  p_sim = {h04.get('p_sim', '?')}",
        f"  z     = {h04.get('z_score', '?')}",
        f"  → {h04.get('interpretation', '')[:40]}",
        "",
        "H06 — Ward Clustering",
        f"  optimal k = {h06.get('optimal_k', '?')}",
        f"  silhouette = {h06.get('optimal_silhouette', '?')}",
        f"  confirmed = {h06.get('h06_confirmed', '?')}",
        "",
        "H07 — Granger",
        f"  front→west p = {h07.get('frontline_to_western_p', '?')}",
        f"  confirmed = {h07.get('h07_confirmed', '?')}",
        f"  Bonferroni α = {h07.get('bonferroni_alpha', '?')}",
    ]
    ax_txt.text(0.05, 0.95, "\n".join(lines),
                transform=ax_txt.transAxes, va="top", fontsize=9,
                color=TEXT_COL, fontfamily="monospace",
                bbox=dict(facecolor=CARD_BG, alpha=0.8, edgecolor="none"))

    save_fig(fig, "fig04_spatial.png", FIGURES_DIR)
    logger.info("Saved → figures/fig04_spatial.png")


def run(force: bool = False) -> Dict:
    """Run stage 05. Returns dict with h04, h06, h07 results."""
    files_exist = all(
        (RESULTS_DIR / f).exists()
        for f in ["h04_moran.json", "h06_clusters.json", "h07_granger.json"]
    )
    if files_exist and not force:
        logger.info("Stage 05 already complete — loading cached results")
        out = {}
        for key, fname in [("h04","h04_moran.json"),("h06","h06_clusters.json"),("h07","h07_granger.json")]:
            with open(RESULTS_DIR / fname) as f:
                out[key] = json.load(f)
        return out

    assert verify_preregistration_unchanged(), "Pre-registration tampered!"

    # Prepare train data
    daily   = pd.read_csv(PATH_DAILY, parse_dates=["date"])
    daily   = daily.sort_values("date").reset_index(drop=True)
    # Ensure tz-naive for all comparisons
    if hasattr(daily["date"].dtype, "tz") and daily["date"].dtype.tz is not None:
        daily["date"] = daily["date"].dt.tz_localize(None)
    splits  = make_splits(len(daily))
    assert_no_split_overlap(splits)
    _, train_end = splits["train"]
    dates_train  = pd.DatetimeIndex(daily["date"].iloc[:train_end])

    df_clean = pd.read_csv(PATH_CLEAN, low_memory=False)

    # Build pivot
    pivot = build_oblast_daily_pivot(df_clean, dates_train)
    logger.info("Pivot shape: %s  (date × oblast)", pivot.shape)

    # Remove Luhanska if present (data dropout)
    if "Luhanska oblast" in pivot.columns:
        pivot = pivot.drop(columns=["Luhanska oblast"])
        logger.info("Excluded Luhanska oblast from spatial analysis (data dropout)")

    # Spearman matrix
    corr_matrix = compute_spearman_matrix(pivot)

    # Clustering H06
    Z, labels_opt, h06 = ward_clustering(corr_matrix)

    # Moran H04
    h04 = test_h04_moran(pivot, corr_matrix)

    # Granger H07
    cluster_labels = h06.get("cluster_labels", {})
    h07 = test_h07_granger(pivot, cluster_labels)

    # Figure
    plot_spatial(corr_matrix, Z, labels_opt, h04, h06, h07)

    return {"h04": h04, "h06": h06, "h07": h07}


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    run(force=args.force)
