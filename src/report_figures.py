"""Generate streamlined single-panel Report & Slide figures (AHC Ward vs. Spectral Co-clustering).

Reads the locked Phase 5 evaluation bundle without modifying any checksummed CSV/NPZ file.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import DATA_PROCESSED_DIR, FIGURES_DIR, RESULTS_DIR
from src.evaluate import load_best_config
from src.models.base import verify_data_manifest
from src.models.biclustering import SpectralCoclusteringRecommender
from src.phase5_io import verify_results

STREAMLINED_FIGURES: tuple[str, ...] = (
    "fig1_test_model_comparison.png",
    "fig2_k_sensitivity.png",
    "fig3_cocluster_heatmap.png",
)

LABEL_MAP: dict[tuple[str, str], str] = {
    ("cosine_knn", "std_full"): "Baseline: Cosine KNN",
    ("agglomerative", "std_full"): "1-Way: AHC Ward (k=8)",
    ("spectral_coclustering", "bi_minmax"): "2-Way: Spectral Co-clustering (k=16)",
}

FAMILY_COLORS: dict[str, str] = {
    "baseline": "#4C78A8",
    "clustering": "#F58518",
    "one_way_clustering": "#F58518",
    "biclustering": "#54A24B",
}


def _format_model_label(row: pd.Series) -> str:
    model = str(row["model"])
    if model == "cosine_knn":
        return "Baseline: Cosine KNN"
    k_str = f"k={int(row['n_clusters'])}" if pd.notna(row.get("n_clusters")) else ""
    if model == "agglomerative":
        return f"1-Way: AHC ({k_str})" if k_str else "1-Way: AHC"
    if model == "spectral_coclustering":
        return f"2-Way: Spectral Co-clustering ({k_str})" if k_str else "2-Way: Spectral Co-clustering"
    return model


def plot_test_model_comparison(overall_df: pd.DataFrame, out_path: Path) -> Path:
    """Render single-panel Test Genre P@10 vs. Artist-Excluded P@10 + Latency comparison."""
    ord_rows = []
    for m_key, f_key in (
        ("cosine_knn", "std_full"),
        ("agglomerative", None),
        ("spectral_coclustering", "bi_minmax"),
    ):
        matches = (
            overall_df[overall_df["model"] == m_key]
            if f_key is None
            else overall_df[
                (overall_df["model"] == m_key) & (overall_df["feature_set"] == f_key)
            ]
        )
        if matches.empty:
            raise KeyError(f"Missing ({m_key}, {f_key}) in test_metrics_overall.csv")
        ord_rows.append(matches.iloc[0])

    plot_df = pd.DataFrame(ord_rows).reset_index(drop=True)
    plot_df["display_name"] = [
        f"{_format_model_label(r)}  [{r['query_ms_per_track']:.3f} ms]"
        for _, r in plot_df.iterrows()
    ]

    fig, ax = plt.subplots(figsize=(9.4, 3.6))
    y = np.arange(len(plot_df))
    h = 0.34

    ax.barh(
        y - h / 2,
        plot_df["genre_precision@10"],
        height=h,
        color=[FAMILY_COLORS[str(f)] for f in plot_df["family"]],
        alpha=0.92,
    )
    ax.barh(
        y + h / 2,
        plot_df["artist_excl_genre_p10"],
        height=h,
        color="#3A3A3A",
        alpha=0.72,
    )

    for idx, (_, r) in enumerate(plot_df.iterrows()):
        p10 = float(r["genre_precision@10"])
        excl = float(r["artist_excl_genre_p10"])
        ax.text(
            p10 + 0.006,
            idx - h / 2,
            f"{p10:.3f}",
            va="center",
            fontsize=9.5,
            fontweight="bold",
        )
        ax.text(excl + 0.006, idx + h / 2, f"{excl:.3f}", va="center", fontsize=9)

    legend_handles = [
        Patch(
            facecolor=FAMILY_COLORS["baseline"],
            alpha=0.92,
            label="Baseline (Cosine KNN) — Standard P@10",
        ),
        Patch(
            facecolor=FAMILY_COLORS["one_way_clustering"],
            alpha=0.92,
            label="1-Way Clustering (AHC Ward) — Standard P@10",
        ),
        Patch(
            facecolor=FAMILY_COLORS["biclustering"],
            alpha=0.92,
            label="2-Way Spectral Co-clustering — Standard P@10",
        ),
        Patch(
            facecolor="#3A3A3A",
            alpha=0.72,
            label="Artist-Excluded P@10 (exclude_same_artist=True)",
        ),
    ]

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["display_name"], fontsize=10)
    ax.invert_yaxis()
    x_max = max(0.68, float(plot_df["genre_precision@10"].max()) * 1.16)
    ax.set_xlim(0, x_max)
    ax.set_xlabel("Top-10 Multi-Label Genre Precision on Artist-Disjoint Test Set (849 Queries)")
    ax.set_title(
        "Test Top-10 Recommendation Accuracy & Query Latency [ms/track]",
        fontweight="bold",
        pad=10,
    )
    ax.grid(axis="x", alpha=0.25)
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=2,
        fontsize=8.8,
        frameon=True,
    )

    fig.tight_layout()
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return target


def plot_k_sensitivity_1v1(
    val_clust: pd.DataFrame,
    val_bi: pd.DataFrame,
    locked_ahc_k: int,
    locked_coclust_k: int,
    out_path: Path,
) -> Path:
    """Render single-panel 1-vs-1 validation k-sweep (1-Way AHC Ward vs. 2-Way Co-clustering)."""
    ahc_df = val_clust[
        (val_clust["model"] == "agglomerative_ward")
        & (val_clust["feature_set"] == "std_full")
    ].sort_values("n_clusters")
    coclust_df = val_bi[val_bi["model"] == "spectral_coclustering"].sort_values(
        "n_clusters"
    )

    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    for label, sub_df, color, marker, locked_k in (
        ("1-Way AHC Ward (std_full)", ahc_df, "#F58518", "o", locked_ahc_k),
        (
            "2-Way Spectral Co-clustering (bi_minmax)",
            coclust_df,
            "#54A24B",
            "D",
            locked_coclust_k,
        ),
    ):
        ax.plot(
            sub_df["n_clusters"],
            sub_df["artist_excl_genre_p10"],
            label=label,
            color=color,
            marker=marker,
            linewidth=2.1,
            markersize=6.5,
        )
        sel = sub_df[sub_df["n_clusters"] == locked_k]
        if not sel.empty:
            ax.scatter(
                sel["n_clusters"],
                sel["artist_excl_genre_p10"],
                color=color,
                edgecolor="black",
                s=190,
                marker="*",
                zorder=6,
            )

    ax.scatter(
        [],
        [],
        color="gray",
        edgecolor="black",
        s=170,
        marker="*",
        label="Locked Config (★)",
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xticks([8, 12, 16, 24, 36, 48])
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("Validation Artist-Excluded Genre P@10")
    ax.set_title(
        "Validation Cluster-Count Sweep (886 Queries)",
        fontweight="bold",
        pad=10,
    )
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", fontsize=9, frameon=True)

    fig.tight_layout()
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return target


def plot_cocluster_heatmap(
    X_bi_minmax: np.ndarray,
    tracks_meta: pd.DataFrame,
    feature_names_bi: list[str],
    coclust_params: dict[str, int],
    out_path: Path,
) -> Path:
    """Render single-panel 16x16 block-diagonal Track Co-Cluster x Signature Feature heatmap."""
    model = SpectralCoclusteringRecommender(**coclust_params).fit(X_bi_minmax)
    assert model.row_labels_ is not None and model.column_labels_ is not None

    n_coclusters = int(model.n_clusters)
    n_features = int(X_bi_minmax.shape[1])
    coclust_weights = np.zeros((n_coclusters, n_features), dtype=np.float32)
    coclust_means = np.zeros((n_coclusters, n_features), dtype=np.float32)

    for r in range(n_coclusters):
        coclust_weights[r] = np.asarray(model.cluster_weights_[r], dtype=np.float32)
        members = model.cluster_members_.get(r)
        if members is not None and members.size > 0:
            coclust_means[r] = (
                X_bi_minmax[members].mean(axis=0, dtype=np.float64).astype(np.float32)
            )

    sig_feat_indices: list[int] = []
    sig_feat_labels: list[str] = []
    row_labels_desc: list[str] = []

    for r in range(n_coclusters):
        members = np.flatnonzero(model.row_labels_ == r)
        lbl_series = tracks_meta.iloc[members].loc[
            lambda d: d["is_labeled"], "genre_top"
        ]
        dom_genre = (
            str(lbl_series.value_counts().index[0]).split("/")[0].strip()
            if not lbl_series.empty
            else "Unlabeled"
        )
        row_labels_desc.append(f"C{r:02d} ({dom_genre}, n={members.size})")

        matched_cols = np.flatnonzero(model.column_labels_ == r)
        if matched_cols.size > 0:
            best_col = int(matched_cols[np.argmax(coclust_weights[r, matched_cols])])
        else:
            best_col = int(np.argmax(coclust_weights[r]))
        sig_feat_indices.append(best_col)
        sig_feat_labels.append(f"[C{r:02d}] {feature_names_bi[best_col]}")

    block_mat = coclust_means[:, sig_feat_indices]
    block_z = (block_mat - block_mat.mean(axis=0, keepdims=True)) / np.maximum(
        block_mat.std(axis=0, keepdims=True), 1e-6
    )

    fig, ax = plt.subplots(figsize=(9.6, 6.6))
    sns.heatmap(
        block_z,
        ax=ax,
        cmap="RdBu_r",
        center=0.0,
        vmin=-2.5,
        vmax=2.5,
        linewidths=0.4,
        linecolor="#EEEEEE",
        xticklabels=sig_feat_labels,
        yticklabels=row_labels_desc,
        cbar_kws={"label": "Feature Elevation Across Co-Clusters (Z-score)"},
    )
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=9)
    ax.set_xlabel("Top Signature Audio Feature of Each Matched Column Co-Cluster")
    ax.set_ylabel("Track Co-Cluster (Dominant Genre & Track Count)")
    ax.set_title(
        f"Spectral Co-clustering (k={n_coclusters}): Block-Diagonal Track × Feature Coupling",
        fontweight="bold",
        pad=10,
    )

    fig.tight_layout()
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return target


def generate_streamlined_report_figures(
    processed_dir: Path = DATA_PROCESSED_DIR,
    results_dir: Path = RESULTS_DIR,
    figures_dir: Path = FIGURES_DIR,
    check_manifest: bool = True,
) -> list[Path]:
    """Verify locked Phase 1 & Phase 5 bundles and export 3 single-panel 300-DPI figures."""
    proc_dir = Path(processed_dir)
    res_dir = Path(results_dir)
    fig_dir = Path(figures_dir)

    if check_manifest:
        verify_data_manifest(proc_dir)
        verify_results(res_dir)

    overall_df = pd.read_csv(res_dir / "test_metrics_overall.csv")
    val_clust = pd.read_csv(res_dir / "val_clustering.csv")
    val_bi = pd.read_csv(res_dir / "val_biclustering.csv")
    best_clust = load_best_config(res_dir / "best_clustering.json")
    best_bi = load_best_config(res_dir / "best_biclustering.json")

    X_bi_minmax = np.load(proc_dir / "X_bi_minmax.npy", allow_pickle=False)
    tracks_meta = pd.read_parquet(proc_dir / "tracks_meta.parquet")
    feature_names_bi = json.loads(
        (proc_dir / "feature_names_bi.json").read_text(encoding="utf-8")
    )

    p1 = plot_test_model_comparison(
        overall_df=overall_df,
        out_path=fig_dir / "fig1_test_model_comparison.png",
    )
    p2 = plot_k_sensitivity_1v1(
        val_clust=val_clust,
        val_bi=val_bi,
        locked_ahc_k=int(best_clust["agglomerative"]["params"]["n_clusters"]),
        locked_coclust_k=int(best_bi["spectral_coclustering"]["params"]["n_clusters"]),
        out_path=fig_dir / "fig2_k_sensitivity.png",
    )
    p3 = plot_cocluster_heatmap(
        X_bi_minmax=X_bi_minmax,
        tracks_meta=tracks_meta,
        feature_names_bi=feature_names_bi,
        coclust_params=dict(best_bi["spectral_coclustering"]["params"]),
        out_path=fig_dir / "fig3_cocluster_heatmap.png",
    )
    return [p1, p2, p3]


def main() -> None:
    """CLI entrypoint for generating the 3 streamlined Report & Slide figures."""
    parser = argparse.ArgumentParser(
        description="Generate 3 streamlined single-panel figures (AHC Ward vs. Spectral Co-clustering)."
    )
    parser.add_argument("--processed-dir", type=Path, default=DATA_PROCESSED_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    args = parser.parse_args()
    paths = generate_streamlined_report_figures(
        processed_dir=args.processed_dir,
        results_dir=args.results_dir,
        figures_dir=args.figures_dir,
    )
    for p in paths:
        print(f"Saved: {p} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
