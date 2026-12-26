"""Unified 300-DPI figure generator for Report, Slides, and Notebook 04."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from src.config import DATA_PROCESSED_DIR, FIGURES_DIR, RESULTS_DIR
from src.data_prep import load_processed_data
from src.evaluate import load_best_config
from src.models.biclustering import SpectralCoclusteringRecommender

FIGURE_FILES: tuple[str, ...] = (
    "fig1_test_model_comparison.png",
    "fig2_k_sensitivity.png",
    "fig3_cocluster_heatmap.png",
    "fig4_ablation_and_genres.png",
)

MODEL_COLORS: dict[str, str] = {
    "cosine_knn": "#4C78A8",
    "agglomerative": "#F58518",
    "spectral_coclustering": "#54A24B",
}


def _display_label(row: pd.Series) -> str:
    m = str(row["model"])
    if m == "cosine_knn":
        return "Baseline: Cosine KNN (155-D)"
    k = int(row["n_clusters"])
    if m == "agglomerative":
        return f"1-Way: AHC Ward (k={k}, PCA 55-D)"
    return f"2-Way: Spectral Co-clustering (k={k})"


def plot_test_model_comparison(overall_df: pd.DataFrame, out_path: Path) -> Path:
    """Fig 1: Test Multi-Label P@10, Artist-Excluded P@10, and Query Latency across 3 models."""
    df = overall_df.copy().reset_index(drop=True)
    labels = [
        f"{_display_label(r)}  [{r['query_ms_per_track']:.3f} ms]" for _, r in df.iterrows()
    ]

    fig, ax = plt.subplots(figsize=(9.5, 3.7))
    y = np.arange(len(df))
    h = 0.34

    ax.barh(
        y - h / 2,
        df["genre_precision@10"],
        height=h,
        color=[MODEL_COLORS[str(m)] for m in df["model"]],
        alpha=0.92,
    )
    ax.barh(y + h / 2, df["artist_excl_genre_p10"], height=h, color="#3A3A3A", alpha=0.74)

    for i, (_, r) in enumerate(df.iterrows()):
        p10, excl = float(r["genre_precision@10"]), float(r["artist_excl_genre_p10"])
        ax.text(p10 + 0.006, i - h / 2, f"{p10:.2%}", va="center", fontsize=9.5, fontweight="bold")
        ax.text(excl + 0.006, i + h / 2, f"{excl:.2%}", va="center", fontsize=9)

    ax.set_yticks(y, labels, fontsize=9.8)
    ax.invert_yaxis()
    ax.set_xlim(0, max(0.69, float(df["genre_precision@10"].max()) * 1.15))
    ax.xaxis.set_major_formatter("{x:.0%}")
    ax.set_xlabel("Top-10 Multi-Label Genre Precision on Artist-Disjoint Test Set (849 Queries)")
    ax.set_title("Test Recommendation Accuracy & Query Latency (Unified 155 Features)", fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", alpha=0.25)
    ax.legend(
        handles=[
            Patch(facecolor=MODEL_COLORS["cosine_knn"], label="Baseline Cosine KNN — Standard P@10"),
            Patch(facecolor=MODEL_COLORS["agglomerative"], label="1-Way AHC Ward — Standard P@10"),
            Patch(facecolor=MODEL_COLORS["spectral_coclustering"], label="2-Way Co-clustering — Standard P@10"),
            Patch(facecolor="#3A3A3A", alpha=0.74, label="Artist-Excluded P@10"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=2,
        fontsize=8.8,
    )

    fig.tight_layout()
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return target


def plot_k_sensitivity(
    val_clust: pd.DataFrame,
    val_bi: pd.DataFrame,
    best_ahc_k: int,
    best_bi_k: int,
    out_path: Path,
) -> Path:
    """Fig 2: Validation sweep showing both clustering models converging at k=12."""
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    for name, df, color, marker, sel_k in (
        ("1-Way AHC Ward (PCA 55-D)", val_clust.sort_values("n_clusters"), "#F58518", "o", best_ahc_k),
        ("2-Way Spectral Co-clustering (MinMax 155-D)", val_bi.sort_values("n_clusters"), "#54A24B", "D", best_bi_k),
    ):
        ax.plot(df["n_clusters"], df["artist_excl_genre_p10"], marker=marker, lw=2.1, ms=6.5, color=color, label=name)
        hit = df[df["n_clusters"] == sel_k]
        if not hit.empty:
            ax.scatter(hit["n_clusters"], hit["artist_excl_genre_p10"], color=color, edgecolor="black", s=190, marker="*", zorder=6)

    ax.scatter([], [], color="gray", edgecolor="black", s=160, marker="*", label="Selected Optimal k (★)")
    ax.set_xticks(sorted(val_clust["n_clusters"].unique()))
    ax.yaxis.set_major_formatter("{x:.1%}")
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("Validation Artist-Excluded Genre P@10")
    ax.set_title("Validation Cluster-Count Sweep (886 Artist-Disjoint Queries)", fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", fontsize=9)

    fig.tight_layout()
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return target


def plot_cocluster_heatmap(
    X_minmax: np.ndarray,
    tracks_meta: pd.DataFrame,
    feature_names: list[str],
    bi_params: dict[str, int],
    out_path: Path,
) -> Path:
    """Fig 3: Block-diagonal Track Co-Cluster x Signature Audio Feature Z-score heatmap."""
    model = SpectralCoclusteringRecommender(**bi_params).fit(X_minmax)
    assert model.row_labels_ is not None and model.column_labels_ is not None and model.X_z_ is not None

    k_clusters = model.n_clusters
    means_z = np.zeros((k_clusters, X_minmax.shape[1]), dtype=np.float64)
    sig_cols: list[int] = []
    col_labels_txt: list[str] = []
    row_labels_txt: list[str] = []

    for r in range(k_clusters):
        members = np.flatnonzero(model.row_labels_ == r)
        if members.size > 0:
            means_z[r] = model.X_z_[members].mean(axis=0)
        lbls = tracks_meta.iloc[members].loc[lambda d: d["is_labeled"], "genre_top"]
        dom_genre = str(lbls.value_counts().index[0]) if not lbls.empty else "Mixed"
        row_labels_txt.append(f"C{r:02d} ({dom_genre}, n={members.size})")

        matched = np.flatnonzero(model.column_labels_ == r)
        pool = matched if matched.size > 0 else np.arange(X_minmax.shape[1])
        best_col = int(pool[np.argmax(np.abs(means_z[r, pool]))])
        sig_cols.append(best_col)
        col_labels_txt.append(f"[C{r:02d}] {feature_names[best_col]}")

    block = means_z[:, sig_cols]
    fig, ax = plt.subplots(figsize=(9.5, 6.4))
    im = ax.imshow(block, cmap="RdBu_r", vmin=-1.5, vmax=1.5, aspect="auto")
    ax.set_xticks(np.arange(k_clusters), col_labels_txt, rotation=45, ha="right", fontsize=8.8)
    ax.set_yticks(np.arange(k_clusters), row_labels_txt, fontsize=8.8)
    ax.set_xlabel("Top Signature Audio Feature of Each Matched Column Co-Cluster")
    ax.set_ylabel("Track Co-Cluster (Dominant Genre & Size)")
    ax.set_title(f"Spectral Co-clustering (k={k_clusters}): Track × Audio Feature Coupling", fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, shrink=0.88, pad=0.02)
    cbar.set_label("Mean Feature Z-score in Co-Cluster")

    fig.tight_layout()
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return target


def plot_ablation_and_genres(
    ablation_df: pd.DataFrame,
    genre_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Fig 4: (a) EchoNest-8 vs Unified-155 ablation & (b) Per-genre Artist-Excluded P@10."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.0, 1.35]})

    order = ["cosine_knn", "agglomerative", "spectral_coclustering"]
    short_names = ["Cosine KNN", "1-Way AHC", "2-Way Co-clust"]
    full_part = ablation_df[ablation_df["input_group"].str.startswith("Unified")].set_index("model").loc[order]
    echo_part = ablation_df[ablation_df["input_group"] == "EchoNest-8"].set_index("model").loc[order]

    y = np.arange(len(order))
    b1 = ax1.barh(y - 0.17, echo_part["artist_excl_genre_p10"], height=0.32, color="#8DA0CB", label="EchoNest-8 (8 cols)")
    b2 = ax1.barh(y + 0.17, full_part["artist_excl_genre_p10"], height=0.32, color="#1B9E77", label="Unified-155 (EchoNest + Librosa)")
    ax1.bar_label(b1, fmt=lambda v: f"{v:.1%}", padding=4, fontsize=8.8)
    ax1.bar_label(b2, fmt=lambda v: f"{v:.1%}", padding=4, fontsize=8.8)
    ax1.set_yticks(y, short_names, fontsize=9.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 0.68)
    ax1.xaxis.set_major_formatter("{x:.0%}")
    ax1.set_xlabel("Test Artist-Excluded Genre P@10")
    ax1.set_title("(a) Feature Ablation: 8 vs. 155 Features", fontweight="bold")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=1, fontsize=8.8)

    piv = genre_df.pivot(index="genre", columns="model", values="artist_excl_genre_p10")[order]
    counts = genre_df.drop_duplicates("genre").set_index("genre")["n_queries"]
    piv = piv.loc[counts.sort_values(ascending=False).index]

    im = ax2.imshow(piv.to_numpy(), cmap="YlGnBu", vmin=0.0, vmax=0.85, aspect="auto")
    ax2.set_xticks(range(3), short_names, fontsize=9.5)
    ax2.set_yticks(
        range(len(piv)),
        [f"{g} (n={int(counts[g])})" for g in piv.index],
        fontsize=8.8,
    )
    for i in range(len(piv)):
        for j in range(3):
            val = float(piv.iloc[i, j])
            ax2.text(j, i, f"{val:.1%}", ha="center", va="center", fontsize=8.3, color="white" if val > 0.52 else "#1A1A1A")
    ax2.set_title("(b) Per-Genre Artist-Excluded P@10 (12 Genres)", fontweight="bold")
    fig.colorbar(im, ax=ax2, shrink=0.88, pad=0.02)

    fig.tight_layout()
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return target


def render_all_figures(
    processed_dir: Path = DATA_PROCESSED_DIR,
    results_dir: Path = RESULTS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """Render all 4 streamlined 300-DPI evaluation figures from CSV results."""
    res_dir, fig_dir = Path(results_dir), Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    data = load_processed_data(processed_dir)

    overall_df = pd.read_csv(res_dir / "test_metrics_overall.csv")
    val_clust = pd.read_csv(res_dir / "val_clustering.csv")
    val_bi = pd.read_csv(res_dir / "val_biclustering.csv")
    ablation_df = pd.read_csv(res_dir / "ablation_features.csv")
    genre_df = pd.read_csv(res_dir / "test_metrics_by_genre.csv")

    best_clust = load_best_config(res_dir / "best_clustering.json")["agglomerative"]
    best_bi = load_best_config(res_dir / "best_biclustering.json")["spectral_coclustering"]

    return [
        plot_test_model_comparison(overall_df, fig_dir / FIGURE_FILES[0]),
        plot_k_sensitivity(
            val_clust,
            val_bi,
            int(best_clust["params"]["n_clusters"]),
            int(best_bi["params"]["n_clusters"]),
            fig_dir / FIGURE_FILES[1],
        ),
        plot_cocluster_heatmap(
            data["X_minmax"],
            data["tracks_meta"],
            data["feature_names"],
            dict(best_bi["params"]),
            fig_dir / FIGURE_FILES[2],
        ),
        plot_ablation_and_genres(ablation_df, genre_df, fig_dir / FIGURE_FILES[3]),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 4 unified 300-DPI report & slide figures.")
    parser.add_argument("--processed-dir", type=Path, default=DATA_PROCESSED_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    args = parser.parse_args()
    for p in render_all_figures(args.processed_dir, args.results_dir, args.figures_dir):
        print(f"Saved: {p}")


if __name__ == "__main__":
    main()
