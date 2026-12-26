"""Static plots shared by notebook 04 and the local, headless renderer."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from src.config import DATA_PROCESSED_DIR, FIGURES_DIR, RESULTS_DIR
from src.phase5_io import verify_results

INK, BLUE, GREEN, AMBER = "#142F46", "#3067AB", "#007F73", "#BD5823"
GREY, RULE = "#50687A", "#DCE6EB"
P = "genre_precision@10"
LABELS = {
    "agglomerative": "AHC",
    "spectral_coclustering": "Spectral Co",
    "agglomerative_ward": "AHC · Ward",
    "agglomerative_avg_cosine": "AHC · Average",
}
FILES = [
    "fig1_model_comparison_3layers.png",
    "fig2_k_sensitivity_curves.png",
    "fig3_feature_ablation_echo_vs_librosa.png",
    "fig4_per_genre_precision_imbalance.png",
    "fig5_bicluster_checkerboard_heatmap.png",
]


def labels(df):
    knn = {
        "std_full": "KNN · Std",
        "pca": "KNN · PCA",
        "bi_minmax": "KNN · MinMax",
        "echo_std": "KNN · Std",
    }
    return [
        knn[r.feature_set] if r.model == "cosine_knn" else LABELS[r.model]
        for r in df.itertuples()
    ]


def frame(number, title, sub, note, size=(14, 7.2)):
    fig = plt.figure(figsize=size, facecolor="white")
    fig.text(
        0.04,
        0.94,
        f"ML2    /    FMA      •      {number:02d}     {sub}",
        fontsize=10,
        color=GREEN,
        weight="bold",
    )
    fig.text(0.04, 0.87, title, fontsize=19, color=INK, weight="bold")
    fig.text(0.04, 0.032, note, fontsize=10, color=GREY)
    return fig


def overview(df):
    fig = frame(
        1,
        "So sánh độ chặt của cụm, độ khớp nhãn gốc và chất lượng gợi ý đa nhãn",
        "TEST   /   849 TRUY VẤN",
        "↑ cao hơn tốt hơn    •    ↓ thấp hơn tốt hơn    •    P@10 khớp tập thể loại gốc genres.csv (0% khuyết nhãn).",
        (15, 6.8),
    )
    cols = [
        "davies_bouldin",
        "silhouette",
        "ari",
        "purity",
        P,
        "artist_excl_genre_p10",
        "query_ms_per_track",
    ]
    titles = ["DB ↓", "Silhouette ↑", "ARI ↑", "Purity ↑", "P@10 ↑", "Khác NS ↑", "ms/bài ↓"]
    axes = fig.subplots(1, 7)
    fig.subplots_adjust(left=0.185, right=0.97, top=0.72, bottom=0.12, wspace=0.15)
    for j, (ax, col, title) in enumerate(zip(axes, cols, titles)):
        color = [BLUE, BLUE, GREEN, GREEN, AMBER, AMBER, AMBER][j]
        v = df[col].to_numpy()
        finite_v = v[np.isfinite(v)]
        high = max(0.001, float(np.max(finite_v)) if finite_v.size else 1.0)
        low = min(0.0, float(np.min(finite_v)) * 1.07 if finite_v.size else 0.0)
        ax.set_xlim(low, high * 1.07)
        ax.set_ylim(len(v) - 0.5, -0.5)
        ax.set_title(title, fontsize=11, color=color, fontweight="bold", pad=12)
        ax.axis("off")
        for i, val in enumerate(v):
            if j == 0:
                ax.text(
                    -0.1,
                    i,
                    labels(df)[i],
                    transform=ax.get_yaxis_transform(),
                    va="center",
                    ha="right",
                    size=11,
                    color=INK,
                )
            if i in (3, 4):
                ax.axhline(i - 0.5, color=RULE)
            if np.isfinite(val):
                ax.barh(i, val, height=0.6, color=color, alpha=0.18)
                txt = f"{val:.2%}" if j in (3, 4, 5) else f"{val:.3f}"
            else:
                txt = "—"
            ax.text(
                0.5,
                i,
                txt,
                transform=ax.get_yaxis_transform(),
                ha="center",
                va="center",
                color=INK,
                size=11,
            )
    for j, group in [
        (0, "NỘI TẠI (PCA)"),
        (2, "NHÃN ĐƠN (9.355 BÀI)"),
        (4, "GỢI Ý ĐA NHÃN (13.129 BÀI)"),
    ]:
        fig.text(axes[j].get_position().x0, 0.80, group, color=GREY, weight="bold", size=10)
    return fig


def sensitivity(validation):
    fig = frame(
        2,
        "Precision@10 trên tập Validation khi quét số cụm K",
        "VALIDATION   /   886 TRUY VẤN",
        "Xanh dương: Std     •     Cam: PCA     •     Xanh lục: MinMax.    Chỉ dùng validation để chọn siêu tham số.",
        (14.5, 6.2),
    )
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.73, bottom=0.16, wspace=0.24)
    order = ["agglomerative_ward", "agglomerative_avg_cosine", "spectral_coclustering"]
    ymin = np.floor(validation[P].min() * 100) - 1
    ymax = np.ceil(validation[P].max() * 100) + 1
    for ax, name in zip(axes, order):
        part = validation[validation.model == name].sort_values("n_clusters")
        for space, group in part.groupby("feature_set"):
            color = {"std_full": BLUE, "pca": AMBER, "bi_minmax": GREEN}[space]
            ticks = group.n_clusters.astype(int).astype(str)
            ax.plot(np.arange(len(group)), group[P] * 100, "o-", color=color, lw=2.2, ms=5.5, label=space)
            ax.set_xticks(range(len(group)), ticks, fontsize=9.5)
        ax.set_ylim(ymin, ymax)
        ax.set_title(LABELS[name], color=INK, loc="left", size=12.5, weight="bold")
        ax.yaxis.set_major_formatter("{x:.0f}%")
        ax.grid(axis="y", color=RULE)
        ax.spines[:].set_visible(False)
        ax.legend(frameon=False, fontsize=9)
    return fig


def ablation(df):
    fig = frame(
        3,
        "Tám đặc trưng EchoNest và bộ đặc trưng đầy đủ EchoNest + Librosa",
        "TEST   /   ABLATION",
        "KNN và AHC dùng Std. Spectral Co-clustering giảm từ K tối ưu xuống K=8 khi chỉ dùng 8 cột EchoNest.",
        (14, 6.2),
    )
    base = df[
        (df.input_group == "EchoNest+Librosa")
        & ((df.model != "cosine_knn") | (df.feature_set == "std_full"))
    ]
    echo = df[df.input_group == "EchoNest-8"].set_index("model").loc[base.model]
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.19, right=0.96, top=0.73, bottom=0.15, wspace=0.18)
    for j, (ax, col, title) in enumerate(
        zip(axes, [P, "coverage@10"], ["Multi-Label Genre Precision@10", "Coverage@10"])
    ):
        y = np.arange(len(base))
        for vals, off, color, name in [
            (echo, -0.18, BLUE, "EchoNest-8"),
            (base, 0.18, GREEN, "EchoNest + Librosa"),
        ]:
            bars = ax.barh(y + off, vals[col] * 100, 0.30, color=color, label=name)
            ax.bar_label(bars, fmt="%.1f%%", padding=4, color=INK, size=9.5)
        ax.set_xlim(0, max(base[col].max(), echo[col].max()) * 119)
        ax.set_yticks(y, labels(base) if j == 0 else [""] * len(y))
        ax.invert_yaxis()
        ax.spines[:].set_visible(False)
        ax.xaxis.set_major_formatter("{x:.0f}%")
        ax.set_title(title, loc="left", color=INK, weight="bold", pad=10)
    axes[1].legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1, 1.08))
    return fig


def imbalance(df, overall):
    fig = frame(
        4,
        "Multi-Label Precision@10 theo 12 thể loại truy vấn",
        "TEST   /   12 THỂ LOẠI",
        "n = số truy vấn test / số bài đơn nhãn trong danh mục. Experimental tách khỏi macro P@10 do dưới 50 bài.",
        (14.5, 8.6),
    )
    df = df.assign(series=labels(df))
    sizes = df.drop_duplicates("genre").sort_values("n_queries", ascending=False).set_index("genre")
    table = df.pivot(index="genre", columns="series", values=P).loc[sizes.index, labels(overall)]
    ax = fig.add_axes([0.27, 0.12, 0.68, 0.64])
    cmap = LinearSegmentedColormap.from_list("scores", ["#F1F6F7", "#6FBDB1", "#035860"])
    ax.imshow(table.to_numpy(), vmin=0, vmax=1, cmap=cmap, aspect="auto")
    ax.set_xticks(
        range(len(table.columns)),
        [s.replace(" · ", "\n") for s in table.columns],
        fontsize=10.5,
    )
    ax.xaxis.tick_top()
    ax.set_yticks(
        range(len(table)),
        [f"{g}    {r.n_queries} / {r.n_catalog}" for g, r in sizes.iterrows()],
        fontsize=11,
    )
    ax.tick_params(length=0, pad=10)
    ax.spines[:].set_visible(False)
    for i, tick in enumerate(ax.get_yticklabels()):
        if sizes.index[i] == "Experimental":
            tick.set_color(AMBER)
            tick.set_weight("bold")
        for j, v in enumerate(table.iloc[i]):
            ax.text(
                j,
                i,
                f"{v:.1%}" if np.isfinite(v) else "—",
                ha="center",
                va="center",
                fontsize=10,
                color="white" if v > 0.59 else INK,
            )
    return fig


def checkerboard(results, processed, saved):
    from src.config import compute_file_hash

    path = processed / "X_bi_minmax.npy"
    if compute_file_hash(path) != saved["artifacts"][path.name]:
        raise ValueError("Heatmap requires the same feature matrix as the saved labels")
    x = np.load(path, allow_pickle=False)
    name_file = processed / "feature_names_bi.json"
    if compute_file_hash(name_file) != saved["artifacts"][name_file.name]:
        raise ValueError("Feature order must match the archived evaluation")
    names = json.loads(name_file.read_text(encoding="utf-8"))
    with np.load(results / "bicluster_export.npz", allow_pickle=False) as z:
        rows, cols = z["coclust_row_labels"], z["coclust_col_labels"]
    if x.shape != (len(rows), len(cols)) or len(names) != len(cols):
        raise ValueError("Inconsistent co-cluster labels")
    row_ids, counts = np.unique(rows, return_counts=True)
    contrast = np.array([x[rows == i].mean(axis=0) for i in row_ids]).std(axis=0)
    chosen = []
    for group in np.unique(cols):
        indices = np.flatnonzero(cols == group)
        chosen.extend(indices[np.argsort(-contrast[indices], kind="stable")[:3]])
    ordered = x[np.argsort(rows, kind="stable")][:, chosen]
    fig = frame(
        5,
        "Cấu trúc đồng phân cụm Bài hát × Đặc trưng âm thanh",
        "SPECTRAL CO-CLUSTERING   /   DANH MỤC FMA",
        "Mỗi cụm cột chọn tối đa 3 đặc trưng biến thiên mạnh nhất giữa các cụm bài hát. Vạch trắng phân tách cụm.",
        (15, 9.6),
    )
    ax = fig.add_axes([0.145, 0.27, 0.745, 0.53])
    cmap = LinearSegmentedColormap.from_list("audio", ["#112C47", "#10827E", "#97D9B7", "#FFDA75"])
    im = ax.imshow(
        ordered,
        aspect="auto",
        cmap=cmap,
        vmin=0,
        vmax=1,
        interpolation="hanning",
        interpolation_stage="data",
    )
    boundaries = counts.cumsum() - 0.5
    ax.set_yticks(
        boundaries - counts / 2,
        [f"C{i}  ·  {n:,}" for i, n in zip(row_ids, counts)],
        fontsize=9,
    )
    ax.set_xticks(range(len(chosen)), [names[j] for j in chosen], rotation=48, ha="right", fontsize=8.5)
    for y in boundaries[:-1]:
        ax.axhline(y, lw=0.9, color="white")
    for k in np.unique(cols):
        pos = np.flatnonzero(cols[chosen] == k)
        if pos.size > 0:
            ax.axvline(pos[0] - 0.5, color="white", lw=1.2)
            ax.text(
                pos.mean(),
                1.02,
                f"F{k}",
                ha="center",
                transform=ax.get_xaxis_transform(),
                weight="bold",
                color=GREEN,
                fontsize=8.5,
            )
    ax.tick_params(length=0, pad=7)
    ax.set_ylabel("Đồng cụm hàng · số bài", labelpad=13)
    bar = fig.colorbar(im, cax=fig.add_axes([0.91, 0.27, 0.012, 0.53]))
    bar.set_label("Giá trị MinMax", labelpad=12)
    return fig


def render_all(results=RESULTS_DIR, processed=DATA_PROCESSED_DIR, figures=FIGURES_DIR):
    results, processed, figures = map(Path, (results, processed, figures))
    saved = verify_results(results)
    figures.mkdir(parents=True, exist_ok=True)
    overall = pd.read_csv(results / "test_metrics_overall.csv")
    validation = pd.concat(
        [pd.read_csv(results / f"val_{kind}.csv") for kind in ("clustering", "biclustering")],
        ignore_index=True,
    )
    plots = [
        (overview, (overall,)),
        (sensitivity, (validation,)),
        (ablation, (pd.read_csv(results / "ablation_features.csv"),)),
        (imbalance, (pd.read_csv(results / "test_metrics_by_genre.csv"), overall)),
        (checkerboard, (results, processed, saved)),
    ]
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": GREY,
            "ytick.color": INK,
        }
    ):
        for filename, (builder, args) in zip(FILES, plots):
            fig = builder(*args)
            fig.savefig(figures / filename, dpi=300, facecolor="white")
            plt.close(fig)
    return [figures / f for f in FILES]


if __name__ == "__main__":
    render_all()
