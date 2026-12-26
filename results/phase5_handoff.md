# Kết quả đối sánh cuối cùng trên tập Test (849 truy vấn tách biệt nghệ sĩ)

Bộ kết quả đánh giá thống nhất trên cùng **`155` đặc trưng âm thanh (`8` EchoNest + `147` thống kê `mean/std` Librosa)** cho `13,129` bài FMA (khôi phục 100% nhãn gốc đa thể loại `genres_top_all` từ `genres.csv`). Cả hai mô hình phân cụm đều tự động hội tụ trên tập Validation tại **`k = 12`**, khớp với **12 thể loại gốc** của FMA.

## Bảng tổng hợp 3 lớp đánh giá (`results/test_metrics_overall.csv`)

| Mô hình | Không gian | QE ↓ | DB ↓ | Purity ↑ | NMI ↑ | ARI ↑ | Multi-Label P@10 ↑ | Loại cùng NS P@10 ↑ | Coverage@10 ↑ | Fit (s) ↓ | Truy vấn (ms/bài) ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cosine_knn` (Baseline) | `std` (155 chiều) | — | — | — | — | — | **60.20%** | 55.36% | 37.55% | 0.015 | 0.1623 |
| `agglomerative` (1-Way AHC Ward, `k=12`) | `pca` (55 chiều) | 9.967 | 3.753 | **55.15%** | **0.2080** | **0.1168** | 59.60% | **55.43%** | **39.48%** | 6.972 | **0.0362** (**4.5×** nhanh hơn) |
| `spectral_coclustering` (2-Way SVD+K-Means, `k=12`) | `minmax` (155 chiều) | **9.778** | **3.499** | 53.79% | 0.2014 | 0.1039 | 58.35% | 54.92% | 38.50% | **2.026** (**3.4×** nhanh hơn AHC) | **0.0451** (**3.6×** nhanh hơn KNN) |

## Nhận xét học thuật cốt lõi (*DM 2 – DM 2.5 – DM 3*)
1. **1-Way AHC Ward trên `X_pca` (`55` chiều giữ `90.24%` phương sai):** Nén chiều bằng PCA loại bỏ nhiễu phương sai nhỏ nên AHC Ward chuẩn sách giáo khoa đạt `Purity` (`55.15%`), `NMI` (`0.2080`), `Coverage@10` (`39.48%`) và **`Artist-Excluded P@10` cao nhất (`55.43%`, nhỉnh hơn cả vét cạn `CosineKNN` `55.36%`)**, đồng thời tăng tốc truy vấn gấp **`4.5×`**.
2. **2-Way Spectral Co-clustering (`k = 12`):** Nhờ phân rã **SVD + K-Means** (*DM3*), mô hình huấn luyện nhanh gấp **`3.4×`** so với AHC (`2.03s` vs `6.97s`), đạt độ cô đặc nội tại tốt nhất (`QE = 9.778`, `Davies-Bouldin = 3.499`), giữ được **99.2% độ chính xác khác nghệ sĩ của vét cạn KNN** (`54.92%` vs `55.36%`), truy vấn nhanh gấp **`3.6×`** và giải thích trực tiếp cấu trúc khối chéo **Cụm bài hát × Cụm đặc trưng âm thanh** qua độ lệch Z-score có dấu.
3. **Ablation đặc trưng (`results/ablation_features.csv`):** Tích hợp `147` đặc trưng phổ/âm sắc `mean/std` của Librosa vào `8` đặc trưng EchoNest giúp tăng `Artist-Excluded P@10` thêm **`+8.0` đến `+8.5` điểm %** trên cả 3 mô hình (`46.5%–47.4%` → `54.9%–55.4%`).

## Năm biểu đồ 300-DPI thống nhất (`src/figures.py`)
1. `results/figures/fig1_test_model_comparison.png` — Đối sánh trực diện 3 mô hình trên tập Test (`Standard P@10`, `Artist-Excluded P@10`, `Query Latency`).
2. `results/figures/fig2_k_sensitivity.png` — Đường cong quét Validation $k \in \{8, 12, 16, 24, 36, 48\}$ (cả hai mô hình phân cụm cùng đạt đỉnh tại `k = 12`).
3. `results/figures/fig3_cocluster_heatmap.png` — Bản đồ nhiệt khối chéo `12 × 12` giữa Đồng cụm Bài hát và Đặc trưng âm thanh đặc trưng (Z-score).
4. `results/figures/fig4_ablation_and_genres.png` — Ablation `8` EchoNest vs. `155` đặc trưng thống nhất và phân rã độ chính xác theo 12 thể loại FMA.
5. `results/figures/fig5_ahc_dendrogram.png` — Cây phân cấp Ward Dendrogram cắt tại `k = 12` trên không gian `X_pca` (55 chiều) kèm thể loại ưu thế và độ tinh khiết từng cụm.
