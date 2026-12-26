# Phase 5 · Kết quả đối sánh cuối cùng trên tập Test (849 truy vấn)

Bộ kết quả đánh giá cuối cùng cho kiến trúc tinh gọn đối sánh **Baseline (`CosineKNNBaseline`)**, **1-Way Hierarchical Clustering (`AgglomerativeRecommender`, Ward `k=8`)** và **2-Way Spectral Co-clustering (`SpectralCoclusteringRecommender`, `k=12` với quy tâm Z-score hai phía)** trên danh mục `13,129` bài FMA đã tích hợp tập nhãn gốc đa thể loại `genres_top_all` từ `genres.csv` (`unlabeled_rate@10 = 0.0%`).

## Điểm nhấn kết quả trên 849 truy vấn Test tách biệt nghệ sĩ

| Mô hình | Không gian | Purity ↑ | ARI ↑ | Multi-Label P@10 ↑ | Loại cùng nghệ sĩ P@10 ↑ | Coverage@10 ↑ | Fit (s) ↓ | Truy vấn (ms/bài) ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `cosine_knn` (Baseline) | `std_full` | — | — | 59.95% | 54.12% | 36.58% | 0.014 | 0.1658 |
| `agglomerative` (1-Way AHC Ward, `k=8`) | `std_full` | 50.53% | **0.1765** | **59.96%** | **55.09%** | **37.89%** | 11.385 | 0.0572 (**2.9×** nhanh hơn) |
| `spectral_coclustering` (2-Way SVD+K-Means, `k=12`) | `bi_minmax` | **53.79%** | 0.1039 | 58.26% | **54.95%** | 36.48% | **0.298** (**38×** nhanh hơn AHC) | **0.0230** (**7.2×** nhanh hơn KNN) |

- **Giải quyết triệt để `28.7%` bài thiếu `genre_top`:** Tích hợp `genres.csv['top_level']` (*DM2 Data Integration*) khôi phục 100% tập thể loại gốc cho `3,774` bài đa thể loại, xóa bỏ tình trạng phạt `0` điểm oan và nâng P@10 toàn hệ thống thêm `+13%` đến `+18.7%`.
- **Cả 1-Way AHC lẫn 2-Way Spectral Co-clustering đều vượt Baseline `CosineKNN (std_full)` khi loại bài cùng nghệ sĩ** (`55.09%` và `54.95%` so với `54.12%`).
- **Đánh đổi phức tạp tính toán đúng lý thuyết *DM3*:** AHC Ward tốn `11.38s` ($O(N^2)$) để đạt `ARI` và `Coverage@10` cao nhất, trong khi Spectral Co-clustering (`k=12` khớp đúng 12 thể loại FMA) dùng phân rã SVD + K-Means chỉ mất `0.30s` huấn luyện, truy vấn nhanh gấp `7.2×` Baseline (`0.0230 ms/bài`), đạt `Purity` cao nhất (`53.79%`) và giải thích trực tiếp cặp **Đồng cụm Bài hát × Đặc trưng âm thanh**.

## Ba biểu đồ trung tâm cho Báo cáo & Slide (`src/report_figures.py`)
1. `results/figures/fig1_test_model_comparison.png` — So sánh độ chính xác Multi-Label P@10, Artist-Excluded P@10 và tốc độ truy vấn của 3 mô hình trên tập Test.
2. `results/figures/fig2_k_sensitivity.png` — Đường cong quét số cụm $k \in \{8, 12, 16, 24, 36, 48\}$ trên tập Validation (AHC đạt đỉnh tại `k=8`, Spectral Co-clustering đạt đỉnh rõ rệt tại `k=12`).
3. `results/figures/fig3_cocluster_heatmap.png` — Bản đồ nhiệt khối chéo `12 × 12` giữa Đồng cụm Bài hát và Đặc trưng âm thanh đặc trưng.

## Tệp kết quả được khóa SHA-256 (`results/final_eval_manifest.json`)
- `results/test_metrics_overall.csv` (`5` dòng: 3 không gian KNN + 1 AHC + 1 Spectral Co-clustering)
- `results/test_metrics_by_genre.csv` (`60` dòng: 5 cấu hình × 12 thể loại)
- `results/ablation_features.csv` (`8` dòng: 5 cấu hình đầy đủ + 3 cấu hình EchoNest-8)
- `results/case_studies.csv` (`400` dòng: 4 bài mẫu × 5 cấu hình × 2 chế độ nghệ sĩ × Top-10, kèm `genres_top_all` và `genre_match`)
- `results/bicluster_profiles.csv` (`32` dòng: 4 đồng cụm hàng lớn nhất × 8 đặc trưng tương phản mạnh nhất)
- `results/bicluster_export.npz` (`coclust_row_labels`, `coclust_col_labels`)
