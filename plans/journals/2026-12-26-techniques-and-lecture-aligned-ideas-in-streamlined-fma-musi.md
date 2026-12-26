---
title: Techniques and lecture-aligned ideas in streamlined FMA music recommender
date: 2026-12-26
summary: Tổng hợp các kỹ thuật DM2–DM3 sử dụng và ý tưởng cốt lõi sau khi khôi phục nhãn đa thể loại genres.csv và tinh gọn còn AHC + Spectral Co-clustering.
---

# Techniques and lecture-aligned ideas in streamlined FMA music recommender

## What happened

1. **Nguyên nhân gốc rễ của `28.7%` bài khuyết `genre_top`:** Trong `13,129` bài FMA, `3,774` bài có `genre_top = NaN` không phải bài vô nhãn mà là các bài giao thoa `2–5` thể loại gốc (cột `genre_top` của FMA chỉ điền khi bài hát thuộc đúng 1 thể loại gốc duy nhất). Chấm điểm đơn nhãn cũ khiến `52%–55%` gợi ý đúng thể loại ở nhóm này bị phạt `0` điểm oan.
2. **Điểm nghẽn không gian con của Bi-clustering:** Trọng số một phía `max(0, mu_r - global_mean)` trên ma trận `[0, 1]` chưa quy tâm tại `src/models/biclustering.py` bỏ sót toàn bộ các đặc trưng định hình cụm bằng giá trị thấp (như năng lượng/ZCR thấp ở cụm Acoustic, Folk, Classical).
3. **Tinh gọn kiến trúc bám sát bài giảng `~/workspace/ml2/lecture`:** Loại bỏ các mô hình dư thừa/ngoài phạm vi slide chính (`KMeansRecommender`, `MiniBatchKMeansRecommender`, `SpectralBiclusteringRecommender`, `NMFSoftBiclusteringRecommender`), chỉ giữ lại **1 mô hình Clustering (`AgglomerativeRecommender`)** và **1 mô hình Bi-clustering (`SpectralCoclusteringRecommender`)** đối sánh trực tiếp với **`CosineKNNBaseline`**.

## Techniques used & Core Ideas

1. **Hierarchical Multi-Label Genre Integration (`src/config.py`, `src/data_prep.py` — *DM2: Data Integration*):**
   - *Ý tưởng:* Tra ngược danh sách ID thể loại trong `tracks.csv[('track', 'genres_all')]` lên nút gốc `top_level` của `genres.csv` để khôi phục tập thể loại gốc `genres_top_all` cho **100% (`13,129/13,129`) bài hát** (`unlabeled_rate@10 = 0.0%`), giữ tách biệt hoàn toàn khỏi ma trận đặc trưng `X_*` để bảo toàn bản chất học không giám sát.
2. **Outlier Clipping, Post-Clip Variance/Correlation Filter & Dual Scaling (`src/data_prep.py` — *DM2 & DM2.5: Cleaning, Normalization, Filter Selection*):**
   - *Ý tưởng:* Cắt ngoại lai phân vị `1%–99%` trước để lộ diện và loại bỏ `24` cột suy biến hằng số (`std == 0`), sau đó cắt bỏ `81` cột đa cộng tuyến (`|r| > 0.95`, ưu tiên giữ `8` cột EchoNest và thống kê `mean/std` của Librosa). Sinh song song `StandardScaler` (`X_std_full`: `421` chiều quy tâm phương sai đơn vị) và `MinMaxScaler([0, 1])` (`X_bi_minmax`: `155` chiều không âm cho đồng phân cụm).
3. **Principal Component Analysis — PCA 90% (`src/data_prep.py` — *DM3: Dimensionality Reduction*):**
   - *Ý tưởng:* Chiếu dữ liệu đã quy tâm lên `141` vector riêng trực chuẩn mang `90.11%` tổng phương sai nhằm nén nhiễu chiều cao và tạo một không gian tham chiếu chung duy nhất để đo công bằng các chỉ số nội tại giữa các mô hình.
4. **Matched-Space Cosine KNN Baseline (`src/models/baseline.py` — *DM2: Data Similarity*):**
   - *Ý tưởng:* Chuẩn hóa L2 từng vector đặc trưng để đưa độ tương đồng Cosine về tích vô hướng $\hat{x}_q^\top \hat{x}_c$ và vét cạn Top-10 chính xác trên toàn danh mục làm mốc chuẩn về chất lượng và độ trễ.
5. **1-Way Agglomerative Hierarchical Clustering — AHC Ward + k-NN Graph (`src/models/clustering.py` — *DM3: Hierarchical Clustering*):**
   - *Ý tưởng:* Gộp cụm phân cấp từ dưới lên (*bottom-up dendrogram*) trên đồ thị láng giềng `20-NN` theo tiêu chuẩn **Ward** (tối thiểu hóa độ tăng phương sai nội cụm sau mỗi bước gộp). Khi truy vấn chỉ tìm kiếm lân cận Cosine bên trong cụm của bài hạt giống (`k = 8`, tự động mở rộng sang tâm cụm gần nhất nếu thiếu ứng viên khác nghệ sĩ), giúp lọc nhiễu xuyên cụm và giảm không gian tìm kiếm.
6. **2-Way Spectral Co-clustering — Bipartite SVD + K-Means (`src/models/biclustering.py` — *DM2 Normalization + DM3 SVD + DM3 K-Means*):**
   - *Ý tưởng:* Xem ma trận không âm `Bài hát × Đặc trưng` $A$ như đồ thị hai phía, chuẩn hóa đối xứng hàng–cột $A_n = R^{-1/2} A C^{-1/2}$, dùng phân rã **SVD** ($A_n = U \Sigma V^\top$) nhúng đồng thời cả bài hát lẫn đặc trưng âm thanh vào cùng không gian vector kỳ dị rồi gom bằng **K-Means** thành `k = 12` khối chéo (*co-clusters*), giải thích trực tiếp nhóm bài hát nào gắn với nhóm đặc trưng âm thanh nào.
7. **DM3 Centered Two-Sided Subspace Contrast (`src/models/biclustering.py` — *DM3: Mean, Std & Center of Gravity*):**
   - *Ý tưởng:* Khi xếp hạng bài hát trong từng đồng cụm $r$, quy tâm ma trận về tâm trọng lực Z-score $\tilde{X}_{i,f} = (X_{i,f} - \mu_f)/\sigma_f$ và đặt trọng số đặc trưng hai phía $w_f^{(r)} = \frac{|\tilde{\mu}_f^{(r)}|}{\tilde{\sigma}_f^{(r)} + 0.25} + 0.1$. Nhờ lấy trị tuyệt đối độ lệch chuẩn hóa chia cho độ phân tán nội cụm, mô hình bắt được cả đặc trưng **cao đặc trưng** lẫn **thấp đặc trưng** với độ trễ tiền tính toán chỉ `0.023 ms/bài`.
8. **3-Layer Validation & Artist-Disjoint De-biasing (`src/evaluate.py`, `src/run_final_eval.py` — *DM3: Clustering Quality*):**
   - *Ý tưởng:* Kiểm định chéo trên 3 tầng độc lập — **Nội tại** (`Davies-Bouldin`, `Quantization Error`, `Silhouette` trên `X_pca`), **Ngoại tại** (`Purity/Accuracy`, `Rand Index`, `ARI`, `Jaccard` trên bảng tiếp liên `9,355` bài đơn nhãn) và **Gợi ý Top-10** trên `849` truy vấn test tách biệt nghệ sĩ (đo cả `Multi-Label P@10` tiêu chuẩn và `exclude_same_artist=True` để loại bỏ lối tắt trùng nghệ sĩ/album).

## Decision & Impact

- Chốt cấu hình từ tập Validation (`886` truy vấn): `AgglomerativeRecommender(n_clusters=8, linkage="ward")` trên `std_full` và `SpectralCoclusteringRecommender(n_clusters=12)` trên `bi_minmax` (trùng khít 12 thể loại FMA).
- Kết quả trên tập Test (`849` truy vấn tách biệt nghệ sĩ, `unlabeled_rate@10 = 0.0%`):
  - **Cosine KNN (`std_full`):** `P@10 = 59.95%`, `Artist-Excl P@10 = 54.12%`, `query = 0.1658 ms/bài`.
  - **1-Way AHC Ward (`k=8`):** `P@10 = 59.96%`, `Artist-Excl P@10 = 55.09%` (vượt Baseline), `ARI = 0.1765`, `Coverage@10 = 37.89%`, `fit = 11.38s`, `query = 0.0572 ms/bài` (`2.9×` nhanh hơn KNN).
  - **2-Way Spectral Co-clustering (`k=12`):** `P@10 = 58.26%`, `Artist-Excl P@10 = 54.95%` (vượt Baseline `std_full`, tăng `+18.48` điểm % so với trước nâng cấp), `Purity = 53.79%`, `fit = 0.30s` (`38×` nhanh hơn AHC), `query = 0.0230 ms/bài` (`7.2×` nhanh hơn KNN).
- Toàn bộ **56/56** unit tests (`pytest -v`) và kiểm tra SHA-256 manifest đều vượt qua 100%.

## Next steps

- Đưa bảng tổng hợp 8 kỹ thuật và 3 biểu đồ tinh gọn (`results/figures/fig1_test_model_comparison.png`, `fig2_k_sensitivity.png`, `fig3_cocluster_heatmap.png`) vào báo cáo cuối và slide thuyết trình.
- Thực hiện lượt chạy kiểm tra cuối cùng ("Restart & Run All") trên môi trường Colab sạch trước khi đóng băng bản nộp.

> Historical work record — not durable authority. Prefer docs/specs/ADRs for current decisions.
