# Nhật ký triển khai & Ghi chú viết Report — Member 3 (1-Way Clustering)

**Ngày:** 23/12/2026  
**Phạm vi:** Phase 3 (`src/models/clustering.py`, `tests/test_clustering.py`, `notebooks/02_one_way_clustering.ipynb`)

---

## 1. Tóm tắt kiến trúc & Thuật toán đã cài đặt
Triển khai 3 mô hình gợi ý nhạc Top-10 dựa trên **1-Way Clustering**, kế thừa `BaseRecommender` (`src/models/base.py`):

1. **`KMeansRecommender`** (`n_init=10`, `normalize_l2=True`, `random_state=42`)
   - Chuẩn hóa L2 từng vector bài hát (`X_norm`) khi `normalize_l2=True` (tương đương Spherical K-Means gần đúng với Cosine Similarity).
   - Đặt rõ `n_init=10` thay vì mặc định `"auto"` (`=1` trên `sklearn >= 1.4`) để tránh hội tụ vào cực tiểu địa phương.
2. **`MiniBatchKMeansRecommender`** (`batch_size=1024`, `n_init=10`, `normalize_l2=True`, `random_state=42`)
   - Dùng mini-batch để giảm thời gian huấn luyện trên $N = 13,129$ bài hát mà vẫn giữ chất lượng cụm tương đương K-Means.
3. **`AgglomerativeRecommender`** (`n_neighbors_conn=20`)
   - Dùng ma trận kết nối `kneighbors_graph(..., n_neighbors=20, include_self=False)` để giảm độ phức tạp bộ nhớ/thời gian khi phân cụm phân cấp trên 13,129 bài.
   - So sánh 2 chiến lược liên kết: `linkage="ward"` (`metric="euclidean"`) vs. `linkage="average"` (`metric="cosine"`).

---

## 2. Cơ chế gợi ý & Guardrails kỹ thuật (Nội dung đưa vào Report)
- **Gợi ý trong cụm (`_recommend_within_cluster`):**
  - Xếp hạng các bài hát cùng cụm theo Cosine Similarity giảm dần với bài query.
  - Luôn loại bỏ chính bài query (self-exclusion) và hỗ trợ `exclude_same_artist=True` (loại bỏ bài cùng nghệ sĩ để tránh rò rỉ dữ liệu nghệ sĩ).
- **Fallback khi cụm quá nhỏ:**
  - Nếu cụm gán cho bài query không đủ $k=10$ bài hợp lệ (đặc biệt khi bật `exclude_same_artist=True`), thuật toán tự động mở rộng sang **tâm cụm (centroid) gần nhất tiếp theo** theo thứ tự Cosine Similarity giảm dần cho đến khi đủ 10 bài.
- **Đánh giá công bằng 3 lớp (`src/evaluate.py`):**
  - *Internal metrics* (Davies-Bouldin, Quantization Error, Silhouette) luôn chấm trên cùng 1 không gian tham chiếu `X_pca.npy` (141 chiều).
  - *Cosine Similarity@10* luôn chấm trên cùng 1 không gian `X_std_full.npy` (421 chiều).
  - *External & RecSys metrics* chấm trên `val_queries` (886 bài, không trùng nghệ sĩ với tập huấn luyện/test).
- **Quy tắc chọn siêu tham số $k$ (Pareto Selection):**
  - Quét $k \in \{8, 12, 16, 24, 36, 48\}$ trên cả `X_pca` và `X_std_full`.
  - Chọn cấu hình tối đa hóa `artist_excl_genre_p10` (ưu tiên tiếp `genre_precision@10`) nhưng **bắt buộc thỏa mãn**:
    - `query_ms_per_track <= 0.25 * baseline_ms` (nhanh hơn Cosine KNN baseline ít nhất $4\times$)
    - `coverage@10 >= 0.30` (tránh suy biến về cụm quá lớn hoặc gợi ý lặp).

---

## 3. Tiến trình thực hiện
- [x] Pull code Phase 1 (`src/data_prep.py`) & Phase 2 (`src/models/base.py`, `src/evaluate.py`, `results/val_baseline.csv`).
- [x] Tải `fma_metadata.zip` và sinh bộ dữ liệu chuẩn `data/processed/` (`13,129` tracks, `X_pca` 141 chiều giữ 90.11% phương sai).
- [x] Viết `src/models/clustering.py` và `tests/test_clustering.py` (pass **9/9** unit test; toàn bộ nền tảng pass **42/42** test).
- [x] Tạo `notebooks/02_one_way_clustering.ipynb` (tương thích local & Google Colab Pro).
- [x] Chạy `notebooks/02_one_way_clustering.ipynb` xuất `results/val_clustering.csv`, `results/best_clustering.json`, và `results/figures/clustering_val_tradeoffs.png`.
- [x] Kiểm thử Test Pass 2 (`pytest -v tests/test_clustering.py` pass 9/9, `load_best_config` OK).
- [ ] Push lên GitHub (PR vào `main`).

---

## 4. Ghi chú số liệu sau khi chạy thí nghiệm (Đã chạy trên 48 cấu hình)
- **Mốc Baseline (`results/val_baseline.csv`):**
  - `std_full`: `P@10 = 0.5365`, `ExclArt P@10 = 0.4606`, `query_ms = 0.4215 ms` (ngưỡng $0.25\times \approx 0.1054\text{ ms}$)
  - `pca`: `P@10 = 0.5325`, `ExclArt P@10 = 0.4617`, `query_ms = 0.4698 ms` (ngưỡng $0.25\times \approx 0.1175\text{ ms}$)
- **Cấu hình tốt nhất được chọn theo luật Pareto (`results/best_clustering.json`):**
  - `kmeans`: `feature_set = std_full`, `n_clusters = 24` → `val_genre_p10 = 0.5095`, `ExclArt P@10 = 0.4641`, `Cov@10 = 0.371`, `query_ms = 0.0688 ms` (**6.1× nhanh hơn** baseline)
  - `minibatch_kmeans`: `feature_set = std_full`, `n_clusters = 16` → `val_genre_p10 = 0.5146`, `ExclArt P@10 = 0.4688`, `Cov@10 = 0.364`, `query_ms = 0.0682 ms` (**6.2× nhanh hơn** baseline)
  - `agglomerative`: `feature_set = std_full`, `n_clusters = 8`, `linkage = ward`, `metric = euclidean` → `val_genre_p10 = 0.5413`, `ExclArt P@10 = 0.4735`, `Cov@10 = 0.370`, `query_ms = 0.0803 ms` (**5.2× nhanh hơn** baseline, đồng thời **vượt cả Cosine KNN baseline** về `P@10` và `ExclArt P@10`)
- **Nhận xét chính cho Report & Slide:**
  - **Tốc độ vs Độ chính xác:** Vectorize tìm kiếm theo cụm giúp cả 3 mô hình nhanh hơn baseline **5–14×** (`0.03–0.08 ms/track` so với `0.42–0.47 ms/track`), thỏa mãn dư dả ngưỡng Pareto $\le 0.25\times$.
  - **PCA vs Full Features:** `X_std_full` (421 chiều) cho `P@10` và `ExclArt P@10` nhỉnh hơn `X_pca` (141 chiều) ở các mô hình được chọn; ngược lại `X_pca` giúp truy vấn nhanh hơn (~`0.03–0.04 ms/track` tại $k \ge 12$).
  - **AHC Ward/Euclidean vs Average/Cosine:** `ward/euclidean` chia cụm cân bằng, đạt chất lượng cao nhất (`P@10 = 0.5413`) và nhanh hơn; `average/cosine` bị hiện tượng cụm khổng lồ mất cân bằng (*chaining*) nên độ trễ `0.12–0.20 ms` (không đạt ngưỡng Pareto $0.25\times$) và thời gian `fit` lâu hơn nhiều.
