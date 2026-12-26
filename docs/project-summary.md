# Tóm tắt Dự án: Content-Based Music Recommendation trên FMA (1-Way Clustering vs. 2-Way Co-clustering)

Tài liệu này tổng hợp kiến trúc dữ liệu, các quyết định kỹ thuật (*WHY*), ý tưởng cốt lõi của từng phương pháp và kết quả đối sánh thực nghiệm của hệ thống gợi ý nhạc Top-10 trên bộ dữ liệu **Free Music Archive (`fma_metadata.zip`)**, bám sát chuỗi bài giảng *DM 2 – DM 2.5 – DM 3*.

---

## 1. Bài toán & Bản đồ Mã nguồn (WHERE)

- **Bài toán:** Với một bài hát truy vấn $q$, gợi ý danh sách **Top-10 bài hát tương đồng nhất về nội dung âm thanh** từ kho ứng viên `13,129` bài, đặt trong bối cảnh đối sánh công bằng giữa:
  1. **Tìm kiếm vét cạn toàn cục** (`CosineKNNBaseline` — mốc chuẩn tham chiếu).
  2. **Phân cụm 1 chiều theo Bài hát** (`AgglomerativeRecommender` — 1-Way AHC Ward).
  3. **Đồng phân cụm 2 chiều Bài hát × Đặc trưng** (`SpectralCoclusteringRecommender` — 2-Way Spectral Co-clustering).
- **Chủ sở hữu thực thi (Executable Owners):**
  - Cấu hình đường dẫn, seed (`SEED = 42`) & giải nén an toàn dữ liệu thô: [`src/config.py`](../src/config.py)
  - Tích hợp 4 bảng FMA, khôi phục nhãn đa thể loại, làm sạch đặc trưng & chiếu PCA/Scaling: [`src/data_prep.py`](../src/data_prep.py)
  - Giao diện mô hình chung, tìm kiếm Cosine `float64` & định tuyến/fallback nội cụm: [`src/models/base.py`](../src/models/base.py)
  - 3 mô hình đối sánh: [`src/models/baseline.py`](../src/models/baseline.py), [`src/models/clustering.py`](../src/models/clustering.py), [`src/models/biclustering.py`](../src/models/biclustering.py)
  - Khung đánh giá 3 lớp (*Internal, External, RecSys*): [`src/evaluate.py`](../src/evaluate.py)
  - Đánh giá tập Test khóa cứng, Ablation đặc trưng & Case studies: [`src/run_final_eval.py`](../src/run_final_eval.py)
  - Sinh 5 biểu đồ báo cáo 300-DPI: [`src/figures.py`](../src/figures.py)

---

## 2. Tổng quan Dataset (`13,129` bài hát)

Pipeline [`run_data_prep()`](../src/data_prep.py) lấy phần giao theo `track_id` của 4 bảng CSV trong `fma_metadata.zip` (`tracks.csv` ∩ `genres.csv` ∩ `echonest.csv` ∩ `features.csv`), thu được **`13,129` bài hát** từ **`2,876` nghệ sĩ** và **`2,441` album**.

### 2.1. Các nhóm thông tin lưu trữ
1. **Bảng Metadata & Nhãn** (`data/processed/tracks_meta.parquet` — `13,129 × 12` cột):
   - *Định danh & ngữ cảnh:* `row_idx` (`0..13128`), `track_id`, `title`, `artist`, `artist_id`, `album`, `listens`, `tempo` (BPM gốc chưa cắt phân vị để phục vụ phân tích định tính).
   - *Nhãn thể loại:* `genre_top` (nhãn đơn), `genres_top_all` (danh sách nhãn gốc ghép bằng `|`), `is_labeled` (cờ bài đơn nhãn).
   - *Phân chia tập dữ liệu gốc (`split`):* `training` (`10,728` bài), `validation` (`1,108` bài), `test` (`1,293` bài).
2. **Tập đặc trưng âm thanh thống nhất** (`data/processed/feature_names.json` — **`156` cột thô → `155` cột sạch**):
   - **`8` đặc trưng mức cao EchoNest** (`echonest.csv`): `acousticness`, `danceability`, `energy`, `instrumentalness`, `liveness`, `speechiness`, `tempo`, `valence`.
   - **`148` thống kê cơ bản (`mean` & `std`) từ Librosa** (`features.csv`, còn `147` cột sau lọc tương quan), thuộc **11 họ đặc trưng**:
     - *Âm sắc phổ:* `mfcc` (`40` cột = 20 hệ số × `mean/std`).
     - *Hòa âm & cao độ:* `chroma_cens` (`24`), `chroma_cqt` (`24`), `chroma_stft` (`24`), `tonnetz` (`12`).
     - *Hình dạng phổ & năng lượng:* `spectral_contrast` (`14`), `rmse` (`2`), `spectral_bandwidth` (`2`), `spectral_centroid` (`2`), `zcr` (`2`), `spectral_rolloff` (`2` cột thô → còn `1` cột `spectral_rolloff_std_01`).

### 2.2. Số lượng Class (Thể loại) & Cấu trúc Nhãn 2 tầng
- **Tầng đơn nhãn (`9,355` bài có `is_labeled = True`, chiếm `71.25%`) — gồm đúng `12` class `genre_top`** (phân bố lệch *long-tail*):

  | Class (`genre_top`) | Số bài | Tỷ trọng (trên 9,355) | Class (`genre_top`) | Số bài | Tỷ trọng (trên 9,355) |
  |---|---:|---:|---|---:|---:|
  | **Rock** | 3,892 | 41.60% | **Classical** | 265 | 2.83% |
  | **Electronic** | 2,170 | 23.20% | **Jazz** | 241 | 2.58% |
  | **Hip-Hop** | 910 | 9.73% | **International** | 133 | 1.42% |
  | **Folk** | 874 | 9.34% | **Instrumental** | 84 | 0.90% |
  | **Old-Time / Historic** | 357 | 3.82% | **Blues** | 66 | 0.71% |
  | **Pop** | 346 | 3.70% | **Experimental** | 17 | 0.18% |

- **Tầng đa thể loại (`3,774` bài có `genre_top = None`, chiếm `28.75%`):** Trong thiết kế của FMA, bài hát mang từ 2 nhánh thể loại gốc trở lên sẽ bị để trống `genre_top`. Hàm [`parse_track_top_genres()`](../src/data_prep.py) ánh xạ toàn bộ danh sách `genres_all` qua cột `top_level` của `genres.csv`, khôi phục **100% nhãn thể loại gốc (`13,129/13,129` bài)** vào cột `genres_top_all` (`9,355` bài 1 nhãn; `2,959` bài 2 nhãn; `756` bài 3 nhãn; `59` bài 4–5 nhãn; phủ đủ **16 thể loại gốc** của FMA khi tính thêm *Country, Easy Listening, Soul-RnB, Spoken* ở các bài lai ghép).
- **Tập truy vấn đánh giá** (`data/processed/query_indices.json`): Rút trích các bài đơn nhãn từ split tương ứng, gồm **`886` truy vấn `validation`** và **`849` truy vấn `test`**.

---

## 3. Các lựa chọn kỹ thuật, Lý do & Đánh đổi (WHY & Rejected Alternatives)

1. **Thống nhất `155` đặc trưng (`mean/std`) thay vì dùng đủ `518` cột Librosa:**
   - *Quyết định:* Chỉ lấy thống kê bậc 1–2 (`mean`, `std`) từ Librosa ghép với `8` cột EchoNest, sau đó chạy chuỗi làm sạch 3 bước trong [`clean_and_filter_features()`](../src/data_prep.py): cắt ngoại lai phân vị `1%–99%` (*DM2*) → lọc phương sai bằng 0 (*DM2.5*, loại 0 cột) → lọc đa cộng tuyến `|r| > 0.95` (*DM2.5/DM3*, loại `spectral_rolloff_mean_01`).
   - *Lý do & Phương án bác bỏ:* Các thống kê bậc cao (`skew`, `kurtosis`, `min`, `max`) trong bản thử nghiệm 421 cột chứa nhiều nhiễu cực trị và làm lệch cán cân khi so với mô hình Bi-clustering. Chuẩn hóa về chung một gốc `155` cột đảm bảo mọi chênh lệch kết quả đến từ bản chất thuật toán.
2. **Ba biểu diễn ma trận chuyên biệt từ cùng gốc `155` cột** ([`build_feature_matrices()`](../src/data_prep.py), cấm tuyệt đối cột nhãn xuất hiện trong `X`):
   - `X_std.npy` (`13,129 × 155`, Z-score): cân bằng đơn vị đo cho tìm kiếm Cosine toàn cục.
   - `X_pca.npy` (`13,129 × 55`, **PCA giữ `90.24%` phương sai**): khử ~10% phương sai nhiễu nhỏ và trực giao hóa trục tọa độ, tạo điều kiện tối ưu cho khoảng cách Euclidean của liên kết Ward (*DM3 PCA 80–90%*).
   - `X_minmax.npy` (`13,129 × 155`, `[0, 1]`): đảm bảo ma trận trọng số không âm cho phép chuẩn hóa bậc đồ thị hai phía $\mathbf{R}^{-1/2}\mathbf{A}\mathbf{C}^{-1/2}$.
3. **Kiểm soát rò rỉ nghệ sĩ kép (`Artist-Disjoint` + `exclude_same_artist=True`):**
   - Các bài hát cùng nghệ sĩ thường có âm sắc giọng hát/nhạc cụ và khâu mastering gần như trùng khớp (hiệu ứng album). Do đó, bên cạnh việc đảm bảo `val_queries` và `test_queries` tách biệt `artist_id` 100%, hàm [`select_best_config()`](../src/evaluate.py) chọn siêu tham số tối ưu dựa trên **`Artist-Excluded Genre P@10`** (loại toàn bộ ứng viên trùng `artist_id` với bài truy vấn).
4. **Độ đo `Multi-Label Genre P@10`:**
   - Ứng viên $r$ được tính là gợi ý đúng thể loại của truy vấn $q$ khi `genre_top(q) ∈ genres_top_all(r)`. Nếu chỉ so khớp trên `genre_top`, `28.75%` kho nhạc đa thể loại sẽ bị tính sai giả tạo dù mang đúng thể loại gốc của bài truy vấn.
5. **Xếp hạng Cosine `float64` nội cụm & Cơ chế mở rộng tâm cụm (`Centroid Fallback`):**
   - [`recommend_within_clusters()`](../src/models/base.py) dùng chung phép nhân ma trận L2-normalized ở `float64` (tie-break tất định theo chỉ số bài hát) cho cả 1-Way AHC và 2-Way Co-clustering. Khi một cụm không đủ $k=10$ bài hợp lệ (nhất là khi lọc bỏ bài cùng nghệ sĩ), thuật toán tự động mở rộng sang các cụm kế tiếp theo thứ tự giảm dần Cosine giữa truy vấn và **tâm cụm (centroid)**.
6. **Các nhánh kỹ thuật đã loại bỏ sau thực nghiệm đối chứng:**
   - *AHC liên kết `average` với khoảng cách Cosine:* gây hiện tượng *chaining* (hợp nhất dây chuyền tạo một cụm khổng lồ và nhiều cụm vụn), làm chậm truy vấn và giảm độ chính xác so với liên kết Ward.
   - *Nhân trọng số khuếch đại cột ghép cặp tự chế trong Co-clustering:* làm độ đo tương đồng tập trung quá hẹp vào vài cột đặc trưng, giảm khả năng tổng quát hóa trên Validation/Test so với Cosine trên Z-score chuẩn.

---

## 4. Các Method áp dụng & Idea chính của từng Method

### 4.1. Baseline — `CosineKNNBaseline` ([`src/models/baseline.py`](../src/models/baseline.py))
- **Không gian hoạt động:** `X_std` (`13,129 × 155`, Z-score).
- **Idea chính:** Chuẩn hóa L2 từng vector bài hát $\hat{\mathbf{x}}_i = \mathbf{x}_i / \|\mathbf{x}_i\|_2$, tính độ tương đồng Cosine chính xác $\cos(\mathbf{q}, \mathbf{c}) = \hat{\mathbf{q}}^\top \hat{\mathbf{c}}$ giữa bài truy vấn với **toàn bộ `13,129` bài hát** theo lô (`batch_size = 512`), rồi trích Top-10 bằng `np.partition`.
- **Đặc điểm:** Không chia cụm nên không chịu sai số phân hoạch biên cụm, nhưng độ phức tạp truy vấn tuyến tính theo toàn kho nhạc $\mathcal{O}(N \cdot D)$.

### 4.2. 1-Way Clustering — `AgglomerativeRecommender` ([`src/models/clustering.py`](../src/models/clustering.py))
- **Không gian hoạt động:** `X_pca` (`13,129 × 55`, giữ `90.24%` phương sai); cấu hình chọn từ Validation: `n_clusters = 12`, `linkage = "ward"`.
- **Idea chính:**
  - Phân cụm **1 chiều** (chỉ gom nhóm các hàng — bài hát) theo hướng tích tụ từ dưới lên (*Bottom-up Agglomerative Hierarchical Clustering*).
  - Xuất phát từ $N$ cụm đơn, mỗi bước gộp hai cụm $(A, B)$ có mức tăng **tổng bình phương sai số nội cụm (Ward's minimum variance / SSE)** nhỏ nhất:
    $$\Delta \text{SSE}(A, B) = \frac{|A| \cdot |B|}{|A| + |B|} \|\boldsymbol{\mu}_A - \boldsymbol{\mu}_B\|_2^2$$
  - Khi gợi ý, mô hình chỉ xét các bài hát cùng cụm với bài truy vấn $q$ trên `X_pca`. Nhờ Ward tạo các cụm cầu gọn và cân bằng trên không gian PCA đã khử nhiễu, bước định tuyến cụm vừa giảm không gian tìm kiếm trung bình ~12 lần, vừa loại bỏ các lân cận nhiễu khác thể loại.

### 4.3. 2-Way Bi-clustering — `SpectralCoclusteringRecommender` ([`src/models/biclustering.py`](../src/models/biclustering.py))
- **Không gian hoạt động:** `X_minmax` (`13,129 × 155`, không âm `[0, 1]`); cấu hình chọn từ Validation: `n_clusters = 12`, `n_init = 10`, `random_state = 42`.
- **Idea chính (Đồng phân cụm phổ đồ thị hai phía — Dhillon, 2001):**
  - Trong âm nhạc, mỗi nhóm bài hát thường được đặc trưng bởi **một tập con các thuộc tính âm thanh đi kèm** (ví dụ: nhạc điện tử/hip-hop gắn với biến thiên phổ cao và nhịp mạnh; nhạc acoustic/folk gắn với `echo_acousticness` cao và năng lượng phổ tần cao thấp). Phân cụm 1 chiều đối xử đồng đều với mọi cột, trong khi **Co-clustering phân hoạch đồng thời cả Hàng (Bài hát) lẫn Cột (Đặc trưng)**.
  - Xem ma trận không âm $\mathbf{A} \in [0, 1]^{N \times D}$ là ma trận kề trọng số của **đồ thị hai phía (bipartite graph)** giữa tập đỉnh Bài hát và tập đỉnh Đặc trưng. Bài toán tối ưu cắt đồ thị chuẩn hóa (*Normalized Cut*) được giải qua 3 bước:
    1. **Chuẩn hóa hai phía:** $\mathbf{A}_n = \mathbf{R}^{-1/2} \mathbf{A} \mathbf{C}^{-1/2}$ với $\mathbf{R} = \text{diag}(\text{tổng hàng})$, $\mathbf{C} = \text{diag}(\text{tổng cột})$.
    2. **Phân rã giá trị kỳ dị (SVD):** Trích xuất các vector kỳ dị trái $\mathbf{U}$ và phải $\mathbf{V}$ của $\mathbf{A}_n$, nhúng cả bài hát và đặc trưng vào chung một không gian phổ chiều thấp ($\lceil \log_2 k \rceil$ chiều).
    3. **K-Means trên không gian phổ hợp nhất:** Gán nhãn đồng thời cho bài hát (`row_labels_`) và đặc trưng (`column_labels_`), hình thành **cấu trúc khối chéo $k \times k$ (*block-diagonal*)** ghép cặp trực tiếp cụm bài hát $c$ với cụm đặc trưng âm thanh $c$.
  - **Xếp hạng & Khả năng giải thích:** Khi gợi ý trong cụm hàng $c$, mô hình dùng Cosine trên ma trận chuẩn hóa Z-score `X_z_` để bảo toàn hướng lệch âm/dương quanh trung bình toàn cục. Phương thức `get_bicluster_profile()` xuất trực tiếp các đặc trưng có $|Z|$ nổi bật nhất của từng đồng cụm (`results/bicluster_profiles.csv`), giải thích tường minh lý do âm học đằng sau mỗi cụm nhạc.

---

## 5. Khung Đánh giá 3 Lớp (*DM3*) & Tóm tắt Kết quả

Hệ thống đánh giá tại [`src/evaluate.py`](../src/evaluate.py) đo lường trên 3 lớp:
1. **Internal Validation** (trên không gian chung `X_pca`): *Quantization Error* (`QE` ↓), *Davies-Bouldin Index* (`DB` ↓).
2. **External Validation** (trên `9,355` bài đơn nhãn đối chiếu 12 lớp `genre_top`): *Purity / Accuracy* (↑), *NMI* trung bình nhân (↑), *Rand Index*, *Jaccard Index*, *ARI* (↑).
3. **RecSys Evaluation** (trên `849` truy vấn Test tách biệt nghệ sĩ): *Multi-Label Genre P@10* (↑), *Artist-Excluded Genre P@10* (↑), *Coverage@10* (↑), *Fit Time* (s ↓), *Query Latency* (ms/bài ↓).

### Kết quả thực nghiệm trên tập Test (`results/test_metrics_overall.csv`)
Khi quét $k \in \{8, 12, 16, 24, 36, 48\}$ trên tập Validation (`886` truy vấn), **cả 1-Way AHC và 2-Way Co-clustering đều tự động đạt cực đại `Artist-Excluded Genre P@10` tại `k = 12`** — trùng khớp tự nhiên với **12 thể loại gốc đơn nhãn** của FMA:

| Mô hình | Không gian | QE ↓ | DB ↓ | Purity ↑ | NMI ↑ | ARI ↑ | Genre P@10 ↑ | Artist-Excl P@10 ↑ | Coverage@10 ↑ | Fit (s) ↓ | Truy vấn (ms/bài) ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cosine_knn` (Baseline) | `X_std` (155-D) | — | — | — | — | — | **60.20%** | 55.36% | 37.55% | **0.015** | 0.1623 |
| `agglomerative` (1-Way Ward, `k=12`) | `X_pca` (55-D) | 9.967 | 3.753 | **55.15%** | **0.2080** | **0.1168** | 59.60% | **55.43%** | **39.48%** | 6.972 | **0.0362** (**4.5×** nhanh hơn) |
| `spectral_coclustering` (2-Way, `k=12`) | `X_minmax` (155-D) | **9.778** | **3.499** | 53.79% | 0.2014 | 0.1039 | 58.35% | 54.92% | 38.50% | 2.026 (**3.4×** nhanh hơn AHC) | 0.0451 (**3.6×** nhanh hơn KNN) |

### Đúc kết học thuật chính
- **1-Way AHC Ward (`X_pca`, 55 chiều):** Đạt độ khớp thể loại ngoại tại cao nhất (`Purity = 55.15%`, `NMI = 0.2080`), độ phủ kho nhạc rộng nhất (`39.48%`), truy vấn nhanh gấp **`4.5×`** và đạt **`Artist-Excluded P@10` cao nhất (`55.43%`, nhỉnh hơn cả KNN vét cạn `55.36%`)**.
- **2-Way Spectral Co-clustering (`X_minmax`, 155 chiều):** Nhờ SVD + K-Means, thời gian huấn luyện nhanh gấp **`3.4×`** so với AHC (`2.03s` vs `6.97s`), đạt chất lượng nội tại tốt nhất (`QE = 9.778`, `DB = 3.499`), giữ **`99.2%`** độ chính xác khác nghệ sĩ của KNN (`54.92%` vs `55.36%`), truy vấn nhanh gấp **`3.6×`** và **giải thích trực tiếp cặp Đồng cụm Bài hát × Đặc trưng âm thanh** (xem `results/figures/fig3_cocluster_heatmap.png`).
- **Ablation Đặc trưng (`results/ablation_features.csv`):** So với việc chỉ dùng `8` đặc trưng EchoNest (`Artist-Excluded P@10` từ `46.49%` đến `47.37%`), việc tích hợp thêm `147` đặc trưng phổ/hòa âm `mean/std` của Librosa giúp tăng độ chính xác thêm **`+8.0` đến `+8.5` điểm %** trên cả 3 mô hình.
