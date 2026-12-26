# Clustering and Bi-clustering Approaches for Music Recommendation (FMA)

Dự án **ML2** xây dựng và so sánh hệ thống **Content-Based Music Recommendation (Top-10)** dùng **1-Way Hierarchical Clustering (AHC)** và **2-Way Spectral Co-clustering** trên bộ dữ liệu **FMA (`fma_metadata.zip`)**, bám sát chuỗi bài giảng *DM2 – DM2.5 – DM3* của TS. Đoàn Nhật Quang.

## 1. Phạm vi & Kiến trúc hệ thống
- **Dataset (`13,129` bài hát):** Giao của `tracks.csv` ∩ `genres.csv` ∩ `echonest.csv` ∩ `features.csv`:
  - `9,355` bài có nhãn đơn `genre_top` thuộc 12 thể loại (tách biệt nghệ sĩ 100% giữa `886` truy vấn `validation` và `849` truy vấn `test`).
  - `3,774` bài (`28.7%`) pha trộn đa thể loại (`genre_top = NaN`) được khôi phục **100% tập thể loại gốc `genres_top_all`** qua cây phân cấp `genres.csv['top_level']` (*DM2 Data Integration*), đưa `unlabeled_rate@10` về **`0.0%`**.
  - Đặc trưng âm thanh: `8` đặc trưng mức cao EchoNest (gồm BPM `tempo` & `instrumentalness`) + `518` đặc trưng âm thanh `librosa`.
- **Tiền xử lý (*DM2 – DM2.5 – DM3*):**
  - Cắt ngoại lai phân vị `1%–99%` → loại bỏ 24 cột phương sai bằng 0 (`std == 0`) → lọc tương quan dư thừa (`|r| > 0.95`) → `StandardScaler` (`X_std_full`: `13,129 × 421`) & `MinMaxScaler([0, 1])` (`X_bi_minmax`: `13,129 × 155`) → giảm chiều **PCA** giữ `90.11%` phương sai (`X_pca`: `13,129 × 141`).
- **3 Mô hình đối sánh trực tiếp:**
  1. **Baseline (`CosineKNNBaseline`):** Tìm kiếm lân cận Cosine chính xác (*DM2 Data Similarity*).
  2. **1-Way Clustering (`AgglomerativeRecommender`):** Phân cụm phân cấp AHC (`ward` / `average` với đồ thị kết nối k-NN, *DM3 Clustering*).
  3. **2-Way Bi-clustering (`SpectralCoclusteringRecommender`):** Đồng phân cụm khối chéo **Bài hát × Đặc trưng** bằng chuẩn hóa ma trận + **SVD** + **K-Means** (*DM2 Normalization + DM3 SVD + DM3 K-Means*), kết hợp xếp hạng không gian con quy tâm Z-score tương phản hai phía (*DM3 Statistics*).
- **Đánh giá 3 lớp:**
  - **Internal** (trên không gian chung `X_pca`): *Davies-Bouldin, Quantization Error (Intra-class distance), Silhouette*.
  - **External** (trên `9,355` bài đơn nhãn chuẩn): *Purity/Accuracy, Rand Index, ARI, Jaccard*.
  - **RecSys** (trên tập truy vấn tách nghệ sĩ): *Multi-Label Genre Precision@10, Macro Genre Precision@10, Artist-Excluded Genre P@10, Mean Cosine Sim@10, Coverage@10, Query Latency (ms/track)*.

## 2. Chạy tái lập toàn bộ Pipeline
```bash
python -m src.data_prep --seed 42
python -m src.models.baseline
python -m src.run_final_eval
python -m src.phase5_figures
python -m src.report_figures
pytest -v
```
