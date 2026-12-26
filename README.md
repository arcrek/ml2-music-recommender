# Clustering and Bi-clustering Approaches for Music Recommendation (FMA)

Dự án **ML2** xây dựng và đối sánh công bằng hệ thống **Content-Based Music Recommendation (Top-10)** dùng **1-Way Hierarchical Clustering (AHC)** và **2-Way Spectral Co-clustering** trên bộ dữ liệu **FMA (`fma_metadata.zip`)**, bám sát chuỗi bài giảng *DM 2 – DM 2.5 – DM 3* của TS. Đoàn Nhật Quang.

## 1. Phạm vi & Kiến trúc hệ thống tối giản
- **Dataset (`13,129` bài hát):** Giao của 4 bảng `tracks.csv` ∩ `genres.csv` ∩ `echonest.csv` ∩ `features.csv`:
  - `9,355` bài có nhãn đơn `genre_top` thuộc **12 thể loại** (`886` truy vấn `validation` và `849` truy vấn `test` tách biệt nghệ sĩ 100%).
  - `3,774` bài pha trộn đa thể loại (`genre_top = NaN`) được khôi phục **100% tập thể loại gốc `genres_top_all`** qua cây phân cấp `genres.csv['top_level']` (*DM2 Data Integration*).
- **Tập đặc trưng thống nhất (`155` chiều — *DM 2, DM 2.5 & DM 3*):**
  - Chọn `8` đặc trưng mức cao EchoNest (gồm BPM `tempo`, `energy`, `acousticness`, `instrumentalness`...) + `148` thống kê cơ bản `mean/std` của Librosa (*DM3 Basic Statistics*) = `156` cột thô.
  - Cắt ngoại lai phân vị `1%–99%` (*DM2 Cleaning*) → lọc phương sai bằng 0 (*DM2.5 Variance Filter*) → lọc đa cộng tuyến `|r| > 0.95` (*DM2.5 & DM3 Correlation*) → **`155` đặc trưng sạch dùng chung cho cả 3 mô hình**:
    1. `X_std.npy` (`13,129 × 155`): Chuẩn hóa Z-score (*DM2 Standard score*).
    2. `X_pca.npy` (`13,129 × 55`): Giảm chiều **PCA** giữ **`90.24%`** tổng phương sai (*DM3 PCA 80–90%*).
    3. `X_minmax.npy` (`13,129 × 155`): Chuẩn hóa không âm `[0, 1]` (*DM2 Feature scaling*).
- **3 Mô hình đối sánh trực diện (cùng hội tụ tại `k = 12` khớp 12 thể loại FMA):**
  1. **Baseline (`CosineKNNBaseline`):** Tìm kiếm lân cận Cosine chính xác trên toàn danh mục `X_std` (*DM2 Data Similarity*).
  2. **1-Way Clustering (`AgglomerativeRecommender`):** Phân cụm phân cấp AHC liên kết Ward thuần sách giáo khoa trên `X_pca` (`55` chiều, *DM3 Hierarchical Clustering*), tìm kiếm Cosine trong cụm (`k = 12`).
  3. **2-Way Bi-clustering (`SpectralCoclusteringRecommender`):** Đồng phân cụm khối chéo **Bài hát × Đặc trưng âm thanh** trên `X_minmax` bằng chuẩn hóa hai phía + **SVD** + **K-Means** (*DM2 Normalization + DM3 SVD + DM3 K-Means*), xếp hạng Cosine trên Z-score hoàn toàn không dùng trọng số tự chế (`k = 12`).
- **Đánh giá 3 lớp chuẩn bài giảng *DM3*:**
  - **Internal** (trên không gian chung `X_pca`): *Quantization Error (Intra-class distance), Davies-Bouldin Index*.
  - **External** (trên `9,355` bài đơn nhãn): *Accuracy (Purity), NMI (Normalized Mutual Information), Rand Index, Jaccard Index, ARI*.
  - **RecSys** (trên `849` truy vấn test tách nghệ sĩ): *Multi-Label Genre P@10, Artist-Excluded Genre P@10, Coverage@10, Fit Time (s), Query Latency (ms/track)*.

## 2. Chạy tái lập toàn bộ Pipeline
```bash
python -m src.data_prep --seed 42
python -m src.models.baseline
python -m src.run_final_eval
python -m src.figures
pytest -v
```

## 3. Tài liệu tổng quan & Cheatsheet
- [`docs/project-summary.md`](docs/project-summary.md) — Tóm tắt toàn diện về cấu trúc dataset, các lựa chọn kỹ thuật (*WHY*), ý tưởng cốt lõi của 3 phương pháp và kết quả đánh giá.
- [`docs/cheatsheet.pdf`](docs/cheatsheet.pdf) (nguồn LaTeX: [`docs/cheatsheet.tex`](docs/cheatsheet.tex)) — Bản tóm tắt nhanh 1 trang (Cheatsheet PDF) phục vụ tra cứu và trình bày.
