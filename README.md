# Clustering and Bi-clustering Approaches for Music Recommendation (FMA)

Dự án **ML2** xây dựng và so sánh hệ thống **Content-Based Music Recommendation (Top-10)** dùng **1-Way Clustering** và **Bi-clustering** trên bộ dữ liệu **FMA (`fma_metadata.zip`)**.

## 1. Chốt Scope (Phạm vi dự án)
- **Dataset:** Giao của `tracks.csv` ∩ `echonest.csv` ∩ `features.csv` (**13,129 bài hát**, trong đó **9,355 bài** có nhãn `genre_top` chuẩn thuộc 12 thể loại; gồm 8 đặc trưng EchoNest có **BPM `tempo` & `instrumentalness`** + 518 đặc trưng âm thanh `librosa`).
- **In-Scope:**
  - Tiền xử lý chuẩn bài giảng DM2–DM3: làm sạch, cắt ngoại lai (1%–99%), `StandardScaler` & `MinMaxScaler`, lọc tương quan (`|r| > 0.95`), giảm chiều **PCA** (85–90% phương sai).
  - **Baseline:** Brute-force Cosine KNN trên toàn bộ tập đặc trưng.
  - **1-Way Clustering:** K-Means (`n_init=10`), MiniBatchKMeans, AHC (`ward` / `average` cosine).
  - **Bi-clustering:** `SpectralBiclustering` (checkerboard), `SpectralCoclustering`, Soft/Overlapping `NMF` trên ma trận `Tracks × Selected Audio Features`.
  - **Đánh giá 3 lớp:** Internal (*Davies-Bouldin, Intra-class variance, Silhouette*), External (*Purity/Accuracy, ARI, Jaccard* so với `genre_top`), và RecSys (*Genre Precision@10, Intra-list Cosine Similarity, Coverage@10, Query Runtime*).
- **Out-of-Scope:** Không xử lý file MP3 thô, không làm Deep Learning / GNN, không build web app deploy, không thu thập dữ liệu người dùng mới.

## 2. Phân công 6 thành viên & Lịch trình (16/12 → 28/12)
| Thành viên | Vai trò | Nhiệm vụ chính |
|---|---|---|
| **Member 1** | Data & Preprocessing Lead | Ghép `tracks`/`echonest`/`features`, làm sạch, scaling, lọc feature & PCA (`src/data_prep.py`, `01_eda_fma.ipynb`) |
| **Member 2** | Evaluation & Baseline Lead | Bộ đo 3 lớp (DB/Silhouette, ARI/Jaccard/Purity, Precision@10/Runtime) + Cosine KNN baseline (`src/evaluate.py`, `src/models/baseline.py`) |
| **Member 3** | 1-Way Clustering Lead | K-Means, MiniBatchKMeans, AHC + quét $k$ & so sánh trước/sau PCA (`src/models/clustering.py`, `02_one_way_clustering.ipynb`) |
| **Member 4** | Bi-clustering Lead | `SpectralBiclustering`, `SpectralCoclustering`, `NMF` + gợi ý theo tập con đặc trưng (`src/models/biclustering.py`, `03_biclustering.ipynb`) |
| **Member 5** | Ablation & Case-Study Lead | Chạy bảng tổng hợp tất cả mô hình, phân tích lỗi (genre mất cân bằng, EchoNest vs +Librosa), Demo Top-10 cho 4 bài mẫu (`notebooks/04_final_comparison_and_cases.ipynb`) |
| **Member 6** | Report, Slides & QA Lead | Tổng hợp báo cáo `report/final_report.md`, làm slide thuyết trình, điều phối 3 vòng Test & kiểm tra Colab "Restart & Run All" |

## 3. Các mốc Deadline & 3 Vòng Test (16/12 – 28/12)
- **16/12 – 18/12:** Hoàn thiện Data Contract (Member 1) + Eval Harness & Baseline (Member 2) song song.
- **18/12 (Tối) — Test Pass 1 (Contract & Unit Test):** Chạy `pytest`, kiểm tra ma trận sạch không `NaN`, xác nhận Cosine KNN baseline chạy xong trên Colab Pro.
- **19/12 – 22/12:** Triển khai & tune song song 1-Way Clustering (Member 3) và Bi-clustering (Member 4); Member 5 & 6 dựng khung notebook so sánh và khung báo cáo.
- **22/12 (Tối) — Test Pass 2 (Integration & Metric Sanity Test):** Chạy toàn bộ mô hình qua chung 1 `src/evaluate.py`, kiểm tra đủ bảng số liệu Internal/External/RecSys, chốt siêu tham số.
- **23/12 – 25/12:** Chạy thí nghiệm cuối, vẽ biểu đồ, viết Case Study Top-10 & hoàn thiện Báo cáo + Slides (Member 5 & 6 chủ trì, cả nhóm hỗ trợ).
- **26/12 — Test Pass 3 (Full Reproducibility QA & Dry-Run):** Chạy sạch **"Restart & Run All"** toàn bộ notebook trên Colab Pro mới tinh, kiểm tra khớp số liệu giữa code và báo cáo, tập thuyết trình thử.
- **27/12:** Sửa lỗi nhỏ sau Dry-Run & đóng băng code (`Code Freeze`).
- **28/12:** Nộp bài & sẵn sàng bảo vệ.
