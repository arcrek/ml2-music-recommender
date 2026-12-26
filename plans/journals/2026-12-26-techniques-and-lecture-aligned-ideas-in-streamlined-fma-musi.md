---
title: Techniques and lecture-aligned ideas in streamlined FMA music recommender
date: 2026-12-26
summary: Tổng hợp kiến trúc tối giản trên tập đặc trưng thống nhất 155 cột (EchoNest + Librosa mean/std) bám sát tuyệt đối bài giảng DM 2 – DM 2.5 – DM 3.
---

# Techniques and lecture-aligned ideas in streamlined FMA music recommender

## What changed in the zero-over-engineering simplification

1. **Thống nhất một tập đặc trưng `155` cột duy nhất (*DM3 Basic Statistics: Mean & Std*):** Thay vì duy trì 5 ma trận `.npy` lệch chiều (`421` cột chứa `skew/kurtosis/min/max` nhiễu cho KNN/AHC so với `155` cột cho Bi-clustering), toàn bộ pipeline xuất phát từ đúng `8` đặc trưng EchoNest + `148` thống kê `mean/std` của Librosa → lọc `|r| > 0.95` còn **`155` cột sạch**, chiếu sang 3 biểu diễn chuẩn bài giảng: `X_std` (`155` chiều Z-score), `X_pca` (`55` chiều giữ `90.24%` phương sai), và `X_minmax` (`155` chiều `[0, 1]`).
2. **Loại bỏ mọi kỹ thuật tự chế ngoài bài giảng & hạ tầng lockfile thừa:**
   - Gỡ bỏ `kneighbors_graph(20)` và nhánh `average` cosine suy biến trong AHC → dùng **AHC Ward thuần sách giáo khoa** trực tiếp trên `X_pca` (`55` chiều).
   - Gỡ bỏ công thức trọng số không gian con tự chế `|mu| / (std + 0.25) + 0.1` trong `SpectralCoclusteringRecommender` → dùng chung một bộ tìm kiếm **Cosine `float64` trên Z-score nội cụm** cho cả 1-Way AHC và 2-Way Co-clustering.
   - Gỡ bỏ toàn bộ hệ thống khóa mã băm `SHA-256` (`data_manifest.json`, `phase5_io.py`, `final_eval_manifest.json`), cổng Pareto mili-giây cứng `0.25×` gây lỗi khi chạy lại notebook, và hợp nhất 2 script vẽ hình thành một module duy nhất `src/figures.py`.
3. **Chuẩn hóa thước đo đánh giá theo *DM3 - Clustering*:** Bổ sung chỉ số **NMI (Normalized Mutual Information)** dùng trung bình nhân đúng công thức Slide 46–52 (kèm unit test kiểm chứng trực tiếp ví dụ 10 điểm trên slide), loại bỏ cột hằng số chết `unlabeled_rate@10 = 0.0`.

## Final Test Summary (`849` artist-disjoint queries)

- Cả hai mô hình phân cụm đều tự động đạt đỉnh Validation tại **`k = 12`** (khớp 12 thể loại gốc của FMA):
  - **`CosineKNNBaseline` (`X_std`, 155 chiều):** `P@10 = 60.20%`, `Artist-Excl P@10 = 55.36%`, `query = 0.1623 ms/bài`.
  - **1-Way `AgglomerativeRecommender` (Ward `k=12`, `X_pca` 55 chiều):** `Purity = 55.15%`, `NMI = 0.2080`, `P@10 = 59.60%`, **`Artist-Excl P@10 = 55.43%`** (nhỉnh hơn Baseline), `Coverage@10 = 39.48%`, `fit = 6.97s`, `query = 0.0362 ms/bài` (`4.5×` nhanh hơn KNN).
  - **2-Way `SpectralCoclusteringRecommender` (`k=12`, `X_minmax` 155 chiều):** `Davies-Bouldin = 3.499`, `Purity = 53.79%`, `NMI = 0.2014`, `P@10 = 58.35%`, `Artist-Excl P@10 = 54.92%` (giữ `99.2%` độ chính xác của KNN), `fit = 2.03s` (`3.4×` nhanh hơn AHC), `query = 0.0451 ms/bài` (`3.6×` nhanh hơn KNN), giải thích trực tiếp cặp **Đồng cụm Bài hát × Đặc trưng âm thanh** qua Z-score có dấu.

> Historical work record — not durable authority. Prefer README.md and src/ for current implementation.
