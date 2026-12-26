# Phase 5 · Kết quả để viết báo cáo ML2

**Bản chạy tại máy trên code Phase 1–4 của commit `f677dd5`.** Dùng cấu hình từ `best_clustering.json` và `best_biclustering.json` trước khi đánh giá. Cả sáu cấu hình đều có một dòng validation khớp P@10 và thời gian truy vấn đã lưu, đạt coverage ≥ 0,30 và latency ≤ 1/4 baseline theo số liệu validation đã commit. Chưa xác nhận các lần đo validation trước đó dùng cùng máy. Không chọn lại tham số theo kết quả test.

## Cách đọc số liệu

- Danh mục cố định gồm 13.129 bài. Fit trên đặc trưng toàn danh mục, không dùng genre làm đầu vào. Dùng 886 truy vấn validation và 849 truy vấn test có nhãn, tách nghệ sĩ giữa hai tập. Đây là đánh giá truy xuất transductive. Không kết luận về bài mới ngoài danh mục.
- DB, sai số lượng tử hóa và Silhouette dùng PCA chung (141 chiều, 90,11% phương sai). Purity, Rand, ARI và Jaccard dùng 9.355 bài có nhãn. KNN không có nhãn cụm nên các ô này để trống.
- P@10 đếm gợi ý cùng thể loại chia cho 10, kể cả khi có bài chưa gắn nhãn. Macro P@10 trung bình đều trên 11 thể loại có ít nhất 50 bài trong danh mục. Coverage là tỷ lệ bài từng được đề xuất trong toàn danh mục.
- Thời gian là trung bình mỗi truy vấn trong một lượt chạy theo lô, cùng tiến trình và giới hạn một luồng mỗi thư viện. Không dùng để khẳng định độ trễ phục vụ trực tuyến. [Issue #7](https://github.com/arcrek/ml2-music-recommender/issues/7) ghi nhận thứ tự các vector gần trùng có thể đổi theo batch size. Không khẳng định sai khác nhỏ có ý nghĩa thống kê.

## Năm hình cho phần trình bày

1. [Ba lớp đánh giá](figures/fig1_model_comparison_3layers.png) — KNN Std đạt 47,33% P@10. AHC Ward đạt 46,94% và dẫn đầu khi loại bài cùng nghệ sĩ (40,65% so với 40,60% của KNN MinMax). Chênh lệch sau lọc chỉ tương đương 4 lượt khớp trên 8.490 vị trí. NMF đạt độ phủ cao nhất trong 9 cấu hình chính (42,87%).
2. [Độ nhạy theo K](figures/fig2_k_sensitivity_curves.png) — dùng validation. Các điểm Spectral Bi thay đổi cả số cụm hàng lẫn cột. Không so điểm validation với test để chọn lại mô hình.
3. [EchoNest-8 và EchoNest + Librosa](figures/fig3_feature_ablation_echo_vs_librosa.png) — KNN Std tăng từ 34,00% lên 47,33% P@10 nhưng coverage giảm từ 45,11% xuống 36,58%. Ở thí nghiệm 8 cột, Spectral Bi từ 12×6 xuống 8×4, Spectral Co từ 16 xuống 8, NMF từ 24 xuống 6. Ba cặp này thay đổi cả kích thước mô hình.
4. [Mất cân bằng thể loại](figures/fig4_per_genre_precision_imbalance.png) — Rock và Electronic chiếm 536/849 truy vấn. Với AHC, International giảm từ 60,83% xuống 6,67% khi loại cùng nghệ sĩ, chỉ có 12 truy vấn. Experimental có 7 truy vấn trên 17 bài. Classical có đúng 1 truy vấn. Không dùng những mẫu nhỏ để khái quát cả thể loại.
5. [Bản đồ đặc trưng](figures/fig5_bicluster_checkerboard_heatmap.png) — hàng được sắp theo cụm, mỗi nhóm cột hiện tối đa 4 đặc trưng phân biệt. Xem [bảng bốn cụm hàng lớn nhất](bicluster_profiles.csv) để giải thích từng trọng số.

## Tệp dùng để đối chiếu

| Tệp | Nội dung |
|---|---|
| [test_metrics_overall.csv](test_metrics_overall.csv) | 3 không gian KNN và 6 mô hình phân cụm |
| [test_metrics_by_genre.csv](test_metrics_by_genre.csv) | 9 cấu hình × 12 thể loại, số bài và số truy vấn riêng |
| [ablation_features.csv](ablation_features.csv) | 9 dòng chính + 7 dòng EchoNest-8. So KNN Std với EchoNest chuẩn hóa |
| [case_studies.csv](case_studies.csv) | 4 bài × 9 cấu hình × 2 chế độ × 10 gợi ý. ID 562, 1863, 11204, 31819 được chọn theo ID nhỏ nhất mỗi thể loại trước khi tính điểm |
| [bicluster_export.npz](bicluster_export.npz) | Nhãn hàng và cột Spectral Bi, hai ma trận W và H của NMF. Đọc với allow_pickle=False |
| [final_eval_manifest.json](final_eval_manifest.json) | SHA-256, phiên bản môi trường, cấu hình và cảnh báo từng lượt. Tệp văn bản trong inputs và outputs chuẩn hóa LF trước khi băm |

## Xem lại và tái lập

Mở [notebook 04](../notebooks/04_final_comparison_and_cases.ipynb) từ thư mục dự án. Trên Colab, giải nén gói Phase 5 để có thư mục `/content/ML2-Phase5` rồi mở notebook. Đã chạy qua Jupyter local. Chưa kiểm thử trực tiếp Colab.

- Nếu chỉ cần xem, dùng bộ kết quả đã lưu. Notebook kiểm tra checksum và đọc lại. Khi thiếu ma trận đặc trưng gốc, notebook hiển thị PNG đã xuất.
- Nếu có đúng dữ liệu Phase 1 của lượt chạy, dùng `python -m src.phase5_figures` để dựng lại hình ở 300 DPI. Notebook cho phép đổi biến `demo` để xem Top-10 của từng cấu hình.
- Để tái lập độc lập, chuẩn bị bản sao sạch chỉ gồm source, môi trường theo requirements, notebook và các tệp đầu vào trong mục inputs của manifest. Dùng `python -m src.data_prep`, `python -m src.run_final_eval`, rồi chạy notebook. Không ghi đè bộ kết quả đã khóa và không điều chỉnh tham số theo test.
