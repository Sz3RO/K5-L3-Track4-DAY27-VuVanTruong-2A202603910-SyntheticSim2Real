# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202603910
- **Họ và tên:** Vũ Văn Trường
- **Lớp (L3/L4):** (cần cập nhật)

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? | Tăng ảo. Các khung liền kề của cùng một cảnh gần như giống hệt nhau, nên khi chúng nằm ở cả train lẫn val, model chỉ cần "nhớ" cảnh là đoán đúng. Ca hiếm đêm mưa có ít cảnh nên mức thổi phồng ở đây lớn nhất. |
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Recall đêm mưa tăng rất ít hoặc không tăng vì nhãn ảo giác (thiếu vật, lệch hộp, vật ma) dạy sai biên quyết định. F1 ban ngày cũng tụt vì head bị kéo lệch và báo động giả nhiều hơn. |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | Không. Lặp lại không thêm thông tin mới. ESS Kish sẽ thấp hơn nhiều so với số lượt danh nghĩa, và model dễ học thuộc vài khung đó. |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | Nhiễu khớp thống kê (Targeted DR) tốt hơn. Nhiễu quá rộng phá đặc trưng phân biệt lớp, dữ liệu sim lúc đó gần như vô dụng. |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | `day_clear_f1` (và precision/recall ban ngày) trên tập val thật sẽ tụt. Recall đêm mưa vẫn có thể cao, nên chỉ nhìn chỉ số đêm mưa thì không thấy. |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

- Recall `v1` khi chia đúng theo cảnh (`honest_split`): ban ngày `day_clear` = 0.972, đêm mưa `night_rain` = 0.683, `macro_recall` = 0.897.
- Recall `v1` khi chia sai theo khung (`leaky_split`): đêm mưa `night_rain` = 0.773, độ thổi phồng `optimism_gap` = +0.089 (+8.9 điểm %).
- Giải thích ngắn gọn vì sao điểm tổng (`overall`) và bản chia sai theo khung che khuất sự cố đêm mưa (đối chiếu `results/fig_cp1_slices.png`): Recall tổng thể của bản chia đúng là 0.915. Con số này bị `day_clear` chi phối (360/612 mẫu val, recall 0.972), trong khi `night_rain` chỉ chiếm 120 mẫu và có recall 0.683, F1 0.636. Bản chia sai theo khung có `leaked_val_ratio = 1.0`: cả 216 cảnh đều có mặt ở cả train lẫn val. Vì vậy model được chấm trên các khung gần như trùng với khung đã học. Kết quả là precision đêm mưa đạt 0.895 (thật ra chỉ 0.594), recall đạt 0.773 (thật ra 0.683), và overall recall lên 0.944. Ca hiếm chịu thổi phồng nặng nhất vì có ít cảnh, mỗi cảnh lại có nhiều khung gần giống nhau. `group_scene_split` (seed 42) cho `shared_scene_count = 0`, tức là đã hết rò rỉ.

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại / bị loại | Nhận xét từ `results/cp2_label_trust.json` & `cp3_curation.json` |
|---|---|---|
| Tổng mẫu `gen_pool` ban đầu | 640 | Toàn bộ là cảnh đêm mưa do AI sinh, chưa kiểm chứng nhãn |
| Bị loại do ảo giác thiếu vật / lệch hộp / vật ma | 204 bị loại (68 / 68 / 68), còn 436 (giữ lại 68.1 %) | Precision mẫu sạch trên tập kiểm tay = 1.00 (42 mẫu được giữ trong tập kiểm tay, `dirty_rejection_recall` = 1.00) |
| Bị loại do rò rỉ tập kiểm định & trùng lặp | 102 bị loại (21 rò rỉ sang val + 81 gần trùng), còn 334; chọn theo ngân sách bất định còn 140 | 21 mẫu có cosine ≥ 0.95 với `real_val`. Nếu giữ chúng, điểm val sẽ bị thổi phồng giống lỗi ở CP1. 81 mẫu gần trùng chỉ làm tăng số lượng mà không thêm thông tin. |
| Cỡ mẫu hiệu dụng `ESS` khi oversample ×15 | 215.3 | So với số lượt danh nghĩa = 852 (672 mẫu thường + 12 khung đêm mưa × 15). Trong khi đó 852 mẫu độc lập có ESS = 852. Lặp lại ×15 làm Σw² tăng theo bình phương trọng số, nên ESS bị chặn trần. Thêm bản sao không tạo ra cảnh mới. |

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

- Tỷ lệ rớt tín hiệu cảm biến ước lượng từ log đêm mưa chưa gán nhãn `dropout_p` = 0.198, khoảng cách chuẩn L2 `mean_l2_gap` = 7.63. Bước làm sạch loại 9 khung NaN/Inf và 4 khung có gai |x| > 20, giữ 407/420.
- Đối chiếu Recall đêm mưa và ban ngày của 4 cấu hình trong `results/cp4_sim_adapt.json` (`real_only`, `raw_sim`, `wide_dr`, `targeted_dr`):

  | Cấu hình | Recall đêm mưa | Recall ban ngày | F1 ban ngày |
  |---|---|---|---|
  | `real_only` | 0.683 | 0.972 | 0.975 |
  | `raw_sim` | 0.750 | 0.467 | 0.571 |
  | `wide_dr` | 0.683 | 0.939 | 0.952 |
  | `targeted_dr` | **0.967** | 0.939 | 0.949 |

  `raw_sim` thất bại vì đặc trưng sim lệch thang đo, cách miền thật một khoảng L2 = 7.63, và không có hiện tượng rớt tín hiệu. Head học một biên quyết định theo thang đo của sim, nên khi áp sang dữ liệu thật thì ban ngày sụp (recall 0.467, F1 0.571), còn đêm mưa chỉ nhích lên 0.75. `wide_dr` (rớt 78 %, jitter ±340 %) nhiễu đến mức xoá tín hiệu phân biệt lớp. Mẫu sim lúc này gần như nhiễu thuần, head bỏ qua chúng, nên recall đêm mưa không đổi (0.683) mà ban ngày vẫn mất một ít. `targeted_dr` làm ba việc: chuẩn hoá từng kênh, căn theo mean/std của các phần tử còn tín hiệu trong log thật, rồi rớt tín hiệu đúng 19.8 %. Phân phối sim nhờ đó khớp log thật, recall đêm mưa tăng +28.3 điểm % (0.683 → 0.967) trong khi F1 ban ngày chỉ giảm 2.5 điểm.

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

- Tỷ lệ trộn được chọn `α*` = 0.45; các tỷ lệ bị loại do vi phạm ngưỡng bảo vệ `day_clear_f1` (`max_day_drop = 4,0 %`): 0.65 (F1 ban ngày 0.930 < 0.935) và 0.85 (F1 0.883, recall 0.883).
- Ngưỡng quyết định tối ưu sau hiệu chuẩn `calibrated_threshold` = 0.50 (FPR ban ngày = 0.044), sai số hiệu chuẩn `ECE` = 0.036.
- So sánh ở cùng ngân sách huấn luyện trên tập kiểm định thật (`results/cp5_mixing.json`):
  - `v1` (`α = 0`): đêm mưa = 0.683, F1 ban ngày = 0.975.
  - Trộn bừa chưa lọc (`α = 0,30`): đêm mưa = 0.667, F1 ban ngày = 0.754.
  - `det-v2` đã lọc + Targeted DR tại `α*`: đêm mưa = 0.983, F1 ban ngày = 0.944.
  - Đối chứng thêm: oversample đêm mưa thật ×15 chỉ đạt đêm mưa = 0.817 (F1 ban ngày 0.961) vì bị trần ESS.
- Vì sao đường chấm trên tập kiểm tra có lẫn ảnh sinh (`corrupted_synth_test_recall` trong `fig_cp5_mixing.png`) lại dẫn tới quyết định sai nếu dùng làm thước đo phát hành? Tập test này gồm 80 % mẫu tổng hợp lấy từ chính phân phối dùng để huấn luyện. Vì vậy `α` càng cao thì điểm càng đẹp: 0.595 → 0.838 → … → 0.953 tại α = 0.65 và 0.85. Nếu dùng nó làm thước đo, ta sẽ chọn α = 0.65–0.85, đúng những tỷ lệ đang làm F1 ban ngày trên dữ liệu thật tụt xuống 0.930 và 0.883. Thực chất model được chấm trên phân phối nó đã học (cùng một kiểu rò rỉ với CP1), chứ không phải trên dữ liệu vận hành thật. Quyết định phát hành phải dựa trên val thật, chia theo cảnh.
- Bốn lỗi cài sẵn `B1`, `B2`, `B3`, `B4` đã tìm thấy ở đâu và gây hậu quả gì nếu không sửa?
  - **B1** `audit.optimism_gap`: dấu bị ngược (`honest - leaky`). Hậu quả là độ thổi phồng hiện ra số âm, nhìn như chia theo khung "an toàn hơn", che mất sự cố rò rỉ. Đã sửa thành `leaky - honest`.
  - **B2** `label_trust.box_area`: không chặn chiều rộng/cao âm. Hai hộp rời nhau theo cả hai trục tạo hộp giao có `x2<x1, y2<y1`, tích hai số âm thành dương, nên IoU dương giả. Nếu chỉ một trục bị ngược thì diện tích âm, làm sai phép tính hợp. Nếu không sửa, mẫu lệch hộp có thể lọt qua cổng Label Trust. Đã sửa bằng `clip(…, 0)` cho cả rộng và cao.
  - **B3** `sim_adapt.channel_mean_std`: mean/std gộp thành một số cho cả ma trận thay vì tính theo từng kênh. Khi đó chuẩn hoá và căn miền ở Targeted DR sai cho mọi kênh có thang đo khác nhau, và khoảng cách Sim-to-Real không được thu hẹp. Đã sửa bằng `axis=0`.
  - **B4** `mixing.expected_calibration_error`: lấy trung bình đều qua các bin. Một bin thưa có sai số lớn sẽ kéo ECE lên quá mức, hoặc ngược lại làm che lấp bin đông mẫu. Đã sửa thành tổng có trọng số `n_b / N`.

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

- Đối chiếu 5 dự đoán ở mục 1 với kết quả sau khi chạy `python run.py all` (dự đoán nào đúng, nào lệch, và vì sao, dựa trên số đo từ dữ liệu `MSHV` của bạn):
  1. **Đúng chiều.** Recall đêm mưa tăng ảo +8.9 điểm % (0.683 → 0.773), precision đêm mưa tăng ảo mạnh hơn (0.594 → 0.895). Mức thổi phồng recall thấp hơn dải +14…+35 trong BENCHMARK. Một phần lý do là bản leaky chỉ có 44 khung đêm mưa trong val, nên phép đo nhiễu hơn. Phần lớn sai lệch dồn vào precision.
  2. **Đúng.** Trộn bừa ở α = 0.30 cho đêm mưa 0.667, còn thấp hơn cả `v1` (0.683). F1 ban ngày sụp từ 0.975 xuống 0.754, nặng hơn mình dự đoán: nhãn ảo giác cộng với sim chưa căn miền đã kéo lệch toàn bộ biên quyết định.
  3. **Đúng.** Với dữ liệu MSHV này, train chỉ có 12 khung đêm mưa (không phải 24). Lặp ×15 cho 852 lượt danh nghĩa nhưng ESS chỉ 215.3, và recall đêm mưa chỉ lên 0.817, thua xa 0.983 của dữ liệu tổng hợp đã làm sạch ở cùng ngân sách.
  4. **Đúng.** `targeted_dr` đạt 0.967 so với 0.683 của `wide_dr`. Điều mình không lường trước: `wide_dr` gần như không gây hại (F1 ban ngày 0.952). Head đơn giản là "bỏ qua" mẫu nhiễu thuần chứ không học sai từ chúng, nên tác hại là lãng phí 30 % ngân sách chứ không phải phá model.
  5. **Đúng.** Tại α = 0.85, recall đêm mưa = 1.0 nhưng `day_clear_f1` tụt xuống 0.883 (−9.2 điểm), recall ban ngày 0.883, và `day_occluded` cũng bắt đầu tụt (0.944). Ràng buộc bảo vệ loại α = 0.65 và 0.85.
- Đề xuất bước kiểm định tiếp theo ở Buổi 13 (Day 28) trước khi phát hành `det-v2`:
  - Phát lại log thật **mới**, có gán nhãn, chưa từng dùng để chọn α hay ngưỡng. Tập val hiện tại đã bị dùng để chọn α\*, ngưỡng và lọc rò rỉ, nên có thiên lệch lựa chọn. Báo cáo recall và F1 theo từng lát cắt, kèm khoảng tin cậy bootstrap theo cảnh, vì `night_rain` chỉ có 120 khung.
  - Kiểm thử vòng kín (closed-loop) cho kịch bản đêm mưa. Đặt cổng phát hành là: recall đêm mưa ≥ mức mục tiêu, F1/FPR ban ngày không tụt quá 4 điểm so với `v1`, ECE ≤ 0.05.
  - Theo dõi trôi miền (drift) của `dropout_p` và mean/std từng kênh trên log thật mới. Nếu cảm biến hoặc mùa mưa thay đổi, phải ước lượng lại tham số Targeted DR.
  - Shadow mode hoặc A/B có giới hạn trước khi thay hẳn `v1`. Giữ phương án rollback về `v1`.
