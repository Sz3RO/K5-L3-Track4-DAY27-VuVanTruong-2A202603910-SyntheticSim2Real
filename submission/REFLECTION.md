# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng (ghi `Không sử dụng` nếu tự làm hoàn toàn): Claude Code (trợ lý lập trình AI của Anthropic).
- Mục đích sử dụng (giải thích khái niệm, gợi ý cú pháp NumPy, rà lỗi test...): AI viết phần cài đặt các hàm trong `starter/` (CP1–CP5 và thử thách mở `build_v2_recipe`), chỉ ra và sửa 4 lỗi `B1`–`B4`, chạy pipeline và soạn bản nháp báo cáo từ số liệu trong `results/`. Mình đã đọc lại từng hàm, đối chiếu với docstring và các con số trong JSON để có thể tự giải thích khi vấn đáp.

## 2. Kiểm chứng độc lập

- Nêu ít nhất một kết quả hoặc đoạn mã bạn đã tự kiểm chứng bằng số đo / test (và nếu công cụ AI từng gợi ý sai, nêu rõ chỗ sai và cách phát hiện):
  - Chạy `python run.py test`: cả 25 test công khai đều đạt. Chạy `python evaluate.py` trên fixture P1, P2: 70/70 điểm xem trước.
  - Dùng thêm một agent AI review độc lập. Agent này viết kịch bản kiểm tra ca biên riêng và sinh 10 gói dữ liệu khắc nghiệt hơn bằng `data/generate.py` (nhiễu nhãn 55 %, sim hỏng nặng, dropout 0.5), mỗi gói kèm một tập test giữ riêng, cùng 28 kiểu làm hỏng đầu vào. Nó phát hiện các điểm cần sửa sau:
    - **`calibrate_decision_threshold`:** khi không có ngưỡng nào đạt FPR, bản đầu chọn ngưỡng gần 0.5 mà bỏ qua F1 đêm mưa. Đã sửa: giới hạn vào các ngưỡng có FPR nhỏ nhất, rồi tối đa hoá F1 trong nhóm đó.
    - **`select_informative_budget`:** chưa chặn `budget_k` âm. Đã thêm chặn.
    - **`build_v2_recipe`:** hàm mục tiêu nội bộ lệch thang so với tiêu chí chấm. Ngoài ra Platt chưa có chặn khi val thiếu một lớp, và chưa loại dòng NaN. Sau khi sửa, điểm trung bình trên tập test giữ riêng của 10 gói khắc nghiệt tăng từ khoảng 0.92 lên khoảng 0.97, và không có ca nào bị crash.
  - Agent review cũng chỉ ra một câu giải thích sai về B2 trong REPORT: ở code gốc, hộp `[-1,-1,-1,-1]` vẫn cho diện tích 0. Mình đã sửa lại câu đó.
  - Tự kiểm tra `effective_sample_size` bằng ví dụ ở Slide 95: 980 mẫu w = 1 và 20 mẫu w = 10 cho 1180² / 2980 ≈ 467.25, khớp với `evaluate.py`. Trên dữ liệu của mình, công thức cũng khớp khi tính tay: 852² / (672 + 12·15²) = 725904 / 3372 ≈ 215.27, đúng bằng `oversample_15x_ess`.
  - Kiểm chứng B2 bằng một ca biên: hai hộp rời nhau `[0,0,1,1]` và `[2,2,3,3]` tạo hộp giao `[2,2,1,1]`. Code gốc tính diện tích (−1)·(−1) = +1, cho IoU dương giả. Sau khi sửa, diện tích là 0 và IoU = 0.
  - Lưu ý về thử thách mở: điểm preview của `build_v2_recipe` được tính trên chính `real_val`, cũng là tập mà hàm dùng để hiệu chuẩn Platt và chọn ngưỡng. Vì vậy 15/15 là con số lạc quan, điểm thật sẽ chỉ biết khi chấm trên gói Release `E1–E5`. Để giảm quá khớp, hàm dùng biên an toàn F1 ban ngày 0.015 và trần ECE 0.05, chặt hơn mức 0.025 và 0.06 của grader.
