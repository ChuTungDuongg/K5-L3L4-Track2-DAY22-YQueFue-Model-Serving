# Bàn giao phần CUDA cho thành viên B

## Tình trạng lượt đo đầu tiên

Đã đo trên Tesla T4 của Google Colab bằng llama.cpp b12977 và Qwen3-1.7B. Dữ liệu hiện tại lấy từ lượt `20261208T113448115379Z`, commit `a3a09963d396be093a10afe7b47dfb99c1fd8fb1`. Notebook đã chạy không có cell lỗi và khớp với ZIP kết quả.

Task 3 có đủ hai bản quant, ba lần lặp tốc độ, KLD và 30 câu tiếng Việt cho mỗi bản. Cả Q4_K_M và Q8_0 đều qua ngưỡng đã ghi trước. Task 4 đã đo 1, 2 và 4 slot, nhưng đường 2 slot dừng sau một mức tải nên chưa đủ dữ liệu. Bộ kiểm tra riêng CUDA hiện báo **8 PASS, 1 FAIL**. Phần này cần lượt đo bổ sung, chưa thể coi là hồ sơ CUDA hoàn chỉnh.

## Số liệu có thể đưa vào báo cáo

| Bản model | Decode token/s | Prefill token/s | Mean KLD | Same-top | Điểm tiếng Việt | Gate |
|---|---:|---:|---:|---:|---:|---|
| Qwen3-1.7B-Q4_K_M | 140,75 ± 0,41 | 3.799,29 | 0,018165 | 90,44% | 21/30, tương đương 70,00% | Qua |
| Qwen3-1.7B-Q8_0 | 106,17 ± 0,13 | 4.517,04 | 0,002400 | 96,86% | 22/30, tương đương 73,33% | Qua |

Q4 có tốc độ decode trung bình cao hơn Q8 khoảng 32,57% trong lần đo này, còn điểm tiếng Việt giảm 3,33 điểm phần trăm. Mức giảm vẫn nằm trong ngưỡng 5 điểm đã chọn. Điểm 70% trên tập 30 câu chưa chứng minh hệ thống đủ chất lượng để triển khai thực tế. Số prefill có dao động, vì vậy chỉ mô tả kết quả đo và tránh kết luận chắc về mức chênh lệch.

Phép đo tải dùng Q4_K_M với SLO TTFT p95 ≤ 2 giây và ITL ≤ 100 ms, 20 yêu cầu mỗi mức tải, cùng seed 22.

| Slot | Số mức tải đã đo | Knee theo tốc độ gửi | TTFT p95 tại knee | ITL p95 tại knee | Goodput tại knee |
|---:|---:|---:|---:|---:|---:|
| 1 | 5 | 3,272 request/s | 0,948 giây | 9,043 ms | 2,758 request/s |
| 2 | 1 | Chưa xác định | Chưa xác định | Chưa xác định | Chưa xác định |
| 4 | 4 | 2,454 request/s | 1,763 giây | 24,566 ms | 2,026 request/s |

Knee là tốc độ gửi yêu cầu còn đáp ứng tiêu chí TTFT và ổn định hàng chờ của starter. Goodput là tốc độ hoàn thành các yêu cầu đạt SLO, vì vậy không ghi hai đại lượng này như cùng một số. Tại các knee nêu trên, ITL cũng nằm dưới 100 ms.

Với 2 slot, điểm duy nhất ở 1,636 request/s có TTFT p95 khoảng 18,427 giây. Script dừng do vượt ngưỡng dừng sớm 5 giây. Log cho thấy một khoảng chậm bất thường, nhưng chưa đủ căn cứ xác định nguyên nhân hoặc kết luận 2 slot luôn kém hơn các cấu hình khác. Giữ dữ liệu này và ghi rõ lý do khi đo lại.

## File để ghép bài

- `results/quant.json` và `results/quant.svg` cung cấp số liệu cho mục quant.
- `results/sweep.json` và `results/sweep.svg` cung cấp các đường tải đã đo.
- `submission/gate.json` cùng `COLAB_CONFIG.json` giữ cấu hình và ngưỡng đã ghi trước.
- `submission/COLAB_RUN.json` ghi máy đo, commit và trạng thái của lượt chạy.
- `submission/VERIFY_CUDA.txt` giữ kết quả kiểm tra CUDA.
- `submission/CUDA_REPORT.md` là phần viết để ghép vào báo cáo chính.
- `notebooks/runs/Lab22_CUDA_20261208T113448115379Z.ipynb` giữ notebook gốc đã thực thi cùng output từng cell.

Các log được giữ trong thư mục `results/logs/` của ZIP. Thư mục này đã được repo bỏ qua khi commit. ZIP nguồn có SHA-256 `597e1ca6268b949573b24845cb5a071769b945a4e44cd75984c35a705da1f26c`.

Giữ nguyên `results/kv.json` của thành viên A và kết quả prompt của thành viên B. Ghép phần CUDA vào `submission/REPORT.md` đang viết, đồng thời ghi riêng máy đo từng phần. Khuyến nghị về tốc độ và số slot chỉ áp dụng cho Tesla T4 Colab của lượt này. Đề gốc yêu cầu đo trên laptop cá nhân, nên việc nộp số Colab cần theo hướng dẫn của TA.

## Khi nhận lượt đo bổ sung

Lượt bổ sung chỉ đo lại đường 2 slot trên cùng runtime, cùng model, dữ liệu và SLO. Lượt cũ được giữ nguyên. ZIP mới sẽ có `sweep.original.json`, `sweep.retry.json` và `SWEEP_RETRY.json` để truy lại nguồn. Chỉ thay đường 2 slot bằng số mới sau khi kiểm tra điều kiện đo khớp.

Chạy `python verify.py --scope cuda` để kiểm riêng phần CUDA. Khi nhóm đã ghép đủ bốn phần và hoàn thiện báo cáo, chạy `python verify.py`. Chỉ đánh dấu hồ sơ hoàn tất khi các mục còn thiếu đã được xử lý hoặc được TA chấp nhận kèm giải thích.

Sau khi đã lưu kết quả và nộp bài, dọn các model cùng bộ llama.cpp không dùng nữa. Giữ mã nguồn, notebook đã chạy, báo cáo và ZIP bàn giao.
