# Bàn giao phần CUDA cho thành viên B

## Tình trạng bàn giao

Đã đo trên Tesla T4 của Google Colab bằng llama.cpp b12977 và Qwen3-1.7B. Phần quant cùng các đường 1/4 slot lấy từ lượt `20261208T113448115379Z`, commit `a3a09963d396be093a10afe7b47dfb99c1fd8fb1`. Đường 2 slot lấy từ lượt bổ sung `20261208T115154589683Z-retry`, commit `c04b54a1a22e9206642f1c64f79a3c33e42e2257`. Hai notebook đã chạy không có cell lỗi và khớp với các ZIP kết quả.

Task 3 có đủ hai bản quant, ba lần lặp tốc độ, KLD và 30 câu tiếng Việt cho mỗi bản. Cả Q4_K_M và Q8_0 đều qua ngưỡng đã ghi trước. Task 4 đã có ít nhất 4 mức tải cho mỗi cấu hình 1, 2 và 4 slot. Bộ kiểm tra riêng CUDA báo **9 PASS, 0 FAIL**. Hồ sơ task 3 và 4 đã đủ để bàn giao cho B ghép báo cáo, còn kết quả prompt và báo cáo chung cần được nhóm hoàn thiện.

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
| 2 | 7 | 2,454 request/s | 1,556 giây | 11,746 ms | 2,068 request/s |
| 4 | 4 | 2,454 request/s | 1,763 giây | 24,566 ms | 2,026 request/s |

Knee là tốc độ gửi yêu cầu còn đáp ứng tiêu chí TTFT và ổn định hàng chờ của starter. Goodput là tốc độ hoàn thành các yêu cầu đạt SLO, vì vậy không ghi hai đại lượng này như cùng một số. Tại các knee nêu trên, ITL cũng nằm dưới 100 ms.

Trong lượt đầu, đường 2 slot chỉ có điểm ở 1,636 request/s với TTFT p95 khoảng 18,427 giây. Script dừng do vượt ngưỡng dừng sớm 5 giây. Log cho thấy một khoảng chậm bất thường, nhưng chưa đủ căn cứ xác định nguyên nhân. Lượt bổ sung dùng dải tải thấp hơn đã ghi trước và đo tối thiểu 4 mức trước khi dừng sớm. Tại 1,636 request/s, TTFT p95 mới là khoảng 0,903 giây. Cả dữ liệu cũ lẫn dữ liệu mới đều được giữ để truy lại.

Trong các cấu hình đã đo, khuyến nghị dùng **Qwen3-1.7B-Q4_K_M với 1 slot trên Tesla T4 Colab**. Cấu hình này qua gate và có knee theo tốc độ gửi cao nhất là 3,272 request/s, goodput tại knee khoảng 2,758 request/s, TTFT p95 khoảng 0,948 giây và ITL p95 khoảng 9,043 ms. Kết luận chỉ áp dụng cho workload dùng chung prefix, 32 token đầu ra và máy đo đã ghi.

## File để ghép bài

- `results/quant.json` và `results/quant.svg` cung cấp số liệu cho mục quant.
- `results/sweep.json` và `results/sweep.svg` cung cấp các đường tải đã đo.
- `submission/gate.json` cùng `COLAB_CONFIG.json` giữ cấu hình và ngưỡng đã ghi trước.
- `submission/COLAB_RUN.json` ghi máy đo, commit và trạng thái của lượt chạy.
- `submission/VERIFY_CUDA.txt` giữ kết quả kiểm tra CUDA.
- `results/sweep.original.json`, `results/sweep.retry.json` và `submission/SWEEP_RETRY.json` giữ số liệu cùng cấu hình của lượt đo bổ sung.
- `submission/CUDA_REPORT.md` là phần viết để ghép vào báo cáo chính.
- `notebooks/runs/Lab22_CUDA_20261208T113448115379Z.ipynb` giữ notebook gốc đã thực thi cùng output từng cell.
- `notebooks/runs/Lab22_CUDA_20261208T115154589683Z_retry.ipynb` giữ notebook mới nhất, gồm cả cell đo bổ sung và output 9 PASS, 0 FAIL.

Các log được giữ trong thư mục `results/logs/` của ZIP. Thư mục này đã được repo bỏ qua khi commit. ZIP đầu có SHA-256 `597e1ca6268b949573b24845cb5a071769b945a4e44cd75984c35a705da1f26c`. ZIP bàn giao mới `lab22-cuda-20261208T115154589683Z-retry.zip` có SHA-256 `2eca68e7d43f0003a9422389c7c2ff33f2035432426c8b96f9420d75bef12efa`.

Giữ nguyên `results/kv.json` của thành viên A và kết quả prompt của thành viên B. Ghép phần CUDA vào `submission/REPORT.md` đang viết, đồng thời ghi riêng máy đo từng phần. Khuyến nghị về tốc độ và số slot chỉ áp dụng cho Tesla T4 Colab của lượt này. Đề gốc yêu cầu đo trên laptop cá nhân, nên việc nộp số Colab cần theo hướng dẫn của TA.

## Lượt đo bổ sung đã được kiểm tra

Đã đối chiếu model, engine, máy đo, dữ liệu, độ dài context, seed và SLO giữa hai lượt. Quant, gate và cấu hình đầu giữ nguyên từng byte. Các đường 1/4 slot giữ nguyên số đo. Chỉ đường 2 slot được thay bằng dữ liệu mới, kèm thông tin nguồn của từng đường trong `sweep.json`.

Chạy `python verify.py --scope cuda` để kiểm riêng phần CUDA, hiện có 9 PASS và 0 FAIL. Khi nhóm đã ghép đủ bốn phần và hoàn thiện báo cáo, chạy `python verify.py`. Kết quả kiểm tra CUDA chưa xác nhận báo cáo chung đã hoàn tất.

Sau khi đã lưu kết quả và nộp bài, dọn các model cùng bộ llama.cpp không dùng nữa. Giữ mã nguồn, notebook đã chạy, báo cáo và ZIP bàn giao.
