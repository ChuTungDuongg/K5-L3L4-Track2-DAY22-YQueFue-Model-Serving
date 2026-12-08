# LAB 22 · Báo cáo: engine và quant cho Trợ lý Vận hành

Nhóm: YQueFue · Model: Qwen3-1.7B (Q4_K_M, so sánh thêm Q8_0) · Engine: llama.cpp b12977, commit `1579b0254`.

Các phép đo được thực hiện trên ba môi trường khác nhau và được ghi riêng theo từng task. Kết quả tốc độ và số slot ở Task 3–4 chỉ áp dụng cho runtime Google Colab với Tesla T4, không đại diện cho laptop.

## Thành viên nhóm và phân công

| Họ tên                |  Mã sinh viên | Phần việc phụ trách trong Lab 22                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | GitHub          |
| --------------------- | ------------: | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------- |
| Chu Nguyễn Tùng Dương | `2A202604016` | **Task 3 (Quant ladder & gate) & Task 4 (Open-loop sweep) trên Google Colab Tesla T4:** Lập ngưỡng `submission/gate.json` trước khi đo; chạy `steps/3_quant.py` so sánh `Qwen3-1.7B` `Q4_K_M` với `Q8_0` (tốc độ `pp512`/`tg128` 3 lần lặp, KLD so với BF16, 30 task tiếng Việt); chạy `steps/4_sweep.py` (`-np 1 2 4`) đo TTFT p95, ITL p95, goodput và tìm knee dưới SLO, thực hiện lượt đo bổ sung cho `-np 2` kèm dữ liệu provenance; viết phân tích Task 3–4 và khuyến nghị cấu hình trên Colab. | `ChuTungDuongg` |
| Hồ Anh Tú             | `2A202603811` | **Task 2 (Thứ tự prompt) & tổng hợp báo cáo nhóm trên laptop Windows (i7-1195G7):** Ghi dự đoán trước khi đo; chạy `steps/2_prompt_order.py` (20 lượt × 3 biến thể `A·reuse 0`, `B·reuse 0`, `B·reuse 256` với `Qwen3-1.7B-Q4_K_M.gguf`); phân tích tác động của thứ tự prompt qua TTFT, `cache_n`/`prompt_n` và giải thích cơ chế `--cache-reuse 256`; ghép và hoàn thiện `submission/REPORT.md`, đối chiếu tiêu chí `RUBRIC.md` và chạy `verify.py` kiểm tra toàn bộ deliverable.                   | `TuHoAnh`       |
| Đỗ Phương Nam         | `2A202603621` | **Task 1 (KV calculator) & rà soát số liệu trên laptop Windows (i7-9750H):** Tính công thức bộ nhớ KV (`bytes/token`) cho 5 cấu hình Qwen3 (`0.6B`–`14B`) và đối chiếu với log cấp phát thực tế của `llama-server` ở 3 kiểu cache `f16`, `q8_0`, `q4_0` trên `Qwen3-1.7B-Q4_K_M.gguf`; giải thích chi tiết mức tiêu thụ của KV lượng tử hóa; sửa lỗi tắt tiến trình `llama-server` trên Windows và rà soát đối chiếu số liệu `REPORT.md` với các file `results/*.json`.                               | `donam02zx`     |

## Khuyến nghị

Trong runtime Google Colab Tesla T4 đã đo, chọn Qwen3-1.7B-Q4_K_M với `-np 1`: model qua gate và đạt knee 3,272 request/s, goodput 2,758 request/s, TTFT p95 0,948 giây và ITL p95 9,043 ms. Đây là khuyến nghị riêng cho workload và runtime Colab được ghi ở Task 3–4. Cần đo lại trên máy triển khai thực tế.

| Chỉ số                                |                             Kết quả | Nguồn                                                  |
| ------------------------------------- | ----------------------------------: | ------------------------------------------------------ |
| Quant khuyến nghị trong phép đo Colab |              Qwen3-1.7B-Q4_K_M.gguf | `results/quant.json`                                   |
| Số slot                               |                                   1 | `results/sweep.json`                                   |
| Knee theo tốc độ gửi                  |                     3,272 request/s | `results/sweep.json`                                   |
| Goodput tại knee                      |                     2,758 request/s | `results/sweep.json`                                   |
| SLO đã ghi trước                      | TTFT p95 ≤ 2 giây, ITL trung bình mỗi request ≤ 100 ms | `submission/COLAB_CONFIG.json`, `results/sweep.json` |

## 1 · KV calculator

**Môi trường Task 1:** Laptop A dùng Intel Core i7-9750H (6 nhân / 12 luồng), RAM 32 GB, Windows 11 Home và llama.cpp b12977 `win-cpu-x64`, chỉ chạy CPU. Model đo là Qwen3-1.7B-Q4_K_M.gguf, context `-c 4096`. Đây là model nhỏ hơn Qwen3-8B trong đề theo thống nhất của nhóm.

Công thức KV f16: **bytes/token = 2 (K và V) × số layer × số KV head × head dimension × 2 byte**. Qwen3 dùng GQA với 8 KV head và head dimension 128. Các kết quả sau được tính từ cấu hình trong `results/kv.json`:

| Cấu hình   | Layer | KV head | Head dim | Byte/token f16 | KiB/token | MiB tại `-c 4096` | MiB tại 32k |
| ---------- | ----: | ------: | -------: | -------------: | --------: | ----------------: | ----------: |
| Qwen3-0.6B |    28 |       8 |      128 |        114.688 |       112 |               448 |       3.584 |
| Qwen3-1.7B |    28 |       8 |      128 |        114.688 |       112 |               448 |       3.584 |
| Qwen3-4B   |    36 |       8 |      128 |        147.456 |       144 |               576 |       4.608 |
| Qwen3-8B   |    36 |       8 |      128 |        147.456 |       144 |               576 |       4.608 |
| Qwen3-14B  |    40 |       8 |      128 |        163.840 |       160 |               640 |       5.120 |

Đối chiếu cấp phát server trên Qwen3-1.7B-Q4_K_M, `-c 4096 -np 1`:

| Kiểu KV         | Tính toán (MiB) | Server báo (MiB) | Sai lệch |
| --------------- | --------------: | ---------------: | -------: |
| f16             |             448 |              448 |       0% |
| q8_0 (`-fa on`) |             238 |              238 |       0% |
| q4_0 (`-fa on`) |             126 |              126 |       0% |

Kết quả khớp hoàn toàn ở cả ba kiểu cache. Với KV lượng tử, mỗi block 32 phần tử cần thêm scale f16: q8_0 dùng 34/32 byte mỗi phần tử và q4_0 dùng 18/32 byte. Vì vậy q8_0 cần 238 MiB, không phải 224 MiB (một nửa của f16). Ở f16, một slot 4096 token cần 448 MiB KV. Để giữ 4096 token cho mỗi slot khi `-np 4`, sweep dùng tổng context `-c 16384`, tương ứng 1792 MiB hay 1,75 GiB KV, chưa tính trọng số model khoảng 1,1 GB. Nếu giữ tổng context `-c 4096` rồi tăng lên 4 slot, mỗi slot chỉ có 1024 token và tổng KV vẫn là 448 MiB.

## 2 · Thứ tự prompt

**Môi trường Task 2:** Laptop B dùng Intel Core i7-1195G7 @ 2,90 GHz (4 nhân / 8 luồng), RAM 16 GB DDR4, Windows 11 và llama.cpp b12977 CPU. Model là Qwen3-1.7B-Q4_K_M.gguf, `-c 8192`, `-np 1`. Mỗi biến thể có một lượt warm-up không tính vào thống kê, tiếp theo là 20 lượt đo. Vì vậy các median dưới đây mô tả trạng thái đã warm-up, không bao gồm lần khởi động lạnh.

**Dự đoán trước khi đo (2026-12-08 21:33 +07:00):** Bố cục A đặt system, quy tắc và 18 schema công cụ cố định ở đầu, còn timestamp và câu hỏi thay đổi ở cuối. Dự đoán A sẽ có TTFT thấp hơn sau warm-up vì prefix KV cache tái sử dụng được phần đầu dài, với `cache_n` cao và `prompt_n` thấp. Bố cục B đặt timestamp thay đổi gần đầu prompt nên phần prefix có thể khớp lại ngắn hơn, buộc tính lại gần như toàn bộ khối nội dung phía sau ở mỗi lượt. Thí nghiệm cũng kiểm tra liệu `--cache-reuse 256` có dùng lại được suffix cố định sau timestamp thay đổi hay không.

| Bố cục                  |                Median TTFT | Median `prompt_n` | Median `cache_n` |
| ----------------------- | -------------------------: | ----------------: | ---------------: |
| A · `--cache-reuse 0`   |   1,674595 giây (1.675 ms) |              42,5 |            2.990 |
| B · `--cache-reuse 0`   | 26,083798 giây (26.084 ms) |           3.018,5 |               14 |
| B · `--cache-reuse 256` | 32,179794 giây (32.180 ms) |           3.018,5 |               14 |

Kết quả phù hợp với dự đoán cho bố cục A: trong 20 lượt đo sau warm-up, median cache dùng lại là 2.990 token và chỉ 42,5 token được xử lý mới. Với bố cục B, phần đầu vẫn có 14 token được lấy từ cache trong khi khoảng 3.018,5 token phải xử lý mới. Việc tăng `--cache-reuse` lên 256 không cải thiện các median này. Tùy chọn đó không tìm và ghép lại một suffix dài tùy ý sau phần đầu đã đổi, nên phần system, quy tắc và schema theo sau vẫn phải prefill lại.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

**Môi trường Task 3:** Google Colab dùng Tesla T4 với 15.360 MiB VRAM theo `nvidia-smi`. llama-server ghi nhận 14.912 MiB, trong đó 14.807 MiB còn trống khi kiểm tra. Máy ảo chạy Linux x86_64, có RAM 13 GB và dùng llama.cpp b12977 CUDA với Qwen3-1.7B. Runtime dùng binary dựng sẵn cho CUDA 12.8. Các khuyến nghị quant/tốc độ ở Task 3–4 chỉ áp dụng cho môi trường Colab Tesla T4 này.

Ngưỡng gate được ghi trước phép đo tại `submission/gate.json`: mean KLD ≤ 0,05, same-top ≥ 90% và điểm tiếng Việt giảm không quá 5 điểm phần trăm so với Q8_0. Lý do đã ghi: giữ phân phối gần bản BF16 và chấp nhận tối đa 5 điểm phần trăm suy giảm trên tác vụ tiếng Việt.

| Model                  | Dung lượng (GiB) | Prefill 512 token/s ± độ lệch chuẩn | Decode 128 token/s ± độ lệch chuẩn | Mean KLD | Same-top |     Tiếng Việt | Gate |
| ---------------------- | ---------------: | ----------------------------------: | ---------------------------------: | -------: | -------: | -------------: | ---- |
| Qwen3-1.7B-Q4_K_M.gguf |           1,0314 |               3.799,294 ± 1.123,194 |                        140,7 ± 0,4 | 0,018165 |  90,441% | 21/30 (70,00%) | Qua  |
| Qwen3-1.7B-Q8_0.gguf   |           1,7084 |                 4.517,039 ± 570,232 |                        106,2 ± 0,1 | 0,002400 |  96,863% | 22/30 (73,33%) | Qua  |

Cả hai quant đều đạt gate. Trong lần đo này Q4_K_M có decode trung bình cao hơn Q8_0 khoảng 32,57%, còn điểm tiếng Việt thấp hơn 3,33 điểm phần trăm, vẫn trong ngưỡng 5 điểm. Q8_0 có mean KLD thấp hơn, điểm same-top cao hơn và tốc độ prefill trung bình đo được cũng cao hơn Q4_K_M. Mỗi phép đo tốc độ có 3 lần lặp. Điểm tiếng Việt chỉ dựa trên 30 câu và không đủ để kết luận chất lượng triển khai thực tế.

![Quant ladder](../results/quant.svg)

## 4 · Knee và tải

Phép đo dùng Q4_K_M, tải open-loop Poisson với prefix dùng chung, 32 token đầu ra, 20 yêu cầu mỗi mức và seed 22. Mỗi slot được warm-up trước khi đo và có 4096 token context, với tổng `-c = 4096 × -np`. SLO đặt trước là TTFT p95 ≤ 2 giây và ITL trung bình của mỗi request ≤ 100 ms. Đường 2 slot dùng lượt đo bổ sung đã ghi thông tin nguồn, còn dữ liệu ban đầu được giữ riêng trong `results/sweep.original.json`.

Starter tính ITL trung bình riêng cho từng request. Trường `itl_p95_s` và cột ITL p95 dưới đây là p95 của các giá trị trung bình đó, không phải p95 của mọi khoảng thời gian giữa hai token gộp lại. Goodput đếm các request có TTFT ≤ 2 giây và ITL trung bình ≤ 100 ms rồi chia cho thời gian đo.

| Slot (`-np`) | Số mức tải | Knee theo tốc độ gửi (request/s) | TTFT p95 tại knee | ITL p95 tại knee | Goodput tại knee (request/s) |
| -----------: | ---------: | -------------------------------: | ----------------: | ---------------: | ---------------------------: |
|            1 |          5 |                            3,272 |     0,947977 giây |      9,043182 ms |                     2,758391 |
|            2 |          7 |                            2,454 |     1,555927 giây |     11,746399 ms |                     2,067885 |
|            4 |          4 |                            2,454 |     1,762929 giây |     24,566101 ms |                     2,025624 |

Knee là tốc độ gửi tại mức tải còn đáp ứng tiêu chí TTFT và ổn định hàng chờ của starter. Goodput là tốc độ hoàn thành yêu cầu đạt SLO, nên khác với tốc độ gửi. Cả ba điểm knee đều có ITL p95 dưới 100 ms và tỷ lệ request đạt SLO bằng 100% trong mẫu đã đo. Cấu hình một slot có knee và goodput tại knee lớn nhất trong các cấu hình đã đo. Ở 4 slot, knee theo tốc độ gửi không cao hơn 2 slot và goodput tại knee thấp hơn cấu hình 1 slot.

Ở lượt 2 slot ban đầu, sweep dừng sớm sau một mức tải có TTFT p95 18,427 giây. Log cho thấy một khoảng chậm bất thường nhưng chưa xác định được nguyên nhân. Lượt đo bổ sung dùng dải tải thấp hơn đã ghi trước và có 7 mức. Tại 1,636 request/s, TTFT p95 là khoảng 0,903 giây. Dữ liệu gốc và dữ liệu đo bổ sung đều được giữ để truy xuất.

![Knee](../results/sweep.svg)

## Giới hạn và phần chưa đo

- Task 1–2 chạy CPU trên hai laptop khác nhau, còn Task 3–4 chạy GPU trên Google Colab. Không thể suy từ kết quả Tesla T4 ra tốc độ trên laptop hoặc runtime Colab khác.
- Nhóm đo Qwen3-1.7B thay cho model 8B theo thống nhất đã ghi. Chưa có phép đo đầy đủ trên Qwen3-8B.
- KLD dùng context 512 với 8 chunk, còn đánh giá tiếng Việt dùng 30 câu. Các tập nhỏ này chưa xác nhận chất lượng trên lưu lượng hoặc dữ liệu sản xuất. Cửa kiểm tra context dài chưa được đo và là phần tùy chọn của lab.
- Prefill có độ dao động giữa các lần lặp. GPU Colab, tình trạng máy và phiên runtime có thể thay đổi, vì vậy cần lặp phép đo trên đúng phần cứng đích trước khi chốt vận hành.
- Kết quả tải dùng workload open-loop với prefix chung và 32 token đầu ra. Workload, prompt, độ dài đầu ra hoặc mức tải khác có thể cho kết quả khác.
- Log cấp phát KV ở Task 1 và log prompt ở Task 2 được giữ riêng vì `results/logs/` không được commit. Việc xác nhận KV trong verifier dựa trên các trường tính toán và server check trong JSON. Khi cần đối chiếu log gốc, lấy file từ thành viên thực hiện phép đo.
- Tên CPU thương mại và RAM của hai laptop do thành viên phụ trách cung cấp. Metadata Windows trong JSON chỉ ghi định danh chip và chưa tự ghi đầy đủ RAM.
- Đề gốc yêu cầu đo trên laptop cá nhân và chưa nêu rõ chấp nhận số từ cloud. Việc dùng kết quả Colab để nộp cần theo hướng dẫn TA. Báo cáo giữ đúng nguồn máy đo từng phần.

## Tệp tái lập và kiểm tra bài nộp

Lệnh server của Task 1 nằm trong `results/kv.json` tại `server_checks[].argv`. Lệnh server cùng số đo 20 lượt của từng biến thể Task 2 nằm trong `results/prompt_order.json` tại `runs[].argv` và `runs[].turns`.

Task 3–4 dùng cấu hình ghi trước tại `submission/COLAB_CONFIG.json`. Runtime, mã nguồn gốc, hash dữ liệu và commit của lượt bổ sung nằm trong `submission/COLAB_RUN.json`. `submission/SWEEP_RETRY.json` ghi dải tải và lý do đo lại 2 slot. Hai notebook có output từng cell được giữ trong `notebooks/runs/`, còn `notebooks/Lab22_CUDA_Colab.ipynb` là notebook mẫu sạch để chạy lại phần CUDA.

Chạy `python verify.py` tại thư mục gốc repo để kiểm cả bốn phần cùng báo cáo. Bộ kiểm tra xác nhận hồ sơ đủ và các số có nhất quán, còn điểm bài lab do TA đánh giá theo `RUBRIC.md`.
