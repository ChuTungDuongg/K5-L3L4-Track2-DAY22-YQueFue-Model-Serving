# Notebook Colab cho phần CUDA của Lab 22

Notebook `Lab22_CUDA_Colab.ipynb` tự tải bản llama.cpp CUDA dựng sẵn chính thức, tải model vào Colab, chạy task 3 và 4 rồi đóng gói kết quả bàn giao. Hai thành viên còn lại có thể làm KV và prompt trên laptop riêng.

## Mở và chạy

- [Mở notebook từ main trên Colab](https://colab.research.google.com/github/ChuTungDuongg/K5-L3L4-Track2-DAY22-YQueFue-Model-Serving/blob/main/notebooks/Lab22_CUDA_Colab.ipynb)
- [Mở notebook từ nhánh PR trên Colab](https://colab.research.google.com/github/ChuTungDuongg/K5-L3L4-Track2-DAY22-YQueFue-Model-Serving/blob/codex/colab-prebuilt-runtime/notebooks/Lab22_CUDA_Colab.ipynb)

Trước khi PR được merge, dùng nhánh PR. Nếu Colab không mở được đường dẫn nhánh, tải file `.ipynb` từ PR rồi chọn **File → Upload notebook** trong Colab. Sau khi merge, dùng liên kết `main`.

1. Chọn **Runtime → Change runtime type → T4 GPU**.
2. Đọc và chốt ô cấu hình trước khi đo. Mặc định là Qwen3-1.7B, chỉ chạy task 3 và 4.
3. Chọn **Runtime → Run all**. Lần đầu cần thời gian tải khoảng 6,4 GB model và tải thêm khoảng 824 MB gói llama.cpp/CUDA. Không biên dịch ở chế độ mặc định.
4. Đọc trạng thái cuối cùng, xem báo cáo và tải ZIP ở ô cuối.

Notebook dùng `REPO_REF = "auto"`: lấy `main` nếu đã có pipeline Colab, nếu chưa thì lấy nhánh `codex/colab-prebuilt-runtime`. Nhánh và commit thực tế luôn được in ra. Repo có thay đổi ở file Git theo dõi sẽ không bị tự ghi đè.

## Model và dependency

Mặc định notebook tự tải ba file vào `/content/lab22/models/`:

| File | Dung lượng gần đúng |
|---|---:|
| `Qwen3-1.7B-Q4_K_M.gguf` | 1,11 GB |
| `Qwen3-1.7B-Q8_0.gguf` | 1,83 GB |
| `Qwen3-1.7B-BF16.gguf` | 3,45 GB |

Bản BF16 dùng để tự tính base logits KLD nên không cần tải `.kld` thủ công. Các file model được kiểm SHA-256. Đổi `MODEL_TIER` thành `"smoke"` nếu chỉ muốn thử luồng với Qwen3-0.6B.

Runtime dùng thư viện chuẩn Python và bản chính thức llama.cpp b12977 CUDA 12.8 có kiểm SHA-256. Không dùng PyTorch, TorchAO, Transformers hay Accelerate và không nâng cấp hàng loạt gói Colab. `pytest` trong requirement chỉ phục vụ kiểm thử phát triển.

## Sau khi chạy cần tải gì về?

Chỉ tải ZIP dạng `lab22-cuda-<mã-lần-chạy>.zip` trong `/content/lab22/colab-runs/`. ZIP không chứa weights `.gguf`, base logits `.kld` hoặc bộ tải thêm khoảng 824 MB gói llama.cpp/CUDA. Không biên dịch ở chế độ mặc định.

Giải nén ra thư mục tạm và đọc `BAN_GIAO.md`. Gửi nguyên ZIP cho thành viên giữ báo cáo rồi chép từng file về cùng đường dẫn trong repo:

```text
results/quant.json
results/quant.svg
results/sweep.json
results/sweep.svg
results/logs/                  # Log giữ để đối chiếu, không cần commit
submission/gate.json
submission/COLAB_CONFIG.json
submission/COLAB_RUN.json
submission/VERIFY_CUDA.txt
submission/CUDA_REPORT.md
```

Nếu chạy thất bại hoặc bị dừng, một số kết quả sẽ thiếu. Vẫn tải ZIP để giữ log và cấu hình. `COLAB_RUN.json` ghi trạng thái và máy đo thực tế.

Không chép đè `results/kv.json`, `results/prompt_order.json`, `results/prompt_order.svg` hoặc `submission/REPORT.md` của các thành viên khác. Người giữ báo cáo lấy số và nội dung trong `CUDA_REPORT.md` để ghép vào báo cáo chung. Nếu bật tùy chọn chạy thêm KV/prompt, các kết quả đó thuộc máy Colab và phải ghi đúng nguồn.

Chỉ kiểm phần CUDA:

```bash
python verify.py --scope cuda
```

Sau khi ghép đủ bốn phần và viết xong báo cáo, kiểm toàn bộ:

```bash
python verify.py
```

## Đọc kết quả đúng phạm vi

`cuda_deliverables_ready` xác nhận các file CUDA qua bộ kiểm tra, chưa xác nhận bài nộp cả nhóm hoàn tất. Nếu gate trượt, notebook có thể vẫn đo tải Q8 để nghiên cứu nhưng ghi rõ không đủ cơ sở khuyến nghị triển khai. Không nới gate sau khi thấy số.

GPU được đo là GPU Colab, không phải GPU laptop. Ghi rõ nguồn máy của từng phần trong báo cáo và không coi các số TTFT của laptop là số đo trên Colab.

## Dọn dung lượng

Sau khi đã giữ ZIP và kết quả cần thiết, có thể xóa runtime Colab để bỏ model và llama.cpp. Không commit `models/`, `.gguf`, `.kld`, bộ build hoặc toàn bộ `colab-runs/`. Nhớ dọn phần llama.cpp và model đã tải dở trên laptop khi không còn dùng.

## Theo dõi và tiếp tục build

Build llama.cpp dùng CPU. Notebook hiển thị log trực tiếp và báo thời gian chờ khi một file CUDA mất lâu để biên dịch.
`BUILD_JOBS = 0` tự chọn mức song song. Có thể thử 4 tiến trình nếu còn RAM, nhưng số tiến trình không làm tăng CPU Colab được cấp.
Không đổi biến giữa lúc một lệnh build đang chạy vì chỉ lệnh tiếp theo mới đọc được cấu hình mới.

Giữ nguyên thư mục `/content/llama.cpp-b12977/build/` nếu muốn tiếp tục phần đã biên dịch.
Sau khi dừng ô pipeline và cập nhật helper, có thể chạy:

```bash
python tools/colab_resume.py --jobs 4 --stop-build
```

Helper chỉ dừng cây tiến trình đang build đúng thư mục llama.cpp đó. Nó giữ nguyên file đã build rồi gọi CMake tiếp tục.
Sau khi helper báo hoàn thành, chạy lại ô pipeline. Không cần xóa hoặc khởi động lại runtime.

## Bỏ qua bước biên dịch

Notebook mặc định `RUNTIME_MODE = "prebuilt"`, tải hai gói chính thức của cùng llama.cpp b12977 và kiểm SHA-256.
Không cần cài Torch/TorchAO hoặc biên dịch C++/CUDA. Thư mục runtime là `/content/llama-prebuilt-b12977/`.
Gói chính thức được build trên Ubuntu 24.04. Notebook xác nhận khả năng nạp thư viện và nhận GPU, nhưng bước nạp/sinh token thực tế vẫn có thể phát hiện giới hạn driver.
Nếu gặp lỗi GLIBC hoặc CUDA, giữ ZIP log. Không có lượt source build nào tự khởi động để che lỗi.
Chọn `RUNTIME_MODE = "source"` khi thật sự muốn build hoặc tiếp tục thư mục build cũ. `BUILD_JOBS` chỉ áp dụng cho source.

## Đối chiếu quy định lab

README gốc cho phép dùng llama.cpp dựng sẵn. Tuy nhiên, đề yêu cầu số đo trên laptop cá nhân và chưa nói rõ chấp nhận cloud.
Xác nhận với TA về số đo Colab trước khi nộp. Báo cáo phải ghi đúng máy đo thực tế. Không đổi dữ liệu, ngưỡng hoặc cách tính để làm kết quả đạt.
