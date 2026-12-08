# Bàn giao của thành viên A · Task 1 (KV calculator)

Gửi B: dán phần "Đoạn cho REPORT" vào mục `## 1 · KV calculator` của `submission/REPORT.md`.
File kèm theo: `results/kv.json`, `results/logs/kv-Qwen3-1.7B-Q4_K_M-{f16,q8_0,q4_0}.log`.
`results/logs/` nằm trong `.gitignore`, nên phải gửi log riêng, không qua git.

## Đoạn cho REPORT

> Phần KV đo trên laptop của thành viên A: Intel Core i7-9750H (6 nhân / 12 luồng), RAM 32 GB, Windows 11 Home, chỉ chạy CPU (llama.cpp b12977 bản `win-cpu-x64`, commit 1579b0254). Model: Qwen3-1.7B Q4_K_M (`unsloth/Qwen3-1.7B-GGUF`, sha256 b139949c…). Cỡ model nhỏ hơn đề (8B) theo thống nhất của nhóm.

Công thức: **bytes/token = 2 (K và V) × layers × kv_heads × head_dim × byte/phần tử** (f16 = 2 byte). Qwen3 dùng GQA với 8 KV head và head_dim 128 ở mọi cỡ, nên chỉ số layer làm thay đổi kết quả.

| Config | layers | kv_heads | head_dim | B/token (f16) | KiB/token | MiB @ `-c 4096` | MiB @ 32k |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 28 | 8 | 128 | 114.688 | 112 | 448 | 3.584 |
| Qwen3-1.7B | 28 | 8 | 128 | 114.688 | 112 | 448 | 3.584 |
| Qwen3-4B | 36 | 8 | 128 | 147.456 | 144 | 576 | 4.608 |
| Qwen3-8B | 36 | 8 | 128 | 147.456 | 144 | 576 | 4.608 |
| Qwen3-14B | 40 | 8 | 128 | 163.840 | 160 | 640 | 5.120 |

Đối chiếu với llama-server (Qwen3-1.7B Q4_K_M, `-c 4096 -np 1 -v`):

| Kiểu KV | Tính (MiB) | Server báo (MiB) | Lệch |
|---|---|---|---|
| f16 | 448,00 | 448,00 | 0,00 % |
| q8_0 (`-fa on`) | 238,00 | 238,00 | 0,00 % |
| q4_0 (`-fa on`) | 126,00 | 126,00 | 0,00 % |

Hai số khớp tuyệt đối vì Qwen3 là attention chuẩn: không có sliding window, layer tuyến tính hay MLA, và server cấp đúng 4096 cell như `-c`. Số "server báo" lấy từ dòng `llama_kv_cache: size = …` của lần cấp phát thật. Lượt thử "fit" in `CPU KV buffer size = 0.00 MiB` nên đã bỏ qua. Với KV lượng tử, mỗi block 32 phần tử còn cần thêm một scale f16, nên q8_0 tốn 34/32 byte và q4_0 tốn 18/32 byte mỗi phần tử. Vì vậy q8_0 không phải đúng một nửa f16 mà là 238 MiB thay vì 224.

Ý nghĩa với nhóm: ở f16, mỗi slot 4096 token của 1.7B cần 448 MiB KV. Sweep với `-c = 4096 × -np` nên `-np 4` cần 1,75 GiB KV, chưa tính trọng số model (1,1 GB).

## Lệnh đã chạy

```powershell
$env:PATH = "C:\Lab-AI\llama.cpp\b12977;$env:PATH"
python steps/1_kv.py --model models/Qwen3-1.7B-Q4_K_M.gguf --config data/configs/Qwen3-1.7B.json --cache-types f16 q8_0 q4_0
python verify.py   # 1 · KV calculator: PASS (5 config) · 1 · khớp server: PASS (lệch lớn nhất 0,00 %)
```

## Lưu ý cho cả nhóm khi chạy trên Windows

1. **Bản hiện tại hỗ trợ `LLAMA_BIN_DIR` trên Windows**: `find()` dùng `shutil.which()` để tìm cả file `.exe`. Có thể đặt biến này đến thư mục chứa llama.cpp hoặc thêm thư mục vào `PATH` như lệnh ở trên.
2. **Đã sửa `servekit/server.py`**: bản gốc tắt server bằng `SIGINT`, Windows báo `ValueError: Unsupported signal: 2`, và llama-server bị bỏ lại chạy ngầm. Bản sửa dùng `terminate()` trên Windows. Task 2 và task 4 cũng dùng hàm này, nên B và chủ máy CUDA cần lấy bản sửa nếu chạy Windows.
3. Đặt `PYTHONIOENCODING=utf-8` (`$env:PYTHONIOENCODING="utf-8"`) nếu console báo `UnicodeEncodeError` khi in tiếng Việt.
4. `tools/get_models.py` hiện giữ `.part` khi mạng bị ngắt, tự thử lại và tải tiếp nếu server hỗ trợ Range. Nếu server gửi lại cả file, script bắt đầu ghi từ đầu để tránh nối trùng dữ liệu. Chỉ sau khi đủ byte và SHA-256 khớp, file mới được đổi sang tên cuối. `.part` bị xoá khi nội dung đã tải đủ nhưng checksum không khớp.
5. Trường `machine` trong JSON trên Windows không ghi tên chip thương mại và RAM. Hãy bổ sung bằng tay trong REPORT.
