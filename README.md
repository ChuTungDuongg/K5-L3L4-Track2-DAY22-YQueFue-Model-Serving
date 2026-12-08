# LAB 22 · Serving model bằng số đo

**Câu hỏi của buổi lab: trên laptop của bạn, engine + quant + số slot nào phục vụ Trợ lý Vận hành tốt nhất dưới SLO?**

LogiX-VN là công ty hư cấu; mọi dữ liệu trong repo là synthetic. Model: Qwen3 (Apache-2.0).
105 phút trong buổi (11:00–12:45) · nộp 12:45–13:00 · nhóm 1–3 người · laptop, không cần GPU rời · Python 3.11+ stdlib, không `pip install`.

![Bốn số đo, một khuyến nghị](assets/lab22-path.svg)

Đo bốn thứ trên chính máy bạn, rồi viết **một khuyến nghị có số**. Không có đáp án chung cho cả lớp: mỗi máy cho một knee khác nhau.
Script trong `steps/` là **starter tuỳ chọn**. Bạn có thể dùng Ollama, MLX, vLLM, hay viết bộ đo của mình, miễn là nộp đủ các thứ ở cuối trang và đo trung thực.

> Mở [`guide/index.html`](guide/index.html) trong trình duyệt: guide tương tác, mỗi câu hỏi một trang, có mô phỏng KV, prefix cache, gate và hàng chờ.

## Chạy phần CUDA trên Google Colab

Mở [`notebooks/Lab22_CUDA_Colab.ipynb`](notebooks/Lab22_CUDA_Colab.ipynb), chọn GPU rồi **Run all**.
Notebook tải bản llama.cpp CUDA dựng sẵn chính thức, kiểm SHA-256, tải Qwen3-1.7B Q4/Q8 cùng BF16 vào runtime, tính base logits và chạy task 3, 4.
Mặc định không biên dịch. Nếu gói dựng sẵn không tương thích thư viện hệ thống hoặc driver, notebook báo lỗi rõ và giữ log, không âm thầm chuyển sang build dài.
Không cần cài hoặc nâng cấp Torch/TorchAO. Các model không tải về laptop.
Cuối lượt chạy, tải ZIP kết quả và bàn giao theo [hướng dẫn Colab](notebooks/README.md).
Mặc định đây là phần của thành viên CUDA, còn KV và prompt do hai thành viên khác thực hiện.
Kết quả cần ghi rõ máy đo là GPU Colab thực tế, không phải GPU laptop.
Đề gốc yêu cầu đo trên laptop cá nhân và chưa nêu rõ việc nộp số từ Colab. Hỏi TA về phạm vi máy được chấp nhận trước khi dùng số Colab để nộp.

## 0 · Chuẩn bị, tối hôm trước (không tính vào 105′)

```bash
brew install llama.cpp                       # macOS. Linux/Windows: bản build sẵn ở github.com/ggml-org/llama.cpp/releases,
                                             #   rồi export LLAMA_BIN_DIR=<thư mục có llama-server>
python tools/get_models.py --tier 16gb       # Qwen3-8B Q4_K_M + Q8_0, 13,7 GB, kiểm sha256, tải tiếp được nếu đứt
python -m pytest -q tests                    # kiểm thử code, không cần model
python steps/1_kv.py                         # không cần model: thấy bảng KV là xong
```

| RAM máy | Tải | Ghi chú |
|---|---|---|
| ≥ 16 GB | `--tier 16gb` · Qwen3-8B Q4_K_M (5,0 GB) + Q8_0 (8,7 GB) | model của đề |
| 8 GB | `--tier 8gb` · Qwen3-1.7B Q4_K_M + Q8_0 (2,9 GB) | ghi rõ trong REPORT |
| thử nhanh | `--tier smoke` · Qwen3-0.6B BF16 (1,2 GB), tự `llama-quantize` ra Q8_0 và Q4_K_M | GV dùng tier này để dựng số mẫu |

Base logits cho KLD (task 3) do GV phát: Qwen3-8B BF16 cần ~16 GB, laptop không tính nổi. File ~620 MB cho 8 chunk × 512 token;
dung lượng do vocab quyết định (151.936 token của Qwen3), không do cỡ model: GV đo 77,5 MB mỗi chunk.

**Thời gian thật.** GV đo Qwen3-8B Q4_K_M trên MacBook Air M4 16 GB (không quạt, đã nóng): prefill 68–93 token/s, decode 12,8–13,6 token/s.
Một lượt prompt 3k token không có cache mất 32–44 giây. Từ đó:

![Thời gian ước tính với Qwen3-8B](assets/lab22-time.svg)

Task 2 đủ 20 lượt × 3 biến thể với 8B gần hết 25′: script đo lượt đầu rồi báo trước. Hết giờ thì chạy `--turns 10` và ghi rõ trong REPORT.

## 1 · KV calculator (20′): mỗi token tốn bao nhiêu byte?

```bash
python steps/1_kv.py --model models/Qwen3-8B-Q4_K_M.gguf --config data/configs/Qwen3-8B.json --cache-types f16 q8_0
```

![KV per token theo cỡ Qwen3](assets/lab22-kv.svg)

- Viết hàm đọc `config.json` → bytes/token (starter: `servekit/kv.py`). Tính cho ≥ 3 config.
- Để llama-server tự nói nó cấp phát bao nhiêu ở cùng `-c`. Ở b12977 dòng `llama_kv_cache: size = …` **chỉ in với `-v`**, và in hai lần: lần đầu 0,00 MiB là lượt thử "fit".
- Hai con số phải khớp (≤ 2 %). Lệch thì giải thích. Công thức không dùng được cho model hybrid (Qwen3.5/Qwen4) và MLA (DeepSeek): hàm từ chối thay vì trả số sai.

## 2 · Thứ tự prompt (25′): đặt giờ ở đầu thì mất gì?

Prompt mỗi lượt của Trợ lý Vận hành: system + luật (894 token) + 18 tool schema + câu hỏi ≈ 3.032 token.
A để khối cố định ở đầu, giờ và câu hỏi ở cuối. B đặt giờ lên đầu. Cùng token, khác thứ tự. **Viết dự đoán vào REPORT trước khi chạy.**

```bash
python steps/2_prompt_order.py --model models/Qwen3-8B-Q4_K_M.gguf               # A·reuse 0, B·reuse 0, B·reuse 256; 20 lượt; -np 1
python steps/2_prompt_order.py --model ... --trim-demo                            # tuỳ chọn: --cache-reuse dùng để làm gì
```

![TTFT theo bố cục prompt](assets/lab22-prompt.svg)

Mỗi response của llama-server có `timings.cache_n` (token lấy từ cache) và `timings.prompt_n` (token phải tính lại): đọc hai số đó, đừng chỉ nhìn TTFT.
GV đã đoán sai một nửa: `--cache-reuse 256` **không** cứu được B. Lý do nằm trong `tools/server/server-context.cpp` (b12977): vòng reuse chỉ bỏ qua token thừa trong cache,
không bỏ qua token mới của prompt, nên một token giờ đã đổi chặn mọi khớp phía sau. Khi prompt mới *bỏ bớt* một đoạn (cắt lịch sử), reuse mới có tác dụng.

## 3 · Quant ladder + gate (35′): nhanh hơn bao nhiêu, mất gì?

Ngưỡng gate viết vào `submission/gate.json` **trước khi đo** (script từ chối chạy khi ngưỡng trống và ghi lại lúc file được sửa). Định dạng, số chỉ là ví dụ:

```json
{"max_mean_kld": 0.05, "min_same_top_pct": 90, "max_vi_drop_pts": 5, "why": "một câu: vì sao chọn các ngưỡng này"}
```

```bash
python steps/3_quant.py --models models/Qwen3-8B-Q4_K_M.gguf models/Qwen3-8B-Q8_0.gguf --kld-base models/Qwen3-8B-base.kld
```

![Quant ladder](assets/lab22-quant.svg)

- **Cửa 1 · phân phối:** `llama-perplexity --kl-divergence` so với base logits 16 bit: mean KLD, % trùng token đầu, tỉ lệ PPL. Cùng `-c`, cùng số chunk cho mọi bản.
- **Cửa 2 · context dài:** needle ở độ dài đã hứa. Tuỳ chọn trong lab, bắt buộc trước khi ship thật.
- **Cửa 3 · việc thật:** 30 task LogiX tiếng Việt (`data/logix/vi_tasks.jsonl`), mỗi câu một đáp án kiểm được; so điểm với bản lớn nhất.
- Tốc độ: `llama-bench` pp512 (prefill) và tg128 (decode), lặp ≥ 3 lần, ghi mean ± stddev. Quant tăng tốc decode, không tăng tốc prefill: kiểm điều đó trên máy bạn.

## 4 · Open-loop sweep (25′): bao nhiêu request/s thì vỡ SLO?

Ghi SLO trước (mặc định TTFT p95 ≤ 2 s, ITL ≤ 100 ms). Request đến theo nhịp Poisson riêng, không chờ nhau (open-loop).

```bash
python steps/4_sweep.py --model models/Qwen3-8B-Q4_K_M.gguf                      # -np 1 2 4, rate tự chọn theo thời gian phục vụ đo được
python steps/4_sweep.py --model ... --np 1 2 4 8 --rates 0.1 0.2 0.3 0.5 --n 20   # tự chọn mức
```

![Knee theo số slot](assets/lab22-knee.svg)

GV đo Qwen3-0.6B trên MacBook Air M4 (vòng rỗng = hàng chờ đang dài ra, không được tính là knee). Dự đoán trước khi đo là `-np 4` thắng; thực tế `-np 2` cho knee cao nhất (4,02 req/s), còn `-np 4` và `-np 8` chỉ làm mỗi bước decode chậm hơn mà không xong thêm request nào mỗi giây. Máy của bạn có thể cho thứ tự khác: đó là lý do phải đo.

Ba điều starter làm thay bạn, nên nói trong REPORT nếu bạn tự viết bộ đo:
- **Warm-up mọi slot.** llama.cpp giữ **một cache riêng cho mỗi slot**: một prefix 3k token đã nằm trong slot 0 không giúp gì slot 1. Không warm-up, các request đầu của mỗi slot trả cả một lượt prefill lạnh.
- **Một chuỗi đến cho mọi mức** (cùng seed): các mức chỉ khác nhau ở tốc độ, nên đường p95 không răng cưa vì may rủi của 20 request.
- **Cùng độ dài input/output** ở mọi mức (`ignore_eos`, `--n-predict 32`) và `-c = 4096 × -np`: với `-np` cố định, mỗi slot chỉ có `-c ÷ -np` context.

## Nộp

| Thứ cần nộp | Ở đâu |
|---|---|
| Bốn file kết quả | `results/kv.json`, `results/prompt_order.json`, `results/quant.json`, `results/sweep.json` (+ các `.svg`) |
| Ngưỡng gate, ghi trước khi đo | `submission/gate.json` |
| Báo cáo có khuyến nghị | `submission/REPORT.md` (đã có khung; mẫu đầy đủ của GV: [`reference/REPORT-example.md`](reference/REPORT-example.md)) |

```bash
python verify.py      # kiểm tra deliverable đủ và khớp nhau; không chấm ai nhanh hơn
```

Cách chấm: [RUBRIC.md](RUBRIC.md). Máy chậm, model nhỏ hơn đề, hay phần không chạy kịp nhưng được nói rõ trong REPORT: không bị trừ. Số không khớp `results/`: bị trừ nặng.

## Dùng engine khác

Được. Ghi kết quả vào `results/*.json` với các trường `verify.py` đọc (xem file mẫu trong `reference/m4air16-qwen3-0.6b/`):
`kv.json`: `calc[].bytes_per_token_f16`, `server_checks[].server_mib, diff_pct` ·
`prompt_order.json`: `runs[].layout ∈ {A,B}, turns[].ttft_s, cache_n` ·
`quant.json`: `rows[].repeats, tg128_tok_s, kld.mean_kld, vi.score_pct, gate.pass`, `gate_thresholds` ·
`sweep.json`: `load.kind` chứa "open", `slo.ttft_p95_s`, `curves[].np, points[].rate, ttft_p95_s, knee_rate`.

## Tuỳ chọn, không chấm

- `-np 8`, `--prefix unique` (mỗi request một prefix riêng: knee rơi xuống đâu khi không có cache?), `--burstiness 0.5` (tải dồn).
- KV cache q8_0 (`-ctk q8_0 -ctv q8_0`) trong sweep: thêm slot được bao nhiêu, gate cửa 1 có đổi không?
- Cửa 2: needle-in-a-haystack ở 16k/32k cho Q4_K_M vs Q8_0.
- $/1M token tại knee với giá thuê giả định (deck phần 01).

## Repo có gì

| Đường dẫn | Nội dung |
|---|---|
| `servekit/` | `kv.py` (công thức + đọc log) · `client.py` (client streaming, đo TTFT/ITL, stdlib asyncio) · `load.py` (Poisson, p95, goodput, knee) · `server.py` · `prompts.py` · `svgplot.py` |
| `steps/` | bốn starter, một task một file |
| `data/configs/` | `config.json` của Qwen3 0.6B/1.7B/4B/8B/14B (Hugging Face, 06/12/2026) |
| `data/logix/` | system prompt, 18 tool, câu hỏi tài xế, 30 task tiếng Việt, văn bản KLD (sinh bằng `tools/make_data.py`, seed 22) |
| `reference/` | số GV đo thật (Qwen3-0.6B, MacBook Air M4 16 GB) + probe thời gian Qwen3-8B + báo cáo mẫu |
| `guide/index.html` | guide tương tác (mở offline) |
| `tools/` | `get_models.py` · `make_data.py` · `make_figures.py` (vẽ hình README từ `reference/`) |
