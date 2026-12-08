# Phần CUDA để ghép báo cáo nhóm

Trạng thái: **cuda_deliverables_ready**.
Commit mã nguồn: `a3a09963d396be093a10afe7b47dfb99c1fd8fb1`.
Máy đo là GPU Colab, không phải GPU laptop. Chỉ áp dụng kết quả tải cho runtime được ghi bên dưới.

## Máy và ngưỡng đã ghi trước

```json
{
  "runtime": {
    "llama_bin_dir": "/content/llama-prebuilt-b12977/runtime/llama-b12977",
    "library_path": "/content/llama-prebuilt-b12977/runtime/cudart-llama-b12977-bin-ubuntu-cuda-12.8-x64:/content/llama-prebuilt-b12977/runtime/llama-b12977",
    "version": "version: 1.1.1-dev (build 12977, commit 1579b0254)\nbuilt with GNU 13.3.0 for Linux x86_64",
    "devices": "Available devices:\n  CUDA0: Tesla T4 (14912 MiB, 14807 MiB free)",
    "runtime_kind": "prebuilt",
    "llama_ref": "b12977",
    "llama_commit": "1579b02545274244eb159d204218d8dfab37baf0",
    "gpu": [
      {
        "name": "Tesla T4",
        "compute_cap": "7.5",
        "memory_mib": 15360,
        "cuda_architecture": "75"
      }
    ],
    "cuda_architectures": [
      "75"
    ],
    "reused": false,
    "assets": [
      {
        "name": "llama-b12977-bin-ubuntu-cuda-12.8-x64.tar.gz",
        "size": 229754183,
        "sha256": "894a5a682bf6dd95782b2f3225da8eb042ec99dc1d934b0d6d8ac1088a2b9ef9"
      },
      {
        "name": "cudart-llama-b12977-bin-ubuntu-cuda-12.8-x64.tar.gz",
        "size": 594373580,
        "sha256": "55bdcd57443b431f9397a7256dc9d292ceb9b001e452405be0d72662bc948964"
      }
    ],
    "host_libc": [
      "glibc",
      "2.39"
    ]
  },
  "gate": {
    "max_mean_kld": 0.05,
    "min_same_top_pct": 90,
    "max_vi_drop_pts": 5,
    "why": "Giữ phân phối gần bản BF16 và chấp nhận giảm tối đa 5 điểm phần trăm so với Q8 trên task tiếng Việt."
  },
  "slo": {
    "ttft_p95_s": 2.0,
    "itl_s": 0.1
  }
}
```

## So sánh Q4 và Q8

| Model | Decode token/s ± std | Prefill token/s | Mean KLD | Same-top % | Điểm Việt % | Gate |
|---|---:|---:|---:|---:|---:|---|
| Qwen3-1.7B-Q4_K_M.gguf | 140.75 ± 0.41 | 3799.29 | 0.018165 | 90.44 | 70.00 | Qua |
| Qwen3-1.7B-Q8_0.gguf | 106.17 ± 0.13 | 4517.04 | 0.002400 | 96.86 | 73.33 | Qua |

## Đo tải

Bản được chọn để đo tải: `Qwen3-1.7B-Q4_K_M.gguf`.

| Slot | Knee req/s theo TTFT và hàng chờ | ITL p95 tại knee (ms) | Goodput tại knee (req/s) |
|---:|---:|---:|---:|
| 1 | 3.272 | 9.043182193548295 | 2.7583906756367917 |
| 2 | 2.454 | 11.746399419353697 | 2.0678852446484175 |
| 4 | 2.454 | 24.566101096774393 | 2.0256241517996965 |

## Cần nhóm kết luận thêm

Knee trong starter xét TTFT và độ ổn định hàng chờ. Đối chiếu thêm ITL với SLO trước khi chọn số slot.
Dùng các số ở trên để viết khuyến nghị. Nếu không có điểm tải đạt SLO hoặc không có bản qua gate, ghi rõ điều đó.
Đây là phần viết từ dữ liệu thực đo để ghép vào REPORT.md, chưa thay thế báo cáo hoàn chỉnh của nhóm.
Các phép đo KLD có tập dữ liệu nhỏ, điểm tiếng Việt chỉ dựa trên 30 câu và GPU Colab có thể khác giữa các phiên.

## Lượt đo tải bổ sung

Phần quant và các đường slot không đo lại được giữ từ lượt gốc. Đường slot được bổ sung lấy từ lượt chạy mới có cùng model, dữ liệu và SLO. Xem SWEEP_RETRY.json để biết dải tải ghi trước đo. sweep.original.json giữ nguyên lượt cũ, sweep.retry.json giữ riêng số đo mới.

## Đường tải được đo lại

Giữ nguyên dữ liệu gốc trong sweep.original.json. sweep.retry.json chứa dữ liệu mới. Chỉ ghép các đường khi model, SLO, workload, engine, máy đo và context khớp. Xem SWEEP_RETRY.json và provenance từng đường.
