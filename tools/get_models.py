#!/usr/bin/env python3
"""Download the lab's GGUF files into models/ (or $N22_MODELS), check sha256, resume if the network drops.

  python tools/get_models.py --tier 16gb     # Qwen3-8B Q4_K_M + Q8_0 (13,7 GB) — the outline's lab model
  python tools/get_models.py --tier 8gb      # Qwen3-1.7B Q4_K_M + Q8_0 (2,9 GB) — laptops with 8 GB
  python tools/get_models.py --tier 8gb --include-base  # also BF16 (3,45 GB), for self-contained KLD in Colab
  python tools/get_models.py --tier smoke    # Qwen3-0.6B BF16 (1,2 GB), then llama-quantize → Q8_0, Q4_K_M
  python tools/get_models.py --list

Sizes and hashes read from the Hugging Face API on 2026-12-06; the pinned 1.7B BF16 entry was checked on 2026-12-08.
Qwen3 is Apache-2.0. Base logits (.kld) are NOT downloaded: obtain the correct file from the teacher,
or use steps/3_quant.py --base-model <BF16.gguf> to compute them from the exact same model.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEST = Path(os.environ.get("N22_MODELS", ROOT / "models"))
HF = "https://huggingface.co/{repo}/resolve/{revision}/{file}"
# Checked against the primary HF tree API, including its LFS SHA256, on 2026-12-08.
# https://huggingface.co/api/models/unsloth/Qwen3-1.7B-GGUF/tree/d7f544eead698dbd1f15126ef60b45a1e1933222
REVISIONS = {"unsloth/Qwen3-1.7B-GGUF": "d7f544eead698dbd1f15126ef60b45a1e1933222"}

FILES = {
    "Qwen3-8B-Q4_K_M.gguf": ("Qwen/Qwen3-8B-GGUF", 5027783488, "d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785"),
    "Qwen3-8B-Q8_0.gguf": ("Qwen/Qwen3-8B-GGUF", 8709518112, "408b955510e196121c1c375201744783b5c9a43c7956d73fc78df54c66e883d6"),
    "Qwen3-1.7B-Q4_K_M.gguf": ("unsloth/Qwen3-1.7B-GGUF", 1107409472, "b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897"),
    "Qwen3-1.7B-Q8_0.gguf": ("unsloth/Qwen3-1.7B-GGUF", 1834426944, "0becaa825564295d82e9af4d008bca5f8b7f5f73bf1c6a0b58f7c53ef26b47fd"),
    "Qwen3-1.7B-BF16.gguf": ("unsloth/Qwen3-1.7B-GGUF", 3447349568, "3412cc86f04dd7b49cb5fe05249690a95d643ee0f1f980cd5e777a8f40eb37f9"),
    "Qwen3-0.6B-BF16.gguf": ("unsloth/Qwen3-0.6B-GGUF", 1198182848, "f9c9f1d3c1e21755b82d4e165f88dbbbd4355646d632fb5d6cef7c66ed4ee04e"),
}
TIERS = {
    "16gb": ["Qwen3-8B-Q4_K_M.gguf", "Qwen3-8B-Q8_0.gguf"],
    "8gb": ["Qwen3-1.7B-Q4_K_M.gguf", "Qwen3-1.7B-Q8_0.gguf"],
    "smoke": ["Qwen3-0.6B-BF16.gguf"],
}
BASE_MODELS = {"8gb": "Qwen3-1.7B-BF16.gguf", "smoke": "Qwen3-0.6B-BF16.gguf"}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def download_file(url: str, out: Path, size: int, digest: str, *, retries: int = 3) -> Path:
    """Resume a verified download, restarting safely if the server ignores Range.

    Only a correct size AND SHA256 can promote a .part file to the final path.
    A corrupt existing final file remains in place until its replacement passes.
    """
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    if out.exists():
        print(f"  kiểm sha256 của {out.name} đã có …", flush=True)
        if out.stat().st_size == size and sha256(out) == digest:
            print(f"✓ {out.name} đã có, sha256 khớp")
            return out
        print(f"  {out.name} không khớp, tải bản thay thế.", flush=True)

    for attempt in range(retries + 1):
        have = part.stat().st_size if part.exists() else 0
        if have >= size:
            if have == size and sha256(part) == digest:
                part.replace(out)
                return out
            part.unlink()
            have = 0
        headers = {"Accept-Encoding": "identity"}
        if have:
            headers["Range"] = f"bytes={have}-"
        # A different public resolve query avoids stale range-specific CDN redirects.
        separator = "&" if "?" in url else "?"
        request_url = f"{url}{separator}download=true&lab22_resume={have}-{attempt}"
        request = urllib.request.Request(request_url, headers=headers)
        print(f"↓ {out.name} ({size / 1e9:.2f} GB)" + (f" tiếp từ {have / 1e9:.2f} GB" if have else ""), flush=True)
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                status = response.status
                if status == 206:
                    matched = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",
                                           response.headers.get("Content-Range", "").strip())
                    if not matched or tuple(map(int, matched.groups())) != (have, size - 1, size):
                        raise ValueError("Content-Range không khớp, không ghi thêm vào file.")
                    mode, got = ("ab" if have else "wb"), have
                elif status == 200:
                    # Some servers ignore Range and return the complete body. Do
                    # not append that body to a partial download: restart instead.
                    mode, got = "wb", 0
                else:
                    raise ValueError(f"HTTP {status} không hợp lệ cho file model.")
                length = response.headers.get("Content-Length")
                if length is not None and (not length.isdigit() or int(length) != size - got):
                    raise ValueError("Content-Length không khớp kích thước cần tải.")
                if response.headers.get("Content-Encoding", "identity").lower() != "identity":
                    raise ValueError("Không hỗ trợ response nén cho tải tiếp theo byte.")
                last_progress = time.monotonic()
                with part.open(mode) as target:
                    while block := response.read(1 << 20):
                        if got + len(block) > size:
                            raise ValueError("Response lớn hơn kích thước model đã xác minh.")
                        target.write(block)
                        got += len(block)
                        now = time.monotonic()
                        if now - last_progress >= 10:
                            print(f"  {got / size * 100:5.1f} %", flush=True)
                            last_progress = now
                if got != size:
                    raise OSError("Response kết thúc trước khi đủ dữ liệu.")
        except (OSError, ValueError, urllib.error.URLError, http.client.IncompleteRead) as error:
            if attempt >= retries:
                detail = f"HTTP {error.code}" if isinstance(error, urllib.error.HTTPError) else type(error).__name__
                # Never print exception URLs or signed CDN redirects.
                raise SystemExit(f"✗ {out.name}: tải chưa hoàn tất ({detail}). Giữ .part để chạy tiếp.") from None
            time.sleep(min(2 ** attempt, 8))
            continue
        print("  kiểm sha256 …", end="", flush=True)
        if part.stat().st_size != size or sha256(part) != digest:
            part.unlink()
            raise SystemExit(f"\n✗ {out.name}: sha256 không khớp, đã xoá .part. Chạy lại lệnh.")
        part.replace(out)
        print(" khớp")
        return out
    raise AssertionError("unreachable")


def fetch(name: str) -> Path:
    repo, size, digest = FILES[name]
    url = HF.format(repo=repo, revision=REVISIONS.get(repo, "main"), file=name)
    return download_file(url, DEST / name, size, digest)


def quantize_smoke(bf16: Path) -> None:
    from servekit.server import find
    for q in ("Q8_0", "Q4_K_M"):
        out = DEST / bf16.name.replace("BF16", q)
        if out.exists():
            print(f"✓ {out.name} đã có")
            continue
        print(f"⚙ llama-quantize → {out.name}")
        subprocess.run([find("llama-quantize"), str(bf16), str(out), q], check=True, capture_output=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", choices=list(TIERS))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--include-base", action="store_true", help="thêm BF16 đúng model cho KLD tự tính (tier 8gb; smoke đã có BF16)")
    a = ap.parse_args()
    if a.include_base and a.tier not in BASE_MODELS:
        ap.error("--include-base cần --tier 8gb hoặc --tier smoke; tier 16gb dùng base logits GV cấp.")
    if a.list or not a.tier:
        for t, names in TIERS.items():
            print(f"{t:6} " + ", ".join(f"{n} ({FILES[n][1] / 1e9:.2f} GB)" for n in names))
        return
    DEST.mkdir(parents=True, exist_ok=True)
    names = list(TIERS[a.tier])
    if a.include_base and BASE_MODELS[a.tier] not in names:
        names.append(BASE_MODELS[a.tier])
    paths = [fetch(n) for n in names]
    if a.tier == "smoke":
        quantize_smoke(paths[0])
    print(f"Xong. Model ở {DEST}")


if __name__ == "__main__":
    main()
