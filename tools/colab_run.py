#!/usr/bin/env python3
"""Run the CUDA team member's lab in an isolated directory and package a handoff.

Only the standard library is required. GPU setup uses llama.cpp, never PyTorch.
The notebook passes reviewed thresholds here before any model measurement.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import signal
import shlex
import shutil
import subprocess
import sys
import traceback
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.colab_runtime import ensure_runtime

PROFILES = {"8gb": "Qwen3-1.7B", "smoke": "Qwen3-0.6B"}
DEFAULT_CONFIG = {
    "model_tier": "8gb", "include_team_tasks": False, "group": "YQueFue",
    "runtime_mode": "prebuilt",
    "explore_if_gate_fails": True,
    "gate": {"max_mean_kld": 0.05, "min_same_top_pct": 90, "max_vi_drop_pts": 5,
             "why": "Giữ phân phối gần bản BF16 và chấp nhận giảm tối đa 5 điểm phần trăm so với Q8 trên task tiếng Việt."},
    "slo": {"ttft_p95_s": 2.0, "itl_s": 0.1}, "slots": [1, 2, 4],
    "repeats": 3, "chunks": 8, "kld_ctx": 512, "requests_per_rate": 20,
    "prompt_turns": 20,
    "prompt_prediction": "Dự đoán A dùng lại được nhiều token ở đầu hơn B vì phần cố định đứng trước giờ thay đổi.",
}


def validate_config(config: dict) -> dict:
    """Reject invalid or incomplete settings before running a native command."""
    c = json.loads(json.dumps(DEFAULT_CONFIG))
    c.update(config)
    if c["model_tier"] not in PROFILES:
        raise ValueError("Notebook hỗ trợ model_tier='8gb' (1.7B) hoặc 'smoke' (0.6B).")
    if c["runtime_mode"] not in {"prebuilt", "source"}:
        raise ValueError("runtime_mode phải là 'prebuilt' hoặc 'source'.")
    if not isinstance(c["include_team_tasks"], bool) or not isinstance(c["explore_if_gate_fails"], bool):
        raise ValueError("include_team_tasks và explore_if_gate_fails phải là true hoặc false.")
    if not isinstance(c.get("group"), str) or not c["group"].strip():
        raise ValueError("Cần tên nhóm trong group.")
    for key, minimum in (("repeats", 3), ("chunks", 1), ("kld_ctx", 32),
                         ("requests_per_rate", 20), ("prompt_turns", 20)):
        if type(c.get(key)) is not int or c[key] < minimum:
            raise ValueError(f"{key} phải là số nguyên ≥ {minimum}.")
    slots = c.get("slots")
    if (not isinstance(slots, list) or any(type(x) is not int or x < 1 for x in slots)
            or len(set(slots)) < 2):
        raise ValueError("slots cần ít nhất hai mức số nguyên dương khác nhau.")
    c["slots"] = sorted(set(slots))
    gate, slo = c.get("gate"), c.get("slo")
    if not isinstance(gate, dict) or not isinstance(slo, dict):
        raise ValueError("gate và slo phải là object.")
    bounds = {"max_mean_kld": (0, math.inf), "min_same_top_pct": (0, 100), "max_vi_drop_pts": (0, 100)}
    for key, (low, high) in bounds.items():
        value = gate.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"Ngưỡng gate không hợp lệ: {key}.")
    if not isinstance(gate.get("why"), str) or not gate["why"].strip():
        raise ValueError("Cần giải thích ngưỡng trong gate.why trước khi đo.")
    for key in ("ttft_p95_s", "itl_s"):
        value = slo.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"SLO không hợp lệ: {key}.")
    if c["include_team_tasks"] and not str(c.get("prompt_prediction", "")).strip():
        raise ValueError("Ghi dự đoán prompt trước khi chạy phần của nhóm.")
    return c


def select_quant(rows: list[dict]) -> dict | None:
    """Select only a passing quant, using measured decode speed then file size."""
    eligible = [r for r in rows if (r.get("gate") or {}).get("pass") is True
                and isinstance(r.get("tg128_tok_s"), (int, float))
                and math.isfinite(r["tg128_tok_s"]) and r["tg128_tok_s"] > 0]
    return max(eligible, key=lambda r: (r["tg128_tok_s"], -r.get("size_gib", math.inf))) if eligible else None


def prepare_runtime(mode: str, source_cache: str | Path) -> dict:
    if mode == "source":
        return ensure_runtime(source_cache)
    build = Path(source_cache) / "build"
    if (build / "CMakeCache.txt").is_file():
        from tools.colab_resume import stop_matching_build
        stop_matching_build(build)
    from tools.colab_prebuilt import install_prebuilt
    return install_prebuilt()


def run_command(argv: list[str], *, cwd: Path, env: dict, log: Path) -> None:
    print("$ " + shlex.join(argv), flush=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as output:
        process = subprocess.Popen(argv, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding="utf-8", errors="replace", bufsize=1,
                                   start_new_session=os.name != "nt")
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                output.write(line)
            code = process.wait()
        except BaseException:
            if os.name != "nt":
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            else:
                process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            finally:
                if os.name != "nt":
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            raise
    if code:
        raise subprocess.CalledProcessError(code, argv)


def create_run(repo: Path, config: dict) -> Path:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder = repo / "colab-runs" / run_id
    folder.mkdir(parents=True, exist_ok=False)
    for name in ("servekit", "steps", "data"):
        shutil.copytree(repo / name, folder / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy2(repo / "verify.py", folder / "verify.py")
    (folder / "results" / "logs").mkdir(parents=True)
    (folder / "submission").mkdir()
    (folder / "submission" / "gate.json").write_text(json.dumps(config["gate"], ensure_ascii=False, indent=2), encoding="utf-8")
    frozen = {"recorded_before_measurement": datetime.now(timezone.utc).isoformat(), "config": config}
    (folder / "submission" / "COLAB_CONFIG.json").write_text(json.dumps(frozen, ensure_ascii=False, indent=2), encoding="utf-8")
    return folder


def source_metadata(repo: Path) -> dict:
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True)
    status = subprocess.run(["git", "-C", str(repo), "status", "--porcelain"], capture_output=True, text=True)
    hashes = {}
    for name in ("system.md", "tools.json", "vi_tasks.jsonl", "kld_text.txt", "questions.jsonl"):
        hashes[name] = hashlib.sha256((repo / "data" / "logix" / name).read_bytes()).hexdigest()
    return {"source_commit": commit.stdout.strip(), "source_worktree_dirty": bool(status.stdout.strip()),
            "python": platform.python_version(), "platform": platform.platform(), "data_sha256": hashes}


def write_report(folder: Path, state: dict) -> None:
    quant_path, sweep_path = folder / "results" / "quant.json", folder / "results" / "sweep.json"
    quant = json.loads(quant_path.read_text(encoding="utf-8")) if quant_path.exists() else {}
    sweep = json.loads(sweep_path.read_text(encoding="utf-8")) if sweep_path.exists() else {}
    lines = ["# Phần CUDA để ghép báo cáo nhóm", "", f"Trạng thái: **{state['status']}**.",
             f"Commit mã nguồn: `{state.get('source_commit', 'unknown')}`.",
             "Máy đo là GPU Colab, không phải GPU laptop. Chỉ áp dụng kết quả tải cho runtime được ghi bên dưới.",
             "", "## Máy và ngưỡng đã ghi trước", "", "```json",
             json.dumps({"runtime": state.get("runtime"), "gate": state["config"]["gate"],
                         "slo": state["config"]["slo"]}, ensure_ascii=False, indent=2), "```",
             "", "## So sánh Q4 và Q8", "",
             "| Model | Decode token/s ± std | Prefill token/s | Mean KLD | Same-top % | Điểm Việt % | Gate |",
             "|---|---:|---:|---:|---:|---:|---|"]
    for row in quant.get("rows", []):
        lines.append(f"| {row['model']} | {row['tg128_tok_s']:.2f} ± {row['tg128_std']:.2f} | "
                     f"{row['pp512_tok_s']:.2f} | {row['kld']['mean_kld']:.6f} | {row['kld']['same_top_pct']:.2f} | "
                     f"{row['vi']['score_pct']:.2f} | {'Qua' if row['gate']['pass'] else 'Trượt'} |")
    lines += ["", "## Đo tải", "", f"Bản được chọn để đo tải: `{state.get('selected_model') or 'chưa có bản qua gate'}`.",
              "", "| Slot | Knee req/s theo TTFT và hàng chờ | ITL p95 tại knee (ms) | Goodput tại knee (req/s) |",
              "|---:|---:|---:|---:|"]
    for curve in sweep.get("curves", []):
        rate = curve.get("knee_rate")
        point = next((p for p in curve.get("points", []) if p["rate"] == rate), {})
        itl = point.get("itl_p95_s")
        lines.append(f"| {curve['np']} | {rate} | {itl * 1000 if itl is not None else 'chưa có'} | {point.get('goodput_rps')} |")
    lines += ["", "## Cần nhóm kết luận thêm", "",
              "Knee trong starter xét TTFT và độ ổn định hàng chờ. Đối chiếu thêm ITL với SLO trước khi chọn số slot.",
              "Dùng các số ở trên để viết khuyến nghị. Nếu không có điểm tải đạt SLO hoặc không có bản qua gate, ghi rõ điều đó.",
              "Đây là phần viết từ dữ liệu thực đo để ghép vào REPORT.md, chưa thay thế báo cáo hoàn chỉnh của nhóm.",
              "Các phép đo KLD có tập dữ liệu nhỏ, điểm tiếng Việt chỉ dựa trên 30 câu và GPU Colab có thể khác giữa các phiên."]
    if state.get("sweep_exploratory"):
        lines += ["", "**Không có bản qua gate.** Phép đo tải dùng Q8 làm mốc thí nghiệm để đủ số đo task 4. "
                  "Không dùng kết quả này làm khuyến nghị triển khai và không sửa ngưỡng sau khi đã xem số."]
    if state.get("sweep_retry"):
        lines += ["", "## Lượt đo tải bổ sung", "",
                  "Phần quant và các đường slot không đo lại được giữ từ lượt gốc. "
                  "Đường slot được bổ sung lấy từ lượt chạy mới có cùng model, dữ liệu và SLO. "
                  "Xem SWEEP_RETRY.json để biết dải tải ghi trước đo. "
                  "sweep.original.json giữ nguyên lượt cũ, sweep.retry.json giữ riêng số đo mới."]
    if state.get("error"):
        lines += ["", "## Lỗi trong lần chạy", "", state["error"]]
    (folder / "submission" / "CUDA_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def package_handoff(folder: Path) -> Path:
    """Whitelist small results only. Model weights and base logits stay in Colab."""
    readme = """# Bàn giao phần CUDA cho nhóm

Giải nén ZIP rồi chép từng file về cùng đường dẫn trong repo nhóm:

- results/quant.json, quant.svg, sweep.json, sweep.svg: người chạy CUDA cung cấp.
- submission/gate.json: ngưỡng đã ghi trước khi đo.
- submission/CUDA_REPORT.md: đoạn viết để người giữ báo cáo ghép vào REPORT.md.
- submission/COLAB_CONFIG.json, COLAB_RUN.json, VERIFY_CUDA.txt: cấu hình, máy đo và kết quả kiểm tra.
- results/logs/: giữ để truy lại lệnh, lỗi và số đo.

Nếu lần chạy thất bại hoặc không có bản qua gate, một số kết quả sẽ thiếu.
Đọc COLAB_RUN.json và CUDA_REPORT.md trước khi dùng số liệu.
Không ghi đè kv.json và prompt_order.json của hai thành viên còn lại.
Nếu bật include_team_tasks, hai kết quả đó trong ZIP là số đo trên Colab.
Nhóm chọn nguồn kết quả và ghi riêng máy đo từng phần, tránh trộn hai nguồn.

Sau khi ghép đủ kết quả và hoàn thiện submission/REPORT.md, chạy python verify.py.
Không đưa models/, *.gguf, *.kld, bộ build llama.cpp hoặc toàn bộ colab-runs/ lên GitHub.
Chỉ cần tải ZIP này về máy. Models và base logits có thể bỏ cùng runtime Colab sau buổi lab.
"""
    (folder / "BAN_GIAO.md").write_text(readme, encoding="utf-8")
    archive = folder.parent / f"lab22-cuda-{folder.name}.zip"
    names = ["quant.json", "quant.svg", "sweep.json", "sweep.svg", "sweep.original.json", "sweep.retry.json",
             "kv.json", "prompt_order.json", "prompt_order.svg"]
    paths = [folder / "BAN_GIAO.md"] + [folder / "results" / name for name in names]
    paths += list((folder / "submission").glob("*"))
    paths += list((folder / "results" / "logs").glob("*.log"))
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as output:
        for path in sorted(set(paths)):
            if path.is_file() and path.suffix.lower() in {".md", ".json", ".svg", ".log", ".txt"}:
                output.write(path, path.relative_to(folder).as_posix())
    return archive


def run_lab(config: dict, repo: str | Path = ROOT, runtime_cache: str | Path = "/content/llama.cpp-b12977") -> dict:
    c = validate_config(config)
    repo = Path(repo).resolve()
    folder = create_run(repo, c)
    state = {"status": "running", "config": c, "run_dir": str(folder), **source_metadata(repo)}
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", N22_MODELS=str(repo / "models"))

    def command(args: list[str], name: str):
        run_command([sys.executable, *args], cwd=folder, env=env, log=folder / "results" / "logs" / f"{name}.log")

    try:
        print("[1/5] Chuẩn bị llama.cpp CUDA, không sử dụng torch/torchao.", flush=True)
        runtime = prepare_runtime(c["runtime_mode"], runtime_cache)
        state["runtime"] = runtime
        env["LLAMA_BIN_DIR"] = runtime["llama_bin_dir"]
        env["PATH"] = runtime["llama_bin_dir"] + os.pathsep + env.get("PATH", "")
        if runtime.get("library_path"):
            env["LD_LIBRARY_PATH"] = runtime["library_path"] + (
                os.pathsep + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
        print("[2/5] Tải Q4, Q8 và BF16 vào runtime Colab. Kiểm SHA256.", flush=True)
        command([str(repo / "tools" / "get_models.py"), "--tier", c["model_tier"], "--include-base"], "download-models")
        stem = PROFILES[c["model_tier"]]
        models = [(repo / "models" / f"{stem}-{quant}.gguf").resolve() for quant in ("Q4_K_M", "Q8_0")]
        base = (repo / "models" / f"{stem}-BF16.gguf").resolve()
        if c["include_team_tasks"]:
            command([str(folder / "steps" / "1_kv.py"), "--model", str(models[0]), "--config", str(folder / "data" / "configs" / f"{stem}.json")], "task1-kv")
            command([str(folder / "steps" / "2_prompt_order.py"), "--model", str(models[0]), "--turns", str(c["prompt_turns"])], "task2-prompt")
        print("[3/5] Task 3: tự tính base logits BF16, so sánh Q4/Q8 và chấm 30 task Việt.", flush=True)
        command([str(folder / "steps" / "3_quant.py"), "--models", *map(str, models), "--base-model", str(base),
                 "--ctx", str(c["kld_ctx"]), "--chunks", str(c["chunks"]), "--repeats", str(c["repeats"])], "task3-quant")
        quant = json.loads((folder / "results" / "quant.json").read_text(encoding="utf-8"))
        selected = select_quant(quant.get("rows", []))
        if selected is None:
            state["status"] = "no_quant_passed_gate"
            print("Không có bản qua gate. Giữ kết quả thật, không tự nới ngưỡng và không chọn bản trượt để triển khai.", flush=True)
            if c["explore_if_gate_fails"]:
                selected = next((r for r in quant.get("rows", []) if r.get("model") == models[1].name), None)
                if selected:
                    state["sweep_exploratory"] = True
                    print("Vẫn đo tải Q8 làm mốc thí nghiệm. Đây không phải bản đủ điều kiện triển khai.", flush=True)
        if selected is not None:
            state["selected_model"] = selected["model"]
            print(f"[4/5] Task 4: đo tải cho {selected['model']}.", flush=True)
            command([str(folder / "steps" / "4_sweep.py"), "--model", str(repo / "models" / selected["model"]),
                     "--np", *map(str, c["slots"]), "--n", str(c["requests_per_rate"]),
                     "--slo-ttft", str(c["slo"]["ttft_p95_s"]), "--slo-itl", str(c["slo"]["itl_s"])], "task4-sweep")
            state["status"] = "measured_gate_failed" if state.get("sweep_exploratory") else "measured"
        print("[5/5] Kiểm tra phần CUDA và đóng gói bàn giao.", flush=True)
        checked = subprocess.run([sys.executable, str(folder / "verify.py"), "--scope", "cuda"], cwd=folder,
                                 env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        (folder / "submission" / "VERIFY_CUDA.txt").write_text(checked.stdout + checked.stderr, encoding="utf-8")
        print(checked.stdout, flush=True)
        state["verify_cuda_exit_code"] = checked.returncode
        if state["status"] == "measured":
            state["status"] = "cuda_deliverables_ready" if checked.returncode == 0 else "needs_review"
        elif state["status"] == "measured_gate_failed" and checked.returncode != 0:
            state["status"] = "needs_review_gate_failed"
    except KeyboardInterrupt:
        state["status"] = "interrupted"
        state["error"] = "Người dùng dừng lần chạy. Kết quả chưa hoàn chỉnh, xem log trước khi dùng."
        print(state["error"], flush=True)
    except Exception as error:
        state["status"] = "failed"
        state["error"] = f"{type(error).__name__}: {error}"
        (folder / "results" / "logs" / "pipeline-error.log").write_text(traceback.format_exc(), encoding="utf-8")
        print("Lần chạy gặp lỗi. ZIP vẫn giữ cấu hình và log để kiểm tra: " + state["error"], flush=True)
    finally:
        state["finished_utc"] = datetime.now(timezone.utc).isoformat()
        try:
            write_report(folder, state)
        except Exception as error:
            state["report_error"] = f"{type(error).__name__}: {error}"
            (folder / "submission" / "CUDA_REPORT.md").write_text(
                "# Phần CUDA chưa hoàn chỉnh\n\nTrạng thái: " + state["status"] +
                "\n\nKhông đọc được toàn bộ kết quả để lập bảng. Xem COLAB_RUN.json và results/logs/ trước khi ghép báo cáo.\n",
                encoding="utf-8")
        (folder / "submission" / "COLAB_RUN.json").write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        archive = package_handoff(folder)
        state["archive"] = str(archive)
        print(f"Trạng thái: {state['status']}\nZIP bàn giao: {archive}", flush=True)
    return state


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--runtime-cache", type=Path, default=Path("/content/llama.cpp-b12977"))
    args = parser.parse_args()
    state = run_lab(json.loads(args.config.read_text(encoding="utf-8")), args.repo, args.runtime_cache)
    return 0 if state["status"] == "cuda_deliverables_ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
