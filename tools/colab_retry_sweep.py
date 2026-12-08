#!/usr/bin/env python3
"""Remeasure an incomplete slot curve without downloading or rebuilding anything.

The original run stays unchanged. Old quant results and unaffected sweep curves
are retained with explicit provenance; only newly measured curves replace their
matching slot count after the workload, runtime and machine checks pass.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools import colab_run as runner
from tools.colab_runtime import LLAMA_COMMIT, TARGETS, parse_gpu_info
from servekit import svgplot

DEFAULT_RATES = (0.409, 0.818, 1.227, 1.636, 2.454, 3.272, 4.09)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def merge_sweeps(original: dict, retry: dict, slots: list[int], original_run: str, retry_run: str) -> dict:
    """Merge measured curves only when conditions match, never extrapolate points."""
    for field in ("model", "slo", "machine", "engine"):
        if original.get(field) != retry.get(field):
            raise ValueError(f"Cannot merge sweeps: {field} differs from the original run.")
    if not isinstance(original.get("load"), dict) or not isinstance(retry.get("load"), dict):
        raise ValueError("Cannot merge sweeps: load metadata is missing or invalid.")
    for field in ("kind", "burstiness", "n_per_rate", "n_predict", "ignore_eos", "prefix", "seed"):
        if original.get("load", {}).get(field) != retry.get("load", {}).get(field):
            raise ValueError(f"Cannot merge sweeps: load.{field} differs from the original run.")
    previous = {curve["np"]: curve for curve in original.get("curves", [])}
    fresh = {curve["np"]: curve for curve in retry.get("curves", [])}
    if set(fresh) != set(slots):
        raise ValueError("Retry result does not contain exactly the requested slot counts.")
    for slot in slots:
        if slot not in previous or previous[slot].get("ctx") != fresh[slot].get("ctx"):
            raise ValueError("Cannot merge a new or different-context slot curve.")
        if len(fresh[slot].get("points", [])) < 4:
            raise ValueError("Retry still contains fewer than four measured rates.")
    merged = json.loads(json.dumps(original))
    merged["created"] = retry["created"]
    merged["curves"] = []
    for slot in sorted(previous):
        curve = json.loads(json.dumps(fresh[slot] if slot in fresh else previous[slot]))
        curve["provenance"] = {"run": retry_run if slot in fresh else original_run,
                               "measurement": "retry" if slot in fresh else "original"}
        merged["curves"].append(curve)
    merged["rates"] = sorted(set(original.get("rates", [])) | set(retry.get("rates", [])))
    merged["mixed_run"] = {"original_run": original_run, "retry_run": retry_run,
                           "replaced_slots": slots, "note": "Only measured retry curves replaced matching original curves."}
    return merged


def plot_sweep(folder: Path, sweep: dict) -> None:
    marks = []
    for curve in sweep["curves"]:
        rate = curve.get("knee_rate")
        point = next((p for p in curve["points"] if p["rate"] == rate), None)
        if point and point.get("ttft_p95_s") is not None:
            marks.append((rate, point["ttft_p95_s"], f"knee np{curve['np']}"))
    slo = sweep["slo"]["ttft_p95_s"]
    svgplot.lines(folder / "results" / "sweep.svg",
                  [{"name": f"-np {curve['np']}", "pts": [(p["rate"], p.get("ttft_p95_s")) for p in curve["points"]]}
                   for curve in sweep["curves"]],
                  title="p95 TTFT theo tốc độ đến (đã ghi rõ đường đo lại)", xlabel="request/giây", ylabel="p95 TTFT (s)",
                  hline=(slo, f"SLO {slo:g} s"), marks=marks, ymax=slo * 2.5)


def existing_environment(runtime: dict) -> dict:
    bin_dir = Path(runtime.get("llama_bin_dir", "")).resolve()
    if any(not (bin_dir / target).is_file() for target in TARGETS):
        raise ValueError("Runtime cũ không còn đủ binary. Không tải hoặc build tự động khi đo lại.")
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", LLAMA_BIN_DIR=str(bin_dir))
    env["PATH"] = str(bin_dir) + os.pathsep + env.get("PATH", "")
    if runtime.get("library_path"):
        env["LD_LIBRARY_PATH"] = runtime["library_path"] + (os.pathsep + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    output = subprocess.run([str(bin_dir / "llama-server"), "--version"], env=env,
                            capture_output=True, text=True, check=True)
    version = output.stdout + output.stderr
    if "12977" not in version or LLAMA_COMMIT[:7] not in version:
        raise ValueError("Runtime hiện tại không đúng phiên bản đã ghim của phép đo cũ.")
    devices = subprocess.run([str(bin_dir / "llama-server"), "--list-devices"], env=env,
                             capture_output=True, text=True, check=True)
    if "CUDA0:" not in devices.stdout + devices.stderr:
        raise ValueError("Runtime hiện tại không nhận GPU CUDA.")
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader,nounits"],
                         env=env, capture_output=True, text=True, check=True)
    if parse_gpu_info(gpu.stdout) != runtime.get("gpu"):
        raise ValueError("GPU hiện tại khác máy trong lần đo cũ. Không ghép hai nguồn máy.")
    return env


def retry_sweep(run_dir: str | Path, slots=(2,), rates=DEFAULT_RATES, repo: str | Path = ROOT) -> dict:
    repo, original_dir = Path(repo).resolve(), Path(run_dir).resolve()
    if not original_dir.is_relative_to(repo / "colab-runs") or original_dir == repo / "colab-runs":
        raise ValueError("run_dir phải là một lần chạy nằm trong colab-runs/ của repo này.")
    slots, rates = list(slots), list(rates)
    if not slots or any(type(x) is not int or x < 1 for x in slots) or len(slots) != len(set(slots)):
        raise ValueError("Cần các mức slot nguyên dương khác nhau.")
    if len(set(rates)) < 4 or any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in rates):
        raise ValueError("Cần ít nhất bốn mức rate hữu hạn và lớn hơn 0.")
    rates = sorted(set(rates))
    original_state = read_json(original_dir / "submission" / "COLAB_RUN.json")
    original = read_json(original_dir / "results" / "sweep.json")
    quant = read_json(original_dir / "results" / "quant.json")
    original_slots = {curve["np"] for curve in original["curves"]}
    if not set(slots).issubset(original_slots):
        raise ValueError("Chỉ đo lại slot đã tồn tại trong kết quả cũ.")
    metadata = runner.source_metadata(repo)
    if not original_state.get("data_sha256") or metadata["data_sha256"] != original_state["data_sha256"]:
        raise ValueError("Dữ liệu/prompt hiện tại không khớp SHA256 của lần đo cũ.")
    model_name = original["model"]
    if Path(model_name).name != model_name or not any(row.get("model") == model_name for row in quant.get("rows", [])):
        raise ValueError("Model sweep không khớp kết quả quant đã đo.")
    model = repo / "models" / model_name
    if not model.is_file():
        raise ValueError("Model cũ không còn trong models/. Không tải model khi đo lại.")
    env = existing_environment(original_state["runtime"])
    env["N22_MODELS"] = str(repo / "models")
    folder = runner.create_run(repo, original_state["config"])
    renamed = folder.with_name(folder.name + "-retry")
    folder.rename(renamed)
    folder = renamed
    for name in ("quant.json", "quant.svg", "kv.json", "prompt_order.json", "prompt_order.svg"):
        source = original_dir / "results" / name
        if source.is_file():
            shutil.copy2(source, folder / "results" / name)
    for source in (original_dir / "results" / "logs").glob("*.log"):
        shutil.copy2(source, folder / "results" / "logs" / ("original-" + source.name))
    for name in ("gate.json", "COLAB_CONFIG.json"):
        shutil.copy2(original_dir / "submission" / name, folder / "submission" / name)
    shutil.copy2(original_dir / "results" / "sweep.json", folder / "results" / "sweep.original.json")
    shutil.copy2(original_dir / "submission" / "COLAB_RUN.json", folder / "submission" / "COLAB_RUN.original.json")
    state = {**original_state, "status": "retry_running", "run_dir": str(folder), "sweep_retry": True,
             "source_original_run": str(original_dir), "retry_source_commit": metadata["source_commit"],
             "retry_source_worktree_dirty": metadata["source_worktree_dirty"]}
    state.pop("archive", None)
    state.pop("error", None)
    load, slo = original["load"], original["slo"]
    frozen = {"recorded_before_measurement": datetime.now(timezone.utc).isoformat(),
              "reason": "Đường np2 cũ chỉ có một mức tải và độ trễ cao. Đo lại từ dải tải thấp hơn, giữ dữ liệu cũ.",
              "original_run": str(original_dir), "slots": slots, "rates": rates,
              "model": model_name, "slo": slo, "load": load, "min_rate_points": 4,
              "source_commit": metadata["source_commit"]}
    (folder / "submission" / "SWEEP_RETRY.json").write_text(json.dumps(frozen, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        argv = [sys.executable, str(folder / "steps" / "4_sweep.py"), "--model", str(model),
                "--np", *map(str, slots), "--rates", *map(str, rates), "--min-rate-points", "4",
                "--n", str(load["n_per_rate"]), "--n-predict", str(load["n_predict"]),
                "--prefix", load["prefix"], "--seed", str(load["seed"]), "--burstiness", str(load["burstiness"]),
                "--slo-ttft", str(slo["ttft_p95_s"]), "--slo-itl", str(slo["itl_s"])]
        runner.run_command(argv, cwd=folder, env=env, log=folder / "results" / "logs" / "task4-retry.log")
        retry_path = folder / "results" / "sweep.json"
        retry = read_json(retry_path)
        shutil.copy2(retry_path, folder / "results" / "sweep.retry.json")
        merged = merge_sweeps(original, retry, slots, str(original_dir), str(folder))
        retry_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
        plot_sweep(folder, merged)
        checked = subprocess.run([sys.executable, str(folder / "verify.py"), "--scope", "cuda"], cwd=folder, env=env,
                                 capture_output=True, text=True, encoding="utf-8", errors="replace")
        (folder / "submission" / "VERIFY_CUDA.txt").write_text(checked.stdout + checked.stderr, encoding="utf-8")
        print(checked.stdout, flush=True)
        state["verify_cuda_exit_code"] = checked.returncode
        state["status"] = "cuda_deliverables_ready" if checked.returncode == 0 else "needs_review"
        if state.get("sweep_exploratory"):
            state["status"] = "measured_gate_failed" if checked.returncode == 0 else "needs_review_gate_failed"
    except KeyboardInterrupt:
        state["status"] = "retry_interrupted"
        state["error"] = "Người dùng dừng đo lại. Chưa đủ kết quả để thay đường cũ."
    except Exception as error:
        state["status"] = "retry_failed"
        state["error"] = f"{type(error).__name__}: {error}"
        (folder / "results" / "logs" / "retry-error.log").write_text(traceback.format_exc(), encoding="utf-8")
    finally:
        state["finished_utc"] = datetime.now(timezone.utc).isoformat()
        try:
            runner.write_report(folder, state)
        except Exception as error:
            state["report_error"] = f"{type(error).__name__}: {error}"
            (folder / "submission" / "CUDA_REPORT.md").write_text(
                "# Lần đo lại chưa hoàn chỉnh\n\nĐọc COLAB_RUN.json và results/logs/retry-error.log trước khi dùng số.\n",
                encoding="utf-8")
        with (folder / "submission" / "CUDA_REPORT.md").open("a", encoding="utf-8") as output:
            output.write("\n## Đường tải được đo lại\n\nGiữ nguyên dữ liệu gốc trong sweep.original.json. "
                         "sweep.retry.json chứa dữ liệu mới. Chỉ ghép các đường khi model, SLO, workload, engine, "
                         "máy đo và context khớp. Xem SWEEP_RETRY.json và provenance từng đường.\n")
        (folder / "submission" / "COLAB_RUN.json").write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        archive = runner.package_handoff(folder)
        state["archive"] = str(archive)
        print(f"Trạng thái: {state['status']}\nZIP bàn giao: {archive}", flush=True)
    return state


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--np", nargs="+", type=int, default=[2])
    parser.add_argument("--rates", nargs="+", type=float, default=list(DEFAULT_RATES))
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()
    state = retry_sweep(args.run_dir, args.np, args.rates, args.repo)
    if args.json_output:
        args.json_output.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if state["status"] == "cuda_deliverables_ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
