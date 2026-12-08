"""verify.py against the GV reference run: the example report passes, the blank template and a dishonest edit fail."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "reference" / "m4air16-qwen3-0.6b"


def run(tmp: Path, report: str, edit=None) -> tuple[int, str]:
    (tmp / "results").mkdir()
    (tmp / "submission").mkdir()
    shutil.copy(ROOT / "verify.py", tmp)
    for f in REF.glob("*.json"):
        if f.name != "gate.json":
            shutil.copy(f, tmp / "results" / f.name)
    shutil.copy(REF / "gate.json", tmp / "submission" / "gate.json")
    (tmp / "submission" / "REPORT.md").write_text(report, encoding="utf-8")
    if edit:
        edit(tmp)
    p = subprocess.run([sys.executable, str(tmp / "verify.py")], capture_output=True, text=True)
    return p.returncode, p.stdout


def test_example_report_passes(tmp_path):
    code, out = run(tmp_path, (ROOT / "reference" / "REPORT-example.md").read_text(encoding="utf-8"))
    assert code == 0, out


def test_blank_template_fails(tmp_path):
    blank = "# Báo cáo lab\n\n[điền nhóm và số đo]\n\n" + "\n".join(
        "## " + section for section in ("Khuyến nghị", "KV", "Thứ tự prompt", "Quant", "Knee", "Giới hạn"))
    code, out = run(tmp_path, blank)
    assert code == 1 and "đã điền" in out


def test_recommending_a_failed_quant_without_saying_so_fails(tmp_path):
    rep = (ROOT / "reference" / "REPORT-example.md").read_text(encoding="utf-8")
    rep = rep.replace("| Bản quant khuyến nghị | Qwen3-0.6B-Q8_0 |", "| Bản quant khuyến nghị | Qwen3-0.6B-Q4_K_M |")
    code, out = run(tmp_path, rep)
    assert code == 1 and "TRƯỢT gate" in out


def test_thresholds_written_after_measuring_fail(tmp_path):
    def late(tmp):
        p = tmp / "results" / "quant.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        d["gate_thresholds"]["file_edited"] = "2026-12-06T23:59:00"
        p.write_text(json.dumps(d), encoding="utf-8")
    code, out = run(tmp_path, (ROOT / "reference" / "REPORT-example.md").read_text(encoding="utf-8"), late)
    assert code == 1 and "ngưỡng viết trước khi đo" in out


def test_closed_loop_sweep_fails(tmp_path):
    def closed(tmp):
        p = tmp / "results" / "sweep.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        d["load"]["kind"] = "closed-loop, 8 users"
        p.write_text(json.dumps(d), encoding="utf-8")
    code, out = run(tmp_path, (ROOT / "reference" / "REPORT-example.md").read_text(encoding="utf-8"), closed)
    assert code == 1 and "open-loop" in out


def prepare_cuda_results(tmp: Path) -> None:
    """Copy real reference artifacts without the other members' deliverables."""
    (tmp / "results").mkdir()
    (tmp / "submission").mkdir()
    shutil.copy(REF / "gate.json", tmp / "submission" / "gate.json")
    shutil.copy(ROOT / "verify.py", tmp)
    for name in ("quant.json", "sweep.json"):
        shutil.copy(REF / name, tmp / "results" / name)


def run_scope(tmp: Path, *args: str) -> tuple[int, str]:
    proc = subprocess.run([sys.executable, str(tmp / "verify.py"), *args],
                          capture_output=True, text=True)
    return proc.returncode, proc.stdout


def test_cuda_scope_checks_only_cuda_deliverables(tmp_path):
    prepare_cuda_results(tmp_path)
    code, out = run_scope(tmp_path, "--scope", "cuda")
    assert code == 0, out
    assert "Phạm vi CUDA" in out
    assert "chưa xác nhận bài nộp đầy đủ của cả nhóm" in out
    assert "kv.json" not in out and "prompt_order.json" not in out and "REPORT" not in out


def test_default_scope_still_requires_the_full_group_submission(tmp_path):
    prepare_cuda_results(tmp_path)
    code, out = run_scope(tmp_path)
    assert code == 1
    assert all(name in out for name in ("kv.json", "prompt_order.json", "REPORT.md"))


@pytest.mark.parametrize("name", ["quant.json", "sweep.json"])
def test_cuda_scope_fails_when_a_cuda_file_is_missing(tmp_path, name):
    prepare_cuda_results(tmp_path)
    (tmp_path / "results" / name).unlink()
    code, out = run_scope(tmp_path, "--scope", "cuda")
    assert code == 1 and name in out and "chưa có file" in out


def test_cuda_scope_rejects_missing_quality_measurements(tmp_path):
    prepare_cuda_results(tmp_path)
    path = tmp_path / "results" / "quant.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["rows"][0]["kld"]["mean_kld"] = None
    path.write_text(json.dumps(data), encoding="utf-8")
    code, out = run_scope(tmp_path, "--scope", "cuda")
    assert code == 1 and "thiếu:" in out and "cửa 1 + cửa 3" in out


def test_cuda_scope_rejects_missing_gate_thresholds(tmp_path):
    prepare_cuda_results(tmp_path)
    path = tmp_path / "results" / "quant.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["gate_thresholds"] = {}
    path.write_text(json.dumps(data), encoding="utf-8")
    code, out = run_scope(tmp_path, "--scope", "cuda")
    assert code == 1 and "chưa ghi ngưỡng gate" in out


def test_cuda_scope_rejects_an_incomplete_sweep(tmp_path):
    prepare_cuda_results(tmp_path)
    path = tmp_path / "results" / "sweep.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["curves"][0]["points"] = data["curves"][0]["points"][:3]
    path.write_text(json.dumps(data), encoding="utf-8")
    code, out = run_scope(tmp_path, "--scope", "cuda")
    assert code == 1 and "< 4 mức rate" in out


def test_cuda_scope_rejects_corrupt_json(tmp_path):
    prepare_cuda_results(tmp_path)
    (tmp_path / "results" / "quant.json").write_text('{"rows":', encoding="utf-8")
    code, out = run_scope(tmp_path, "--scope", "cuda")
    assert code == 1 and "JSON hỏng" in out


def test_cuda_scope_requires_actual_submitted_gate_file(tmp_path):
    prepare_cuda_results(tmp_path)
    (tmp_path / "submission" / "gate.json").unlink()
    code, out = run_scope(tmp_path, "--scope", "cuda")
    assert code == 1 and "gate khớp file nộp" in out and "submission/gate.json" in out


@pytest.mark.parametrize("key,value", [("max_mean_kld", 0.9), ("min_same_top_pct", 10),
                                       ("max_vi_drop_pts", 100), ("why", "Changed after seeing the result")])
def test_submitted_gate_must_match_frozen_thresholds_and_reason(tmp_path, key, value):
    prepare_cuda_results(tmp_path)
    path = tmp_path / "submission" / "gate.json"
    gate = json.loads(path.read_text(encoding="utf-8"))
    gate[key] = value
    path.write_text(json.dumps(gate), encoding="utf-8")
    code, out = run_scope(tmp_path, "--scope", "cuda")
    assert code == 1 and "khác ngưỡng đã dùng" in out and key in out


@pytest.mark.parametrize("mutation", ["invented", "above_slo", "unstable", "missing_point", "nan", "invalid_rate"])
def test_knee_is_checked_against_valid_measured_points(tmp_path, mutation):
    prepare_cuda_results(tmp_path)
    path = tmp_path / "results" / "sweep.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    curve = data["curves"][0]
    if mutation == "invented":
        curve["knee_rate"] = 12345
    elif mutation == "above_slo":
        curve["points"][0]["ttft_p95_s"] = data["slo"]["ttft_p95_s"] + 10
    elif mutation == "unstable":
        curve["points"][0]["stable"] = False
    elif mutation == "missing_point":
        curve.pop("points")
    elif mutation == "nan":
        curve["points"][0]["ttft_p95_s"] = float("nan")
    else:
        curve["points"][0]["rate"] = "not a number"
    path.write_text(json.dumps(data), encoding="utf-8")
    code, out = run_scope(tmp_path, "--scope", "cuda")
    assert code == 1 and "4 · knee" in out
    assert "Traceback" not in out
