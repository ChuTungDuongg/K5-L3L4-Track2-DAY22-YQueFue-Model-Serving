"""Retry curve provenance/guards with no native command or model inference."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import colab_retry_sweep as retry


def sweep(slots=(1, 2, 4)):
    return {"created": "original-time", "model": "Qwen3-1.7B-Q4_K_M.gguf", "slo": {"ttft_p95_s": 2, "itl_s": .1},
            "engine": "llama.cpp b12977", "machine": {"gpu": "Tesla T4"},
            "load": {"kind": "open-loop poisson", "burstiness": 1, "n_per_rate": 20, "n_predict": 32,
                     "ignore_eos": True, "prefix": "shared", "seed": 22}, "rates": [.4, .8, 1.2, 1.6],
            "curves": [{"np": slot, "ctx": slot * 4096, "points": [{"rate": rate, "ttft_p95_s": .1} for rate in (.4, .8, 1.2, 1.6)],
                        "knee_rate": 1.6} for slot in slots]}


def test_merge_keeps_original_points_and_marks_each_source():
    old, new = sweep(), sweep((2,))
    new["created"] = "retry-time"
    new["curves"][0]["points"][0]["ttft_p95_s"] = .25
    saved = copy.deepcopy(old)
    merged = retry.merge_sweeps(old, new, [2], "old-run", "retry-run")
    assert old == saved
    assert merged["curves"][0]["points"] == old["curves"][0]["points"]
    assert merged["curves"][1]["points"] == new["curves"][0]["points"]
    assert merged["curves"][2]["points"] == old["curves"][2]["points"]
    assert [curve["provenance"]["measurement"] for curve in merged["curves"]] == ["original", "retry", "original"]
    assert merged["created"] == "retry-time"


@pytest.mark.parametrize("field", ["model", "slo", "load", "machine", "engine"])
def test_merge_rejects_changed_conditions(field):
    old, new = sweep(), sweep((2,))
    new[field] = "different"
    with pytest.raises(ValueError, match=field):
        retry.merge_sweeps(old, new, [2], "old", "retry")


def test_merge_rejects_different_context_and_short_retry():
    old, new = sweep(), sweep((2,))
    new["curves"][0]["ctx"] = 100
    with pytest.raises(ValueError, match="context"):
        retry.merge_sweeps(old, new, [2], "old", "retry")
    new = sweep((2,))
    new["curves"][0]["points"] = new["curves"][0]["points"][:1]
    with pytest.raises(ValueError, match="four"):
        retry.merge_sweeps(old, new, [2], "old", "retry")


def fixture_run(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    for name in ("servekit", "steps", "data", "models"):
        (repo / name).mkdir(parents=True)
    (repo / "verify.py").write_text("# fake verifier")
    (repo / "models" / "Qwen3-1.7B-Q4_K_M.gguf").write_bytes(b"existing-model")
    old = repo / "colab-runs" / "original"
    (old / "results" / "logs").mkdir(parents=True)
    (old / "submission").mkdir()
    config = copy.deepcopy(retry.runner.DEFAULT_CONFIG)
    state = {"status": "needs_review", "config": config, "runtime": {"llama_bin_dir": "/existing/runtime"},
             "data_sha256": {"questions": "same"}, "source_commit": "original-commit", "selected_model": "Qwen3-1.7B-Q4_K_M.gguf"}
    files = {
        old / "submission" / "COLAB_RUN.json": state,
        old / "submission" / "COLAB_CONFIG.json": {"config": config, "recorded_before_measurement": "old-time"},
        old / "submission" / "gate.json": config["gate"],
        old / "results" / "sweep.json": sweep(),
        old / "results" / "quant.json": {"rows": [{"model": "Qwen3-1.7B-Q4_K_M.gguf"}]},
    }
    for path, value in files.items():
        path.write_text(json.dumps(value), encoding="utf-8")
    (old / "results" / "quant.svg").write_text("<svg/>")
    monkeypatch.setattr(retry.runner, "source_metadata", lambda _: {"data_sha256": {"questions": "same"}, "source_commit": "retry-commit", "source_worktree_dirty": False})
    monkeypatch.setattr(retry, "existing_environment", lambda _: {})
    return repo, old


def test_retry_only_runs_sweep_preserves_old_run_and_packages_provenance(tmp_path, monkeypatch):
    repo, old = fixture_run(tmp_path, monkeypatch)
    before = {path.relative_to(old).as_posix(): path.read_bytes() for path in old.rglob("*") if path.is_file()}
    commands = []

    def fake_measure(argv, cwd, env, log):
        commands.append(argv)
        assert (cwd / "submission" / "SWEEP_RETRY.json").exists()
        assert "--min-rate-points" in argv
        new = sweep((2,))
        new["created"] = "retry-time"
        (cwd / "results" / "sweep.json").write_text(json.dumps(new), encoding="utf-8")

    monkeypatch.setattr(retry.runner, "run_command", fake_measure)
    monkeypatch.setattr(retry, "plot_sweep", lambda *args: None)
    monkeypatch.setattr(retry.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0, stdout="PASS", stderr=""))
    monkeypatch.setattr(retry.runner, "write_report", lambda folder, state: (folder / "submission" / "CUDA_REPORT.md").write_text("# report", encoding="utf-8"))
    result = retry.retry_sweep(old, repo=repo)
    assert result["status"] == "cuda_deliverables_ready"
    assert len(commands) == 1 and "4_sweep.py" in commands[0][1]
    assert before == {path.relative_to(old).as_posix(): path.read_bytes() for path in old.rglob("*") if path.is_file()}
    folder = Path(result["run_dir"])
    assert folder.name.endswith("-retry")
    assert (folder / "results" / "sweep.original.json").read_bytes() == before["results/sweep.json"]
    assert (folder / "submission" / "gate.json").read_bytes() == before["submission/gate.json"]
    assert (folder / "submission" / "COLAB_CONFIG.json").read_bytes() == before["submission/COLAB_CONFIG.json"]
    assert (folder / "results" / "sweep.retry.json").exists()
    with zipfile.ZipFile(result["archive"]) as archive:
        assert "submission/SWEEP_RETRY.json" in archive.namelist()


def test_retry_rejects_external_run_and_changed_data_before_measurement(tmp_path, monkeypatch):
    repo, old = fixture_run(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="colab-runs"):
        retry.retry_sweep(tmp_path / "other", repo=repo)
    monkeypatch.setattr(retry.runner, "source_metadata", lambda _: {"data_sha256": {"questions": "changed"}})
    with pytest.raises(ValueError, match="SHA256"):
        retry.retry_sweep(old, repo=repo)
    assert len(list((repo / "colab-runs").iterdir())) == 1
