"""Exercise the complete orchestration without downloading weights or using a GPU."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import zipfile

import pytest

from tools import colab_run as runner

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "reference" / "m4air16-qwen3-0.6b"


@pytest.fixture
def lab(tmp_path):
    repo = tmp_path / "lab"
    repo.mkdir()
    for name in ("servekit", "steps", "data"):
        shutil.copytree(ROOT / name, repo / name, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(ROOT / "verify.py", repo / "verify.py")
    (repo / "results").mkdir()
    (repo / "results" / "quant.json").write_text("existing-team-result", encoding="utf-8")
    return repo


def fake_run(monkeypatch, *, mode="success"):
    commands = []
    monkeypatch.setattr(runner, "prepare_runtime", lambda *a, **k: {
        "llama_bin_dir": "/test/bin", "gpu": [{"name": "TEST FIXTURE, not a measured GPU"}], "version": "test"})

    def command(argv, *, cwd, env, log):
        commands.append(argv)
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("Fixture-based orchestration test, no model was run.\n", encoding="utf-8")
        script = Path(argv[1]).name
        if script == "3_quant.py":
            if mode == "interrupt":
                raise KeyboardInterrupt
            if mode == "corrupt":
                (cwd / "results" / "quant.json").write_text("{incomplete", encoding="utf-8")
                return
            data = json.loads((REFERENCE / "quant.json").read_text(encoding="utf-8"))
            data["gate_thresholds"] = json.loads((cwd / "submission" / "gate.json").read_text(encoding="utf-8"))
            if mode == "gate_failed":
                for row in data["rows"]:
                    row["gate"]["pass"] = False
            (cwd / "results" / "quant.json").write_text(json.dumps(data), encoding="utf-8")
            (cwd / "results" / "quant.svg").write_text("<svg/>", encoding="utf-8")
            # Large/private assets must never enter the handoff.
            (cwd / "results" / "base.kld").write_bytes(b"not a real baseline")
            (cwd / "results" / "model.gguf").write_bytes(b"not a real model")
        elif script == "4_sweep.py":
            shutil.copy2(REFERENCE / "sweep.json", cwd / "results" / "sweep.json")
            (cwd / "results" / "sweep.svg").write_text("<svg/>", encoding="utf-8")

    monkeypatch.setattr(runner, "run_command", command)
    return commands


def test_cuda_pipeline_runs_both_tasks_and_packages_without_touching_group_results(lab, monkeypatch):
    commands = fake_run(monkeypatch)
    state = runner.run_lab({"model_tier": "smoke"}, lab)
    assert state["status"] == "cuda_deliverables_ready"
    assert state["selected_model"] == "Qwen3-0.6B-Q8_0.gguf"
    assert [Path(command[1]).name for command in commands] == ["get_models.py", "3_quant.py", "4_sweep.py"]
    assert (lab / "results" / "quant.json").read_text() == "existing-team-result"
    with zipfile.ZipFile(state["archive"]) as bundle:
        names = set(bundle.namelist())
        assert {"results/quant.json", "results/sweep.json", "submission/gate.json",
                "submission/CUDA_REPORT.md", "submission/COLAB_RUN.json", "BAN_GIAO.md"} <= names
        assert not any(name.endswith((".gguf", ".kld")) for name in names)
        assert not any(name.endswith("REPORT.md") and name != "submission/CUDA_REPORT.md" for name in names)
        recorded = json.loads(bundle.read("submission/COLAB_CONFIG.json"))
        assert recorded["recorded_before_measurement"]
        assert recorded["config"]["gate"] == runner.DEFAULT_CONFIG["gate"]


def test_failed_gate_still_measures_q8_as_explicit_exploration(lab, monkeypatch):
    commands = fake_run(monkeypatch, mode="gate_failed")
    state = runner.run_lab({"model_tier": "smoke"}, lab)
    assert state["status"] == "measured_gate_failed"
    assert state["sweep_exploratory"] is True
    assert any(Path(command[1]).name == "4_sweep.py" for command in commands)
    report = (Path(state["run_dir"]) / "submission" / "CUDA_REPORT.md").read_text(encoding="utf-8")
    assert "Không có bản qua gate" in report


def test_can_disable_exploratory_sweep_when_gate_fails(lab, monkeypatch):
    commands = fake_run(monkeypatch, mode="gate_failed")
    state = runner.run_lab({"model_tier": "smoke", "explore_if_gate_fails": False}, lab)
    assert state["status"] == "no_quant_passed_gate"
    assert not any(Path(command[1]).name == "4_sweep.py" for command in commands)
    assert state["verify_cuda_exit_code"] != 0
    assert Path(state["archive"]).is_file()


@pytest.mark.parametrize("mode, expected", [("interrupt", "interrupted"), ("corrupt", "failed")])
def test_failures_keep_an_honest_status_and_downloadable_diagnostics(lab, monkeypatch, mode, expected):
    fake_run(monkeypatch, mode=mode)
    state = runner.run_lab({"model_tier": "smoke"}, lab)
    assert state["status"] == expected
    with zipfile.ZipFile(state["archive"]) as bundle:
        recorded = json.loads(bundle.read("submission/COLAB_RUN.json"))
        assert recorded["status"] == expected
        assert recorded["error"]
        assert "submission/CUDA_REPORT.md" in bundle.namelist()
    if mode == "corrupt":
        assert state["report_error"]


def test_choice_never_recommends_a_failed_quant():
    assert runner.select_quant([{"model": "fast-but-failed", "tg128_tok_s": 999, "gate": {"pass": False}}]) is None
    rows = [{"model": "pass", "tg128_tok_s": 10, "gate": {"pass": True}},
            {"model": "failed", "tg128_tok_s": 99, "gate": {"pass": False}}]
    assert runner.select_quant(rows)["model"] == "pass"


@pytest.mark.parametrize("config", [
    {"gate": {"max_mean_kld": 0.1}}, {"gate": {**runner.DEFAULT_CONFIG["gate"], "max_mean_kld": float("nan")}},
    {"slots": [1]}, {"slots": [1, []]}, {"repeats": 2}, {"model_tier": "16gb"},
    {"include_team_tasks": "false"}, {"slo": {"ttft_p95_s": 0, "itl_s": 0.1}},
    {"runtime_mode": "untrusted"},
])
def test_bad_config_fails_before_a_runtime_or_run_folder_is_created(lab, monkeypatch, config):
    monkeypatch.setattr(runner, "prepare_runtime", lambda *a: pytest.fail("runtime must not start"))
    with pytest.raises(ValueError):
        runner.run_lab(config, lab)
    assert not (lab / "colab-runs").exists()


def test_source_build_is_only_used_when_requested(monkeypatch):
    calls = []
    monkeypatch.setattr(runner, "ensure_runtime", lambda path: calls.append(path) or {"runtime_kind": "source"})
    assert runner.prepare_runtime("source", "/content/source-cache") == {"runtime_kind": "source"}
    assert calls == ["/content/source-cache"]


def test_prebuilt_runtime_skips_source_builder_and_stops_only_existing_build(tmp_path, monkeypatch):
    from tools import colab_prebuilt, colab_resume
    build = tmp_path / "source" / "build"
    build.mkdir(parents=True)
    (build / "CMakeCache.txt").write_text("fixture")
    stopped = []
    monkeypatch.setattr(colab_resume, "stop_matching_build", lambda path: stopped.append(path))
    monkeypatch.setattr(runner, "ensure_runtime", lambda *a: pytest.fail("must not start source compilation"))
    monkeypatch.setattr(colab_prebuilt, "install_prebuilt", lambda: {"runtime_kind": "prebuilt"})
    assert runner.prepare_runtime("prebuilt", build.parent) == {"runtime_kind": "prebuilt"}
    assert stopped == [build]
    assert (build / "CMakeCache.txt").is_file()


def test_prebuilt_loader_failure_never_silently_starts_a_source_build(tmp_path, monkeypatch):
    from tools import colab_prebuilt
    def incompatible():
        raise RuntimeError("GLIBC fixture")
    monkeypatch.setattr(colab_prebuilt, "install_prebuilt", incompatible)
    monkeypatch.setattr(runner, "ensure_runtime", lambda *a: pytest.fail("no automatic source fallback"))
    with pytest.raises(RuntimeError, match="GLIBC"):
        runner.prepare_runtime("prebuilt", tmp_path)
