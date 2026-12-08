"""CUDA runtime planning/cache checks without a GPU, build or network access."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import colab_runtime as runtime


def test_gpu_csv_supports_t4_l4_and_newer_architecture():
    gpus = runtime.parse_gpu_info("Tesla T4, 7.5, 15360\nNVIDIA L4, 8.9, 23034\nNVIDIA B200, 10.0, 180000\n")
    assert [gpu["cuda_architecture"] for gpu in gpus] == ["75", "89", "100"]
    assert gpus[0]["memory_mib"] == 15360


@pytest.mark.parametrize("text", ["", "Tesla T4, N/A, 15360", "Tesla T4, 7.5, [N/A]", "Tesla T4, 7.5", "Tesla T4, 7.5, 0"])
def test_missing_or_unreadable_gpu_is_actionable(text):
    with pytest.raises(runtime.RuntimeSetupError):
        runtime.parse_gpu_info(text)


def test_build_plan_enables_cuda_and_builds_all_lab_targets(tmp_path):
    tools = {name: "/usr/bin/" + name for name in ("git", "cmake", "nvcc")}
    configure, build = runtime.build_commands(tmp_path, tools, ["75", "89"], 3)
    assert "-DGGML_CUDA=ON" in configure
    assert "-DCMAKE_CUDA_ARCHITECTURES=75;89" in configure
    assert "-DCMAKE_CUDA_COMPILER=/usr/bin/nvcc" in configure
    assert "-DLLAMA_BUILD_NUMBER=12977" in configure
    assert "-DLLAMA_OPENSSL=OFF" in configure
    assert "-DLLAMA_USE_PREBUILT_UI=OFF" in configure
    assert "-DLLAMA_BUILD_UI=OFF" in configure
    assert not any("LLAMA_CURL" in option for option in configure)
    assert build[build.index("--parallel") + 1] == "3"
    assert build[build.index("--target") + 1:] == list(runtime.TARGETS)


def fake_environment(monkeypatch, cache, *, commit=runtime.LLAMA_COMMIT, dirty="", origin=runtime.LLAMA_URL,
                     devices="Available devices:\n  CUDA0: Tesla T4 (15360 MiB)"):
    monkeypatch.setattr(runtime.sys, "platform", "linux")
    monkeypatch.setattr(runtime, "_require_tools", lambda: {name: name for name in ("git", "cmake", "nvcc", "nvidia-smi", "c++")})
    captures = []
    commands = []

    def capture(argv, cwd=None):
        captures.append(argv)
        if argv[0] == "nvidia-smi":
            return "Tesla T4, 7.5, 15360"
        if argv[0] == "nvcc":
            return "Cuda compilation tools, release 12.5"
        if argv[0] == "cmake":
            return "cmake version 3.31.0"
        if argv[0] == "c++":
            return "c++ (Ubuntu) 12.3.0"
        if "rev-parse" in argv:
            return commit
        if "get-url" in argv:
            return origin
        if "status" in argv:
            return dirty
        if "--list-devices" in argv:
            return devices
        if "--version" in argv:
            return "version: 12977 (1579b0254)"
        raise AssertionError(argv)

    def run(argv):
        commands.append(argv)
        if "clone" in argv:
            (cache / ".git").mkdir(parents=True)
        if "--build" in argv:
            for target in runtime.TARGETS:
                path = cache / "build" / "bin" / target
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("fake executable", encoding="utf-8")
                path.chmod(0o755)

    monkeypatch.setattr(runtime, "_capture", capture)
    monkeypatch.setattr(runtime, "_run", run)
    return commands, captures


def test_clean_build_is_pinned_and_matching_cache_is_reused(tmp_path, monkeypatch):
    cache = tmp_path / "runtime"
    commands, _ = fake_environment(monkeypatch, cache)
    first = runtime.ensure_runtime(cache, jobs=99)
    assert first["reused"] is False
    assert commands[0] == ["git", "clone", "--depth", "1", "--branch", runtime.LLAMA_REF, runtime.LLAMA_URL, str(cache)]
    build = next(command for command in commands if "--build" in command)
    assert build[build.index("--parallel") + 1] == "4"
    assert first["llama_bin_dir"] == str(cache / "build" / "bin")
    commands.clear()
    second = runtime.ensure_runtime(cache)
    assert second["reused"] is True
    assert not commands


@pytest.mark.parametrize("change", ["commit", "origin", "dirty"])
def test_incompatible_checkout_is_not_reset_or_built(tmp_path, monkeypatch, change):
    cache = tmp_path / "runtime"
    (cache / ".git").mkdir(parents=True)
    kwargs = {"commit": "0" * 40} if change == "commit" else {"origin": "https://example.com/fork.git"} if change == "origin" else {"dirty": " M CMakeLists.txt"}
    commands, _ = fake_environment(monkeypatch, cache, **kwargs)
    with pytest.raises(runtime.RuntimeSetupError):
        runtime.ensure_runtime(cache)
    assert commands == []


def test_nonempty_directory_is_preserved(tmp_path, monkeypatch):
    cache = tmp_path / "runtime"
    cache.mkdir()
    keep = cache / "important.txt"
    keep.write_text("keep")
    commands, _ = fake_environment(monkeypatch, cache)
    with pytest.raises(runtime.RuntimeSetupError, match="Cache path"):
        runtime.ensure_runtime(cache)
    assert keep.read_text() == "keep"
    assert not commands


def test_cpu_only_binary_is_rejected_and_not_marked_ready(tmp_path, monkeypatch):
    cache = tmp_path / "runtime"
    fake_environment(monkeypatch, cache, devices="Available devices:\n  CPU: x86")
    with pytest.raises(runtime.RuntimeSetupError, match="did not list a CUDA"):
        runtime.ensure_runtime(cache)
    assert not (cache / "build" / "lab22-runtime.json").exists()


def test_gpu_architecture_change_rebuilds_cached_runtime(tmp_path, monkeypatch):
    cache = tmp_path / "runtime"
    commands, _ = fake_environment(monkeypatch, cache)
    runtime.ensure_runtime(cache)
    marker = cache / "build" / "lab22-runtime.json"
    data = json.loads(marker.read_text())
    data["cuda_architectures"] = ["80"]
    marker.write_text(json.dumps(data))
    commands.clear()
    assert runtime.ensure_runtime(cache)["reused"] is False
    assert len(commands) == 2


def test_missing_cuda_toolchain_mentions_colab_and_avoids_torch(monkeypatch):
    monkeypatch.setattr(runtime.shutil, "which", lambda name: None)
    monkeypatch.setattr(runtime.Path, "is_file", lambda self: False)
    with pytest.raises(runtime.RuntimeSetupError, match="Missing system tools") as error:
        runtime._require_tools()
    assert "nvcc" in str(error.value)
    assert "GPU" in str(error.value)
    assert "torch/torchao" in str(error.value)


def test_source_cache_must_stay_outside_lab_repo(monkeypatch):
    with pytest.raises(runtime.RuntimeSetupError, match="outside the lab repo"):
        runtime.ensure_runtime(runtime.LAB_ROOT / "runtime")
