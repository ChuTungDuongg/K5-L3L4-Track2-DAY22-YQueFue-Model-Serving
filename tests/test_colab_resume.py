"""Scoped recovery selection and PID-reuse guards, with no real process signals."""
from pathlib import Path
import signal
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import colab_resume as resume  # noqa: E402


def process(pid, ppid=1, argv=("python",), cwd=None, uid=1000, started="1234", state="S"):
    return resume.Process(pid, ppid, started, state, uid, argv, cwd)


def test_selects_exact_build_and_descendants_but_not_unrelated_jobs(tmp_path):
    build = (tmp_path / "llama.cpp" / "build").resolve()
    other = (tmp_path / "llama.cpp-other" / "build").resolve()
    procs = {
        10: process(10, argv=("/usr/bin/cmake", "--build", str(build), "--parallel", "2")),
        11: process(11, 10, ("gmake", "-j2"), build),
        12: process(12, 11, ("nvcc", "file.cu"), build / "ggml"),
        20: process(20, argv=("cmake", "--build", str(other))),
        21: process(21, 20, ("ninja",), other),
        30: process(30, argv=("python", "notebook-kernel")),
        40: process(40, argv=("cmake", "--build", str(build)), uid=2000),
    }
    assert [p.pid for p in resume.matching_processes(procs, build, 1000, 30)] == [10, 11, 12]


def test_orphan_native_builder_in_exact_directory_can_be_recovered(tmp_path):
    build = (tmp_path / "build").resolve()
    procs = {10: process(10, argv=("ninja",), cwd=build),
             11: process(11, 10, ("c++",), build),
             12: process(12, argv=("make",), cwd=tmp_path / "build-other")}
    assert [p.pid for p in resume.matching_processes(procs, build, 1000, 99)] == [10, 11]


def test_does_not_stop_self_ancestors_or_zombies(tmp_path):
    build = (tmp_path / "build").resolve()
    procs = {10: process(10, argv=("cmake", "--build", str(build))),
             11: process(11, 10, ("python",)),
             12: process(12, argv=("ninja",), cwd=build, state="Z")}
    assert resume.matching_processes(procs, build, 1000, 11) == []


def test_start_time_guard_prevents_signalling_reused_pid(monkeypatch):
    old = process(77)
    monkeypatch.setattr(resume, "read_process", lambda _: process(77, started="5678"))
    monkeypatch.setattr(resume.os, "kill", lambda *_: pytest.fail("reused PID must not be signalled"))
    assert resume.signal_same_process(old, signal.SIGTERM) is False


def test_live_matching_identity_only_signals_recorded_pid(monkeypatch):
    current = process(77)
    calls = []
    monkeypatch.setattr(resume, "read_process", lambda _: current)
    monkeypatch.setattr(resume.os, "kill", lambda *args: calls.append(args))
    assert resume.signal_same_process(current, signal.SIGTERM)
    assert calls == [(77, signal.SIGTERM)]


def test_build_cache_must_point_to_exact_parent_checkout(tmp_path):
    build = tmp_path / "build"
    build.mkdir()
    (build / "CMakeCache.txt").write_text(f"CMAKE_HOME_DIRECTORY:INTERNAL={tmp_path}\n")
    assert resume.validate_build_directory(build) == build.resolve()
    (build / "CMakeCache.txt").write_text("CMAKE_HOME_DIRECTORY:INTERNAL=/somewhere/else\n")
    with pytest.raises(RuntimeError, match="differs"):
        resume.validate_build_directory(build)


@pytest.mark.parametrize("jobs", ["0", "65"])
def test_invalid_jobs_rejected_before_stopping(monkeypatch, jobs):
    monkeypatch.setattr(resume.sys, "platform", "linux")
    monkeypatch.setattr(resume.sys, "argv", ["colab_resume.py", "--stop-build", "--jobs", jobs])
    monkeypatch.setattr(resume, "stop_matching_build", lambda *_: pytest.fail("must not stop processes"))
    with pytest.raises(SystemExit) as error:
        resume.main()
    assert error.value.code == 2
