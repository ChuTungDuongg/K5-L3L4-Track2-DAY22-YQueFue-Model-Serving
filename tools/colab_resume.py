#!/usr/bin/env python3
"""Resume an interrupted Colab build without deleting compiled objects.

Without --stop-build this command only lists matching build processes.
Use --stop-build --jobs 4 explicitly to stop this build and resume it.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import importlib.util
import os
from pathlib import Path
import signal
import sys
import time


@dataclass(frozen=True)
class Process:
    pid: int
    ppid: int
    started: str
    state: str
    uid: int
    argv: tuple[str, ...]
    cwd: Path | None


def read_process(pid: int, proc_root: Path = Path("/proc")) -> Process | None:
    try:
        entry = proc_root / str(pid)
        # comm can contain spaces/parentheses; fields after the final ')' begin
        # with state (field 3), ppid (4), and starttime at index 19 (field 22).
        fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
        argv = tuple(p.decode(errors="replace") for p in (entry / "cmdline").read_bytes().split(b"\0") if p)
        try:
            cwd = (entry / "cwd").resolve(strict=True)
        except OSError:
            cwd = None
        return Process(pid, int(fields[1]), fields[19], fields[0], entry.stat().st_uid, argv, cwd)
    except (OSError, ValueError, IndexError):
        return None


def snapshot() -> dict[int, Process]:
    found = {}
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            process = read_process(int(entry.name))
            if process is not None:
                found[process.pid] = process
    return found


def protected_pids(processes: dict[int, Process], own_pid: int) -> set[int]:
    protected = {0, 1, own_pid}
    current = own_pid
    while current in processes:
        parent = processes[current].ppid
        if parent in protected:
            break
        protected.add(parent)
        current = parent
    return protected


def matching_processes(processes: dict[int, Process], build: Path, uid: int, own_pid: int) -> list[Process]:
    """Anchor by exact cmake --build path or native builder cwd, then descendants."""
    build = build.resolve()
    protected = protected_pids(processes, own_pid)
    selected = set()
    for process in processes.values():
        if process.pid in protected or process.uid != uid or not process.argv or process.state == "Z":
            continue
        executable = Path(process.argv[0]).name
        command = process.argv[1:]
        exact_cmake = False
        if executable == "cmake" and len(command) >= 2 and command[0] == "--build":
            candidate = Path(command[1])
            if not candidate.is_absolute() and process.cwd is not None:
                candidate = process.cwd / candidate
            exact_cmake = candidate.is_absolute() and candidate.resolve() == build
        native_here = (executable in {"make", "gmake", "ninja"} and process.cwd is not None
                       and process.cwd.is_relative_to(build))
        if exact_cmake or native_here:
            selected.add(process.pid)
    changed = True
    while changed:
        changed = False
        for process in processes.values():
            if (process.ppid in selected and process.pid not in selected and process.pid not in protected
                    and process.uid == uid and process.state != "Z"):
                selected.add(process.pid)
                changed = True
    return [processes[pid] for pid in sorted(selected)]


def signal_same_process(process: Process, sig: int) -> bool:
    """Never signal a PID that has been reused since the scoped snapshot."""
    current = read_process(process.pid)
    if current is None or current.started != process.started or current.uid != process.uid or current.state == "Z":
        return False
    try:
        os.kill(process.pid, sig)
        return True
    except ProcessLookupError:
        return False


def validate_build_directory(build: Path) -> Path:
    build = build.resolve()
    cache = build / "CMakeCache.txt"
    if build.name != "build" or not cache.is_file():
        raise RuntimeError("Expected an existing llama.cpp build/CMakeCache.txt. No process was stopped.")
    lines = cache.read_text(errors="replace").splitlines()
    source = next((line.split("=", 1)[1] for line in lines if line.startswith("CMAKE_HOME_DIRECTORY:INTERNAL=")), None)
    if source is None or Path(source).resolve() != build.parent:
        raise RuntimeError("Build cache source differs from the parent checkout. No process was stopped.")
    return build


def stop_matching_build(build: Path, timeout: float = 5) -> list[int]:
    if sys.platform != "linux":
        raise RuntimeError("This recovery helper runs only in Linux/Colab.")
    build = validate_build_directory(build)
    matched = matching_processes(snapshot(), build, os.geteuid(), os.getpid())
    print(f"Stopping only {len(matched)} processes in build {build}: {[p.pid for p in matched]}", flush=True)
    for process in matched:
        signal_same_process(process, signal.SIGTERM)
    deadline = time.monotonic() + timeout
    remaining = matched
    while remaining and time.monotonic() < deadline:
        remaining = [p for p in remaining if (current := read_process(p.pid)) is not None
                     and current.started == p.started and current.state != "Z"]
        if remaining:
            time.sleep(0.1)
    for process in remaining:
        signal_same_process(process, signal.SIGKILL)
    deadline = time.monotonic() + 2
    while remaining and time.monotonic() < deadline:
        remaining = [p for p in remaining if (current := read_process(p.pid)) is not None
                     and current.started == p.started and current.state != "Z"]
        if remaining:
            time.sleep(0.1)
    if remaining:
        raise RuntimeError(f"Build processes are still exiting: {[p.pid for p in remaining]}. Retry recovery before starting a new build.")
    return [p.pid for p in matched]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path("/content/llama.cpp-b12977"))
    parser.add_argument("--stop-build", action="store_true", help="Explicitly stop only the matching build tree, then resume")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--repo", type=Path, help="Fallback lab repo if colab_runtime.py is not beside this helper")
    args = parser.parse_args()
    if sys.platform != "linux" or not 1 <= args.jobs <= 64:
        parser.error("Run in Linux/Colab with --jobs between 1 and 64.")
    build = validate_build_directory(args.cache_dir / "build")
    if not args.stop_build:
        matched = matching_processes(snapshot(), build, os.geteuid(), os.getpid())
        print(f"Matching build PIDs: {[p.pid for p in matched]}. Add --stop-build to stop and resume.")
        return 0
    stop_matching_build(build)
    # A hotfix can live outside the cloned repo. Load its matching sibling
    # directly so an already imported tools package cannot select the old code.
    runtime_file = Path(__file__).with_name("colab_runtime.py")
    if not runtime_file.is_file() and args.repo is not None:
        runtime_file = args.repo / "tools" / "colab_runtime.py"
    if not runtime_file.is_file():
        raise RuntimeError("Place patched colab_runtime.py beside this helper, or pass --repo.")
    spec = importlib.util.spec_from_file_location("lab22_resume_runtime", runtime_file)
    runtime = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime)
    runtime.ensure_runtime(args.cache_dir, jobs=args.jobs)
    print("Runtime ready. Rerun the lab cell; cached objects and model files were kept.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
