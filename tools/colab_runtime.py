#!/usr/bin/env python3
"""Build the lab's pinned llama.cpp CUDA runtime on a Linux/Colab GPU machine.

This helper uses system CUDA tools only. It does not import, install or upgrade
PyTorch, torchao or other Python machine-learning packages.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import queue
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time

LLAMA_URL = "https://github.com/ggml-org/llama.cpp.git"
LLAMA_REF = "b12977"
LLAMA_COMMIT = "1579b02545274244eb159d204218d8dfab37baf0"
TARGETS = ("llama-server", "llama-bench", "llama-perplexity", "llama-quantize")
# The lab uses local HTTP and Python's HTTPS downloader. No embedded chat UI,
# Node.js build or native HTTPS/model downloader is needed for these targets.
BUILD_OPTIONS = (
    "-DCMAKE_BUILD_TYPE=Release", "-DGGML_CUDA=ON", "-DGGML_NATIVE=OFF",
    # A depth-1 checkout otherwise reports build 1 in measurement metadata.
    "-DLLAMA_BUILD_NUMBER=12977",
    "-DLLAMA_OPENSSL=OFF", "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF",
    "-DLLAMA_BUILD_APP=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_TESTS=OFF",
    "-DLLAMA_BUILD_TOOLS=ON", "-DLLAMA_BUILD_SERVER=ON", "-DBUILD_TESTING=OFF",
)
LAB_ROOT = Path(__file__).resolve().parents[1]
HEARTBEAT_SECONDS = 30


class RuntimeSetupError(RuntimeError):
    """An actionable preflight, cache or build error."""


def _capture(argv: list[str], cwd: Path | None = None) -> str:
    try:
        result = subprocess.run(argv, cwd=cwd, capture_output=True, text=True,
                                encoding="utf-8", errors="replace", check=True)
    except subprocess.CalledProcessError as error:
        detail = ((error.stdout or "") + (error.stderr or ""))[-2500:].strip()
        raise RuntimeSetupError(f"Command failed: {shlex.join(argv)}\n{detail}") from error
    except OSError as error:
        raise RuntimeSetupError(f"Cannot execute {argv[0]}: {error}") from error
    return (result.stdout + result.stderr).strip()


def _run(argv: list[str]) -> None:
    """Forward native output to the notebook and stop the entire build on cancel."""
    print(f"$ {shlex.join(argv)}", flush=True)
    try:
        process = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding="utf-8", errors="replace", bufsize=1,
                                   start_new_session=os.name != "nt")
    except OSError as error:
        raise RuntimeSetupError(f"Cannot execute {argv[0]}: {error}") from error
    events = queue.Queue()

    def read_output():
        try:
            for line in process.stdout:
                events.put(line)
        finally:
            events.put(None)

    reader = threading.Thread(target=read_output, daemon=True)
    reader.start()
    started = last_output = time.monotonic()
    stream_done = False
    try:
        while not stream_done or process.poll() is None:
            try:
                line = events.get(timeout=1)
                if line is None:
                    stream_done = True
                else:
                    print(line, end="", flush=True)
                    last_output = time.monotonic()
            except queue.Empty:
                pass
            now = time.monotonic()
            if now - last_output >= HEARTBEAT_SECONDS:
                print(f"[build] Still running, elapsed {(now - started) / 60:.1f} min. "
                      "CUDA compilation can be quiet between files.", flush=True)
                last_output = now
        code = process.wait()
        if code:
            raise RuntimeSetupError(f"Command exited with code {code}: {shlex.join(argv)}. See output above.")
    except BaseException:
        if os.name != "nt":
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        elif process.poll() is None:
            process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
        finally:
            if os.name != "nt":
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        raise
    finally:
        if process.stdout is not None:
            process.stdout.close()


def system_resources() -> dict:
    """Read process CPU/quota and available RAM without optional dependencies."""
    cpu = os.cpu_count() or 2
    if hasattr(os, "sched_getaffinity"):
        cpu = min(cpu, len(os.sched_getaffinity(0)))
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            cpu = min(cpu, max(1, (int(quota) + int(period) - 1) // int(period)))
    except (OSError, ValueError):
        pass
    ram = None
    try:
        info = Path("/proc/meminfo").read_text()
        found = re.search(r"^MemAvailable:\s+(\d+)\s+kB", info, re.M)
        if found:
            ram = int(found.group(1)) * 1024
        limit = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        if limit != "max":
            available = max(0, int(limit) - int(Path("/sys/fs/cgroup/memory.current").read_text()))
            ram = min(ram, available) if ram is not None else available
    except (OSError, ValueError):
        pass
    return {"cpu_count": max(1, cpu), "ram_available_gib": ram / 2**30 if ram is not None else None}


def resolve_build_jobs(jobs: int | None, resources: dict) -> tuple[int, str]:
    """Honor an explicit override; apply conservative limits only to auto jobs."""
    source = "argument"
    if jobs is None:
        override = os.environ.get("LLAMA_BUILD_JOBS")
        if override is not None:
            try:
                jobs = int(override)
            except ValueError as error:
                raise RuntimeSetupError("LLAMA_BUILD_JOBS must be an integer from 1 to 64.") from error
            source = "LLAMA_BUILD_JOBS"
    if jobs is not None:
        if type(jobs) is not int or not 1 <= jobs <= 64:
            raise RuntimeSetupError("Build jobs must be an integer from 1 to 64.")
        return jobs, source
    ram = resources["ram_available_gib"]
    memory_jobs = max(1, int(ram // 2)) if ram is not None else 4
    return max(1, min(4, resources["cpu_count"], memory_jobs)), "auto"


def _require_tools() -> dict[str, str]:
    tools = {name: shutil.which(name) for name in ("git", "cmake", "nvcc", "nvidia-smi", "c++")}
    # Some Colab images keep nvcc installed outside PATH.
    nvcc = Path("/usr/local/cuda/bin/nvcc")
    if not tools["nvcc"] and nvcc.is_file():
        tools["nvcc"] = str(nvcc)
    missing = [name for name, path in tools.items() if not path]
    if missing:
        raise RuntimeSetupError(
            "Missing system tools: " + ", ".join(missing) + ". "
            "In Colab choose Runtime > Change runtime type > a GPU, then reconnect. "
            "Use a CUDA-enabled runtime with nvcc and the C++/CMake build tools. "
            "Installing or upgrading torch/torchao does not provide this toolchain."
        )
    return tools


def parse_gpu_info(text: str) -> list[dict]:
    """Parse nvidia-smi CSV without depending on torch or CUDA Python modules."""
    gpus = []
    for row in csv.reader(text.splitlines()):
        if not row or not any(cell.strip() for cell in row):
            continue
        if len(row) != 3:
            raise RuntimeSetupError(f"Unexpected nvidia-smi GPU record: {row!r}")
        name, capability, memory = (cell.strip() for cell in row)
        if not name or not re.fullmatch(r"\d+\.\d+", capability):
            raise RuntimeSetupError("Cannot read the GPU compute capability from nvidia-smi.")
        try:
            memory_mib = int(float(memory))
        except ValueError as error:
            raise RuntimeSetupError("Cannot read GPU memory from nvidia-smi.") from error
        if memory_mib <= 0:
            raise RuntimeSetupError("nvidia-smi reported no usable GPU memory.")
        major, minor = capability.split(".")
        gpus.append({"name": name, "compute_cap": capability, "memory_mib": memory_mib,
                     "cuda_architecture": str(int(major)) + str(int(minor))})
    if not gpus:
        raise RuntimeSetupError("No NVIDIA GPU is available. Select a GPU runtime in Colab and reconnect.")
    return gpus


def build_commands(source: Path, tools: dict[str, str], architectures: list[str], jobs: int) -> list[list[str]]:
    build = source / "build"
    return [
        [tools["cmake"], "-S", str(source), "-B", str(build),
         *BUILD_OPTIONS,
         f"-DCMAKE_CUDA_COMPILER={tools['nvcc']}",
         "-DCMAKE_CUDA_ARCHITECTURES=" + ";".join(architectures)],
        [tools["cmake"], "--build", str(build), "--config", "Release", "--parallel", str(jobs),
         "--target", *TARGETS],
    ]


def _verify_checkout(cache: Path, git: str) -> None:
    actual = _capture([git, "-C", str(cache), "rev-parse", "HEAD"])
    if actual != LLAMA_COMMIT:
        raise RuntimeSetupError(
            f"Runtime checkout is {actual}, expected {LLAMA_REF} ({LLAMA_COMMIT}). "
            "Choose a new --cache-dir. Existing sources will not be overwritten."
        )
    origin = _capture([git, "-C", str(cache), "remote", "get-url", "origin"])
    if origin.rstrip("/").removesuffix(".git") != LLAMA_URL.removesuffix(".git"):
        raise RuntimeSetupError("Existing runtime checkout has a different Git origin. Choose a new --cache-dir.")
    if _capture([git, "-C", str(cache), "status", "--porcelain", "--untracked-files=no"]):
        raise RuntimeSetupError("Runtime checkout contains tracked changes. Choose a clean --cache-dir.")


def _validate_binaries(bin_dir: Path) -> str:
    missing = [target for target in TARGETS if not (bin_dir / target).is_file()
               or not os.access(bin_dir / target, os.X_OK)]
    if missing:
        raise RuntimeSetupError("Missing/non-executable runtime binaries: " + ", ".join(missing))
    devices = _capture([str(bin_dir / "llama-server"), "--list-devices"])
    if not re.search(r"(?m)^\s*CUDA\d+\s*:", devices):
        raise RuntimeSetupError(
            "llama-server did not list a CUDA device. Check the build log and the Colab GPU runtime.\n" + devices[-1500:]
        )
    return _capture([str(bin_dir / "llama-server"), "--version"])


def ensure_runtime(cache_dir: str | Path = "/content/llama.cpp-b12977", jobs: int | None = None,
                   rebuild: bool = False) -> dict:
    """Return runtime metadata, including llama_bin_dir, after a checked CUDA build.

    Sources/build products stay outside the lab repo. A different checkout is
    rejected rather than reset, deleted or silently reused.
    """
    cache = Path(cache_dir).expanduser().resolve()
    if cache == LAB_ROOT or cache.is_relative_to(LAB_ROOT):
        raise RuntimeSetupError("Keep llama.cpp outside the lab repo, for example /content/llama.cpp-b12977.")
    if sys.platform != "linux":
        raise RuntimeSetupError("This runtime builder is for Linux/Colab. Run it in a Colab GPU runtime.")
    resources = system_resources()
    workers, jobs_source = resolve_build_jobs(jobs, resources)
    tools = _require_tools()
    gpus = parse_gpu_info(_capture([
        tools["nvidia-smi"], "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader,nounits",
    ]))
    architectures = sorted({gpu["cuda_architecture"] for gpu in gpus}, key=int)
    compiler = _capture([tools["nvcc"], "--version"])
    cmake_version = _capture([tools["cmake"], "--version"]).splitlines()[0]
    cxx_version = _capture([tools["c++"], "--version"]).splitlines()[0]
    if cache.exists() and not (cache / ".git").exists():
        if not cache.is_dir() or any(cache.iterdir()):
            raise RuntimeSetupError("Cache path is not an empty directory or a llama.cpp checkout. Choose another path.")
    if not (cache / ".git").exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        _run([tools["git"], "clone", "--depth", "1", "--branch", LLAMA_REF, LLAMA_URL, str(cache)])
    _verify_checkout(cache, tools["git"])

    key = {"llama_commit": LLAMA_COMMIT, "cuda_architectures": architectures,
           "nvcc_version": compiler, "cmake_version": cmake_version, "cxx_version": cxx_version,
           "build_options": list(BUILD_OPTIONS)}
    marker = cache / "build" / "lab22-runtime.json"
    saved = None
    if marker.is_file():
        try:
            saved = json.loads(marker.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            pass
    bin_dir = cache / "build" / "bin"
    complete = all((bin_dir / target).is_file() for target in TARGETS)
    reused = bool(not rebuild and complete and saved == key)
    if not reused:
        ram = resources["ram_available_gib"]
        print(f"Build jobs: {workers} ({jobs_source}); available CPU: {resources['cpu_count']}; "
              f"available RAM: {f'{ram:.1f} GiB' if ram is not None else 'unknown'}. "
              "More jobs may exhaust RAM and do not guarantee a faster build.", flush=True)
        for command in build_commands(cache, tools, architectures, workers):
            _run(command)
    version = _validate_binaries(bin_dir)
    marker.parent.mkdir(parents=True, exist_ok=True)
    temporary = marker.with_suffix(".tmp")
    temporary.write_text(json.dumps(key, indent=2), encoding="utf-8")
    temporary.replace(marker)
    return {"llama_bin_dir": str(bin_dir), "llama_ref": LLAMA_REF, "llama_commit": LLAMA_COMMIT,
            "gpu": gpus, "cuda_architectures": architectures, "nvcc_version": compiler,
            "cmake_version": cmake_version, "cxx_version": cxx_version, "version": version, "reused": reused,
            "build_jobs": workers, "build_jobs_source": jobs_source, "build_resources": resources}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path("/content/llama.cpp-b12977"))
    parser.add_argument("--jobs", type=int, help="Build jobs, 1-64. Also accepts LLAMA_BUILD_JOBS; default uses CPU/RAM limits.")
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()
    try:
        result = ensure_runtime(args.cache_dir, args.jobs, args.rebuild)
    except RuntimeSetupError as error:
        print(f"CUDA runtime setup failed: {error}", file=sys.stderr)
        return 1
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
