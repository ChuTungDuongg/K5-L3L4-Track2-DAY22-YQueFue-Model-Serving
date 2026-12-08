#!/usr/bin/env python3
"""Install verified official CUDA binaries in Colab without compiling llama.cpp.

The source-build cache is left untouched. No PyTorch, torchao, pip or driver
changes are required. A native loader/driver mismatch is reported, never hidden
by starting another long source build.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.colab_runtime import LLAMA_COMMIT, LLAMA_REF, LAB_ROOT, TARGETS, RuntimeSetupError, parse_gpu_info
from tools.get_models import download_file

BASE_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_REF}/"
ASSETS = (
    {"name": "llama-b12977-bin-ubuntu-cuda-12.8-x64.tar.gz", "size": 229754183,
     "sha256": "894a5a682bf6dd95782b2f3225da8eb042ec99dc1d934b0d6d8ac1088a2b9ef9"},
    {"name": "cudart-llama-b12977-bin-ubuntu-cuda-12.8-x64.tar.gz", "size": 594373580,
     "sha256": "55bdcd57443b431f9397a7256dc9d292ceb9b001e452405be0d72662bc948964"},
)


def _capture(argv: list[str], env: dict | None = None) -> str:
    try:
        result = subprocess.run(argv, env=env, capture_output=True, text=True,
                                encoding="utf-8", errors="replace", check=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as error:
        fragments = [getattr(error, "stdout", "") or "", getattr(error, "stderr", "") or ""]
        detail = "".join(value.decode("utf-8", errors="replace") if isinstance(value, bytes) else value
                         for value in fragments)[-2000:]
        raise RuntimeSetupError(
            f"Cannot run {Path(argv[0]).name} from the official CUDA binary package. "
            "Check the output for missing libraries, GLIBC or NVIDIA driver incompatibility. "
            "This installer will not start a source build automatically. " + detail
        ) from error
    return (result.stdout + result.stderr).strip()


def _member_path(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if "\\" in name or path.is_absolute() or ".." in path.parts:
        raise RuntimeSetupError(f"Unsafe archive path: {name!r}")
    return path


def extract_archive(archive: Path, destination: Path) -> None:
    """Extract only regular files/directories and links confined to destination."""
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as bundle:
        members = bundle.getmembers()
        for member in members:
            relative = _member_path(member.name)
            target = destination.joinpath(*relative.parts)
            if not target.resolve().is_relative_to(destination):
                raise RuntimeSetupError("Archive member escapes the installation directory.")
            if member.issym() or member.islnk():
                link = _member_path(member.linkname)
                link_target = (target.parent if member.issym() else destination).joinpath(*link.parts)
                if not link_target.resolve().is_relative_to(destination):
                    raise RuntimeSetupError("Archive link escapes the installation directory.")
            elif not (member.isdir() or member.isfile()):
                raise RuntimeSetupError(f"Unsupported archive member: {member.name!r}")
        # Create files before links so no archive-created link can redirect writes.
        for member in members:
            target = destination.joinpath(*_member_path(member.name).parts)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.is_symlink():
                    raise RuntimeSetupError("Refusing to overwrite an archive-created link.")
                with bundle.extractfile(member) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)
                target.chmod(member.mode & 0o777)
        links = [member for member in members if member.issym() or member.islnk()]
        while links:
            pending = []
            for member in links:
                target = destination.joinpath(*_member_path(member.name).parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                link = _member_path(member.linkname)
                resolved = (target.parent if member.issym() else destination).joinpath(*link.parts).resolve()
                if not target.resolve().is_relative_to(destination) or not resolved.is_relative_to(destination):
                    raise RuntimeSetupError("Archive link escapes the installation directory.")
                if target.exists() or target.is_symlink():
                    raise RuntimeSetupError("Archive link collides with an existing member.")
                if member.issym():
                    target.symlink_to(member.linkname)
                elif resolved.is_file():
                    os.link(resolved, target)
                else:
                    pending.append(member)
            if len(pending) == len(links):
                raise RuntimeSetupError("Archive contains an unresolved hard link.")
            links = pending


def runtime_environment(payload: Path) -> tuple[Path, str, dict]:
    servers = list(payload.rglob("llama-server"))
    if len(servers) != 1:
        raise RuntimeSetupError(f"Expected one llama-server, found {len(servers)} in the package.")
    bin_dir = servers[0].parent
    if any(not (bin_dir / target).is_file() or not os.access(bin_dir / target, os.X_OK) for target in TARGETS):
        raise RuntimeSetupError("The official package does not contain all four required lab tools.")
    library_dirs = {str(bin_dir)}
    library_dirs.update(str(path.parent) for path in payload.rglob("*.so*"))
    library_path = os.pathsep.join(sorted(library_dirs))
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = library_path + (os.pathsep + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    env["PATH"] = str(bin_dir) + os.pathsep + env.get("PATH", "")
    env["LLAMA_BIN_DIR"] = str(bin_dir)
    return bin_dir, library_path, env


def _validate_runtime(payload: Path) -> dict:
    bin_dir, library_path, env = runtime_environment(payload)
    devices = _capture([str(bin_dir / "llama-server"), "--list-devices"], env)
    if not any(line.strip().startswith("CUDA") and ":" in line for line in devices.splitlines()):
        raise RuntimeSetupError("The official binary did not list a CUDA device. Select a GPU runtime in Colab.")
    version = _capture([str(bin_dir / "llama-server"), "--version"], env)
    if "12977" not in version or LLAMA_COMMIT[:7] not in version:
        raise RuntimeSetupError(f"llama-server reports an unexpected version: {version[-800:]}")
    return {"llama_bin_dir": str(bin_dir), "library_path": library_path,
            "version": version, "devices": devices}


def install_prebuilt(cache_dir: str | Path = "/content/llama-prebuilt-b12977") -> dict:
    """Download SHA256-checked official archives and return an executable runtime."""
    cache = Path(cache_dir).expanduser().resolve()
    if cache == LAB_ROOT or cache.is_relative_to(LAB_ROOT):
        raise RuntimeSetupError("Keep the prebuilt runtime outside the lab repo, e.g. /content/llama-prebuilt-b12977.")
    if sys.platform != "linux" or platform.machine().lower() not in {"x86_64", "amd64"}:
        raise RuntimeSetupError("This official binary package requires Linux x86_64, as used by Colab GPU runtimes.")
    gpus = parse_gpu_info(_capture(["nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader,nounits"]))
    cache.mkdir(parents=True, exist_ok=True)
    payload, marker = cache / "runtime", cache / "installation.json"
    expected = {"llama_ref": LLAMA_REF, "llama_commit": LLAMA_COMMIT, "assets": list(ASSETS)}
    if payload.exists():
        try:
            valid_marker = json.loads(marker.read_text(encoding="utf-8")) == expected
        except (OSError, ValueError):
            valid_marker = False
        if not valid_marker:
            raise RuntimeSetupError("Existing prebuilt cache has an unknown manifest. Choose another --cache-dir.")
        info = _validate_runtime(payload)
        reused = True
    else:
        print("Installing official llama.cpp CUDA binaries. No source compilation or PyTorch changes.", flush=True)
        archives = []
        for asset in ASSETS:
            try:
                archive = download_file(BASE_URL + asset["name"], cache / "downloads" / asset["name"],
                                        asset["size"], asset["sha256"])
            except SystemExit as error:
                raise RuntimeSetupError(f"Official runtime download did not finish: {error}") from error
            archives.append(archive)
        staging = Path(tempfile.mkdtemp(prefix="install-", dir=cache))
        try:
            for archive in archives:
                extract_archive(archive, staging)
            # Validate before publishing; paths change after the rename.
            _validate_runtime(staging)
            staging.replace(payload)
        finally:
            if staging.exists() and staging.parent.resolve() == cache:
                shutil.rmtree(staging)
        marker.write_text(json.dumps(expected, indent=2), encoding="utf-8")
        info = _validate_runtime(payload)
        reused = False
    return {**info, "runtime_kind": "prebuilt", "llama_ref": LLAMA_REF, "llama_commit": LLAMA_COMMIT,
            "gpu": gpus, "cuda_architectures": sorted({gpu["cuda_architecture"] for gpu in gpus}, key=int),
            "reused": reused, "assets": list(ASSETS), "host_libc": list(platform.libc_ver())}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path("/content/llama-prebuilt-b12977"))
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()
    try:
        info = install_prebuilt(args.cache_dir)
    except RuntimeSetupError as error:
        print(f"Prebuilt CUDA setup failed: {error}", file=sys.stderr)
        return 1
    text = json.dumps(info, ensure_ascii=False, indent=2)
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
