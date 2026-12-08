"""Official-package validation using tiny in-memory archives, never GPU downloads."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import colab_prebuilt as prebuilt


def archive_bytes(entries):
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:gz") as output:
        for name, content, kind in entries:
            item = tarfile.TarInfo(name)
            item.mode = 0o755
            if kind == "file":
                item.size = len(content)
                output.addfile(item, io.BytesIO(content))
            elif kind == "symlink":
                item.type = tarfile.SYMTYPE
                item.linkname = content
                output.addfile(item)
            else:
                item.type = tarfile.FIFOTYPE
                output.addfile(item)
    return data.getvalue()


def test_archive_paths_and_links_cannot_escape_destination(tmp_path):
    for index, entries in enumerate([
        [("../escape", b"bad", "file")],
        [("/absolute", b"bad", "file")],
        [("root/link", "../../escape", "symlink")],
        [("root/pipe", b"", "fifo")],
    ]):
        archive = tmp_path / f"bad-{index}.tgz"
        archive.write_bytes(archive_bytes(entries))
        with pytest.raises(prebuilt.RuntimeSetupError):
            prebuilt.extract_archive(archive, tmp_path / f"out-{index}")
    assert not (tmp_path / "escape").exists()


def test_regular_files_preserve_executable_mode(tmp_path):
    archive = tmp_path / "tools.tgz"
    archive.write_bytes(archive_bytes([("root/llama-server", b"native binary", "file")]))
    prebuilt.extract_archive(archive, tmp_path / "out")
    assert (tmp_path / "out/root/llama-server").read_bytes() == b"native binary"


def mock_install(monkeypatch, tmp_path):
    main = archive_bytes([(f"llama-b12977/{target}", b"binary", "file") for target in prebuilt.TARGETS])
    cuda = archive_bytes([("cuda-libs/libcublas.so.12", b"library", "file")])
    bodies = {"main.tar.gz": main, "cuda.tar.gz": cuda}
    assets = tuple({"name": name, "size": len(body), "sha256": hashlib.sha256(body).hexdigest()} for name, body in bodies.items())
    monkeypatch.setattr(prebuilt, "ASSETS", assets)
    monkeypatch.setattr(prebuilt.sys, "platform", "linux")
    monkeypatch.setattr(prebuilt.platform, "machine", lambda: "x86_64")
    downloads, checks = [], []

    def download(url, out, size, digest):
        body = bodies[out.name]
        assert len(body) == size and hashlib.sha256(body).hexdigest() == digest
        downloads.append((url, size, digest))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(body)
        return out

    def capture(argv, env=None):
        checks.append((argv, env))
        if argv[0] == "nvidia-smi":
            return "Tesla T4, 7.5, 15360"
        assert env["LD_LIBRARY_PATH"]
        if "--list-devices" in argv:
            return "Available devices:\n  CUDA0: Tesla T4 (15360 MiB)"
        return "version: 1.1.1 (build 12977, commit 1579b02)"

    monkeypatch.setattr(prebuilt, "download_file", download)
    monkeypatch.setattr(prebuilt, "_capture", capture)
    return downloads, checks


def test_verified_install_has_libraries_on_child_path_and_reuses_manifest(tmp_path, monkeypatch):
    downloads, checks = mock_install(monkeypatch, tmp_path)
    cache = tmp_path / "prebuilt"
    info = prebuilt.install_prebuilt(cache)
    assert info["runtime_kind"] == "prebuilt" and info["reused"] is False
    assert len(downloads) == 2
    assert "cuda-libs" in info["library_path"]
    assert info["gpu"][0]["name"] == "Tesla T4"
    assert info["llama_commit"] == prebuilt.LLAMA_COMMIT
    assert all((Path(info["llama_bin_dir"]) / target).exists() for target in prebuilt.TARGETS)
    downloads.clear()
    assert prebuilt.install_prebuilt(cache)["reused"] is True
    assert downloads == []


def test_unknown_existing_cache_is_preserved(tmp_path, monkeypatch):
    downloads, _ = mock_install(monkeypatch, tmp_path)
    cache = tmp_path / "prebuilt"
    payload = cache / "runtime"
    payload.mkdir(parents=True)
    (payload / "keep").write_text("keep")
    with pytest.raises(prebuilt.RuntimeSetupError, match="unknown manifest"):
        prebuilt.install_prebuilt(cache)
    assert (payload / "keep").read_text() == "keep"
    assert not downloads


def test_loader_failure_does_not_publish_or_start_source_build(tmp_path, monkeypatch):
    mock_install(monkeypatch, tmp_path)
    base_capture = prebuilt._capture

    def failed_capture(argv, env=None):
        if argv[0] != "nvidia-smi":
            raise prebuilt.RuntimeSetupError("GLIBC_2.39 not found; source build is not started automatically")
        return base_capture(argv, env)

    monkeypatch.setattr(prebuilt, "_capture", failed_capture)
    cache = tmp_path / "prebuilt"
    with pytest.raises(prebuilt.RuntimeSetupError, match="GLIBC_2.39"):
        prebuilt.install_prebuilt(cache)
    assert not (cache / "runtime").exists()
    assert not (cache / "installation.json").exists()


def test_wrong_runtime_version_is_rejected(tmp_path, monkeypatch):
    mock_install(monkeypatch, tmp_path)
    original = prebuilt._capture
    monkeypatch.setattr(prebuilt, "_capture", lambda argv, env=None: "version: build 999, commit wrong" if "--version" in argv else original(argv, env))
    with pytest.raises(prebuilt.RuntimeSetupError, match="unexpected version"):
        prebuilt.install_prebuilt(tmp_path / "prebuilt")


def test_cuda_device_is_required(tmp_path, monkeypatch):
    mock_install(monkeypatch, tmp_path)
    original = prebuilt._capture
    monkeypatch.setattr(prebuilt, "_capture", lambda argv, env=None: "Available devices:\nCPU: x86" if "--list-devices" in argv else original(argv, env))
    with pytest.raises(prebuilt.RuntimeSetupError, match="did not list a CUDA"):
        prebuilt.install_prebuilt(tmp_path / "prebuilt")


def test_runtime_stays_outside_lab_repo():
    with pytest.raises(prebuilt.RuntimeSetupError, match="outside the lab repo"):
        prebuilt.install_prebuilt(prebuilt.LAB_ROOT / "prebuilt")


def test_download_failure_is_an_exception_for_pipeline_handoff(tmp_path, monkeypatch):
    mock_install(monkeypatch, tmp_path)
    def fail_download(*args, **kwargs):
        raise SystemExit("SHA256 mismatch")
    monkeypatch.setattr(prebuilt, "download_file", fail_download)
    with pytest.raises(prebuilt.RuntimeSetupError, match="SHA256 mismatch"):
        prebuilt.install_prebuilt(tmp_path / "prebuilt")
