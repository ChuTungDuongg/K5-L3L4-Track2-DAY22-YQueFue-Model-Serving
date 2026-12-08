"""Download integrity and resume tests; no network or model files are required."""
from __future__ import annotations

import hashlib
import io
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import get_models  # noqa: E402


PAYLOAD = b"small synthetic model bytes\x00\x01\x02"
DIGEST = hashlib.sha256(PAYLOAD).hexdigest()
URL = "https://huggingface.co/example/model/resolve/revision/model.gguf"


class Response(io.BytesIO):
    def __init__(self, body: bytes, status: int = 200, **headers: str):
        super().__init__(body)
        self.status = status
        self.headers = {"Content-Length": str(len(body)), **headers}


def install_response(monkeypatch, response):
    calls = []

    def urlopen(request, timeout):
        calls.append(request)
        return response(request) if callable(response) else response

    monkeypatch.setattr(get_models.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(get_models.time, "sleep", lambda _: None)
    return calls


def download(path: Path, **kwargs):
    return get_models.download_file(URL, path, len(PAYLOAD), DIGEST, retries=0, **kwargs)


def test_valid_existing_file_is_hashed_without_network(tmp_path, monkeypatch):
    output = tmp_path / "model.gguf"
    output.write_bytes(PAYLOAD)
    calls = install_response(monkeypatch, lambda _: pytest.fail("network must not be used"))
    assert download(output) == output
    assert calls == []


def test_same_size_corruption_is_replaced_after_hash_check(tmp_path, monkeypatch):
    output = tmp_path / "model.gguf"
    output.write_bytes(b"X" * len(PAYLOAD))
    calls = install_response(monkeypatch, Response(PAYLOAD))
    download(output)
    assert len(calls) == 1
    assert output.read_bytes() == PAYLOAD


def test_partial_download_resumes_with_verified_206_range(tmp_path, monkeypatch):
    output = tmp_path / "model.gguf"
    partial = output.with_name(output.name + ".part")
    partial.write_bytes(PAYLOAD[:7])
    calls = install_response(monkeypatch, Response(PAYLOAD[7:], status=206,
                            **{"Content-Range": f"bytes 7-{len(PAYLOAD)-1}/{len(PAYLOAD)}"}))
    download(output)
    assert calls[0].get_header("Range") == "bytes=7-"
    assert output.read_bytes() == PAYLOAD
    assert not partial.exists()


def test_server_ignoring_range_restarts_instead_of_appending(tmp_path, monkeypatch):
    output = tmp_path / "model.gguf"
    output.with_name(output.name + ".part").write_bytes(PAYLOAD[:7])
    calls = install_response(monkeypatch, Response(PAYLOAD, status=200))
    download(output)
    assert calls[0].get_header("Range") == "bytes=7-"
    assert output.read_bytes() == PAYLOAD


@pytest.mark.parametrize("headers", [
    {"Content-Range": f"bytes 0-{len(PAYLOAD)-1}/{len(PAYLOAD)}"},
    {"Content-Range": f"bytes 7-{len(PAYLOAD)-1}/{len(PAYLOAD)+1}"},
    {},
])
def test_wrong_or_missing_content_range_never_appends(tmp_path, monkeypatch, headers):
    output = tmp_path / "model.gguf"
    partial = output.with_name(output.name + ".part")
    partial.write_bytes(PAYLOAD[:7])
    install_response(monkeypatch, Response(PAYLOAD[7:], status=206, **headers))
    with pytest.raises(SystemExit, match="chưa hoàn tất"):
        download(output)
    assert partial.read_bytes() == PAYLOAD[:7]
    assert not output.exists()


def test_truncated_response_retries_from_bytes_already_received(tmp_path, monkeypatch):
    output = tmp_path / "model.gguf"
    responses = [Response(PAYLOAD[:7], **{"Content-Length": str(len(PAYLOAD))}),
                 Response(PAYLOAD[7:], status=206,
                          **{"Content-Range": f"bytes 7-{len(PAYLOAD)-1}/{len(PAYLOAD)}"})]
    calls = install_response(monkeypatch, lambda _: responses.pop(0))
    get_models.download_file(URL, output, len(PAYLOAD), DIGEST, retries=1)
    assert calls[0].get_header("Range") is None
    assert calls[1].get_header("Range") == "bytes=7-"
    assert calls[0].full_url != calls[1].full_url
    assert output.read_bytes() == PAYLOAD


def test_hash_mismatch_never_publishes_or_overwrites_final_file(tmp_path, monkeypatch):
    output = tmp_path / "model.gguf"
    output.write_bytes(b"old file kept until a verified replacement exists")
    install_response(monkeypatch, Response(b"X" * len(PAYLOAD)))
    with pytest.raises(SystemExit, match="sha256 không khớp"):
        download(output)
    assert output.read_bytes() == b"old file kept until a verified replacement exists"
    assert not output.with_name(output.name + ".part").exists()


def test_complete_partial_is_verified_and_promoted_without_network(tmp_path, monkeypatch):
    output = tmp_path / "model.gguf"
    output.with_name(output.name + ".part").write_bytes(PAYLOAD)
    install_response(monkeypatch, lambda _: pytest.fail("network must not be used"))
    download(output)
    assert output.read_bytes() == PAYLOAD


@pytest.mark.parametrize("tier,expected", [
    ("8gb", ["Qwen3-1.7B-Q4_K_M.gguf", "Qwen3-1.7B-Q8_0.gguf", "Qwen3-1.7B-BF16.gguf"]),
    ("smoke", ["Qwen3-0.6B-BF16.gguf"]),
])
def test_include_base_selects_matching_bf16_once(tmp_path, monkeypatch, tier, expected):
    names = []
    quantized = []
    monkeypatch.setattr(get_models, "DEST", tmp_path)
    monkeypatch.setattr(get_models, "fetch", lambda name: names.append(name) or tmp_path / name)
    monkeypatch.setattr(get_models, "quantize_smoke", lambda path: quantized.append(path.name))
    monkeypatch.setattr(sys, "argv", ["get_models.py", "--tier", tier, "--include-base"])
    get_models.main()
    assert names == expected
    assert quantized == (["Qwen3-0.6B-BF16.gguf"] if tier == "smoke" else [])


def test_include_base_does_not_silently_download_an_8b_base(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["get_models.py", "--tier", "16gb", "--include-base"])
    monkeypatch.setattr(get_models, "fetch", lambda _: pytest.fail("no downloads before invalid CLI is rejected"))
    with pytest.raises(SystemExit) as error:
        get_models.main()
    assert error.value.code == 2
