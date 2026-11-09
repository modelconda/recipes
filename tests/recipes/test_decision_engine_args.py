from __future__ import annotations

import http.client
import importlib.util
import io
import json
import shutil
import struct
import sys
import urllib.error
from pathlib import Path

import pytest
from conda_model_runtime import llama_server
from conda_model_runtime.exceptions import AppError, DecisionEngineError

ROOT = Path(__file__).resolve().parents[2]
DECISION_POINTERS = {
    "julia-1/conda-model.json",
    "julia-1/conda-model-gguf-bf16.json",
    "laya-en-421m/conda-model-gguf-q8_0.json",
    "laya-en-421m/conda-model-gguf-bf16.json",
    "kev-0.8b/conda-model.json",
    "kev-0.8b/conda-model-gguf-bf16.json",
    "kev-4b/conda-model.json",
    "kev-4b/conda-model-gguf-q8_0.json",
    "lev/conda-model.json",
    "lev/conda-model-gguf-q8_0.json",
}


@pytest.fixture
def author(monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "decision_engine_args", ROOT / "scripts" / "decision_engine_args.py"
    )
    module = importlib.util.module_from_spec(spec)
    original_path = sys.path[:]
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = original_path

    def no_network(*args, **kwargs):
        pytest.fail("tests must not access the network")

    monkeypatch.setattr(module.urllib.request, "urlopen", no_network)
    return module


def _string(value):
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def _gguf(kind="laya", context=8192, padding=0, array_padding=False):
    pairs = []
    if padding:
        if array_padding:
            value = struct.pack("<IIQ", 9, 4, padding) + b"\0" * (4 * padding)
        else:
            value = struct.pack("<I", 8) + _string("x" * padding)
        pairs.append(_string("general.padding") + value)
    pairs.append(
        _string("general.architecture") + struct.pack("<I", 8) + _string("synthetic")
    )
    if kind is not None:
        pairs.append(
            _string("synthetic.decision.type") + struct.pack("<I", 8) + _string(kind)
        )
    if context is not None:
        pairs.append(
            _string("synthetic.context_length") + struct.pack("<II", 4, context)
        )
    pairs.append(_string("tokenizer.ggml.tokens"))
    return b"GGUF" + struct.pack("<IQQ", 3, 0, len(pairs)) + b"".join(pairs)


def _file(size=4096):
    return {
        "filename": "synthetic.gguf",
        "source_url": "https://example.invalid/synthetic.gguf",
        "source_sha256": "b" * 64,
        "size_bytes": size,
    }


def _pointer(size=4096):
    return {
        "schema_version": 2,
        "model_id": "julia-1",
        "task": "decision",
        "engine": "llamacpp-engine",
        "format": "gguf",
        "quant": "q8_0",
        "license": "Apache-2.0",
        "source_revision": "a" * 40,
        "weights_subpath": "synthetic.gguf",
        "files": [_file(size)],
    }


@pytest.fixture
def pointer_path(tmp_path):
    path = tmp_path / "conda-model.json"
    path.write_text(json.dumps(_pointer(), indent=4) + "\n", encoding="utf-8")
    return path


class Response(io.BytesIO):
    def __init__(self, body, status=206, headers=None, max_read=65):
        super().__init__(body)
        self.status = status
        self.headers = headers or {}
        self.max_read = max_read
        self.read_sizes = []

    def read(self, size=-1):
        assert 0 <= size <= self.max_read, "unbounded HTTP download"
        self.read_sizes.append(size)
        return super().read(size)


def _serve(monkeypatch, author, response):
    calls = []

    def urlopen(request, timeout):
        calls.append((request, timeout))
        return response

    monkeypatch.setattr(author.urllib.request, "urlopen", urlopen)
    return calls


def _serve_gguf(monkeypatch, author, data, status=206):
    responses = []
    calls = []

    def urlopen(request, timeout):
        limit = int(request.get_header("Range").split("-")[1]) + 1
        headers = {"Content-Length": str(limit if status == 206 else len(data))}
        if status == 206:
            headers["Content-Range"] = f"bytes 0-{limit - 1}/{len(data)}"
        response = Response(
            data[:limit] if status == 206 else data, status, headers, limit + 1
        )
        calls.append((request, timeout))
        responses.append(response)
        return response

    monkeypatch.setattr(author.urllib.request, "urlopen", urlopen)
    return calls, responses


def test_import_is_safe_and_uses_shared_runtime(author, capsys):
    assert author.llama_server is llama_server
    assert author.llama_server.read_decision_header is llama_server.read_decision_header
    assert (
        author.llama_server.recommended_decision_args
        is llama_server.recommended_decision_args
    )
    assert capsys.readouterr().out == ""
    assert capsys.readouterr().err == ""


def test_discovers_all_ten_real_pointers_and_ignores_descriptors(author):
    selected = author.decision_pointers([])
    assert {
        path.relative_to(ROOT / "recipes").as_posix() for path, _ in selected
    } == DECISION_POINTERS
    assert len(selected) == 10
    assert all(pointer["files"][0]["source_sha256"] for _, pointer in selected)


def test_discovery_ignores_nondecision_pointers_and_engine_descriptors(
    author, tmp_path, monkeypatch
):
    recipes = tmp_path / "recipes"
    for name, pointer in [
        ("model", _pointer()),
        ("text", dict(_pointer(), task="text-generation")),
        ("interim", dict(_pointer(), engine="laya-engine", format="laya")),
        (
            "llamacpp-engine",
            {"schema_version": 1, "engine": "llamacpp-engine", "serve": {}},
        ),
    ]:
        directory = recipes / name
        directory.mkdir(parents=True)
        filename = (
            "conda-model-engine.json"
            if name.endswith("-engine")
            else "conda-model.json"
        )
        (directory / filename).write_text(json.dumps(pointer))
    monkeypatch.setattr(author, "ROOT", tmp_path)
    selected = author.decision_pointers([])
    assert [path.parent.name for path, _ in selected] == ["model"]


def test_explicit_paths_are_deduplicated(author, pointer_path):
    assert len(author.decision_pointers([pointer_path, pointer_path])) == 1


@pytest.mark.parametrize(
    "field,value",
    [("task", "text-generation"), ("engine", "laya-engine"), ("format", "laya")],
)
def test_explicit_nondecision_pointer_is_a_typed_error(
    author, pointer_path, field, value
):
    pointer = _pointer()
    pointer[field] = value
    pointer_path.write_text(json.dumps(pointer))
    with pytest.raises(
        author.DecisionArgsAuthoringError,
        match="expected a decision/llamacpp-engine/gguf",
    ):
        author.decision_pointers([pointer_path])


def test_no_discovered_pointers_is_a_typed_error(author, tmp_path, monkeypatch):
    monkeypatch.setattr(author, "ROOT", tmp_path)
    with pytest.raises(author.DecisionArgsAuthoringError, match="no decision"):
        author.decision_pointers([])


@pytest.mark.parametrize("content", [b"{", b"\xff", b"[]", b"null"])
def test_invalid_pointer_json_is_a_typed_error(author, pointer_path, content):
    pointer_path.write_bytes(content)
    with pytest.raises(author.DecisionArgsAuthoringError, match="JSON"):
        author.decision_pointers([pointer_path])


def test_missing_pointer_preserves_oserror_cause(author, tmp_path):
    with pytest.raises(
        author.DecisionArgsAuthoringError, match="cannot read"
    ) as caught:
        author.decision_pointers([tmp_path / "missing.json"])
    assert isinstance(caught.value.__cause__, FileNotFoundError)
    assert caught.value.context["pointer_path"].endswith("missing.json")


def test_symlink_pointer_is_rejected(author, pointer_path, tmp_path):
    link = tmp_path / "link.json"
    link.symlink_to(pointer_path)
    with pytest.raises(author.DecisionArgsAuthoringError, match="symlink"):
        author.decision_pointers([link])


@pytest.mark.parametrize("mutation", ["hash", "multiple", "not-gguf"])
def test_invalid_pin_is_rejected_before_network(author, pointer_path, mutation):
    pointer = _pointer()
    if mutation == "hash":
        pointer["files"][0]["source_sha256"] = "invalid"
    elif mutation == "multiple":
        pointer["files"].append(dict(_file(), filename="other.gguf"))
    else:
        pointer["files"][0]["filename"] = "synthetic.bin"
        pointer["weights_subpath"] = "synthetic.bin"
    pointer_path.write_text(json.dumps(pointer))
    with pytest.raises(author.DecisionArgsAuthoringError):
        author.decision_pointers([pointer_path])


@pytest.mark.parametrize("kind", ["laya", "clef", "kev", "lev"])
@pytest.mark.parametrize("context", [None, 2048, 262144])
def test_write_derives_args_from_synthetic_header_and_preserves_fields(
    author, pointer_path, monkeypatch, capsys, kind, context
):
    data = _gguf(kind, context)
    pointer = _pointer(len(data))
    pointer_path.write_text(json.dumps(pointer))
    calls, responses = _serve_gguf(monkeypatch, author, data)
    expected = ["--ctx-size", str(min(context or 8192, 8192))]
    if kind in ("laya", "clef"):
        expected += ["--batch-size", expected[1], "--ubatch-size", expected[1]]
    assert author.main(["--write", str(pointer_path)]) == 0
    written = json.loads(pointer_path.read_text())
    assert written.pop("engine_args") == expected
    assert written == pointer
    assert len(calls) == 1
    assert all(response.closed for response in responses)
    output = capsys.readouterr()
    assert f"wrote {pointer_path}" in output.out
    assert f"downloaded_header_bytes_total={len(data)}" in output.out
    assert output.err == ""


def test_write_uses_shared_recommendation_function(author, pointer_path, monkeypatch):
    data = _gguf()
    pointer_path.write_text(json.dumps(_pointer(len(data))))
    _serve_gguf(monkeypatch, author, data)
    seen = []

    def recommended(info):
        seen.append(info)
        return ["--ctx-size", "1234"]

    monkeypatch.setattr(llama_server, "recommended_decision_args", recommended)
    assert author.main(["--write", str(pointer_path)]) == 0
    assert seen == [llama_server.DecisionModelInfo("synthetic", "laya", 8192)]
    assert json.loads(pointer_path.read_text())["engine_args"] == ["--ctx-size", "1234"]


@pytest.mark.parametrize(
    "mode,stored,status",
    [
        ("--check", None, 1),
        ("--check", ["--ctx-size", "1"], 1),
        ("--check", ["--ctx-size", "8192"], 0),
        ("--write", ["--ctx-size", "8192"], 0),
    ],
)
def test_check_never_writes_and_matching_write_is_byte_preserving(
    author, pointer_path, monkeypatch, capsys, mode, stored, status
):
    data = _gguf("kev")
    pointer = _pointer(len(data))
    if stored is not None:
        pointer["engine_args"] = stored
    pointer_path.write_text(json.dumps(pointer, indent=4) + "\n\n")
    original = pointer_path.read_bytes()
    _serve_gguf(monkeypatch, author, data)

    def no_write(*args, **kwargs):
        pytest.fail("checking or unchanged pointers must not be written")

    monkeypatch.setattr(Path, "write_text", no_write)
    assert author.main([mode, str(pointer_path)]) == status
    assert pointer_path.read_bytes() == original
    output = capsys.readouterr()
    if status:
        assert "drift" in output.out
        assert "stored engine_args=" in output.out
        assert "1 pointer(s) drifted" in output.err
    else:
        assert ("unchanged" if mode == "--write" else "ok") in output.out
        assert output.err == ""


def test_discovered_write_and_check_cover_all_ten_without_touching_other_files(
    author, tmp_path, monkeypatch, capsys
):
    for source in (ROOT / "recipes").glob("*/conda-model*.json"):
        destination = tmp_path / "recipes" / source.relative_to(ROOT / "recipes")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    before = {
        path: path.read_bytes() for path in (tmp_path / "recipes").glob("*/*.json")
    }
    data = _gguf("lev", 2048)
    for relative in DECISION_POINTERS:
        path = tmp_path / "recipes" / relative
        pointer = json.loads(path.read_text())
        pointer.pop("engine_args", None)
        pointer["files"][0]["size_bytes"] = len(data)
        path.write_text(json.dumps(pointer))
        before[path] = path.read_bytes()
    monkeypatch.setattr(author, "ROOT", tmp_path)
    calls, _ = _serve_gguf(monkeypatch, author, data)
    assert author.main(["--write"]) == 0
    assert len(calls) == 10
    for path, original in before.items():
        if path.relative_to(tmp_path / "recipes").as_posix() in DECISION_POINTERS:
            pointer = json.loads(path.read_text())
            assert pointer.pop("engine_args") == ["--ctx-size", "2048"]
            assert pointer == json.loads(original)
        else:
            assert path.read_bytes() == original
    written = {path: path.read_bytes() for path in before}
    assert author.main(["--check"]) == 0
    assert len(calls) == 20
    assert all(path.read_bytes() == original for path, original in written.items())
    assert "10 pointers;" in capsys.readouterr().out


@pytest.mark.parametrize("size,bound", [(4096, 64), (32, 64)])
@pytest.mark.parametrize("content_length", [True, False])
def test_http206_is_bounded_and_sends_range_identity_and_timeout(
    author, monkeypatch, size, bound, content_length
):
    limit = min(size, bound)
    headers = {"Content-Range": f"bytes 0-{limit - 1}/{size}"}
    if content_length:
        headers["Content-Length"] = str(limit)
    response = Response(b"x" * limit, headers=headers, max_read=limit + 1)
    calls = _serve(monkeypatch, author, response)
    assert author._download_header(_file(size), bound) == (b"x" * limit, limit)
    request, timeout = calls[0]
    assert request.full_url == _file()["source_url"]
    assert request.get_header("Range") == f"bytes=0-{limit - 1}"
    assert request.get_header("Accept-encoding") == "identity"
    assert request.get_header("User-agent") == "conda-model-decision-engine-args"
    assert timeout == author.HTTP_TIMEOUT
    assert response.read_sizes == [limit + 1]
    assert response.closed


@pytest.mark.parametrize(
    "content_range",
    [
        None,
        "",
        "bytes 1-64/4096",
        "bytes 0-62/4096",
        "bytes 0-64/4096",
        "bytes 0-63/4097",
        "bytes 0-63/*",
        "bytes 0-63/4096 trailing",
        "items 0-63/4096",
    ],
)
def test_http206_rejects_invalid_range_or_pinned_file_size_before_read(
    author, monkeypatch, content_range
):
    headers = {} if content_range is None else {"Content-Range": content_range}
    response = Response(b"x" * 64, headers=headers)
    _serve(monkeypatch, author, response)
    with pytest.raises(
        author.DecisionArgsAuthoringError, match="Content-Range.*file size"
    ):
        author._download_header(_file(), 64)
    assert response.read_sizes == []
    assert response.closed


@pytest.mark.parametrize("status", [200, 206])
@pytest.mark.parametrize(
    "length", ["", "-1", "+64", "64.0", " 64", "64 ", "６４", "63", "4097"]
)
def test_inconsistent_content_length_is_rejected_before_read(
    author, monkeypatch, status, length
):
    response = Response(
        b"x" * 64,
        status,
        {"Content-Range": "bytes 0-63/4096", "Content-Length": length},
    )
    _serve(monkeypatch, author, response)
    with pytest.raises(author.DecisionArgsAuthoringError, match="Content-Length"):
        author._download_header(_file(), 64)
    assert response.read_sizes == []
    assert response.closed


@pytest.mark.parametrize("status", [200, 206])
@pytest.mark.parametrize("encoding", ["gzip", "br", "deflate", "identity, gzip"])
def test_encoded_responses_are_rejected_before_read(
    author, monkeypatch, status, encoding
):
    response = Response(b"x" * 64, status, {"Content-Encoding": encoding})
    _serve(monkeypatch, author, response)
    with pytest.raises(author.DecisionArgsAuthoringError, match="encoded GGUF header"):
        author._download_header(_file(), 64)
    assert response.read_sizes == []
    assert response.closed


@pytest.mark.parametrize("length", [0, 63, 65, 128])
def test_http206_rejects_short_and_oversized_bodies(author, monkeypatch, length):
    response = Response(b"x" * length, headers={"Content-Range": "bytes 0-63/4096"})
    _serve(monkeypatch, author, response)
    with pytest.raises(
        author.DecisionArgsAuthoringError, match="incomplete or oversized"
    ):
        author._download_header(_file(), 64)
    assert response.read_sizes == [65]
    assert response.closed


@pytest.mark.parametrize("content_length", [True, False])
def test_http200_range_ignored_never_downloads_full_file(
    author, monkeypatch, content_length
):
    headers = {"Content-Encoding": "IDENTITY"}
    if content_length:
        headers["Content-Length"] = "1000000"
    response = Response(b"x" * 1000000, 200, headers)
    _serve(monkeypatch, author, response)
    assert author._download_header(_file(1000000), 64) == (b"x" * 64, 65)
    assert response.read_sizes == [65]
    assert response.closed


@pytest.mark.parametrize("length", [0, 63])
def test_http200_short_prefix_is_typed(author, monkeypatch, length):
    response = Response(b"x" * length, 200)
    _serve(monkeypatch, author, response)
    with pytest.raises(
        author.DecisionArgsAuthoringError, match="incomplete GGUF file prefix"
    ):
        author._download_header(_file(), 64)
    assert response.read_sizes == [65]
    assert response.closed


@pytest.mark.parametrize("status", [201, 204, 416, 500])
def test_unexpected_http_status_is_typed(author, monkeypatch, status):
    response = Response(b"", status)
    _serve(monkeypatch, author, response)
    with pytest.raises(author.DecisionArgsAuthoringError, match=f"HTTP {status}"):
        author._download_header(_file(), 64)
    assert response.read_sizes == []
    assert response.closed


@pytest.mark.parametrize("status", [200, 206])
@pytest.mark.parametrize("array_padding", [False, True])
def test_truncated_prefix_extends_geometrically_with_bounded_reads(
    author, monkeypatch, status, array_padding
):
    monkeypatch.setattr(author, "INITIAL_HEADER_BYTES", 64)
    monkeypatch.setattr(author, "MAX_HEADER_BYTES", 1024)
    data = _gguf(padding=100, array_padding=array_padding) + b"\0" * 2048
    calls, responses = _serve_gguf(monkeypatch, author, data, status)
    info, downloaded = author.read_remote_decision_info(_file(len(data)))
    assert info == ("synthetic", "laya", 8192)
    limits = [
        int(request.get_header("Range").split("-")[1]) + 1 for request, _ in calls
    ]
    assert limits[0] == 64
    assert limits == [64 * 2**index for index in range(len(limits))]
    assert len(limits) > 1
    assert max(limits) <= 1024
    assert downloaded == sum(limit + (status == 200) for limit in limits)
    assert all(
        response.read_sizes == [limit + 1] for response, limit in zip(responses, limits)
    )
    assert all(response.closed for response in responses)


def test_header_upper_limit_is_typed_and_never_exceeded(author, monkeypatch):
    monkeypatch.setattr(author, "INITIAL_HEADER_BYTES", 64)
    monkeypatch.setattr(author, "MAX_HEADER_BYTES", 150)
    data = _gguf(padding=1000)
    calls, responses = _serve_gguf(monkeypatch, author, data)
    with pytest.raises(
        author.DecisionArgsAuthoringError, match="150-byte header limit"
    ) as caught:
        author.read_remote_decision_info(_file(len(data)))
    assert isinstance(caught.value, AppError)
    assert isinstance(caught.value.__cause__, author.HeaderTruncatedError)
    assert [request.get_header("Range") for request, _ in calls] == [
        "bytes=0-63",
        "bytes=0-127",
        "bytes=0-149",
    ]
    assert all(response.closed for response in responses)


def test_truncated_entire_file_is_not_retried(author, monkeypatch):
    data = _gguf()[:30]
    calls, _ = _serve_gguf(monkeypatch, author, data)
    with pytest.raises(
        author.DecisionArgsAuthoringError, match="metadata is truncated"
    ):
        author.read_remote_decision_info(_file(len(data)))
    assert len(calls) == 1


@pytest.mark.parametrize("data", [b"nope", b"GGUF" + struct.pack("<IQQ", 99, 0, 0)])
def test_malformed_header_is_typed_without_retry(author, monkeypatch, data):
    calls, _ = _serve_gguf(monkeypatch, author, data)
    with pytest.raises(
        author.DecisionArgsAuthoringError, match="cannot parse the GGUF header"
    ) as caught:
        author.read_remote_decision_info(_file(len(data)))
    assert isinstance(caught.value.__cause__, DecisionEngineError)
    assert len(calls) == 1


@pytest.mark.parametrize("operation", ["read", "seek", "relative-seek"])
def test_bounded_header_detects_truncated_reads_and_skips(author, operation):
    with author.BoundedHeader(b"1234") as header:
        assert header.read(4) == b"1234"
        with pytest.raises(author.HeaderTruncatedError) as caught:
            if operation == "read":
                header.read(1)
            elif operation == "seek":
                header.seek(5)
            else:
                header.seek(1, io.SEEK_CUR)
        assert isinstance(caught.value, DecisionEngineError)
        assert caught.value.code == "decision_header_truncated"


@pytest.mark.parametrize(
    "error_kind", ["http", "url", "timeout", "os", "protocol", "incomplete"]
)
@pytest.mark.parametrize("during_read", [False, True])
def test_network_errors_are_typed_preserve_causes_and_cli_does_not_write(
    author, pointer_path, monkeypatch, capsys, error_kind, during_read
):
    raw = "private low-level failure"
    errors = {
        "http": urllib.error.HTTPError(
            _file()["source_url"], 403, raw, {}, io.BytesIO()
        ),
        "url": urllib.error.URLError(raw),
        "timeout": TimeoutError(raw),
        "os": OSError(raw),
        "protocol": http.client.BadStatusLine(raw),
        "incomplete": http.client.IncompleteRead(b"short", 64),
    }
    error = errors[error_kind]
    response = Response(b"", headers={"Content-Range": "bytes 0-63/4096"})

    def fail(*args, **kwargs):
        raise error

    if during_read:
        monkeypatch.setattr(response, "read", fail)
        _serve(monkeypatch, author, response)
    else:
        monkeypatch.setattr(author.urllib.request, "urlopen", fail)
    with pytest.raises(author.DecisionArgsAuthoringError) as caught:
        author._download_header(_file(), 64)
    assert isinstance(caught.value, AppError)
    assert caught.value.__cause__ is error
    assert raw not in caught.value.message
    if error_kind == "http":
        assert caught.value.context == {"http_status": 403}
        assert error.fp.closed
    if during_read:
        assert response.closed
        response = Response(
            b"", headers={"Content-Range": "bytes 0-4095/4096"}, max_read=4097
        )
        monkeypatch.setattr(response, "read", fail)
        _serve(monkeypatch, author, response)
    original = pointer_path.read_bytes()
    assert author.main(["--write", str(pointer_path)]) == 1
    assert pointer_path.read_bytes() == original
    output = capsys.readouterr()
    assert output.out == ""
    assert f"decision_engine_args: {pointer_path}:" in output.err
    assert raw not in output.err
    assert "Traceback" not in output.err


def test_write_waits_for_all_headers_before_changing_any_pointer(
    author, pointer_path, tmp_path, monkeypatch, capsys
):
    other = tmp_path / "other.json"
    other.write_bytes(pointer_path.read_bytes())
    before = [path.read_bytes() for path in (pointer_path, other)]
    calls = []

    def read(file):
        calls.append(file)
        if len(calls) == 2:
            raise author.DecisionArgsAuthoringError("cannot download header")
        return llama_server.DecisionModelInfo("synthetic", "lev", 8192), 128

    monkeypatch.setattr(author, "read_remote_decision_info", read)
    assert author.main(["--write", str(pointer_path), str(other)]) == 1
    assert [path.read_bytes() for path in (pointer_path, other)] == before
    assert str(other) in capsys.readouterr().err


def test_write_permission_error_is_reported_without_traceback(
    author, pointer_path, monkeypatch, capsys
):
    data = _gguf()
    pointer_path.write_text(json.dumps(_pointer(len(data))))
    _serve_gguf(monkeypatch, author, data)

    def denied(*args, **kwargs):
        raise PermissionError("private filesystem details")

    monkeypatch.setattr(Path, "write_text", denied)
    assert author.main(["--write", str(pointer_path)]) == 1
    output = capsys.readouterr()
    assert "cannot write engine_args" in output.err
    assert str(pointer_path) in output.err
    assert "private filesystem details" not in output.err


def test_nondecision_header_cli_failure_is_typed_and_does_not_write(
    author, pointer_path, monkeypatch, capsys
):
    data = _gguf(kind=None)
    pointer_path.write_text(json.dumps(_pointer(len(data))))
    original = pointer_path.read_bytes()
    _serve_gguf(monkeypatch, author, data)
    assert author.main(["--write", str(pointer_path)]) == 1
    assert pointer_path.read_bytes() == original
    assert "not a decision model" in capsys.readouterr().err


@pytest.mark.parametrize("argv", [[], ["--write", "--check"]])
def test_cli_requires_exactly_one_mode(author, argv):
    with pytest.raises(SystemExit) as caught:
        author.main(argv)
    assert caught.value.code == 2
