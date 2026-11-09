"""Write or check decision engine arguments using bounded HTTP reads of pinned GGUF headers."""

from __future__ import annotations

import argparse
import http.client
import importlib
import io
import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "runtime"))

llama_server = importlib.import_module("conda_model_runtime.llama_server")
validate_pointer = importlib.import_module(
    "conda_model_runtime.ensure"
).validate_pointer
exceptions = importlib.import_module("conda_model_runtime.exceptions")
AppError = exceptions.AppError
DecisionEngineError = exceptions.DecisionEngineError
PointerValidationError = exceptions.PointerValidationError

INITIAL_HEADER_BYTES = 64 * 1024
MAX_HEADER_BYTES = 1024 * 1024
HTTP_TIMEOUT = 60
_CONTENT_RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+)")


class DecisionArgsAuthoringError(AppError):
    code = "decision_args_authoring_error"


class HeaderTruncatedError(DecisionEngineError):
    code = "decision_header_truncated"


class BoundedHeader(io.BytesIO):
    def __init__(self, data: bytes) -> None:
        super().__init__(data)
        self.length = len(data)

    def read(self, size: int = -1) -> bytes:
        if size >= 0 and self.tell() + size > self.length:
            raise HeaderTruncatedError("the downloaded GGUF header prefix is too short")
        return super().read(size)

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        position = super().seek(offset, whence)
        if position > self.length:
            raise HeaderTruncatedError("the downloaded GGUF header prefix is too short")
        return position


def _read_pointer(path: Path) -> dict:
    try:
        pointer = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise DecisionArgsAuthoringError(
            f"{path}: cannot read the pointer; check that it exists and is readable",
            context={"pointer_path": str(path)},
        ) from exc
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise DecisionArgsAuthoringError(
            f"{path}: the pointer must contain valid UTF-8 JSON",
            context={"pointer_path": str(path)},
        ) from exc
    if not isinstance(pointer, dict):
        raise DecisionArgsAuthoringError(f"{path}: the pointer must be a JSON object")
    return pointer


def _is_decision_pointer(pointer: dict) -> bool:
    return (
        pointer.get("task") == "decision"
        and pointer.get("engine") == "llamacpp-engine"
        and pointer.get("format") == "gguf"
    )


def decision_pointers(paths: list[Path]) -> list[tuple[Path, dict]]:
    explicit = bool(paths)
    candidates = paths or sorted((ROOT / "recipes").glob("*/conda-model*.json"))
    selected = []
    for path in dict.fromkeys(candidates):
        pointer = _read_pointer(path)
        if not _is_decision_pointer(pointer):
            if explicit:
                raise DecisionArgsAuthoringError(
                    f"{path}: expected a decision/llamacpp-engine/gguf pointer"
                )
            continue
        if path.is_symlink():
            raise DecisionArgsAuthoringError(f"{path}: pointer must not be a symlink")
        try:
            validate_pointer(pointer)
        except PointerValidationError as exc:
            raise DecisionArgsAuthoringError(
                f"{path}: invalid pointer: {exc.message}; fix it before reading its header",
                context={"pointer_path": str(path)},
            ) from exc
        files = pointer["files"]
        if len(files) != 1 or not files[0]["filename"].lower().endswith(".gguf"):
            raise DecisionArgsAuthoringError(
                f"{path}: expected exactly one pinned GGUF file"
            )
        selected.append((path, pointer))
    if not selected:
        raise DecisionArgsAuthoringError(
            "no decision/llamacpp-engine/gguf pointers found"
        )
    return selected


def _download_header(file: dict, bound: int) -> tuple[bytes, int]:
    limit = min(bound, file["size_bytes"])
    request = urllib.request.Request(
        file["source_url"],
        headers={
            "Range": f"bytes=0-{limit - 1}",
            "Accept-Encoding": "identity",
            "User-Agent": "conda-model-decision-engine-args",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT) as response:
            encoding = response.headers.get("Content-Encoding", "identity").lower()
            if encoding != "identity":
                raise DecisionArgsAuthoringError(
                    "server returned an encoded GGUF header; it must honor Accept-Encoding: identity"
                )
            if response.status == 206:
                content_range = response.headers.get("Content-Range", "")
                match = _CONTENT_RANGE.fullmatch(content_range)
                if match is None or tuple(map(int, match.groups())) != (
                    0,
                    limit - 1,
                    file["size_bytes"],
                ):
                    raise DecisionArgsAuthoringError(
                        "server returned an invalid Content-Range or a different file size; "
                        "verify the pinned source and retry"
                    )
            elif response.status != 200:
                raise DecisionArgsAuthoringError(
                    f"server returned HTTP {response.status}; expected 206 or a bounded 200 response"
                )
            content_length = response.headers.get("Content-Length")
            expected_length = limit if response.status == 206 else file["size_bytes"]
            if content_length is not None and (
                not content_length.isascii()
                or not content_length.isdecimal()
                or int(content_length) != expected_length
            ):
                raise DecisionArgsAuthoringError(
                    "server returned an inconsistent Content-Length; verify the pinned source and retry"
                )
            data = response.read(limit + 1)
            if response.status == 206 and len(data) != limit:
                raise DecisionArgsAuthoringError(
                    "server returned an incomplete or oversized GGUF range; retry the header request"
                )
            if response.status == 200 and len(data) < limit:
                raise DecisionArgsAuthoringError(
                    "server returned an incomplete GGUF file prefix; retry the header request"
                )
            return data[:limit], len(data)
    except urllib.error.HTTPError as exc:
        exc.close()
        raise DecisionArgsAuthoringError(
            f"header request failed with HTTP {exc.code}; check access to the pinned source and retry",
            context={"http_status": exc.code},
        ) from exc
    except (urllib.error.URLError, OSError, http.client.HTTPException) as exc:
        raise DecisionArgsAuthoringError(
            "could not download the GGUF header; check network/TLS connectivity and retry"
        ) from exc


def read_remote_decision_info(file: dict) -> tuple[llama_server.DecisionModelInfo, int]:
    bound = INITIAL_HEADER_BYTES
    downloaded = 0
    while True:
        data, count = _download_header(file, bound)
        downloaded += count
        try:
            with BoundedHeader(data) as header:
                info = llama_server.read_decision_header(header)
            return info, downloaded
        except HeaderTruncatedError as exc:
            if bound >= MAX_HEADER_BYTES or len(data) >= file["size_bytes"]:
                raise DecisionArgsAuthoringError(
                    f"GGUF metadata is truncated or exceeds the {MAX_HEADER_BYTES}-byte header limit; "
                    "verify the pinned file before increasing the limit"
                ) from exc
            bound = min(bound * 2, MAX_HEADER_BYTES)
        except DecisionEngineError as exc:
            raise DecisionArgsAuthoringError(
                f"cannot parse the GGUF header: {exc.message}; verify the pinned GGUF source"
            ) from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--write", action="store_true", help="populate header-derived engine_args"
    )
    mode.add_argument(
        "--check",
        action="store_true",
        help="fail if engine_args differ from the header",
    )
    parser.add_argument(
        "pointers",
        nargs="*",
        type=Path,
        help="pointer paths (default: recipe discovery)",
    )
    args = parser.parse_args(argv)
    try:
        results = []
        for path, pointer in decision_pointers(args.pointers):
            try:
                info, downloaded = read_remote_decision_info(pointer["files"][0])
                expected = llama_server.recommended_decision_args(info)
            except (DecisionArgsAuthoringError, DecisionEngineError) as exc:
                raise DecisionArgsAuthoringError(
                    f"{path}: {exc.message}", context={"pointer_path": str(path)}
                ) from exc
            results.append((path, pointer, info, expected, downloaded))
        drift = 0
        for path, pointer, info, expected, downloaded in results:
            matches = pointer.get("engine_args") == expected
            if args.write:
                status = "unchanged" if matches else "wrote"
                if not matches:
                    pointer["engine_args"] = expected
                    try:
                        path.write_text(
                            json.dumps(pointer, indent=2) + "\n", encoding="utf-8"
                        )
                    except OSError as exc:
                        raise DecisionArgsAuthoringError(
                            f"{path}: cannot write engine_args; check directory and file permissions",
                            context={"pointer_path": str(path)},
                        ) from exc
            else:
                status = "ok" if matches else "drift"
                drift += not matches
            print(
                f"{status} {path}: info={json.dumps(info._asdict())} "
                f"engine_args={json.dumps(expected)} downloaded_header_bytes={downloaded}"
            )
            if not args.write and not matches:
                print(f"  stored engine_args={json.dumps(pointer.get('engine_args'))}")
        print(
            f"{len(results)} pointers; downloaded_header_bytes_total="
            f"{sum(result[4] for result in results)}"
        )
        if drift:
            print(
                f"decision_engine_args: {drift} pointer(s) drifted; rerun with --write to update engine_args",
                file=sys.stderr,
            )
            return 1
        return 0
    except DecisionArgsAuthoringError as exc:
        print(f"decision_engine_args: {exc.message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
