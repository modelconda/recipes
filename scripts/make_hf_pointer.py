#!/usr/bin/env python3
"""Generate a schema-v2 ``conda-model.json`` pointer from a pinned Hugging Face revision.

The pointer pins every file by sha256 and size. For LFS files these come from the Hub tree API
(``/api/models/<repo>/tree/<rev>`` reports ``lfs.oid``, the sha256 of the content). Small non-LFS
files carry only a git blob id there, so they are downloaded from the pinned revision and hashed
locally. The result is validated with ``conda_model_runtime.ensure.validate_pointer`` before it is
written, so a pointer this script emits is one the runtime accepts.

    python scripts/make_hf_pointer.py \\
        --repo Qwen/Qwen2.5-0.5B-Instruct --revision <40-char-commit> \\
        --model-id qwen2.5-0.5b --format safetensors --quant bf16 \\
        --engine airllm-engine --license Apache-2.0 \\
        --output recipes/qwen2.5-0.5b/conda-model-safetensors-bf16.json

Weight files (``*.safetensors``) are listed first, so ``files[0]`` -- the file whose digest feeds
the recipe's build-string content token -- is always a weight shard.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "runtime"))

from conda_model_runtime.ensure import validate_pointer  # noqa: E402
from conda_model_runtime.exceptions import PointerValidationError  # noqa: E402

HF = "https://huggingface.co"
DEFAULT_EXCLUDE = (".gitattributes", "*.md", "LICENSE*", "*.png", "*.jpg")
_REVISION = re.compile(r"[0-9a-f]{40}")
_CHUNK = 1024 * 1024


class PointerGenerationError(Exception):
    """A pointer could not be generated from the requested Hub revision."""


def _get(url: str, attempts: int = 5):
    """Open ``url``, retrying transient Hub 5xx responses with a short backoff."""
    request = urllib.request.Request(url, headers={"User-Agent": "conda-model-pointer"})
    for attempt in range(attempts):
        try:
            return urllib.request.urlopen(request, timeout=60)
        except urllib.error.HTTPError as exc:
            if exc.code < 500 or attempt == attempts - 1:
                raise PointerGenerationError(
                    f"GET {url} failed: HTTP {exc.code}"
                ) from exc
        except urllib.error.URLError as exc:
            if attempt == attempts - 1:
                raise PointerGenerationError(f"GET {url} failed: {exc.reason}") from exc
        time.sleep(2**attempt)
    raise PointerGenerationError(f"GET {url} failed")


def _tree(repo: str, revision: str) -> list[dict]:
    with _get(f"{HF}/api/models/{repo}/tree/{revision}") as response:
        entries = json.load(response)
    if not isinstance(entries, list):
        raise PointerGenerationError(f"unexpected tree response for {repo}@{revision}")
    return [entry for entry in entries if entry.get("type") == "file"]


def _hash_download(url: str) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with _get(url) as response:
        while chunk := response.read(_CHUNK):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _excluded(path: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatch(path, pattern) for pattern in patterns)


def build_pointer(args: argparse.Namespace) -> dict:
    if not _REVISION.fullmatch(args.revision):
        raise PointerGenerationError(
            "--revision must be a lowercase 40-character commit"
        )
    exclude = DEFAULT_EXCLUDE + tuple(args.exclude or ())
    entries = [
        e for e in _tree(args.repo, args.revision) if not _excluded(e["path"], exclude)
    ]
    nested = [e["path"] for e in entries if "/" in e["path"]]
    if nested:
        raise PointerGenerationError(
            f"nested repository files are not supported by the pointer contract: {nested}"
        )
    code = [e["path"] for e in entries if e["path"].lower().endswith(".py")]
    if code:
        # AirLLM and transformers may load bundled code with trust_remote_code; never pin it.
        raise PointerGenerationError(
            f"repository ships Python files, refusing to pin: {code}"
        )
    entries.sort(key=lambda e: (not e["path"].endswith(".safetensors"), e["path"]))

    files = []
    for entry in entries:
        filename = entry["path"]
        url = f"{HF}/{args.repo}/resolve/{args.revision}/{filename}"
        lfs = entry.get("lfs")
        if lfs:
            sha256, size = lfs["oid"], lfs["size"]
        else:
            print(f"hashing {filename} ...", file=sys.stderr)
            sha256, size = _hash_download(url)
            if size != entry.get("size"):
                raise PointerGenerationError(
                    f"{filename}: downloaded {size} bytes, tree reports {entry.get('size')}"
                )
        files.append(
            {
                "filename": filename,
                "source_url": url,
                "source_sha256": sha256,
                "size_bytes": size,
            }
        )

    pointer = {
        "schema_version": 2,
        "model_id": args.model_id,
        "format": args.format,
        "quant": args.quant,
        "engine": args.engine,
        "task": args.task,
        "license": args.license,
        "source_revision": args.revision,
        "weights_subpath": files[0]["filename"] if len(files) == 1 else "",
        "files": files,
    }
    try:
        return validate_pointer(pointer)
    except PointerValidationError as exc:
        raise PointerGenerationError(f"generated pointer is invalid: {exc}") from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--format", required=True)
    parser.add_argument("--quant", required=True)
    parser.add_argument("--engine", required=True)
    parser.add_argument("--license", required=True)
    parser.add_argument("--task", default="text-generation")
    parser.add_argument(
        "--exclude", action="append", metavar="GLOB", help="additional files to omit"
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        pointer = build_pointer(args)
    except PointerGenerationError as exc:
        print(f"make_hf_pointer: {exc}", file=sys.stderr)
        return 1
    args.output.write_text(json.dumps(pointer, indent=2) + "\n", encoding="utf-8")
    total = sum(f["size_bytes"] for f in pointer["files"])
    print(f"wrote {args.output} ({len(pointer['files'])} files, {total} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
