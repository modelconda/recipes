#!/usr/bin/env python3
"""Exercise the recipe-built packages from a clean local environment."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULTS = "https://repo.anaconda.com/pkgs/main"


def _run(command: list[str], env: dict[str, str] | None = None) -> None:
    subprocess.run(command, cwd=ROOT, check=True, env=env)


def _in_prefix(conda: str, prefix: Path, *command: str) -> None:
    _run(
        [
            conda,
            "run",
            "--prefix",
            str(prefix),
            "--no-capture-output",
            *command,
        ]
    )


def _python_in_prefix(prefix: Path, *args: str) -> None:
    python = prefix / ("python.exe" if os.name == "nt" else "bin/python")
    _run([str(python), *args])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--channel",
        type=Path,
        default=ROOT / "channel",
        help="recipe-built local channel (default: ./channel)",
    )
    parser.add_argument(
        "--python",
        default="3.13",
        help="Python version for the clean test environment (default: 3.13)",
    )
    args = parser.parse_args(argv)
    channel = args.channel.resolve()
    conda = shutil.which("conda")
    if not conda:
        raise RuntimeError("conda is required to test recipes")

    with tempfile.TemporaryDirectory(prefix="conda-model-recipes-") as temporary:
        prefix = Path(temporary) / "env"
        env = os.environ.copy()
        env["CONDA_MODEL_NO_PREFETCH"] = "1"
        _run(
            [
                conda,
                "create",
                "--prefix",
                str(prefix),
                "--yes",
                "--override-channels",
                "-c",
                channel.as_uri(),
                "-c",
                DEFAULTS,
                f"python={args.python}",
                "conda-model-plugin",
                "doc-summarizer",
            ],
            env,
        )

        records = list((prefix / "conda-meta").glob("qwen2.5-0.5b-gguf-*.json"))
        assert len(records) == 1, records
        record = json.loads(records[0].read_text(encoding="utf-8"))
        assert record["build_number"] == 3
        files = record["files"]
        pointers = [path for path in files if path.endswith("/conda-model.json")]
        assert pointers == ["share/conda-model/qwen2.5-0.5b/conda-model.json"]
        assert not any(path.lower().endswith(".gguf") for path in files)
        expected_hook = (
            "Scripts/.qwen2.5-0.5b-gguf-pre-unlink.bat"
            if os.name == "nt"
            else "bin/.qwen2.5-0.5b-gguf-pre-unlink.sh"
        )
        assert expected_hook in files

        app_records = list((prefix / "conda-meta").glob("doc-summarizer-*.json"))
        assert len(app_records) == 1, app_records
        app_record = json.loads(app_records[0].read_text(encoding="utf-8"))
        assert app_record["version"] == "2.1.0"
        assert app_record["build_number"] == 1
        assert any(
            dependency.startswith("qwen2.5-0.5b-gguf ")
            for dependency in app_record["depends"]
        )

        for package, minimum in (
            ("conda-model-runtime", 1),
            ("conda-model-plugin", 1),
            ("llamacpp-engine", 1),
        ):
            package_records = list((prefix / "conda-meta").glob(f"{package}-*.json"))
            assert len(package_records) == 1, package_records
            package_record = json.loads(package_records[0].read_text(encoding="utf-8"))
            assert package_record["build_number"] >= minimum, package_record

        pointer = prefix / pointers[0]
        validation = """
import sys
from conda_model_runtime.ensure import load_pointer

pointer = load_pointer(sys.argv[1])
assert pointer["schema_version"] == 2
assert pointer["source_revision"] == "9217f5db79a29953eb74d5343926648285ec7e67"
assert f"/resolve/{pointer['source_revision']}/" in pointer["files"][0]["source_url"]
assert pointer["files"][0]["source_sha256"] == "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"
assert pointer["files"][0]["size_bytes"] == 491400032
"""
        _python_in_prefix(prefix, "-c", validation, str(pointer))
        _in_prefix(conda, prefix, "conda-model", "--help")
        _in_prefix(conda, prefix, "doc-summarizer", "--help")
        _python_in_prefix(prefix, "-m", "conda", "model", "--help")
        _python_in_prefix(
            prefix,
            "-m",
            "conda",
            "model",
            "info",
            "--prefix",
            str(prefix),
            "qwen2.5-0.5b",
        )
        _in_prefix(conda, prefix, "llama-cli", "--version")

        resolver = """
import sys
from conda_model_runtime.dispatch import _executable

assert _executable(sys.prefix, "llama-cli")
"""
        _python_in_prefix(prefix, "-c", resolver)

        lifecycle = """
import hashlib
import sys
from pathlib import Path
from conda_model_runtime.ensure import _write_ownership_receipt

model_dir = Path(sys.argv[1])
payload = b"runtime-owned"
(model_dir / "runtime-owned.bin").write_bytes(payload)
(model_dir / "user-data.txt").write_text("keep", encoding="utf-8")
_write_ownership_receipt(
    str(model_dir),
    "runtime-owned.bin",
    hashlib.sha256(payload).hexdigest(),
    len(payload),
)
"""
        model_dir = pointer.parent
        owned = model_dir / "runtime-owned.bin"
        user_data = model_dir / "user-data.txt"
        _python_in_prefix(prefix, "-c", lifecycle, str(model_dir))
        receipts = list(model_dir.glob(".conda-model-owned-*.json"))
        assert pointer.is_file()
        assert owned.read_bytes() == b"runtime-owned"
        assert len(receipts) == 1, receipts
        assert user_data.read_text(encoding="utf-8") == "keep"
        _python_in_prefix(
            prefix,
            "-m",
            "conda",
            "remove",
            "--prefix",
            str(prefix),
            "--yes",
            "qwen2.5-0.5b-gguf",
        )
        assert not pointer.exists()
        assert not owned.exists()
        assert not receipts[0].exists()
        assert user_data.read_text(encoding="utf-8") == "keep"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
