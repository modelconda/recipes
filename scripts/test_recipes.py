#!/usr/bin/env python3
"""Exercise the recipe-built packages from a clean local environment."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
DEFAULTS = "https://repo.anaconda.com/pkgs/main"


def _host_subdir() -> str:
    """The conda subdir of the build host (matches where an arch package lands in the channel)."""
    import platform

    machine = platform.machine().lower()
    if sys.platform == "darwin":
        return "osx-arm64" if machine in ("arm64", "aarch64") else "osx-64"
    if sys.platform.startswith("win"):
        return "win-64"
    return "linux-aarch64" if machine in ("arm64", "aarch64") else "linux-64"


def _channel_model_builds(
    channel: Path, subdir: str, name: str = "qwen2.5-0.5b"
) -> list[dict]:
    """Return the repodata records for every build of `name` in the channel's subdir."""
    repodata = json.loads(
        (channel / subdir / "repodata.json").read_text(encoding="utf-8")
    )
    out: list[dict] = []
    for section in ("packages", "packages.conda"):
        for meta in repodata.get(section, {}).values():
            if meta.get("name") == name and meta.get("version") == "1.0.0":
                out.append(meta)
    return out


def _assert_format_variants(channel: Path) -> None:
    """The bare qwen2.5-0.5b publishes a gguf build everywhere and an mlx build only on osx-arm64;
    each carries the format-appropriate engine in its depends (see the {format}_{quant}_{hash}
    build-string schema). The platform-default format also carries the +1000 build-number tier so a
    bare install lands on it; the non-default format stays below the tier boundary."""
    subdir = _host_subdir()
    builds = _channel_model_builds(channel, subdir)
    gguf = [b for b in builds if b["build"].startswith("gguf_q4km_")]
    mlx = [b for b in builds if b["build"].startswith("mlx_4bit_")]
    assert len(gguf) == 1, builds
    assert any("llamacpp-engine 0.3.0 h3" in b["depends"] for b in gguf), gguf
    if subdir == "osx-arm64":
        assert len(mlx) == 1, builds
        assert any("mlx-engine 0.20.0 h2" in b["depends"] for b in mlx), mlx
        # mlx is the osx-arm64 default -> it carries the tier; gguf stays below it.
        assert mlx[0]["build_number"] >= 1000, mlx
        assert gguf[0]["build_number"] < 1000, gguf
    else:
        assert not mlx, builds
        # gguf is the default everywhere else -> it carries the tier.
        assert gguf[0]["build_number"] >= 1000, gguf


def _dry_run_link_records(conda: str, channel: Path, *specs: str) -> dict[str, dict]:
    """Solve `specs` against the recipe channel + defaults WITHOUT installing; return the planned
    LINK records keyed by package name (each has name/version/build_string/build_number)."""
    result = subprocess.run(
        [
            conda,
            "create",
            "--dry-run",
            "--json",
            "--prefix",
            str(ROOT / ".cm-dry-run-prefix"),
            "--override-channels",
            "-c",
            channel.as_uri(),
            "-c",
            DEFAULTS,
            "python=3.13",
            *specs,
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    plan = json.loads(result.stdout)
    link = plan.get("actions", {}).get("LINK", [])
    return {record["name"]: record for record in link}


def _assert_platform_default(conda: str, channel: Path) -> None:
    """A bare `conda install qwen2.5-0.5b` must default to the platform's format via build number:
    mlx on osx-arm64, gguf elsewhere. An explicit build bracket still overrides the default."""
    subdir = _host_subdir()
    default = _dry_run_link_records(conda, channel, "qwen2.5-0.5b")["qwen2.5-0.5b"]
    build = default.get("build_string") or default.get("build", "")
    if subdir == "osx-arm64":
        assert build.startswith("mlx_4bit_"), default
        assert default["build_number"] >= 1000, default
        # Explicit bracket overrides the numeric default back to gguf.
        override = _dry_run_link_records(conda, channel, "qwen2.5-0.5b[build=gguf_*]")[
            "qwen2.5-0.5b"
        ]
        override_build = override.get("build_string") or override.get("build", "")
        assert override_build.startswith("gguf_q4km_"), override
    else:
        assert build.startswith("gguf_q4km_"), default
        assert default["build_number"] >= 1000, default


def _run(command: list[str], env: dict[str, str] | None = None) -> None:
    subprocess.run(command, cwd=ROOT, check=True, env=env)


def _in_prefix(
    conda: str,
    prefix: Path,
    *command: str,
    env: dict[str, str] | None = None,
) -> None:
    _run(
        [
            conda,
            "run",
            "--prefix",
            str(prefix),
            "--no-capture-output",
            *command,
        ],
        env,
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
    parser.add_argument(
        "--include-model-weights",
        action="store_true",
        help="install and test the optional package-owned Qwen GGUF",
    )
    parser.add_argument("--solver", choices=("classic", "libmamba"), default="libmamba")
    args = parser.parse_args(argv)
    channel = args.channel.resolve()
    conda = shutil.which("conda")
    if not conda:
        raise RuntimeError("conda is required to test recipes")

    _assert_format_variants(channel)
    _assert_platform_default(conda, channel)

    with tempfile.TemporaryDirectory(prefix="conda-model-recipes-") as temporary:
        prefix = Path(temporary) / "env"
        env = os.environ.copy()
        env["CONDA_MODEL_NO_PREFETCH"] = "1"
        env["CONDA_MODEL_CACHE"] = str(Path(temporary) / "model-cache")
        packages = ["conda-model-plugin", "doc-summarizer"]
        if args.include_model_weights:
            packages.append("qwen2.5-0.5b-weights")
        _run(
            [
                conda,
                "create",
                "--prefix",
                str(prefix),
                "--yes",
                "--solver",
                args.solver,
                "--override-channels",
                "-c",
                channel.as_uri(),
                "-c",
                DEFAULTS,
                f"python={args.python}",
                *packages,
            ],
            env,
        )

        # The bare model package name is `qwen2.5-0.5b`; the `-[0-9]` guard excludes the
        # `qwen2.5-0.5b-weights` record (whose next char is a letter).
        records = list((prefix / "conda-meta").glob("qwen2.5-0.5b-[0-9]*.json"))
        assert len(records) == 1, records
        record = json.loads(records[0].read_text(encoding="utf-8"))
        # doc-summarizer pins the gguf build; its build number carries the platform tier -- 0 on
        # osx-arm64 (mlx is the default there) and +1000 everywhere else (gguf is the default).
        expected_gguf_number = 6 if _host_subdir() == "osx-arm64" else 1006
        assert record["build_number"] == expected_gguf_number, record
        # Build-string schema {format}_{quant}_{hash}: the `gguf_q4km_` prefix is contractual
        # (globs match it) and the quant token strips underscores (q4_k_m -> q4km) while the
        # pointer keeps the canonical value.
        assert record["build"].startswith("gguf_q4km_"), record["build"]
        assert "q4_k_m" not in record["build"], record["build"]
        assert "llamacpp-engine 0.3.0 h3" in record["depends"]
        files = record["files"]
        pointers = [path for path in files if path.endswith("/conda-model.json")]
        assert pointers == ["share/conda-model/qwen2.5-0.5b/conda-model.json"]
        assert not any(path.lower().endswith(".gguf") for path in files)
        expected_hook = (
            "Scripts/.qwen2.5-0.5b-pre-unlink.bat"
            if os.name == "nt"
            else "bin/.qwen2.5-0.5b-pre-unlink.sh"
        )
        assert expected_hook in files

        app_records = list((prefix / "conda-meta").glob("doc-summarizer-*.json"))
        assert len(app_records) == 1, app_records
        app_record = json.loads(app_records[0].read_text(encoding="utf-8"))
        assert app_record["version"] == "2.1.0"
        assert app_record["build_number"] == 3
        assert "conda-model-runtime 0.1.0 py_3" in app_record["depends"]
        assert "qwen2.5-0.5b 1.0.0 gguf_q4km_*" in app_record["depends"]

        for package, expected_build_number in (
            ("conda-model-runtime", 3),
            ("conda-model-plugin", 3),
            ("llamacpp-engine", 3),
        ):
            package_records = list((prefix / "conda-meta").glob(f"{package}-*.json"))
            assert len(package_records) == 1, package_records
            package_record = json.loads(package_records[0].read_text(encoding="utf-8"))
            assert package_record["build_number"] == expected_build_number, (
                package_record
            )
            if package == "conda-model-plugin":
                assert "conda-model-runtime 0.1.0 py_3" in package_record["depends"]
            if package == "llamacpp-engine":
                assert "conda-model-runtime 0.1.0 py_3" in package_record["depends"]
            if package == "conda-model-runtime":
                command_files = {
                    PurePosixPath(path.replace("\\", "/")).name
                    for path in package_record["files"]
                }
                assert command_files & {"cm", "cm.exe", "cm-script.py"}
                assert not command_files & {
                    "conda-model",
                    "conda-model.exe",
                    "conda-model-script.py",
                }

        command_dir = prefix / ("Scripts" if os.name == "nt" else "bin")
        cm = command_dir / ("cm.exe" if os.name == "nt" else "cm")
        assert cm.is_file()
        for old_name in ("conda-model", "conda-model.exe", "conda-model-script.py"):
            assert not (command_dir / old_name).exists()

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

        model = pointer.parent / "qwen2.5-0.5b-instruct-q4_k_m.gguf"
        if args.include_model_weights:
            weight_records = list(
                (prefix / "conda-meta").glob("qwen2.5-0.5b-weights-*.json")
            )
            assert len(weight_records) == 1, weight_records
            weight_record = json.loads(weight_records[0].read_text(encoding="utf-8"))
            assert weight_record["build_number"] == 2
            assert "qwen2.5-0.5b 1.0.0 gguf_q4km_74a4da8_*" in weight_record["depends"]
            relative_model = model.relative_to(prefix).as_posix()
            assert relative_model in {
                path.replace("\\", "/") for path in weight_record["files"]
            }
            assert model.stat().st_size == 491400032
            digest = hashlib.sha256()
            with model.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            assert (
                digest.hexdigest()
                == "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"
            )

            original_pointer = pointer.read_bytes()
            offline_pointer = json.loads(original_pointer)
            offline_pointer["files"][0]["source_url"] = (
                "https://127.0.0.1:9/unreachable"
            )
            pointer.write_text(
                json.dumps(offline_pointer, indent=2) + "\n", encoding="utf-8"
            )
            try:
                _in_prefix(
                    conda,
                    prefix,
                    "cm",
                    "fetch",
                    "qwen2.5-0.5b",
                    env=env,
                )
            finally:
                pointer.write_bytes(original_pointer)

            _python_in_prefix(
                prefix,
                "-m",
                "conda",
                "remove",
                "--prefix",
                str(prefix),
                "--yes",
                "--solver",
                args.solver,
                "--override-channels",
                "-c",
                channel.as_uri(),
                "-c",
                DEFAULTS,
                "qwen2.5-0.5b-weights",
            )
            assert not model.exists()
            assert pointer.is_file()
        else:
            assert not model.exists()

        _in_prefix(conda, prefix, "cm", "--help")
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
            "--solver",
            args.solver,
            "--override-channels",
            "-c",
            channel.as_uri(),
            "-c",
            DEFAULTS,
            "qwen2.5-0.5b",
        )
        assert not pointer.exists()
        assert not owned.exists()
        assert not receipts[0].exists()
        assert user_data.read_text(encoding="utf-8") == "keep"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
