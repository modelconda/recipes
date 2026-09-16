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
    """Check each published format, its engine dependency, and its platform preference."""
    subdir = _host_subdir()
    builds = _channel_model_builds(channel, subdir)
    by_build = {b["build"]: b for b in builds}
    gguf_q4km = [b for b in builds if b["build"].startswith("gguf_q4km_")]
    gguf_q80 = [b for b in builds if b["build"].startswith("gguf_q80_")]
    mlx = [b for b in builds if b["build"].startswith("mlx_4bit_")]
    assert len(gguf_q4km) == 1, builds
    assert len(gguf_q80) == 1, builds
    # Canonical quant names retain underscores only inside their pointers.
    assert not any("q4_k_m" in b or "q8_0" in b for b in by_build), builds
    for b in (*gguf_q4km, *gguf_q80):
        assert "llamacpp-engine 0.3.0 h4" in b["depends"], b
    assert gguf_q4km[0]["build_number"] == gguf_q80[0]["build_number"] + 100, builds
    if subdir == "osx-arm64":
        assert len(mlx) == 1, builds
        assert "mlx-engine 0.20.0 h3" in mlx[0]["depends"], mlx
        assert mlx[0]["build_number"] >= 1000, mlx
        assert gguf_q4km[0]["build_number"] < 1000, gguf_q4km
    else:
        assert not mlx, builds
        assert gguf_q4km[0]["build_number"] >= 1000, gguf_q4km


def _dry_run_link_records(
    conda: str,
    channel: Path,
    *specs: str,
    python: str = "3.13",
    solver: str = "libmamba",
    env: dict[str, str] | None = None,
) -> dict[str, dict]:
    """Return planned package records for a new environment without installing."""
    with tempfile.TemporaryDirectory(prefix="conda-model-solve-") as temporary:
        result = subprocess.run(
            [
                conda,
                "create",
                "--dry-run",
                "--json",
                "--solver",
                solver,
                "--prefix",
                str(Path(temporary) / "env"),
                "--override-channels",
                "-c",
                channel.as_uri(),
                "-c",
                DEFAULTS,
                f"python={python}",
                *specs,
            ],
            cwd=ROOT,
            env={**os.environ, **(env or {})},
            check=True,
            capture_output=True,
            text=True,
        )
    plan = json.loads(result.stdout)
    link = plan.get("actions", {}).get("LINK", [])
    return {record["name"]: record for record in link}


def _solve_fails(
    conda: str,
    channel: Path,
    *specs: str,
    reason: str,
    python: str = "3.13",
    solver: str = "libmamba",
    env: dict[str, str] | None = None,
) -> bool:
    """Check that solving fails for the expected package requirement."""
    try:
        _dry_run_link_records(
            conda, channel, *specs, python=python, solver=solver, env=env
        )
    except subprocess.CalledProcessError as exc:
        try:
            error = json.loads(exc.stdout)
        except (json.JSONDecodeError, TypeError):
            raise exc from None
        if not isinstance(error, dict) or error.get("exception_name") not in (
            "UnsatisfiableError",
            "LibMambaUnsatisfiableError",
            "PackagesNotFoundError",
            "PackagesNotFoundInChannelsError",
        ):
            raise
        details = "\n".join(
            value
            for field in ("message", "error")
            if isinstance(value := error.get(field), str)
        )
        if reason not in details:
            raise
        return True
    return False


def _assert_format_mutex(
    conda: str,
    channel: Path,
    *,
    python: str = "3.13",
    solver: str = "libmamba",
) -> None:
    """Check that models agree on their format and reject conflicting explicit pins."""
    subdir = _host_subdir()

    # Case 1/2: bare defaults co-install and share ONE model-format build. On osx-arm64 qwen's
    # default is mlx, but gemma is gguf-only, so the solver drops qwen from its mlx default to gguf
    # to satisfy the single model-format package -- the mutex (agreement) beats the build-number
    # default (preference).
    plan = _dry_run_link_records(
        conda, channel, "qwen2.5-0.5b", "gemma-2-2b", python=python, solver=solver
    )
    formats = [r for r in plan.values() if r["name"] == "model-format"]
    assert len(formats) == 1, plan
    mutex_build = formats[0].get("build_string") or formats[0].get("build", "")
    assert mutex_build == "gguf", formats
    qwen_build = plan["qwen2.5-0.5b"].get("build_string") or plan["qwen2.5-0.5b"].get(
        "build", ""
    )
    gemma_build = plan["gemma-2-2b"].get("build_string") or plan["gemma-2-2b"].get(
        "build", ""
    )
    assert qwen_build.startswith("gguf_q4km_"), plan["qwen2.5-0.5b"]
    assert gemma_build.startswith("gguf_q4km_"), plan["gemma-2-2b"]

    # Case 3: qwen PINNED to mlx wants model-format mlx while gemma needs model-format gguf -- the
    # single model-format package cannot satisfy both, so the solve is UNSAT. A hard pin, unlike the
    # soft default in case 1, cannot be relaxed. (Only meaningful on osx-arm64, where an mlx build
    # exists at all.)
    if subdir == "osx-arm64":
        assert _solve_fails(
            conda,
            channel,
            "qwen2.5-0.5b[build=mlx_*]",
            "gemma-2-2b",
            # Classic can report a shared runtime in the conflict explanation.
            # Both individual model selections have succeeded above.
            reason="qwen2.5-0.5b" if solver == "classic" else "model-format",
            python=python,
            solver=solver,
        ), "expected UNSAT for mlx-pinned qwen alongside gguf-only gemma"

    # Case 4: an env-wide `model-format=*=gguf` force resolves both models to gguf.
    forced = _dry_run_link_records(
        conda,
        channel,
        "qwen2.5-0.5b",
        "gemma-2-2b",
        "model-format=*=gguf",
        python=python,
        solver=solver,
    )
    forced_qwen = forced["qwen2.5-0.5b"].get("build_string") or forced[
        "qwen2.5-0.5b"
    ].get("build", "")
    forced_gemma = forced["gemma-2-2b"].get("build_string") or forced["gemma-2-2b"].get(
        "build", ""
    )
    assert forced_qwen.startswith("gguf_q4km_"), forced["qwen2.5-0.5b"]
    assert forced_gemma.startswith("gguf_q4km_"), forced["gemma-2-2b"]

    _assert_installed_format_mutex(conda, channel, python=python, solver=solver)


def _assert_installed_format_mutex(
    conda: str,
    channel: Path,
    *,
    python: str,
    solver: str,
) -> None:
    """Adding Gemma must adjust an installed Qwen without bypassing explicit pins."""
    with tempfile.TemporaryDirectory(
        prefix="conda-model-installed-mutex-"
    ) as temporary:
        prefix = Path(temporary) / "env"
        env = {
            **os.environ,
            "CONDA_MODEL_NO_PREFETCH": "1",
            "CONDA_MODEL_CACHE": str(Path(temporary) / "model-cache"),
        }
        options = [
            "--prefix",
            str(prefix),
            "--solver",
            solver,
            "--override-channels",
            "-c",
            channel.as_uri(),
            "-c",
            DEFAULTS,
        ]
        _run(
            [conda, "create", "--yes", *options, f"python={python}", "qwen2.5-0.5b"],
            env,
        )
        records = list((prefix / "conda-meta").glob("qwen2.5-0.5b-[0-9]*.json"))
        assert len(records) == 1, records
        qwen = json.loads(records[0].read_text(encoding="utf-8"))
        default = "mlx_4bit_" if _host_subdir() == "osx-arm64" else "gguf_q4km_"
        assert qwen["build"].startswith(default), qwen

        _run([conda, "install", "--yes", *options, "gemma-2-2b"], env)
        for name, expected in (
            ("qwen2.5-0.5b", "gguf_q4km_"),
            ("gemma-2-2b", "gguf_q4km_"),
            ("model-format", "gguf"),
        ):
            records = list((prefix / "conda-meta").glob(f"{name}-[0-9]*.json"))
            assert len(records) == 1, records
            record = json.loads(records[0].read_text(encoding="utf-8"))
            assert record["build"].startswith(expected), record

        if _host_subdir() == "osx-arm64":
            result = subprocess.run(
                [
                    conda,
                    "install",
                    "--dry-run",
                    "--json",
                    *options,
                    "qwen2.5-0.5b[build=mlx_*]",
                    "gemma-2-2b=1.0.0",
                ],
                cwd=ROOT,
                env=env,
                check=False,
                capture_output=True,
                text=True,
            )
            assert result.returncode != 0, result.stdout
            error = json.loads(result.stdout)
            assert error.get("exception_name") in (
                "UnsatisfiableError",
                "LibMambaUnsatisfiableError",
            ), error
            reason = "qwen2.5-0.5b" if solver == "classic" else "model-format"
            assert reason in "\n".join(
                str(error.get(field, "")) for field in ("message", "error")
            ), error


def _assert_platform_default(
    conda: str,
    channel: Path,
    *,
    python: str = "3.13",
    solver: str = "libmamba",
) -> None:
    """Check format and quant preferences, selections, and unavailable combinations."""
    subdir = _host_subdir()
    default = _dry_run_link_records(
        conda, channel, "qwen2.5-0.5b", python=python, solver=solver
    )["qwen2.5-0.5b"]
    build = default.get("build_string") or default.get("build", "")
    if subdir == "osx-arm64":
        assert build.startswith("mlx_4bit_"), default
        assert default["build_number"] >= 1000, default
        override = _dry_run_link_records(
            conda, channel, "qwen2.5-0.5b[build=gguf_*]", python=python, solver=solver
        )["qwen2.5-0.5b"]
        override_build = override.get("build_string") or override.get("build", "")
        assert override_build.startswith("gguf_q4km_"), override
    else:
        assert build.startswith("gguf_q4km_"), default
        assert default["build_number"] >= 1000, default

    for glob, prefix in (
        ("qwen2.5-0.5b[build=gguf_q4km_*]", "gguf_q4km_"),
        ("qwen2.5-0.5b[build=gguf_q80_*]", "gguf_q80_"),
    ):
        rec = _dry_run_link_records(conda, channel, glob, python=python, solver=solver)[
            "qwen2.5-0.5b"
        ]
        rec_build = rec.get("build_string") or rec.get("build", "")
        assert rec_build.startswith(prefix), (glob, rec)

    unavailable = ["gguf_4bit_*", "mlx_q4km_*", "mlx_q80_*"]
    if subdir != "osx-arm64":
        unavailable.append("mlx_4bit_*")
    for build_glob in unavailable:
        spec = f"qwen2.5-0.5b[build={build_glob}]"
        assert _solve_fails(
            conda,
            channel,
            spec,
            reason=build_glob,
            python=python,
            solver=solver,
        ), spec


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


def _diagnose_llama_cli(conda: str, prefix: Path) -> None:
    """Inspect only files in the failing test prefix on macOS."""
    import fcntl

    def relative_path(path: Path) -> str:
        resolved = path.resolve()
        if resolved.is_relative_to(prefix.resolve()):
            return str(resolved.relative_to(prefix.resolve()))
        return "<outside test prefix>"

    for name in ("llama.cpp", "libllama"):
        for path in (prefix / "conda-meta").glob(f"{name}-*.json"):
            record = json.loads(path.read_text())
            print(
                "llama package:",
                {key: record.get(key) for key in ("name", "version", "build")},
                "link type:",
                record.get("link", {}).get("type"),
                flush=True,
            )
    paths = [
        prefix / "bin/llama-cli",
        prefix / "lib/libllama-cli-impl.dylib",
        prefix / "lib/libllama-common.0.dylib",
    ]
    paths.extend(sorted((prefix / "lib").glob("libllama-common.0.*.dylib")))
    for path in paths:
        details: dict[str, object] = {
            "path": str(path.relative_to(prefix)),
            "exists": path.exists(),
            "symlink": path.is_symlink(),
            "resolved": relative_path(path),
        }
        if path.exists():
            stat = path.stat()
            details.update(device=stat.st_dev, inode=stat.st_ino, nlink=stat.st_nlink)
            with path.open("rb") as stream:
                # Darwin F_GETPATH returns the kernel's path for this descriptor.
                fd_path = fcntl.fcntl(stream.fileno(), 50, bytes(1024))
            details["fd_path"] = relative_path(
                Path(os.fsdecode(fd_path.split(bytes(1), 1)[0]))
            )
        print("llama file:", json.dumps(details), flush=True)
    _in_prefix(
        conda,
        prefix,
        "python",
        "-c",
        "from pathlib import Path; import shutil, sys; "
        "print('Activated llama-cli in test prefix:', "
        "Path(shutil.which('llama-cli') or '').resolve().is_relative_to("
        "Path(sys.prefix).resolve()), flush=True)",
    )
    print("Checking absolute test-prefix llama-cli:", flush=True)
    _run([str(prefix / "bin/llama-cli"), "--version"])


def _assert_llama_cli_version(conda: str, prefix: Path) -> None:
    try:
        _in_prefix(conda, prefix, "llama-cli", "--version")
    except subprocess.CalledProcessError:
        if sys.platform == "darwin":
            try:
                _diagnose_llama_cli(conda, prefix)
            except Exception as error:
                print("llama diagnostics failed:", type(error).__name__, flush=True)
        raise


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
    _assert_platform_default(conda, channel, python=args.python, solver=args.solver)
    _assert_format_mutex(conda, channel, python=args.python, solver=args.solver)

    with tempfile.TemporaryDirectory(prefix="conda-model-recipes-") as temporary:
        prefix = Path(temporary) / "env"
        env = os.environ.copy()
        env["CONDA_MODEL_NO_PREFETCH"] = "1"
        env["CONDA_MODEL_CACHE"] = str(Path(temporary) / "model-cache")
        # The installed conda needs the creator's cached repodata for --offline.
        info = subprocess.run(
            [conda, "info", "--json"], check=True, capture_output=True, text=True
        )
        env["CONDA_PKGS_DIRS"] = ",".join(json.loads(info.stdout)["pkgs_dirs"])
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

        # Exclude the separately packaged weights record.
        records = list((prefix / "conda-meta").glob("qwen2.5-0.5b-[0-9]*.json"))
        assert len(records) == 1, records
        record = json.loads(records[0].read_text(encoding="utf-8"))
        expected_gguf_number = 108 if _host_subdir() == "osx-arm64" else 1108
        assert record["build_number"] == expected_gguf_number, record
        assert record["build"].startswith("gguf_q4km_"), record["build"]
        assert "q4_k_m" not in record["build"], record["build"]
        assert "llamacpp-engine 0.3.0 h4" in record["depends"]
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
        assert app_record["build_number"] == 5
        assert "conda-model-runtime 0.1.0 py_4" in app_record["depends"]
        assert "qwen2.5-0.5b 1.0.0 gguf_q4km_*" in app_record["depends"]

        for package, expected_build_number in (
            ("conda-model-runtime", 4),
            ("conda-model-plugin", 5),
            ("llamacpp-engine", 4),
        ):
            package_records = list((prefix / "conda-meta").glob(f"{package}-*.json"))
            assert len(package_records) == 1, package_records
            package_record = json.loads(package_records[0].read_text(encoding="utf-8"))
            assert package_record["build_number"] == expected_build_number, (
                package_record
            )
            if package == "conda-model-plugin":
                assert "conda-model-runtime 0.1.0 py_4" in package_record["depends"]
            if package == "llamacpp-engine":
                assert "conda-model-runtime 0.1.0 py_4" in package_record["depends"]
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
            assert weight_record["build_number"] == 3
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
        installed_records = {
            path.name for path in (prefix / "conda-meta").glob("*.json")
        }
        interpreter = prefix / ("python.exe" if os.name == "nt" else "bin/python")
        dry_run = subprocess.run(
            [
                str(interpreter),
                "-m",
                "conda",
                "model",
                "install",
                "gemma-2-2b",
                "--format",
                "GGUF",
                "--engine",
                "llamacpp",
                "--prefix",
                str(prefix),
                "--dry-run",
                "--json",
                "--offline",
                "--solver",
                args.solver,
                "--override-channels",
                "-c",
                channel.as_uri(),
                "-c",
                DEFAULTS,
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert dry_run.returncode == 0, (dry_run.stdout, dry_run.stderr)
        plan = json.loads(dry_run.stdout)
        assert plan["success"] is True, plan
        assert any(
            record["name"] == "gemma-2-2b" for record in plan["actions"]["LINK"]
        ), plan
        assert installed_records == {
            path.name for path in (prefix / "conda-meta").glob("*.json")
        }
        assert not (prefix / "share/conda-model/gemma-2-2b").exists()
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
        _assert_llama_cli_version(conda, prefix)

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
