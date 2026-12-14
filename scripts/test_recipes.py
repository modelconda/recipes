#!/usr/bin/env python3
"""Exercise the recipe-built packages from a clean local environment.

Solver differences the tests account for:
- libmamba follows build numbers, so the +1000 build-number tier selects the
  default format (GGUF).
- classic weighs tracked features before build numbers -- MLX's NumPy
  dependency pulls in the `nomkl` feature, so classic picks MLX on osx-arm64 --
  and omits `constrains` from its conflict hints. Bare-install defaults
  therefore solve against full repodata (FULL_REPODATA) to neutralize the
  feature preference, and `_solve_fails` reasons are matched per-solver.
  Full repodata cannot neutralize a feature the default build itself needs: on
  osx-arm64 laya_f16's pytorch pulls `blas * openblas` (tracked `nomkl`), so a
  bare classic `laya-en-421m` there may resolve a featureless GGUF build.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
CHANNELS = {
    "main": "https://repo.anaconda.com/pkgs/main",
    "forge": "https://conda.anaconda.org/conda-forge",
}
LLAMA_CPP_VERSIONS = {"main": "0.6.0", "forge": "10751"}
ONNX_CUDA_PINS = {
    "main": "onnxruntime >=1.22.2,<2 *_cuda",
    "forge": "onnxruntime >=1.22.2,<2 *_cuda*",
}
ONNX_CUDA_GLOBS = {"main": "*_cuda", "forge": "*_cuda*"}
OUTPUT_DIRS = {"main": "channel", "forge": "channel-forge"}
# Set from --ecosystem in main() before any solve helpers run.
RUNTIME_CHANNEL = CHANNELS["main"]
ECOSYSTEM = "main"
# Full repodata so the classic solver's `nomkl` feature preference does not
# override the GGUF build-number tier on osx-arm64 (libmamba follows build
# numbers either way; classic weighs tracked features first).
FULL_REPODATA = {"CONDA_REPODATA_FNS": "repodata.json"}


def _host_subdir() -> str:
    """The conda subdir of the build host (matches where an arch package lands in the channel)."""
    import platform

    machine = platform.machine().lower()
    if sys.platform == "darwin":
        return "osx-arm64" if machine in ("arm64", "aarch64") else "osx-64"
    if sys.platform.startswith("win"):
        return "win-64"
    return "linux-aarch64" if machine in ("arm64", "aarch64") else "linux-64"


def _normalized_record(record: dict) -> dict:
    """Treat exact-version spelling identically in both conda recipe formats."""
    for field in ("depends", "constrains"):
        if field in record:
            record[field] = [
                dependency.replace(" ==", " ") for dependency in record[field]
            ]
    return record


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
                out.append(_normalized_record(meta))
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
        assert "llamacpp-engine 0.3.0 h17" in b["depends"], b
    assert gguf_q4km[0]["build_number"] == gguf_q80[0]["build_number"] + 100, builds
    if subdir == "osx-arm64":
        assert len(mlx) == 1, builds
        assert "mlx-engine 0.20.0 h16" in mlx[0]["depends"], mlx
        assert mlx[0]["build_number"] < 1000, mlx
    else:
        assert not mlx, builds
    assert gguf_q4km[0]["build_number"] >= 1000, gguf_q4km


# Every dry-run solve, as (seconds, description); reported slowest-first when the script exits.
_SOLVE_TIMINGS: list[tuple[float, str]] = []
_SLOWEST_REPORTED = 15


def _log(message: str) -> None:
    """Progress on stderr. Solves capture conda's output, so without this a slow solve is silent."""
    print(f"[test_recipes] {message}", file=sys.stderr, flush=True)


@contextlib.contextmanager
def _phase(name: str):
    """Log a check phase's start and its wall time, also when it fails."""
    started = time.monotonic()
    _log(f"{name} ...")
    try:
        yield
    finally:
        _log(f"{name} took {time.monotonic() - started:.1f}s")


def _report_slowest_solves() -> None:
    if not _SOLVE_TIMINGS:
        return
    total = sum(seconds for seconds, _ in _SOLVE_TIMINGS)
    _log(
        f"{len(_SOLVE_TIMINGS)} dry-run solves took {total:.1f}s; "
        f"slowest {min(_SLOWEST_REPORTED, len(_SOLVE_TIMINGS))}:"
    )
    for seconds, label in sorted(_SOLVE_TIMINGS, reverse=True)[:_SLOWEST_REPORTED]:
        _log(f"  {seconds:8.1f}s  {label}")


def _dry_run_link_records(
    conda: str,
    channel: Path,
    *specs: str,
    python: str = "3.13",
    solver: str = "libmamba",
    env: dict[str, str] | None = None,
) -> dict[str, dict]:
    """Return planned package records for a new environment without installing."""
    label = " ".join(
        [solver, f"python={python}", *specs]
        + [f"{name}={value!r}" for name, value in sorted((env or {}).items())]
    )
    started = time.monotonic()
    outcome = "failed"
    with tempfile.TemporaryDirectory(prefix="conda-model-solve-") as temporary:
        try:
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
                    RUNTIME_CHANNEL,
                    f"python={python}",
                    *specs,
                ],
                cwd=ROOT,
                env={**os.environ, **(env or {})},
                check=True,
                capture_output=True,
                text=True,
            )
            outcome = "solved"
        finally:
            elapsed = time.monotonic() - started
            _SOLVE_TIMINGS.append((elapsed, label))
            _log(f"solve {outcome} in {elapsed:.1f}s: {label}")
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
    python: str,
    solver: str,
) -> None:
    """Allow mixed formats until a user explicitly installs the format mutex."""
    apple = _host_subdir() == "osx-arm64"
    plan = _dry_run_link_records(
        conda, channel, "qwen2.5-0.5b", "bge-small-en", python=python, solver=solver
    )
    assert "model-format" not in plan, plan
    qwen_build = (
        plan["qwen2.5-0.5b"].get("build_string") or plan["qwen2.5-0.5b"]["build"]
    )
    bge_build = (
        plan["bge-small-en"].get("build_string") or plan["bge-small-en"]["build"]
    )
    # A combined solve may choose another valid build to share runtime dependencies.
    # Individual platform preferences are checked by _assert_platform_default.
    assert qwen_build in {
        record["build"] for record in _channel_model_builds(channel, _host_subdir())
    }, plan
    assert bge_build.startswith("gguf_q4km_"), plan

    if apple:
        specs = ("qwen2.5-0.5b[build=mlx_*]", "bge-small-en")
        pinned = _dry_run_link_records(
            conda, channel, *specs, python=python, solver=solver
        )
        assert "model-format" not in pinned, pinned
        pinned_qwen = (
            pinned["qwen2.5-0.5b"].get("build_string")
            or pinned["qwen2.5-0.5b"]["build"]
        )
        assert pinned_qwen.startswith("mlx_4bit_"), pinned["qwen2.5-0.5b"]
        assert _solve_fails(
            conda,
            channel,
            *specs,
            "model-format",
            reason="qwen2.5-0.5b" if solver == "classic" else "model-format",
            python=python,
            solver=solver,
        )

    forced = _dry_run_link_records(
        conda,
        channel,
        "qwen2.5-0.5b",
        "bge-small-en",
        "model-format=1.0=gguf_*",
        python=python,
        solver=solver,
    )
    mutex = forced["model-format"]
    assert (mutex.get("build_string") or mutex["build"]) == "gguf_1", mutex
    for model in ("qwen2.5-0.5b", "bge-small-en"):
        record = forced[model]
        assert (record.get("build_string") or record["build"]).startswith(
            "gguf_q4km_"
        ), record

    _assert_installed_format_mutex(conda, channel, python=python, solver=solver)


def _assert_installed_format_mutex(
    conda: str,
    channel: Path,
    *,
    python: str,
    solver: str,
) -> None:
    """Opt into and remove the format mutex in an existing native conda prefix."""
    with tempfile.TemporaryDirectory(
        prefix="conda-model-installed-mutex-"
    ) as temporary:
        prefix = Path(temporary) / "env"
        env = {
            **os.environ,
            "CONDA_MODEL_CACHE": str(Path(temporary) / "model-cache"),
            **FULL_REPODATA,
        }
        env.pop("CONDA_MODEL_PREFETCH", None)
        options = [
            "--prefix",
            str(prefix),
            "--solver",
            solver,
            "--override-channels",
            "-c",
            channel.as_uri(),
            "-c",
            RUNTIME_CHANNEL,
        ]

        def installed_build(name: str) -> str | None:
            records = list((prefix / "conda-meta").glob(f"{name}-[0-9]*.json"))
            assert len(records) <= 1, records
            if not records:
                return None
            record = json.loads(records[0].read_text(encoding="utf-8"))
            assert record["name"] == name, record
            return record["build"]

        def assert_models(qwen_build: str, mutex: str | None) -> None:
            for name, expected in (
                ("qwen2.5-0.5b", qwen_build),
                ("gemma-2-2b", "gguf_q4km_"),
            ):
                build = installed_build(name)
                assert build is not None and build.startswith(expected), (name, build)
            assert installed_build("model-format") == mutex

        apple = _host_subdir() == "osx-arm64"
        initial_specs = [f"python={python}", "qwen2.5-0.5b"]
        _run(
            [conda, "create", "--yes", *options, *initial_specs],
            env,
        )
        qwen = installed_build("qwen2.5-0.5b")
        assert qwen is not None and qwen.startswith("gguf_q4km_"), qwen
        assert installed_build("model-format") is None

        # Request the mixed formats explicitly to avoid assuming that a combined solve
        # preserves the preferred build of each individually installed model.
        models = ["gemma-2-2b[build=gguf_q4km_*]"]
        if apple:
            models.append("qwen2.5-0.5b[build=mlx_*]")
        _run([conda, "install", "--yes", *options, *models], env)
        assert_models("mlx_4bit_" if apple else "gguf_q4km_", None)

        # Explicit opt-in to the gguf mutex keeps GGUF (swapping an explicit MLX back on Apple Silicon).
        _run([conda, "install", "--yes", *options, "model-format=1.0=gguf_*"], env)
        assert_models("gguf_q4km_", "gguf_1")

        if apple:
            # Exact selectors retain the mutex even when the solver would remove a bare
            # requested package from an existing prefix.
            mlx = _model_build(channel, "qwen2.5-0.5b", "mlx_4bit_")
            model_spec = f"qwen2.5-0.5b={mlx['version']}={mlx['build']}"
            command = [conda, "install", "--dry-run", "--json", *options, model_spec]
            if solver == "classic":
                # Classic's conflict hints traverse depends but omit constrains. Prove
                # the precise conflict with a matching-mutex control and the model's
                # constraint instead of trusting an unrelated virtual-package hint.
                assert "model-format 1.0 mlx_*" in mlx.get("constrains", []), mlx
                mutexes = {
                    record["build"]: record
                    for record in _subdir_records(channel, "noarch", "model-format")
                    if record["version"] == "1.0"
                }
                for build in ("mlx_1", "gguf_1"):
                    mutex = mutexes[build]
                    assert not mutex.get("depends") and not mutex.get("constrains"), (
                        mutex
                    )
                control = subprocess.run(
                    [*command, "model-format=1.0=mlx_*"],
                    cwd=ROOT,
                    env=env,
                    check=True,
                    capture_output=True,
                    text=True,
                )
                plan = json.loads(control.stdout)
                assert plan["success"] is True, plan
                builds = {
                    record["name"]: record.get("build_string") or record["build"]
                    for record in plan["actions"]["LINK"]
                }
                assert builds["qwen2.5-0.5b"] == mlx["build"], plan
                assert builds["model-format"] == "mlx_1", plan

            result = subprocess.run(
                [*command, "model-format=1.0=gguf_*"],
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
            if solver != "classic":
                assert "model-format" in "\n".join(
                    str(error.get(field, "")) for field in ("message", "error")
                ), error
            assert_models("gguf_q4km_", "gguf_1")

        _run([conda, "remove", "--yes", *options, "model-format"], env)
        assert installed_build("model-format") is None
        for name in ("qwen2.5-0.5b", "gemma-2-2b"):
            assert installed_build(name) is not None, name

        if apple:
            _run(
                [
                    conda,
                    "install",
                    "--yes",
                    *options,
                    "qwen2.5-0.5b[build=mlx_*]",
                ],
                env,
            )
        assert_models("mlx_4bit_" if apple else "gguf_q4km_", None)


def _subdir_records(channel: Path, subdir: str, name: str) -> list[dict]:
    """Every repodata record for package `name` in `channel/subdir` (missing subdir -> empty)."""
    repo = channel / subdir / "repodata.json"
    if not repo.is_file():
        return []
    repodata = json.loads(repo.read_text(encoding="utf-8"))
    out: list[dict] = []
    for section in ("packages", "packages.conda"):
        for meta in repodata.get(section, {}).values():
            if meta.get("name") == name:
                out.append(_normalized_record(meta))
    return out


def _assert_model_format_enum(channel: Path) -> None:
    """The mutex metapackage publishes exactly one noarch build per USED format token (never the
    unused `vllm`). `ggml` (never `ggml-whisper`) proves the hyphen normalization; `safetensors` is
    the unquantized checkpoint the AirLLM builds ship."""
    builds = {
        (r.get("build_string") or r.get("build", ""))
        for r in _subdir_records(channel, "noarch", "model-format")
    }
    assert builds == {
        "gguf_1",
        "mlx_1",
        "gptq_1",
        "onnx_1",
        "ggml_1",
        "safetensors_1",
        "laya_1",
        "diffusers_1",
    }, builds


def _model_build(channel: Path, name: str, prefix: str) -> dict:
    """The single host-subdir build of model `name` whose build string starts with `prefix`."""
    hits = [
        r
        for r in _subdir_records(channel, _host_subdir(), name)
        if (r.get("build_string") or r.get("build", "")).startswith(prefix)
    ]
    assert len(hits) == 1, (name, prefix, hits)
    record = hits[0]
    build = record.get("build_string") or record["build"]
    assert "-" not in build and build.endswith(f"_{record['build_number']}"), record
    return record


def _assert_roster_repodata(channel: Path) -> None:
    """Per-model repodata facts (no solver): build-string schema, format-appropriate engine in
    `depends`, and VRAM floors in `constrains`. Build strings can never contain `-` (the filename
    delimiter), so every token here is delimiter-free -- whisper's is `ggml`, not `ggml-whisper`."""
    subdir = _host_subdir()

    # EXPANDED text-gen models: gguf is the platform default on every subdir (q4_k_m, +1000) plus a
    # second gguf quant, and (osx-arm64 only) an mlx build. Each maps (floor, 2nd-quant build prefix).
    expanded = {
        "llama-3.1-8b": (8, "gguf_q80_"),
        "mistral-7b": (8, "gguf_q80_"),
        "phi-3.5-mini": (4, "gguf_q80_"),
        "gemma-2-2b": (4, "gguf_q80_"),
        "gemma-2-27b": (32, "gguf_q80_"),
        "llama-3.3-70b": (
            48,
            "gguf_q5ks_",
        ),  # q8_0 is sharded upstream; q5_k_s is the single-file 2nd quant
    }
    for name, (floor, q2_prefix) in expanded.items():
        default = _model_build(channel, name, "gguf_q4km_")
        assert "llamacpp-engine 0.3.0 h17" in default["depends"], (name, default)
        assert default["build_number"] >= 1000, (
            name,
            default,
        )  # gguf is default everywhere
        assert f"__gpu_mem >={floor}" in default.get("constrains", []), (name, default)
        assert "model-format 1.0 gguf_*" in default.get("constrains", []), (
            name,
            default,
        )
        # Second gguf quant present (also llama.cpp), sitting below the default-quant tier.
        q2 = _model_build(channel, name, q2_prefix)
        assert "llamacpp-engine 0.3.0 h17" in q2["depends"], (name, q2)
        assert q2["build_number"] < default["build_number"], (name, q2, default)
        # mlx variant is osx-arm64 only (mlx-lm ships nowhere else).
        if subdir == "osx-arm64":
            mlx = _model_build(channel, name, "mlx_4bit_")
            assert "mlx-engine 0.20.0 h16" in mlx["depends"], (name, mlx)
            assert "model-format 1.0 mlx_*" in mlx.get("constrains", []), (name, mlx)

    # Only linux-64 has a defaults CUDA vLLM build for the GPTQ variants.
    for model in ("qwen2.5-0.5b", "qwen2.5-7b", "llama-3.1-8b"):
        if subdir == "linux-64":
            gptq = _model_build(channel, model, "gptq_int4_")
            assert "vllm-engine 0.6.0 cuda15" in gptq["depends"], gptq
            assert "llamacpp-engine <0" not in gptq.get("constrains", []), gptq
        else:
            assert not any(
                record["build"].startswith("gptq_")
                for record in _subdir_records(channel, subdir, model)
            ), model

    # FORMAT-LOCKED models keep a single build -- the demo that formats are not fungible.
    def _only_prefix(name: str, prefix: str) -> None:
        builds = [
            (r.get("build_string") or r.get("build", ""))
            for r in _subdir_records(channel, subdir, name)
        ]
        assert builds and all(b.startswith(prefix) for b in builds), (name, builds)

    bge = _model_build(channel, "bge-small-en", "gguf_q4km_")
    assert "llamacpp-engine 0.3.0 h17" in bge["depends"], bge
    _only_prefix("bge-small-en", "gguf_")  # embedding: gguf only, no mlx/gptq
    vl = _model_build(channel, "qwen2-vl-2b", "gguf_q4km_")
    assert "__gpu_mem >=4" in vl.get("constrains", []), vl
    _only_prefix("qwen2-vl-2b", "gguf_")  # vision: gguf only
    # ling-mini-2.0 stays single-quant gguf (IQ2_XS) and carries its engine-version floor as a pin.
    ling = _model_build(channel, "ling-mini-2.0", "gguf_iq2xs_")
    assert any(d.startswith("llama.cpp >=0.0.6872") for d in ling["depends"]), ling
    assert "__gpu_mem >=8" in ling.get("constrains", []), ling

    # whisper: token normalized to `ggml` (NOT ggml-whisper); whisper.cpp engine; speech-to-text.
    whisper = _model_build(channel, "whisper-base-en", "ggml_")
    assert not any(
        "ggml-whisper" in (r.get("build_string") or r.get("build", ""))
        for r in _subdir_records(channel, subdir, "whisper-base-en")
    ), "whisper build string must never contain the hyphenated ggml-whisper token"
    assert "whispercpp-engine 1.8.0 h14" in whisper["depends"], whisper["depends"]
    assert "model-format 1.0 ggml_*" in whisper.get("constrains", []), whisper
    # phi-3-mini: onnx, solve/gate-only. Engine is unpinned-build onnx-engine (solver prefers the
    # h_cpu fallback where __cuda is absent). Its floor is declared like any other.
    phi = _model_build(channel, "phi-3-mini", "onnx_")
    assert any(d.startswith("onnx-engine 1.20.0") for d in phi["depends"]), phi[
        "depends"
    ]
    assert "model-format 1.0 onnx_*" in phi.get("constrains", []), phi


def _assert_qwen7b_collapse(channel: Path) -> None:
    """GGUF remains the default, with a CUDA-dependent GPTQ build on linux-64."""
    gguf = _model_build(channel, "qwen2.5-7b", "gguf_q4km_")
    assert "llamacpp-engine 0.3.0 h17" in gguf["depends"], gguf["depends"]
    assert gguf["build_number"] >= 1000, gguf
    assert "__gpu_mem >=8" in gguf.get("constrains", []), gguf
    assert "model-format 1.0 gguf_*" in gguf.get("constrains", []), gguf
    if _host_subdir() == "linux-64":
        gptq = _model_build(channel, "qwen2.5-7b", "gptq_int4_")
        assert "vllm-engine 0.6.0 cuda15" in gptq["depends"], gptq["depends"]
        assert gptq["build_number"] < 1000, gptq
        assert "__gpu_mem >=16" in gptq.get("constrains", []), gptq
        assert "model-format 1.0 gptq_*" in gptq.get("constrains", []), gptq


AIRLLM_SUBDIRS = {
    # model -> subdirs publishing its explicit-only `safetensors_bf16_*` AirLLM build
    "qwen2.5-0.5b": {"linux-64"},
    "llama-3.3-70b": {"linux-64", "osx-arm64"},
    "tinyllama-1.1b": {"linux-64", "osx-arm64"},
}


def _assert_airllm_repodata(channel: Path) -> None:
    """The AirLLM builds: engine, adapter and library records, per-subdir availability, and explicit-only
    selection (no +1000 format tier, only the +100 default-quant tier)."""
    subdir = _host_subdir()
    library = [r for r in _subdir_records(channel, "noarch", "airllm")]
    adapters = _subdir_records(channel, "noarch", "conda-model-airllm")
    engines = _subdir_records(channel, subdir, "airllm-engine")
    if subdir in ("linux-64", "osx-arm64"):
        assert [r["version"] for r in library] == ["4.0.0"], library
        assert any(d.startswith("pytorch >=2.4") for d in library[0]["depends"]), (
            library
        )
        # The adapter carries the AirLLM code and pins both the library and the runtime.
        assert len(adapters) == 1, adapters
        adapter = adapters[0]
        assert adapter["version"] == "0.1.0", adapter
        assert adapter["build"] == "py_10" and adapter["build_number"] == 10, adapter
        for dependency in ("airllm 4.0.0", "conda-model-runtime 0.1.0 py_16"):
            assert any(d.startswith(dependency) for d in adapter["depends"]), adapter
        assert len(engines) == 1, engines
        engine = engines[0]
        assert engine["build"] == "h10" and engine["build_number"] == 10, engine
        assert "conda-model-airllm 0.1.0 py_10" in engine["depends"], engine
        assert ("mlx" in engine["depends"]) is (subdir == "osx-arm64"), engine
        assert not any(d.startswith("__cuda") for d in engine["depends"]), engine
    else:
        assert not engines, engines

    for model, subdirs in AIRLLM_SUBDIRS.items():
        records = [
            r
            for r in _subdir_records(channel, subdir, model)
            if r["build"].startswith("safetensors_")
        ]
        if subdir not in subdirs:
            assert not records, (model, records)
            continue
        record = _model_build(channel, model, "safetensors_bf16_")
        assert "airllm-engine 0.1.0 h10" in record["depends"], record
        assert "model-format 1.0 safetensors_*" in record.get("constrains", []), record
        # Explicit-only: the default-quant tier, never the platform-default format tier.
        assert 100 <= record["build_number"] < 1000, record
        gguf = [
            r
            for r in _subdir_records(channel, subdir, model)
            if r["build"].startswith("gguf_")
        ]
        if gguf:
            default = _model_build(channel, model, "gguf_q4km_")
            assert record["build_number"] < default["build_number"], (record, default)
    if subdir in AIRLLM_SUBDIRS["llama-3.3-70b"]:
        seventy = _model_build(channel, "llama-3.3-70b", "safetensors_bf16_")
        # AirLLM's floor is per layer, not per model.
        assert "__gpu_mem >=4" in seventy.get("constrains", []), seventy
    if subdir in AIRLLM_SUBDIRS["tinyllama-1.1b"]:
        tiny = _model_build(channel, "tinyllama-1.1b", "safetensors_bf16_")
        assert "__gpu_mem >=2" in tiny.get("constrains", []), tiny


def _assert_airllm_solves(
    conda: str, channel: Path, *, python: str, solver: str
) -> None:
    """Explicit selection resolves the whole AirLLM stack from this channel's own ecosystem."""
    subdir = _host_subdir()
    for model, subdirs in AIRLLM_SUBDIRS.items():
        spec = f"{model}[build=safetensors_*]"
        if subdir not in subdirs:
            assert _solve_fails(
                conda, channel, spec, reason=model, python=python, solver=solver
            ), spec
            continue
        plan = _dry_run_link_records(conda, channel, spec, python=python, solver=solver)
        build = plan[model].get("build_string") or plan[model]["build"]
        assert build.startswith("safetensors_bf16_"), plan[model]
        for name in ("airllm-engine", "conda-model-airllm", "airllm"):
            assert plan[name]["base_url"] == channel.as_uri(), plan[name]
        for name in ("pytorch", "transformers", "accelerate", "safetensors"):
            assert plan[name]["base_url"] == RUNTIME_CHANNEL, (name, plan[name])
        assert "llamacpp-engine" not in plan, plan


def _assert_airllm_thesis(
    interpreter: Path,
    channel: Path,
    *,
    python: str,
    solver: str,
    env: dict[str, str],
) -> None:
    """The thesis: on a 4 GiB GPU the 70B GGUF build is refused while the safetensors build
    installs. Uses the test prefix's conda, whose conda-model-plugin reports ``__gpu_mem``."""
    if _host_subdir() not in AIRLLM_SUBDIRS["llama-3.3-70b"]:
        return
    small_gpu = {**env, "CONDA_OVERRIDE_GPU_MEM": "4"}

    def dry_run(spec: str) -> subprocess.CompletedProcess[str]:
        with tempfile.TemporaryDirectory(prefix="conda-model-thesis-") as temporary:
            return subprocess.run(
                [
                    str(interpreter),
                    "-m",
                    "conda",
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
                    RUNTIME_CHANNEL,
                    f"python={python}",
                    spec,
                ],
                cwd=ROOT,
                env=small_gpu,
                capture_output=True,
                text=True,
                check=False,
            )

    refused = dry_run("llama-3.3-70b[build=gguf_*]")
    assert refused.returncode != 0, refused.stdout
    error = json.loads(refused.stdout)
    assert error.get("exception_name") in (
        "CondaModelMemoryError",
        "UnsatisfiableError",
        "LibMambaUnsatisfiableError",
    ), error
    assert "__gpu_mem" in "\n".join(
        str(error.get(field, "")) for field in ("message", "error")
    ), error

    allowed = dry_run("llama-3.3-70b[build=safetensors_*]")
    assert allowed.returncode == 0, (allowed.stdout, allowed.stderr)
    link = {
        record["name"]: record
        for record in json.loads(allowed.stdout)["actions"]["LINK"]
    }
    model = link["llama-3.3-70b"]
    assert (model.get("build_string") or model["build"]).startswith(
        "safetensors_bf16_"
    ), model
    for name in ("airllm-engine", "conda-model-airllm", "airllm"):
        assert link[name]["base_url"] == channel.as_uri(), link[name]
    assert link["pytorch"]["base_url"] == RUNTIME_CHANNEL, link["pytorch"]
    print("PASS: 4 GiB GPU refuses llama-3.3-70b GGUF and installs its AirLLM build")


LAYA_MODEL = "laya-en-421m"
LAYA_BUILD_PREFIX = "laya_f16_891102d_"
# Every laya-en-421m build per ecosystem. The GGUF builds are ecosystem-only (main): conda-forge's
# llama.cpp predates decision support (AGENTS.md, "Ecosystem-only builds").
LAYA_BUILDS = {
    "main": {
        "laya_f16_891102d_1111": "laya-engine 0.1.0 h10",
        "gguf_q80_c06528c_111": "llamacpp-engine 0.3.0 h17",
        "gguf_bf16_edeea94_11": "llamacpp-engine 0.3.0 h17",
    },
    "forge": {"laya_f16_891102d_1111": "laya-engine 0.1.0 h10"},
}
# The build a bare `conda install laya-en-421m` resolves, per ecosystem: the interim build on both.
# The GGUF builds passed parity but stay explicit-only until llama-server accepts Laya's request
# shape.
LAYA_DEFAULT_PREFIX = {"main": LAYA_BUILD_PREFIX, "forge": LAYA_BUILD_PREFIX}
# Native GGUF decision models (llama.cpp only, main only): model -> (default build, second build,
# VRAM floor).
DECISION_GGUF_MODELS = {
    "julia-1": ("gguf_q80_1ea6a7e_1106", "gguf_bf16_229d167_1006", None),
    "kev-0.8b": ("gguf_q80_27278f3_1106", "gguf_bf16_5bb957b_1006", None),
    "kev-4b": ("gguf_q4km_33ae6b1_1106", "gguf_q80_7c2ebed_1006", 4),
    "lev": ("gguf_q4km_3f61b27_1106", "gguf_q80_c6b7083_1006", 4),
}
# Laya's runtime dependencies, resolved from the channel's own ecosystem in the model's solve.
LAYA_RUNTIME = (
    "pytorch",
    "transformers",
    "safetensors",
    "huggingface_hub",
    "fastapi",
    "uvicorn",
)


def _assert_laya_repodata(channel: Path) -> None:
    """The interim Laya stack (noarch library, adapter and engine) and every laya-en-421m build.

    Each build pins its engine's exact build and declares no VRAM floor. The default (+1000) is
    the interim laya build on both ecosystems; the main channel's GGUF builds are explicit-only
    (LAYA_BUILDS)."""
    library = _subdir_records(channel, "noarch", "laya")
    assert [r["version"] for r in library] == ["0.3.23"], library
    for dependency in ("pytorch >=2.0", "transformers >=4.48", "fastapi >=0.110"):
        assert dependency in library[0]["depends"], library[0]
    adapters = _subdir_records(channel, "noarch", "conda-model-laya")
    assert len(adapters) == 1, adapters
    adapter = adapters[0]
    assert adapter["build"] == "py_8" and adapter["build_number"] == 8, adapter
    for dependency in ("laya 0.3.23", "conda-model-runtime 0.1.0 py_16"):
        assert any(d.startswith(dependency) for d in adapter["depends"]), adapter
    engines = _subdir_records(channel, "noarch", "laya-engine")
    assert len(engines) == 1, engines
    engine = engines[0]
    assert engine["build"] == "h10" and engine["build_number"] == 10, engine
    assert "conda-model-laya 0.1.0 py_8" in engine["depends"], engine
    assert not any(d.startswith("__cuda") for d in engine["depends"]), engine

    records = {
        record["build"]: record
        for record in _subdir_records(channel, _host_subdir(), LAYA_MODEL)
    }
    expected = LAYA_BUILDS[ECOSYSTEM]
    assert set(records) == set(expected), (sorted(records), sorted(expected))
    for build, engine in expected.items():
        model = records[build]
        assert build.endswith(f"_{model['build_number']}"), model
        assert engine in model["depends"], model
        fmt = build.split("_", 1)[0]
        assert f"model-format 1.0 {fmt}_*" in model.get("constrains", []), model
        # Laya runs on CPU and the GGUF builds are under 1 GB: no VRAM floor.
        assert not any(
            c.startswith("__gpu_mem") for c in model.get("constrains", [])
        ), model
    default = max(records.values(), key=lambda record: record["build_number"])
    assert default["build"].startswith(LAYA_DEFAULT_PREFIX[ECOSYSTEM]), default


def _assert_decision_gguf_repodata(channel: Path) -> None:
    """The native GGUF decision models: two quants each, pinned to llamacpp-engine h17, on main
    only. On conda-forge they are skipped (no llama.cpp there serves /v1/systemone)."""
    subdir = _host_subdir()
    for model, (default, second, floor) in DECISION_GGUF_MODELS.items():
        records = {r["build"]: r for r in _subdir_records(channel, subdir, model)}
        if ECOSYSTEM == "forge":
            assert not records, (model, sorted(records))
            continue
        assert set(records) == {default, second}, (model, sorted(records))
        for build, record in records.items():
            assert "llamacpp-engine 0.3.0 h17" in record["depends"], record
            assert "model-format 1.0 gguf_*" in record.get("constrains", []), record
            floors = [
                c for c in record.get("constrains", []) if c.startswith("__gpu_mem")
            ]
            assert floors == ([f"__gpu_mem >={floor}"] if floor else []), record
            assert record["build_number"] >= 1000, record
        assert records[default]["build_number"] == records[second]["build_number"] + 100


def _assert_decision_gguf_solves(
    conda: str, channel: Path, *, python: str, solver: str
) -> None:
    """On main, every GGUF decision build resolves llamacpp-engine h17 -> llama.cpp 0.6.0 from the
    runtime channel and nothing from the Laya stack; on conda-forge none of them resolve. A bare
    `laya-en-421m` resolves this ecosystem's default build."""
    bare = _dry_run_link_records(
        conda, channel, LAYA_MODEL, python=python, solver=solver, env=FULL_REPODATA
    )[LAYA_MODEL]
    bare_build = bare.get("build_string") or bare["build"]
    if solver == "classic" and _host_subdir() == "osx-arm64":
        # Classic minimizes tracked features before maximizing build numbers. On osx-arm64 every
        # pkgs/main `blas` build tracks a feature (`openblas` -> `nomkl`; there is no featureless
        # `mkl` build), and laya_f16's pytorch -> numpy chain needs one, so classic trades the
        # +1000 tier for a featureless GGUF build. Full repodata does not help here.
        assert bare_build in LAYA_BUILDS[ECOSYSTEM], bare
    else:
        assert bare_build.startswith(LAYA_DEFAULT_PREFIX[ECOSYSTEM]), bare
    specs = [*DECISION_GGUF_MODELS, f"{LAYA_MODEL}[build=gguf_*]"]
    for spec in specs:
        name = spec.split("[", 1)[0]
        if ECOSYSTEM == "forge":
            assert _solve_fails(
                conda, channel, spec, reason=name, python=python, solver=solver
            ), spec
            continue
        plan = _dry_run_link_records(
            conda, channel, spec, python=python, solver=solver, env=FULL_REPODATA
        )
        build = plan[name].get("build_string") or plan[name]["build"]
        expected = (
            DECISION_GGUF_MODELS[name][0]
            if name in DECISION_GGUF_MODELS
            else "gguf_q80_"
        )
        assert build.startswith(expected), (spec, plan[name])
        engine = plan["llamacpp-engine"]
        assert (engine.get("build_string") or engine["build"]) == "h17", engine
        assert engine["base_url"] == channel.as_uri(), engine
        llama = plan["llama.cpp"]
        assert llama["version"] == LLAMA_CPP_VERSIONS[ECOSYSTEM], llama
        assert llama["base_url"] == RUNTIME_CHANNEL, llama
        for absent in ("laya-engine", "laya", "pytorch"):
            assert absent not in plan, (spec, absent)


def _assert_laya_solves(conda: str, channel: Path, *, python: str, solver: str) -> None:
    """A bare install resolves the whole Laya stack, with the runtimes from this ecosystem only;
    the AirLLM selector (`--engine airllm` -> safetensors) never matches a decision model."""
    plan = _dry_run_link_records(
        conda,
        channel,
        f"{LAYA_MODEL}[build=laya_*]",
        python=python,
        solver=solver,
        env=FULL_REPODATA,
    )
    build = plan[LAYA_MODEL].get("build_string") or plan[LAYA_MODEL]["build"]
    assert build.startswith(LAYA_BUILD_PREFIX), plan[LAYA_MODEL]
    for name in ("laya-engine", "conda-model-laya", "laya", "conda-model-runtime"):
        assert plan[name]["base_url"] == channel.as_uri(), plan[name]
    for name in LAYA_RUNTIME:
        assert plan[name]["base_url"] == RUNTIME_CHANNEL, (name, plan[name])
    for absent in ("llamacpp-engine", "airllm-engine", "airllm"):
        assert absent not in plan, (absent, sorted(plan))
    assert _solve_fails(
        conda,
        channel,
        f"{LAYA_MODEL}[build=safetensors_*]",
        reason=LAYA_MODEL,
        python=python,
        solver=solver,
    )


DIFFUSERS_MODEL = "z-image-turbo"
# The single z-image-turbo build, byte-identical on both channels (no `ecosystem` branching).
DIFFUSERS_BUILD = "diffusers_f32_328a91d_1105"
# Subdirs publishing it: CUDA on linux-64/win-64, MPS on osx-arm64.
DIFFUSERS_SUBDIRS = {"linux-64", "win-64", "osx-arm64"}
DIFFUSERS_CUDA_TORCH = {"main": "pytorch * gpu_cuda*", "forge": "pytorch * cuda*"}
# diffusers' runtime dependencies, resolved from the channel's own ecosystem in the model's solve.
DIFFUSERS_RUNTIME = (
    "diffusers",
    "pytorch",
    "transformers",
    "accelerate",
    "safetensors",
)


def _diffusers_floor(subdir: str) -> int:
    """Metal reports about 0.75x unified memory, so macOS carries the higher floor."""
    return 24 if subdir.startswith("osx-") else 16


def _assert_diffusers_repodata(channel: Path) -> None:
    """The diffusers stack (noarch adapter, two noarch engine builds) and the z-image-turbo build.

    The CUDA engine build outranks the CPU/MPS build (build number 4 vs 3) and needs ``__cuda``.
    Selection is not guaranteed, but a selected CUDA engine requires CUDA pytorch.
    """
    adapters = _subdir_records(channel, "noarch", "conda-model-diffusers")
    assert len(adapters) == 1, adapters
    adapter = adapters[0]
    assert adapter["build"] == "py_5" and adapter["build_number"] == 5, adapter
    for dependency in ("conda-model-runtime 0.1.0 py_16", "diffusers >=0.36"):
        assert dependency in adapter["depends"], adapter
    assert not any(d.startswith("pytorch") for d in adapter["depends"]), adapter

    engines = {
        record["build"]: record
        for record in _subdir_records(channel, "noarch", "diffusers-engine")
    }
    assert set(engines) == {"h_cpu_4", "h_cuda_5"}, sorted(engines)
    cpu, cuda = engines["h_cpu_4"], engines["h_cuda_5"]
    assert cpu["build_number"] == 4 and cuda["build_number"] == 5, engines
    for engine in (cpu, cuda):
        for dependency in (
            "conda-model-diffusers 0.1.0 py_5",
            "transformers >=4.51",
            "accelerate",
            "safetensors",
            "pillow",
        ):
            assert dependency in engine["depends"], engine
    assert "pytorch" in cpu["depends"], cpu
    assert not any(d.startswith("__cuda") for d in cpu["depends"]), cpu
    assert DIFFUSERS_CUDA_TORCH[ECOSYSTEM] in cuda["depends"], cuda
    assert "__cuda >=12" in cuda["depends"], cuda

    subdir = _host_subdir()
    records = {
        record["build"]: record
        for record in _subdir_records(channel, subdir, DIFFUSERS_MODEL)
    }
    if subdir not in DIFFUSERS_SUBDIRS:
        assert not records, sorted(records)
        return
    assert set(records) == {DIFFUSERS_BUILD}, sorted(records)
    model = records[DIFFUSERS_BUILD]
    assert "diffusers-engine 0.1.0" in model["depends"], model
    assert not any(d.startswith("llamacpp-engine") for d in model["depends"]), model
    constrains = model.get("constrains", [])
    assert "model-format 1.0 diffusers_*" in constrains, model
    floors = [c for c in constrains if c.startswith("__gpu_mem")]
    assert floors == [f"__gpu_mem >={_diffusers_floor(subdir)}"], model


def _assert_diffusers_solves(
    conda: str, channel: Path, *, python: str, solver: str
) -> None:
    """A bare install resolves the whole diffusers stack, runtimes from this ecosystem only;
    without CUDA it uses the CPU/MPS engine, while libmamba selects CUDA when available."""
    subdir = _host_subdir()
    if subdir not in DIFFUSERS_SUBDIRS:
        assert _solve_fails(
            conda,
            channel,
            DIFFUSERS_MODEL,
            reason=DIFFUSERS_MODEL,
            python=python,
            solver=solver,
        )
        return

    def solve(cuda: str, solve_python: str) -> dict[str, dict]:
        plan = _dry_run_link_records(
            conda,
            channel,
            DIFFUSERS_MODEL,
            python=solve_python,
            solver=solver,
            env={**FULL_REPODATA, "CONDA_OVERRIDE_CUDA": cuda},
        )
        model = plan[DIFFUSERS_MODEL]
        assert (model.get("build_string") or model["build"]) == DIFFUSERS_BUILD, model
        for name in (
            "diffusers-engine",
            "conda-model-diffusers",
            "conda-model-runtime",
        ):
            assert plan[name]["base_url"] == channel.as_uri(), plan[name]
        for name in DIFFUSERS_RUNTIME:
            assert plan[name]["base_url"] == RUNTIME_CHANNEL, (name, plan[name])
        for absent in ("llamacpp-engine", "airllm-engine", "laya-engine"):
            assert absent not in plan, (absent, sorted(plan))
        return plan

    plan = solve("", python)
    engine = plan["diffusers-engine"]
    assert (engine.get("build_string") or engine["build"]) == "h_cpu_4", engine
    if subdir == "osx-arm64":
        return  # no CUDA pytorch for macOS: the CUDA engine build can never be chosen there
    plan = solve("12.9", "3.12")
    engine = plan["diffusers-engine"]
    engine_build = engine.get("build_string") or engine["build"]
    allowed_builds = {"h_cpu_4", "h_cuda_5"} if solver == "classic" else {"h_cuda_5"}
    assert engine_build in allowed_builds, engine
    if engine_build == "h_cuda_5":
        torch = plan["pytorch"]
        assert "cuda" in (torch.get("build_string") or torch["build"]), torch


def _assert_diffusers_floor(
    interpreter: Path,
    channel: Path,
    *,
    python: str,
    solver: str,
    env: dict[str, str],
) -> None:
    """z-image-turbo's VRAM floor, enforced by the test prefix's conda-model-plugin: refused one
    GiB under the floor, installable at it."""
    subdir = _host_subdir()
    if subdir not in DIFFUSERS_SUBDIRS:
        return
    floor = _diffusers_floor(subdir)

    def dry_run(gpu_mem: int) -> subprocess.CompletedProcess[str]:
        with tempfile.TemporaryDirectory(prefix="conda-model-floor-") as temporary:
            return subprocess.run(
                [
                    str(interpreter),
                    "-m",
                    "conda",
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
                    RUNTIME_CHANNEL,
                    f"python={python}",
                    DIFFUSERS_MODEL,
                ],
                cwd=ROOT,
                env={**env, "CONDA_OVERRIDE_GPU_MEM": str(gpu_mem)},
                capture_output=True,
                text=True,
                check=False,
            )

    refused = dry_run(floor - 1)
    assert refused.returncode != 0, refused.stdout
    error = json.loads(refused.stdout)
    assert "__gpu_mem" in "\n".join(
        str(error.get(field, "")) for field in ("message", "error")
    ), error
    allowed = dry_run(floor)
    assert allowed.returncode == 0, (allowed.stdout, allowed.stderr)
    print(
        f"PASS: z-image-turbo is refused under {floor} GiB and installs at {floor} GiB"
    )


def _assert_roster_solves(
    conda: str, channel: Path, *, python: str, solver: str
) -> None:
    """Native (host-subdir) solves for the wider roster. `__cuda` is a conda-core virtual package, so
    the gptq/vLLM refusal is testable here; `__gpu_mem` is a PLUGIN virtual package (absent from this
    bare solve), so the VRAM floors are vacuous and the floored models resolve -- the pixi-safe
    property. Low-VRAM refusal by the plugin gate is covered in tests/plugin/test_plugin.py."""
    # Full repodata (FULL_REPODATA) so classic follows the build-number tier.
    bare7b = _dry_run_link_records(
        conda,
        channel,
        "qwen2.5-7b",
        python=python,
        solver=solver,
        env=FULL_REPODATA,
    )["qwen2.5-7b"]
    bare7b_build = bare7b.get("build_string") or bare7b.get("build", "")
    assert bare7b_build.startswith("gguf_q4km_"), bare7b

    # The 2nd gguf quant is selectable by build glob on every platform.
    q8 = _dry_run_link_records(
        conda, channel, "qwen2.5-7b[build=gguf_q80_*]", python=python, solver=solver
    )["qwen2.5-7b"]
    assert (q8.get("build_string") or q8.get("build", "")).startswith("gguf_q80_"), q8

    # Refuse absent CUDA on linux-64, and absent GPTQ builds on other platforms.
    # Use a supported vLLM Python so that interpreter incompatibility cannot pass this check.
    for model in ("qwen2.5-7b", "llama-3.1-8b"):
        assert _solve_fails(
            conda,
            channel,
            f"{model}[build=gptq_*]",
            reason="__cuda" if _host_subdir() == "linux-64" else model,
            python="3.12",
            solver=solver,
            env={"CONDA_OVERRIDE_CUDA": ""},
        ), f"expected UNSAT for gptq {model} without a CUDA GPU"

    # Solve/gate-only phi-3-mini resolves (onnx-engine's h_cpu fallback + onnxruntime from the runtime channel).
    phi = _dry_run_link_records(
        conda, channel, "phi-3-mini", python=python, solver=solver
    )
    assert "phi-3-mini" in phi and "onnx-engine" in phi, phi

    # High-VRAM-floor models resolve where __gpu_mem is unreported (floor vacuous, pixi-safe).
    for name in ("gemma-2-27b", "llama-3.3-70b"):
        rec = _dry_run_link_records(conda, channel, name, python=python, solver=solver)
        assert name in rec, (name, rec)

    # The Unix launcher is not offered as a Windows package.
    if _host_subdir() == "win-64":
        assert _solve_fails(
            conda, channel, "notes-qa", reason="notes-qa", python=python, solver=solver
        )
    else:
        notes = _dry_run_link_records(
            conda, channel, "notes-qa", python=python, solver=solver
        )
        for dep in ("notes-qa", "bge-small-en", "qwen2.5-0.5b", "faiss-cpu", "pypdf"):
            assert dep in notes, (dep, sorted(notes))
        notes_qwen = notes["qwen2.5-0.5b"].get("build_string") or notes[
            "qwen2.5-0.5b"
        ].get("build", "")
        assert notes_qwen.startswith("gguf_q4km_"), notes["qwen2.5-0.5b"]

    report = _dry_run_link_records(
        conda, channel, "report-writer", python=python, solver=solver
    )
    for dep in ("report-writer", "gemma-2-27b"):
        assert dep in report, (dep, sorted(report))


# The Whisper model and the whisper.cpp runtime it resolves, and the constraint a whisper.cpp
# build that vendors its own ggml uses to keep llama.cpp out of its environment.
WHISPER_RUNTIME = ("whisper-base-en", "whisper.cpp >=1.8.4")
WHISPER_VENDORED_GGML = "llama.cpp <0.0.0a0"


def _spec_matches(spec: str, record: dict) -> bool:
    """Whether a solved or searched package record satisfies a MatchSpec string."""
    from conda.models.match_spec import MatchSpec

    return MatchSpec(spec).match(
        {
            "name": record["name"],
            "version": record["version"],
            "build": record.get("build_string") or record["build"],
            "build_number": record["build_number"],
        }
    )


def _runtime_record(conda: str, name: str, version: str, build: str) -> dict:
    """The runtime channel's exact repodata record for one solved package."""
    spec = f"{name}={version}={build}"
    search = subprocess.run(
        [
            conda,
            "search",
            "--json",
            "--override-channels",
            "-c",
            RUNTIME_CHANNEL,
            "--platform",
            _host_subdir(),
            spec,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    records = json.loads(search.stdout)[name]
    assert len(records) == 1, (spec, records)
    record = records[0]
    assert record["version"] == version and record["build"] == build, (spec, record)
    return record


def _runtime_candidates(conda: str, spec: str) -> list[dict]:
    """Every runtime-channel record on the host subdir that satisfies one MatchSpec string."""
    from conda.models.match_spec import MatchSpec

    search = subprocess.run(
        [
            conda,
            "search",
            "--json",
            "--override-channels",
            "-c",
            RUNTIME_CHANNEL,
            "--platform",
            _host_subdir(),
            spec,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    records = json.loads(search.stdout)[MatchSpec(spec).name]
    assert records, spec
    return records


def _libllama_depends(record: dict) -> list[str]:
    return [d for d in record["depends"] if d.split()[0] == "libllama"]


def _shares_libllama(record: dict, libllama: dict) -> bool:
    """Whether a whisper.cpp record links the libllama record llama.cpp resolved."""
    depends = _libllama_depends(record)
    return (
        WHISPER_VENDORED_GGML not in record.get("constrains", [])
        and bool(depends)
        and all(_spec_matches(spec, libllama) for spec in depends)
    )


def _assert_whisper_llama_coexistence(
    conda: str, channel: Path, *, python: str, solver: str
) -> None:
    """Whisper and llama.cpp models share an environment exactly when some whisper.cpp build on
    the ecosystem's channel links the same shared libllama that llama.cpp does; a solver may pick an
    older build than a Whisper-only solve would. On pkgs/main, whisper.cpp 1.9.5 build 0 links
    `libllama >=0.6.0,<0.6.1.0a0`, which llama.cpp 0.6.0 also uses, while build 1 links libllama
    0.9.0. conda-forge whisper.cpp vendors its own ggml and constrains `llama.cpp <0.0.0a0`, so the
    two runtimes cannot be installed together. The expectation follows whisper.cpp's repodata, not
    the ecosystem name, and this conflict comes from the runtimes, not from our model-format
    mutex."""
    whisper = _dry_run_link_records(
        conda, channel, *WHISPER_RUNTIME, python=python, solver=solver
    )["whisper.cpp"]
    bge = _dry_run_link_records(
        conda, channel, "bge-small-en", python=python, solver=solver
    )
    build = whisper.get("build_string") or whisper["build"]
    runtime_spec = f"whisper.cpp={whisper['version']}={build}"
    record = _runtime_record(conda, "whisper.cpp", whisper["version"], build)

    vendored = WHISPER_VENDORED_GGML in record.get("constrains", [])
    libllama = _libllama_depends(record)
    if vendored:
        assert not _spec_matches(WHISPER_VENDORED_GGML, bge["llama.cpp"]), bge
    else:
        # A whisper.cpp that neither vendors ggml nor links libllama is a new layout; fail
        # loudly rather than guess whether it coexists with llama.cpp.
        assert libllama and "libllama" in bge, (record, sorted(bge))

    shared_builds = (
        []
        if "libllama" not in bge
        else [
            candidate
            for candidate in _runtime_candidates(conda, WHISPER_RUNTIME[1])
            if _shares_libllama(candidate, bge["libllama"])
        ]
    )
    if shared_builds:
        chosen = _assert_whisper_llama_shared(
            conda, channel, shared_builds, python=python, solver=solver
        )
        newest = (
            ""
            if chosen == runtime_spec
            else f" (a Whisper-only solve selects {runtime_spec}, which links {libllama})"
        )
        print(
            f"PASS: {chosen} shares libllama {bge['libllama']['version']} with "
            f"llama.cpp {LLAMA_CPP_VERSIONS[ECOSYSTEM]}; Whisper and llama.cpp models "
            f"coexist{newest}"
        )
        return

    why = WHISPER_VENDORED_GGML if vendored else f"{libllama} vs bge's libllama"
    if solver == "classic":
        # Classic's hint graph omits constrains, so its error cannot name llama.cpp. The exact
        # runtime record and each model's solo solve were checked above; require the refusal.
        try:
            _dry_run_link_records(
                conda,
                channel,
                "whisper-base-en",
                runtime_spec,
                "bge-small-en",
                python=python,
                solver=solver,
            )
        except subprocess.CalledProcessError as exc:
            error = json.loads(exc.stdout)
            assert (
                isinstance(error, dict)
                and error.get("exception_name") == "UnsatisfiableError"
            ), (exc.stdout, exc.stderr)
        else:
            raise AssertionError(f"{runtime_spec} ({why}) must exclude llama.cpp")
    else:
        assert _solve_fails(
            conda,
            channel,
            *WHISPER_RUNTIME,
            "bge-small-en",
            reason="llama.cpp",
            python=python,
            solver=solver,
        )
    print(
        f"PASS: {runtime_spec} ({why}) refuses llama.cpp; Whisper needs its own environment"
    )


def _assert_whisper_llama_shared(
    conda: str,
    channel: Path,
    shared_builds: list[dict],
    *,
    python: str,
    solver: str,
) -> str:
    """The combined Whisper + llama.cpp solve selects a whisper.cpp build that links the same
    libllama as llama.cpp, resolves one libllama for both runtimes, takes every runtime from this
    ecosystem's channel and both engines from our channel. Returns the selected whisper.cpp spec."""
    builds = {f"whisper.cpp={r['version']}={r['build']}": r for r in shared_builds}
    try:
        plan = _dry_run_link_records(
            conda,
            channel,
            *WHISPER_RUNTIME,
            "bge-small-en",
            python=python,
            solver=solver,
        )
    except subprocess.CalledProcessError as exc:
        raise AssertionError(
            f"{sorted(builds)} link llama.cpp's libllama, so Whisper must coexist with "
            "llama.cpp",
            exc.stdout,
            exc.stderr,
        ) from exc
    whisper = plan["whisper.cpp"]
    selected = (
        f"whisper.cpp={whisper['version']}="
        f"{whisper.get('build_string') or whisper['build']}"
    )
    assert selected in builds, (selected, sorted(builds))
    # The plan is keyed by package name, and an environment holds one record per name, so a
    # libllama here is the only libllama, shared by whisper.cpp and llama.cpp.
    assert "libllama" in plan, sorted(plan)
    assert _shares_libllama(builds[selected], plan["libllama"]), (
        builds[selected],
        plan["libllama"],
    )
    llama = plan["llama.cpp"]
    assert llama["version"] == LLAMA_CPP_VERSIONS[ECOSYSTEM], llama
    for name in ("libllama", "llama.cpp", "whisper.cpp"):
        assert plan[name]["base_url"] == RUNTIME_CHANNEL, (name, plan[name])
    for name in ("llamacpp-engine", "whispercpp-engine"):
        assert plan[name]["base_url"] == channel.as_uri(), (name, plan[name])
    return selected


def _assert_engine_variants(
    conda: str, channel: Path, *, python: str, solver: str
) -> None:
    """Check runtime flavors and the compatibility of different model engines."""
    engines = {
        (record["name"], record["build"]): record
        for name in ("onnx-engine", "vllm-engine")
        for record in _subdir_records(channel, "noarch", name)
    }
    cpu = _dry_run_link_records(
        conda, channel, "onnx-engine[build=h_cpu_14]", python=python, solver=solver
    )
    runtime = cpu["onnxruntime"]
    assert (runtime.get("build_string") or runtime["build"]).endswith("_cpu"), runtime
    assert (
        "onnxruntime >=1.22.2,<2 *_cpu"
        in engines[("onnx-engine", "h_cpu_14")]["depends"]
    ), engines

    cuda_env = {"CONDA_OVERRIDE_CUDA": "12.9"}
    if _host_subdir() != "osx-arm64":
        cuda = _dry_run_link_records(
            conda,
            channel,
            "onnx-engine[build=h_cuda_15]",
            python="3.12",
            solver=solver,
            env=cuda_env,
        )
        runtime = cuda["onnxruntime"]
        cuda_build = runtime.get("build_string") or runtime["build"]
        # defaults' CUDA build ends with `_cuda`; conda-forge's ends with `_cuda130`/`_cuda129`.
        assert "_cuda" in cuda_build and not cuda_build.endswith("_cpu"), runtime
        assert (
            ONNX_CUDA_PINS[ECOSYSTEM]
            in engines[("onnx-engine", "h_cuda_15")]["depends"]
        ), engines
        for engine, runtime_flavor in (("h_cpu_14", "cuda"), ("h_cuda_15", "cpu")):
            glob = ONNX_CUDA_GLOBS[ECOSYSTEM] if runtime_flavor == "cuda" else "*_cpu"
            assert _solve_fails(
                conda,
                channel,
                f"onnx-engine[build={engine}]",
                f"onnxruntime[build={glob}]",
                reason="onnxruntime",
                python="3.12",
                solver=solver,
                env=cuda_env,
            )

    # Defaults CUDA vLLM supports linux-64. Overrides prove solving, not execution.
    if _host_subdir() == "linux-64":
        assert (
            "vllm >=0.9.2,<1 cuda*" in engines[("vllm-engine", "cuda15")]["depends"]
        ), engines
        models = ("qwen2.5-0.5b", "qwen2.5-7b", "llama-3.1-8b")
        # Classic needs 40-70 minutes per model to solve a mixed vLLM + llama.cpp environment
        # (libmamba: ~2s), and that solve asserts nothing solver-specific. Classic keeps only
        # the refusal, whose reason differs by solver, for one model.
        if solver == "classic":
            models = models[:1]
        for model in models:
            specs = (f"{model}[build=gptq_*]", "bge-small-en")
            if solver != "classic":
                mixed = _dry_run_link_records(
                    conda, channel, *specs, python="3.12", solver=solver, env=cuda_env
                )
                assert "vllm-engine" in mixed and "llamacpp-engine" in mixed, mixed
                assert "model-format" not in mixed, mixed
                runtime = mixed["vllm"]
                assert (runtime.get("build_string") or runtime["build"]).startswith(
                    "cuda"
                ), runtime
            assert _solve_fails(
                conda,
                channel,
                *specs,
                "model-format",
                reason=model if solver == "classic" else "model-format",
                python="3.12",
                solver=solver,
                env=cuda_env,
            )
        assert _solve_fails(
            conda,
            channel,
            "vllm-engine",
            "vllm[build=cpu_*]",
            reason="vllm",
            python="3.12",
            solver=solver,
            env=cuda_env,
        )

    _assert_whisper_llama_coexistence(conda, channel, python=python, solver=solver)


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
        conda,
        channel,
        "qwen2.5-0.5b",
        python=python,
        solver=solver,
        env=FULL_REPODATA,
    )["qwen2.5-0.5b"]
    build = default.get("build_string") or default.get("build", "")
    assert build.startswith("gguf_q4km_"), default
    assert default["build_number"] >= 1000, default
    if subdir == "osx-arm64":
        mlx = _dry_run_link_records(
            conda, channel, "qwen2.5-0.5b[build=mlx_*]", python=python, solver=solver
        )["qwen2.5-0.5b"]
        mlx_build = mlx.get("build_string") or mlx.get("build", "")
        assert mlx_build.startswith("mlx_4bit_"), mlx
    override = _dry_run_link_records(
        conda, channel, "qwen2.5-0.5b[build=gguf_*]", python=python, solver=solver
    )["qwen2.5-0.5b"]
    override_build = override.get("build_string") or override.get("build", "")
    assert override_build.startswith("gguf_q4km_"), override

    for glob, prefix in (
        ("qwen2.5-0.5b[build=gguf_q4km_*]", "gguf_q4km_"),
        ("qwen2.5-0.5b[build=gguf_q80_*]", "gguf_q80_"),
    ):
        rec = _dry_run_link_records(conda, channel, glob, python=python, solver=solver)[
            "qwen2.5-0.5b"
        ]
        rec_build = rec.get("build_string") or rec.get("build", "")
        assert rec_build.startswith(prefix), (glob, rec)

    unavailable = ["gguf_4bit_*", "mlx_q4km_*", "mlx_q80_*", "safetensors_q4km_*"]
    if subdir != "osx-arm64":
        unavailable.append("mlx_4bit_*")
    if subdir != "linux-64":
        # AirLLM's macOS path is Llama-only MLX, so the Qwen2 safetensors build is linux-64 only.
        unavailable.append("safetensors_*")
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


def _assert_engine_descriptors(prefix: Path) -> None:
    for path in sorted((prefix / "conda-meta").glob("*-engine-*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        engine = record["name"]
        relative = f"share/conda-model/engines/{engine}/conda-model-engine.json"
        assert relative in {name.replace("\\", "/") for name in record["files"]}, record
        installed = prefix / relative
        descriptor_file = (
            "conda-model-engine-forge.json"
            if engine == "llamacpp-engine" and ECOSYSTEM == "forge"
            else "conda-model-engine.json"
        )
        source = ROOT / "recipes" / engine / descriptor_file
        assert installed.read_bytes() == source.read_bytes(), (engine, installed)
        descriptor = json.loads(installed.read_text(encoding="utf-8"))
        assert descriptor["schema_version"] == 1, descriptor
        assert descriptor["engine"] == engine, descriptor
        if engine == "llamacpp-engine":
            expected = ECOSYSTEM == "main"
            assert (descriptor["run"].get("decision") == "systemone-server") is expected
            assert ("decision" in descriptor["serve"]) is expected


def _python_in_prefix(prefix: Path, *args: str) -> None:
    python = prefix / ("python.exe" if os.name == "nt" else "bin/python")
    _run([str(python), *args])


def main(argv: list[str] | None = None) -> int:
    global ECOSYSTEM, RUNTIME_CHANNEL
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--channel",
        type=Path,
        default=None,
        help="recipe-built local channel (default: ./channel or ./channel-forge)",
    )
    parser.add_argument(
        "--ecosystem",
        choices=("main", "forge"),
        default="main",
        help="channel ecosystem the recipes were built against (default: main)",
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
    ECOSYSTEM = args.ecosystem
    RUNTIME_CHANNEL = CHANNELS[args.ecosystem]
    channel = (args.channel or ROOT / OUTPUT_DIRS[args.ecosystem]).resolve()
    conda = shutil.which("conda")
    if not conda:
        raise RuntimeError("conda is required to test recipes")

    _log(f"ecosystem={args.ecosystem} solver={args.solver} python={args.python}")
    _assert_format_variants(channel)
    solving = {"python": args.python, "solver": args.solver}
    with _phase("platform default"):
        _assert_platform_default(conda, channel, **solving)
    with _phase("format mutex"):
        _assert_format_mutex(conda, channel, **solving)

    _assert_model_format_enum(channel)
    _assert_roster_repodata(channel)
    _assert_qwen7b_collapse(channel)
    _assert_airllm_repodata(channel)
    _assert_laya_repodata(channel)
    _assert_decision_gguf_repodata(channel)
    _assert_diffusers_repodata(channel)
    swap_records = _subdir_records(channel, "noarch", "model-swap")
    assert bool(swap_records) == (ECOSYSTEM == "main" and os.name != "nt"), swap_records
    if swap_records:
        assert len(swap_records) == 1, swap_records
        dependencies = swap_records[0]["depends"]
        assert "llama-swap 262" in dependencies, dependencies
        assert "conda-model-runtime 0.1.0 py_16" in dependencies, dependencies
        assert "__unix" in dependencies, dependencies
    with _phase("roster solves"):
        _assert_roster_solves(conda, channel, **solving)
    with _phase("airllm solves"):
        _assert_airllm_solves(conda, channel, **solving)
    with _phase("laya solves"):
        _assert_laya_solves(conda, channel, **solving)
    with _phase("decision gguf solves"):
        _assert_decision_gguf_solves(conda, channel, **solving)
    with _phase("diffusers solves"):
        _assert_diffusers_solves(conda, channel, **solving)
    with _phase("engine variants"):
        _assert_engine_variants(conda, channel, **solving)

    _log("installed-environment checks ...")
    with tempfile.TemporaryDirectory(prefix="conda-model-recipes-") as temporary:
        prefix = Path(temporary) / "env"
        env = os.environ.copy()
        env.pop("CONDA_MODEL_PREFETCH", None)
        env["CONDA_MODEL_CACHE"] = str(Path(temporary) / "model-cache")
        # The installed conda needs the creator's cached repodata for --offline.
        info = subprocess.run(
            [conda, "info", "--json"], check=True, capture_output=True, text=True
        )
        env["CONDA_PKGS_DIRS"] = ",".join(json.loads(info.stdout)["pkgs_dirs"])
        packages = ["conda-model-plugin", "doc-summarizer", "report-writer"]
        if os.name != "nt":
            packages.append("notes-qa")
            if ECOSYSTEM == "main":
                packages.append("model-swap")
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
                RUNTIME_CHANNEL,
                f"python={args.python}",
                *packages,
            ],
            env,
        )

        # Exclude the separately packaged weights record.
        records = list((prefix / "conda-meta").glob("qwen2.5-0.5b-[0-9]*.json"))
        assert len(records) == 1, records
        record = _normalized_record(json.loads(records[0].read_text(encoding="utf-8")))
        expected_gguf_number = 1124
        assert record["build_number"] == expected_gguf_number, record
        assert record["build"].startswith("gguf_q4km_"), record["build"]
        assert "q4_k_m" not in record["build"], record["build"]
        assert "llamacpp-engine 0.3.0 h17" in record["depends"]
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
        app_record = _normalized_record(
            json.loads(app_records[0].read_text(encoding="utf-8"))
        )
        assert app_record["version"] == "2.1.0"
        assert app_record["build_number"] == 17
        assert "conda-model-runtime 0.1.0 py_16" in app_record["depends"]
        assert "qwen2.5-0.5b 1.0.0 gguf_q4km_*" in app_record["depends"]

        for package, expected_build_number in (
            ("conda-model-runtime", 16),
            ("conda-model-plugin", 20),
            ("llamacpp-engine", 17),
        ):
            package_records = list((prefix / "conda-meta").glob(f"{package}-*.json"))
            assert len(package_records) == 1, package_records
            package_record = _normalized_record(
                json.loads(package_records[0].read_text(encoding="utf-8"))
            )
            assert package_record["build_number"] == expected_build_number, (
                package_record
            )
            if package == "conda-model-plugin":
                assert "conda-model-runtime 0.1.0 py_16" in package_record["depends"]
            if package == "llamacpp-engine":
                assert "conda-model-runtime 0.1.0 py_16" in package_record["depends"]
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

        _assert_engine_descriptors(prefix)
        llama_records = list((prefix / "conda-meta").glob("llama.cpp-*.json"))
        assert len(llama_records) == 1, llama_records
        llama_record = json.loads(llama_records[0].read_text(encoding="utf-8"))
        assert llama_record["version"] == LLAMA_CPP_VERSIONS[ECOSYSTEM], llama_record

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
            weight_record = _normalized_record(
                json.loads(weight_records[0].read_text(encoding="utf-8"))
            )
            assert weight_record["build_number"] == 15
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
                RUNTIME_CHANNEL,
                "qwen2.5-0.5b-weights",
            )
            assert not model.exists()
            assert pointer.is_file()
        else:
            assert not model.exists()

        _in_prefix(conda, prefix, "cm", "--help")
        _in_prefix(conda, prefix, "doc-summarizer", "--help")
        if ECOSYSTEM == "main" and os.name != "nt":
            _in_prefix(conda, prefix, "model-swap", "--help")
        launcher_env = {
            **env,
            "CONDA_PREFIX": str(Path(temporary) / "unrelated"),
            "NOTES_QA_STORE": str(Path(temporary) / "notes-store"),
        }
        launcher_env.pop("CONDA_MODEL_PREFIX", None)
        launcher = command_dir / (
            "report-writer.exe" if os.name == "nt" else "report-writer"
        )
        _run([str(launcher), "--help"], env=launcher_env)
        if os.name != "nt":
            _run([str(command_dir / "notes-qa"), "--help"], env=launcher_env)
            _run([str(command_dir / "notes-qa"), "status"], env=launcher_env)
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
                RUNTIME_CHANNEL,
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
        _assert_airllm_thesis(
            interpreter, channel, python=args.python, solver=args.solver, env=env
        )
        _assert_diffusers_floor(
            interpreter, channel, python=args.python, solver=args.solver, env=env
        )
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
            RUNTIME_CHANNEL,
            "qwen2.5-0.5b",
        )
        assert not pointer.exists()
        _assert_engine_descriptors(prefix)
        assert not owned.exists()
        assert not receipts[0].exists()
        assert user_data.read_text(encoding="utf-8") == "keep"
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        _report_slowest_solves()
