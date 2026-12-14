from __future__ import annotations

import json
import runpy
import subprocess
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def recipe_solves() -> dict[str, Any]:
    return runpy.run_path(Path(__file__).parents[2] / "scripts" / "test_recipes.py")


@pytest.mark.parametrize("ecosystem", ["main", "forge"])
def test_installed_engine_descriptor_matches_ecosystem(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    recipe_solves: dict[str, Any],
    ecosystem: str,
) -> None:
    check = recipe_solves["_assert_engine_descriptors"]
    monkeypatch.setitem(check.__globals__, "ECOSYSTEM", ecosystem)
    engine = "llamacpp-engine"
    relative = f"share/conda-model/engines/{engine}/conda-model-engine.json"
    installed = tmp_path / relative
    installed.parent.mkdir(parents=True)
    filename = (
        "conda-model-engine.json"
        if ecosystem == "main"
        else "conda-model-engine-forge.json"
    )
    source = Path(__file__).parents[2] / "recipes" / engine / filename
    installed.write_bytes(source.read_bytes())
    metadata = tmp_path / "conda-meta"
    metadata.mkdir()
    (metadata / f"{engine}-0.3.0-h17.json").write_text(
        json.dumps({"name": engine, "files": [relative]}), encoding="utf-8"
    )
    check(tmp_path)
    wrong_file = (
        "conda-model-engine-forge.json"
        if ecosystem == "main"
        else "conda-model-engine.json"
    )
    installed.write_bytes(source.with_name(wrong_file).read_bytes())
    with pytest.raises(AssertionError):
        check(tmp_path)
    malformed = json.loads(source.read_text(encoding="utf-8"))
    if ecosystem == "forge":
        malformed["run"]["decision"] = "systemone-server"
    else:
        malformed["serve"].pop("decision")
    installed.write_text(json.dumps(malformed), encoding="utf-8")
    forged_source = tmp_path / "recipes" / engine / filename
    forged_source.parent.mkdir(parents=True)
    forged_source.write_bytes(installed.read_bytes())
    monkeypatch.setitem(check.__globals__, "ROOT", tmp_path)
    with pytest.raises(AssertionError):
        check(tmp_path)


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        pytest.param(
            {"exception_name": name, field: "conflicting model-format builds"},
            True,
            id=f"{name}-{field}",
        )
        for name in (
            "UnsatisfiableError",
            "LibMambaUnsatisfiableError",
            "PackagesNotFoundError",
            "PackagesNotFoundInChannelsError",
        )
        for field in ("error", "message")
    ]
    + [
        pytest.param(
            {"exception_name": "CondaHTTPError", "error": "model-format HTTP 503"},
            None,
            id="network-failure",
        ),
        pytest.param(
            {"exception_name": "UnsatisfiableError", "message": "python conflict"},
            None,
            id="unrelated-conflict",
        ),
        pytest.param(
            {"exception_name": "PackagesNotFoundError", "error": "missing python"},
            None,
            id="unrelated-missing-package",
        ),
        pytest.param({"error": "model-format conflict"}, None, id="missing-type"),
        pytest.param("upstream unavailable", None, id="non-json-output"),
        pytest.param([], None, id="non-object-json"),
        pytest.param({}, False, id="successful-solve"),
    ],
)
def test_solve_fails_requires_expected_solver_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    recipe_solves: dict[str, Any],
    payload: object,
    expected: bool | None,
) -> None:
    calls: list[tuple[list[str], dict[str, Any]]] = []
    stdout = payload if isinstance(payload, str) else json.dumps(payload)
    failure = subprocess.CalledProcessError(1, ["conda"], output=stdout)

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append((command, kwargs))
        if expected is not False:
            raise failure
        return subprocess.CompletedProcess(command, 0, stdout=stdout)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setenv("RECIPE_SOLVE_INHERITED", "present")
    arguments = ("conda", tmp_path, "qwen2.5-0.5b[build=mlx_*]", "gemma-2-2b")
    options = {
        "reason": "model-format",
        "python": "3.10",
        "solver": "classic",
        "env": {"CONDA_OVERRIDE_GPU_MEM": "24"},
    }
    if expected is None:
        with pytest.raises(subprocess.CalledProcessError) as caught:
            recipe_solves["_solve_fails"](*arguments, **options)
        assert caught.value is failure
    else:
        assert recipe_solves["_solve_fails"](*arguments, **options) is expected

    assert len(calls) == 1
    command, kwargs = calls[0]
    assert command[command.index("--solver") + 1] == "classic"
    assert "python=3.10" in command
    assert command[-2:] == list(arguments[-2:])
    assert kwargs["env"]["CONDA_OVERRIDE_GPU_MEM"] == "24"
    assert kwargs["env"]["RECIPE_SOLVE_INHERITED"] == "present"


@pytest.mark.parametrize("subdir", ["linux-64", "win-64", "osx-arm64"])
@pytest.mark.parametrize("solver", ["libmamba", "classic"])
@pytest.mark.parametrize("ecosystem", ["main", "forge"])
def test_diffusers_solve_python_and_platform(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    recipe_solves: dict[str, Any],
    subdir: str,
    solver: str,
    ecosystem: str,
) -> None:
    check = recipe_solves["_assert_diffusers_solves"]
    runtime = check.__globals__["CHANNELS"][ecosystem]
    monkeypatch.setitem(check.__globals__, "RUNTIME_CHANNEL", runtime)
    monkeypatch.setitem(check.__globals__, "_host_subdir", lambda: subdir)
    calls: list[tuple[list[str], dict[str, Any]]] = []

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append((command, kwargs))
        cuda = kwargs["env"]["CONDA_OVERRIDE_CUDA"]
        names = {
            **dict.fromkeys(
                ("diffusers-engine", "conda-model-diffusers", "conda-model-runtime"),
                tmp_path.as_uri(),
            ),
            **dict.fromkeys(check.__globals__["DIFFUSERS_RUNTIME"], runtime),
        }
        link = [
            {"name": "z-image-turbo", "build": check.__globals__["DIFFUSERS_BUILD"]},
            *(
                {
                    "name": name,
                    "base_url": url,
                    "build": (
                        ("h_cuda_5" if cuda else "h_cpu_4")
                        if name == "diffusers-engine"
                        else ("cuda_0" if cuda else "cpu_0")
                    ),
                }
                for name, url in names.items()
            ),
        ]
        return subprocess.CompletedProcess(
            command, 0, stdout=json.dumps({"actions": {"LINK": link}})
        )

    monkeypatch.setattr(subprocess, "run", run)
    check("conda", tmp_path, python="3.13", solver=solver)
    expected = [("", "3.13")]
    if subdir != "osx-arm64":
        expected.append(("12.9", "3.12"))
    assert [
        (
            kwargs["env"]["CONDA_OVERRIDE_CUDA"],
            next(
                arg.removeprefix("python=")
                for arg in command
                if arg.startswith("python=")
            ),
        )
        for command, kwargs in calls
    ] == expected
    for command, kwargs in calls:
        assert command[command.index("--solver") + 1] == solver
        assert command[-1] == "z-image-turbo"
        assert kwargs["env"]["CONDA_REPODATA_FNS"] == "repodata.json"


@pytest.mark.parametrize("ecosystem", ["main", "forge"])
@pytest.mark.parametrize(
    ("solver", "engine_build", "torch_build", "ok"),
    [
        ("classic", "h_cpu_4", "cpu_0", True),
        ("classic", "h_cpu_4", "cuda_0", True),
        ("classic", "h_cuda_5", "cuda_0", True),
        ("libmamba", "h_cuda_5", "cuda_0", True),
        ("libmamba", "h_cpu_4", "cpu_0", False),
        ("classic", "h_cuda_5", "cpu_0", False),
        ("libmamba", "h_cuda_5", "cpu_0", False),
        ("classic", "h_other_2", "cuda_0", False),
        ("libmamba", "h_other_2", "cuda_0", False),
    ],
)
def test_diffusers_cuda_engine_selection(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    recipe_solves: dict[str, Any],
    ecosystem: str,
    solver: str,
    engine_build: str,
    torch_build: str,
    ok: bool,
) -> None:
    check = recipe_solves["_assert_diffusers_solves"]
    monkeypatch.setitem(check.__globals__, "_host_subdir", lambda: "linux-64")
    runtime = check.__globals__["CHANNELS"][ecosystem]
    monkeypatch.setitem(check.__globals__, "RUNTIME_CHANNEL", runtime)
    calls: list[str] = []

    def solve(*args: Any, **kwargs: Any) -> dict[str, dict]:
        cuda = kwargs["env"]["CONDA_OVERRIDE_CUDA"]
        calls.append(cuda)
        plan = {
            name: {"base_url": tmp_path.as_uri()}
            for name in (
                "diffusers-engine",
                "conda-model-diffusers",
                "conda-model-runtime",
            )
        }
        plan.update(
            {
                name: {"base_url": runtime}
                for name in check.__globals__["DIFFUSERS_RUNTIME"]
            }
        )
        plan["z-image-turbo"] = {"build": check.__globals__["DIFFUSERS_BUILD"]}
        plan["diffusers-engine"]["build"] = engine_build if cuda else "h_cpu_4"
        plan["pytorch"]["build"] = torch_build if cuda else "cpu_0"
        return plan

    monkeypatch.setitem(check.__globals__, "_dry_run_link_records", solve)
    if ok:
        check("conda", tmp_path, python="3.13", solver=solver)
    else:
        with pytest.raises(AssertionError):
            check("conda", tmp_path, python="3.13", solver=solver)
    assert calls == ["", "12.9"]


def _laya_link(channel: Path, runtime: str, **override: str) -> list[dict]:
    names = {
        **dict.fromkeys(
            ("laya-engine", "conda-model-laya", "laya", "conda-model-runtime"),
            channel.as_uri(),
        ),
        **dict.fromkeys(
            (
                "pytorch",
                "transformers",
                "safetensors",
                "huggingface_hub",
                "fastapi",
                "uvicorn",
            ),
            runtime,
        ),
        **override,
    }
    return [
        {
            "name": "laya-en-421m",
            "build": "laya_f16_891102d_1111",
            "base_url": channel.as_uri(),
        },
        *({"name": name, "build": "0", "base_url": url} for name, url in names.items()),
    ]


@pytest.mark.parametrize(
    "override,ok",
    [
        ({}, True),
        ({"pytorch": "https://conda.anaconda.org/third-party"}, False),
        ({"laya": "https://conda.anaconda.org/conda-forge"}, False),
        ({"airllm-engine": "file:///channel"}, False),
    ],
    ids=["ecosystem-only", "third-channel-torch", "laya-from-runtime", "airllm"],
)
def test_laya_solve_requires_the_blessed_channels(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    recipe_solves: dict[str, Any],
    override: dict,
    ok: bool,
) -> None:
    channel = tmp_path / "channel"
    runtime = recipe_solves["RUNTIME_CHANNEL"]
    specs: list[str] = []

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        specs.append(command[-1])
        if command[-1].endswith("[build=safetensors_*]"):
            error = {
                "exception_name": "LibMambaUnsatisfiableError",
                "message": command[-1],
            }
            raise subprocess.CalledProcessError(1, command, output=json.dumps(error))
        plan = {"actions": {"LINK": _laya_link(channel, runtime, **override)}}
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(plan))

    monkeypatch.setattr(subprocess, "run", run)
    check = recipe_solves["_assert_laya_solves"]
    if ok:
        check("conda", channel, python="3.13", solver="libmamba")
        assert specs == [
            "laya-en-421m[build=laya_*]",
            "laya-en-421m[build=safetensors_*]",
        ]
    else:
        with pytest.raises(AssertionError):
            check("conda", channel, python="3.13", solver="libmamba")


def _gguf_decision_link(
    channel: Path, runtime: str, name: str, build: str, **override: Any
) -> list[dict]:
    records = {
        name: {"build": build, "base_url": channel.as_uri()},
        "llamacpp-engine": {"build": "h17", "base_url": channel.as_uri()},
        "conda-model-runtime": {"build": "py_16", "base_url": channel.as_uri()},
        "llama.cpp": {
            "build": "cpu_openblas_0",
            "version": "0.6.0",
            "base_url": runtime,
        },
        **override,
    }
    return [
        {"name": key, "version": "1.0.0", **value} for key, value in records.items()
    ]


@pytest.mark.parametrize(
    "override,ok",
    [
        ({}, True),
        (
            {
                "llama.cpp": {
                    "build": "0",
                    "version": "0.3.0.10760",
                    "base_url": "https://repo.anaconda.com/pkgs/main",
                }
            },
            False,
        ),
        (
            {
                "llama.cpp": {
                    "build": "0",
                    "version": "0.6.0",
                    "base_url": "https://conda.anaconda.org/third-party",
                }
            },
            False,
        ),
        ({"llamacpp-engine": {"build": "h14", "base_url": "file:///x"}}, False),
        ({"laya-engine": {"build": "h8", "base_url": "file:///x"}}, False),
    ],
    ids=["main-ok", "old-llama-cpp", "third-channel", "old-engine", "laya-stack"],
)
def test_gguf_decision_builds_resolve_llama_cpp_0_6_on_main(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    recipe_solves: dict[str, Any],
    override: dict,
    ok: bool,
) -> None:
    channel = tmp_path / "channel"
    check = recipe_solves["_assert_decision_gguf_solves"]
    monkeypatch.setitem(check.__globals__, "ECOSYSTEM", "main")
    runtime = check.__globals__["CHANNELS"]["main"]
    monkeypatch.setitem(check.__globals__, "RUNTIME_CHANNEL", runtime)
    defaults = {
        name: builds[0]
        for name, builds in check.__globals__["DECISION_GGUF_MODELS"].items()
    }
    defaults["laya-en-421m"] = "gguf_q80_c06528c_111"
    specs: list[str] = []

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        spec = command[-1]
        specs.append(spec)
        name = spec.split("[", 1)[0]
        if spec == "laya-en-421m":
            link = [
                {
                    "name": name,
                    "version": "1.0.0",
                    "build": "laya_f16_891102d_1111",
                    "base_url": channel.as_uri(),
                }
            ]
        else:
            link = _gguf_decision_link(
                channel, runtime, name, defaults[name], **override
            )
        plan = {"actions": {"LINK": link}}
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(plan))

    monkeypatch.setattr(subprocess, "run", run)
    if ok:
        check("conda", channel, python="3.13", solver="libmamba")
        assert specs == [
            "laya-en-421m",
            "julia-1",
            "kev-0.8b",
            "kev-4b",
            "lev",
            "laya-en-421m[build=gguf_*]",
        ]
    else:
        with pytest.raises(AssertionError):
            check("conda", channel, python="3.13", solver="libmamba")


@pytest.mark.parametrize(
    "solver,subdir,ok",
    [
        ("classic", "osx-arm64", True),
        ("libmamba", "osx-arm64", False),
        ("classic", "linux-64", False),
    ],
    ids=["classic-osx-arm64", "libmamba-osx-arm64", "classic-linux-64"],
)
def test_bare_laya_gguf_default_only_under_classic_on_osx_arm64(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    recipe_solves: dict[str, Any],
    solver: str,
    subdir: str,
    ok: bool,
) -> None:
    """Classic on osx-arm64 avoids laya_f16's tracked `nomkl` (blas openblas) and may resolve a
    GGUF build; everywhere else the bare solve must resolve the laya_f16 default."""
    channel = tmp_path / "channel"
    check = recipe_solves["_assert_decision_gguf_solves"]
    monkeypatch.setitem(check.__globals__, "ECOSYSTEM", "main")
    monkeypatch.setitem(check.__globals__, "_host_subdir", lambda: subdir)
    runtime = check.__globals__["CHANNELS"]["main"]
    monkeypatch.setitem(check.__globals__, "RUNTIME_CHANNEL", runtime)
    defaults = {
        name: builds[0]
        for name, builds in check.__globals__["DECISION_GGUF_MODELS"].items()
    }
    defaults["laya-en-421m"] = "gguf_q80_c06528c_111"

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        name = command[-1].split("[", 1)[0]
        link = _gguf_decision_link(channel, runtime, name, defaults[name])
        plan = {"actions": {"LINK": link}}
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(plan))

    monkeypatch.setattr(subprocess, "run", run)
    if ok:
        check("conda", channel, python="3.10", solver=solver)
    else:
        with pytest.raises(AssertionError):
            check("conda", channel, python="3.10", solver=solver)


_MAIN = "https://repo.anaconda.com/pkgs/main"
_FORGE = "https://conda.anaconda.org/conda-forge"
_THIRD_PARTY = "https://conda.anaconda.org/third-party"
_WHISPER_SHARED = {
    "name": "whisper.cpp",
    "version": "1.9.5",
    "build": "h43ae400_0",
    "build_number": 0,
    "depends": ["__osx >=12.1", "libcxx >=20", "libllama >=0.6.0,<0.6.1.0a0"],
    "constrains": [],
}
# The pkgs/main rebuild published 2026-11-12: same version, newer libllama than llama.cpp 0.6.0.
_WHISPER_NEWER_LIBLLAMA = {
    **_WHISPER_SHARED,
    "build": "h43ae400_1",
    "build_number": 1,
    "depends": ["__osx >=12.1", "libcxx >=20", "libllama >=0.9.0,<0.9.1.0a0"],
}
_WHISPER_VENDORED = {
    "name": "whisper.cpp",
    "version": "1.9.3",
    "build": "h1b8b2da_0",
    "build_number": 0,
    "depends": ["__osx >=11.0", "libcxx >=21"],
    "constrains": ["llama.cpp <0.0.0a0"],
}


def _record(name: str, version: str, build: str, base_url: str) -> dict:
    return {
        "name": name,
        "version": version,
        "build_string": build,
        "build_number": int(build.rsplit("_", 1)[-1]) if "_" in build else 0,
        "base_url": base_url,
    }


def _whisper_run(
    channel: Path,
    runtime: str,
    whisper: dict,
    llama_version: str,
    *,
    combined: dict[str, dict] | None,
    calls: list[list[str]],
    candidates: list[dict] | None = None,
) -> Any:
    """Fake `conda create --dry-run` / `conda search` for the Whisper coexistence check.

    `whisper` is the build a Whisper-only solve selects; `candidates` are every whisper.cpp build
    on the runtime channel (default: just `whisper`). `combined` is the combined solve's plan
    overrides, or None for a refused combined solve."""
    candidates = [whisper] if candidates is None else candidates
    ours = channel.as_uri()
    whisper_link = _record("whisper.cpp", whisper["version"], whisper["build"], runtime)
    llama_stack = {
        "bge-small-en": _record(
            "bge-small-en", "1.0.0", "gguf_q4km_363a0a4_1015", ours
        ),
        "llamacpp-engine": _record("llamacpp-engine", "0.3.0", "h17", ours),
        "llama.cpp": _record("llama.cpp", llama_version, "mps_h404e123_100", runtime),
    }
    if whisper["depends"][-1].startswith("libllama"):
        llama_stack["libllama"] = _record(
            "libllama", "0.6.0", "mps_h404e123_100", runtime
        )
    whisper_stack = {
        "whisper-base-en": _record(
            "whisper-base-en", "1.0.0", "ggml_f16_a03779c_1014", ours
        ),
        "whispercpp-engine": _record("whispercpp-engine", "1.8.0", "h14", ours),
        "whisper.cpp": whisper_link,
    }

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        if command[1] == "search":
            spec = command[-1]
            records = (
                candidates
                if spec == "whisper.cpp >=1.8.4"
                else [
                    r
                    for r in candidates
                    if spec == f"whisper.cpp={r['version']}={r['build']}"
                ]
            )
            stdout = json.dumps({"whisper.cpp": records})
            return subprocess.CompletedProcess(command, 0, stdout=stdout)
        specs = command[
            next(i for i, a in enumerate(command) if a.startswith("python=")) + 1 :
        ]
        if specs == ["whisper-base-en", "whisper.cpp >=1.8.4"]:
            plan = whisper_stack
        elif specs == ["bge-small-en"]:
            plan = llama_stack
        elif combined is None:
            message = "conflict: whisper.cpp constrains llama.cpp <0.0.0a0"
            name = (
                "UnsatisfiableError"
                if "classic" in command
                else "LibMambaUnsatisfiableError"
            )
            error = {"exception_name": name, "message": message}
            raise subprocess.CalledProcessError(1, command, output=json.dumps(error))
        else:
            plan = {**whisper_stack, **llama_stack, **combined}
        stdout = json.dumps({"actions": {"LINK": list(plan.values())}})
        return subprocess.CompletedProcess(command, 0, stdout=stdout)

    return run


def _whisper_check(
    monkeypatch: pytest.MonkeyPatch, recipe_solves: dict[str, Any], ecosystem: str
) -> tuple[Any, str]:
    check = recipe_solves["_assert_whisper_llama_coexistence"]
    runtime = check.__globals__["CHANNELS"][ecosystem]
    monkeypatch.setitem(check.__globals__, "ECOSYSTEM", ecosystem)
    monkeypatch.setitem(check.__globals__, "RUNTIME_CHANNEL", runtime)
    return check, runtime


@pytest.mark.parametrize("solver", ["libmamba", "classic"])
def test_whisper_shared_libllama_coexists_with_llama_cpp(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    recipe_solves: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
    solver: str,
) -> None:
    channel = tmp_path / "channel"
    check, runtime = _whisper_check(monkeypatch, recipe_solves, "main")
    calls: list[list[str]] = []
    run = _whisper_run(
        channel, runtime, _WHISPER_SHARED, "0.6.0", combined={}, calls=calls
    )
    monkeypatch.setattr(subprocess, "run", run)
    check("conda", channel, python="3.13", solver=solver)
    assert calls[-1][-3:] == ["whisper-base-en", "whisper.cpp >=1.8.4", "bge-small-en"]
    assert any(command[1] == "search" for command in calls)
    output = capsys.readouterr().out
    assert "PASS: whisper.cpp=1.9.5=h43ae400_0 shares libllama 0.6.0" in output
    assert "Whisper-only solve selects" not in output


@pytest.mark.parametrize("solver", ["libmamba", "classic"])
def test_whisper_coexists_through_an_older_build_with_shared_libllama(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    recipe_solves: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
    solver: str,
) -> None:
    """A Whisper-only solve picks the libllama 0.9 rebuild, but an older build shares llama.cpp's
    libllama, so the combined solve must succeed with that build."""
    channel = tmp_path / "channel"
    check, runtime = _whisper_check(monkeypatch, recipe_solves, "main")
    older = _record("whisper.cpp", "1.9.5", "h43ae400_0", runtime)
    run = _whisper_run(
        channel,
        runtime,
        _WHISPER_NEWER_LIBLLAMA,
        "0.6.0",
        combined={"whisper.cpp": older},
        calls=[],
        candidates=[_WHISPER_SHARED, _WHISPER_NEWER_LIBLLAMA],
    )
    monkeypatch.setattr(subprocess, "run", run)
    check("conda", channel, python="3.13", solver=solver)
    output = capsys.readouterr().out
    assert "PASS: whisper.cpp=1.9.5=h43ae400_0 shares libllama 0.6.0" in output
    assert "Whisper-only solve selects whisper.cpp=1.9.5=h43ae400_1" in output


@pytest.mark.parametrize("solver", ["libmamba", "classic"])
def test_whisper_combined_solve_must_select_a_shared_libllama_build(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    recipe_solves: dict[str, Any],
    solver: str,
) -> None:
    channel = tmp_path / "channel"
    check, runtime = _whisper_check(monkeypatch, recipe_solves, "main")
    run = _whisper_run(
        channel,
        runtime,
        _WHISPER_NEWER_LIBLLAMA,
        "0.6.0",
        combined={},
        calls=[],
        candidates=[_WHISPER_SHARED, _WHISPER_NEWER_LIBLLAMA],
    )
    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(AssertionError):
        check("conda", channel, python="3.13", solver=solver)


@pytest.mark.parametrize("solver", ["libmamba", "classic"])
def test_whisper_without_a_shared_libllama_build_must_refuse_llama_cpp(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    recipe_solves: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
    solver: str,
) -> None:
    channel = tmp_path / "channel"
    check, runtime = _whisper_check(monkeypatch, recipe_solves, "main")
    run = _whisper_run(
        channel, runtime, _WHISPER_NEWER_LIBLLAMA, "0.6.0", combined=None, calls=[]
    )
    monkeypatch.setattr(subprocess, "run", run)
    check("conda", channel, python="3.13", solver=solver)
    assert "refuses llama.cpp" in capsys.readouterr().out


@pytest.mark.parametrize(
    "combined",
    [
        None,
        {"libllama": _record("libllama", "0.7.0", "mps_h1_100", _MAIN)},
        {"llama.cpp": _record("llama.cpp", "0.5.0", "mps_h1_100", _MAIN)},
        {"llama.cpp": _record("llama.cpp", "0.6.0", "mps_h1_100", _THIRD_PARTY)},
        {"whisper.cpp": _record("whisper.cpp", "1.9.5", "h43ae400_0", _FORGE)},
        {"whispercpp-engine": _record("whispercpp-engine", "1.8.0", "h11", _MAIN)},
    ],
    ids=[
        "combined-solve-fails",
        "mismatched-libllama",
        "wrong-llama-cpp",
        "third-channel-llama-cpp",
        "whisper-from-forge",
        "engine-from-runtime",
    ],
)
@pytest.mark.parametrize("solver", ["libmamba", "classic"])
def test_whisper_shared_libllama_requires_one_blessed_stack(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    recipe_solves: dict[str, Any],
    combined: dict[str, dict] | None,
    solver: str,
) -> None:
    channel = tmp_path / "channel"
    check, runtime = _whisper_check(monkeypatch, recipe_solves, "main")
    run = _whisper_run(
        channel, runtime, _WHISPER_SHARED, "0.6.0", combined=combined, calls=[]
    )
    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(AssertionError):
        check("conda", channel, python="3.13", solver=solver)


@pytest.mark.parametrize("refused", [True, False], ids=["refused", "coexists"])
@pytest.mark.parametrize("solver", ["libmamba", "classic"])
def test_whisper_vendored_ggml_must_refuse_llama_cpp(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    recipe_solves: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
    refused: bool,
    solver: str,
) -> None:
    channel = tmp_path / "channel"
    check, runtime = _whisper_check(monkeypatch, recipe_solves, "forge")
    calls: list[list[str]] = []
    run = _whisper_run(
        channel,
        runtime,
        _WHISPER_VENDORED,
        "10751",
        combined=None if refused else {},
        calls=calls,
    )
    monkeypatch.setattr(subprocess, "run", run)
    if not refused:
        with pytest.raises(AssertionError):
            check("conda", channel, python="3.13", solver=solver)
        return
    check("conda", channel, python="3.13", solver=solver)
    runtime_spec = (
        "whisper.cpp=1.9.3=h1b8b2da_0" if solver == "classic" else "whisper.cpp >=1.8.4"
    )
    assert calls[-1][-3:] == ["whisper-base-en", runtime_spec, "bge-small-en"]
    assert "refuses llama.cpp" in capsys.readouterr().out


def test_whisper_without_ggml_or_libllama_fails_loudly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, recipe_solves: dict[str, Any]
) -> None:
    channel = tmp_path / "channel"
    check, runtime = _whisper_check(monkeypatch, recipe_solves, "main")
    whisper = {**_WHISPER_VENDORED, "constrains": []}
    run = _whisper_run(channel, runtime, whisper, "0.6.0", combined={}, calls=[])
    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(AssertionError):
        check("conda", channel, python="3.13", solver="libmamba")


def test_gguf_decision_builds_do_not_resolve_on_forge(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, recipe_solves: dict[str, Any]
) -> None:
    check = recipe_solves["_assert_decision_gguf_solves"]
    monkeypatch.setitem(check.__globals__, "ECOSYSTEM", "forge")
    specs: list[str] = []

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        spec = command[-1]
        specs.append(spec)
        if spec == "laya-en-421m":
            link = [{"name": spec, "build": "laya_f16_891102d_1111"}]
            plan = {"actions": {"LINK": link}}
            return subprocess.CompletedProcess(command, 0, stdout=json.dumps(plan))
        error = {"exception_name": "PackagesNotFoundError", "message": spec}
        raise subprocess.CalledProcessError(1, command, output=json.dumps(error))

    monkeypatch.setattr(subprocess, "run", run)
    check("conda", tmp_path, python="3.13", solver="libmamba")
    assert len(specs) == 6
