from __future__ import annotations

import json
import runpy
import subprocess
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def recipe_solves() -> dict[str, Any]:
    return runpy.run_path(Path(__file__).parents[1] / "scripts" / "test_recipes.py")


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
            "build": "laya_f16_891102d_1101",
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
        assert specs == ["laya-en-421m", "laya-en-421m[build=safetensors_*]"]
    else:
        with pytest.raises(AssertionError):
            check("conda", channel, python="3.13", solver="libmamba")
