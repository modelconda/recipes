from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from types import ModuleType


@pytest.fixture
def build_recipes() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "scripts" / "build_recipes.py"
    spec = importlib.util.spec_from_file_location("build_recipes", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "recipe,expected",
    [
        (
            "onnx-engine",
            [
                ({"cuda_enabled": [False], "ecosystem": ["main"]}, False),
                ({"cuda_enabled": [True], "ecosystem": ["main"]}, True),
            ],
        ),
        ("llamacpp-engine", [({"ecosystem": ["main"]}, False)]),
        (
            "qwen2.5-0.5b",
            [
                ({"format": ["gguf", "mlx", "safetensors"]}, False),
                ({"format": ["gptq"]}, True),
            ],
        ),
        (
            "qwen2.5-7b",
            [({"format": ["gguf", "mlx"]}, False), ({"format": ["gptq"]}, True)],
        ),
        (
            "llama-3.1-8b",
            [({"format": ["gguf", "mlx"]}, False), ({"format": ["gptq"]}, True)],
        ),
        ("whispercpp-engine", [(None, False)]),
        ("vllm-engine", [(None, True)]),
        ("airllm", [(None, False)]),
        ("conda-model-airllm", [(None, False)]),
        ("airllm-engine", [(None, False)]),
        ("tinyllama-1.1b", [(None, False)]),
        ("llama-3.3-70b", [(None, False)]),
    ],
)
def test_build_recipe_tests_every_cpu_variant(
    recipe: str,
    expected: list[tuple[dict[str, list[str | bool]] | None, bool]],
    build_recipes: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []
    monkeypatch.setattr(build_recipes.sys, "platform", "linux")
    monkeypatch.setattr(build_recipes.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(build_recipes, "ROOT", tmp_path)
    monkeypatch.setattr(build_recipes, "BASE_RECIPES", (recipe,))
    monkeypatch.setattr(build_recipes, "_include", lambda name: True)
    monkeypatch.setattr(build_recipes.shutil, "which", lambda name: "conda")
    monkeypatch.setattr(build_recipes, "_run", calls.append)

    assert build_recipes.main([]) == 0
    builds = [argv for argv in calls if argv[1] == "build"]
    actual = [
        (
            json.loads(argv[argv.index("--variants") + 1])
            if "--variants" in argv
            else None,
            "--no-test" in argv,
        )
        for argv in builds
    ]
    assert actual == expected


@pytest.mark.parametrize(
    "platform,expected", [("win32", False), ("linux", True), ("darwin", True)]
)
def test_build_notes_qa_only_on_unix(
    platform: str,
    expected: bool,
    build_recipes: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(build_recipes.sys, "platform", platform)

    assert build_recipes._include("notes-qa") is expected


@pytest.mark.parametrize("machine", ["arm64", "aarch64"])
def test_build_omits_unavailable_cuda_vllm(
    machine: str, build_recipes: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(build_recipes.sys, "platform", "linux")
    monkeypatch.setattr(build_recipes.platform, "machine", lambda: machine)

    assert not build_recipes._include("vllm-engine")
    assert build_recipes._build_jobs("qwen2.5-0.5b", "main") == (
        ({"format": ["gguf", "mlx", "safetensors"]}, False),
    )


@pytest.mark.parametrize(
    "platform,machine,expected",
    [
        ("linux", "x86_64", True),
        ("darwin", "arm64", True),
        ("linux", "aarch64", False),
        ("darwin", "x86_64", False),
        ("win32", "AMD64", False),
    ],
)
@pytest.mark.parametrize(
    "recipe", ["airllm", "conda-model-airllm", "airllm-engine", "tinyllama-1.1b"]
)
def test_build_airllm_only_on_linux_64_and_osx_arm64(
    recipe: str,
    platform: str,
    machine: str,
    expected: bool,
    build_recipes: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(build_recipes.sys, "platform", platform)
    monkeypatch.setattr(build_recipes.platform, "machine", lambda: machine)

    assert build_recipes._include(recipe) is expected


def test_airllm_builds_before_the_models_that_depend_on_it(
    build_recipes: ModuleType,
) -> None:
    order = list(build_recipes.BASE_RECIPES)

    assert order.index("conda-model-runtime") < order.index("conda-model-airllm")
    assert order.index("airllm") < order.index("conda-model-airllm")
    assert order.index("conda-model-airllm") < order.index("airllm-engine")
    assert order.index("airllm-engine") < order.index("model-format")
    assert order.index("airllm-engine") < order.index("qwen2.5-0.5b")
    assert order.index("airllm-engine") < order.index("tinyllama-1.1b")


@pytest.mark.parametrize(
    "platform,machine",
    [
        ("linux", "x86_64"),
        ("linux", "aarch64"),
        ("darwin", "arm64"),
        ("win32", "AMD64"),
    ],
)
@pytest.mark.parametrize(
    "recipe", ["laya", "conda-model-laya", "laya-engine", "laya-en-421m"]
)
def test_build_laya_on_every_subdir(
    recipe: str,
    platform: str,
    machine: str,
    build_recipes: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(build_recipes.sys, "platform", platform)
    monkeypatch.setattr(build_recipes.platform, "machine", lambda: machine)

    assert build_recipes._include(recipe)
    assert build_recipes._build_jobs(recipe, "main") == ((None, False),)


def test_laya_builds_before_the_model_that_depends_on_it(
    build_recipes: ModuleType,
) -> None:
    order = list(build_recipes.BASE_RECIPES)

    assert order.index("conda-model-runtime") < order.index("conda-model-laya")
    assert order.index("airllm-engine") < order.index("laya")
    assert order.index("laya") < order.index("conda-model-laya")
    assert order.index("conda-model-laya") < order.index("laya-engine")
    assert order.index("laya-engine") < order.index("model-format")
    assert order.index("model-format") < order.index("laya-en-421m")
    assert order.index("laya-en-421m") < order.index("doc-summarizer")
