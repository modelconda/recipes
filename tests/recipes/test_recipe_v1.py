import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest


def test_application_graph_has_v1_recipes() -> None:
    root = Path(__file__).resolve().parents[1]
    for name in (
        "conda-model-runtime",
        "conda-model-plugin",
        "llamacpp-engine",
        "model-format",
        "qwen2.5-0.5b",
        "doc-summarizer",
    ):
        recipe = root / "recipes" / name / "recipe.yaml"
        assert recipe.is_file(), name
        assert recipe.read_text().startswith("schema_version: 1\n")


@pytest.mark.parametrize("name", ["laya-en-421m", "z-image-turbo"])
def test_model_explicitly_installs_unlink_hooks(name) -> None:
    root = Path(__file__).resolve().parents[1]
    recipe = (root / f"recipes/{name}/recipe.yaml").read_text()
    assert f".{name}-pre-unlink.sh" in recipe
    assert f".{name}-pre-unlink.bat" in recipe
    assert (root / f"recipes/{name}/pre-unlink.sh").is_file()
    assert (root / f"recipes/{name}/pre-unlink.bat").is_file()


def _render(subdir: str, names: tuple[str, ...], tmp_path: Path, *variant: str) -> list:
    executable = shutil.which(os.environ.get("RATTLER_BUILD", "rattler-build"))
    if executable is None:
        pytest.skip("native rattler-build is not installed in the unit-test host")
    root = Path(__file__).resolve().parents[1]
    command = [
        executable,
        "build",
        "--no-config",
        "--experimental",
        "--render-only",
        "--target-platform",
        subdir,
        "--output-dir",
        str(tmp_path),
        *variant,
    ]
    for name in names:
        command += ["--recipe", str(root / "recipes" / name)]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


@pytest.mark.parametrize("subdir", ["osx-arm64", "linux-64", "linux-aarch64", "win-64"])
@pytest.mark.parametrize("ecosystem", ["main", "forge"])
def test_diffusers_stack_renders_for_its_subdirs(subdir, ecosystem, tmp_path) -> None:
    rows = _render(
        subdir,
        ("conda-model-diffusers", "diffusers-engine", "z-image-turbo"),
        tmp_path,
        "--variant",
        f"ecosystem={ecosystem}",
    )
    builds = sorted(
        (row["recipe"]["package"]["name"], row["recipe"]["build"]["string"])
        for row in rows
    )
    expected = [
        ("conda-model-diffusers", "py_2"),
        ("diffusers-engine", "h_cpu_1"),
        ("diffusers-engine", "h_cuda_2"),
    ]
    if subdir != "linux-aarch64":
        expected.append(("z-image-turbo", "diffusers_f32_328a91d_1102"))
    assert builds == sorted(expected)
    engines = {
        row["recipe"]["build"]["string"]: row["recipe"]["requirements"]["run"]
        for row in rows
        if row["recipe"]["package"]["name"] == "diffusers-engine"
    }
    cuda_torch = "pytorch * gpu_cuda*" if ecosystem == "main" else "pytorch * cuda*"
    assert cuda_torch in engines["h_cuda_2"] and "__cuda >=12" in engines["h_cuda_2"]
    assert "pytorch" in engines["h_cpu_1"]
    assert not any(str(dep).startswith("__cuda") for dep in engines["h_cpu_1"])


@pytest.mark.parametrize("subdir", ["osx-arm64", "linux-64", "linux-aarch64", "win-64"])
def test_noarch_wrappers_preserve_supported_build_hosts(subdir, tmp_path) -> None:
    executable = shutil.which(os.environ.get("RATTLER_BUILD", "rattler-build"))
    if executable is None:
        pytest.skip("native rattler-build is not installed in the unit-test host")
    root = Path(__file__).resolve().parents[1]
    command = [
        executable,
        "build",
        "--no-config",
        "--experimental",
        "--render-only",
        "--target-platform",
        subdir,
        "--output-dir",
        str(tmp_path),
    ]
    for name in ("mlx-engine", "airllm", "conda-model-airllm"):
        command += ["--recipe", str(root / "recipes" / name)]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    names = {row["recipe"]["package"]["name"] for row in json.loads(result.stdout)}
    expected = (
        {"mlx-engine", "airllm", "conda-model-airllm"}
        if subdir == "osx-arm64"
        else ({"airllm", "conda-model-airllm"} if subdir == "linux-64" else set())
    )
    assert names == expected
