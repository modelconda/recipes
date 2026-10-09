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


def test_laya_model_explicitly_installs_unlink_hooks() -> None:
    root = Path(__file__).resolve().parents[1]
    recipe = (root / "recipes/laya-en-421m/recipe.yaml").read_text()
    assert ".laya-en-421m-pre-unlink.sh" in recipe
    assert ".laya-en-421m-pre-unlink.bat" in recipe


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
