import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


def test_application_graph_has_v1_recipes() -> None:
    root = Path(__file__).resolve().parents[2]
    for name in (
        "conda-model-core",
        "conda-model",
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
    root = Path(__file__).resolve().parents[2]
    recipe = (root / f"recipes/{name}/recipe.yaml").read_text()
    assert f".{name}-pre-unlink.sh" in recipe
    assert f".{name}-pre-unlink.bat" in recipe
    assert (root / f"recipes/{name}/pre-unlink.sh").is_file()
    assert (root / f"recipes/{name}/pre-unlink.bat").is_file()


def _requirement_specs(node):
    if isinstance(node, str):
        yield node
    elif isinstance(node, list):
        for item in node:
            yield from _requirement_specs(item)
    elif isinstance(node, dict):
        for branch in ("then", "else"):
            yield from _requirement_specs(node.get(branch, []))


def test_run_requirements_use_no_bracket_fields() -> None:
    """libmamba and micromamba ignore bracket fields such as build_number in package metadata, so
    a run requirement or constraint written with them is not enforced there."""
    offenders = []
    for path in sorted((ROOT / "recipes").glob("*/recipe.yaml")):
        requirements = yaml.safe_load(path.read_text(encoding="utf-8")).get(
            "requirements", {}
        )
        for section in ("run", "run_constraints"):
            for spec in _requirement_specs(requirements.get(section, [])):
                if "[" in re.sub(r"\$\{\{.*?\}\}", "", spec):
                    offenders.append(f"{path.parent.name} {section}: {spec}")
    assert not offenders, offenders


def _render(subdir: str, names: tuple[str, ...], tmp_path: Path, *variant: str) -> list:
    executable = shutil.which(os.environ.get("RATTLER_BUILD", "rattler-build"))
    if executable is None:
        pytest.skip("native rattler-build is not installed in the unit-test host")
    root = Path(__file__).resolve().parents[2]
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
def test_llamacpp_recipe_selects_ecosystem_capabilities(subdir, ecosystem, tmp_path):
    rows = _render(
        subdir,
        ("llamacpp-engine",),
        tmp_path,
        "--variant",
        f"ecosystem={ecosystem}",
    )
    assert len(rows) == 1
    recipe = rows[0]["recipe"]
    descriptor = json.loads(
        (ROOT / "recipes" / "llamacpp-engine" / "conda-model-engine.json").read_text(
            encoding="utf-8"
        )
    )
    assert descriptor["run"]["decision"] == "systemone-server"
    assert "decision" in descriptor["serve"]
    copy_commands = [c for c in recipe["build"]["script"] if "conda-model-engine" in c]
    assert len(copy_commands) == 1
    assert "conda-model-engine.json" in copy_commands[0]
    expected_pin = (
        "llama.cpp >=0.6.0,<0.6.1"
        if ecosystem == "main"
        else "llama.cpp >=13209,<13210 *_3"
    )
    assert expected_pin in recipe["requirements"]["run"]
    assert recipe["build"]["number"] == 1
    assert recipe["build"]["string"] == "h1"


def test_recipe_openai_request_models():
    expected = {
        "llamacpp-engine": "${MODEL_ID}",
        "mlx-engine": "${WEIGHTS}",
        "vllm-engine": "${WEIGHTS}",
    }
    found = set()
    for path in (ROOT / "recipes").glob("*/conda-model-engine*.json"):
        descriptor = json.loads(path.read_text(encoding="utf-8"))
        for task, entry in descriptor.get("serve", {}).items():
            if entry["protocol"] == "openai":
                assert entry["request_model"] == expected[descriptor["engine"]], path
                found.add((descriptor["engine"], task, path.name))
    assert found == {
        ("llamacpp-engine", "text-generation", "conda-model-engine.json"),
        ("mlx-engine", "text-generation", "conda-model-engine.json"),
        ("vllm-engine", "text-generation", "conda-model-engine.json"),
    }


def test_recipe_pointer_engine_args_do_not_override_request_model():
    for path in (ROOT / "recipes").glob("*/conda-model*.json"):
        if path.name.startswith("conda-model-engine"):
            continue
        pointer = json.loads(path.read_text(encoding="utf-8"))
        for arg in pointer.get("engine_args", []):
            assert arg.split("=", 1)[0] not in {
                "--served-model-name",
                "--alias",
                "-a",
            }, path


@pytest.mark.parametrize("subdir", ["osx-arm64", "linux-64", "linux-aarch64", "win-64"])
@pytest.mark.parametrize("ecosystem", ["main", "forge"])
def test_decision_recipe_builds_render_on_both_ecosystems(subdir, ecosystem, tmp_path):
    models = ("laya-en-421m", "julia-1", "kev-0.8b", "kev-4b", "lev")
    rows = _render(subdir, models, tmp_path, "--variant", f"ecosystem={ecosystem}")
    builds = {
        (row["recipe"]["package"]["name"], row["recipe"]["build"]["string"])
        for row in rows
    }
    laya = {build for name, build in builds if name == "laya-en-421m"}
    assert laya == {"gguf_q80_c06528c_1101", "gguf_bf16_edeea94_1001"}
    for model in models[1:]:
        assert len([build for name, build in builds if name == model]) == 2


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
        ("conda-model-diffusers", "py_0"),
        ("diffusers-engine", "h_cpu_0"),
        ("diffusers-engine", "h_cuda_1"),
    ]
    if subdir != "linux-aarch64":
        expected.append(("z-image-turbo", "diffusers_f32_328a91d_1100"))
    assert builds == sorted(expected)
    engines = {
        row["recipe"]["build"]["string"]: row["recipe"]["requirements"]["run"]
        for row in rows
        if row["recipe"]["package"]["name"] == "diffusers-engine"
    }
    cuda_torch = "pytorch * gpu_cuda*" if ecosystem == "main" else "pytorch * cuda*"
    assert cuda_torch in engines["h_cuda_1"] and "__cuda >=12" in engines["h_cuda_1"]
    assert "pytorch" in engines["h_cpu_0"]
    assert not any(str(dep).startswith("__cuda") for dep in engines["h_cpu_0"])


@pytest.mark.parametrize("subdir", ["osx-arm64", "linux-64", "linux-aarch64", "win-64"])
def test_noarch_wrappers_preserve_supported_build_hosts(subdir, tmp_path) -> None:
    executable = shutil.which(os.environ.get("RATTLER_BUILD", "rattler-build"))
    if executable is None:
        pytest.skip("native rattler-build is not installed in the unit-test host")
    root = Path(__file__).resolve().parents[2]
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
