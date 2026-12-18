"""Builder selection, ecosystem isolation, and test policy."""

from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest


def load_builder():
    path = Path(__file__).resolve().parents[2] / "scripts/build_recipes.py"
    spec = importlib.util.spec_from_file_location("build_recipes", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("ecosystem", ["main", "forge"])
def test_batch_build_preserves_ecosystem_and_embedded_tests(
    tmp_path, monkeypatch, ecosystem
):
    builder = load_builder()
    recipes = tmp_path / "recipes"
    for name in ("conda-model-core", "qwen2.5-0.5b-weights", "doc-summarizer"):
        directory = recipes / name
        directory.mkdir(parents=True)
        (directory / "recipe.yaml").write_text("schema_version: 1\n")
    monkeypatch.setattr(builder, "ROOT", tmp_path)
    monkeypatch.setattr(builder, "rattler", lambda: "rattler-build")
    calls = []
    monkeypatch.setattr(builder, "_run", calls.append)
    builder.main(["--ecosystem", ecosystem])
    build = calls[1]
    assert build[:4] == ["rattler-build", "build", "--no-config", "--experimental"]
    assert f"ecosystem={ecosystem}" in build
    assert builder.CHANNELS[ecosystem] in build
    assert builder.CHANNELS["forge" if ecosystem == "main" else "main"] not in build
    assert str(tmp_path / builder.OUTPUT_DIRS[ecosystem]) in build
    assert str(recipes / "qwen2.5-0.5b-weights" / "recipe.yaml") not in build
    assert build[build.index("--test") + 1] == "skip"
    assert "--no-include-recipe" in build
    assert "--keep-build" not in build


def test_keep_build_uses_native_option_without_skipping_archive_tests(
    tmp_path, monkeypatch
):
    builder = load_builder()
    (tmp_path / "recipes").mkdir()
    monkeypatch.setattr(builder, "ROOT", tmp_path)
    monkeypatch.setattr(builder, "rattler", lambda: "rattler-build")
    calls = []
    monkeypatch.setattr(builder, "_run", calls.append)
    builder.main(["--keep-build"])
    assert "--keep-build" in calls[1]
    monkeypatch.setattr(
        builder, "_run", lambda _: (_ for _ in ()).throw(RuntimeError("build failed"))
    )
    with pytest.raises(RuntimeError, match="build failed"):
        builder.main(["--keep-build"])


def test_optional_weights_and_cpu_archive_tests(tmp_path, monkeypatch):
    builder = load_builder()
    recipes = tmp_path / "recipes"
    for name in ("conda-model-core", "qwen2.5-0.5b-weights", "doc-summarizer"):
        directory = recipes / name
        directory.mkdir(parents=True)
        (directory / "recipe.yaml").write_text("schema_version: 1\n")
    monkeypatch.setattr(builder, "ROOT", tmp_path)
    monkeypatch.setattr(builder, "rattler", lambda: "rattler-build")
    calls = []

    def run(command):
        calls.append(command)
        if command[:2] == ["rattler-build", "build"]:
            output = tmp_path / "channel/noarch"
            output.mkdir()
            (output / "repodata.json").write_text(
                json.dumps(
                    {
                        "packages.conda": {
                            "cpu.conda": {"depends": ["python >=3.10"]},
                            "cuda.conda": {"depends": ["__cuda >=12"]},
                        }
                    }
                )
            )

    monkeypatch.setattr(builder, "_run", run)
    tests = []
    monkeypatch.setattr(builder, "_run_test", lambda c: tests.append(c) or (0, b""))
    builder.main(["--include-model-weights"])
    assert str(recipes / "qwen2.5-0.5b-weights/recipe.yaml") in calls[1]
    assert len(tests) == 1
    assert tests[0][:2] == ["rattler-build", "test"]
    assert tests[0][3].endswith("cpu.conda")


def test_clean_build_retains_source_cache(tmp_path, monkeypatch):
    builder = load_builder()
    (tmp_path / "recipes").mkdir()
    output = tmp_path / "channel"
    cache = output / "src_cache/source"
    cache.parent.mkdir(parents=True)
    cache.write_bytes(b"verified source")
    (output / "stale.conda").write_bytes(b"stale")
    monkeypatch.setattr(builder, "ROOT", tmp_path)
    monkeypatch.setattr(builder, "rattler", lambda: "rattler-build")
    monkeypatch.setattr(builder, "_run", lambda _: None)
    builder.main([])
    assert cache.read_bytes() == b"verified source"
    assert not (output / "stale.conda").exists()


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


def test_changed_recipes_follow_git_and_shared_files(tmp_path, monkeypatch):
    builder = load_builder()
    recipes = tmp_path / "recipes"
    for name, text in (
        ("engine", "schema_version: 1\n"),
        ("model", "schema_version: 1\n"),
        ("model-weights", "context:\n  pointer_file: ../model/conda-model.json\n"),
    ):
        (recipes / name).mkdir(parents=True)
        (recipes / name / "recipe.yaml").write_text(text)
    (recipes / "model" / "conda-model.json").write_text("{}")
    (tmp_path / "pixi.lock").write_text("lock")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "base")
    monkeypatch.setattr(builder, "ROOT", tmp_path)

    assert builder.changed_recipes("HEAD") == set()
    (recipes / "model" / "conda-model.json").write_text('{"files": []}')
    assert builder.changed_recipes("HEAD") == {"model", "model-weights"}
    (tmp_path / "pixi.lock").write_text("new lock")
    assert builder.changed_recipes("HEAD") is None
    assert builder.changed_recipes("not-a-commit") is None


def test_packages_to_test_include_dependents():
    builder = load_builder()
    records = {
        "noarch/engine.conda": {"name": "engine", "depends": ["core >=0.2"]},
        "noarch/model.conda": {"name": "model", "depends": ["engine ==0.3.0 h1"]},
        "noarch/app.conda": {"name": "app", "depends": ["model 1.0.0 gguf_*"]},
        "noarch/other.conda": {"name": "other", "depends": ["core >=0.2"]},
        "noarch/core.conda": {"name": "core", "depends": ["python >=3.11"]},
    }
    assert builder.packages_to_test(records, None) == set(records)
    assert builder.packages_to_test(records, set()) == set()
    assert builder.packages_to_test(records, {"engine"}) == {
        "noarch/engine.conda",
        "noarch/model.conda",
        "noarch/app.conda",
    }


def test_package_tests_run_all_and_report_failures(monkeypatch):
    builder = load_builder()
    ran = []

    def run_test(command):
        ran.append(command[0])
        return (1 if command[0] == "bad" else 0), f"{command[0]} output\n".encode()

    monkeypatch.setattr(builder, "_run_test", run_test)
    with pytest.raises(RuntimeError, match="rattler-build test failed for bad.conda"):
        builder._test_packages(
            {"good.conda": ["good"], "bad.conda": ["bad"], "also.conda": ["also"]}, 2
        )
    assert sorted(ran) == ["also", "bad", "good"]


def test_changed_since_skips_unchanged_packages(tmp_path, monkeypatch, capsys):
    builder = load_builder()
    (tmp_path / "recipes").mkdir()
    monkeypatch.setattr(builder, "ROOT", tmp_path)
    monkeypatch.setattr(builder, "rattler", lambda: "rattler-build")

    def run(command):
        if command[:2] == ["rattler-build", "build"]:
            output = tmp_path / "channel/noarch"
            output.mkdir()
            records = {
                "engine-0.3.0-h1.conda": {"name": "engine", "depends": []},
                "model-1.0.0-0.conda": {"name": "model", "depends": ["engine"]},
                "app-1.0.0-0.conda": {"name": "app", "depends": []},
            }
            (output / "repodata.json").write_text(
                json.dumps({"packages.conda": records})
            )

    monkeypatch.setattr(builder, "_run", run)
    monkeypatch.setattr(builder, "changed_recipes", lambda base: {"engine"})
    tests = []
    monkeypatch.setattr(builder, "_run_test", lambda c: tests.append(c) or (0, b""))
    builder.main(["--changed-since", "abc123"])
    assert sorted(Path(c[3]).name for c in tests) == [
        "engine-0.3.0-h1.conda",
        "model-1.0.0-0.conda",
    ]
    assert "Testing 2 of 3 packages" in capsys.readouterr().out
