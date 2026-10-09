"""Builder selection, ecosystem isolation, and test policy."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


def load_builder():
    path = Path(__file__).resolve().parents[1] / "scripts/build_recipes.py"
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
    for name in ("conda-model-runtime", "qwen2.5-0.5b-weights", "doc-summarizer"):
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
    for name in ("conda-model-runtime", "qwen2.5-0.5b-weights", "doc-summarizer"):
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
    builder.main(["--include-model-weights"])
    assert str(recipes / "qwen2.5-0.5b-weights/recipe.yaml") in calls[1]
    tests = [call for call in calls if call[:2] == ["rattler-build", "test"]]
    assert len(tests) == 1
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
