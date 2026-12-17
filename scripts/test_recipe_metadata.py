#!/usr/bin/env python3
"""Check model package identities and solve relationships without fetching weights."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from build_recipes import render_recipes
from conda.exceptions import UnsatisfiableError
from conda.models.match_spec import MatchSpec
from conda.models.records import PackageRecord
from conda.resolve import Resolve

ROOT = Path(__file__).resolve().parent.parent
LLAMA_CPP_VERSIONS = {"main": "0.6.0", "forge": "13209"}


def _render(name: str, rendered: list[dict], ecosystem: str) -> list[PackageRecord]:
    result = []
    for row in rendered:
        recipe = row["recipe"]
        if recipe["package"]["name"] != name:
            continue
        build, requirements = recipe["build"], recipe.get("requirements", {})
        result.append(
            PackageRecord(
                channel="recipe-tests",
                name=name,
                version=str(recipe["package"]["version"]),
                build=build["string"],
                build_number=int(build["number"]),
                subdir=row["build_configuration"]["target_platform"],
                depends=requirements.get("run", []),
                constrains=requirements.get("run_constraints", []),
                noarch=build.get("noarch"),
            )
        )
    return result


def _solve(records: list[PackageRecord], *specs: str) -> list[PackageRecord]:
    return Resolve({record: record for record in records}).solve(
        [MatchSpec(spec) for spec in specs]
    )


def _assert_unsatisfiable(records: list[PackageRecord], *specs: str) -> None:
    try:
        result = _solve(records, *specs)
    except UnsatisfiableError:
        return
    raise AssertionError(
        f"unexpected solution for {specs}: {[record.dist_str() for record in result]}"
    )


def _assert_existing_update(
    current: list[PackageRecord], llama_cpp_version: str
) -> None:
    # These identities and dependencies were emitted by the original #35 recipes.
    previous = (
        ("conda-model-core", "py_2", 2, ["python >=3.10"]),
        (
            "conda-model",
            "py_2",
            2,
            [
                "python >=3.10",
                "conda >=25.5",
                "conda-model-core 0.1.0 py_2",
                "nvidia-ml-py",
            ],
        ),
        (
            "llamacpp-engine",
            "h2",
            2,
            ["llama.cpp >=0.0.10241,<0.0.10242", "conda-model-core 0.1.0 py_2"],
        ),
        ("qwen2.5-0.5b", "gguf_q4km_74a4da8", 4, ["llamacpp-engine 0.3.0 h2"]),
        (
            "doc-summarizer",
            "py_2",
            2,
            [
                "python >=3.10",
                "conda-model-core 0.1.0 py_2",
                "qwen2.5-0.5b 1.0.0 gguf_q4km_*",
            ],
        ),
        ("qwen2.5-0.5b-weights", "gguf_q4km_1", 1, ["qwen2.5-0.5b 1.0.0 gguf_q4km_*"]),
    )
    by_name = {record.name: record for record in current}
    previous_versions = {"conda-model-core": "0.1.0"}
    installed = [
        PackageRecord.from_objects(
            by_name[name],
            version=previous_versions.get(name, by_name[name].version),
            build=build,
            build_number=number,
            depends=depends,
            constrains=(),
        )
        for name, build, number, depends in previous
    ]
    for record in installed:
        assert by_name[record.name] != record, (
            f"reused package identity: {record.dist_str()}"
        )
    # External runtime resolution is covered by the recipe installation tests.
    external = [
        PackageRecord(
            name=name,
            version=version,
            build="0",
            build_number=0,
            channel="recipe-tests",
            subdir="noarch",
        )
        for name, version in (
            ("python", "3.13"),
            ("conda", "26.7.1"),
            ("nvidia-ml-py", "13"),
            ("llama.cpp", "0.0.10241"),
        )
    ]
    # The forge engine also excludes broken builds by number, so use a recent build here.
    current_llama = PackageRecord.from_objects(
        next(record for record in external if record.name == "llama.cpp"),
        version=llama_cpp_version,
        build="9",
        build_number=9,
    )
    records = [*current, *installed, *external, current_llama]
    result = Resolve({record: record for record in records}).install(
        [
            MatchSpec(name)
            for name in ("doc-summarizer", "conda-model", "qwen2.5-0.5b-weights")
        ],
        installed=[*installed, *external],
    )
    for name, _, _, _ in previous:
        assert by_name[name] in result, f"update retained old {name}: {result}"
    assert current_llama in result, (
        f"update retained the old llama.cpp runtime: {result}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ecosystem",
        choices=("main", "forge"),
        default="main",
        help="channel ecosystem the recipes are rendered for (default: main)",
    )
    args = parser.parse_args(argv)
    ecosystem = args.ecosystem
    model_names = sorted(
        {path.parent.name for path in (ROOT / "recipes").glob("*/conda-model.json*")}
    )
    config = render_recipes(ecosystem)
    models = [
        record for name in model_names for record in _render(name, config, ecosystem)
    ]
    qwen = next(
        record
        for record in models
        if record.name == "qwen2.5-0.5b" and record.build.startswith("gguf_q4km_")
    )
    weights = _render("qwen2.5-0.5b-weights", config, ecosystem)[0]
    app = _render("doc-summarizer", config, ecosystem)[0]
    swap = _render("model-swap", config, ecosystem)
    if swap:
        assert ecosystem == "main", swap
        assert len(swap) == 1, swap
        assert swap[0].build == "py_5" and swap[0].build_number == 5
        assert MatchSpec("llama-swap ==262") in [
            MatchSpec(dep) for dep in swap[0].depends
        ]
        assert MatchSpec("conda-model-core >=0.2,<0.3") in [
            MatchSpec(dep) for dep in swap[0].depends
        ]
        assert MatchSpec("__unix") in [MatchSpec(dep) for dep in swap[0].depends]
    elif ecosystem == "main":
        import sys

        assert sys.platform == "win32", "model-swap missing from main"
    # Keep actual engine identities and model dependency edges. External engine
    # runtimes are outside these focused model-package solves.
    dependencies = {MatchSpec(dependency).name for dependency in qwen.depends}
    support = [
        PackageRecord.from_objects(record, depends=())
        for name in sorted(dependencies)
        for record in _render(name, config, ecosystem)
    ]
    update_records = [
        qwen,
        weights,
        app,
        *[
            record
            for name in (
                "conda-model-core",
                "conda-model",
                "llamacpp-engine",
            )
            for record in _render(name, config, ecosystem)
        ],
    ]
    if (ROOT / "recipes/model-format").is_dir():
        update_records.extend(_render("model-format", config, ecosystem))

    for current, old_name, old_build in (
        (qwen, "qwen2.5-0.5b-gguf", "q4_k_m_4"),
        (weights, "qwen2.5-0.5b-gguf-weights", "q4_k_m_1"),
    ):
        old = PackageRecord(
            name=old_name,
            version="1.0.0",
            build=old_build,
            build_number=int(old_build.rsplit("_", 1)[1]),
            channel="recipe-tests",
            subdir=current.subdir,
        )
        records = [qwen, weights, old, *support]
        assert _solve(records, current.name)
        _assert_unsatisfiable(records, current.name, old_name)
    print("PASS: renamed packages exclude their former file owners")

    previous_app = PackageRecord.from_objects(
        app, version="2.1.0", build="py_2", build_number=2
    )
    assert app != previous_app, "doc-summarizer reuses the previous package identity"
    print("PASS: application dependency changes have a new package identity")
    _assert_existing_update(update_records, LLAMA_CPP_VERSIONS[ecosystem])
    print("PASS: installed packages update through the complete dependency chain")

    for record in models:
        assert record.build == record.build.lower(), record.dist_str()
        assert record.build.endswith(f"_{record.build_number}"), record.dist_str()
    print("PASS: model artifact names include their build numbers")

    pointer = json.loads(
        (ROOT / "recipes/qwen2.5-0.5b/conda-model.json").read_text(encoding="utf-8")
    )
    digest = pointer["files"][0]["source_sha256"][:7]
    incompatible_digest = "0000000" if digest != "0000000" else "1111111"
    rebuilt = PackageRecord.from_objects(
        qwen,
        build=f"gguf_q4km_{digest}_{qwen.build_number + 1}",
        build_number=qwen.build_number + 1,
    )
    incompatible = PackageRecord.from_objects(
        qwen,
        build=f"gguf_q4km_{incompatible_digest}_{qwen.build_number + 2}",
        build_number=qwen.build_number + 2,
    )
    records = [rebuilt, incompatible, weights, *support]
    result = _solve(records, weights.name)
    assert rebuilt in result and incompatible not in result, result
    _assert_unsatisfiable(
        records, weights.name, f"{qwen.name}={qwen.version}={incompatible.build}"
    )
    print(
        "PASS: offline weights require matching content and permit compatible rebuilds"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
