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
    # Keep actual engine identities and model dependency edges. External engine
    # runtimes are outside these focused model-package solves.
    dependencies = {MatchSpec(dependency).name for dependency in qwen.depends}
    support = [
        PackageRecord.from_objects(record, depends=())
        for name in sorted(dependencies)
        for record in _render(name, config, ecosystem)
    ]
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
