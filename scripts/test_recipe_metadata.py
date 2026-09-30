#!/usr/bin/env python3
"""Check model package identities and solve relationships without fetching weights."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from conda.exceptions import UnsatisfiableError
from conda.models.match_spec import MatchSpec
from conda.models.records import PackageRecord
from conda.resolve import Resolve
from conda_build.api import render
from conda_build.config import Config

ROOT = Path(__file__).resolve().parent.parent
LLAMA_CPP_VERSIONS = {"main": "0.3.0.10760", "forge": "10751"}


def _render(name: str, config: Config, ecosystem: str) -> list[PackageRecord]:
    return [
        PackageRecord(channel="recipe-tests", **metadata.info_index())
        for metadata, _, _ in render(
            ROOT / "recipes" / name,
            config=config,
            variants={"ecosystem": [ecosystem]},
            finalize=False,
            bypass_env_check=True,
        )
        if not metadata.skip()
    ]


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
        ("conda-model-runtime", "py_2", 2, ["python >=3.10"]),
        (
            "conda-model-plugin",
            "py_2",
            2,
            [
                "python >=3.10",
                "conda >=25.5",
                "conda-model-runtime 0.1.0 py_2",
                "nvidia-ml-py",
            ],
        ),
        (
            "llamacpp-engine",
            "h2",
            2,
            ["llama.cpp >=0.0.10241,<0.0.10242", "conda-model-runtime 0.1.0 py_2"],
        ),
        ("qwen2.5-0.5b", "gguf_q4km_74a4da8", 4, ["llamacpp-engine 0.3.0 h2"]),
        (
            "doc-summarizer",
            "py_2",
            2,
            [
                "python >=3.10",
                "conda-model-runtime 0.1.0 py_2",
                "qwen2.5-0.5b 1.0.0 gguf_q4km_*",
            ],
        ),
        ("qwen2.5-0.5b-weights", "gguf_q4km_1", 1, ["qwen2.5-0.5b 1.0.0 gguf_q4km_*"]),
    )
    by_name = {record.name: record for record in current}
    installed = [
        PackageRecord.from_objects(
            by_name[name],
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
    current_llama = PackageRecord.from_objects(
        next(record for record in external if record.name == "llama.cpp"),
        version=llama_cpp_version,
    )
    records = [*current, *installed, *external, current_llama]
    result = Resolve({record: record for record in records}).install(
        [
            MatchSpec(name)
            for name in ("doc-summarizer", "conda-model-plugin", "qwen2.5-0.5b-weights")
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
        {path.parent.name for path in (ROOT / "recipes").glob("*/conda-model*.json")}
    )
    with tempfile.TemporaryDirectory(prefix="conda-model-metadata-") as temporary:
        config = Config(croot=temporary, set_build_id=False, no_download_source=True)
        # conda-build treats recipe-local load_file_data as needing downloaded source.
        # These renders read only recipe files, so provide a local input in its work
        # directory to avoid downloading model weights just to inspect metadata.
        shutil.copyfile(
            ROOT / "recipes/qwen2.5-0.5b/conda-model.json",
            Path(config.work_dir) / "conda-model.json",
        )
        models = [
            record
            for name in model_names
            for record in _render(name, config, ecosystem)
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
        update_records = [
            qwen,
            weights,
            app,
            *[
                record
                for name in (
                    "conda-model-runtime",
                    "conda-model-plugin",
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
