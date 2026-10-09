#!/usr/bin/env python3
"""Build and test recipe-v1 packages against one approved runtime ecosystem."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHANNELS = {
    "main": "https://repo.anaconda.com/pkgs/main",
    "forge": "https://conda.anaconda.org/conda-forge",
}
OUTPUT_DIRS = {"main": "channel", "forge": "channel-forge"}
MODEL_WEIGHTS_RECIPE = "qwen2.5-0.5b-weights"


def rattler() -> str:
    executable = shutil.which(os.environ.get("RATTLER_BUILD", "rattler-build"))
    if not executable:
        raise RuntimeError(
            "Install rattler-build 0.76.1 or set RATTLER_BUILD to its path"
        )
    actual = subprocess.check_output([executable, "--version"], text=True).strip()
    if actual != "rattler-build 0.76.1":
        raise RuntimeError(f"Expected rattler-build 0.76.1, found {actual}")
    return executable


def render_recipes(ecosystem: str = "main", subdir: str | None = None) -> list[dict]:
    command = [
        rattler(),
        "build",
        "--no-config",
        "--experimental",
        "--render-only",
        "--recipe-dir",
        str(ROOT / "recipes"),
        "--variant",
        f"ecosystem={ecosystem}",
        "-c",
        CHANNELS[ecosystem],
    ]
    if subdir:
        command += ["--target-platform", subdir]
    with tempfile.TemporaryDirectory(prefix="model-render-") as temporary:
        result = subprocess.run(
            command + ["--output-dir", temporary],
            cwd=ROOT,
            check=True,
            stdout=subprocess.PIPE,
            text=True,
        )
    return json.loads(result.stdout)


def _run(command: list[str]) -> None:
    subprocess.run(command, cwd=ROOT, check=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ecosystem", choices=list(CHANNELS), default="main")
    parser.add_argument("--include-model-weights", action="store_true")
    parser.add_argument(
        "--test-cuda",
        action="store_true",
        help="Run GPU archive tests on a compatible host",
    )
    parser.add_argument(
        "--keep-build",
        action="store_true",
        help="Keep intermediate prefixes, avoiding macOS Finder cleanup races",
    )
    args = parser.parse_args(argv)
    ecosystem = args.ecosystem
    _run(
        [
            sys.executable,
            str(ROOT / "scripts/test_recipe_metadata.py"),
            "--ecosystem",
            ecosystem,
        ]
    )
    recipes = [
        path
        for path in sorted((ROOT / "recipes").glob("*/recipe.yaml"))
        if args.include_model_weights or path.parent.name != MODEL_WEIGHTS_RECIPE
    ]
    output = ROOT / OUTPUT_DIRS[ecosystem]
    # ponytail: clean archives and tests, retain only verified source downloads.
    if output.exists():
        for item in output.iterdir():
            if item.name == "src_cache" or (args.keep_build and item.name == "bld"):
                continue
            if item.is_dir():
                shutil.rmtree(item)
            else:
                item.unlink()
    output.mkdir(parents=True, exist_ok=True)
    _run(
        [
            rattler(),
            "build",
            "--no-config",
            "--experimental",
            *[argument for recipe in recipes for argument in ("--recipe", str(recipe))],
            "--output-dir",
            str(output),
            "--variant",
            f"ecosystem={ecosystem}",
            "--package-format",
            "conda",
            "--no-include-recipe",
            "--test",
            "skip",
            *(["--keep-build"] if args.keep_build else []),
            "-c",
            CHANNELS[ecosystem],
        ]
    )
    for repodata in sorted(output.glob("*/repodata.json")):
        for filename, record in sorted(
            json.loads(repodata.read_text()).get("packages.conda", {}).items()
        ):
            dependencies = {spec.split()[0] for spec in record.get("depends", [])}
            if not args.test_cuda and dependencies & {"__cuda", "vllm-engine"}:
                print(f"Skipping unverified GPU execution: {filename}", flush=True)
                continue
            _run(
                [
                    rattler(),
                    "test",
                    "--package-file",
                    str(repodata.parent / filename),
                    "-c",
                    output.as_uri(),
                    "-c",
                    CHANNELS[ecosystem],
                ]
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
