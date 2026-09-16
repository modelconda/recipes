#!/usr/bin/env python3
"""Build the supported local channel from checked-in conda recipes."""

from __future__ import annotations

import argparse
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULTS = "https://repo.anaconda.com/pkgs/main"
BASE_RECIPES = (
    "conda-model-runtime",
    "conda-model-plugin",
    "llamacpp-engine",
    "mlx-engine",
    "model-format",
    "qwen2.5-0.5b",
    "gemma-2-2b",
    "doc-summarizer",
)
MODEL_WEIGHTS_RECIPE = "qwen2.5-0.5b-weights"
# Recipes that only build on Apple Silicon: mlx-engine pins mlx-lm (osx-arm64 only on pkgs/main),
# and the model's mlx format variant is `skip:`ped elsewhere, so it needs no engine off-Apple.
OSX_ARM64_ONLY_RECIPES = frozenset({"mlx-engine"})


def _is_osx_arm64() -> bool:
    return sys.platform == "darwin" and platform.machine() == "arm64"


def _run(command: list[str]) -> None:
    subprocess.run(command, cwd=ROOT, check=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--include-model-weights",
        action="store_true",
        help="build the optional package-owned Qwen GGUF",
    )
    args = parser.parse_args(argv)
    _run([sys.executable, str(ROOT / "scripts" / "test_recipe_metadata.py")])
    recipes = [
        name
        for name in BASE_RECIPES
        if _is_osx_arm64() or name not in OSX_ARM64_ONLY_RECIPES
    ]
    if args.include_model_weights:
        recipes.insert(recipes.index("doc-summarizer"), MODEL_WEIGHTS_RECIPE)

    output = ROOT / "channel"
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)

    conda = shutil.which("conda")
    if not conda:
        raise RuntimeError("conda is required to build recipes")

    for index, name in enumerate(recipes):
        channels = ["-c", DEFAULTS]
        if index:
            channels = ["-c", output.as_uri(), *channels]
        _run(
            [
                conda,
                "build",
                str(ROOT / "recipes" / name),
                "--output-folder",
                str(output),
                "--package-format",
                "2",
                "--no-anaconda-upload",
                "--override-channels",
                *channels,
            ]
        )
        _run([conda, "index", str(output)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
