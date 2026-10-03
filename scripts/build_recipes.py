#!/usr/bin/env python3
"""Build the supported local channel from checked-in conda recipes.

Two channels are built from the same recipe tree, one per ecosystem: `--ecosystem main` writes
`./channel` and resolves the real runtimes (llama.cpp, onnxruntime, vllm, mlx-lm, whisper.cpp)
from defaults/pkgs/main; `--ecosystem forge` writes `./channel-forge` and resolves them from
conda-forge. Only the engine recipes that pin a runtime in a channel-specific version namespace
(llamacpp-engine, onnx-engine) render differently per ecosystem; every other package is identical
across the two channels.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHANNELS = {
    "main": "https://repo.anaconda.com/pkgs/main",
    "forge": "https://conda.anaconda.org/conda-forge",
}
OUTPUT_DIRS = {"main": "channel", "forge": "channel-forge"}
# Dependency order: runtime + plugin, then engines, then the format mutex, then models (each solved
# against the engines above it at test time), then consumer apps (solved against their models).
BASE_RECIPES = (
    "conda-model-runtime",
    "conda-model-plugin",
    # Engines
    "llamacpp-engine",
    "onnx-engine",
    "mlx-engine",
    "vllm-engine",
    "whispercpp-engine",
    # AirLLM: the library (noarch python from the PyPI sdist), our adapter, then the engine contract
    "airllm",
    "conda-model-airllm",
    "airllm-engine",
    # Laya (interim decision engine, same layout): library, our adapter, then the engine contract
    "laya",
    "conda-model-laya",
    "laya-engine",
    # Format mutex metapackage
    "model-format",
    # Models (bare names; format/quant are build-string variants)
    "qwen2.5-0.5b",
    "gemma-2-2b",
    "qwen2.5-7b",
    "llama-3.1-8b",
    "mistral-7b",
    "phi-3.5-mini",
    "ling-mini-2.0",
    "gemma-2-27b",
    "llama-3.3-70b",
    "tinyllama-1.1b",
    "qwen2-vl-2b",
    "bge-small-en",
    "phi-3-mini",
    "whisper-base-en",
    "laya-en-421m",
    # Consumer apps
    "doc-summarizer",
    "notes-qa",
    "report-writer",
)
MODEL_WEIGHTS_RECIPE = "qwen2.5-0.5b-weights"
# Recipes that only build on Apple Silicon: mlx-engine pins mlx-lm (osx-arm64 only on pkgs/main),
# and the model's mlx format variant is `skip:`ped elsewhere, so it needs no engine off-Apple.
OSX_ARM64_ONLY_RECIPES = frozenset({"mlx-engine"})
# Defaults CUDA vLLM is currently available only for Linux x86-64.
LINUX_64_ONLY_RECIPES = frozenset({"vllm-engine"})
# AirLLM targets linux-64 (torch streaming) and osx-arm64 (its MLX class) only. tinyllama-1.1b is
# the safetensors-only model that runs on those two subdirs (its recipe skips everywhere else).
LINUX_64_OR_OSX_ARM64_RECIPES = frozenset(
    {"airllm", "conda-model-airllm", "airllm-engine", "tinyllama-1.1b"}
)
# Only CUDA-dependent variants require an unavailable GPU on ordinary CI hosts.
GPTQ_RECIPES = frozenset({"qwen2.5-0.5b", "qwen2.5-7b", "llama-3.1-8b"})
# CPU-capable formats of the GPTQ recipes, built (and tested) on every host. Recipes `skip:` the
# pairs a subdir does not publish, e.g. mlx off Apple Silicon and safetensors off linux-64.
CPU_FORMATS = {
    "qwen2.5-0.5b": ["gguf", "mlx", "safetensors"],
    "qwen2.5-7b": ["gguf", "mlx"],
    "llama-3.1-8b": ["gguf", "mlx"],
}


def _build_jobs(
    name: str,
    ecosystem: str,
) -> tuple[tuple[dict[str, list[str | bool]] | None, bool], ...]:
    """Select variants while retaining tests for every CPU-capable build."""
    if name == "onnx-engine":
        return (
            ({"cuda_enabled": [False], "ecosystem": [ecosystem]}, False),
            ({"cuda_enabled": [True], "ecosystem": [ecosystem]}, True),
        )
    if name == "llamacpp-engine":
        return (({"ecosystem": [ecosystem]}, False),)
    if name in GPTQ_RECIPES:
        cpu = ({"format": CPU_FORMATS[name]}, False)
        return (cpu, ({"format": ["gptq"]}, True)) if _is_linux_64() else (cpu,)
    return ((None, name == "vllm-engine"),)


def _is_osx_arm64() -> bool:
    return sys.platform == "darwin" and platform.machine() == "arm64"


def _is_linux_64() -> bool:
    return sys.platform.startswith("linux") and platform.machine().lower() in (
        "x86_64",
        "amd64",
    )


def _include(name: str) -> bool:
    if name in OSX_ARM64_ONLY_RECIPES and not _is_osx_arm64():
        return False
    if name in LINUX_64_ONLY_RECIPES and not _is_linux_64():
        return False
    if name in LINUX_64_OR_OSX_ARM64_RECIPES and not (
        _is_linux_64() or _is_osx_arm64()
    ):
        return False
    if name == "notes-qa" and sys.platform == "win32":
        return False
    return True


def _run(command: list[str]) -> None:
    subprocess.run(command, cwd=ROOT, check=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ecosystem",
        choices=("main", "forge"),
        default="main",
        help="channel ecosystem to build against (default: main)",
    )
    parser.add_argument(
        "--include-model-weights",
        action="store_true",
        help="build the optional package-owned Qwen GGUF",
    )
    args = parser.parse_args(argv)
    ecosystem = args.ecosystem
    _run(
        [
            sys.executable,
            str(ROOT / "scripts" / "test_recipe_metadata.py"),
            "--ecosystem",
            ecosystem,
        ]
    )
    recipes = [name for name in BASE_RECIPES if _include(name)]
    if args.include_model_weights:
        recipes.insert(recipes.index("doc-summarizer"), MODEL_WEIGHTS_RECIPE)

    output = ROOT / OUTPUT_DIRS[ecosystem]
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)

    conda = shutil.which("conda")
    if not conda:
        raise RuntimeError("conda is required to build recipes")

    for index, name in enumerate(recipes):
        channels = ["-c", CHANNELS[ecosystem]]
        if index:
            channels = ["-c", output.as_uri(), *channels]
        for variants, skip_tests in _build_jobs(name, ecosystem):
            variant_args = ["--variants", json.dumps(variants)] if variants else []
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
                    *(["--no-test"] if skip_tests else []),
                    *variant_args,
                    "--override-channels",
                    *channels,
                ]
            )
        _run([conda, "index", str(output)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
