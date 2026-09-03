#!/usr/bin/env python3
"""Build the supported local channel from checked-in conda recipes."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULTS = "https://repo.anaconda.com/pkgs/main"
RECIPES = (
    "conda-model-runtime",
    "conda-model-plugin",
    "llamacpp-engine",
    "qwen2.5-0.5b-gguf",
    "doc-summarizer",
)


def _run(command: list[str]) -> None:
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> int:
    output = ROOT / "channel"
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)

    conda = shutil.which("conda")
    if not conda:
        raise RuntimeError("conda is required to build recipes")

    for name in RECIPES:
        channels = ["-c", DEFAULTS]
        if name != RECIPES[0]:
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
