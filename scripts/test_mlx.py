#!/usr/bin/env python3
"""Run the packaged MLX model on an Apple Silicon host."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from conda.base.context import context

ROOT = Path(__file__).resolve().parent.parent
MODEL = "qwen2.5-0.5b"
DEFAULTS = "https://repo.anaconda.com/pkgs/main"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel", type=Path, default=ROOT / "channel")
    args = parser.parse_args()
    if sys.platform != "darwin" or context.subdir != "osx-arm64":
        parser.error("MLX inference requires an osx-arm64 host")
    conda = shutil.which("conda")
    if not conda:
        parser.error("conda is required")

    with tempfile.TemporaryDirectory(prefix="conda-model-mlx-") as temporary:
        prefix = Path(temporary) / "env"
        env = os.environ.copy()
        env.pop("CONDA_MODEL_PREFIX", None)
        env.pop("CONDA_MODEL_PREFETCH", None)
        env["CONDA_MODEL_CACHE"] = str(Path(temporary) / "cache")
        subprocess.run(
            [
                conda,
                "create",
                "--yes",
                "--prefix",
                str(prefix),
                "--override-channels",
                "-c",
                args.channel.resolve().as_uri(),
                "-c",
                DEFAULTS,
                "python=3.13",
                f"{MODEL}[build=mlx_4bit_*]",
            ],
            env=env,
            check=True,
            timeout=900,
        )
        records = {
            record["name"]: record
            for path in (prefix / "conda-meta").glob("*.json")
            if (record := json.loads(path.read_text(encoding="utf-8")))
        }
        assert records[MODEL]["build"].startswith("mlx_4bit_"), records[MODEL]
        assert "mlx-engine" in records and "mlx-lm" in records
        assert "llamacpp-engine" not in records
        print(
            f"Installed {MODEL} {records[MODEL]['build']} with mlx-lm {records['mlx-lm']['version']}"
        )

        python = prefix / "bin/python"
        subprocess.run(
            [
                str(python),
                "-c",
                "import mlx.core as mx\nprint('MLX device:', mx.default_device())",
            ],
            env=env,
            check=True,
            timeout=60,
        )
        cm = prefix / "bin/cm"
        subprocess.run([str(cm), "fetch", MODEL], env=env, check=True, timeout=900)
        pointer_path = prefix / "share/conda-model" / MODEL / "conda-model.json"
        expected = json.loads(
            (ROOT / "recipes" / MODEL / "conda-model-mlx-4bit.json").read_text(
                encoding="utf-8"
            )
        )
        assert json.loads(pointer_path.read_text(encoding="utf-8")) == expected
        verify = """
import sys
from pathlib import Path
from conda_model_runtime.ensure import load_pointer, materialization_complete
pointer = load_pointer(sys.argv[1])
assert pointer["format"] == "mlx" and pointer["engine"] == "mlx-engine"
assert materialization_complete(pointer, str(Path(sys.argv[1]).parent))
print(f"Verified all {len(pointer['files'])} declared MLX files")
"""
        subprocess.run(
            [str(python), "-c", verify, str(pointer_path)],
            env=env,
            check=True,
            timeout=120,
        )
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        result = subprocess.run(
            [
                str(cm),
                "run",
                MODEL,
                "Reply with the word ready.",
                "--",
                "--max-tokens",
                "16",
                "--temp",
                "0",
                "--verbose",
                "false",
            ],
            env=env,
            check=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            text=True,
            timeout=600,
        )
        assert result.stdout.strip(), "MLX inference produced no generated text"
        print(result.stdout, end="")
        print("PASS: packaged MLX model produced text from verified local files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
