"""Validate and install the recipe's sole model pointer."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from conda_model_runtime.ensure import load_pointer

recipe_dir = Path(os.environ["RECIPE_DIR"])
# The format variant selects the pointer file (conda-model.json for the default format, else
# conda-model-<format>-<quant>.json); meta.yaml passes its basename as argv[1].
pointer_name = sys.argv[1] if len(sys.argv) > 1 else "conda-model.json"
pointer = load_pointer(str(recipe_dir / pointer_name))
# Build strings are `{format}_{quant}_{hash}` and `-`/`_` are conda's filename delimiters, so the
# format token that feeds the build string AND `model-format 1.0 <format>` must be delimiter-free.
# This is the guard that forces whisper's `ggml-whisper` to be normalized to `ggml`.
assert "-" not in pointer["format"], f"format token {pointer['format']!r} cannot contain '-'"
destination = (
    Path(os.environ["PREFIX"])
    / "share"
    / "conda-model"
    / pointer["model_id"]
    / "conda-model.json"
)
destination.parent.mkdir(parents=True, exist_ok=True)
destination.write_text(json.dumps(pointer, indent=2) + "\n", encoding="utf-8")
