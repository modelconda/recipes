"""Validate and install the recipe's model pointer (selected by quant)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from conda_model_runtime.ensure import load_pointer

recipe_dir = Path(os.environ["RECIPE_DIR"])
# The quant variant selects the pointer file (conda-model.json for the default quant, else
# conda-model-gguf-<quant>.json); recipe.yaml passes its basename as argv[1].
pointer_name = sys.argv[1] if len(sys.argv) > 1 else "conda-model.json"
pointer = load_pointer(str(recipe_dir / pointer_name))
# Build strings are `{format}_{quant}_{hash}` and `-`/`_` are conda's filename delimiters.
assert "-" not in pointer["format"], f"format token {pointer['format']!r} cannot contain '-'"
assert pointer["model_id"] == "kev-0.8b", pointer["model_id"]
assert pointer["format"] == "gguf" and pointer["engine"] == "llamacpp-engine", pointer
assert pointer["task"] == "decision" and pointer["interface"] == "systemone/v1", pointer
assert pointer["license"] == "Apache-2.0", pointer["license"]
filenames = [file["filename"] for file in pointer["files"]]
# A pointer never carries Python, and llama-server takes exactly one GGUF.
assert not any(name.lower().endswith(".py") for name in filenames), filenames
assert len(filenames) == 1 and filenames[0].endswith(".gguf"), filenames
assert pointer["weights_subpath"] == filenames[0], pointer["weights_subpath"]
destination = (
    Path(os.environ["PREFIX"])
    / "share"
    / "conda-model"
    / pointer["model_id"]
    / "conda-model.json"
)
destination.parent.mkdir(parents=True, exist_ok=True)
destination.write_text(json.dumps(pointer, indent=2) + "\n", encoding="utf-8")
