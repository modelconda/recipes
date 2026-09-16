"""Validate and install the recipe's sole model pointer."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from conda_model_runtime.ensure import load_pointer

recipe_dir = Path(os.environ["RECIPE_DIR"])
# The format variant selects the pointer file (conda-model.json for gguf,
# conda-model-<format>.json otherwise); meta.yaml passes its basename as argv[1].
pointer_name = sys.argv[1] if len(sys.argv) > 1 else "conda-model.json"
pointer = load_pointer(str(recipe_dir / pointer_name))
destination = (
    Path(os.environ["PREFIX"])
    / "share"
    / "conda-model"
    / pointer["model_id"]
    / "conda-model.json"
)
destination.parent.mkdir(parents=True, exist_ok=True)
destination.write_text(json.dumps(pointer, indent=2) + "\n", encoding="utf-8")
