"""Validate and install one of the recipe's model pointers (selected by format/quant)."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

from conda_model_runtime.ensure import load_pointer

recipe_dir = Path(os.environ["RECIPE_DIR"])
# The Hugging Face repos ship no LICENSE file; their cards declare Apache-2.0, and the same authors'
# PyPI sdist (laya 0.3.23, pinned by sha256 in recipe.yaml) carries the Apache-2.0 text.
license_bytes = (Path(os.environ["SRC_DIR"]) / "LICENSE").read_bytes()
assert len(license_bytes) == 10173
assert (
    hashlib.sha256(license_bytes).hexdigest()
    == "a6cba85bc92e0cff7a450b1d873c0eaa2e9fc96bf472df0247a26bec77bf3ff9"
)

pointer_name = sys.argv[1] if len(sys.argv) > 1 else "conda-model.json"
pointer = load_pointer(str(recipe_dir / pointer_name))
# Build strings are `{format}_{quant}_{hash}` and `-`/`_` are conda's filename delimiters.
assert "-" not in pointer["format"], (
    f"format token {pointer['format']!r} cannot contain '-'"
)
assert pointer["model_id"] == "laya-en-421m", pointer["model_id"]
assert pointer["license"] == "Apache-2.0", pointer["license"]
assert pointer["task"] == "decision", pointer["task"]
assert pointer["interface"] == "systemone/v1", pointer["interface"]
filenames = [file["filename"] for file in pointer["files"]]
# The source repo root holds Python helper scripts (rl_agent_api.py, rl_common.py, email_utils.py)
# that no engine uses. An interim runtime never weakens the no-Python-in-a-pointer rule.
assert not any(name.lower().endswith(".py") for name in filenames), filenames
if pointer["format"] == "laya":
    assert pointer["engine"] == "laya-engine", pointer["engine"]
    # load_pointer validates `layout` too; restate the contract the adapter relies on.
    assert set(pointer["layout"]) <= set(filenames), pointer["layout"]
    assert filenames[0] == "model.safetensors", filenames  # the build-string content hash
else:
    # llama-server takes exactly one GGUF; the build string hashes it.
    assert pointer["format"] == "gguf", pointer["format"]
    assert pointer["engine"] == "llamacpp-engine", pointer["engine"]
    assert "layout" not in pointer, "a single-file GGUF pointer needs no layout"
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
