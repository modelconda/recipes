"""Validate and install the recipe's model pointer."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

from conda_model_runtime.ensure import load_pointer

recipe_dir = Path(os.environ["RECIPE_DIR"])
# The Hugging Face repo ships no LICENSE file; its card declares Apache-2.0, and the authors' GitHub
# repository (Tongyi-MAI/Z-Image, pinned by commit and sha256 in recipe.yaml) carries the text.
license_bytes = (Path(os.environ["SRC_DIR"]) / "Z-Image-LICENSE").read_bytes()
assert len(license_bytes) == 11357
assert (
    hashlib.sha256(license_bytes).hexdigest()
    == "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"
)

pointer_name = sys.argv[1] if len(sys.argv) > 1 else "conda-model.json"
pointer = load_pointer(str(recipe_dir / pointer_name))
# Build strings are `{format}_{quant}_{hash}` and `-`/`_` are conda's filename delimiters.
assert "-" not in pointer["format"] and "_" not in pointer["format"], pointer["format"]
assert pointer["model_id"] == "z-image-turbo", pointer["model_id"]
assert pointer["format"] == "diffusers", pointer["format"]
assert pointer["engine"] == "diffusers-engine", pointer["engine"]
assert pointer["task"] == "text-to-image", pointer["task"]
assert pointer["license"] == "Apache-2.0", pointer["license"]
filenames = [file["filename"] for file in pointer["files"]]
# diffusers could execute repository code; a pointer never carries Python files.
assert not any(name.lower().endswith(".py") for name in filenames), filenames
# load_pointer validates `layout`; restate the contract the adapter relies on.
layout = pointer["layout"]
assert set(layout) <= set(filenames), layout
placed = {name: layout.get(name, name) for name in filenames}
assert placed.get("model_index.json") == "model_index.json", "model_index.json at the root"
components = {path.split("/", 1)[0] for path in placed.values() if "/" in path}
assert components == {"scheduler", "text_encoder", "tokenizer", "transformer", "vae"}, (
    components
)
assert filenames[0].endswith(".safetensors"), filenames  # the build-string content hash
assert pointer["generation"] == {
    "num_inference_steps": 9,
    "guidance_scale": 0.0,
    "width": 1024,
    "height": 1024,
}, pointer["generation"]
destination = (
    Path(os.environ["PREFIX"])
    / "share"
    / "conda-model"
    / pointer["model_id"]
    / "conda-model.json"
)
destination.parent.mkdir(parents=True, exist_ok=True)
destination.write_text(json.dumps(pointer, indent=2) + "\n", encoding="utf-8")
