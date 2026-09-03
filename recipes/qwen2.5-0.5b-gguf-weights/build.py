"""Verify and install the canonical Qwen GGUF as package-owned data."""

from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path

from conda_model_runtime.ensure import load_pointer

recipe_dir = Path(os.environ["RECIPE_DIR"])
pointer = load_pointer(
    str(recipe_dir.parent / "qwen2.5-0.5b-gguf" / "conda-model.json")
)
assert len(pointer["files"]) == 1
model_file = pointer["files"][0]

source = Path(os.environ["SRC_DIR"]) / model_file["filename"]
assert source.stat().st_size == model_file["size_bytes"]
digest = hashlib.sha256()
with source.open("rb") as stream:
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
assert digest.hexdigest() == model_file["source_sha256"]

license_file = Path(os.environ["SRC_DIR"]) / "Qwen2.5-0.5B-Instruct-GGUF-LICENSE"
license_bytes = license_file.read_bytes()
assert len(license_bytes) == 11343
assert (
    hashlib.sha256(license_bytes).hexdigest()
    == "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e"
)

destination = (
    Path(os.environ["PREFIX"])
    / "share"
    / "conda-model"
    / pointer["model_id"]
    / model_file["filename"]
)
destination.parent.mkdir(parents=True, exist_ok=True)
shutil.copyfile(source, destination)
destination.chmod(0o644)
