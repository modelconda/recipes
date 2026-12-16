"""Copy the source trees that the local-path recipes build into place.

Seven recipes build from `source: path: ../../<dir>`. Until they build from release archives, copy
those directories from sibling checkouts of modelconda/conda-model, conda-model-airllm,
conda-model-diffusers, and examples:

    python scripts/sources.py [CHECKOUTS]    # CHECKOUTS defaults to the parent directory
"""

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKOUTS = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT.parent
# ponytail: copies, not symlinks, so Windows runners need no symlink privilege.
COPIES = {
    "runtime": "conda-model/runtime",
    "plugin": "conda-model/plugin",
    "schemas": "conda-model/schemas",
    "engines/airllm": "conda-model-airllm",
    "engines/diffusers": "conda-model-diffusers",
    "apps": "examples/apps",
}

for dest, src in COPIES.items():
    source = CHECKOUTS / src
    if not source.is_dir():
        sys.exit(
            f"missing {source}: check out modelconda/{src.split('/')[0]} next to this repository"
        )
    shutil.rmtree(ROOT / dest, ignore_errors=True)
    shutil.copytree(
        source,
        ROOT / dest,
        ignore=shutil.ignore_patterns(".git", ".pixi", "__pycache__"),
    )
    print(f"{dest} <- {source}")
