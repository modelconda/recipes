#!/bin/sh

DEST="${PREFIX}/share/conda-model/qwen2.5-0.5b"
rm -f "${DEST}/conda-model.json"
"${PREFIX}/bin/python" -m conda_model_runtime.gc --env-only "${PREFIX}" >/dev/null 2>&1 || true
