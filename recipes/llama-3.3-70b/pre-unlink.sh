#!/bin/sh

DEST="${PREFIX}/share/conda-model/llama-3.3-70b"
rm -f "${DEST}/conda-model.json"
"${PREFIX}/bin/python" -m conda_model_runtime.gc --env-only "${PREFIX}" >/dev/null 2>&1 || true
