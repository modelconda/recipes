#!/bin/sh

DEST="${PREFIX}/share/conda-model/mistral-7b"
rm -f "${DEST}/conda-model.json"
"${PREFIX}/bin/python" -m conda_model_core.gc --env-only "${PREFIX}" >/dev/null 2>&1 || true
