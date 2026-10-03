#!/bin/sh

DEST="${PREFIX}/share/conda-model/laya-en-421m"
rm -f "${DEST}/conda-model.json"
"${PREFIX}/bin/python" -m conda_model_runtime.gc --env-only "${PREFIX}" >/dev/null 2>&1 || true
