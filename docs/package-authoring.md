# Package authoring

The supported local channel is built from five checked-in recipes under `recipes/`:

1. `conda-model-runtime`
2. `conda-model-plugin`
3. `llamacpp-engine`
4. `qwen2.5-0.5b-gguf`
5. `doc-summarizer`

The runtime and plugin are `noarch: python` packages. The engine is a metadata-only
`noarch: generic` package that depends on the real `llama.cpp` package from `defaults`. The model is
a thin package with one pointer and no weight files. The application is a `noarch: python` package
that depends on the model and calls the existing runtime command code.

The canonical artifacts use build numbers and build strings above the legacy hand-built packages.
Their dependency floors keep a new plugin, engine, or model from retaining an old runtime beneath it.
These artifacts are for local integration until
[#7](https://github.com/modelconda/recipes/issues/7) adds and bundles the repository's
project license. Do not publish the runtime, plugin, or engine before that release prerequisite lands.

## Build and test the local channel

Use the locked package environment. It deliberately excludes the editable plugin and runtime used by
the development environment.

```bash
pixi run --locked --environment package build-channel
pixi run --locked --environment package test-channel
```

Both commands write only to the ignored `./channel` directory and temporary conda environments. The
build script runs conda-build in dependency order and indexes the local channel after each recipe.
The test script installs the resulting archives into a clean prefix, checks both command surfaces,
validates the installed pointer, confirms the model package contains no GGUF, finds the packaged
llama.cpp executable, checks the `doc-summarizer` command, and removes the model again.

The end-to-end workflow builds these same recipes on native `linux-64`, `linux-aarch64`, `osx-arm64`,
and `win-64` runners. It installs the recipe-built plugin and model, fetches and verifies the pinned
Qwen weight, and runs inference through `conda model run`. This is a local-artifact proof. Publishing
and installing a canary from a remote channel remain separate release gates.

Use the channel with stock conda or Pixi alongside `defaults`:

```bash
conda create -n model-demo --override-channels -c ./channel -c defaults qwen2.5-0.5b-gguf
```

```toml
[workspace]
channels = ["./channel", "https://repo.anaconda.com/pkgs/main"]
platforms = ["linux-64"]

[dependencies]
qwen2.5-0.5b-gguf = "*"
```

## Author a model pointer

Each model recipe owns one `conda-model.json`. That file is the source of truth for package metadata,
plugin prefetch, runtime materialization, and dispatch. Do not generate a second copy under `info/`.
The build script loads the checked-in file through `conda_model_runtime.ensure.load_pointer` before
installing its normalized JSON representation beneath:

```text
share/conda-model/<model_id>/conda-model.json
```

A remotely fetched file must declare all of these values:

- an HTTPS source URL
- an immutable 40-character source revision
- a lowercase SHA-256 digest
- an exact positive byte size
- one portable relative filename

The canonical recipe packages only Q4_K_M. A future quantization is another build of the same model
package, with its own checked-in pointer, build string, digest, and size. It must not download the
weight while building the conda package.

The model license is a separate immutable recipe source. Conda-build verifies its SHA-256 digest,
the build checks its exact size, and the resulting package carries it under `info/licenses/`.

## Add an engine

An engine package declares the real runtime it delegates to and depends on `conda-model-runtime`.
Keep engine choice explicit in the model pointer. Hardware metadata may refuse a declared engine, but
must not select another one. Every executable path must go through the runtime's prefix resolver so
the same dispatch works in POSIX `bin`, Windows `Library/bin`, and Windows `Scripts` layouts.

## Legacy teaching channel

`scripts/build_channel.py` remains for the wider historical model and solver demos. It hand-assembles
artifacts and is not used by package tests, inference CI, or releases. New supported packages belong
under `recipes/` and must be added to `scripts/build_recipes.py`. Both builders replace the ignored
`./channel` directory. The legacy demo scripts detect when their larger catalog needs rebuilding.
