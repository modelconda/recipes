# Package authoring

The local channel is built from checked-in recipes under `recipes/`.
[The build script](https://github.com/modelconda/recipes/blob/main/scripts/build_recipes.py) defines the recipe order, and
[the package catalog](packages.md) describes the models and engines.

The runtime and plugin are `noarch: python` packages. Engine wrappers are metadata-only
packages that depend on the real runtimes from `defaults`. Each model build contains its selected
pointer without weight files. Consumer applications depend on models and use the runtime for
weight materialization and execution.

`qwen2.5-0.5b-weights` is an optional recipe for the fully offline standalone POC. It is
not part of the normal channel build. The package owns only the pinned GGUF and depends on
the matching pointer content. Compatible packaging rebuilds may share that content.

The canonical artifacts use build numbers and build strings above the legacy hand-built packages.
Their dependency floors keep a new plugin, engine, or model from retaining an old runtime beneath it.
These artifacts are for local integration until
[#7](https://github.com/modelconda/recipes/issues/7) adds and bundles the repository's
project license. Do not publish the runtime, plugin, or engine before that release prerequisite lands.

## Package identities and existing environments

Model build strings use `{format}_{quant}_{content-token}_{build-number}`. The format and quant
prefixes support MatchSpec selection. The content token identifies the first declared file, not the
complete package. Increment the build number whenever package files or dependencies change, even
when model weights stay the same. Update exact dependent pins and standalone manifests together.

The renamed model and weight packages cannot coexist with their old `-gguf` package names because
both generations install the same paths. Recreate environments made with the old POC package names.
There are no compatibility packages for this unpublished prototype.

## Build and test the local channel

Use the locked package environment. It deliberately excludes the editable plugin and runtime used by
the development environment.

```bash
pixi run --locked --environment package build-channel
pixi run --locked --environment package test-channel
pixi run --locked --environment package build-offline-channel  # optional 491 MB GGUF
pixi run --locked --environment package test-offline-channel
```

These commands write only to the ignored `./channel` directory and temporary conda environments. The
build script runs conda-build in dependency order and indexes the local channel after each recipe.
The test script installs the resulting archives into a clean prefix, checks `cm` and `conda model`,
validates the installed pointer, confirms the model package contains no GGUF, finds the packaged
llama.cpp executable, checks the `doc-summarizer` command, and removes the model again.

The optional build inserts the weights recipe after the pointer recipe. Its integration test proves
that the package record owns the GGUF, verifies the declared size and digest, resolves it with an
unreachable source URL, and removes the weight package without removing the pointer.

The end-to-end workflow builds these recipes on native `linux-64`, `linux-aarch64`, `osx-arm64`,
and `win-64` runners. It installs the recipe-built plugin and application, fetches and verifies the
pinned Qwen weight, and runs inference through both `conda model run` and `doc-summarizer`. This is a
local artifact proof. Publishing and installing a canary from a remote channel remain separate
release gates.

## Building the standalone application

`standalone/doc-summarizer/pixi.toml` defines the `osx-arm64` source environment for the embedded
application. It pins Python 3.13 and the canonical `doc-summarizer` package. The application package
then resolves the model pointer, llama.cpp engine contract, real llama.cpp package, and shared
runtime from the repository-owned channel and `defaults`.

`.github/workflows/standalone.yml` and `.github/workflows/standalone-offline.yml` call the shared
`.github/workflows/standalone-build.yml` implementation. It invokes the conda-ship GitHub Action
pinned to the full 0.9.0 release commit. The action downloads the matching builder and runtime
template, verifies their GitHub attestations and release checksums, runs the dry-run preflight,
builds the embedded executable, and exposes the full output directory for artifact upload. The job
wraps that directory in an uncompressed tar archive so GitHub artifact downloads preserve the
executable bit without recompressing the embedded conda archives.

After stopping the temporary channel server, the job verifies the generated checksums and strict
validation of conda-ship's ad hoc macOS code signature before exercising the executable from a clean
managed prefix. Developer ID signing and notarization remain release work.

The repository-owned packages are not published yet. Each workflow therefore builds `./channel`,
serves it over loopback, and creates its ignored source lock immediately before calling the action.
This is a POC exception to conda-ship's normal committed-lock workflow. A direct local channel
produces filesystem package paths that conda-ship 0.9.0 cannot embed. Once these authored packages
have stable URLs in the repository-owned channel, replace the loopback URL, commit both source
locks, and remove their generation step.

The clean test prefix proves that the uploaded executable contains every conda package archive in
its source environment. The existing end-to-end workflow installs `doc-summarizer`, downloads the
GGUF, and runs both `conda model` and the application on four native platforms.

For a local cold and warm standalone check, download the workflow artifact and pass its executable
to `scripts/test_standalone.py --with-model`. The test verifies the GGUF digest, changes the installed
pointer to an unreachable HTTPS URL, and runs the application again. A successful second run proves
that the verified model file is reused.

`standalone/doc-summarizer-offline/pixi.toml` adds the package-owned GGUF and uses a distinct
`artifact-name` and managed prefix. `scripts/test_standalone.py --expect-packaged-model` isolates the
conda-model and Rattler caches under its temporary prefix, verifies package ownership and the exact
bytes, routes HTTP and HTTPS through an unreachable local proxy, changes the source URL to an
unreachable address, and runs the first inference offline.

The executable is one distribution file. Its first run creates the managed
prefix named `conda-model-doc-summarizer` in the platform user-data directory. The offline form uses
`conda-model-doc-summarizer-offline`. Deleting only an executable leaves its prefix and model data in
place. conda-ship 0.9.0 can also retain extracted packages in Rattler's shared cache, so deleting the
offline prefix does not prove that every cached copy of the GGUF is gone. The current runtime has no
uninstall command for both locations.

Use the channel with stock conda or Pixi alongside its ecosystem's runtime channel: `defaults` for
`./channel` and `conda-forge` for `./channel-forge`:

```bash
conda create -n model-demo --override-channels -c ./channel -c defaults qwen2.5-0.5b
conda create -n model-demo --override-channels -c ./channel-forge -c conda-forge qwen2.5-0.5b
```

```toml
[workspace]
channels = ["./channel", "https://repo.anaconda.com/pkgs/main"]
platforms = ["linux-64"]

[dependencies]
qwen2.5-0.5b = "*"
```

## Author a model pointer

Each model format and quantization variant selects a checked-in pointer file. The selected pointer
is the source of truth for package metadata, plugin prefetch, runtime materialization, and dispatch.
Do not generate a second copy under `info/`. The build script loads that file through
`conda_model_runtime.ensure.load_pointer` before installing its normalized JSON representation
beneath the same canonical path:

```text
share/conda-model/<model_id>/conda-model.json
```

A remotely fetched file must declare all of these values:

- an HTTPS source URL
- an immutable 40-character source revision
- a lowercase SHA-256 digest
- an exact positive byte size
- one portable relative filename

Each format or quantization is another build of the same model package, with its own checked-in
pointer, build string, digest, and size. It must not download the
weight while building the conda package.

The model license is a separate immutable recipe source. Conda-build verifies its SHA-256 digest,
the build checks its exact size, and the resulting package carries it under `info/licenses/`.

The optional weights recipe reads the same checked-in pointer rather than duplicating its metadata.
It disables binary relocation and prefix-file detection so conda-build never treats the GGUF as a
relocatable executable. The immutable upstream Apache-2.0 license is included in the package. A
public standalone release still requires the repository license tracked by issue #7 and accessible
third-party license information.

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
