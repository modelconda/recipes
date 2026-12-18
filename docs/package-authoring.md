# Package authoring

Every package is built from a checked-in recipe under `recipes/`.
[The build script](../scripts/build_recipes.py) finds and builds them, and
[the package catalog](packages.md) describes the models and engines.

`conda-model-core` and the plugin are `noarch: python` packages. Engine packages carry launch
descriptors and depend on the runtimes from the channel's ecosystem. Each model build contains its
pointer, without the weight files. Applications depend on models and use `conda-model-core` to
fetch the weights and run the model.

`qwen2.5-0.5b-weights` is an optional recipe for the fully offline standalone example, and isn't
part of the normal channel build. The package contains only the pinned GGUF file and depends on the
matching pointer. Compatible rebuilds of the model package can share it.

Dependency floors keep a new plugin, engine, or model from running on top of an old
`conda-model-core`. CI publishes the conda-forge builds from `main` to the `modelconda` channel once
every test passes.

## Package identities and existing environments

Model build strings use `{format}_{quant}_{content-token}_{build-number}`. The format and quant
prefixes are there so a MatchSpec can select them. The content token identifies the first declared
file, so it changes with the weights but doesn't cover the rest of the package. Increase the build
number whenever the package's files or dependencies change, even when the weights stay the same,
and update exact pins in dependent recipes and the standalone manifests in the same commit.

The model and weight packages used to have names ending in `-gguf`. The old and new packages install
the same paths, so they can't be installed together. Recreate any environment made with the old
names. There are no compatibility packages for them.

## Build and test the local channel

Recipes use `recipe.yaml` with `schema_version: 1` and an optional `variants.yaml`. Install
rattler-build 0.76.1 before running the build tasks. On an Apple Silicon development machine, install
it with Homebrew, and set `RATTLER_BUILD` to the native binary if another environment's copy comes
first on the `PATH`. CI installs the pinned builder with setup-pixi in a separate conda-forge
environment.

If Finder shows the build tree on macOS, it can create `.DS_Store` files while rattler-build removes
a finished prefix, which fails with `Directory not empty`. In that case, run the build with
`--keep-build` to keep the intermediate prefixes:
`pixi run --locked -e package python scripts/build_recipes.py --keep-build`. The package tests still
run, and any real build or test failure still stops the command. This uses more disk space. Close
the Finder windows before you remove the kept build trees by hand.

Use the locked `package` environment. Unlike the development environment, it doesn't include the
plugin or the core as editable packages.

```bash
pixi run --locked --environment package build-channel
pixi run --locked --environment package test-channel
pixi run --locked --environment package build-offline-channel  # optional 491 MB GGUF
pixi run --locked --environment package test-offline-channel
```

These commands only write to the ignored `./channel` directory and to temporary conda environments.
The build script runs rattler-build 0.76.1 on the recipes. rattler-build orders the local
dependencies and indexes its output. The package tests that can run on a CPU then run against the
finished channel, four at a time by default (`--jobs`). `--changed-since REF` only tests the
packages whose recipe changed since `REF`, and the packages that depend on them.

### Builder comparison

Building the 50 packages of the defaults flavor on Apple Silicon was measured at `b8bf461`, before
the Laya models were added, without the optional weights package. Each of the three runs per tool
used its own warm cache, the tools alternated, and every run built fresh archives and ran the
package tests.

| Workflow | Warm runs (seconds) | Median |
|---|---|---|
| conda-build 26.7.1 + conda-index 0.13.0 | 971.63, 1002.24, 971.39 | 971.63s |
| rattler-build 0.76.1 | 555.96, 590.50, 563.20 | 563.20s |

rattler-build's median was 42.0% lower, 6 minutes 48 seconds faster. The times cover the whole
workflow, including metadata validation, indexing, and the recipe tests. rattler-build kept its
intermediate prefixes with `--keep-build` to avoid the Finder cleanup problem, while conda-build
cleaned up as usual. The times don't include downloading models, inference, or installing the tools.

The runs used conda 26.7.3 and Python 3.13.16 on macOS 26.6.2 arm64. The package lists and their
exact dependencies matched, apart from rebuild pins, the format mutex wildcard, and how version
specifications were spelled. Three runs per tool on one machine don't show a speedup on Linux or
Windows, and the Laya models added later haven't been measured.

The end-to-end workflow (`e2e.yml`) builds these recipes on native `linux-64`, `linux-aarch64`,
`osx-arm64`, and `win-64` runners. It installs the plugin and the application from that local
channel, fetches and verifies the pinned Qwen weights, and runs inference through both
`conda model run` and `doc-summarizer`. `published.yml` runs the same checks against the published
`modelconda` channel.

## Building the standalone application

The standalone `doc-summarizer` executables, their conda-ship workflows, and
`scripts/test_standalone.py` live in [modelconda/examples](https://github.com/modelconda/examples),
under `standalone/` and `.github/workflows/standalone*.yml`.

## Use a local channel

Use a channel you built with conda or pixi together with its ecosystem's runtime channel: defaults
for `./channel`, and conda-forge for `./channel-forge`:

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

Before you write a pointer, go through the [model admission strategy](explanation/model-strategy.md).
It decides whether the model can join and which tier of change it needs.

Each format and quantization of a model selects a checked-in pointer file. That pointer is the only
source for the package metadata, the plugin's prefetch, materialization, and dispatch. Don't
generate a second copy under `info/`. The build script loads that file through
`conda_model_core.ensure.load_pointer` before installing its normalized JSON representation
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
pointer, build string, digest, and size. Building the conda package must never download the weights.

Optional pointer fields add engine and provenance metadata without a new schema version. The
validator keeps unknown keys and checks every known optional field that's present.

- `layout`: a map from a declared `filename` to a relative POSIX subpath of one or two components.
  Use it when the engine loads a nested checkpoint tree. Filenames stay single path components, and
  the weights are still materialized in one flat directory. Only the engine adapter reads the map,
  to arrange the files in a temporary directory of its own. `z-image-turbo` maps
  `text_encoder__config.json` → `text_encoder/config.json`, for example. Each value must
  pass the same path-component rules as a filename. Two files may not share a path, and a file's
  path may not double as a directory.
- `interface`: the request and response format the model serves, for example `"systemone/v1"` for a
  decision model. It's for information only, and must be a non-empty string when present.
- `engine_args`: the single source of model-specific launch flags for descriptor-driven `serve`
  and llama.cpp's temporary decision server. Use an array of literal, non-empty argv strings, with
  no NUL bytes or substitution. Do not use a shell command string. Model arguments must not select
  binding, authentication, TLS, or a different model: `--host`, `--port`, `--api-key`,
  `--api-key-file`, `--ssl-key-file`, `--ssl-cert-file`, `-m`, and `--model`, including their
  `--flag=value` forms, are reserved for the descriptor and the caller. This list doesn't cover every
  engine's options, and the llama-server decision path validates its own set of options.
- `source_purl`: optional provenance that starts with `pkg:`. It doesn't replace the source URL, the
  immutable revision, the exact sizes, or the hashes. In a Hugging Face PURL of the form
  `pkg:huggingface/...@<rev>`, `<rev>` must equal `source_revision`. Don't add it to existing
  pointers just to fill in the field.

The id `engines` is reserved, in any capitalization, for the descriptors under
`share/conda-model/engines/`, so never use it as a `model_id`. That keeps model and descriptor
directories apart on filesystems that ignore case. Validate pointers with the `conda-model-core`
validator and the
[pointer JSON Schema](https://github.com/modelconda/conda-model-core/blob/main/schemas/conda-model.v2.schema.json).
The draft pointer CEP describes the portable format and the checks across fields that JSON Schema
can't express.

For a GGUF decision pointer, write `engine_args` with the shared helper, instead of deriving another
set of flags in a recipe or in a `conda-model-core` handler:

```bash
python scripts/decision_engine_args.py --write
python scripts/decision_engine_args.py --check
```

`--write` fills in the checked-in decision pointers from their GGUF headers, which it fetches with
HTTP Range requests. `--check` compares the committed arrays and exits with a non-zero status if
they differ. Both use the same function as the launch guard: the context is
`min(header context, 8192)`, and `laya` and `clef` also set the batch and micro-batch sizes to that
context, while the other decision types add no batch flags. The decision guard accepts the
equivalent `-c`, `-b`, and `-ub` aliases and the underscore spellings, but rejects duplicate aliases
and the `--flag=value` syntax, which the pinned llama-server doesn't parse. Pointer options are
limited to these three flags, `--threads`, `--threads-batch`, `--gpu-layers` (and their native
aliases), and `--offline`. Any other option goes after the user's `--` as a deliberate override.
Regenerate the arguments when the upstream revision changes, then bump the build number as usual.

A diffusers pipeline is a whole directory tree (`model_index.json`, `scheduler/`, `text_encoder/`,
`tokenizer/`, `transformer/`, `vae/`) in which several components share file names
(`config.json`). Its pointer uses flat names `<dir>__<file>` (`transformer__config.json`) and a
`layout` entry mapping each back to `<dir>/<file>`. `scripts/make_hf_pointer.py --flatten-layout`
writes both from a Hugging Face revision. Without the flag, the script refuses a nested repository.
A text-to-image pointer can also carry `generation` defaults (`num_inference_steps`,
`guidance_scale`, `width`, `height`), which the diffusers adapter validates and the user's flags
override. With those defaults in the pointer, the adapter has no model-specific code, so adding a
diffusers model only takes a recipe.

A pointer whose format a Python engine loads (`safetensors`, `diffusers`) may never declare
a `.py` file, even when the upstream repository ships helper scripts next to the weights. The
diffusers adapter also refuses any `model_index.json` component that is not a diffusers or
transformers class, because diffusers would otherwise import it from the repository.

The model license is a separate immutable recipe source. Rattler-build verifies its SHA-256 digest,
the build checks its exact size, and the resulting package carries it under `info/licenses/`.

The optional weights recipe reads the same checked-in pointer instead of copying its metadata. It
turns off binary relocation and prefix detection, so rattler-build never treats the GGUF file as a
relocatable executable. The package includes the upstream Apache-2.0 license, pinned like the
weights. A public standalone release also needs the licenses of its third-party packages in a form
users can read.

## Add an engine

A new engine is a tier 3 change in the [model admission strategy](explanation/model-strategy.md).
Check there first whether an existing engine and a pointer `layout` already cover the model.

An engine package declares the runtime it hands off to and depends on `conda-model-core`. The model
pointer names the engine. Hardware metadata can refuse that engine but must never select a different
one. Every executable path has to go through the prefix resolver in `conda-model-core`, so it works
with the POSIX `bin` layout and the Windows `Library/bin` and `Scripts` layouts. Windows engines must
provide native executables: `.bat` and `.cmd` wrappers are refused to avoid shell interpretation.

Name an engine after the runtime it wraps (`llamacpp-engine`, `airllm-engine`), never after a task.
One engine can support several tasks: `llamacpp-engine` runs text generation, vision, and decision
models, and also brings llama.cpp for embedding models that can be installed but not run. The task
is set by the pointer's `task` field and by the CLI and serve behavior, both of which this project
defines.

### Ship a serve descriptor

Every engine package must install exactly one descriptor, even when it has no serve path:

```text
share/conda-model/engines/<engine>/conda-model-engine.json
```

Use `schema_version: 1`, set `engine` to the directory and package name, name the wrapped `runtime`,
and provide a `serve` object keyed by the exact pointer task. An engine without a server ships
`"serve": {}`, which tells a known engine without a serve path apart from an incomplete
installation. The repository tests validate every checked-in descriptor with the `conda-model-core`
validator and the
[engine descriptor JSON Schema](https://github.com/modelconda/conda-model-core/blob/main/schemas/conda-model-engine.v1.schema.json).
Don't add Python to a `noarch: generic` engine's host requirements just to validate it at build
time.

Each non-empty serve entry declares:

- `binary`: one executable name, or `${PYTHON}` for the target environment's interpreter
- `args`: an argument template that only uses `${PYTHON}`, `${PREFIX}`, `${WEIGHTS}`, `${HOST}`, and
  `${PORT}`, without any shell evaluation
- `protocol` and `endpoint`: the API base for that task
- optional `auth`: exactly one of `{"flag": "--api-key"}` or `{"env": "ENV_NAME"}`
- optional `extra_args`: a boolean that defaults to true

The proposed portable descriptor format covers `schema_version`, `engine`, `runtime`, and `serve`.
conda-model adds optional `module`, `run`, and `chat` fields for its own ways of running a model.
For a new engine that implements a supported task, package a Python adapter, set `module` to its
dotted module name, and set the task's `run` mode to `python`. `conda-model-core` runs it with the
target prefix's Python in isolated mode, with the arguments for that task, so the engine doesn't
need a handler of its own in the core. An engine without a run path should say so with `"run": {}`,
because a missing `run` field is ambiguous and asks users to upgrade. The native `run` and `chat`
modes are built into `conda-model-core` and form a fixed set. Adding another native mode needs a
change to the core and to the descriptor format, so a descriptor alone can't add one. Don't invent a
general-purpose command language.

For a decision server, conda-model additionally requires `run.decision` to be `python` or
`systemone-server`. A Python decision server must use `${PYTHON}` as its binary and begin its
arguments with `-I`, `-m`, the declared `module`, `serve`, `${PREFIX}`, `${WEIGHTS}`. The native mode
must use `llama-server` with `-m`, `${WEIGHTS}` as its first arguments. It triggers the GGUF decision
guard and must not select another model. Its other arguments may only set validated execution
options: `--threads`, `--threads-batch`, `--gpu-layers` (or their native aliases), and `--offline`.
Model, context, batch, and unknown options are refused, so keep the flags a model needs to work
correctly in its pointer. Native decision authentication is either absent or
`{"flag": "--api-key"}`. Both modes must also include `--host`, `${HOST}` and `--port`, `${PORT}`
exactly once, so the server listens on the requested address. Without the decision run metadata,
conda-model refuses to serve and tells the user to upgrade the engine. The compatibility check runs
before a serve capability is reported or any weights are fetched. These requirements belong to
conda-model's extensions, and the proposed portable format doesn't require them. See
[core and engine version skew](https://modelconda.github.io/conda-model/how-it-works/#core-and-engine-version-skew) before relying on
mixed client and engine versions.

To serve a model, the launcher combines the resolved binary, the descriptor's template, the
authentication, the pointer's `engine_args`, and the user's flags, in that order. Authentication
through an environment variable sets that variable for the server process instead of adding
arguments. If `auth` is absent, a request for an API key must be refused. Never start a server
without authentication instead. A missing descriptor must tell the user to reinstall, and never
fall back to hardcoded arguments.

Keep each build's descriptor byte-identical on every platform, and in both ecosystems. Use
placeholders and look up binaries inside the prefix, instead of absolute paths, details of the build
machine, or commands that differ by channel. The draft engine descriptor CEP specifies the lookup
order, validation, and launch behavior.

### Interim and standard engines

A standard engine wraps a general runtime from the ecosystem, such as `llama.cpp`, vLLM, or MLX,
that supports many models. An interim engine wraps a model author's reference runtime, so a new kind
of model can ship before any standard runtime supports it. The policy for when to add one is in
[AGENTS.md](https://github.com/modelconda/recipes/blob/main/AGENTS.md#interim-engines-ship-early-models-now-swap-to-a-standard-engine-later).
This section covers the lifecycle.

```text
new model (reference code only)
  → interim engine:  <runtime> library → conda-model-<runtime> adapter → <runtime>-engine
  → a standard runtime supports the model in a tagged release on defaults/pkgs/main or conda-forge
  → the same model package gains builds on the standard engine (explicit-only)
  → answer and request-surface parity pass → standard builds take the default format tier
  → interim engine deprecated: still installable, no new models
```

#### 1. Package the reference runtime

Follow the AirLLM layout:

- The library recipe (`recipes/airllm`): `noarch: python`, built from a pinned PyPI sdist or a tagged
  source release. It only carries the core dependencies, never optional extras.
- The adapter (`recipes/conda-model-airllm`, with the source in
  [conda-model-airllm](https://github.com/modelconda/conda-model-airllm)): a `noarch: python`
  package. `conda-model-core` reads the installed pointer, finds the target environment's Python,
  and runs `python -I -m conda_model_airllm`. The core never imports the reference runtime itself.
  The public commands stay `conda model run`, `decide`, and `serve MODEL`, and `cm`.
- The engine (`recipes/airllm-engine`): a dependency bundle with no code of its own. Build it per
  platform only when it needs platform-specific dependencies.

The first interim engine, `laya-engine`, wrapped Laya's reference runtime for the `decision` task.
It was never published and was removed before the split, once conda-forge shipped a llama.cpp that
serves `/v1/systemone`. `laya-en-421m` kept its package name, task, and `decide` verb, and gained
GGUF builds on `llamacpp-engine`.

Before writing any recipe, check every dependency in both ecosystems for each target platform with
`conda search --platform <subdir>`. Confirm that the PyPI name really belongs to the model author's
project.

A standard runtime can also be a Python library without a CLI of its own, as `diffusers-engine`
shows. `diffusers` and `pytorch` come straight from the ecosystem, so there's no library recipe, and
[`conda-model-diffusers`](https://github.com/modelconda/conda-model-diffusers) is the adapter that
turns a `text-to-image` run into a pipeline call. It has the same adapter and engine layout as an
interim engine, but isn't marked interim, because there's nothing to replace it with. When the
ecosystem's default `pytorch` would be a CPU build on a CUDA machine, give the engine a CUDA build
that ranks above the CPU build and requires `__cuda`, as `onnx-engine` does and as
`diffusers-engine`'s `h_cuda_*` build does. The solver treats that as a preference it doesn't always
follow: the classic solver has picked the CPU diffusers engine in a solve with CUDA available. When
CUDA is essential, require the engine build explicitly, as the
[package catalog](packages.md#models) describes.

#### 2. Publish the model

The model recipe uses the same variant-matrix layout as every model. Its
interim build has its own format token, a pointer naming the interim engine, and the usual pinned
revision and per-file digests. If the interim build is the only build, it can take the default
format tier (+1000).

#### 3. Wait for a release

The swap starts only when the standard runtime's support is in a tagged release published on
`defaults`/`pkgs/main` (for `./channel`) or conda-forge (for `./channel-forge`). An open or merged
upstream pull request is a reason to prepare, but not to build. Never build the standard runtime
from a branch or take it from a third channel.

#### 4. Add standard builds to the same model package

Add format variants (for example
`gguf_q8_*` and `gguf_q4km_*`) with their own pointers naming the standard engine. If the
architecture needs a newer runtime than the engine pins, add a runtime version floor to those builds
(the `ling-mini-2.0` precedent). Then bump `rebuild`. Keep the package name and version. Change the
version only if the upstream weights change.

#### 5. Make it the default only after parity

The new builds are only installed when requested until a fixed set of probes gives the same answers
from both builds, within a tolerance stated in the recipe or the docs. Quantized builds won't
reproduce probabilities exactly, so say what "the same" means: the same top answer, or a maximum
difference in probability. Parity also covers the requests: the standard engine's released `serve`
endpoint must accept every request the interim engine's endpoint accepts. A runtime shim that
rewrites requests doesn't count. The maintainers can explicitly accept a narrower set of requests,
as they did for `laya-en-421m`. Once parity holds, move the default format tier to the standard
builds and bump `rebuild` again. An unpinned `conda update` then moves environments onto the standard
engine. Say so in the release notes. Users who pinned the interim build keep it.

#### 6. Deprecate the interim engine

Mark it deprecated in `docs/packages.md`. Leave it and its model builds in the channel, and add no
new models to it. Remove it only in a deliberate, announced cleanup.

What users see (the task, the CLI verbs, the serve API, and the output) must not change at any step.
If a swap would change it, that behavior was tied to the engine and needs fixing first.
