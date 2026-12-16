# Package authoring

The local channel is built from checked-in recipes under `recipes/`.
[The build script](../scripts/build_recipes.py) discovers and builds them, and
[the package catalog](packages.md) describes the models and engines.

`conda-model-core` and the plugin are `noarch: python` packages. Engine wrappers carry launch descriptors and
dependencies on the real runtimes from `defaults`. Each model build contains its selected
pointer without weight files. Consumer applications depend on models and use `conda-model-core` for
weight materialization and execution.

`qwen2.5-0.5b-weights` is an optional recipe for the fully offline standalone POC. It is
not part of the normal channel build. The package owns only the pinned GGUF and depends on
the matching pointer content. Compatible packaging rebuilds may share that content.

The canonical artifacts use build numbers and build strings above the legacy hand-built packages.
Their dependency floors keep a new plugin, engine, or model from retaining an old `conda-model-core` beneath it.
These artifacts are for local integration until
[#7](https://github.com/modelconda/recipes/issues/7) adds and bundles the repository's
project license. Do not publish `conda-model-core`, the plugin, or an engine before that release prerequisite lands.

## Package identities and existing environments

Model build strings use `{format}_{quant}_{content-token}_{build-number}`. The format and quant
prefixes support MatchSpec selection. The content token identifies the first declared file, not the
complete package. Increment the build number whenever package files or dependencies change, even
when model weights stay the same. Update exact dependent pins and standalone manifests together.

The renamed model and weight packages cannot coexist with their old `-gguf` package names because
both generations install the same paths. Recreate environments made with the old POC package names.
There are no compatibility packages for this unpublished prototype.

## Build and test the local channel

Recipes use `recipe.yaml` with `schema_version: 1` and optional `variants.yaml`.
Install rattler-build **0.76.1** before invoking the build tasks. On the Apple
Silicon development host use Homebrew and set `RATTLER_BUILD` to the native binary
if another environment shadows it. CI uses setup-pixi to install the pinned builder in a separate conda-forge tooling environment.

If Finder is browsing the build tree on macOS, it can create `.DS_Store` files
while rattler-build removes a completed prefix, causing `Directory not empty`.
Run the build with `--keep-build` to retain intermediate prefixes in that case:
`pixi run --locked -e package python scripts/build_recipes.py --keep-build`. Archive tests still run
and any real build or test failure still stops the command. This option uses more
disk space. Close Finder windows before manually removing the retained build trees.

Use the locked package environment. It deliberately excludes the editable plugin and core package used by
the development environment.

```bash
pixi run --locked --environment package build-channel
pixi run --locked --environment package test-channel
pixi run --locked --environment package build-offline-channel  # optional 491 MB GGUF
pixi run --locked --environment package test-offline-channel
```

These commands write only to the ignored `./channel` directory and temporary conda environments. The
build script runs rattler-build 0.76.1 over recipe-v1 inputs. The builder orders local dependencies
and indexes its output. Embedded CPU-capable package tests run against the completed channel.

### Builder comparison

The 50-artifact Apple Silicon defaults roster was measured against `b8bf461`,
before Laya merged. Optional weight packages were excluded. Three warm pairs
used separate primed caches, alternating order, fresh archives, and package tests.

| Workflow | Warm runs (seconds) | Median |
|---|---|---|
| conda-build 26.7.1 + conda-index 0.13.0 | 971.63, 1002.24, 971.39 | 971.63s |
| rattler-build 0.76.1 | 555.96, 590.50, 563.20 | 563.20s |

The observed median was 42.0% lower, saving 6 minutes 48 seconds. This measures
the complete workflows, including metadata validation, indexing, and recipe
tests. Rattler retained intermediate prefixes with `--keep-build` to avoid the
local Finder cleanup race, while conda-build used its normal cleanup. The
comparison excludes model downloads, inference, and tool installation.

The runs used conda 26.7.3 and Python 3.13.16 on macOS 26.6.2 arm64. Package
inventories and concrete dependencies matched after accounting for rebuild pins,
the format-mutex wildcard, and version-specification spelling. Three warm pairs
on one machine do not establish a Linux/Windows speedup. The later Laya additions
have not been benchmarked. Raw logs stay in ignored local research storage and
must have personal paths removed before sharing.

The end-to-end workflow builds these recipes on native `linux-64`, `linux-aarch64`, `osx-arm64`,
and `win-64` runners. It installs the recipe-built plugin and application, fetches and verifies the
pinned Qwen weight, and runs inference through both `conda model run` and `doc-summarizer`. This is a
local artifact proof. Publishing and installing a canary from a remote channel remain separate
release gates.

## Building the standalone application

`standalone/doc-summarizer/pixi.toml` defines the `osx-arm64` source environment for the embedded
application. It pins Python 3.13 and the canonical `doc-summarizer` package. The application package
then resolves the model pointer, llama.cpp engine contract, real llama.cpp package, and
`conda-model-core` from the repository-owned channel and `defaults`.

`.github/workflows/standalone.yml` and `.github/workflows/standalone-offline.yml` call the shared
`.github/workflows/standalone-build.yml` implementation. It invokes the conda-ship GitHub Action
pinned to the full 0.9.1 release commit. The action downloads the matching builder and runtime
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
offline prefix does not prove that every cached copy of the GGUF is gone. `conda-model-core` has no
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

Before writing a pointer, walk the [model admission strategy](explanation/model-strategy.md): it
decides whether the model can join and which tier of change it needs.

Each model format and quantization variant selects a checked-in pointer file. The selected pointer
is the source of truth for package metadata, plugin prefetch, materialization, and dispatch.
Do not generate a second copy under `info/`. The build script loads that file through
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
pointer, build string, digest, and size. It must not download the
weight while building the conda package.

Optional pointer fields add engine and provenance metadata without a schema bump. The validator
keeps unknown keys and checks every known optional field when present.

- **`layout`**: a map from a declared `filename` to a relative POSIX subpath of one or two
  components. Use it when the engine loads a nested checkpoint tree. Filenames stay single path
  components and weights are still materialized flat; only the engine adapter reads the map, to
  arrange the files in a temp directory of its own. `laya-en-421m` maps
  `tokenizer.json` → `tokenizer/tokenizer.json`, `tokenizer_config.json` →
  `tokenizer/tokenizer_config.json`, and `config.json` → `encoder/config.json`. Each value must
  pass the same path-component rules as a filename. Two files may not share a path, and a file's
  path may not double as a directory.
- **`interface`**: the request/response contract the model serves, e.g. `"systemone/v1"` for a
  decision model. It is informational, and must be a non-empty string when present.
- **`engine_args`**: the single source of model-specific launch flags for descriptor-driven `serve`
  and llama.cpp's temporary decision server. Use an array of literal, non-empty argv strings, with
  no NUL bytes or substitution. Do not use a shell command string. Model arguments must not select
  binding, authentication, TLS, or a different model: `--host`, `--port`, `--api-key`,
  `--api-key-file`, `--ssl-key-file`, `--ssl-cert-file`, `-m`, and `--model`, including their
  `--flag=value` forms, are reserved for the descriptor and caller. The generic forbidden list is not
  exhaustive for every engine; the llama-server decision path validates its own option vocabulary.
- **`source_purl`**: optional provenance beginning with `pkg:`. It does not replace the source URL,
  immutable revision, exact sizes, or hashes. In a Hugging Face PURL of the form
  `pkg:huggingface/...@<rev>`, `<rev>` must equal `source_revision`. Do not add it to existing
  pointers merely to populate the field.

The id `engines` is reserved case-insensitively for descriptor content under
`share/conda-model/engines/`; never use `engines` or any case variant as a `model_id`. This portable
rule keeps model and descriptor directories distinct on case-insensitive filesystems. Validate
pointers with the `conda-model-core` validator and the canonical repo-root
[pointer JSON Schema](../schemas/conda-model.v2.schema.json). The
{download}`draft pointer CEP <../spec/ceps/cep-XXXX-model-pointer-files.md>` records the portable contract and
the cross-field checks that JSON Schema cannot express.

For a GGUF decision pointer, author `engine_args` with the shared helper rather than deriving a
second set of flags in a recipe or a `conda-model-core` handler:

```bash
python scripts/decision_engine_args.py --write
python scripts/decision_engine_args.py --check
```

`--write` fills the checked-in decision pointers from their GGUF headers, fetched with HTTP Range
requests. `--check` compares the committed arrays and exits non-zero on drift. Both modes use the
same recommendation function as the launch guard: context is `min(header context, 8192)`; `laya` and
`clef` also set batch and micro-batch to that context, while other decision types do not add batch
flags. The decision guard accepts the equivalent `-c`, `-b`, and `-ub` aliases and underscore
spellings, but rejects duplicate aliases and `--flag=value` syntax, which the pinned llama-server
does not parse. Its pointer options are limited to these three flags, `--threads`,
`--threads-batch`, `--gpu-layers` (and their native aliases), and `--offline`. Extra options go
after the user's `--` and are deliberate overrides. Regenerate the arguments when an upstream
revision changes, then follow the normal recipe build-number contract.

A diffusers pipeline is a whole directory tree (`model_index.json`, `scheduler/`, `text_encoder/`,
`tokenizer/`, `transformer/`, `vae/`) in which several components share file names
(`config.json`). Its pointer uses flat names `<dir>__<file>` (`transformer__config.json`) and a
`layout` entry mapping each back to `<dir>/<file>`. `scripts/make_hf_pointer.py --flatten-layout`
writes both from a Hugging Face revision; without the flag the script refuses a nested repository.
A text-to-image pointer may also carry **`generation`** defaults (`num_inference_steps`,
`guidance_scale`, `width`, `height`), which the diffusers adapter validates and the user's flags
override. Keeping them in the pointer keeps the adapter model-agnostic, so a new diffusers model is a
recipe-only change.

A pointer whose format a Python engine loads (`safetensors`, `laya`, `diffusers`) may never declare
a `.py` file, even when the upstream repository ships helper scripts next to the weights. The
diffusers adapter also refuses any `model_index.json` component that is not a diffusers or
transformers class, because diffusers would otherwise import it from the repository.

The model license is a separate immutable recipe source. Rattler-build verifies its SHA-256 digest,
the build checks its exact size, and the resulting package carries it under `info/licenses/`.

The optional weights recipe reads the same checked-in pointer rather than duplicating its metadata.
It disables binary relocation and prefix-file detection so rattler-build never treats the GGUF as a
relocatable executable. The immutable upstream Apache-2.0 license is included in the package. A
public standalone release still requires the repository license tracked by issue #7 and accessible
third-party license information.

## Add an engine

A new engine is a tier 3 change in the [model admission strategy](explanation/model-strategy.md);
check there first whether an existing engine and a pointer `layout` already cover the model.

An engine package declares the real runtime it delegates to and depends on `conda-model-core`.
Keep engine choice explicit in the model pointer. Hardware metadata may refuse a declared engine, but
must not select another one. Every executable path must go through the prefix resolver in `conda-model-core` so
it works in POSIX `bin`, Windows `Library/bin`, and Windows `Scripts` layouts. Windows engines must
provide native executables: `.bat` and `.cmd` wrappers are refused to avoid shell interpretation.

Name an engine after the runtime it wraps (`llamacpp-engine`, `airllm-engine`), never after a task.
One engine can support several tasks: `llamacpp-engine` has text generation and vision execution
paths, and also bundles llama.cpp for solve-only embeddings. The task lives in the pointer's `task`
field and in the CLI and serve contract, both of which we own.

### Ship a serve descriptor

Every engine package must install exactly one descriptor, even when it has no serve path:

```text
share/conda-model/engines/<engine>/conda-model-engine.json
```

Use `schema_version: 1`, set `engine` to the directory and package name, name the wrapped `runtime`,
and provide a `serve` object keyed by exact pointer task. An engine with no server ships
`"serve": {}`; this distinguishes a known engine without a serve path from an incomplete engine
installation. Repository tests validate every checked-in descriptor with both the `conda-model-core` validator
and the canonical repo-root
[engine descriptor JSON Schema](../schemas/conda-model-engine.v1.schema.json). Do not add Python to a
`noarch: generic` engine's host requirements just to validate at build time.

Each non-empty serve entry declares:

- `binary`: one executable name, or `${PYTHON}` for the target environment's interpreter;
- `args`: an argv template using only `${PYTHON}`, `${PREFIX}`, `${WEIGHTS}`, `${HOST}`, and
  `${PORT}`, with no shell evaluation;
- `protocol` and `endpoint`: the API base exposed by that task;
- optional `auth`: exactly one of `{"flag": "--api-key"}` or `{"env": "ENV_NAME"}`; and
- optional `extra_args`: a boolean defaulting to true.

The proposed portable descriptor contract covers `schema_version`, `engine`, `runtime`, and `serve`.
Conda-model adds optional `module`, `run`, and `chat` fields for its own execution paths. For a new
engine implementing a supported task, package a Python adapter, set `module` to its dotted module
name, and set the task's `run` mode to `python`. `conda-model-core` invokes it with the target prefix's
Python in isolated mode, using the task-specific adapter hand-off; it does not need an engine-name
handler. An engine with no run path should explicitly provide `"run": {}`; an absent `run` field is
ambiguous and asks users to upgrade. The current native `run` and `chat` modes are built into
`conda-model-core` and have a fixed vocabulary: adding another native mode requires a core and
descriptor-vocabulary change, not just a descriptor. Do not invent an arbitrary verb DSL.

For a decision server, conda-model additionally requires `run.decision` to be `python` or
`systemone-server`. A Python decision server must use `${PYTHON}` as its binary and begin its
arguments with `-I`, `-m`, the declared `module`, `serve`, `${PREFIX}`, `${WEIGHTS}`. The native mode
must use `llama-server` with `-m`, `${WEIGHTS}` as its first arguments; it triggers the GGUF decision
guard and must not select another model. Its other arguments may only set validated execution options:
`--threads`, `--threads-batch`, `--gpu-layers` (or their native aliases), and `--offline`. Model,
context, batch, and unknown options are refused; keep model-specific correctness flags in the pointer.
Native decision authentication is either absent or `{"flag": "--api-key"}`. Both modes must also
include `--host`, `${HOST}` and `--port`, `${PORT}` exactly once, so the server honors the requested
bind address. Without the decision run metadata conda-model refuses to serve and instructs the user to
upgrade the engine.
The compatibility check runs before advertising a serve capability or fetching weights. These are
conda-model extension requirements, not mandatory fields in the proposed portable serve contract. See
[core and engine version skew](how-it-works.md#core-and-engine-version-skew) before relying on
mixed client and engine versions.

The serve launcher composes the resolved binary, descriptor template, authentication, pointer
`engine_args`, and user flags in that order. Environment auth sets the child variable instead of
adding argv. If `auth` is absent, requesting an API key must refuse; never launch an unauthenticated
server instead. A missing descriptor must produce a reinstall instruction, not a hardcoded fallback.

Keep descriptor bytes identical across target subdirs for each build. The ecosystem-branched
`llamacpp-engine` is an exception across channels: its forge descriptor omits decision paths because
its pinned runtime cannot execute them. When conda-forge publishes a verified compatible runtime,
restore those paths together with the decision model builds and parity checks in #59. Other engines
use identical descriptors in both ecosystems. Use placeholders and prefix-local binary lookup rather
than absolute paths, build-host details, or channel-specific commands. The
{download}`draft engine-descriptor CEP <../spec/ceps/cep-XXXX-model-engine-descriptors.md>` specifies
lookup order, validation, and launch behavior.

### Interim and standard engines

A **standard engine** wraps a general runtime from the ecosystem (`llama.cpp`, vLLM, MLX) that
supports many models. An **interim engine** wraps a model author's reference runtime. It lets a new
model class ship before any standard runtime supports it. The policy for when to add one is in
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

**1. Package the reference runtime.** Follow the AirLLM layout:

- **The library recipe** (`recipes/airllm`): `noarch: python`, built from a pinned PyPI sdist or a
  tagged source release. It carries only the core dependencies, never optional extras.
- **The adapter** (`recipes/conda-model-airllm`, source under `engines/airllm/`): a `noarch: python`
  package. `conda-model-core` reads the installed pointer, resolves the target environment's Python, and
  invokes `python -I -m conda_model_airllm`; it never imports the reference runtime itself. The
  public commands remain `conda model run`/`decide`/`serve MODEL` and `cm`.
- **The engine** (`recipes/airllm-engine`): a dependency bundle with no code of its own. Build it per
  subdir only when it needs platform-specific dependencies.

The first interim engine, `laya-engine` (`recipes/laya` → `recipes/conda-model-laya` from
`engines/laya/` → `recipes/laya-engine`), is the worked example for a non-text task. Its model,
`laya-en-421m`, uses the `laya` format token, a `layout` map for the nested checkpoint tree, and
the `decision` task with its own `decide` verb and `/v1/systemone` serve contract.

Before writing any recipe, check every dependency on both ecosystems for each target subdir with
`conda search --platform <subdir>`. Confirm that the PyPI name is really the model author's project.

A standard runtime can also be a Python library with no CLI of its own. `diffusers-engine` is the
worked example: `diffusers` and `pytorch` come straight from the ecosystem (no library recipe), and
`conda-model-diffusers` (`engines/diffusers/`) is the adapter that turns the `text-to-image` run
contract into a pipeline call. It follows the same adapter → engine layout as an interim engine but
is not marked interim, because there is nothing to swap it to. When the ecosystem's default
`pytorch` would be a CPU build on a CUDA machine, give the engine a CUDA build that outranks the CPU
one and requires `__cuda` (the `onnx-engine` pattern), as `diffusers-engine`'s `h_cuda_*` build does.
This expresses a preference, not a guarantee: classic has selected the CPU diffusers engine in a
CUDA-enabled solve. Require an explicit engine build when CUDA is essential; see the
[package catalog](packages.md#models).

**2. Publish the model.** The model recipe uses the variant-matrix layout every model uses. Its
interim build has its own format token, a pointer naming the interim engine, and the usual pinned
revision and per-file digests. If the interim build is the only build, it can take the default
format tier (+1000).

**3. Wait for a release, not a pull request.** The swap starts only when the standard runtime's
support is in a tagged release published on `defaults`/`pkgs/main` (for `./channel`) or `conda-forge`
(for `./channel-forge`). An open or merged upstream PR is a signal to prepare, not to build. Never
build the standard runtime from a branch or pull it from a third channel.

**4. Add standard builds to the same model package.** Add format variants (for example
`gguf_q8_*` and `gguf_q4km_*`) with their own pointers naming the standard engine. If the
architecture needs a newer runtime than the engine pins, add a runtime version floor to those builds
(the `ling-mini-2.0` precedent). Then bump `rebuild`. Keep the package name and version. Change the
version only if the upstream weights change.

**5. Gate the default on parity.** The new builds stay explicit-only until a fixed probe set returns
the same answers from both builds, within a tolerance stated in the recipe or docs. Quantized builds
won't reproduce probabilities exactly, so state what "the same" means: the same top answer, or a
maximum probability difference. Parity also covers the request surface: the standard engine's
released `serve` endpoint must accept every request the interim engine's endpoint accepts. A
runtime shim that rewrites requests does not count. (`laya-en-421m` passed answer parity on
llama.cpp 0.6.0 but not this one, so its GGUF builds are still explicit-only.) Once parity holds,
move the default format tier to the standard
builds and bump `rebuild` again. An unpinned `conda update` then moves environments onto the standard
engine. Say so in the release notes. Users who pinned the interim build keep it.

**6. Deprecate the interim engine.** Mark it deprecated in `docs/packages.md`. Leave it and its model
builds in the channel, and add no new models to it. Remove it only in a deliberate, announced cleanup.

The user-facing contract (task, CLI verbs, serve API, output shape) must not change at any step. If a
swap would change it, the contract was tied to the engine and needs fixing first.

## Legacy teaching channel

`scripts/build_channel.py` remains for the wider historical model and solver demos. It hand-assembles
artifacts and is not used by package tests, inference CI, or releases. New supported packages belong
under `recipes/`; `scripts/build_recipes.py` discovers every recipe there. Both builders replace the ignored
`./channel` directory. The legacy demo scripts detect when their larger catalog needs rebuilding.
