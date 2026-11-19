# Model admission strategy

This page decides **whether** a model can join the channels and **what the change costs**, for every
kind of model the roster serves. [Package authoring](../package-authoring.md) covers **how** to write
the recipe. The channel policy, ecosystem-only builds, the build-number contract and the interim
engine gate live in `AGENTS.md`; this page applies them and does not restate them.

Settled questions are recorded under [Decisions](#decisions). Reopen one only with new evidence, and
update this page in the same change.

## Vocabulary

Two different things are both called "variant". Keep them apart.

| Term | Meaning | Example |
|---|---|---|
| **Model package** | One conda package per upstream model and weights version. | `z-image-turbo 1.0.0` |
| **Build** | One conda build of that package, chosen by the solver. Comes from the `format` × `quant` matrix in `variants.yaml`. | `diffusers_f32_328a91d_1104` |
| **Format token** | How the weights are laid out and which engine loads them. Lowercase, no `-` or `_`. | `gguf`, `mlx`, `gptq`, `onnx`, `ggml`, `safetensors`, `laya`, `diffusers` |
| **Quant token** | The stored precision of the dominant weights. Lowercase, `_` removed. | `q4km`, `q80`, `bf16`, `f16`, `f32`, `4bit` |
| **Engine** | A dependency bundle for one runtime, named after the runtime, never the task. | `llamacpp-engine`, `diffusers-engine` |
| **Adapter** | Our checked-in Python module that turns the run contract into calls to a library with no CLI. | `conda-model-diffusers` |
| **Task** | The user-facing contract: which verbs work, what goes in, what comes out. | `text-generation`, `text-to-image` |
| **Pointer** | The checked-in `conda-model.json` of one build: pinned revision, files, digests, `layout`. | |
| **Upstream variant** | A file-name suffix inside one Hugging Face repo. **Not** a conda build by itself. | `model.fp16.safetensors` |

## The admission path

Answer these in order. The first "no" decides the outcome.

1. **Weights.** Is the license on the admitted list ([Licenses](#licenses))? Is a 40-character
   revision pinned? Is the repo ungated? First-use fetch sends no token, so `gated: "auto"` counts
   as gated; a gated model needs an ungated mirror of the same files that carries the license.
   Does the model run without repository code? A pointer never carries a `.py` file.
   If any answer is no, the model is not admitted.
2. **Task.** Does an existing task fit? If not, the model needs a new task (tier 4), and the
   contract is designed first.
3. **Engine.** Does an existing engine load this architecture, in a release published on **both**
   ecosystems for the target subdirs? If yes: tier 0 or 1. If a general runtime on both ecosystems
   does: a new standard engine (tier 3). If only the authors' reference code runs it: apply the
   interim engine gate in `AGENTS.md`. Otherwise, wait. Never add a third channel.
4. **Hardware.** Does a real build fit its floor ([Hardware](#hardware))? If not, ship a smaller
   build or wait for an engine feature ([Known extensions](#known-extensions)).
5. **Ecosystems.** Does it work on both channels? If only one ecosystem's runtime supports it,
   follow the ecosystem-only rules in `AGENTS.md`.

## Cost tiers

Most debates come down to this: what does the change touch?

| Tier | Change | Touches | Runtime bump |
|---|---|---|---|
| 0 | A new build of an existing package (another quant or format) | That model recipe: one variant, one pointer, `rebuild` | No |
| 1 | A new model on an existing engine and task | A new model recipe, tests, docs | No |
| 2 | A new pointer key or adapter behaviour (e.g. `generation`) | The adapter, then the engine pin, then each model's `rebuild` | No |
| 3 | A new engine for an existing task | Engine and adapter recipes, a dispatch-table entry | **Yes**, propagated to every pin |
| 4 | A new task | Runtime and plugin CLI contract, the dispatch matrix, docs | **Yes** |

Prefer the lowest tier that works. A request that looks like tier 3 or 4 is often tier 0 or 1 once
the pointer `layout` is used.

## By model type

| Type | Task | Formats → engine | Pointer shape | Notes |
|---|---|---|---|---|
| Text LLM | `text-generation` | `gguf` → llamacpp (all subdirs); `mlx` → mlx (osx-arm64); `gptq` → vllm (CUDA, linux-64); `safetensors` → airllm (layer streaming for small VRAM); `onnx` → onnx | Single file or flat shards | GGUF Q4_K_M is the usual default. MLX and GPTQ are platform builds of the same package. AirLLM builds are explicit-only, for models too big for the card. |
| Embeddings | `embedding` | `gguf` → llamacpp | Single file | Solve-only in this POC. |
| Vision → text | `image-text-to-text` | `gguf` → llamacpp | Two files: the model and its `mmproj` projector | Both files in one pointer; the projector is not a separate build. |
| Speech → text | `speech-to-text` | `ggml` → whispercpp | Single file | `whisper.cpp` is on both ecosystems for every subdir. |
| Decision | `decision` | `laya` → laya (interim, the default on both channels); `gguf` → llamacpp (main channel only, explicit-only) | Nested tree via `layout` (`laya`); single file (`gguf`) | The GGUF builds passed answer parity but stay explicit-only until a released llama-server accepts every request Laya's app accepts. conda-forge's llama.cpp lags (#59), so its engine descriptor omits decision run and serve capability. |
| Text → image | `text-to-image` | `diffusers` → diffusers (CUDA build, or CPU/MPS build) | Whole pipeline tree: `<dir>__<file>` flat names plus `layout`; `generation` defaults | Tier 1 for any pipeline class shipped by the oldest ecosystem diffusers (currently 0.39 on `pkgs/main`) whose components are all diffusers or transformers classes. |

Text-to-image candidates evaluated in October 2026:

| Model | Status |
|---|---|
| FLUX.2 [klein] 4B | Tier 1, ready. Apache-2.0, ungated, `Flux2KleinPipeline`. Exclude the duplicate root single-file checkpoint. |
| SDXL base 1.0 | Tier 1. Pin the full-precision files, or add an `f16` build ([upstream variants](#upstream-repo-shapes)). |
| Qwen-Image-2512 | Tier 1 with a ~48 GB floor (the 20B bf16 transformer alone is ~41 GB); 24 GB needs quantized loading ([Known extensions](#known-extensions)). |
| FLUX.1 [schnell] | Blocked: gated, and its 12B bf16 transformer alone fills 24 GB. FLUX.2 [klein] 4B supersedes it. |

## Upstream repo shapes

Pointers handle every common Hugging Face layout without engine code:

| Repo shape | Pointer |
|---|---|
| One weight file | One `files` entry; `weights_subpath` names it. |
| Flat shards | One entry per shard, plus the index file. |
| Nested tree (diffusers, Laya) | Flat names `<dir>__<file>`; `layout` maps each back to `<dir>/<file>` (at most two path components). `scripts/make_hf_pointer.py --flatten-layout` writes both. |
| Upstream variant files (`*.fp16.safetensors`) | A **separate conda build** with its own quant token (`diffusers_f16_*`). Its pointer pins the variant files, and `layout` places each under the default name (`unet__diffusion_pytorch_model.fp16.safetensors` → `unet/diffusion_pytorch_model.safetensors`). The adapter never takes a `variant` argument. |
| Sharded upstream variants | As above, but rename only the **index** (`model.safetensors.index.fp16.json` → `model.safetensors.index.json`) and keep the shard names, which the index refers to. |
| Duplicate formats in the repo (ONNX, OpenVINO, Flax, root single-file checkpoints) | Exclude them, unless the build's format is that format. |
| README, images, `.gitattributes`, `LICENSE*` | Excluded by default. The license is a separate immutable recipe source. |

## Build selection

- The build number is `rebuild + format tier (+1000) + quant tier (+100)`. Exactly one build per
  subdir and ecosystem takes both tiers: the one an unpinned install should get.
- A standard-engine build that replaces an interim one stays explicit-only until it reaches
  parity, as defined in `AGENTS.md` (answers **and** request surface).
- Engines with hardware-specific builds (`onnx-engine`, `diffusers-engine`) are pinned by version
  only (`==0.1.0`), so the solver picks the CUDA or the CPU build. Build numbers are preferences,
  not guarantees: classic selected the CPU diffusers engine in a `pkgs/main` linux-64 solve with
  CUDA 12.9 and Python 3.12. The cause of that particular choice is not established. Require CUDA
  explicitly with `diffusers-engine[build=h_cuda_*]` when needed; see
  [the package catalog](../packages.md#models). Bump the model's `rebuild` when the engine changes
  anyway.

## Hardware

- Hardware metadata **refuses** a declared engine; it never selects a different one.
- The `__gpu_mem` floor is the **measured** peak with the engine's default memory mode (model CPU
  offload for diffusers), rounded up. An unmeasured floor is marked as an estimate in
  `docs/packages.md` until someone measures it.
- Metal reports about ¾ of unified memory as `__gpu_mem`, so a macOS floor is declared separately
  with an `if: osx` selector.
- If an ecosystem's default solve would put a CPU runtime on a CUDA machine (conda-forge `pytorch`
  on win-64), the engine gets a CUDA build that outranks its CPU build and requires `__cuda`.
- State the first-use download size in `about.description` and in `docs/packages.md`.

## Licenses

| License | Admitted |
|---|---|
| Apache-2.0, MIT, BSD | Yes |
| OpenRAIL / OpenRAIL++ | Yes; the use restrictions travel in the package's license file |
| Non-commercial or research-only (FLUX Non-Commercial, Qwen Research) | **Open decision** |
| No license, or unclear | No |

## Decisions

Settled; reopen only with new evidence.

| Decision | Why |
|---|---|
| A diffusers pipeline has its own format token (`diffusers`), not `safetensors` | `safetensors` means AirLLM in install sugar and in the format mutex. |
| The quant token names the **stored** precision, not the compute dtype | The build string describes the artifact. `z-image-turbo` is `f32` though it runs in bf16. |
| Model-specific generation defaults live in the pointer (`generation`) | Keeps the adapter model-agnostic, so a new diffusers model is tier 1. |
| Upstream variants become conda builds plus `layout` renames | No adapter change, and the solver already understands builds. |
| `diffusers-engine` is a standard engine, not interim | It is a general runtime from both ecosystems; there is nothing to swap it to. |
| Pointers never carry `.py`; adapters refuse components that are not diffusers or transformers classes | No repository code runs, whatever the engine. |
| A gated repo needs an ungated mirror | First-use fetch sends no token. |
| A CUDA engine build has a higher build number and requires `__cuda` | One package supports CUDA, Apple Silicon and CPU-only machines; solver preferences are not a guarantee, so require the CUDA build explicitly when needed. |

## Known extensions

These need code, so they come before the models that depend on them.

| Extension | Unlocks | Tier | Prerequisite |
|---|---|---|---|
| Quantized loading for diffusers (8-bit or 4-bit) | Qwen-Image-2512 and FLUX.1 at 24 GB | 2 | `bitsandbytes` or `torchao` on both ecosystems for every target subdir |
| `make_hf_pointer.py --variant fp16` | Writing variant renames automatically | Tooling only | None |
| Image editing (image in, image out) | Qwen-Image-Edit, FLUX.2 [klein] editing | 4 | Design the input contract |
| Text-to-video | Wan 2.1 1.3B and others | 4 | Design the output contract |
| `serve` for images | An HTTP image endpoint | 4 | Design the API |

## Open decisions

1. **Non-commercial licenses.** Admit with a visible flag, publish in a separate channel, or
   exclude? This decides whether FLUX.2 [klein] 9B, FLUX.2 [dev] and Qwen-Image-2.1 are candidates.
2. **Download ceiling.** Is there a maximum first-use download for the default roster?
   `z-image-turbo` is about 33 GB.
3. **Quantization library.** Which one, if any, we accept for quantized diffusers loading.

## Checklist for a new model

1. Walk [the admission path](#the-admission-path) and record the tier in the PR description.
2. Check every new dependency on both ecosystems with `conda search --platform <subdir>`.
3. Generate the pointer with `scripts/make_hf_pointer.py` at a pinned revision.
4. Write the recipe ([Package authoring](../package-authoring.md)) and bump build numbers as
   `AGENTS.md` requires.
5. Assert the rendered build strings in `scripts/test_recipes.py` for both ecosystems.
6. Add the row to `docs/packages.md` with its floor (measured or estimated) and download size.
