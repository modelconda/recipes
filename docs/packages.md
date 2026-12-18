# Package catalog

[Your first model](https://modelconda.github.io/tutorials/first-model/) shows how to pick a build,
and [architecture](https://modelconda.github.io/explanation/architecture/#the-package-graph)
explains how a build selects its engine. See
[commands and environments](https://modelconda.github.io/conda-model/reference/commands/) for the
commands with and without the plugin.

This catalog lists the packages that `recipes/` and `scripts/build_recipes.py` build, and that
`.github/workflows/e2e.yml` tests. Every model package is named after the model alone. Its weight
`format` and `quant` are recipe variants encoded in the build string
`{format}_{quant}_{hash}_{build_number}`, and a MatchSpec selects one, for example
`qwen2.5-0.5b[build=gguf_q80_*]`. The "Demonstrates" column says what each package shows.

The packages fall into four groups:

- [Engines](#engines): metadata-only packages that pull in an inference runtime.
- [Models](#models): a checksum-pinned reference to the weights, plus the engine they need.
- [Consumer apps](#consumer-apps): applications that list a model among their dependencies.
- [Infrastructure](#infrastructure): the fetch mechanism and the optional plugin.

Model packages don't bundle weights or binaries. A model package is a small JSON pointer. The one
exception is the optional `qwen2.5-0.5b-weights` recipe, which packages the GGUF file for the fully
offline standalone example. Large components such as `llama.cpp`, `faiss-cpu`, `onnxruntime`,
`vllm`, and `pypdf` are ordinary dependencies, resolved at install time from the channel's
ecosystem: `pkgs/main` for `./channel` and conda-forge for `./channel-forge` (see
[AGENTS.md](https://github.com/modelconda/recipes/blob/main/AGENTS.md)). The published `modelconda`
channel is the conda-forge build.

`all` below means the four platforms that CI builds and installs on: `linux-64`, `linux-aarch64`,
`win-64`, and `osx-arm64`. Windows on ARM isn't covered, because `pkgs/main` has no `win-arm64`
`llama.cpp`.

## Engines

An engine package depends on the runtime from the channel's ecosystem and on `conda-model-core`.
Each model names its engine. The solver checks that choice, and can only pick a platform or
accelerator build of that same engine.

| Package | Format → runtime | Hardware gate | Platforms | Demonstrates |
|---|---|---|---|---|
| `llamacpp-engine` | GGUF → `llama.cpp` (`pkgs/main` 0.6.0, conda-forge 13209) | none (CPU/Metal/CUDA) | all | The baseline: one engine on every OS, with no hardware requirement. It also answers the `decision` task, because `llama-server` in both runtimes serves `/v1/systemone`. |
| `onnx-engine` | ONNX → `onnxruntime` | `__cuda` picks the `h_cuda_*` or `h_cpu_*` build | all | A hardware choice within one engine. The CUDA build has the higher build number, so it's preferred when the CUDA runtime is compatible, and the CPU build stays available. |
| `mlx-engine` | MLX → `mlx-lm` | Apple Silicon only | `osx-arm64` | A platform requirement: the package only exists for Apple Silicon, because `mlx-lm` is `osx-arm64` only on both channels. |
| `vllm-engine` | GPTQ → `vllm` | `__cuda >=12`, `__gpu_mem >=16` | `linux-64`, Python 3.11/3.12 | Needs a CUDA build of vLLM from the channel's ecosystem. Other platforms and machines without a GPU can't install it. Inference on NVIDIA hasn't been verified. |
| `airllm-engine` | safetensors → `conda-model-airllm` → `airllm` (+ `pytorch`, and `mlx` and `psutil` on osx-arm64) | none on the engine, each model declares a `__gpu_mem` floor per layer | `linux-64`, `osx-arm64` | Layer streaming: a model too large for the GPU still runs, one decoder layer at a time. Only `run` is supported (no `chat` or `serve`), and the time per token is roughly model bytes ÷ disk bandwidth. The engine is a dependency bundle per platform with no code of its own, and the `conda-model-airllm` adapter it depends on runs the model. The first run splits the checkpoint into layer shards in the cache, shared and reference-counted. On macOS, AirLLM always uses its MLX class, which only supports Llama. Inference on NVIDIA hasn't been verified. |
| `whispercpp-engine` | ggml → `whisper.cpp` | none | all | `whisper.cpp` is on both channels for every target platform, including `win-64`. |
| `diffusers-engine` | diffusers → `conda-model-diffusers` → `diffusers` (+ `pytorch`, `transformers`, `accelerate`) | `h_cuda_*` requires `__cuda >=12` and CUDA PyTorch, and `h_cpu_*` is also available (MPS on Apple Silicon). Each model declares a `__gpu_mem` floor. | all (`noarch: generic`), models target `linux-64`, `win-64`, `osx-arm64` | A standard engine for `text-to-image` that needs an adapter: the stock `diffusers` library from the channel's own ecosystem, run by `conda-model-diffusers`. The CUDA build has a higher build number, but the solver doesn't always prefer it. Only `run` is supported: one prompt, one PNG. |

## Models

A model package is a pointer that names the format, the engine, and the checksum-pinned weights. It
depends on its engine, and the weights are downloaded and checked against their SHA-256 digests on
first use. The VRAM column is the `__gpu_mem` floor, a `run_constrained` entry. A blank means the
model fits anywhere. The floor is only enforced where something reports `__gpu_mem`, which is the
plugin, and otherwise has no effect, so pixi and mamba never refuse a model because of it.

Most text generation models come in several builds: two GGUF quantizations, an `mlx_4bit_*` build
for osx-arm64, and for some models on `linux-64`, a `gptq_int4_*` build that uses CUDA vLLM. Its
runtime on defaults currently supports Python 3.11 and 3.12, and inference on NVIDIA hasn't been
verified. Build numbers make `gguf_q4km_*` the default for these text models on every platform,
and the MLX and GPTQ builds need an explicit `[build=...]` glob. Every build is a real,
checksum-pinned pointer. Models without an upstream MLX or GPTQ conversion, and the embedding,
speech, and vision models below, which only work with one format, come in a single format on
purpose, to show that a format can't always be swapped.

The defaults are build-number preferences among the builds available to the solve. The pinned
llama.cpp 0.6.0 is included in `current_repodata.json`, so the GGUF default resolves without
a full-index retry. Use an explicit build glob when the format matters. On Apple Silicon the classic
solver weighs tracked features before build numbers, and MLX's NumPy dependency pulls in the `nomkl`
feature, so a bare classic solve can pick MLX over the higher GGUF tier.

For `z-image-turbo`, a classic solve on `pkgs/main` linux-64 selected the CPU engine build
even with CUDA 12.9 reported and Python 3.12. The cause of that particular choice is not yet
established. If CUDA is required, request the CUDA engine explicitly alongside the model, using
the channel for your ecosystem, and check that the resolved engine and PyTorch builds are CUDA:

```console
conda install --override-channels -c ./channel -c defaults z-image-turbo 'diffusers-engine[build=h_cuda_*]'
```

The explicit build requires CUDA 12 or newer and a compatible CUDA PyTorch. If those aren't
available, the solve fails instead of falling back to the CPU engine. The CPU engine doesn't itself
require CPU PyTorch.

### Text generation

These run on CPU or Metal through `llama.cpp`:

| Package | Family | Build variants | VRAM | Platforms | Demonstrates |
|---|---|---|---|---|---|
| `qwen2.5-0.5b` | Qwen | `gguf_q4km_*` (default), `gguf_q80_*`, `mlx_4bit_*`, `gptq_int4_*`, `safetensors_bf16_*` (linux-64) | — | all | The reference model: four formats, with quantizations per format. Its AirLLM build (`Qwen/Qwen2.5-0.5B-Instruct`) is the one CI runs through layer streaming on CPU. |
| `gemma-2-2b` | Google | `gguf_q4km_*` (default), `gguf_q80_*`, `mlx_4bit_*` | 4 GB | all | A second vendor, with the usual two GGUF builds and one MLX build. |
| `phi-3.5-mini` | Microsoft | `gguf_q4km_*` (default), `gguf_q80_*`, `mlx_4bit_*` | 4 GB | all | A third vendor. |
| `mistral-7b` | Mistral | `gguf_q4km_*` (default), `gguf_q80_*`, `mlx_4bit_*` | 8 GB | all | A fourth vendor. |
| `llama-3.1-8b` | Meta | `gguf_q4km_*` (default), `gguf_q80_*`, `mlx_4bit_*`, `gptq_int4_*` | 8 GB gguf / 16 GB gptq | all | The mid-size model, which also shows the vLLM/GPTQ refusal. |
| `ling-mini-2.0` | inclusionAI | `gguf_iq2xs_*` | 8 GB | all | A minimum engine version: its `bailingmoe2` architecture needs `llama.cpp >=0.0.6872`. Only one quantization, since upstream has no MLX or GPTQ conversion of this new MoE model. |
| `qwen2.5-7b` | Qwen | `gguf_q4km_*` (default), `gguf_q80_*`, `mlx_4bit_*`, `gptq_int4_*` | 8 GB gguf / 16 GB gptq | all | One model in several formats, with a refusal. GGUF is the default (llama.cpp, every OS). `[build=gptq_*]` selects vLLM and is refused on a machine without CUDA (`vllm-engine` → `__cuda >=12`). |
| `tinyllama-1.1b` | TinyLlama | `safetensors_bf16_*` (AirLLM) | 2 GB (per layer) | linux-64, osx-arm64 | The AirLLM model you can run on a laptop. A small Llama checkpoint streamed one layer at a time: about 2.2 GB of weights, plus about 2.2 GB for the layer split on the first run. `conda install tinyllama-1.1b`, then `conda model run tinyllama-1.1b "…"`. |

### Memory floors and refusals

These packages have complete download metadata, but they're here to show what the solver refuses:

| Package | Family | Build variants | VRAM | Platforms | Demonstrates |
|---|---|---|---|---|---|
| `gemma-2-27b` | Google | `gguf_q4km_*` (default), `gguf_q80_*`, `mlx_4bit_*` | 32 GB | all | Refused on a typical laptop because of its `__gpu_mem` floor. `report-writer` depends on it. |
| `llama-3.3-70b` | Meta | `gguf_q4km_*` (default), `gguf_q5ks_*`, `mlx_4bit_*`, `safetensors_bf16_*` (linux-64, osx-arm64) | 48 GB gguf/mlx / 4 GB safetensors | all | A higher floor, where memory alone decides. The higher quantization is the single-file Q5_K_S, since Q8_0 is split into shards upstream. It also shows what AirLLM is for: on a 4 GB GPU, `[build=gguf_*]` is refused while `[build=safetensors_*]` installs (about 141 GB of pinned bf16 shards, streamed one layer at a time). The weights come from `unsloth/Llama-3.3-70B-Instruct`, an ungated third-party mirror of the Meta checkpoint (as with the `bartowski` GGUF), pinned by revision and by each file's SHA-256. CI never downloads them. |

### Other engines and tasks

These cover speech, vision, embeddings, and an engine that can be installed but not run yet:

| Package | Format / task | Engine | Build variants | VRAM | Platforms | Demonstrates |
|---|---|---|---|---|---|---|
| `whisper-base-en` | ggml / speech-to-text | whispercpp | `ggml_f16_*` | — | all | A task other than text on the same machinery, with an audio file as input. The token is `ggml`, never `ggml-whisper`, because build strings can't contain `-`. |
| `qwen2-vl-2b` | GGUF / image-text-to-text | llamacpp | `gguf_q4km_*` | 4 GB | all | Vision on the same llama.cpp engine, through its `llama-mtmd-cli` binary. |
| `bge-small-en` | GGUF / embedding | llamacpp | `gguf_q4km_*` | — | all | The retrieval side of RAG: a pinned embedding model as a dependency. `notes-qa` depends on it. |
| `phi-3-mini` | ONNX / text | onnx | `onnx_int4_*` | 4 GB | all | Installs but can't run (empty `files[]`). It resolves the ONNX engine everywhere and applies its hardware requirements, but has no run path, because `onnxruntime-genai` is only on PyPI (see [AGENTS.md](https://github.com/modelconda/recipes/blob/main/AGENTS.md)). |

### Decision models

System One models read a state and answer typed questions (`choice`, `score`, `noul`) with
calibrated probabilities in one forward pass, without generating text.

They run on `llama-server`'s `/v1/systemone`, which ships in `pkgs/main` `llama.cpp` 0.6.0 and in
conda-forge `llama.cpp` 13209, so they build on both channels. `decide` starts a temporary
`llama-server` for a decision model, and `serve` runs one in the foreground. That endpoint takes
llama-server's request shape, which accepts less than the retired Laya app did (see the README's
"Decisions" section).

| Package | Format / task | Engine | Build variants | VRAM | Platforms | Demonstrates |
|---|---|---|---|---|---|---|
| `laya-en-421m` | GGUF / decision | llamacpp | `gguf_q80_*` (default), `gguf_bf16_*` | — | all | The English root checkpoint of `convaiinnovations/laya` (421M parameters), from `ggml-org/Laya-GGUF` (Q8_0 ~449 MB, BF16 ~844 MB). `conda model decide laya-en-421m "I was charged twice" --choice department=billing,technical,shipping` prints a table of answers. `conda model serve` exposes `/v1/systemone`. |
| `julia-1` | GGUF / decision | llamacpp | `gguf_q80_*` (default), `gguf_bf16_*` | — | all | A small Laya-type decision model (ModernBERT, Q8_0 ~168 MB). |
| `kev-0.8b` | GGUF / decision | llamacpp | `gguf_q80_*` (default), `gguf_bf16_*` | — | all | A decoder-based (`qwen35`) decision model, Q8_0 ~812 MB. Give it instructions for the task with `--ask`, because it routes poorly when it only sees a question ID. |
| `kev-4b` | GGUF / decision | llamacpp | `gguf_q4km_*` (default), `gguf_q80_*` | 4 GB | all | The larger Kev, Q4_K_M ~3.0 GB. |
| `lev` | GGUF / decision | llamacpp | `gguf_q4km_*` (default), `gguf_q80_*` | 4 GB | all | A `qwen35` decision model that reads options from labels and answers `noul` on a 9-step rating scale, Q4_K_M ~3.0 GB. |

### Image generation

`text-to-image` models write one PNG per `run`:

| Package | Format / task | Engine | Build variants | VRAM | Platforms | Demonstrates |
|---|---|---|---|---|---|---|
| `z-image-turbo` | diffusers / text-to-image | diffusers | `diffusers_f32_*` | 16 GB (24 GB on macOS) | `linux-64`, `win-64`, `osx-arm64` | Tongyi-MAI Z-Image-Turbo (6B, Apache-2.0, 8-step distilled). The pointer pins the official diffusers pipeline (19 files, ~33 GB: an F32 transformer and VAE, a bf16 Qwen3-4B text encoder) with flat `<dir>__<file>` names and a `layout` map back to the pipeline tree, and carries its `generation` defaults (9 steps, no guidance, 1024×1024). The adapter loads it in bf16 with model CPU offload by default, which keeps the peak near the 12 GB transformer. If offload can't be enabled, the run stops and reports the failure. Pass `--no-offload` after `--` to keep the whole pipeline on the GPU, which uses more memory. Metal reports about ¾ of unified memory, so the macOS floor means a 32 GB Mac. `conda model run z-image-turbo "a red fox in snow" -o fox.png`. CI never downloads the weights, and runs the same pipeline class on a 4.5 MB test fixture with random weights. |

## The format mutex is opt-in

`model-format` is a mutex that allows only one weight format per environment. It has one build per
format (`gguf`, `mlx`, `gptq`, `onnx`, `ggml`, `safetensors`, `diffusers`), and at most one of them
can be installed in an environment. Models list it in `run_constrained` and don't require it. A
plain install allows models in different formats as long as their runtime dependencies are
compatible, such as an MLX model and a GGUF model on the same Mac. The mutex only applies when
`model-format` is part of the solve: named on the command line, forced with `model-format=*=gguf*`,
or required by an application that depends on it, as `doc-summarizer` does. Otherwise, each model
picks its format with a build glob such as `qwen2.5-0.5b[build=gguf_*]`, which doesn't affect the
rest of the environment.

Whether Whisper and llama.cpp models can share an environment depends on the ecosystem's
`whisper.cpp` build. On the main channel, `whisper.cpp 1.9.5` build 0 links the same shared
`libllama` (`>=0.6.0,<0.6.1`) as `llama.cpp 0.6.0`, so the two runtimes install together without
overlapping files. Build 1 links `libllama >=0.9.0,<0.9.1`, and a solve with only Whisper picks
it. With a llama.cpp model in the same solve, the solver picks build 0. conda-forge's newest
`whisper.cpp` (1.9.3) still bundles its own ggml and constrains `llama.cpp <0.0.0a0`, and
conda-forge's `llama.cpp` constrains `whisper.cpp` the same way.
On the forge channel, Whisper and llama.cpp models therefore need separate environments, even
without the format mutex.

## Consumer apps

Ollama has no way for a tool to depend on a model. Here, one `conda install` brings the tool, its
models, and a compatible engine in a single solve.

> ### `notes-qa`: retrieval with two models
>
> One `conda install notes-qa` resolves a complete RAG stack in a single solve: an embedding model
> (`bge-small-en`), a chat model (`qwen2.5-0.5b`, pinned to its `gguf_q4km_*` build), one engine
> that serves both (`llama.cpp`), a vector store (`faiss-cpu`), and a PDF parser (`pypdf`), each an
> ordinary conda dependency. Its `notes-qa` command runs for real:
>
> ```console
> $ notes-qa index ./my-notes/ report.pdf     # embed text + PDFs into a FAISS index
> $ notes-qa ask "who is the lead engineer?"   # retrieve top-k, answer with the chat model
> ```
>
> The retrieval logic lives in the application. `conda-model-core` keeps to one job per engine.
> `llama.cpp` on `pkgs/main` has no embedding CLI, so the application starts a short-lived
> `llama-server --embeddings` and stops it again within one command, which keeps it within the
> project's rule of running no daemons. `pypdf` extracts the PDF text. Scanned PDFs that contain
> only images would need OCR, which is out of scope. See
> [how it works](https://modelconda.github.io/conda-model/how-it-works/) for the pointer and hand-off
> it reuses.

| Package | Depends on | Platforms | Demonstrates |
|---|---|---|---|
| `notes-qa` | `bge-small-en` + `qwen2.5-0.5b[gguf_q4km_*]` + `llamacpp-engine` + `faiss-cpu` + `pypdf` | unix (`linux-64`, `linux-aarch64`, `osx-arm64`) | RAG with two models in one solve, including PDF input. Its dependencies also resolve on `win-64`, where `faiss-cpu` and `pypdf` exist, but its launcher only works on POSIX systems. |
| `model-swap` | `llama-swap` 262 + `conda-model-core` + PyYAML, no model dependency | `linux-64`, `linux-aarch64`, `osx-arm64` (main only) | A separate consumer of the inventory, pointers, and engine descriptors that writes a llama-swap configuration for the installed models that speak the OpenAI protocol. See [serve many models](https://modelconda.github.io/examples/how-to/serve-many-models/). Availability on conda-forge is tracked in modelconda/examples#9. |
| `doc-summarizer` | `qwen2.5-0.5b[gguf_q4km_*]` → `llamacpp-engine` (+ `model-format 1.0 gguf_*`) | all | The minimal application, and the example of an application that opts into the GGUF mutex. |
| `report-writer` | `gemma-2-27b[gguf_*]` (floor 32 GB) + `llamacpp-engine` | all | A refusal through a dependency the user never named: the GPU memory floor of `gemma-2-27b` stops the install. |

## Infrastructure

| Package | Kind | Demonstrates |
|---|---|---|
| `conda-model-core` | `noarch: python` | Fetches and verifies weights (`ensure_weights`) and provides the `cm` command, without depending on any one package manager. Every engine depends on it, so changes in behavior go through this one package. |
| `conda-model` | `noarch: python` | The optional plugin: adds the `__gpu_mem` check and the `conda model run/search/serve/…` commands. Everything also works on stock conda without it. |
| `model-format` | `noarch: generic` | The opt-in weight-format mutex metapackage (see above). |
| `conda-model-airllm` | `noarch: python` | The AirLLM adapter, installed only into environments with an AirLLM model (through `airllm-engine`). After reading the installed pointer, `conda-model-core` runs the adapter module with the target environment's Python in isolated mode. In one process, the adapter prepares the shared layer shards (lock, `.complete` marker, disk space check, reference token), draws the AirLLM status line, and generates. Neither `conda-model-core` nor conda's base environment contains AirLLM code. |
| `airllm` | `noarch: python` | AirLLM 4.0.1 built from the pinned PyPI sdist, for the main channel only. The forge channel uses conda-forge's `airllm`. Every dependency (`pytorch`, `transformers`, `accelerate`, …) resolves from the channel's own ecosystem, and the optional extras (`bitsandbytes`, `flash-attn`) are left out on purpose. |
| `conda-model-diffusers` | `noarch: python` | The diffusers adapter, installed only into environments with a text-to-image model (through `diffusers-engine`). `conda-model-core` runs it with the target environment's Python in isolated mode. It links the verified flat weights into a private temporary pipeline tree, refuses any `model_index.json` component that isn't a diffusers or transformers class, so no code from the model repository ever runs, loads the pipeline fully offline with `local_files_only` and safetensors only, and writes the PNG atomically with the prompt, seed, and settings in its metadata. `diffusers` comes straight from the ecosystem (`pkgs/main` 0.39, conda-forge 0.41), so there's no library recipe. |

For how a pointer is resolved and handed to an engine, see
[how it works](https://modelconda.github.io/conda-model/how-it-works/).
