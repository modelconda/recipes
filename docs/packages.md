# Package catalog

Use [the model tutorial](tutorials/first-model.md) to select a build, and
[architecture](explanation/architecture.md#the-package-graph) to understand how
that build selects an engine. See [commands and environments](reference/commands.md)
for the optional plugin and plugin-free interfaces.

This catalog lists the packages built by the **supported path**: `recipes/` + `scripts/build_recipes.py`
(exercised by `.github/workflows/e2e.yml`). Every model is a **bare-named** package whose weight
`format` and `quant` are recipe **variants encoded in the build string** `{format}_{quant}_{hash}_{build_number}`
and selected by MatchSpec (e.g. `qwen2.5-0.5b[build=gguf_q80_*]`). Each table carries a
**Demonstrates** column naming the idea that package explores.

The optional `qwen2.5-0.5b-weights` recipe packages the canonical GGUF only for the fully offline
standalone POC. Normal channel builds and the catalog below are pointer-based.

> The older hand-assembled channel from `scripts/build_channel.py` (format-in-name packages like
> `qwen2.5-7b-gguf`) is legacy research material rather than a supported path. It is intentionally left
> untouched. Names below are the **new bare-model shape**.

The packages fall into four layers:

- [**Engines**](#engines): pure-metadata packages that pull a real inference runtime.
- [**Models**](#models): a checksum-pinned weight *reference* plus the engine it needs.
- [**Consumer apps**](#consumer-apps): tools that ship a model in their own dependency graph.
- [**Infrastructure**](#infrastructure): the fetch mechanism and the optional plugin.

Normal model packages do not bundle weights or vendored binaries. A model package is a small JSON
pointer. The optional offline POC weights package is the one explicit exception. Other large
components such as `llama.cpp`, `faiss-cpu`, `onnxruntime`, `vllm`, and `pypdf` remain ordinary
`depends` edges resolved from the channel's ecosystem at install time: `pkgs/main` for `./channel`,
`conda-forge` for `./channel-forge` (see [AGENTS.md](https://github.com/modelconda/recipes/blob/main/AGENTS.md)).

`all` below means the four target subdirs the CI matrix builds and installs: `linux-64`,
`linux-aarch64`, `win-64`, `osx-arm64`. (Windows-ARM is a genuine gap. `pkgs/main` ships no
`win-arm64` `llama.cpp`.)

---

## Engines

An engine wrapper `depends` on the real runtime from the channel's
ecosystem plus `conda-model-core`. Each model declares its engine explicitly. The solver
validates that choice and may select only a platform or accelerator build within the declared engine.

| Package | Format → runtime | Hardware gate | Platforms | Demonstrates |
|---|---|---|---|---|
| `llamacpp-engine` | GGUF → `llama.cpp` (`pkgs/main` 0.6.0; conda-forge 10751) | none (CPU/Metal/CUDA) | all | The baseline: one engine, every OS, no gate. On the main channel it also answers the `decision` task: `llama.cpp` 0.6.0's `llama-server` serves `/v1/systemone`. |
| `onnx-engine` | ONNX → `onnxruntime` | `__cuda` picks `h_cuda_*` vs `h_cpu_*` build | all | A hardware *axis* on the engine — the higher build number prefers CUDA when its runtime is compatible, otherwise CPU remains available. |
| `mlx-engine` | MLX → `mlx-lm` | Apple Silicon only | `osx-arm64` | Honest platform gate — the package doesn't exist off Apple Silicon (`mlx-lm` is `osx-arm64`-only on both channels). |
| `vllm-engine` | GPTQ → `vllm` | `__cuda >=12`, `__gpu_mem >=16` | `linux-64`, Python 3.11/3.12 | Requires a CUDA build of vLLM from the channel's ecosystem. Other platforms and GPU-less hosts cannot install this engine. NVIDIA execution is not verified in this POC. |
| `airllm-engine` | safetensors → `conda-model-airllm` → `airllm` (+ `pytorch`; `mlx`, `psutil` on osx-arm64) | none on the engine; each model declares a **per-layer** `__gpu_mem` floor | `linux-64`, `osx-arm64` | Layer-streaming inference: a model too large for the GPU still runs, one decoder layer at a time. `run` only (no `chat`/`serve`): per-token time ≈ model bytes ÷ disk bandwidth. A per-subdir dependency bundle with no code of its own; the `conda-model-airllm` adapter it depends on does the run. The first run splits the checkpoint into shared, refcounted layer shards in the cache. AirLLM on macOS always uses its Llama-only MLX class. NVIDIA execution is not verified in this POC. |
| `laya-engine` — **interim → `llamacpp-engine`** | laya → `conda-model-laya` → `laya` (+ `pytorch`) | none (CPU, MPS or CUDA through pytorch's own builds) | all | The first **interim engine** (see [package-authoring](package-authoring.md#interim-and-standard-engines)): it wraps Laya's reference runtime for the `decision` task, and is `laya-en-421m`'s default engine on both channels. llama.cpp 0.6.0 on `pkgs/main` runs Laya, so `laya-en-421m` also has opt-in GGUF builds there. The default moves to them once a released `llama-server` accepts every request Laya's app accepts. `noarch: generic`, with no code of its own; the `conda-model-laya` adapter does the work. `run`/`decide` and `serve` (`/v1/systemone` and `/v1/systemone/batch`, laya's own app); no `chat`. |
| `whispercpp-engine` | ggml → `whisper.cpp` | none | all | `whisper.cpp` is on both channels for **every** target subdir, including `win-64` — no Windows gap here. |
| `diffusers-engine` | diffusers → `conda-model-diffusers` → `diffusers` (+ `pytorch`, `transformers`, `accelerate`) | `h_cuda_*` requires `__cuda >=12` and CUDA pytorch; `h_cpu_*` is also available (MPS on Apple Silicon); each model declares a `__gpu_mem` floor | all (`noarch: generic`); models target `linux-64`, `win-64`, `osx-arm64` | A **standard** engine for `text-to-image` that needs an adapter: the stock `diffusers` library from the channel's own ecosystem, driven by `conda-model-diffusers`. The CUDA build has a higher build number, but solver preference is not a guarantee. `run` only: one prompt → one PNG. |

## Models

A model package is a pointer: `(format, engine, checksum-pinned weight reference)`. It pulls its
engine as a dependency; weights fetch and sha256-verify on first use. **VRAM** is the `__gpu_mem`
floor (a `run_constrained` entry, blank = fits anywhere), enforced only where `__gpu_mem` is
reported (the plugin's gate), vacuous otherwise, so it never falsely refuses under pixi/mamba.

Most text-gen models publish a **matrix**: two GGUF quants, an `mlx_4bit_*` build (osx-arm64 only),
and, for selected models on `linux-64`, a `gptq_int4_*` build using CUDA vLLM. Its defaults
runtime currently supports Python 3.11/3.12. NVIDIA execution remains unverified.
**Build numbers prefer `gguf_q4km_*` for these text models on every subdir.** Other MLX/GPTQ builds are selected with explicit `[build=...]` globs. Every variant is a real, checksum-pinned
pointer. Models with no upstream MLX/GPTQ conversion, and the format-locked embedding/ASR/vision
models below, stay single-format on purpose. That non-fungibility is the demo.

Defaults are build-number preferences among candidates available to the solve. The pinned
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

The explicit build requires CUDA 12 or newer and a compatible CUDA PyTorch; an incompatible solve
fails rather than falling back to the CPU engine. The CPU engine does not itself require CPU
PyTorch.

**Runnable text generation** — live on CPU/Metal via `llama.cpp`:

| Package | Family | Build variants | VRAM | Platforms | Demonstrates |
|---|---|---|---|---|---|
| `qwen2.5-0.5b` | Qwen | `gguf_q4km_*` (default), `gguf_q80_*`, `mlx_4bit_*`, `gptq_int4_*`, `safetensors_bf16_*` (linux-64) | — | all | The reference bare model: four formats + a format-scoped quant axis. Its AirLLM build (`Qwen/Qwen2.5-0.5B-Instruct`) is the one CI actually runs through layer streaming on CPU. |
| `gemma-2-2b` | Google | `gguf_q4km_*` (default), `gguf_q80_*`, `mlx_4bit_*` | 4 GB | all | A second vendor, runnable, with the standard gguf×2 + mlx matrix. |
| `phi-3.5-mini` | Microsoft | `gguf_q4km_*` (default), `gguf_q80_*`, `mlx_4bit_*` | 4 GB | all | A third vendor. |
| `mistral-7b` | Mistral | `gguf_q4km_*` (default), `gguf_q80_*`, `mlx_4bit_*` | 8 GB | all | A fourth vendor. |
| `llama-3.1-8b` | Meta | `gguf_q4km_*` (default), `gguf_q80_*`, `mlx_4bit_*`, `gptq_int4_*` | 8 GB gguf / 16 GB gptq | all | The mid-size centerpiece; also carries the vLLM/GPTQ refusal path. |
| `ling-mini-2.0` | inclusionAI | `gguf_iq2xs_*` | 8 GB | all | Engine-version-floor hero: its `bailingmoe2` arch needs `llama.cpp >=0.0.6872`. Single-quant (no MLX/GPTQ conversion of this new MoE upstream). |
| `qwen2.5-7b` | Qwen | `gguf_q4km_*` (default), `gguf_q80_*`, `mlx_4bit_*`, `gptq_int4_*` | 8 GB gguf / 16 GB gptq | all | **Format collapse + refusal.** GGUF preferred (llama.cpp, every OS). `[build=gptq_*]` selects vLLM and **refuses off a CUDA box** (`vllm-engine` → `__cuda >=12`). |
| `tinyllama-1.1b` | TinyLlama | `safetensors_bf16_*` (AirLLM) | 2 GB (per layer) | linux-64, osx-arm64 | **The runnable AirLLM example.** A small Llama checkpoint streamed layer-by-layer, so it fits on a laptop: ~2.2 GB of weights plus ~2.2 GB for the one-time layer split. `conda install tinyllama-1.1b` then `conda model run tinyllama-1.1b "…"`. |

**Memory-gradient / refusal set** — full fetch metadata, but the demo is the *solve*, not the download:

| Package | Family | Build variants | VRAM | Platforms | Demonstrates |
|---|---|---|---|---|---|
| `gemma-2-27b` | Google | `gguf_q4km_*` (default), `gguf_q80_*`, `mlx_4bit_*` | 32 GB | all | Refused on a typical laptop by the `__gpu_mem` floor (powers `report-writer`). |
| `llama-3.3-70b` | Meta | `gguf_q4km_*` (default), `gguf_q5ks_*`, `mlx_4bit_*`, `safetensors_bf16_*` (linux-64, osx-arm64) | 48 GB gguf/mlx / 4 GB safetensors | all | A higher floor — memory is the sole discriminator. High quant is single-file **Q5_K_S** (Q8_0 is sharded upstream). **The AirLLM thesis:** on a 4 GB GPU `[build=gguf_*]` is refused while `[build=safetensors_*]` installs (≈141 GB of pinned bf16 shards, streamed per layer). Its weights come from `unsloth/Llama-3.3-70B-Instruct`, an ungated third-party mirror of the Meta checkpoint (the same precedent as the `bartowski` GGUF), pinned by revision and per-file sha256. Never downloaded in CI. |

**Second engine, non-text modalities, and solve-only:**

| Package | Format / task | Engine | Build variants | VRAM | Platforms | Demonstrates |
|---|---|---|---|---|---|---|
| `whisper-base-en` | ggml / speech-to-text | whispercpp | `ggml_f16_*` | — | all | Non-text modality on identical machinery — input is an audio file. Token is `ggml` (never `ggml-whisper`: build strings can't contain `-`). |
| `qwen2-vl-2b` | GGUF / image-text-to-text | llamacpp | `gguf_q4km_*` | 4 GB | all | Vision on the *same* llama.cpp engine (its `llama-mtmd-cli` binary). |
| `bge-small-en` | GGUF / embedding | llamacpp | `gguf_q4km_*` | — | all | The retrieval half of RAG — a pinned embedding model as a dependency (powers `notes-qa`). |
| `phi-3-mini` | ONNX / text | onnx | `onnx_int4_*` | 4 GB | all | **Solve/gate-only** (empty `files[]`): it installs + resolves the ONNX engine everywhere and gates on hardware, but ships no run path (`onnxruntime-genai` is pip-only; see [AGENTS.md](https://github.com/modelconda/recipes/blob/main/AGENTS.md)). |

**Decision** — System One models that read a *state* and answer typed questions (`choice`,
`score`, `noul`) with calibrated probabilities in one forward pass; nothing is generated:

The GGUF decision builds are **main-channel only**: they need `llama-server`'s `/v1/systemone`,
which ships in `pkgs/main` `llama.cpp` 0.6.0, and conda-forge's newest `llama.cpp` predates it
(see AGENTS.md, "Ecosystem-only builds"). The forge `llamacpp-engine` descriptor omits both
decision run and serve paths until that runtime supports them; tracked in #59. On a GGUF decision
model, `decide` starts a temporary `llama-server` and `serve` runs one in the foreground. That
endpoint takes llama-server's request shape, which is narrower than Laya's app (see the README's
"GGUF on llama.cpp" section).

| Package | Format / task | Engine | Build variants | VRAM | Platforms | Demonstrates |
|---|---|---|---|---|---|---|
| `laya-en-421m` | laya or GGUF / decision | laya (interim); llamacpp | `laya_f16_*` (default, both channels); main only: `gguf_q80_*`, `gguf_bf16_*` (opt-in) | — | all | The English root checkpoint of `convaiinnovations/laya` (421M parameters). The default `laya_f16_*` build (~843 MB of safetensors) runs on the interim `laya-engine`. The GGUF builds (`ggml-org/Laya-GGUF`, Q8_0 ~449 MB and BF16 ~844 MB) matched it on a fixed probe set (`scripts/parity.py`) but are selected only with `[build=gguf_*]` or `--engine llamacpp`, until `llama-server` accepts Laya's request shape. `conda model decide laya-en-421m "I was charged twice" --choice department=billing,technical,shipping` prints a table of answers; `conda model serve` exposes `/v1/systemone`. |
| `julia-1` | GGUF / decision | llamacpp | `gguf_q80_*` (default), `gguf_bf16_*` | — | all (main only) | A small Laya-type decision model (ModernBERT; Q8_0 ~168 MB). |
| `kev-0.8b` | GGUF / decision | llamacpp | `gguf_q80_*` (default), `gguf_bf16_*` | — | all (main only) | A decoder-based (`qwen35`) decision model, Q8_0 ~812 MB. Give it task-specific instructions (`--ask`): it routes poorly on a bare question ID. |
| `kev-4b` | GGUF / decision | llamacpp | `gguf_q4km_*` (default), `gguf_q80_*` | 4 GB | all (main only) | The larger Kev, Q4_K_M ~3.0 GB. |
| `lev` | GGUF / decision | llamacpp | `gguf_q4km_*` (default), `gguf_q80_*` | 4 GB | all (main only) | A `qwen35` decision model that reads options from labels and answers `noul` on a 9-step rating scale, Q4_K_M ~3.0 GB. |

**Image generation** — `text-to-image` models that write one PNG per `run`:

| Package | Format / task | Engine | Build variants | VRAM | Platforms | Demonstrates |
|---|---|---|---|---|---|---|
| `z-image-turbo` | diffusers / text-to-image | diffusers | `diffusers_f32_*` | 16 GB (24 GB on macOS) | `linux-64`, `win-64`, `osx-arm64` | Tongyi-MAI Z-Image-Turbo (6B, Apache-2.0, 8-step distilled). The pointer pins the official diffusers pipeline (19 files, ~33 GB: an F32 transformer and VAE, a bf16 Qwen3-4B text encoder) with flat `<dir>__<file>` names and a `layout` map back to the pipeline tree, and carries its `generation` defaults (9 steps, no guidance, 1024×1024). The adapter loads it in bf16 with model CPU offload by default, which keeps the peak near the 12 GB transformer. If offload cannot be enabled, the run stops and reports the failure; pass `--no-offload` after `--` to keep the whole pipeline on the GPU, using more memory. Metal reports about ¾ of unified memory, so the macOS floor means a 32 GB Mac. `conda model run z-image-turbo "a red fox in snow" -o fox.png`. Never downloaded in CI; CI runs the same pipeline class on a 4.5 MB random-weight test fixture. |

## The format mutex is opt-in

`model-format` is an environment-wide weight-format mutex (one build per format:
`gguf`/`mlx`/`gptq`/`onnx`/`ggml`/`safetensors`/`laya`/`diffusers`; at most one installs per env). Models now `run_constrained` it —
they do **not** require it. A bare install allows different-format models whose runtime dependencies
are compatible, such as an MLX model and a GGUF model on the same Mac. The mutex applies
only when `model-format` is **explicitly present** in the solve: named on the command line, forced
(`model-format=*=gguf*`), or pulled by a **governed-bundle app** that `depends` on it (as
`doc-summarizer` does). Selecting a specific format is otherwise a per-model build glob
(`qwen2.5-0.5b[build=gguf_*]`), not an env-wide switch.

Whether Whisper and llama.cpp models can share an environment depends on the ecosystem's
`whisper.cpp` build. On the main channel, `whisper.cpp 1.9.5` build 0 links the same shared
`libllama` (`>=0.6.0,<0.6.1`) as `llama.cpp 0.6.0`, so the two runtimes install together without
overlapping files. Build 1 links `libllama >=0.9.0,<0.9.1` and is what a Whisper-only solve
selects; with a llama.cpp model in the same solve, the solver selects build 0. conda-forge's newest `whisper.cpp` (1.9.3) still vendors its own ggml and
constrains `llama.cpp <0.0.0a0`, and `llama.cpp 10751` constrains `whisper.cpp` the same way.
On the forge channel, Whisper and llama.cpp models therefore need separate environments, even
without the format mutex.

## Consumer apps

Ollama cannot structurally serve a distributable tool that **depends on** a model, so one
`conda install` brings the tool + its model(s) + a compatible engine in a single solve.

> ### ⭐ `notes-qa` — the multi-model RAG headline
>
> `notes-qa` demonstrates the thesis. One `conda install notes-qa` resolves a **whole
> RAG stack in a single solve**: an embedding model (`bge-small-en`), a chat model
> (`qwen2.5-0.5b`, pinned to its `gguf_q4km_*` build), one engine that serves both (`llama.cpp`),
> a vector store (`faiss-cpu`), and a PDF parser (`pypdf`), with every layer an ordinary conda edge.
> It ships a real `notes-qa` command that **works live**:
>
> ```console
> $ notes-qa index ./my-notes/ report.pdf     # embed text + PDFs into a FAISS index
> $ notes-qa ask "who is the lead engineer?"   # retrieve top-k, answer with the chat model
> ```
>
> The RAG orchestration lives in the *app*, not in `conda-model-core`, which stays "one thing
> per engine." Because `llama.cpp` on `pkgs/main` ships no embedding CLI, the app owns a
> **transient** `llama-server --embeddings` (boot → drain → kill within one invocation), so it
> stays on the right side of the project's no-daemon scope line. PDF text is extracted via `pypdf`;
> scanned/image-only PDFs need OCR and are out of scope. See
> [how-it-works.md](how-it-works.md) for the pointer/handoff mechanics this reuses.

| Package | Depends on | Platforms | Demonstrates |
|---|---|---|---|
| `notes-qa` | `bge-small-en` + `qwen2.5-0.5b[gguf_q4km_*]` + `llamacpp-engine` + `faiss-cpu` + `pypdf` | unix (`linux-64`, `linux-aarch64`, `osx-arm64`) | Multi-model RAG in one solve, live; PDF ingestion. Its dependency graph now resolves on `win-64` too (`faiss-cpu`/`pypdf` are there), but the launcher payload is POSIX-only in this POC. |
| `model-swap` | `llama-swap` 262 + `conda-model-core` + PyYAML; no model dependency | `linux-64`, `linux-aarch64`, `osx-arm64` (main only) | Independent consumer of the inventory, pointers and engine descriptors: generates a llama-swap hand-off for installed OpenAI-protocol models. See [serve many models](how-to/serve-many-models.md). Forge availability is tracked in [#79](https://github.com/modelconda/recipes/issues/79). |
| `doc-summarizer` | `qwen2.5-0.5b[gguf_q4km_*]` → `llamacpp-engine` (+ `model-format 1.0 gguf_*`) | all | The canonical minimal application, and the governed-bundle example that opts into the gguf mutex. |
| `report-writer` | `gemma-2-27b[gguf_*]` (floor 32 GB) + `llamacpp-engine` | all | Transitive VRAM refusal — install is refused for a 2nd-order dependency the user never named. |

## Infrastructure

| Package | Kind | Demonstrates |
|---|---|---|
| `conda-model-core` | `noarch: python` | The manager-neutral fetch mechanism (`ensure_weights`) and `cm` CLI. Every engine depends on it, so it is the single revert seam for the forward-compat story. |
| `conda-model` | `noarch: python` | Optional enhancement: adds the `__gpu_mem` VRAM gate and the `conda model run/search/serve/…` verbs. Not required — everything works on stock conda without it. |
| `model-format` | `noarch: generic` | The opt-in weight-format mutex metapackage (see above). |
| `conda-model-airllm` | `noarch: python` | The AirLLM adapter, installed only into environments with an AirLLM model (via `airllm-engine`). After reading the installed pointer, `conda-model-core` invokes the adapter module through the target environment's isolated Python. The adapter prepares the shared layer shards (lock, `.complete` marker, disk preflight, refcount token), draws the AirLLM status line, and generates in one process. Neither `conda-model-core` nor conda `base` carries AirLLM code. |
| `airllm` | `noarch: python` | AirLLM 4.0.0 built from the pinned PyPI sdist. Every dependency (`pytorch`, `transformers`, `accelerate`, …) resolves from the channel's own ecosystem; optional extras (`bitsandbytes`, `flash-attn`) are deliberately absent. |
| `conda-model-laya` | `noarch: python` | The Laya adapter, installed only into environments with a Laya model (via `laya-engine`). After reading the installed pointer, `conda-model-core` invokes the adapter module through the target environment's isolated Python, with requests on stdin and responses on stdout. It links the verified flat weights into a private temp checkpoint tree, runs Laya hard-offline, and pins every request to the installed checkpoint. |
| `laya` | `noarch: python` | Laya 0.3.23 built from the pinned PyPI sdist, with its core dependencies and the `serve` extra (`fastapi`, `uvicorn`), every one resolved from the channel's own ecosystem. |
| `conda-model-diffusers` | `noarch: python` | The diffusers adapter, installed only into environments with a text-to-image model (via `diffusers-engine`). `conda-model-core` invokes it through the target environment's isolated Python. It links the verified flat weights into a private temp pipeline tree, refuses any `model_index.json` component that is not a diffusers or transformers class (no repository code ever runs), loads the pipeline hard-offline with `local_files_only` and safetensors only, and writes the PNG atomically with the prompt, seed and settings in its metadata. `diffusers` itself comes straight from the ecosystem (`pkgs/main` 0.39, conda-forge 0.41), so there is no library recipe. |

---

For how a pointer is resolved and handed to an engine, see
[how-it-works.md](how-it-works.md). For the conceptual grouping (tiers and patterns) behind this
roster, see [tech-tree.md](tech-tree.md).
