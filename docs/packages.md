# Package catalog

The supported package set is described in [package-authoring.md](package-authoring.md): runtime,
plugin, llama.cpp engine, Qwen 0.5B Q4 pointer, and `doc-summarizer`. Those remain the default
artifacts for package tests and future releases.

The optional `qwen2.5-0.5b-weights` recipe packages the canonical GGUF only for the fully
offline standalone POC. Normal channel builds and the catalog below remain pointer-based.

The larger catalog below records the original teaching channel built by `scripts/build_channel.py`.
It remains useful research material, but those hand-assembled artifacts are not a supported packaging
or release path. Each table carries a **Demonstrates** column naming the idea that package explored.

The packages fall into four layers:

- [**Engines**](#engines) — pure-metadata packages that pull a real inference runtime.
- [**Models**](#models) — a checksum-pinned weight *reference* + the engine it needs.
- [**Consumer apps**](#consumer-apps) — tools that ship a model in their own dependency graph.
- [**Infrastructure**](#infrastructure) — the fetch mechanism and the optional plugin.

Normal model packages do not bundle weights or vendored binaries. A model package is a small JSON
pointer. The optional offline POC weights package is the one explicit exception. Other large
components such as `llama.cpp`, `faiss-cpu`, `onnxruntime`, `vllm`, and `pypdf` remain ordinary
`depends` edges resolved from `pkgs/main` at install time (see [AGENTS.md](../AGENTS.md)).

---

## Engines

An engine ships no code of its own — it `depends` on the real runtime (from `pkgs/main`) plus
`conda-model-runtime`. Each model declares its engine explicitly. The solver validates that choice
and may select only a platform or accelerator build within the declared engine.

| Package | Format → runtime | Hardware gate | Platforms | Demonstrates |
|---|---|---|---|---|
| `llamacpp-engine` | GGUF → `llama.cpp` | none (CPU/Metal/CUDA) | all | The baseline: one engine, every OS, no gate. |
| `onnx-engine` | ONNX → `onnxruntime` | `__cuda` picks cuda vs cpu build | all | A hardware *axis* on the engine — capable boxes auto-select the accelerated build. |
| `mlx-engine` | MLX → `mlx-lm` | Apple Silicon only | `osx-arm64` | Honest platform gate — the package doesn't exist off Apple Silicon. |
| `vllm-engine` | safetensors/GPTQ → `vllm` | `__cuda >=12`, `__gpu_mem >=16` | `linux-64` (CUDA) | GPU-only solve and refusal path. NVIDIA execution is not currently verified. |
| `whispercpp-engine` | ggml → `whisper.cpp` | none | all except `win-64` | Same honest gate as MLX — no upstream Windows build. |

## Models

A model package is a pointer: `(format, engine, checksum-pinned weight reference)`. It pulls its
engine as a dependency; the weights fetch and sha256-verify on first use. `VRAM` is the `__gpu_mem`
floor (blank = fits anywhere).

**Runnable text generation** — live on CPU/Metal via `llama.cpp`:

| Package | Family | VRAM | Platforms | Demonstrates |
|---|---|---|---|---|
| `qwen2.5-0.5b` | Qwen | — | all | Bare-named thin pointer with format/quant build variants. Publishes `gguf_q4km_*` and `gguf_q80_*` on all platforms plus `mlx_4bit_*` on osx-arm64. Q4_K_M is the GGUF default. Apple Silicon prefers MLX 4bit. Select with e.g. `qwen2.5-0.5b[build=gguf_q80_*]`. |
| `gemma-2-2b-gguf` | Google | 4 GB | all | A second vendor, runnable. |
| `phi-3.5-mini-gguf` | Microsoft | 4 GB | all | A third vendor, runnable. |
| `mistral-7b-gguf` | Mistral | 8 GB | all | A fourth vendor. |
| `qwen2.5-7b-gguf` | Qwen | 8 GB | all | A normal 7B; on a CUDA box the same install pulls llama.cpp's cuda build. |
| `llama-3.1-8b-gguf` | Meta | 8 GB | all | The "runs on your laptop" mid-size centerpiece. |

**Memory-gradient / refusal set** — full fetch metadata, but the demo is the *solve*, not the download:

| Package | Family | VRAM | Platforms | Demonstrates |
|---|---|---|---|---|
| `gemma-2-27b-gguf` | Google | 32 GB | all | Refused on a typical laptop by the `__gpu_mem` floor. |
| `llama-3.3-70b-gguf` | Meta | 48 GB | all | A higher floor — memory is the sole discriminator here. |

**Second engine, non-text modalities, and the hero incompatibility:**

| Package | Format / task | Engine | VRAM | Platforms | Demonstrates |
|---|---|---|---|---|---|
| `qwen2.5-0.5b-mlx` | MLX / text | mlx | 4 GB | `osx-arm64` | A second engine, live, with its own quant axis (4bit / 8bit). |
| `whisper-base-en-ggml` | ggml / speech-to-text | whispercpp | — | all except `win-64` | Non-text modality on identical machinery — input is an audio file. |
| `qwen2-vl-2b-gguf` | GGUF / image-text-to-text | llamacpp | 4 GB | all | Vision on the *same* llama.cpp engine (its `llama-mtmd-cli` binary). |
| `bge-small-en-gguf` | GGUF / embedding | llamacpp | — | all | The retrieval half of RAG — a pinned embedding model as a dependency (powers `notes-qa`). |
| `phi-3-mini-onnx` | ONNX / text | onnx | 4 GB | all | Solve/gate-only — proves the second cross-platform engine resolves everywhere. |
| `qwen2.5-7b-gptq` | GPTQ / text | vllm | 16 GB | `linux-64` (CUDA) | The stable *architectural* block: ggml can't load GPTQ, so llama.cpp is hard-excluded. The vLLM handoff is implemented but not verified on NVIDIA hardware. |

## Consumer apps

The case Ollama structurally can't serve: a distributable tool that **depends on** a model, so one
`conda install` brings the tool + its model(s) + a compatible engine in a single solve.

> ### ⭐ `notes-qa` — the multi-model RAG headline
>
> `notes-qa` is the strongest form of the thesis. One `conda install notes-qa` resolves a **whole
> RAG stack in a single solve**: an embedding model (`bge-small-en-gguf`), a chat model
> (`qwen2.5-0.5b`), one engine that serves both (`llama.cpp`), a vector store (`faiss-cpu`),
> and a PDF parser (`pypdf`) — every layer an ordinary conda edge. It ships a real `notes-qa`
> command that **works live**:
>
> ```console
> $ notes-qa index ./my-notes/ report.pdf     # embed text + PDFs into a FAISS index
> $ notes-qa ask "who is the lead engineer?"   # retrieve top-k, answer with the chat model
> ```
>
> The RAG orchestration lives in the *app*, never in the shared runtime — which stays "one thing
> per engine." Because `llama.cpp` on `pkgs/main` ships no embedding CLI, the app owns a
> **transient** `llama-server --embeddings` (boot → drain → kill within one invocation), so it
> stays on the right side of the project's no-daemon scope line. PDF text is extracted via `pypdf`;
> scanned/image-only PDFs need OCR and are out of scope. See
> [how-it-works.md](how-it-works.md) for the pointer/handoff mechanics this reuses.

| Package | Depends on | Platforms | Demonstrates |
|---|---|---|---|
| `notes-qa` | `bge-small-en-gguf` + `qwen2.5-0.5b` + `llamacpp-engine` + `faiss-cpu` + `pypdf` | `linux-64`, `linux-aarch64`, `osx-arm64` | Multi-model RAG in one solve, live; PDF ingestion; honest `win-64`/`osx-64` refusal (no faiss-cpu there). |
| `doc-summarizer` | `qwen2.5-0.5b` → `llamacpp-engine` | all | The canonical minimal application: install it, then run `doc-summarizer "text"`. |
| `report-writer` | `gemma-2-27b-gguf` (floor 32 GB) + `llamacpp-engine` | all | Transitive VRAM refusal — install is refused for a 2nd-order dependency the user never named. |

## Infrastructure

| Package | Kind | Demonstrates |
|---|---|---|
| `conda-model-runtime` | `noarch: python` | The manager-neutral fetch mechanism (`ensure_weights`) and `cm` CLI. Every engine depends on it, so it is the single revert seam for the forward-compat story. |
| `conda-model-plugin` | `noarch: python` | Optional enhancement: adds the `__gpu_mem` VRAM gate and the `conda model run/search/serve/…` verbs. Not required — everything works on stock conda without it. |

---

For how a pointer is resolved and handed to an engine, see
[how-it-works.md](how-it-works.md). For the conceptual grouping (tiers and patterns) behind this
roster, see [tech-tree.md](tech-tree.md).
