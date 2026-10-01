# AGENTS.md

Guidance for AI agents working in this repo.

## Channel policy: one blessed ecosystem per channel, nothing else

The same recipe tree builds **two channels**, one per ecosystem:

- **`./channel`** (`--ecosystem main`) — resolves every runtime/library dependency from
  `defaults` / `pkgs/main`.
- **`./channel-forge`** (`--ecosystem forge`) — resolves them from `conda-forge`.

When adding a dependency, it must come from **the channel's own ecosystem, or our own channel** —
nothing else:

1. **The ecosystem's runtime channel.** Every runtime/library dependency an engine or package
   resolves at install time (e.g. `llama.cpp`, `onnxruntime`, `mlx-lm`, `vllm`, `whisper.cpp`,
   `python`) must be available on the channel the recipe is built against: `defaults`/`pkgs/main`
   for the `main` channel, `conda-forge` for the `forge` channel. Do **not** reach for a
   third-party channel to satisfy a dependency.

2. **Our custom channel**, built from the checked-in recipes under `recipes/`. Anything we author
   ourselves — engine packages, model packages, consumer apps, the runtime, the plugin — lives
   here. If a package isn't on the ecosystem's channel and we still want it, the answer is to
   **add a checked-in recipe**, not to pull it from another channel.

**The two channels are one recipe tree.** Only the engine recipes whose runtime pins live in a
channel-specific version namespace (`llamacpp-engine`'s `llama.cpp` pin, `onnx-engine`'s
`onnxruntime` CUDA build-string suffix) render differently per ecosystem, selected by the
`ecosystem` variant in their `conda_build_config.yaml`. Every other package is byte-identical
across the two channels. When you change a runtime pin, change it for **both** ecosystems (both
selector branches), and bump the build number once.

**Why:** each channel installs from one blessed ecosystem (`-c ./channel -c defaults` or
`-c ./channel-forge -c conda-forge`), and the thesis depends on the real runtimes being resolved
from that ecosystem in the same solve as the model. A dependency from a *third* channel would
break "installs everywhere from the blessed channel" and quietly widen the trust perimeter the
project is arguing for.

**Before adding any new package, verify it's on the ecosystem's channel:**

```bash
conda search -c defaults --override-channels <pkg> --platform <subdir>      # main
conda search -c conda-forge --override-channels <pkg> --platform <subdir>   # forge
```

If it's on the channel for the subdirs we target — use it directly. If it's **not**, either find
an alternative on that channel or package it into our channel through `recipes/`. Do not silently
add a third-channel edge.

**Cross-platform check:** searching from this osx-arm64 host gives false negatives for
linux-only packages. Always pass `--platform <subdir>` for each target subdir explicitly
rather than trusting a bare search.

## Build numbers are a manual contract — bump on every recipe change

conda-build does **not** auto-increment build numbers. The build number (and the build string,
which embeds it) is the only identity that distinguishes a rebuilt artifact, so it is a manual,
checked-in contract. **Any commit that changes a recipe's rendered output must bump that
recipe's build number**, and propagate the bump to every recipe that pins the changed build.

- **Model recipes** (variant-matrix recipes under `recipes/`): bump the `{% set rebuild = N %}`
  counter. The build number is `rebuild + format_tier(+1000) + quant_tier(+100)`, and the build
  string embeds it, so a bump shifts every variant (e.g. `gguf_q4km_<hash>_1111` → `_1112`).
- **Engine / runtime / app recipes** (`llamacpp-engine`, `conda-model-runtime`, `mlx-engine`,
  `vllm-engine`, `conda-model-plugin`, `conda-model-airllm`, `airllm-engine`, `doc-summarizer`,
  …): bump `build.number` **and** the `build.string` token that encodes it (`h4` → `h5`,
  `py_4` → `py_5`).
- **Propagate:** when you bump a package, update every recipe that pins that package's exact
  build (`conda-model-runtime 0.1.0 py_5`, `llamacpp-engine 0.3.0 h5`) and bump those recipes
  too. Wildcard pins (`qwen2.5-0.5b 1.0.0 gguf_q4km_*`) need no change. The AirLLM chain is
  runtime → `conda-model-airllm` (pins `conda-model-runtime 0.1.0 py_N`) → `airllm-engine` (pins
  `conda-model-airllm 0.1.0 py_N`) → the AirLLM model builds (pin `airllm-engine 0.1.0 hN`).
- **Update hardcoded expectations:** `scripts/test_recipes.py` and `README.md` assert concrete
  build numbers/strings; update them to the new rendered values in the same commit.

**Why:** a rebuild without a bump reuses the same `name-version-build` filename, colliding with
the artifact already in `./channel/` (or leaving stale cached repodata). Bumping is what lets the
solver prefer the fixed build over the old one and keeps the channel self-consistent. Canonical
examples: `115bd0a` ("Propagate the updated runtime through the model roster") and `dddbc02`
("Update llama.cpp pin and single-turn invocation").
