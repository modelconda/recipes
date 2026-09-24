# AGENTS.md

Guidance for AI agents working in this repo.

## Channel policy: `defaults`/`pkgs/main` only, or our own channel

When adding a dependency, it must come from **one of two places** — nothing else:

1. **The main channel (`defaults` / `pkgs/main`).** Every runtime/library dependency an
   engine or package resolves at the attendee's install time (e.g. `llama.cpp`, `onnxruntime`,
   `mlx-lm`, `vllm`, `whisper.cpp`, `python`) must be available on `defaults`/`pkgs/main`. Do
   **not** reach for `conda-forge` or any other third-party channel to satisfy a dependency.

2. **Our custom channel**, built from the checked-in recipes under `recipes/` into `./channel/`.
   Anything we author ourselves — engine packages, model packages, consumer apps, the runtime,
   the plugin — lives here. If a package isn't on `defaults`/`pkgs/main` and we still want it,
   the answer is to **add a checked-in recipe** so it is built into our channel, not to pull it
   from another channel.

**Why:** the demo installs from `defaults` (see `docs/why.md`, `spec/07_build_notes.md`), and
the thesis depends on the real runtimes being resolved from the main channel in the same solve
as the model. A `conda-forge`-only dependency would break "installs everywhere from the blessed
channel" and quietly widen the trust perimeter the project is arguing for.

**Before adding any new package, verify it's on `pkgs/main`:**

```bash
conda search -c defaults --override-channels <pkg> --platform <subdir>
```

If it's on `pkgs/main` for the subdirs we target — use it directly. If it's **not**, either
find a `pkgs/main` alternative or package it into our channel through `recipes/`. Do not
silently add a `-c conda-forge` edge.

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
  `vllm-engine`, `conda-model-plugin`, `doc-summarizer`, …): bump `build.number` **and** the
  `build.string` token that encodes it (`h4` → `h5`, `py_4` → `py_5`).
- **Propagate:** when you bump a package, update every recipe that pins that package's exact
  build (`conda-model-runtime 0.1.0 py_5`, `llamacpp-engine 0.3.0 h5`) and bump those recipes
  too. Wildcard pins (`qwen2.5-0.5b 1.0.0 gguf_q4km_*`) need no change.
- **Update hardcoded expectations:** `scripts/test_recipes.py` and `README.md` assert concrete
  build numbers/strings; update them to the new rendered values in the same commit.

**Why:** a rebuild without a bump reuses the same `name-version-build` filename, colliding with
the artifact already in `./channel/` (or leaving stale cached repodata). Bumping is what lets the
solver prefer the fixed build over the old one and keeps the channel self-consistent. Canonical
examples: `115bd0a` ("Propagate the updated runtime through the model roster") and `dddbc02`
("Update llama.cpp pin and single-turn invocation").
