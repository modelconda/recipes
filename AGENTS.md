# AGENTS.md

Guidance for AI agents working in this repo.

## Channel policy: `defaults`/`pkgs/main` only, or our own channel

When adding a dependency, it must come from **one of two places** — nothing else:

1. **The main channel (`defaults` / `pkgs/main`).** Every runtime/library dependency an
   engine or package resolves at the attendee's install time (e.g. `llama.cpp`, `onnxruntime`,
   `mlx-lm`, `vllm`, `whisper.cpp`, `python`) must be available on `defaults`/`pkgs/main`. Do
   **not** reach for `conda-forge` or any other third-party channel to satisfy a dependency.

2. **Our custom channel**, hand-assembled by `scripts/build_channel.py` into `./channel/`.
   Anything we author ourselves — engine packages, model packages, consumer apps, the runtime,
   the plugin — lives here. If a package isn't on `defaults`/`pkgs/main` and we still want it,
   the answer is to **add it to `build_channel.py`** so it's built into our channel, not to
   pull it from another channel.

**Why:** the demo installs from `defaults` (see `docs/why.md`, `spec/07_build_notes.md`), and
the thesis depends on the real runtimes being resolved from the main channel in the same solve
as the model. A `conda-forge`-only dependency would break "installs everywhere from the blessed
channel" and quietly widen the trust perimeter the project is arguing for.

**Before adding any new package, verify it's on `pkgs/main`:**

```bash
conda search -c defaults --override-channels <pkg> --platform <subdir>
```

If it's on `pkgs/main` for the subdirs we target — use it directly. If it's **not**, either
find a `pkgs/main` alternative or package it into our channel via `build_channel.py`. Do not
silently add a `-c conda-forge` edge.

**Cross-platform check:** searching from this osx-arm64 host gives false negatives for
linux-only packages. Always pass `--platform <subdir>` for each target subdir explicitly
rather than trusting a bare search.
