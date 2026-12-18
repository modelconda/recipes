# AGENTS.md

Guidance for AI agents working in this repository.

## Before proposing a model, read the admission strategy

[docs/explanation/model-strategy.md](docs/explanation/model-strategy.md) decides whether a model can
join and which tier of change it needs. It also records settled decisions: format and quant tokens,
upstream variants, `layout`, hardware floors and licenses. Don't relitigate a recorded decision
without new evidence; if you change one, update that page in the same commit.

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
   ourselves — engine packages, model packages, consumer apps, `conda-model-core`, the plugin — lives
   here. If a package isn't on the ecosystem's channel and we still want it, the answer is to
   **add a checked-in recipe**, not to pull it from another channel.

Use the same recipe tree for both channels. When the ecosystems publish incompatible
runtime versions or build strings, select the appropriate pin with the `ecosystem` variant
and test both renders. Update both pins when changing the runtime and bump the build number
once. For a runtime available on only one ecosystem, see "Ecosystem-only builds" below.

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

## Ecosystem-only builds: allowed only when the other ecosystem has no runtime for them

A build may exist on one channel and not the other only when the other ecosystem has **no
published runtime that supports it**. All of these must hold:

- **Verify it from the binaries, not version numbers.** The two ecosystems use incompatible
  version schemes (`pkgs/main` `llama.cpp 0.6.0` vs conda-forge `11351`), so a version comparison
  proves nothing. Download the newest build from the other ecosystem and look for the feature in
  its libraries. For example, decision support means `strings` finds `/v1/systemone` in
  `libllama-server-impl` and `decision.type` in `libllama-common`.
- **Skip it in the model recipe with the `ecosystem` variant.** Use
  `skip: format == "gguf" and ecosystem == "forge"` for an extra build of an existing package, or
  `skip: ecosystem == "forge"` for a package with no other build. List `ecosystem: [main]` in that
  recipe's `variants.yaml`, as the ecosystem-branched engine recipes do. Put the `ecosystem` test
  last in an `and`, so builds that don't depend on it don't use the variant, and their rendered
  hash stays the same on both channels.
- **Leave the other ecosystem's engine pin alone.** Don't drop it, and don't point it at a
  third channel.
- **Track the gap in a GitHub issue** that names the upstream blocker and lists what to undo once
  it clears: the skips, any default-build divergence, and the parity run on the other ecosystem.
- **Assert it in `scripts/test_recipes.py`** for both ecosystems: present on one, absent on the
  other.

**Current case:** none. The GGUF decision builds (`laya-en-421m`, `julia-1`, `kev-0.8b`,
`kev-4b`, `lev`) were main-only until conda-forge published `llama.cpp 13209` with
`/v1/systemone`. They now build on both channels.

**Why:** the alternative is to hold back a working model from every user because one ecosystem
lags behind, or to fetch the newer runtime from a third channel. The first wastes a release that
users can already install from a blessed channel. The second breaks the channel policy above. An
ecosystem-only build keeps both channels honest. Each channel installs only what its own ecosystem
can run, and the gap is visible, tested, and tracked until it closes.

## Build numbers are a manual contract — bump on every recipe change

rattler-build does **not** auto-increment build numbers. The build number (and the build string,
which embeds it) is the only identity that distinguishes a rebuilt artifact, so it is a manual,
checked-in contract. **Any commit that changes a recipe's rendered output must bump that
recipe's build number**, and propagate the bump to every recipe that pins the changed build.

- **Model recipes** (variant-matrix recipes under `recipes/`): bump the `context.rebuild` value
  counter. The build number is `rebuild + format_tier(+1000) + quant_tier(+100)`, and the build
  string embeds it, so a bump shifts every variant (e.g. `gguf_q4km_<hash>_1111` → `_1112`).
- **Engine / core / app recipes** (`llamacpp-engine`, `conda-model-core`, `mlx-engine`,
  `vllm-engine`, `conda-model`, `conda-model-airllm`, `airllm-engine`,
  `conda-model-diffusers`, `diffusers-engine`, `doc-summarizer`, …): bump
  `build.number` **and** the `build.string` token that encodes it (`h4` → `h5`, `py_4` → `py_5`).
  Engines with a CUDA and a CPU build (`onnx-engine`, `diffusers-engine`) bump both and keep the
  CUDA build one higher (`h_cuda_1`/`h_cpu_0` → `h_cuda_2`/`h_cpu_1`).
- **A new version starts at build 0.** Reset `build.number` (or `context.rebuild`) to 0 whenever
  `package.version` changes, and keep counting from there until the next version. The first public
  builds on the `modelconda` channel all started at 0 on December 17, 2026.
- **Core is a range, not a build.** Every recipe depends on `conda-model-core >=0.2,<0.3`, so a
  core rebuild or patch release changes no other recipe. Bump the range only for a new minor
  series, and bump every recipe that carries it in the same commit.
- **Propagate:** when you bump an engine or adapter, update every recipe that pins its exact
  build (`llamacpp-engine 0.3.0 h5`) and bump those recipes too. Wildcard pins
  (`qwen2.5-0.5b 1.0.0 gguf_q4km_*`) need no change. The AirLLM chain is `conda-model-airllm` →
  `airllm-engine` (pins `conda-model-airllm 0.1.0 py_N`) → the AirLLM model builds (pin
  `airllm-engine 0.1.0 hN`). The diffusers chain is `conda-model-diffusers` → `diffusers-engine` (pins
  `conda-model-diffusers 0.1.0 py_N`) → `z-image-turbo` (pins `diffusers-engine ==0.1.0` by
  version only, so the solver can pick the CUDA or CPU build. Bump `rebuild` when the engine
  changes anyway).
- **Update hardcoded expectations:** `scripts/test_recipes.py` and the tests in `tests/recipes/`
  assert concrete build numbers and strings. Update them to the new rendered values in the same
  commit. The standalone manifests in `modelconda/examples` pin exact `doc-summarizer` and
  `qwen2.5-0.5b-weights` builds, so update them there too.

**Why:** a rebuild without a bump reuses the same `name-version-build` filename, colliding with
the artifact already in `./channel/` (or leaving stale cached repodata). Bumping is what lets the
solver prefer the fixed build over the old one and keeps the channel self-consistent. Canonical
examples: `115bd0a` ("Propagate the updated runtime through the model roster") and `dddbc02`
("Update llama.cpp pin and single-turn invocation").

## No bracket fields in run requirements

Write `run` and `run_constraints` as `name version build`, never with bracket fields such as
`[build_number=">=2"]`. libmamba and micromamba hand package dependencies to libsolv's conda
parser, which keeps the bracket text as part of the version and never checks the field. To exclude
broken builds, match their build strings instead, as `llamacpp-engine` does with
`llama.cpp >=13209,<13210 *_3`. `tests/recipes/test_recipe_v1.py` rejects bracket fields in every
recipe.

**Why:** rattler and classic enforce bracket fields, so a guard written with them passes our CI and
silently stops protecting anyone whose solver is libmamba. In a solve that also has to change an
installed package, conda-libmamba-solver 26.10.1 crashes with `ValueError: Could not parse spec`.

## Solver build preferences are not guarantees

Build numbers express preferences, not mandatory selections. Classic minimizes tracked features
before build numbers, and dependency choices can also affect its result. In the `pkgs/main`
linux-64 CUDA probe, classic selected the CPU engine build even with CUDA 12.9 and Python
3.12. The specific reason for that selection has not been established; do not attribute it to
tracked features or a particular dependency without evidence.

CI runs `scripts/test_recipes.py` with rattler, conda's default solver since 26.10, on every job.
The `main`-channel job also runs it with libmamba on Python 3.14, because conda before 26.10 and
anyone with `solver: libmamba` still use libmamba. The classic differences described here still
apply, and `--solver classic` reruns the checks by hand.

rattler checks the whole resulting environment, including packages that are already installed.
libmamba leaves problems in installed packages alone. A check that installs into an existing prefix
must keep that prefix consistent for every solver, as the installed-environment checks do by
reporting no `__gpu_mem` from the prefix's conda.

For diffusers, `scripts/test_recipes.py` accepts either engine build for a classic CUDA solve,
requires the CUDA engine for the rattler and libmamba CUDA probes, and checks that a selected CUDA
engine pulls CUDA PyTorch. When CUDA is required, explicitly request `diffusers-engine[build=h_cuda_*]` alongside
the model and verify the resolved builds; a higher build number alone is not a guarantee. Keep
[the model strategy](docs/explanation/model-strategy.md#build-selection) and user documentation in
sync with these limitations.

## CI tests only what changed

On pull requests and pushes to `main`, `build_recipes.py --changed-since` builds every package but
runs `rattler-build test` only for packages whose recipe directory changed since the base commit,
and for the packages that depend on them. A change to `pixi.lock`, `pyproject.toml`,
`scripts/build_recipes.py` or `.github/workflows/tests.yml` tests every package, and so does a
manual run. The mapping relies on two things the recipes already do: every package is named after
its recipe directory, and every build string comes from the recipe and its pointer files, so a
published filename changes only when its recipe changes. Keep both true.

**Why:** the package tests are most of CI's time, about 15 of the 27 minutes in the Windows job, and
an unchanged recipe was already tested by the pull request that last changed it. The daily
`published.yml` run keeps checking what users install.

## Interim engines: ship early models now, swap to a standard engine later

New model classes often run only on their authors' reference code before a standard runtime
(`llama.cpp`, vLLM, MLX) supports them. To ship one early, wrap the reference runtime in an
**interim engine**. When a standard runtime gains support, add builds of the **same model package**
on the standard engine and deprecate the interim one. The full lifecycle is in
[docs/package-authoring.md](docs/package-authoring.md#interim-and-standard-engines).

- **Gate.** Add an interim engine only when all of these hold. Otherwise wait for a standard runtime.
  - The weights are open, under a license that allows us to publish a pointer to them.
  - The reference runtime builds from pinned source: a PyPI sdist or a tagged release. Check the
    name on PyPI; it may belong to an unrelated project (as `kev` and `lev` do).
  - Every runtime dependency resolves from **both** ecosystems for each subdir the engine targets
    (see the channel policy above).
  - The model fills a real gap: a new capability, or a hardware class the roster doesn't serve.
- **Name engines after the runtime they wrap, never after a task.** The retired Laya engine was
  `laya-engine`, not `decision-engine`. The task is a pointer field plus a CLI/serve contract we own, and it must not
  change when the engine does. Mark an interim engine as *interim* in its `about.summary` and in
  [docs/packages.md](docs/packages.md), and name the standard engine it is expected to move to.
- **Keep the code out of `conda-model-core`.** Follow the AirLLM layout: the library recipe → a
  `conda-model-<runtime>` adapter → a `<runtime>-engine` dependency bundle. The public surface is
  `conda model run`/`decide`/`serve MODEL` and `cm`. `conda-model-core` reads the installed pointer and
  uses the target environment's Python in isolated mode to run the adapter module. Adding or
  retiring an interim engine should not grow `conda-model-core`. A standard runtime that is a
  Python library with no CLI uses the same adapter layout without the library recipe:
  `diffusers-engine` pulls `diffusers` and `pytorch` straight from the ecosystem and runs them
  through `conda-model-diffusers`. It is a standard engine, not an interim one.
- **Swap via builds, not renames or versions.** Moving to a standard engine adds new format builds to
  the existing model recipe and bumps `rebuild`. Change the model version only when the upstream
  weights change.
- **Trigger on a release in the ecosystem, not on a merged PR.** Start the swap only when the support
  is in a tagged release published on `defaults`/`pkgs/main` or `conda-forge`. Never build the
  standard runtime from a PR branch, and never pull it from a third channel.
- **Gate the default on parity.** Standard-engine builds stay explicit-only (no +1000 format tier)
  until both builds return the same answers on a fixed probe set, within a stated tolerance.
  Parity also covers the request surface: the default moves only when the standard engine's
  `serve` endpoint, as released, accepts every request the interim engine's endpoint accepts. A
  runtime shim that rewrites requests does not count. The maintainers can accept a narrower
  surface explicitly: `laya-en-421m` moved to llama.cpp, which passed answer parity but rejects
  some requests Laya's app accepted (#66).
- **Retire, don't delete.** A deprecated interim engine and its model builds stay in the channel for
  anyone who pinned them. Add no new models to it. Remove it only in a deliberate, announced cleanup.
  An interim engine that was never published, like Laya's, can be removed outright.
- **An interim runtime never weakens a safety rule.** For example, a model repo that ships Python
  (`trust_remote_code`, helper scripts) still may not put `.py` files in a pointer. Port the logic
  into our own checked-in adapter instead.

**Why:** shipping early is only worth it if the swap is cheap and invisible. The pointer already
declares its engine per build, so the solver treats the move as an ordinary build preference: old
environments keep working, and the user-facing contract stays fixed. Task-named engines, renamed
packages, or swaps triggered by unreleased upstream code would each break one of those guarantees.
