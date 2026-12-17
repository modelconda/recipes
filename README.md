# ModelConda recipes

Every recipe for the ModelConda channels: inference engines, model pointer packages, the
`conda-model` client packages, and the applications in
[modelconda/examples](https://github.com/modelconda/examples).

One recipe tree builds two flavors with rattler-build. The conda-forge flavor resolves every
runtime from conda-forge and goes to the community `modelconda` channel. The defaults flavor
resolves from `pkgs/main`. See [AGENTS.md](AGENTS.md) for the channel policy and the build-number
rules.

## Build locally

Every recipe builds from a pinned source: a release archive with its SHA-256, a PyPI sdist, or
Hugging Face files. Build and test a channel with:

```bash
pixi run --locked --environment package test-channel        # defaults flavor, ./channel
pixi run --locked --environment package test-forge-channel  # conda-forge flavor, ./channel-forge
```

`pixi run --locked --environment dev check` runs the recipe tests without building anything.

## Documentation

- [Package catalog](docs/packages.md)
- [Author a package](docs/package-authoring.md)
- [Model admission strategy](docs/explanation/model-strategy.md)
