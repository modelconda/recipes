# ModelConda recipes

Every recipe for the ModelConda channels: inference engines, model pointer packages, the
`conda-model` client packages, and the applications in
[modelconda/examples](https://github.com/modelconda/examples).

One recipe tree builds two flavors with rattler-build. The conda-forge flavor resolves every
runtime from conda-forge and goes to the community `modelconda` channel. The defaults flavor
resolves from `pkgs/main`. See [AGENTS.md](AGENTS.md) for the channel policy and the build-number
rules.

## Build locally

Seven recipes still build from source trees in other repositories. Check those out next to this
one, copy them in, then build and test a channel:

```bash
git clone https://github.com/modelconda/conda-model ../conda-model
git clone https://github.com/modelconda/conda-model-airllm ../conda-model-airllm
git clone https://github.com/modelconda/conda-model-diffusers ../conda-model-diffusers
git clone https://github.com/modelconda/examples ../examples
python scripts/sources.py
pixi run --locked --environment package test-channel        # defaults flavor, ./channel
pixi run --locked --environment package test-forge-channel  # conda-forge flavor, ./channel-forge
```

`pixi run --locked --environment dev check` runs the recipe tests without building anything.

Once those packages have GitHub releases, their recipes build from the release archives and
`scripts/sources.py` goes away.

## Documentation

- [Package catalog](docs/packages.md)
- [Author a package](docs/package-authoring.md)
- [Model admission strategy](docs/explanation/model-strategy.md)
