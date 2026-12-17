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

## Verify a package

CI attests every package before it uploads it to `modelconda/label/dev`: build provenance, and a
[CEP 27](https://github.com/conda/ceps/blob/main/cep-0027.md) publication statement for
`https://conda.anaconda.org/modelconda/label/dev`, the channel CI uploads to. Promotion to `main`
is a separate manual copy and adds no attestation. A file on anaconda.org is never replaced. Download a
package and check both with the [GitHub CLI](https://cli.github.com/):

```bash
gh attestation verify PACKAGE.conda --repo modelconda/recipes \
  --signer-workflow modelconda/recipes/.github/workflows/tests.yml \
  --predicate-type https://slsa.dev/provenance/v1
gh attestation verify PACKAGE.conda --repo modelconda/recipes \
  --signer-workflow modelconda/recipes/.github/workflows/tests.yml \
  --predicate-type https://schemas.conda.org/attestations-publish-1.schema.json
```

Packages from the first uploads, before CI attested them, have no attestations.

## Documentation

- [Package catalog](docs/packages.md)
- [Author a package](docs/package-authoring.md)
- [Model admission strategy](docs/explanation/model-strategy.md)
