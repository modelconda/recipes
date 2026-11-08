"""CI uses standard tool setup, separate from runtime package channels."""

from pathlib import Path


def test_builder_workflows_use_isolated_pinned_tool():
    root = Path(__file__).resolve().parents[2]
    for name in ("tests.yml", "e2e.yml", "standalone-build.yml"):
        workflow = (root / ".github/workflows" / name).read_text()
        assert "install_rattler_build.py" not in workflow
        assert "global-environments:" in workflow
        assert (
            "--channel https://conda.anaconda.org/conda-forge rattler-build==0.76.1"
            in workflow
        )
    assert not (root / "scripts/install_rattler_build.py").exists()
    workflow = (root / ".github/workflows/e2e.yml").read_text()
    # conda-e2e, airllm-cpu, laya-cpu, decision-gguf and diffusers-cpu build with a conda-installed
    # consumer stack plus the isolated pixi builder; mlx-e2e uses the locked pixi environment.
    assert (
        workflow.count(
            "run-install: false\n          cache: false\n          locked: false"
        )
        == 5
    )
