#!/usr/bin/env python3
"""Build and test recipe-v1 packages against one approved runtime ecosystem."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
CHANNELS = {
    "main": "https://repo.anaconda.com/pkgs/main",
    "forge": "https://conda.anaconda.org/conda-forge",
}
OUTPUT_DIRS = {"main": "channel", "forge": "channel-forge"}
MODEL_WEIGHTS_RECIPE = "qwen2.5-0.5b-weights"
# A change to any of these can change every package or test environment.
FULL_TEST_INPUTS = {
    ".github/workflows/tests.yml",
    "pixi.lock",
    "pyproject.toml",
    "scripts/build_recipes.py",
}


def rattler() -> str:
    executable = shutil.which(os.environ.get("RATTLER_BUILD", "rattler-build"))
    if not executable:
        raise RuntimeError(
            "Install rattler-build 0.76.1 or set RATTLER_BUILD to its path"
        )
    actual = subprocess.check_output([executable, "--version"], text=True).strip()
    if actual != "rattler-build 0.76.1":
        raise RuntimeError(f"Expected rattler-build 0.76.1, found {actual}")
    return executable


def render_recipes(ecosystem: str = "main", subdir: str | None = None) -> list[dict]:
    command = [
        rattler(),
        "build",
        "--no-config",
        "--experimental",
        "--render-only",
        "--recipe-dir",
        str(ROOT / "recipes"),
        "--variant",
        f"ecosystem={ecosystem}",
        "-c",
        CHANNELS[ecosystem],
    ]
    if subdir:
        command += ["--target-platform", subdir]
    with tempfile.TemporaryDirectory(prefix="model-render-") as temporary:
        result = subprocess.run(
            command + ["--output-dir", temporary],
            cwd=ROOT,
            check=True,
            stdout=subprocess.PIPE,
            text=True,
        )
    return json.loads(result.stdout)


def _run(command: list[str]) -> None:
    subprocess.run(command, cwd=ROOT, check=True)


def _run_test(command: list[str]) -> tuple[int, bytes]:
    result = subprocess.run(
        command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )
    return result.returncode, result.stdout


def changed_recipes(base: str) -> set[str] | None:
    """Recipe directories changed since `base`, or None when every package needs testing."""
    try:
        result = subprocess.run(
            ["git", "diff", "--name-only", base, "--"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    paths = [PurePosixPath(line) for line in result.stdout.splitlines() if line]
    if any(str(path) in FULL_TEST_INPUTS for path in paths):
        return None
    changed = {
        path.parts[1]
        for path in paths
        if len(path.parts) > 2 and path.parts[0] == "recipes"
    }
    # A recipe that reads files from another recipe directory changes with it.
    texts = {
        recipe.parent.name: recipe.read_text(encoding="utf-8")
        for recipe in (ROOT / "recipes").glob("*/recipe.yaml")
    }
    while True:
        readers = {
            name
            for name, text in texts.items()
            if name not in changed and any(f"../{dep}/" in text for dep in changed)
        }
        if not readers:
            return changed
        changed |= readers


def packages_to_test(records: dict[str, dict], changed: set[str] | None) -> set[str]:
    """Archives built from a changed recipe or depending on one, directly or not.

    Every package is named after its recipe directory."""
    if changed is None:
        return set(records)
    affected = set(changed)
    while True:
        more = {
            record["name"]
            for record in records.values()
            if record["name"] not in affected
            and {spec.split()[0] for spec in record.get("depends", [])} & affected
        }
        if not more:
            break
        affected |= more
    return {path for path, record in records.items() if record["name"] in affected}


def _test_packages(commands: dict[str, list[str]], jobs: int) -> None:
    """Run `rattler-build test` commands in parallel and print each output whole."""
    failed = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {
            pool.submit(_run_test, command): name for name, command in commands.items()
        }
        for future in as_completed(futures):
            code, output = future.result()
            stream = getattr(sys.stdout, "buffer", None)
            if stream is None:
                sys.stdout.write(output.decode("utf-8", "replace"))
            else:
                sys.stdout.flush()
                stream.write(output)
            sys.stdout.flush()
            if code:
                failed.append(futures[future])
    if failed:
        raise RuntimeError(f"rattler-build test failed for {', '.join(sorted(failed))}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ecosystem", choices=list(CHANNELS), default="main")
    parser.add_argument("--include-model-weights", action="store_true")
    parser.add_argument(
        "--test-cuda",
        action="store_true",
        help="Run GPU archive tests on a compatible host",
    )
    parser.add_argument(
        "--keep-build",
        action="store_true",
        help="Keep intermediate prefixes, avoiding macOS Finder cleanup races",
    )
    parser.add_argument(
        "--changed-since",
        metavar="REF",
        help="Test only packages whose recipe changed since REF, and their dependents",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="Number of package tests to run at once",
    )
    args = parser.parse_args(argv)
    ecosystem = args.ecosystem
    _run(
        [
            sys.executable,
            str(ROOT / "scripts/test_recipe_metadata.py"),
            "--ecosystem",
            ecosystem,
        ]
    )
    recipes = [
        path
        for path in sorted((ROOT / "recipes").glob("*/recipe.yaml"))
        if args.include_model_weights or path.parent.name != MODEL_WEIGHTS_RECIPE
    ]
    output = ROOT / OUTPUT_DIRS[ecosystem]
    # ponytail: clean archives and tests, retain only verified source downloads.
    if output.exists():
        for item in output.iterdir():
            if item.name == "src_cache" or (args.keep_build and item.name == "bld"):
                continue
            if item.is_dir():
                shutil.rmtree(item)
            else:
                item.unlink()
    output.mkdir(parents=True, exist_ok=True)
    _run(
        [
            rattler(),
            "build",
            "--no-config",
            "--experimental",
            *[argument for recipe in recipes for argument in ("--recipe", str(recipe))],
            "--output-dir",
            str(output),
            "--variant",
            f"ecosystem={ecosystem}",
            "--package-format",
            "conda",
            "--no-include-recipe",
            "--test",
            "skip",
            *(["--keep-build"] if args.keep_build else []),
            "-c",
            CHANNELS[ecosystem],
        ]
    )
    records = {}
    for repodata in sorted(output.glob("*/repodata.json")):
        for filename, record in sorted(
            json.loads(repodata.read_text()).get("packages.conda", {}).items()
        ):
            records[str(repodata.parent / filename)] = record
    changed = changed_recipes(args.changed_since) if args.changed_since else None
    selected = packages_to_test(records, changed)
    if changed is not None:
        unchanged = sorted(Path(path).name for path in records if path not in selected)
        print(
            f"Testing {len(selected)} of {len(records)} packages. "
            f"Unchanged since {args.changed_since}: {', '.join(unchanged) or 'none'}",
            flush=True,
        )
    executable = rattler() if selected else None
    commands = {}
    for path in sorted(selected):
        dependencies = {spec.split()[0] for spec in records[path].get("depends", [])}
        if not args.test_cuda and dependencies & {"__cuda", "vllm-engine"}:
            print(f"Skipping unverified GPU execution: {Path(path).name}", flush=True)
            continue
        commands[Path(path).name] = [
            executable,
            "test",
            "--package-file",
            path,
            "-c",
            output.as_uri(),
            "-c",
            CHANNELS[ecosystem],
        ]
    _test_packages(commands, args.jobs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
