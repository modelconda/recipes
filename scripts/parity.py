#!/usr/bin/env python3
"""Parity check: do two builds of one decision model give the same answers?

Installs each build into its own environment from a local channel (or reuses ``--env-a`` /
``--env-b``), runs ``cm decide --json`` for every probe in ``--probes``, and compares the answers::

    choice  same top option, and |p_A(top) - p_B(top)| <= 0.05
    noul    |noul_A - noul_B| <= 0.05
    score   same most likely level, and |score_A - score_B| <= 0.25

It prints one row per question and exits 1 if any question is out of tolerance. This gates
making a standard-engine build the default for a model that also has an interim build (see
AGENTS.md, "Interim engines"); it is a CI script, not a user command.

Example::

    python scripts/parity.py laya-en-421m 'gguf_bf16_*' 'gguf_q80_*' \\
        --probes recipes/laya-en-421m/probes.json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHANNELS = {
    "main": "https://repo.anaconda.com/pkgs/main",
    "forge": "https://conda.anaconda.org/conda-forge",
}
OUTPUT_DIRS = {"main": "channel", "forge": "channel-forge"}
CHOICE_TOLERANCE = 0.05
NOUL_TOLERANCE = 0.05
SCORE_TOLERANCE = 0.25


class ParityError(Exception):
    """Base of every expected parity failure; the message is meant for the person running it."""


class ParityInstallError(ParityError):
    """A build could not be installed, or the installed build is not the one requested."""


class ParityRunError(ParityError):
    """``cm decide`` failed or printed something that is not a decision response."""


class ParityProbeError(ParityError):
    """The probe file is missing or malformed."""


class ParityMismatchError(ParityError):
    """At least one question is out of tolerance."""


@dataclass(frozen=True)
class Comparison:
    probe: str
    question: str
    qtype: str
    answer_a: str
    answer_b: str
    ok: bool
    reason: str = ""


# --- comparison (pure; unit-tested in tests/recipes/test_parity.py) ------------------------------------


def _top(probabilities: dict[str, float]) -> str:
    return max(probabilities, key=lambda key: probabilities[key])


def compare_answer(
    probe: str, question: str, qtype: str, a: dict, b: dict
) -> Comparison:
    """Compare one question's answers from build A and build B against the tolerances."""
    if qtype == "choice":
        top_a, top_b = a["choice"], b["choice"]
        p_a = a["probabilities"][top_a]
        p_b = b["probabilities"].get(top_a, 0.0)
        shown_a, shown_b = (
            f"{top_a} p={p_a:.3f}",
            f"{top_b} p={b['probabilities'][top_b]:.3f}",
        )
        if top_a != top_b:
            return Comparison(
                probe, question, qtype, shown_a, shown_b, False, "different choice"
            )
        delta = abs(p_a - p_b)
        if delta > CHOICE_TOLERANCE:
            return Comparison(
                probe,
                question,
                qtype,
                shown_a,
                shown_b,
                False,
                f"|dp|={delta:.3f} > {CHOICE_TOLERANCE}",
            )
        return Comparison(
            probe, question, qtype, shown_a, shown_b, True, f"|dp|={delta:.3f}"
        )
    if qtype == "noul":
        n_a, n_b = a["noul"], b["noul"]
        delta = abs(n_a - n_b)
        shown_a, shown_b = f"p={n_a:.3f}", f"p={n_b:.3f}"
        if delta > NOUL_TOLERANCE:
            return Comparison(
                probe,
                question,
                qtype,
                shown_a,
                shown_b,
                False,
                f"|dp|={delta:.3f} > {NOUL_TOLERANCE}",
            )
        return Comparison(
            probe, question, qtype, shown_a, shown_b, True, f"|dp|={delta:.3f}"
        )
    if qtype == "score":
        level_a, level_b = _top(a["probabilities"]), _top(b["probabilities"])
        s_a, s_b = a["score"], b["score"]
        shown_a, shown_b = (
            f"level {level_a} score={s_a:.2f}",
            f"level {level_b} score={s_b:.2f}",
        )
        if level_a != level_b:
            return Comparison(
                probe,
                question,
                qtype,
                shown_a,
                shown_b,
                False,
                "different most likely level",
            )
        delta = abs(s_a - s_b)
        if delta > SCORE_TOLERANCE:
            return Comparison(
                probe,
                question,
                qtype,
                shown_a,
                shown_b,
                False,
                f"|dscore|={delta:.2f} > {SCORE_TOLERANCE}",
            )
        return Comparison(
            probe, question, qtype, shown_a, shown_b, True, f"|dscore|={delta:.2f}"
        )
    raise ParityProbeError(
        f"probe {probe!r}: question {question!r} has unknown type {qtype!r}"
    )


def compare_responses(
    probe: dict, response_a: dict, response_b: dict
) -> list[Comparison]:
    """Compare every question of one probe."""
    results = []
    for qid, question in probe["questions"].items():
        try:
            a = response_a["answers"][qid]
            b = response_b["answers"][qid]
        except (KeyError, TypeError) as exc:
            raise ParityRunError(
                f"probe {probe['id']!r}: a build did not answer question {qid!r}"
            ) from exc
        results.append(compare_answer(probe["id"], qid, question["type"], a, b))
    return results


def format_table(results: list[Comparison], label_a: str, label_b: str) -> str:
    rows = [("PROBE", "QUESTION", "TYPE", label_a, label_b, "RESULT")]
    for r in results:
        rows.append(
            (
                r.probe,
                r.question,
                r.qtype,
                r.answer_a,
                r.answer_b,
                ("ok " if r.ok else "FAIL ") + r.reason,
            )
        )
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]) - 1)]
    return (
        "\n".join(
            "  ".join(
                [*(cell.ljust(widths[i]) for i, cell in enumerate(row[:-1])), row[-1]]
            )
            for row in rows
        )
        + "\n"
    )


# --- probes ------------------------------------------------------------------------------------


def load_probes(path: Path) -> list[dict]:
    try:
        probes = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ParityProbeError(f"could not read the probe file {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ParityProbeError(
            f"the probe file {path} is not valid JSON: {exc.msg}"
        ) from exc
    if not isinstance(probes, list) or not probes:
        raise ParityProbeError(
            f"the probe file {path} must hold a non-empty JSON array"
        )
    seen = set()
    for probe in probes:
        if (
            not isinstance(probe, dict)
            or not isinstance(probe.get("id"), str)
            or "state" not in probe
            or not isinstance(probe.get("questions"), dict)
        ):
            raise ParityProbeError(
                f"every probe in {path} needs an 'id', a 'state' and a 'questions' object"
            )
        if probe["id"] in seen:
            raise ParityProbeError(f"probe id {probe['id']!r} appears twice in {path}")
        seen.add(probe["id"])
    return probes


# --- environments ------------------------------------------------------------------------------


def _cm(prefix: Path) -> Path:
    for candidate in (prefix / "bin" / "cm", prefix / "Scripts" / "cm.exe"):
        if candidate.is_file():
            return candidate
    raise ParityInstallError(f"cm is not installed in {prefix}")


def _installed_build(prefix: Path, model: str) -> str:
    records = list((prefix / "conda-meta").glob(f"{model}-[0-9]*.json"))
    if len(records) != 1:
        raise ParityInstallError(f"{model} is not installed in {prefix}")
    return json.loads(records[0].read_text(encoding="utf-8"))["build"]


def install(
    conda: str,
    prefix: Path,
    model: str,
    build: str,
    channel: Path,
    runtime: str,
    python: str,
) -> None:
    command = [
        conda,
        "create",
        "--yes",
        "--quiet",
        "--prefix",
        str(prefix),
        "--override-channels",
        "-c",
        channel.as_uri(),
        "-c",
        runtime,
        f"python={python}",
        f"{model}[build={build}]",
    ]
    env = {
        **os.environ,
        "CONDA_MODEL_NO_VRAM_GATE": "1",
    }
    env.pop("CONDA_MODEL_PREFETCH", None)
    try:
        subprocess.run(command, check=True, env=env)
    except subprocess.CalledProcessError as exc:
        raise ParityInstallError(
            f"could not install {model}[build={build}] (conda exited {exc.returncode})"
        ) from exc


def check_build(prefix: Path, model: str, build: str) -> str:
    installed = _installed_build(prefix, model)
    if not fnmatch(installed, build):
        raise ParityInstallError(
            f"{prefix} holds {model} {installed}, which does not match {build!r}"
        )
    return installed


def fetch(prefix: Path, model: str) -> None:
    try:
        subprocess.run([str(_cm(prefix)), "fetch", model], check=True)
    except subprocess.CalledProcessError as exc:
        raise ParityRunError(
            f"cm fetch {model} failed in {prefix} (exit {exc.returncode})"
        ) from exc


def decide(prefix: Path, model: str, probe: dict, workdir: Path) -> dict:
    state_file = workdir / f"{probe['id']}.state"
    questions_file = workdir / f"{probe['id']}.questions.json"
    state = probe["state"]
    state_file.write_text(
        state if isinstance(state, str) else json.dumps(state), encoding="utf-8"
    )
    questions_file.write_text(json.dumps(probe["questions"]), encoding="utf-8")
    command = [
        str(_cm(prefix)),
        "decide",
        model,
        f"@{state_file}",
        "--questions",
        str(questions_file),
        "--json",
    ]
    proc = subprocess.run(command, capture_output=True, text=True, encoding="utf-8")
    if proc.returncode != 0:
        raise ParityRunError(
            f"cm decide failed in {prefix} for probe {probe['id']!r} "
            f"(exit {proc.returncode}):\n{proc.stderr.strip()}"
        )
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise ParityRunError(
            f"cm decide printed invalid JSON in {prefix} for probe {probe['id']!r} ({exc.msg})"
        ) from exc


# --- main --------------------------------------------------------------------------------------


def run(args: argparse.Namespace) -> list[Comparison]:
    probes = load_probes(args.probes)
    channel = (args.channel or ROOT / OUTPUT_DIRS[args.ecosystem]).resolve()
    runtime = CHANNELS[args.ecosystem]
    conda = args.conda or shutil.which("conda")
    with tempfile.TemporaryDirectory(prefix="conda-model-parity-") as temporary:
        workdir = Path(temporary)
        prefixes = []
        for label, build, existing in (
            ("a", args.build_a, args.env_a),
            ("b", args.build_b, args.env_b),
        ):
            prefix = existing or workdir / f"env-{label}"
            if existing is None:
                if not conda:
                    raise ParityInstallError("conda is required to install the builds")
                install(conda, prefix, args.model, build, channel, runtime, args.python)
            installed = check_build(prefix, args.model, build)
            print(
                f"[parity] {label}: {args.model} {installed} in {prefix}",
                file=sys.stderr,
            )
            fetch(prefix, args.model)
            prefixes.append(prefix)
        results: list[Comparison] = []
        for probe in probes:
            response_a = decide(prefixes[0], args.model, probe, workdir)
            response_b = decide(prefixes[1], args.model, probe, workdir)
            results.extend(compare_responses(probe, response_a, response_b))
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model")
    parser.add_argument(
        "build_a", help="build glob of the reference build, e.g. 'gguf_bf16_*'"
    )
    parser.add_argument(
        "build_b", help="build glob of the candidate build, e.g. 'gguf_q80_*'"
    )
    parser.add_argument("--probes", type=Path, required=True)
    parser.add_argument("--ecosystem", choices=list(CHANNELS), default="main")
    parser.add_argument("--channel", type=Path, default=None)
    parser.add_argument("--python", default="3.13")
    parser.add_argument(
        "--conda", default=None, help="conda executable (default: from PATH)"
    )
    parser.add_argument(
        "--env-a", type=Path, default=None, help="reuse this env for build A"
    )
    parser.add_argument(
        "--env-b", type=Path, default=None, help="reuse this env for build B"
    )
    args = parser.parse_args(argv)
    try:
        results = run(args)
        print(format_table(results, args.build_a, args.build_b), end="")
        failures = [r for r in results if not r.ok]
        if failures:
            raise ParityMismatchError(
                f"{len(failures)} of {len(results)} questions are out of tolerance"
            )
    except ParityError as exc:
        print(f"parity: {exc}", file=sys.stderr)
        return 1
    print(f"parity: all {len(results)} questions within tolerance", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
