"""The parity script's comparison logic and probe loading (no conda, no model)."""

from __future__ import annotations

import json
import runpy
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def parity() -> dict[str, Any]:
    return runpy.run_path(str(ROOT / "scripts" / "parity.py"))


def _choice(top: str, probabilities: dict[str, float]) -> dict:
    return {
        "type": "choice",
        "choice": top,
        "probabilities": probabilities,
        "confidence": 0.9,
    }


def _score(score: float, probabilities: dict[str, float]) -> dict:
    return {
        "type": "score",
        "score": score,
        "probabilities": probabilities,
        "confidence": 0.5,
    }


@pytest.mark.parametrize(
    "a,b,ok,reason",
    [
        (
            _choice(
                "billing", {"billing": 0.981, "technical": 0.005, "shipping": 0.014}
            ),
            _choice(
                "billing", {"billing": 0.982, "technical": 0.004, "shipping": 0.014}
            ),
            True,
            "|dp|=0.001",
        ),
        (
            _choice("billing", {"billing": 0.90, "technical": 0.05, "shipping": 0.05}),
            _choice("billing", {"billing": 0.80, "technical": 0.15, "shipping": 0.05}),
            False,
            "|dp|=0.100 > 0.05",
        ),
        (
            _choice("billing", {"billing": 0.51, "technical": 0.49}),
            _choice("technical", {"billing": 0.49, "technical": 0.51}),
            False,
            "different choice",
        ),
    ],
)
def test_choice_tolerance(parity, a, b, ok, reason):
    result = parity["compare_answer"]("p", "q", "choice", a, b)

    assert (result.ok, result.reason) == (ok, reason)


@pytest.mark.parametrize(
    "n_a,n_b,ok",
    [(0.83, 0.85, True), (0.83, 0.875, True), (0.83, 0.89, False), (0.2, 0.1, False)],
)
def test_noul_tolerance(parity, n_a, n_b, ok):
    result = parity["compare_answer"]("p", "q", "noul", {"noul": n_a}, {"noul": n_b})

    assert result.ok is ok


@pytest.mark.parametrize(
    "a,b,ok,reason",
    [
        (
            _score(2.63, {"0": 0.01, "1": 0.04, "2": 0.25, "3": 0.70}),
            _score(2.52, {"0": 0.02, "1": 0.06, "2": 0.30, "3": 0.62}),
            True,
            "|dscore|=0.11",
        ),
        (
            _score(2.63, {"0": 0.01, "1": 0.04, "2": 0.25, "3": 0.70}),
            _score(2.30, {"0": 0.05, "1": 0.10, "2": 0.35, "3": 0.50}),
            False,
            "|dscore|=0.33 > 0.25",
        ),
        (
            _score(1.6, {"0": 0.1, "1": 0.35, "2": 0.4, "3": 0.15}),
            _score(1.5, {"0": 0.1, "1": 0.40, "2": 0.35, "3": 0.15}),
            False,
            "different most likely level",
        ),
    ],
)
def test_score_tolerance(parity, a, b, ok, reason):
    result = parity["compare_answer"]("p", "q", "score", a, b)

    assert (result.ok, result.reason) == (ok, reason)


def test_unknown_question_type_is_a_probe_error(parity):
    with pytest.raises(parity["ParityProbeError"], match="unknown type 'rank'"):
        parity["compare_answer"]("p", "q", "rank", {}, {})


def test_missing_answer_is_a_run_error(parity):
    probe = {"id": "p", "questions": {"q": {"type": "noul"}}}

    with pytest.raises(parity["ParityRunError"], match="did not answer question 'q'"):
        parity["compare_responses"](probe, {"answers": {}}, {"answers": {"q": {}}})


def test_table_marks_failures(parity):
    results = [
        parity["Comparison"](
            "p1", "q", "noul", "p=0.830", "p=0.840", True, "|dp|=0.010"
        ),
        parity["Comparison"](
            "p2", "q", "noul", "p=0.830", "p=0.700", False, "|dp|=0.130 > 0.05"
        ),
    ]

    lines = parity["format_table"](results, "laya_f16_*", "gguf_q80_*").splitlines()

    assert lines[0].split() == [
        "PROBE",
        "QUESTION",
        "TYPE",
        "laya_f16_*",
        "gguf_q80_*",
        "RESULT",
    ]
    assert lines[1].endswith("ok |dp|=0.010")
    assert lines[2].endswith("FAIL |dp|=0.130 > 0.05")


@pytest.mark.parametrize(
    "content,message",
    [
        ("not json", "not valid JSON"),
        ("[]", "non-empty JSON array"),
        ('[{"id": "a"}]', "needs an 'id', a 'state' and a 'questions' object"),
        (
            '[{"id": "a", "state": "s", "questions": {}}, {"id": "a", "state": "s", "questions": {}}]',
            "appears twice",
        ),
    ],
)
def test_probe_file_errors(parity, tmp_path, content, message):
    path = tmp_path / "probes.json"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(parity["ParityProbeError"], match=message):
        parity["load_probes"](path)


def test_checked_in_laya_probes_are_valid_requests(parity):
    from conda_model_runtime import decision

    probes = parity["load_probes"](ROOT / "recipes" / "laya-en-421m" / "probes.json")

    assert len(probes) >= 15
    types = set()
    for probe in probes:
        request = decision.validate_request(
            {"state": probe["state"], "questions": probe["questions"]}
        )
        decision.check_limits(request, "systemone-server")
        types |= {question["type"] for question in probe["questions"].values()}
    assert types == {"choice", "noul", "score"}
    assert any(not isinstance(probe["state"], str) for probe in probes)
    assert any("teléfono" in json.dumps(probe, ensure_ascii=False) for probe in probes)
