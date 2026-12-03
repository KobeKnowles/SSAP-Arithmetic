"""The teacher's answers, and how an answer is read and scored.

Each demonstration is the teacher alone, acting through the workspace in the main
configuration's condition (a 9x9 view with utterances), until it submits. The workspace reads the
answer fields at Submit; a field's written digits are given here with its empty cells dropped,
so leading zeros the teacher writes show.

An answer field arrives as bytes, its cells in reading order. In `field`, "_" is an empty cell.
"""

from collections.abc import Mapping
from typing import Any

import pytest

from ssap_arithmetic.bundles.arithmetic.addition import Addition
from ssap_arithmetic.bundles.arithmetic.answers import canonical, read_answer, read_field, score
from ssap_arithmetic.bundles.arithmetic.division import Division
from ssap_arithmetic.bundles.arithmetic.multiplication import Multiplication
from ssap_arithmetic.bundles.arithmetic.problems import problem
from ssap_arithmetic.bundles.arithmetic.subtraction import Subtraction
from ssap_arithmetic.environments import EMPTY
from ssap_arithmetic.evaluate.measurements import end_report, final_fields
from ssap_arithmetic.teachers import TeachingTask, demonstrate

WORKSPACE = {
    "fov": [4, 4],
    "utterances": "U1",
    "max_utterance_length": 14,
    "noop": True,
    "step_limit": {"steps": 2000},
}
TEACHER = {
    "levels": ["plan", "semantic", "subgoal", "step"],
    "hand_back": "after_next_step",
    "off_problem": "move_back",
}


def taught(task: TeachingTask, a: int, b: int) -> tuple[Mapping[str, Any], dict[str, str]]:
    """The teacher's demonstration of `a` and `b`: the workspace's end report, and the digits
    written in each answer field."""
    record = demonstrate(task, WORKSPACE, TEACHER, {"a": a, "b": b}, record_id="demonstration")
    written = {
        name: cells.replace(bytes([EMPTY]), b"").decode()
        for name, cells in final_fields(record).items()
    }
    report = end_report(record)
    assert report is not None
    return report, written


def field(text: str) -> bytes:
    """A field's bytes, from text with "_" for an empty cell."""
    return bytes(EMPTY if c == "_" else ord(c) for c in text)


# The teacher's demonstrations


@pytest.mark.parametrize(
    ("a", "b", "written", "answer"),
    [
        pytest.param(99, 99, "198", 198, id="carries-into-a-new-column-99+99"),
        pytest.param(999, 1, "1000", 1000, id="carries-through-every-column-999+1"),
        pytest.param(505, 505, "1010", 1010, id="two-separate-carries-505+505"),
    ],
)
def test_the_teacher_adds_correctly(a: int, b: int, written: str, answer: int) -> None:
    """The teacher writes the right sum, a final carry included, and submits it."""
    report, fields = taught(Addition(), a, b)
    assert fields == {"answer": written}
    assert (report["outcome"], report["answer"]) == ("correct", answer)


@pytest.mark.parametrize(
    ("a", "b", "written", "answer"),
    [
        pytest.param(402, 7, "395", 395, id="borrows-across-a-zero-402-7"),
        pytest.param(1000, 999, "0001", 1, id="borrows-through-every-column-1000-999"),
        pytest.param(55, 55, "00", 0, id="zero-difference-55-55"),
    ],
)
def test_the_teacher_subtracts_correctly(a: int, b: int, written: str, answer: int) -> None:
    """The teacher writes the difference in every column of a, leading zeros kept."""
    report, fields = taught(Subtraction(), a, b)
    assert fields == {"answer": written}
    assert (report["outcome"], report["answer"]) == ("correct", answer)


@pytest.mark.parametrize(
    ("a", "b", "written", "answer"),
    [
        pytest.param(47, 26, "1222", 1222, id="two-partial-products-47x26"),
        pytest.param(47, 20, "940", 940, id="a-zero-digit-in-the-multiplier-47x20"),
        pytest.param(123, 0, "000", 0, id="a-zero-product-123x0"),
    ],
)
def test_the_teacher_multiplies_correctly(a: int, b: int, written: str, answer: int) -> None:
    """The teacher writes the product, adding its partial products, and submits it."""
    report, fields = taught(Multiplication(), a, b)
    assert fields == {"answer": written}
    assert (report["outcome"], report["answer"]) == ("correct", answer)


@pytest.mark.parametrize(
    ("a", "b", "written", "answer"),
    [
        pytest.param(987, 32, ("030", "027"), (30, 27), id="zero-quotient-digits-987/32"),
        pytest.param(1005, 5, ("0201", "00"), (201, 0), id="a-zero-in-the-quotient-1005/5"),
        pytest.param(7, 9, ("0", "7"), (0, 7), id="dividend-below-the-divisor-7/9"),
    ],
)
def test_the_teacher_divides_correctly(
    a: int, b: int, written: tuple[str, str], answer: tuple[int, int]
) -> None:
    """The teacher writes a quotient digit for every digit of a, and the remainder."""
    report, fields = taught(Division(), a, b)
    assert fields == {"quotient": written[0], "remainder": written[1]}
    assert (report["outcome"], report["answer"]) == ("correct", answer)


# Reading an answer field


@pytest.mark.parametrize(
    ("text", "reading"),
    [
        pytest.param("__82", (82, True), id="plain"),
        pytest.param("_082", (82, False), id="leading-zero"),
        pytest.param("___0", (0, True), id="the-number-zero"),
        pytest.param("____", None, id="empty"),
        pytest.param("8_2_", None, id="empty-cell-inside"),
        pytest.param("_8x2", None, id="a-letter"),
    ],
)
def test_an_answer_field_reads_as_its_value_and_whether_it_is_canonical(
    text: str, reading: tuple[int, bool] | None
) -> None:
    """A field reads as its number and whether it has no leading zero, or as None if it is
    malformed: empty, broken by an empty cell, or holding a non-digit."""
    assert read_field(field(text)) == reading


def test_a_division_answer_needs_both_fields() -> None:
    """Quotient 20 and remainder 1 read as (20, 1); with the remainder empty, it is malformed."""
    assert read_answer({"quotient": field("__20"), "remainder": field("___1")}) == (20, 1)
    assert read_answer({"quotient": field("__20"), "remainder": field("____")}) is None


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        pytest.param({"answer": "__82"}, True, id="plain"),
        pytest.param({"answer": "_082"}, False, id="leading-zero"),
        pytest.param({"answer": "___0"}, True, id="the-number-zero"),
        pytest.param({"quotient": "_12", "remainder": "_05"}, False, id="remainder-zero-led"),
    ],
)
def test_a_written_answer_is_canonical_only_without_leading_zeros(
    fields: dict[str, str], expected: bool
) -> None:
    """An answer is canonical when no field has a leading zero; 0 itself is canonical."""
    assert canonical({name: field(text) for name, text in fields.items()}) is expected


# The score


def end(outcome: str, answer: int | tuple[int, int] | None) -> dict[str, Any]:
    """A workspace end report."""
    return {"rule": "submit", "outcome": outcome, "answer": answer, "steps_used": 9}


@pytest.mark.parametrize(
    ("operation", "a", "b", "report", "value", "result"),
    [
        pytest.param("+", 47, 35, end("correct", 82), 1, "correct", id="right"),
        pytest.param("+", 47, 35, end("wrong", 83), 0, "wrong", id="wrong"),
        pytest.param(
            "+", 47, 35, end("truncated", None), 0, "out of budget", id="reached-the-step-limit"
        ),
        pytest.param("/", 47, 5, end("wrong", (9, 3)), 0, "wrong", id="remainder-wrong-47/5"),
    ],
)
def test_the_score_is_1_exactly_when_the_answer_is_the_reference(
    operation: str, a: int, b: int, report: dict[str, Any], value: int, result: str
) -> None:
    """The score is 1 only for the exact answer, and its detail says why it is 0."""
    scored = score(problem(operation, a, b), report)
    assert (scored.value, scored.detail["result"]) == (value, result)


def test_an_attempt_that_never_ended_has_no_score() -> None:
    """With no end report there is no answer, so the score is unavailable, not 0."""
    assert not score(problem("+", 47, 35), None).available
