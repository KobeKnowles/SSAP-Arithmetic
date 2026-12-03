"""Sampling separation: the held-out sets never share a source with what training may draw.

A problem's source is its operation and its operands sorted, so a + b and b + a are one source.
Each part of data/ stores its held-out sets (the validation sets and the in-range and
longer-length test sets, or a holdout) and lists their sources in reserved.txt, as sha256
digests only. A run's training stream holds the digests of its own part and of the first
holdout, and redraws any problem among them at the same lengths. The shortest problems are open
to training, so no part may reserve one.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from ssapling.data import RecordStore

from ssap_arithmetic.bundles.arithmetic.addition import Addition
from ssap_arithmetic.bundles.arithmetic.division import Division
from ssap_arithmetic.bundles.arithmetic.multiplication import Multiplication
from ssap_arithmetic.bundles.arithmetic.subtraction import Subtraction
from ssap_arithmetic.data.access import AccessLog
from ssap_arithmetic.data.collections import load
from ssap_arithmetic.data.membership import digest, reserved
from ssap_arithmetic.data.stream import Band, TrainingStream

DATA = Path(__file__).resolve().parents[1] / "data"  # the repository's data/
PARTS = ["pilot", "baseline", "control", "redesign", "holdout-1", "holdout-2"]
HOLDOUTS = ["holdout-1", "holdout-2"]
TASKS = {
    "addition": Addition(),
    "subtraction": Subtraction(),
    "multiplication": Multiplication(),
    "division": Division(),
}
SHORTEST = [(1, 1), (1, 2), (2, 1)]


def membership(part: str) -> set[str]:
    """The digests in a part's reserved.txt."""
    return set((DATA / part / "reserved.txt").read_text(encoding="utf-8").split())


@pytest.fixture(scope="module")
def held_out() -> dict[str, list[str]]:
    """Each part's held-out sources, as one digest per stored item."""
    found: dict[str, list[str]] = {}
    for part in PARTS:
        found[part] = []
        for name, task in TASKS.items():
            if not (DATA / part / name).exists():
                continue
            stored = RecordStore(DATA / part / name).load_collections(task, source_name=name)
            for collection in stored.names():
                items = stored.get(collection, purpose="evaluation")
                found[part] += [digest(item.instance.problem_key) for item in items]
    return found


# Sources and membership


def test_a_source_is_the_operation_and_the_sorted_operands() -> None:
    """47 + 5 and 5 + 47 are one source, ("+", 5, 47)."""
    assert Addition().problem(47, 5).equivalence_key == ("+", 5, 47)
    assert Addition().problem(5, 47).equivalence_key == ("+", 5, 47)


def test_a_sources_digest_is_the_sha256_of_its_compact_json() -> None:
    """The digest of ("+", 5, 47) is the sha256 of the text ["+",5,47], which every
    reserved.txt relies on."""
    expected = "f7691fd2c7e9f3afd26c9d17a72ff0a2a0fc962b7dda9e84d0bbd1489376daad"
    assert digest(("+", 5, 47)) == expected


def test_the_membership_answers_only_whether_a_source_is_held_out(tmp_path: Path) -> None:
    """Made from a file holding 47 + 5's digest, the membership holds 5 + 47 and not 1 + 1, and
    can't be counted, listed or shown."""
    path = tmp_path / "reserved.txt"
    path.write_text(digest(("+", 5, 47)), encoding="utf-8")
    held = reserved(path)
    assert Addition().problem(5, 47).equivalence_key in held
    assert ("+", 1, 1) not in held
    reveals: tuple[Callable[[Any], object], ...] = (len, iter, lambda r: r[0])
    for reveal in reveals:
        with pytest.raises(TypeError):
            reveal(held)
    assert "47" not in repr(held)


def test_the_training_stream_redraws_held_out_sources_at_the_same_lengths(tmp_path: Path) -> None:
    """With every one-digit addition source held out but 3 + 4, twenty draws at lengths (1, 1)
    give only 3 + 4 and 4 + 3."""
    sources = {("+", min(a, b), max(a, b)) for a in range(10) for b in range(10)}
    path = tmp_path / "reserved.txt"
    path.write_text("\n".join(digest(key) for key in sources - {("+", 3, 4)}), encoding="utf-8")
    stream = TrainingStream(Addition(), reserved=reserved(path), seed=0)
    one_digit = Band("one-digit", cells=({"lengths": (1, 1)},))
    drawn = {stream.draw(n, ((one_digit, 1.0),)).id for n in range(20)}
    assert drawn == {"add-3-4", "add-4-3"}


# The shipped data


@pytest.mark.parametrize("part", PARTS)
def test_a_parts_membership_lists_each_held_out_source_once(
    held_out: dict[str, list[str]], part: str
) -> None:
    """reserved.txt lists exactly the sources of the part's held-out sets, and no two of its
    held-out items share a source."""
    assert len(held_out[part]) == len(set(held_out[part]))
    assert set(held_out[part]) == membership(part)


@pytest.mark.parametrize("holdout", HOLDOUTS)
def test_a_holdout_shares_no_source_with_any_other_part(holdout: str) -> None:
    """Neither holdout shares a source with the other, or with any validation or test set."""
    others = set().union(*(membership(part) for part in PARTS if part != holdout))
    assert membership(holdout).isdisjoint(others)


def test_no_part_reserves_one_of_the_shortest_problems() -> None:
    """The shortest problems, at lengths (1, 1), (1, 2) and (2, 1), are open to training: 1,900
    additions, 955 subtractions (a >= b), 1,900 multiplications and 1,800 divisions (b > 0),
    none of them reserved."""
    every_part = reserved(*(DATA / part / "reserved.txt" for part in PARTS))
    shortest = [
        instance.problem_key
        for task in TASKS.values()
        for lengths in SHORTEST
        for instance in task.every_problem({"lengths": lengths})
    ]
    assert len(shortest) == 1900 + 955 + 1900 + 1800
    assert not [key for key in shortest if key in every_part]


# The holdout gate


@pytest.mark.parametrize("purpose", ["training", "evaluation"])
def test_a_holdout_refuses_to_open_for_any_other_purpose(tmp_path: Path, purpose: str) -> None:
    """Asked for training, or for SSAPling's own evaluation purpose, the first holdout refuses
    to load, naming the purpose."""
    with pytest.raises(PermissionError, match=repr(purpose)):
        load(
            DATA,
            "holdout-1",
            "addition",
            Addition(),
            "9x9 U1",
            purpose=purpose,
            log=AccessLog(tmp_path / "access.jsonl"),
            label="test",
        )


def test_a_holdout_opens_for_the_holdout_assessment_and_logs_it(tmp_path: Path) -> None:
    """Asked for the holdout assessment, the first holdout's 1,700 additions load, and every
    opening is logged for that purpose."""
    log = AccessLog(tmp_path / "access.jsonl")
    loaded = load(
        DATA,
        "holdout-1",
        "addition",
        Addition(),
        "9x9 U1",
        purpose="holdout-assessment",
        log=log,
        label="test",
    )
    assert len(loaded.get("holdout", purpose="evaluation")) == 1700
    assert {(entry.collection, entry.purpose) for entry in log.entries()} == {
        ("holdout", "holdout-assessment")
    }
