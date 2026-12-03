"""Exact-answer scoring of attempts, and the intervals the results are reported with.

The attempts are at 47 + 5, played through SSAPling's loop in a real workspace (a 5x5 view with
utterances, a step limit of 23) by a player that acts from a list. At the start the body is on
the '+' at (0, 0), and arm moves are offsets from it ("_" an empty cell of a field):

             x = 0  1  2
    y =  2       _  _        carries
    y =  1          4  7     a
    y =  0       +     5     b
    y = -1       -  -  -
    y = -2       _  _  _     answer

The interval values are worked by hand from printed tables (t at 0.975: 12.706 on 1 degree of
freedom, 4.303 on 2, 2.262 on 9; chi-squared on 4: 0.484 at 0.025, 11.143 at 0.975).
"""

import asyncio
from collections.abc import Mapping, Sequence
from typing import Any

import pytest
from ssapling.evaluate import Trial
from ssapling.interaction import run_episode

from ssap_arithmetic.bundles.arithmetic.addition import Addition
from ssap_arithmetic.environments import WorkspaceEnvironment, worlds
from ssap_arithmetic.evaluate.measurements import end_report, exact, non_canonical
from ssap_arithmetic.evaluate.uncertainty import log_ratios, paired, pooled_sd, runs, t_quantile

ADDITION = Addition()
PROBLEM = ADDITION.problem(47, 5)
WORKSPACE = {
    "fov": [2, 2],
    "utterances": "U1",
    "max_utterance_length": 14,
    "noop": True,
    "step_limit": {"steps": 23},
}
NOOP = {"type": "noop"}
SUBMIT = {"type": "submit"}


def arm(dx: int, dy: int) -> dict[str, Any]:
    return {"type": "move_arm", "dx": dx, "dy": dy}


def write(character: str) -> dict[str, Any]:
    return {"type": "write", "symbol": ord(character)}


class Scripted:
    """A player that takes its actions from a list, one a step."""

    def __init__(self, actions: Sequence[Mapping[str, Any]]) -> None:
        self.actions = list(actions)

    def act(self, observations: Any) -> Mapping[str, Any]:
        return self.actions.pop(0)


def attempt(actions: Sequence[Mapping[str, Any]]) -> Trial:
    """`actions` played on 47 + 5, as a measurement sees the attempt."""
    env = WorkspaceEnvironment(WORKSPACE, ADDITION)
    record = asyncio.run(run_episode(env, Scripted(actions), PROBLEM, record_id="attempt"))
    return Trial(PROBLEM, record, end_report(record), ADDITION)


RIGHT = [arm(2, -2), write("2"), arm(1, -2), write("5"), SUBMIT]  # 52, no carry written
LEADING_ZERO = [*RIGHT[:-1], arm(0, -2), write("0"), SUBMIT]  # 052
WRONG = [arm(2, -2), write("2"), arm(1, -2), write("6"), SUBMIT]  # 62
GAP = [arm(2, -2), write("2"), arm(0, -2), write("5"), SUBMIT]  # 5_2


def three(value: float) -> Any:
    """Equal to three decimals, as printed tables give them."""
    return pytest.approx(value, abs=5e-4)


def four(value: float) -> Any:
    return pytest.approx(value, abs=5e-5)


# Exact-answer scoring


@pytest.mark.parametrize(
    ("actions", "value", "result", "leading_zero"),
    [
        pytest.param(RIGHT, 1, "correct", 0, id="right-52"),
        pytest.param(LEADING_ZERO, 1, "correct", 1, id="right-with-a-leading-zero-052"),
        pytest.param(WRONG, 0, "wrong", 0, id="wrong-62"),
        pytest.param(GAP, 0, "malformed", 0, id="malformed-5-gap-2"),
        pytest.param([NOOP] * 23, 0, "out of budget", 0, id="reached-the-step-limit"),
    ],
)
def test_an_attempt_scores_1_only_for_the_exact_answer(
    actions: Sequence[Mapping[str, Any]], value: int, result: str, leading_zero: int
) -> None:
    """Exact is 1 for 52, however it is written, and 0 with its reason otherwise; a right answer
    with a leading zero is counted as non-canonical."""
    trial = attempt(actions)
    scored = exact(trial)
    assert (scored.value, scored.detail["result"]) == (value, result)
    assert non_canonical(trial) == leading_zero


def test_a_right_answer_scores_1_without_the_teachers_working() -> None:
    """52 written without its carry scores 1, though it matches none of the teacher's two
    checkpoints."""
    trial = attempt(RIGHT)
    assert exact(trial).value == 1
    assert ADDITION.agreement(PROBLEM.inputs, trial.record) == (0, 2)


def test_overwriting_an_operand_leaves_the_reference_unchanged() -> None:
    """With a's 4 overwritten by 9, 52 still scores 1: the reference is the problem's, not the
    grid's."""
    trial = attempt([arm(1, 1), write("9"), *RIGHT])
    assert worlds(trial.record)[-1].read(1, 1) == ord("9")
    assert exact(trial).value == 1


# Intervals


def test_ten_runs_give_their_mean_range_sd_and_t_interval() -> None:
    """Mean 0.9, range (0.8, 1.0), SD sqrt(0.06 / 9) = 0.0816, and the t-interval
    0.9 +/- 2.262 x 0.0816 / sqrt(10) = (0.842, 0.958)."""
    found = runs([0.8, 0.9, 1.0, 0.9, 0.8, 1.0, 0.9, 0.9, 0.8, 1.0])
    assert found.mean == pytest.approx(0.9)
    assert found.range == (0.8, 1.0)
    assert found.sd == four(0.0816)
    assert found.interval.n == 10
    assert (found.interval.low, found.interval.high) == (three(0.842), three(0.958))


def test_two_runs_have_a_t_interval_on_one_degree_of_freedom() -> None:
    """0.7 and 0.9: mean 0.8, SD 0.1414, and 0.8 +/- 12.706 x 0.1414 / sqrt(2) =
    (-0.4706, 2.0706)."""
    found = runs([0.7, 0.9])
    assert found.mean == pytest.approx(0.8)
    assert found.sd == four(0.1414)
    assert (found.interval.low, found.interval.high) == (four(-0.4706), four(2.0706))


def test_one_run_has_no_sd_and_no_interval() -> None:
    """A single run gives its mean and range, and leaves the SD and the interval undefined."""
    found = runs([0.7])
    assert (found.mean, found.range, found.sd) == (0.7, (0.7, 0.7), None)
    assert (found.interval.low, found.interval.high) == (None, None)


def test_paired_differences_give_a_t_interval_on_their_mean() -> None:
    """Differences 0.1, 0.2, 0.3: mean 0.2, s 0.1, and 0.2 +/- 4.303 x 0.1 / sqrt(3) =
    (-0.048, 0.448), from 3 pairs."""
    found: Any = paired([0.1, 0.2, 0.3])
    assert (found.estimate, found.n) == (pytest.approx(0.2), 3)
    assert (found.low, found.high) == (three(-0.048), three(0.448))


def test_equal_cost_ratios_give_that_ratio_with_no_width() -> None:
    """Pairs (200, 100), (400, 200), (300, 150) all have ratio 2: estimate and ends 2."""
    found = log_ratios([(200, 100), (400, 200), (300, 150)])
    assert (found.estimate, found.low, found.high) == pytest.approx((2, 2, 2))
    assert found.n == 3


def test_cost_ratios_take_the_t_interval_over_their_logs() -> None:
    """Ratios 1, 2, 4: logs 0, 0.6931, 1.3863, mean and s 0.6931, half-width 4.303 x 0.6931 /
    sqrt(3) = 1.7219; so the geometric mean ratio 2, in (exp(-1.0287), exp(2.4150)) =
    (0.357, 11.190)."""
    found = log_ratios([(100, 100), (200, 100), (400, 100)])
    assert found.estimate == pytest.approx(2)
    assert (found.low, found.high) == (three(0.357), three(11.190))


def test_the_pooled_sd_takes_the_runs_spread_within_each_configuration() -> None:
    """Runs (1, 2, 3) and (2, 4, 6): s^2 1 and 4, s_p^2 = (2 x 1 + 2 x 4) / 4 = 2.5, s_p 1.581;
    on 4 degrees of freedom, (sqrt(10 / 11.143), sqrt(10 / 0.4844)) = (0.947, 4.543)."""
    found = pooled_sd({"first": [1, 2, 3], "second": [2, 4, 6]})
    assert (found.estimate, found.n) == (three(1.581), 6)
    assert (found.low, found.high) == (three(0.947), three(4.543))


@pytest.mark.parametrize(
    ("p", "df", "printed"),
    [
        pytest.param(0.975, 1, 12.706, id="upper-on-1"),
        pytest.param(0.975, 9, 2.262, id="upper-on-9"),
        pytest.param(0.025, 9, -2.262, id="lower-on-9"),
    ],
)
def test_the_t_quantile_matches_the_printed_table(p: float, df: int, printed: float) -> None:
    """Student's t quantile, worked out without SciPy, to three decimals."""
    assert t_quantile(p, df) == three(printed)
