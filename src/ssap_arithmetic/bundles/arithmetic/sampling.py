"""The arithmetic bundles' samplers, constraints and enumeration, for the collections.

Samplers, each drawing at one length pair, `{"lengths": (la, lb)}`:
- `uniform`: uniform over the valid problems at the pair (as problems.generate draws);
- `family`: one structural family, with `{"family": name}`:
  - addition's carry targets choose each column's digits weighted by the number of valid ways
    to complete the remaining columns, so every member is equally likely and nothing is rejected;
  - division's positive-quotient families draw b, then q >= 1, then r, so that a = bq + r, and
    reject the wrong quotient pattern;
  - every other family proposes uniformly and rejects;
- division's supplementary samplers, all with a < b: `supplementary-uniform`, `shared-prefix` and
  `small-difference`;
- `signature`, for the validation set, stratified by structure: one signature, the set of
  families, with `{"families": [...]}`: proposals from the survey's mixture, accepting only that
  signature.

A problem's **kind** (`kind`) is its length pair, its signature, its answer's digit count (the
quotient's for division) and whether it is a special case: an operand of 0, a factor or divisor
of 1, or a zero difference. Which signatures exist at a pair is found by a fixed **survey**
(`signatures`): `SURVEY` proposals from a mixture with a non-zero chance of every problem at the
pair, a third each:
- uniform;
- palette operands: each operand's digits from a random range, with a random share of zeros
  (small digits, all 9s, sparse operands);
- built for the operation: + a random carry pattern; - the answer first, then b over the values that
  keep both lengths; / the quotient first, then b and a zero or random remainder; * palette.

Membership is judged by families.py, the independent digit code: the procedures' own labels take
milliseconds a problem, too slow inside a rejection loop. Every instance drawn or listed carries
its families in its descriptors, and verification (data/verify.py) compares them with the
procedure's.

`possible` gives each sampler's arithmetic constraints: which pairs have any problem at all.
"""

import dataclasses
import functools
import random
from collections.abc import Iterator, Mapping
from typing import Any

from ssapling.data import Sample
from ssapling.tasks import Instance

from ssap_arithmetic.data.plan import propose

from . import families, problems

__all__ = ["every_problem", "kind", "possible", "sampler", "signatures"]

DEFAULT_LIMIT = 100_000
SURVEY = 20_000  # proposals the survey makes at one pair; it finds signatures of 1 in 10^4 or so
SUPPLEMENTARY = ("supplementary-uniform", "shared-prefix", "small-difference")
POSITIVE_QUOTIENT = {
    "internal-quotient-zero": "any",
    "trailing-quotient-zero": "any",
    "positive-quotient-zero-remainder": "zero",
}


def sampler(task: Any, name: str, settings: Mapping[str, Any]) -> "Sampler":
    """The sampler `name` for `task`, at the length pair in `settings`.

    Raises:
        ValueError: An unknown sampler or family, or a supplementary sampler outside division.
    """
    operation = task.operation
    family = settings.get("family")
    if name == "family" and family not in [n for n, _ in families.FAMILIES[operation]]:
        raise ValueError(f"{operation} has no family {family!r}")
    if name in SUPPLEMENTARY and operation != "/":
        raise ValueError(f"{name!r} samples division's a < b problems, not {operation}")
    if name not in ("uniform", "family", "signature", *SUPPLEMENTARY):
        raise ValueError(
            f"no sampler {name!r}; the samplers: uniform, family, signature, "
            f"{', '.join(SUPPLEMENTARY)}"
        )
    la, lb = settings["lengths"]
    target = tuple(settings["families"]) if name == "signature" else None
    return Sampler(task, name, (la, lb), family, settings.get("limit", DEFAULT_LIMIT), target)


@dataclasses.dataclass(frozen=True)
class Sampler:
    """One of the samplers, drawing at one length pair (a SSAPling sampler)."""

    source: Any
    name: str
    lengths: tuple[int, int]
    family: str | None
    limit: int
    target: tuple[str, ...] | None = None  # the signature sampler's signature

    def draw(self, *, seed: int) -> Sample:
        """One problem, every choice made from `seed`."""
        a, b = self._operands(random.Random(seed))
        instance = labelled(self.source.operation, a, b)
        return Sample(instance=instance, params={"lengths": self.lengths})

    def _operands(self, rng: random.Random) -> tuple[int, int]:
        operation, (la, lb) = self.source.operation, self.lengths
        what = f"{self.source.name} {self.name} {self.family or ''} at lengths={la},{lb}"
        if self.name == "uniform":
            return _uniform(operation, la, lb, rng)
        if self.name == "signature":
            found = propose(
                lambda r: _proposal(operation, la, lb, r.randrange(3), r),
                lambda p: p is not None and families.families(operation, *p) == self.target,
                rng,
                limit=self.limit,
                what=what,
            )
            assert found is not None
            return found
        if self.name == "shared-prefix":
            return _shared_prefix(la, rng)
        if self.name == "small-difference":
            return _small_difference(la, rng)
        if self.name == "supplementary-uniform":
            return propose(
                lambda r: _uniform(operation, la, lb, r),
                lambda p: p[0] < p[1],
                rng,
                limit=self.limit,
                what=what,
            )
        assert self.family is not None
        if operation == "+":
            return _carry_target(self.family, la, lb, rng)
        if self.family in POSITIVE_QUOTIENT:
            remainder, family = POSITIVE_QUOTIENT[self.family], self.family
            found = propose(
                lambda r: _quotient(remainder, la, lb, r),
                lambda p: p is not None and family in families.families("/", *p),
                rng,
                limit=self.limit,
                what=what,
            )
            assert found is not None
            return found
        return propose(
            lambda r: _uniform(operation, la, lb, r),
            lambda p: self.family in families.families(operation, *p),
            rng,
            limit=self.limit,
            what=what,
        )


def labelled(operation: str, a: int, b: int) -> Instance:
    """The problem, with its families (families.py) in its descriptors."""
    instance = problems.problem(operation, a, b)
    tags = {**instance.descriptors, "families": families.families(operation, a, b)}
    return dataclasses.replace(instance, descriptors=tags)


def kind(operation: str, a: int, b: int) -> tuple[Any, ...]:
    """The problem's kind, by which a sample of the shortest problems is drawn: its length pair,
    its structural families (families.py), its answer's digit count (the quotient's for
    division), and whether it is a special case: an operand of 0, a factor (*) or divisor (/) of
    1, or a zero difference (-)."""
    reference = problems.reference(operation, a, b)
    answer = reference[0] if isinstance(reference, tuple) else reference
    one = {"+": False, "-": a == b, "*": min(a, b) == 1, "/": b == 1}[operation]
    lengths = (problems.length(a), problems.length(b))
    special = a == 0 or b == 0 or one
    return (lengths, families.families(operation, a, b), problems.length(answer), special)


@functools.cache
def signatures(operation: str, lengths: tuple[int, int]) -> tuple[tuple[str, ...], ...]:
    """Every signature (set of families) the survey finds at a valid pair, in sorted
    order. The survey's seed is fixed, so it is the same every time."""
    la, lb = lengths
    rng = random.Random(0)
    found = set()
    for i in range(SURVEY):
        proposal = _proposal(operation, la, lb, i % 3, rng)
        if proposal is not None:
            found.add(families.families(operation, *proposal))
    return tuple(sorted(found))


def possible(
    operation: str, name: str, settings: Mapping[str, Any], params: Mapping[str, Any]
) -> bool:
    """Whether the sampler can draw anything at `params`: the arithmetic constraints, checked
    against exhaustive search at every pair up to 3 digits but (3, 3)."""
    la, lb = (int(n) for n in params["lengths"])
    valid = operation != "-" or la >= lb  # subtraction needs a >= b
    if name == "uniform":
        return valid
    if name in SUPPLEMENTARY:
        if operation != "/":
            return False
        if name == "supplementary-uniform":
            return la <= lb
        return la == lb and (name == "small-difference" or la >= 2)  # a prefix and a suffix
    family = str(settings["family"])
    rules: dict[str, bool] = {
        "isolated-carry": True,
        "full-length-carry": max(la, lb) >= 2,  # a chain of at least two columns
        "borrowing-without-crossing-zero": la >= 2,  # a column to borrow from
        "borrowing-through-zero": la >= 3,  # a zero between the borrow and its source
        "partial-product-carry": True,  # 5 x 5 carries
        "running-total-carry": lb >= 2,  # two partial products to add
        "zero-quotient": la <= lb,
        "internal-quotient-zero": la >= lb + 2,  # a quotient of three digits or more
        "trailing-quotient-zero": la > lb,  # a quotient of two digits or more
        "positive-quotient-zero-remainder": la >= lb,
    }
    return valid and rules[family]


def every_problem(operation: str, params: Mapping[str, Any]) -> Iterator[Instance]:
    """Every valid problem at the length pair, a then b ascending, each with its families."""
    la, lb = params["lengths"]
    (low_a, high_a), (low_b, high_b) = _span(la), _span(lb)
    for a in range(low_a, high_a + 1):
        for b in range(low_b, high_b + 1):
            if (operation != "-" or a >= b) and (operation != "/" or b > 0):
                yield labelled(operation, a, b)


# The samplers' draws


def _span(n: int) -> tuple[int, int]:
    """The smallest and largest integers of n digits (0 has one)."""
    return (0 if n == 1 else 10 ** (n - 1)), 10**n - 1


def _uniform(operation: str, la: int, lb: int, rng: random.Random) -> tuple[int, int]:
    """A valid problem uniform at the pair: each operand uniform, both redrawn until valid."""
    (low_a, high_a), (low_b, high_b) = _span(la), _span(lb)
    while True:
        a, b = rng.randint(low_a, high_a), rng.randint(low_b, high_b)
        if (operation != "-" or a >= b) and (operation != "/" or b > 0):
            return a, b


def _proposal(
    operation: str, la: int, lb: int, kind: int, rng: random.Random
) -> tuple[int, int] | None:
    """One proposal of the survey's mixture at a valid pair: 0 uniform, 1 palette operands, 2
    built for the operation (the module's docstring); None when it misses the pair."""
    if kind == 0:
        return _uniform(operation, la, lb, rng)
    if kind == 2 and operation == "+":
        return _carry_pattern(la, lb, rng)
    if kind == 2 and operation == "-":
        made = _answer_first(la, lb, rng)
    elif kind == 2 and operation == "/":
        made = _quotient_first(la, lb, rng)
    else:
        made = _palette(la, rng), _palette(lb, rng)
    if made is None:
        return None
    a, b = made
    fits = (problems.length(a), problems.length(b)) == (la, lb)
    return (a, b) if fits and (operation != "-" or a >= b) and (operation != "/" or b > 0) else None


def _carry_pattern(la: int, lb: int, rng: random.Random) -> tuple[int, int]:
    """An addition column by column from the ones, each column carrying with one random chance
    (where its digits allow), so chains of every length, full-length ones included, are common."""
    chance = rng.random()
    a = b = carry = 0
    for column in range(max(la, lb)):
        pairs = [(x, y) for x in _digits(la, column) for y in _digits(lb, column)]
        wanted = rng.random() < chance
        x, y = rng.choice([p for p in pairs if (sum(p) + carry >= 10) == wanted] or pairs)
        a, b = a + x * 10**column, b + y * 10**column
        carry = (x + y + carry) // 10
    return a, b


def _palette(n: int, rng: random.Random) -> int:
    """An n-digit operand whose digits are uniform over a random range [lo, hi], each 0 instead
    with a random chance (0, 1/2 or 9/10), the leading digit of a longer operand never 0."""
    lo, hi = sorted((rng.randint(0, 9), rng.randint(0, 9)))
    zeros = rng.choice((0.0, 0.5, 0.9))
    value = 0
    for column in range(n):
        digit = 0 if rng.random() < zeros else rng.randint(lo, hi)
        if column == n - 1 and n > 1 and digit == 0:
            digit = rng.randint(max(1, lo), max(1, hi))
        value += digit * 10**column
    return value


def _answer_first(la: int, lb: int, rng: random.Random) -> tuple[int, int] | None:
    """a - b with its difference drawn first: c uniform at a random length from 1 to la digits,
    then b uniform over the values keeping b at lb digits and b + c at la; None if there are
    none."""
    (low_a, high_a), (low_b, high_b) = _span(la), _span(lb)
    c = rng.randint(*_span(rng.randint(1, la)))
    low, high = max(low_b, low_a - c), min(high_b, high_a - c)
    if low > high:
        return None
    b = rng.randint(low, high)
    return b + c, b


def _quotient_first(la: int, lb: int, rng: random.Random) -> tuple[int, int]:
    """a = bq + r with the quotient drawn first, at a random length up to la - lb + 1 digits,
    uniform or palette; then b uniform at lb digits, and r 0 or uniform below b."""
    n = rng.randint(1, max(1, la - lb + 1))
    q = rng.randint(*_span(n)) if rng.random() < 0.5 else _palette(n, rng)
    b = rng.randint(max(1, _span(lb)[0]), _span(lb)[1])
    r = 0 if rng.random() < 0.5 else rng.randrange(b)
    return b * q + r, b


def _quotient(remainder: str, la: int, lb: int, rng: random.Random) -> tuple[int, int] | None:
    """a = bq + r: b uniform at its length, then q >= 1 uniform over the values that keep a at its
    length and allow the remainder condition, then r uniform over the rest; None for an empty
    choice, which the caller rejects."""
    low_a, high_a = _span(la)
    b = rng.randint(max(1, _span(lb)[0]), _span(lb)[1])
    r_min, r_max = {"zero": (0, 0), "any": (0, b - 1)}[remainder]
    q_min, q_max = max(1, -(-(low_a - r_max) // b)), (high_a - r_min) // b
    if q_min > q_max:
        return None
    q = rng.randint(q_min, q_max)
    r = rng.randint(max(r_min, low_a - b * q), min(r_max, high_a - b * q))
    return b * q + r, b


def _shared_prefix(d: int, rng: random.Random) -> tuple[int, int]:
    """A prefix of ceil(d/2) digits with no leading zero, and two distinct suffixes of the rest,
    which may start with 0, ordered so that a < b."""
    head = -(-d // 2)
    width = d - head
    prefix = rng.randint(10 ** (head - 1), 10**head - 1)
    first, second = sorted(rng.sample(range(10**width), 2))
    return prefix * 10**width + first, prefix * 10**width + second


def _small_difference(d: int, rng: random.Random) -> tuple[int, int]:
    """b - a uniform from 1 to 9, then a uniform among the values giving both operands d digits."""
    low, high = _span(d)
    gap = rng.randint(1, 9)
    a = rng.randint(low, high - gap)
    return a, a + gap


def _carry_target(family: str, la: int, lb: int, rng: random.Random) -> tuple[int, int]:
    """An addition in `family`, column by column from the ones: each column's digits chosen with
    weight the number of ways to complete the remaining columns, so every member is equally
    likely."""
    columns = max(la, lb)
    a = b = 0
    carry, carried = 0, False
    for column in range(columns):
        choices = []
        for x in _digits(la, column):
            for y in _digits(lb, column):
                out = (x + y + carry) // 10
                if _allowed(family, carry, out):
                    ways = _completions(family, la, lb, column + 1, out, carried or out == 1)
                    if ways:
                        choices.append((ways, x, y, out))
        pick = rng.randrange(sum(ways for ways, *_ in choices))
        for chosen in choices:
            if pick < chosen[0]:
                break
            pick -= chosen[0]
        _, x, y, out = chosen
        a, b = a + x * 10**column, b + y * 10**column
        carry, carried = out, carried or out == 1
    return a, b


def _digits(length: int, column: int) -> range:
    """The digits an operand of `length` may have in `column`: 0 past its end, no leading zero."""
    if column >= length:
        return range(0, 1)
    if column == length - 1 and length > 1:
        return range(1, 10)
    return range(0, 10)


def _allowed(family: str, carry_in: int, carry_out: int) -> bool:
    if family == "full-length-carry":
        return carry_out == 1  # every column carries
    return not (carry_in and carry_out)  # isolated: no two neighbouring columns both carry


@functools.cache
def _completions(family: str, la: int, lb: int, column: int, carry: int, carried: bool) -> int:
    """How many ways columns `column` onwards can be filled, given the carry into it and whether
    any column has carried, so the problem is in `family`."""
    if column == max(la, lb):
        return 1 if carried or family == "full-length-carry" else 0
    total = 0
    for x in _digits(la, column):
        for y in _digits(lb, column):
            out = (x + y + carry) // 10
            if _allowed(family, carry, out):
                total += _completions(family, la, lb, column + 1, out, carried or out == 1)
    return total
