"""Arithmetic problems.

A problem is an operation and two non-negative integer operands, a and b, kept in order:

    problem("+", 47, 35)  ->  Instance(id="add-47-35", inputs={"operation": "+", "a": 47, "b": 35},
                                       reference=82, descriptors={"lengths": (2, 2), "L": 2},
                                       equivalence_key=("+", 35, 47))

- **Valid inputs**: subtraction needs a ≥ b; division needs b > 0, and includes a < b.
- **The reference** is the exact result: a + b, a - b, ab, or (q, r) with a = bq + r and
  0 ≤ r < b.
- **The source key** is the operation and the operands sorted numerically, so reversed operands
  are one source. The id keeps their order.
- **len(n)** is the number of decimal digits, with len(0) = 1, and L = max(len(a), len(b)).
  Division also records the divisor's length.

A problem's descriptors hold no structural families: a bundle's `families` gives them from its
procedure, and the collections' samplers add families.py's to what they draw (sampling.py).
"""

import random
from typing import Any

from ssapling.tasks import Instance

OPERATIONS = ("+", "-", "*", "/")
NAMES = {"+": "add", "-": "sub", "*": "mul", "/": "div"}


def length(n: int) -> int:
    """len(n): the number of decimal digits of a non-negative integer, with len(0) = 1."""
    return len(str(n))


def problem(operation: str, a: int, b: int) -> Instance:
    """The problem `a operation b`, as an instance.

    Raises:
        ValueError: An unknown operation, an operand that isn't a non-negative integer, a - b
            below zero, or division by zero; the message names the rule.
    """
    _check(operation, a, b)
    descriptors: dict[str, Any] = {
        "lengths": (length(a), length(b)),
        "L": max(length(a), length(b)),
    }
    if operation == "/":
        descriptors["divisor_length"] = length(b)
    return Instance(
        id=f"{NAMES[operation]}-{a}-{b}",
        inputs={"operation": operation, "a": a, "b": b},
        reference=reference(operation, a, b),
        descriptors=descriptors,
        equivalence_key=(operation, min(a, b), max(a, b)),
    )


def reference(operation: str, a: int, b: int) -> int | tuple[int, int]:
    """The exact result of a valid problem: (quotient, remainder) for division."""
    if operation == "+":
        return a + b
    if operation == "-":
        return a - b
    if operation == "*":
        return a * b
    return divmod(a, b)


def generate(
    operation: str, lengths: tuple[int, int], seed: int, digits: str | None = None
) -> Instance:
    """A problem drawn uniformly from the valid problems whose operands have exactly `lengths`
    digits: each operand uniform at its length, redrawing both until the pair is valid.

    With `digits`, each digit is drawn from that string instead, so a repeated digit is drawn
    more often ("00019": 0 two times in five), and an operand of two or more digits starts with
    one of its non-zero characters.

    Raises:
        ValueError: No valid problem has these lengths (subtraction with len(a) < len(b)), or
            `digits` has no non-zero digit to start an operand of two or more digits, or to make
            a divisor, which is never 0.
    """
    (la, lb) = lengths
    low_a, high_a = _span(la)
    low_b, high_b = _span(lb)
    if operation == "-" and high_a < low_b:
        raise ValueError(f"subtraction has no problem at lengths {(la, lb)}: a would be below b")
    starts = "".join(d for d in digits or "" if d != "0")
    if digits is not None and not starts and max(la, lb) > 1:
        raise ValueError(f"digits {digits!r} have no non-zero digit to start a longer operand")
    if digits is not None and not starts and operation == "/":
        raise ValueError(f"digits {digits!r} have no non-zero digit to make a divisor")
    rng = random.Random(seed)
    while True:
        if digits is None:
            a, b = rng.randint(low_a, high_a), rng.randint(low_b, high_b)
        else:
            a, b = _drawn(la, digits, starts, rng), _drawn(lb, digits, starts, rng)
        if (operation != "-" or a >= b) and (operation != "/" or b > 0):
            return problem(operation, a, b)


def _drawn(n: int, digits: str, starts: str, rng: random.Random) -> int:
    """An n-digit number, each digit from `digits`, the first from `starts` unless n is 1."""
    first = rng.choice(digits if n == 1 else starts)
    return int(first + "".join(rng.choice(digits) for _ in range(n - 1)))


def _span(digits: int) -> tuple[int, int]:
    """The smallest and largest integers with exactly `digits` digits (0 has one)."""
    if digits < 1:
        raise ValueError(f"an operand has at least one digit; got {digits}")
    return (0 if digits == 1 else 10 ** (digits - 1)), 10**digits - 1


def _check(operation: str, a: Any, b: Any) -> None:
    if operation not in OPERATIONS:
        raise ValueError(f"the operations are {', '.join(OPERATIONS)}; got {operation!r}")
    for operand in (a, b):
        if isinstance(operand, bool) or not isinstance(operand, int) or operand < 0:
            raise ValueError(f"operands are non-negative integers; got a={a!r}, b={b!r}")
    if operation == "-" and a < b:
        raise ValueError(f"subtraction needs a ≥ b; got {a} - {b}")
    if operation == "/" and b == 0:
        raise ValueError(f"division needs b > 0; got {a} / {b}")
