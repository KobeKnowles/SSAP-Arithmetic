"""Addition's procedure.

        x = 0  1  2
    y = 2    ·  ·        carries
    y = 1       4  7     a
    y = 0    +     5     b
    y = -1   -  -  -
    y = -2   ·  ·  ·     answer

The teacher thinks, then acts: every thought is a NoOp of its own, before the actions it is
about. It says its plan, then walks right until it sees the empty cell after the ones digit:
only then does the student know where the rightmost column is. It adds column by column, right
to left, each column one semantic step: the column's sum, with a missing digit as 0 and a carry
in as "+1" ("7+5=12", "4+0+1=5"); the arm to the column's answer cell, and the sum's last digit
written there; then the carry, "carry 1", written over the next column, or "carry 0", and
nothing written. The '+' column ends the operands. A final carry, over the '+', is then brought
down into the answer cell under it ("bring down 1").

Everything the teacher uses is read from the grid, carries included, never remembered from an
earlier step. Each carry is recorded with `p.event("carry", column=...)`, for the structural
labels. The columns are `add`, which `addition` calls before submitting, so multiplication can
add each partial product with the same procedure.
"""

from ssap_arithmetic.teachers import Field, P


def addition(p: P, carries: Field, a: Field, b: Field, answer: Field) -> None:
    """Add a and b, right to left, then submit."""
    p.call(add, carries=carries, a=a, b=b, answer=answer)
    p.submit()


def add(p: P, carries: Field, a: Field, b: Field, answer: Field) -> None:
    """Add a and b into answer, right to left, without submitting: addition's columns, which
    multiplication calls once per partial product."""
    p.plan("add from right")
    with p.step():  # the plan, said before walking to the end
        pass
    p.read(a.digit(-1), what="end")  # the empty cell after the ones digit
    column = 0
    while True:
        x, y = _digit(p.read(a.digit(column))), _digit(p.read(b.digit(column)))
        carry = _digit(p.read(carries.digit(column - 1))) if column else None
        if x is None and y is None:  # the '+' column: past both operands
            break
        total = (x or 0) + (y or 0) + (carry or 0)
        said = f"{x or 0}+{y or 0}" + (f"+{carry}" if carry else "") + f"={total}"
        with p.step(say=said):
            p.write(answer.digit(column), total % 10)
            if total >= 10:
                p.write(carries.digit(column), total // 10, say=f"carry {total // 10}")
                p.event("carry", column=column)
            else:
                p.say("carry 0")
        column += 1
    if carry:
        with p.step():
            p.write(answer.digit(column), carry, say=f"bring down {carry}")


def _digit(character: str | None) -> int | None:
    """A digit's value; None for an empty cell or anything else, such as the '+'."""
    return int(character) if character is not None and character.isdigit() else None
