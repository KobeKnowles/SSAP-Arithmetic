"""Multiplication's procedure.

        47 * 26, just before the second digit's addition
        x = 0  1  2  3  4
    y = 2          ·  ·      carries: the multiplication's, over a's digits
    y = 1             4  7   a
    y = 0   *         2  6   b
    y = -1            ^  ^   marks: one under each digit of b once used
    y = -2  -  -  -  -  -    the line
    y = -3     ·  ·  ·  ·    answer: the running total (empty while it is moved down)
    y = -4     ·  ·  ·       the addition's carries
    y = -5     ·  9  4  0    the partial product, its zero first
    y = -6  ·  +  2  8  2    the running total, moved down, and the +
    y = -7  ·  -  -  -  -    the addition's line
    y = -8     ·  ·  ·  ·    the addition's sum

The teacher thinks, then acts. For each digit of b, right to left, it finds the digit (past b's
ones column, then along the marks to the first unmarked digit), and:
- a 0 with a digit to its left is skipped and marked;
- otherwise it marks the digit and forms the partial product: its zeros first ("shift 1"), then a's
  digits right to left, each one semantic step. At the top, with a's digit, the carry over it and
  b's digit in view, the product ("7*6=42") and the carry in ("24+4=28"); then down by the mark to
  the row being written, the digit written; then back up, the carry used erased and the new one
  written over a's next digit, 0 included ("carry 0"), as that carry marks a's next digit;
- the first partial product goes straight into the answer row. Each later one goes into the
  partial-product row and is added to the running total in a separate addition below: the `+`
  and the line drawn, the running total moved down, addition's own `add`, the sum moved up into
  the answer row, then the addition erased column by column.

What the student must see (nothing carries over from one semantic step to the next): every trip
between a and the row being written goes by the mark under b's digit, the only place the partial
product's shift shows; every row's end is found by seeing the empty cell past it; every write
lands in an empty cell (a write that changes nothing counts as done before it happens); and each
loop's step ends by looking at its next cell, so the next step can be decided from the view, as a
3x3 view under U0 needs. A column's thought comes before the look down.

Each carry while forming a partial product records `p.event("carry", column=...)`; addition's
carries come through `add`. The bundle tells them apart by the procedure each step was called
through, for the structural labels.
"""

from ssap_arithmetic.teachers import Field, P, Place

from ..addition.procedure import add


def multiplication(
    p: P,
    carries: Field,
    a: Field,
    b: Field,
    marks: Field,
    answer: Field,
    addcarry: Field,
    partial: Field,
    total: Field,
    addline: Field,
    sum: Field,
) -> None:
    """Multiply a by b, one digit of b at a time, adding each partial product to the running
    total in the answer row, then submit."""
    p.plan("mul from right")
    with p.step():  # the plan, said before walking to the end
        pass
    p.read(b.digit(-1), what="end")
    place = 0
    while True:
        # Past b's ones column (known by the empty cell beyond), then along the marks.
        p.read(marks.digit(-1), what="end")
        p.read(marks.digit(0), what="next")
        first = p.read(answer.digit(0)) is None  # no running total yet, seen from the ones column
        p.read(marks.digit(place), what="next")
        d = _digit(p.read(b.digit(place), what="next"))
        if d is None:  # past b's first digit
            break
        if d == 0 and _digit(p.read(b.digit(place + 1), what="next")) is not None:
            with p.step(say="0 skip"):
                p.write(marks.digit(place), "^")
            place += 1
            continue
        target = answer if first else partial
        # The row above the zeros shows where the ones column is: the line in the first round,
        # the running total after.
        above: Field | _LineOver = _LineOver(answer) if first else answer
        n = _partial_product(p, carries, a, b, marks, d, place, target, above, partial)
        if not first:
            _set_up(p, partial, total, addline, answer, n)
            p.call(add, carries=addcarry, a=partial, b=total, answer=sum)
            end = _move_up(p, sum, answer)
            _clear(p, addcarry, partial, total, addline, end)
        place += 1
    p.submit()


def _partial_product(
    p: P,
    carries: Field,
    a: Field,
    b: Field,
    marks: Field,
    d: int,
    place: int,
    target: Field,
    above: "Field | _LineOver",
    partial: Field,
) -> int:
    """a times the digit d, shifted by place, into target; returns how many digits it wrote."""
    with p.step(say=f"times {d}"):
        p.write(marks.digit(place), "^")
        if place:
            p.write(target.digit(place - 1), 0, say=f"shift {place}")
    z = place - 1
    while z >= 0:  # right to the ones column, seen above: a digit there, nothing beyond
        p.read(above.digit(z))
        p.read(above.digit(z - 1))
        if z == 0:
            break
        with p.step():
            p.write(target.digit(z - 1), 0)
        z -= 1
    mark = place  # the column of b's digit, under which its mark is
    k = 0
    while True:
        # At the top: a's digit and the carry over it.
        x = _digit(p.read(a.digit(k)))
        c = _digit(p.read(carries.digit(k - 1))) if k else None
        beyond = mark + 1 if k <= mark else mark  # the leftmost mark, seen from column k
        if x is None:  # past a's first digit: the last carry, 0 included, is over this column
            if c:
                with p.step(say=f"bring down {c}"):
                    p.erase(carries.digit(k - 1))  # here, at the top; then by the mark, down
                    p.read(marks.digit(k))
                    p.read(marks.digit(beyond))
                    _down(p, partial, target, k, place)
                    p.write(target.digit(k + place), c)
                p.read(partial.digit(k + place))  # is there a partial product to add?
                return k + place + 1
            with p.step(say="no carry"):
                p.erase(carries.digit(k - 1))
            p.read(marks.digit(k))  # back down by the mark
            p.read(marks.digit(beyond))
            p.read(partial.digit(place - 1))  # is there a partial product to add?
            return k + place
        # Straight down to the marks row, then along it to b's digit.
        p.read(marks.digit(k))
        p.read(marks.digit(beyond))
        digit = _digit(p.read(b.digit(place)))  # read again: nothing carries over between steps
        assert digit is not None  # the digit marked at the round's start
        product = x * digit
        t = product + (c or 0)
        with p.step(say=f"{x}*{digit}={product}"):  # thought at the top, then the look down
            if c:
                p.say(f"{product}+{c}={t}")
            _down(p, partial, target, k, place)
            p.write(target.digit(k + place), t % 10)
            if c is not None:
                p.erase(carries.digit(k - 1))  # the carry used, then the new one beside it
            p.write(carries.digit(k), t // 10, say=f"carry {t // 10}")  # 0 included
            if t >= 10:
                p.event("carry", column=k)
        k += 1


def _down(p: P, partial: Field, target: Field, k: int, place: int) -> None:
    """From the leftmost mark, straight down (the partial-product row there shows which row is
    being written: this round's zero, or empty in the first round), then left along the row to
    its first empty cell."""
    p.read(partial.digit(place - 1))
    p.read(target.digit(place))
    p.read(target.digit(k + place))


def _set_up(p: P, partial: Field, total: Field, addline: Field, answer: Field, n: int) -> None:
    """The + one left of the partial product, a row down; the line under, from the + to the ones
    column; and the running total moved down into the + row."""
    p.read(partial.digit(n))  # the empty cell past the partial product's first digit
    with p.step(say="draw plus"):
        p.write(total.digit(n), "+")
    k = n
    while True:
        with p.step(say="draw line" if k == n else None):
            p.write(addline.digit(k), "-")
            more = p.read(partial.digit(k - 1)) is not None  # each step ends seeing what's next
        if not more:
            break
        k -= 1
    p.plan("move down")
    p.read(answer.digit(-1), what="end")
    k = 0
    v = _digit(p.read(answer.digit(k)))
    while v is not None:
        with p.step(say=f"move {v}"):
            p.write(total.digit(k), v)
            p.erase(answer.digit(k))
            v = _digit(p.read(answer.digit(k + 1)))  # each step ends seeing what comes next
        k += 1


def _move_up(p: P, sum: Field, answer: Field) -> int:
    """The sum moved up into the answer row, digit by digit; returns its length."""
    p.plan("move up")
    p.read(sum.digit(-1), what="end")
    k = 0
    s = _digit(p.read(sum.digit(k)))
    while s is not None:
        with p.step(say=f"move {s}"):
            p.write(answer.digit(k), s)
            p.erase(sum.digit(k))
            s = _digit(p.read(sum.digit(k + 1)))  # each step ends seeing what comes next
        k += 1
    return k


def _clear(p: P, addcarry: Field, partial: Field, total: Field, addline: Field, end: int) -> None:
    """The addition erased column by column, left to right, from the + to the ones column."""
    p.plan("clear sum")
    # The line's left end, under the +: beside where the sum's first digit was, or under it.
    k = end if p.read(addline.digit(end)) is not None else end - 1
    p.read(addline.digit(k + 1))
    while True:
        column = (addcarry.digit(k - 1), partial.digit(k), total.digit(k), addline.digit(k))
        cells = [cell for cell in column if p.read(cell) is not None]
        with p.step():
            for cell in cells:
                p.erase(cell)
            more = p.read(addline.digit(k - 1)) is not None  # each step ends seeing what's next
        if not more:
            break
        k -= 1


class _LineOver:
    """The main line, one row over the answer row, as a field: `digit(z)` is the cell over the
    answer's digit z. The line ends at the ones column, as the running total does."""

    def __init__(self, answer: Field) -> None:
        self._answer = answer

    def digit(self, z: int) -> Place:
        x, y, _ = self._answer.digit(z)
        return Place(x, y + 1)


def _digit(character: str | None) -> int | None:
    """A digit's value; None for an empty cell or anything else, such as the `*` or `+`."""
    return int(character) if character is not None and character.isdigit() else None
