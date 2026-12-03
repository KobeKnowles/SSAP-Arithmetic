"""Division's procedure: long division, with a table of the multiples of b.

        987 / 32, digit 2 compared ('.' an empty cell of a field)
          x = -2 -1  0  1  2  3  4  5  6  7  8  9
    y =   2           0  .  .        .  .  .        quotient; the addition's carries
    y =   1           -  -  -           .  .  .     the line; the addition's top
    y =   0  3  2  )  9  8  7  >     +     3  2     b ) a; a ? b; the +, b
    y =  -1                          -  -  -  -     the addition's line
    y =  -2                          .  .  .  .     the addition's sum
    y =  -3           .  .  .     0           0     borrows; label 0; m0 = 0
    y =  -4           .  9  8     1  >     3  2     v; label 1; v ? m1; m1 = b
    y =  -5        -  .  .  .     2  >  .  6  4     s; m2
    y =  -6        -  -  -  -     3  >  .  9  6     the subtraction's line; m3
    y =  -7        r  .  .  .     4  <  1  2  8     r; m4
    ...                                             down to m9

The teacher thinks, then acts. It says its plan, then compares a with b: west
along b to the empty cell before its first digit, then east along a as far as b is long, mirrored
across the bracket; a digit there means a is longer. Place by place from the left, a missing digit
as 0 ("1>0", "4=4", "5<7"), and the result written right of a. When a < b, one checkpoint writes
q = 0 and copies a into r. Otherwise, for each digit of a, left to right:
- bring down ("bring down 7"): after the first digit, east along v to its first empty cell (its
  ones cell, r having moved up one column left), straight up to the quotient and west along it
  to its last digit; the digit of a under the next cell copied into v's ones cell;
- compare v with m1, m2, ... in turn, each comparison one semantic step: both numbers read to
  their ones digit (every multiple starts in the same column, so a digit's place shows only from
  the ones end), then place by place from the left over the longer ("9=9", "8>6"), and its mark:
  '>' or '=' fits, '<' doesn't. The step ends looking at the next multiple's ones digit: a
  multiple not yet formed is formed first: "copy m3" into the addition's top, in one step;
  addition's own `add`; "clear", the top and carries erased; "move down", the sum moved into its
  row digit by digit;
- the quotient digit ("digit 3"): the label beside the row above the first '<' (m9's if none),
  up the label column and west along the quotient;
- s ("copy m3"): that row copied into s in one step; "clear marks";
- subtraction's own columns (`sub`), r = v - s;
- "clear": v, s and the borrows erased from v's first digit to the ones column; straight up, the
  quotient full: Submit. Else "move up": r moved into v one column left, from its ones digit,
  its first digit dropped when r fills the work area ("0 drops", always a 0, as r < b).

What the student must see (nothing carries from one semantic step to the next): each step
ends where the state that decides the next one shows (the copies are single steps so they end at
the addition; the addition is cleared before its sum moves; r's moves look one cell beyond, at
the 'r' beside its first digit); each row is read from the empty cell or mark before it, never
from a field's edge, which is out of view with a long b; every write lands in an empty cell (a
write that changes nothing counts as done before it happens), and nothing is written then erased
with nothing between. A step of thoughts leaves nothing on the grid, so a ? b is written down for
the next step to see under U0.

Each quotient digit records `p.event("digit", value=d, exact=...)`, exact when that digit leaves
no remainder; the bundle's structural labels come from them.
"""

from ssap_arithmetic.teachers import Field, P, Place

from ..addition.procedure import add
from ..subtraction.procedure import sub


def division(
    p: P,
    quotient: Field,
    b: Field,
    a: Field,
    ab: Field,
    borrows: Field,
    v: Field,
    s: Field,
    remainder: Field,
    addcarry: Field,
    top: Field,
    addb: Field,
    sum: Field,
    **table: Field,
) -> None:
    """a divided by b: a against b, then the quotient digit by digit, then submit."""
    # One name for every row of the table and every mark, so a look or a walk never names one the
    # student can't see yet ("to m4" and "to m5" look alike).
    m: dict[int, _Named] = {0: _Zero(table["m1"])}
    m |= {k: _Named(table[f"m{k}"], "multiple") for k in range(1, 10)}
    marks = {k: _Named(table[f"vs{k}"], "mark") for k in range(1, 10)}
    p.plan("div from left")
    with p.step():  # the plan
        pass
    if _less_than_b(p, a, b, ab):
        _a_below_b(p, quotient, a, remainder)
        p.submit()
        return
    place = len(a) - 1  # the digit of a being brought down
    n = 0  # v's digits before the bring-down: the procedure's count, which the student sees
    _bring_down(p, quotient, a, v, place, n)
    n += 1
    while True:
        k = 1
        signs = {}
        while True:
            if k > 1 and p.read(m[k].digit(0)) is None:  # not formed yet
                _form(p, m, k, addcarry, top, addb, sum)
            sign, xs = _versus(p, v, m, marks, k, n)
            signs[k] = sign
            if sign == "<" or k == 9:
                break
            k += 1
        d = k - 1 if sign == "<" else 9
        exact = signs[d] == "=" if d else not any(xs)  # v = m_d: this digit leaves r = 0
        _quotient_digit(p, quotient, marks, k, d, place, exact)
        _copy_s(p, m[d], s, marks, k, d)
        _clear_marks(p, marks, k)
        p.call(sub, borrows=borrows, a=v, b=s, answer=remainder)
        _clear_work(p, borrows, v, s, n)
        if p.read(quotient.digit(0), what="next") is not None:  # straight up: the quotient full
            break
        n = _move_up(p, remainder, v)
        place -= 1
        _bring_down(p, quotient, a, v, place, n)
        n += 1
    p.submit()


def _less_than_b(p: P, a: Field, b: Field, ab: Field) -> bool:
    """a against b, place by place from the left, aligned on the ones digit; the result written
    right of a, so the next step can see it. Whether a < b.

    West along b to the empty cell before its first digit, then east along a as far as b's
    length mirrored: a's digit len(b) + 1 cells right of the bracket, if any, shows a is longer
    (its first digit against b's missing 0), without walking to a's end."""
    # Each row's looks share one name, its end's too: only its length would say "end".
    p.read(b.digit(len(b)), what="b")
    ys = [_value(p.read(b.digit(i), what="b")) for i in range(len(b) - 1, -1, -1)]
    seen = min(len(a), len(b) + 1)  # a's cells from the bracket, or to its end
    xs = [_value(p.read(a.digit(len(a) - 1 - j), what="a")) for j in range(seen)]
    if len(a) <= len(b):
        p.read(a.digit(-1), what="a")  # a's end, at or before b's length mirrored
    if len(a) > len(b):
        pairs = [(xs[0], 0)]  # a's first digit against b's missing 0
    else:
        xs = [0] * (len(b) - len(a)) + xs
        pairs = list(zip(xs, ys, strict=True))
    thoughts = []
    for x, y in pairs:
        thoughts.append(f"{x}{_sign(x, y)}{y}")
        if x != y:
            break
    x, y = pairs[len(thoughts) - 1]
    with p.step(say=thoughts[0]):
        for said in thoughts[1:]:
            p.say(said)
        p.write(ab.digit(0), _sign(x, y))
    return x < y


def _a_below_b(p: P, quotient: Field, a: Field, remainder: Field) -> None:
    """q = 0 and r = a, one checkpoint; a read from the bracket before it."""
    p.read(a.digit(len(a)), what="a")
    digits = [p.read(a.digit(i), what="a") for i in range(len(a) - 1, -1, -1)]
    p.read(quotient.digit(0))  # where q's 0 goes, over a's ones digit
    with p.step(say="a<b"):
        p.write(quotient.digit(0), 0, say="digit 0")
        for i, digit in zip(range(len(a) - 1, -1, -1), digits, strict=True):
            assert digit is not None  # a's own digits
            p.write(remainder.digit(i), digit)
        p.event("digit", value=0, exact=all(digit == "0" for digit in digits))


def _bring_down(p: P, quotient: Field, a: Field, v: Field, place: int, n: int) -> None:
    """The digit of a under the quotient's first empty cell into v's ones cell. After the first
    digit: east along v from the empty cell before its first digit to its first empty cell (its
    ones cell), then straight up to the quotient; then west along the quotient to its last digit
    (or past its start), and down to a."""
    if n:  # r moved up one column left: v's digits are v.digit(1) to v.digit(n)
        for i in range(n + 1, -1, -1):
            p.read(v.digit(i), what="v")
    for i in range(place + 2):  # the quotient from its ones cell west: empty, then a digit or past
        p.read(quotient.digit(i), what="next")
    digit = _digit(p.read(a.digit(place), what="next"))
    assert digit is not None  # the digit under the quotient's first empty cell
    with p.step(say=f"bring down {digit}"):
        p.write(v.digit(0), digit)


def _versus(
    p: P, v: Field, m: dict[int, "_Named"], marks: dict[int, "_Named"], k: int, n: int
) -> tuple[str, list[int]]:
    """v against m_k, place by place from the left over the longer of the two, a missing digit
    as 0: one semantic step, ending with its mark and, unless it is the last, a look at the next
    multiple's ones digit (formed or not decides what comes next). Returns the mark and v's
    digits."""
    mk = m[k]
    xs = [_value(p.read(v.digit(i), what="v")) for i in range(n, -1, -1)][1:]  # v.digit(n) empty
    p.read(marks[1].digit(0), what="mark")  # east along v's row to the mark column,
    p.read(marks[k].digit(0), what="mark")  # then down it to its first empty cell
    # m_k along its row, from the cell beside the mark to the empty cell past its ones digit:
    # only then is each digit's place known (every multiple starts in the same column).
    cells = [p.read(mk.digit(i)) for i in range(len(v) - 1, -2, -1)][:-1]
    lm = len(cells) - next(j for j, c in enumerate(cells) if _digit(c) is not None)
    places = max(n, lm)
    xs = [0] * (places - n) + xs
    ys = [_value(c) for c in cells][len(cells) - places :]
    place = places - 1
    x, y = xs[0], ys[0]
    with p.step(say=f"{x}{_sign(x, y)}{y}"):
        while x == y and place > 0:
            place -= 1
            x, y = xs[places - 1 - place], ys[places - 1 - place]
            p.say(f"{x}{_sign(x, y)}{y}")
        sign = _sign(x, y)
        p.write(marks[k].digit(0), sign)
        if sign != "<" and k < 9:
            p.read(m[k + 1].digit(0))  # formed or not decides what comes next
    return sign, xs


def _form(
    p: P,
    m: dict[int, "_Named"],
    k: int,
    addcarry: Field,
    top: Field,
    addb: Field,
    sum: Field,
) -> None:
    """m_k = m_(k-1) + b: m_(k-1) copied into the addition's top, addition's `add`, the top and
    carries cleared, and the sum moved down into m_k's row."""
    above, row = m[k - 1], m[k]
    # One step: the multiple read along its row, then written into the top, so the step ends at
    # the addition, where "top filled, sum empty" shows that adding comes next.
    p.plan(f"form m{k}")
    digits = _number(p, above)
    with p.step(say=f"copy m{k - 1}"):
        for i, copied in enumerate(digits):
            p.write(top.digit(i), copied)
    p.call(add, carries=addcarry, a=top, b=addb, answer=sum)
    # The top and the carries cleared while the sum is still there, so each state shows: top
    # and sum (clear next), the sum alone (move next).
    p.plan("clear")
    i = len(top)
    p.read(top.digit(i), what="top")  # the cell over the +
    while i > 0:
        i -= 1
        cells = [c for c in (addcarry.digit(i - 1), top.digit(i)) if p.read(c) is not None]
        if not cells:
            continue
        with p.step():
            for cell in cells:
                p.erase(cell)
            p.read(top.digit(i - 1), what="top")  # each step ends seeing the next column
    p.plan("move down")
    i = 0
    digit = _digit(p.read(sum.digit(i), what="sum"))
    while digit is not None:
        with p.step(say=f"move {digit}"):
            p.write(row.digit(i), digit)
            p.erase(sum.digit(i))
            digit = _digit(p.read(sum.digit(i + 1), what="sum"))
        i += 1


def _quotient_digit(
    p: P, quotient: Field, marks: dict[int, "_Named"], k: int, d: int, place: int, exact: bool
) -> None:
    """The label beside the row above the first '<' (m9's if none), written into the quotient's
    first empty cell: up the label column, then west along the quotient."""
    p.read(marks[k].digit(0), what="mark")
    x, y, _ = marks[max(d, 1)].digit(0)  # the label, left of the row's mark (m0's, over m1's)
    p.read(Place(x - 1, y + (1 if d == 0 else 0)), what="label")
    for i in range(place + 2):
        p.read(quotient.digit(i), what="next")
    with p.step(say=f"digit {d}"):
        p.write(quotient.digit(place), d)
        p.event("digit", value=d, exact=exact)


def _copy_s(p: P, md: "_Named", s: Field, marks: dict[int, "_Named"], k: int, d: int) -> None:
    """m_d, the row above the first '<' (m9 if none), copied into s in one step."""
    p.read(marks[k].digit(0), what="mark")  # the last mark written: '<', or m9's
    digits = _number(p, md)
    with p.step(say=f"copy m{d}"):
        for i, digit in enumerate(digits):
            p.write(s.digit(i), digit)


def _number(p: P, row: "_Named") -> list[str]:
    """A number's digits, ones first, read along its row from the empty cell past its ones
    digit to the cell before its first (a mark, or empty)."""
    p.read(row.digit(-1))
    digits = []
    i = 0
    while (digit := _digit(p.read(row.digit(i)))) is not None:
        digits.append(digit)
        i += 1
    return digits


def _clear_marks(p: P, marks: dict[int, "_Named"], k: int) -> None:
    """The marks erased, top to bottom, each step ending at the next."""
    p.plan("clear marks")
    for j in range(1, k + 1):
        p.read(marks[j].digit(0), what="mark")
        with p.step():
            p.erase(marks[j].digit(0))
            if j < k:
                p.read(marks[j + 1].digit(0), what="mark")


def _clear_work(p: P, borrows: Field, v: Field, s: Field, n: int) -> None:
    """v, s and the borrows erased, column by column from v's first digit (where the subtraction
    ended) to the ones column."""
    p.plan("clear")
    i = n
    while i > 0:
        i -= 1
        cells = [c for c in (borrows.digit(i), v.digit(i), s.digit(i)) if p.read(c) is not None]
        if not cells:
            continue
        with p.step():
            for cell in cells:
                p.erase(cell)
            p.read(v.digit(i - 1), what="v")  # each step ends seeing the next column


def _move_up(p: P, remainder: Field, v: Field) -> int:
    """r moved up into v, one column left, from its ones digit (straight down from the
    quotient's ones cell); its first digit, a 0 when r fills the work area (the 'r' beside it),
    dropped. Returns how many digits v then holds."""
    p.plan("move up")
    i = 0
    digit = _digit(p.read(remainder.digit(i), what="r"))
    while digit is not None:
        if i == len(remainder) - 1:  # the 'r' beside it: no room above
            with p.step(say="0 drops"):
                p.erase(remainder.digit(i))
            break
        with p.step(say=f"move {digit}"):
            p.write(v.digit(i + 1), digit)
            p.erase(remainder.digit(i))
            digit = _digit(p.read(remainder.digit(i + 1), what="r"))
            if digit is not None:  # and beside it: the 'r' (no room above) or not
                p.read(remainder.digit(i + 2), what="r")
        i += 1
    return i


class _Named:
    """A field whose cells are named `name` in looks and walks."""

    def __init__(self, field: Field, name: str) -> None:
        self._field, self._name = field, name

    def digit(self, i: int) -> Place:
        x, y, _ = self._field.digit(i)
        return Place(x, y, self._name)


class _Zero(_Named):
    """m0, the mark '0' over m1's ones digit, as a row of the table."""

    def __init__(self, m1: Field) -> None:
        super().__init__(m1, "multiple")

    def digit(self, i: int) -> Place:
        x, y, name = super().digit(i)
        return Place(x, y + 1, name)


def _sign(x: int, y: int) -> str:
    return "<" if x < y else ">" if x > y else "="


def _value(character: str | None) -> int:
    """A place's digit, 0 for an empty cell."""
    return int(character) if character is not None and character.isdigit() else 0


def _digit(character: str | None) -> str | None:
    """The character if it is a digit, else None (an empty cell, or a mark beside a number)."""
    return character if character is not None and character.isdigit() else None
