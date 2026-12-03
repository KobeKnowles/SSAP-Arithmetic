"""Subtraction's procedure, designed from the standard written method and addition's conventions.

        x = 0  1  2  3
    y = 2      ·  ·  ·      borrows
    y = 1      4  0  2      a
    y = 0   -        7      b
    y = -1  -  -  -  -
    y = -2     ·  ·  ·      answer

The teacher thinks, then acts, as addition's does. It says its plan, then walks right until it
sees the empty cell after the ones digit. It subtracts column by column, right to left. A column's
top digit is the borrow row's if that cell is filled (only a borrow fills it), else a's; its bottom
digit is b's, 0 where b has none.
Each decision follows the thought that causes it:
- top >= bottom: the comparison ("9>0", "5=5"), "borrow 0", then the difference ("9-0=9"),
  written under the line.
- top < bottom: the comparison ("2<7"), "borrow 1", then a walk left along the top, each cell its
  own semantic step: a 0 can't lend, so it becomes 9 and the walk goes on ("0 can't lend",
  "10-1=9"); the first non-zero digit lends, going down by one ("4 lends", "4-1=3"), each written
  in the borrow row. Then, back at the column, its ten more ("2+10=12") and the difference
  ("12-7=5").
Past a's first digit the next column is empty (the minus column), and the teacher submits.

Every column is written, a 0 included, so the answer keeps any leading zeros: 100 - 1 is 099.
Answers with leading zeros are correct, and a zero written then erased can't be demonstrated: the
teacher judges each cell as the latest checkpoint leaves it, so the erase counts as done before
the zero is written. Nothing is overwritten: a borrow-row cell is written at most once, since a 9
is never below a bottom digit and so never lends again.

After a long borrow, the teacher goes back to the column that borrowed by walking east along a,
then down to its answer cell, so a 3x3 view can follow it.

Everything the teacher uses is read from the grid, never remembered from an earlier step.
The step that lowers the digit lent from records `p.event("borrow", column=..., zeros=...)`, the
zeros the borrow crossed, for the structural labels. The columns are `sub`, which `subtraction`
calls before submitting, so division can subtract each multiple with the same procedure, as
addition's `add` serves multiplication.
"""

from ssap_arithmetic.teachers import Field, P


def subtraction(p: P, borrows: Field, a: Field, b: Field, answer: Field) -> None:
    """Subtract b from a, right to left, borrowing as needed, then submit."""
    p.call(sub, borrows=borrows, a=a, b=b, answer=answer)
    p.submit()


def sub(p: P, borrows: Field, a: Field, b: Field, answer: Field) -> None:
    """Subtract b from a into answer, right to left, without submitting: subtraction's columns,
    which division calls once per quotient digit."""
    changed: set[int] = set()  # columns whose top a borrow changed; it orders reads, nothing more

    def top(column: int, what: str) -> int | None:
        """The column's top digit, or None past a's first digit. Both cells are read, the one
        holding the digit first, so a look names the digit ("next 9", not "next 0")."""
        if column in changed:
            new = _digit(p.read(borrows.digit(column), what=what))
            old = _digit(p.read(a.digit(column), what=what))
        else:
            old = _digit(p.read(a.digit(column), what=what))
            new = _digit(p.read(borrows.digit(column), what=what))
        if old is None:
            return None
        return old if new is None else new

    def bottom(column: int) -> int:
        """The column's bottom digit: b's, or 0 where b has none."""
        return _digit(p.read(b.digit(column))) or 0

    p.plan("sub from right")
    with p.step():  # the plan, said before walking to the end
        pass
    p.read(a.digit(-1), what="end")  # the empty cell after the ones digit
    column = 0
    while True:
        t = top(column, "next")  # past a's first digit too: only a's length would say "end"
        if t is None:  # the minus column: past a's first digit
            break
        u = bottom(column)
        if t < u:
            # Borrow: walk left, each 0 becoming 9, until a digit lends one.
            lender = column + 1
            say: str | None = f"{t}<{u}"  # the comparison, then "borrow 1", at the first step
            while True:
                value = top(lender, "next")
                assert value is not None  # a >= b, so some digit to the left lends
                with p.step(say=say):
                    if say is not None:
                        p.say("borrow 1")
                    if value == 0:
                        p.say("0 can't lend")  # so the walk goes on
                        p.write(borrows.digit(lender), 9, say="10-1=9")
                    else:
                        p.say(f"{value} lends")  # so the walk stops here
                        p.write(borrows.digit(lender), value - 1, say=f"{value}-1={value - 1}")
                        p.event("borrow", column=column, zeros=lender - column - 1)
                changed.add(lender)
                if value:
                    break
                lender, say = lender + 1, None
            # Back to the column, its top ten more.
            p.read(a.digit(column), what="next")  # east along a to the column that borrowed
            p.read(answer.digit(column), what="answer")
            t = top(column, "answer")
            assert t is not None
            u = bottom(column)
            with p.step(say=f"{t}+10={t + 10}"):  # where the ten comes from
                t += 10
                p.write(answer.digit(column), t - u, say=f"{t}-{u}={t - u}")
        else:
            with p.step(say=f"{t}{'>' if t > u else '='}{u}"):  # "9>1", or "5=5"
                p.say("borrow 0")
                p.write(answer.digit(column), t - u, say=f"{t}-{u}={t - u}")
        column += 1


def _digit(character: str | None) -> int | None:
    """A digit's value; None for an empty cell or anything else, such as the minus."""
    return int(character) if character is not None and character.isdigit() else None
