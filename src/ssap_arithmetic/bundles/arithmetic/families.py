"""The structural families, worked out from the digits alone.

This is the paper's table of structural families, written as code to be read beside it. Each
function states the definition it implements, and does the arithmetic the way the definition
describes: column by column, ones first, using the digits present at each step.

It is the independent check on the procedures. A bundle's labels come from its procedure's events
(`p.event`), and must equal these on every small problem and on random large ones. Families may
overlap, and some valid problems belong to none.

Digits are lists, ones digit first: `digits(407) == [7, 0, 4]`.

Each operation's families:
- addition: isolated-carry and full-length-carry, with the carry-chain length;
- subtraction: borrowing-without-crossing-zero and borrowing-through-zero;
- multiplication: partial-product-carry and running-total-carry;
- division: zero-quotient, internal-quotient-zero, trailing-quotient-zero and
  positive-quotient-zero-remainder.
"""

from collections.abc import Callable


def digits(n: int) -> list[int]:
    """The decimal digits of a non-negative integer, ones digit first."""
    return [int(digit) for digit in reversed(str(n))]


def _digit(column_digits: list[int], column: int) -> int:
    """The digit in a column, or 0 past the number: missing digits are treated as zero."""
    return column_digits[column] if column < len(column_digits) else 0


# Addition


def carries(a: int, b: int) -> list[bool]:
    """Whether each operand column of a + b produces an outgoing carry, ones column first.

    Operand columns are aligned by decimal place, from the units column to the highest occupied
    column of either operand; missing digits are treated as zero.

    So 99 + 99 has two columns, both carrying: [True, True]. The final carry makes the answer's
    hundreds digit, but it isn't an operand column.
    """
    top, bottom = digits(a), digits(b)
    columns = max(len(top), len(bottom))
    carried = []
    carry = 0
    for column in range(columns):
        total = _digit(top, column) + _digit(bottom, column) + carry
        carry = total // 10
        carried.append(carry > 0)
    return carried


def carry_chain_length(a: int, b: int) -> int:
    """The longest run of consecutive operand columns that carry.

    Carry-chain length is the greatest number of consecutive operand columns producing an
    outgoing carry, or zero if none does.
    """
    longest = run = 0
    for carried in carries(a, b):
        run = run + 1 if carried else 0
        longest = max(longest, run)
    return longest


def isolated_carry(a: int, b: int) -> bool:
    """The isolated-carry family has carry-chain length one and may contain several
    non-adjacent carries."""
    return carry_chain_length(a, b) == 1


def full_length_carry(a: int, b: int) -> bool:
    """The full-length-carry family contains problems with a chain spanning every aligned operand
    column, with at least two such columns. For example, 99+99=198 has a full-length carry chain
    of length two: both the units and tens columns produce a carry."""
    carried = carries(a, b)
    return len(carried) >= 2 and all(carried)


# Subtraction


def borrows(a: int, b: int) -> list[int]:
    """Each borrow of a - b, ones column first, as how many zeros it crosses to reach the digit
    it takes from: 0 for the column immediately to the left.

    The borrowing is the standard written method's: if the current minuend digit is smaller than
    the aligned subtrahend digit, find the nearest non-zero digit to the left, reduce it by one,
    replace intervening zeros by nines, and add ten to the current digit. The minuend's digits
    change as it goes, because the conditions use the digits present when each borrow occurs,
    including changes made by earlier borrowing.

    Since a >= b, a column that must borrow always has a non-zero digit somewhere to its left.
    """
    top, bottom = digits(a), digits(b)
    crossed = []
    for column in range(len(top)):
        if top[column] < _digit(bottom, column):
            source = column + 1
            while top[source] == 0:  # the nearest non-zero digit to the left
                source += 1
            crossed.append(source - column - 1)  # the zeros between it and this column
            top[source] -= 1
            for zero in range(column + 1, source):
                top[zero] = 9
            top[column] += 10
    return crossed


def borrowing_without_crossing_zero(a: int, b: int) -> bool:
    """The borrowing without crossing zero family contains problems with at least one borrow,
    all taken from the immediately adjacent column to the left."""
    crossed = borrows(a, b)
    return len(crossed) > 0 and all(zeros == 0 for zeros in crossed)


def borrowing_through_zero(a: int, b: int) -> bool:
    """The borrowing through zero family contains problems with at least one borrow taken from a
    non-zero digit farther to the left, across one or more intervening zeros."""
    return any(zeros > 0 for zeros in borrows(a, b))


# Multiplication


def partial_product_carry(a: int, b: int) -> bool:
    """The partial-product carry family contains problems with at least one non-zero carry while
    forming a partial product.

    A partial product is formed as the standard written method forms it: for one digit of the
    multiplier b, multiply that digit by every digit of a, including the carry from the previous
    column; write each units digit and carry the remaining tens; append a non-zero final carry.
    So the carry out of the last digit counts too: 5 x 5 = 25 carries 2.
    """
    for multiplier_digit in digits(b):
        carry = 0
        for digit in digits(a):
            carry = (digit * multiplier_digit + carry) // 10
            if carry > 0:
                return True
    return False


def running_total_carry(a: int, b: int) -> bool:
    """The running-total carry family contains problems with at least one carry while adding a
    partial product to the running total.

    The running total starts at zero. Each digit of b, ones first, gives a partial product,
    shifted by that digit's place (a partial product corresponds to one digit of the multiplier
    b, with its alignment determined by that digit's decimal place), which is added using the
    same addition procedure as standalone addition. A zero digit's partial product is zero, and
    still added, not omitted, though it never carries.
    """
    total = 0
    for place, multiplier_digit in enumerate(digits(b)):
        partial = a * multiplier_digit * 10**place
        if any(carries(total, partial)):
            return True
        total += partial
    return False


# Division


def zero_quotient(a: int, b: int) -> bool:
    """For dividend a and divisor b>0, let q and r satisfy a=bq+r, with 0<=r<b. The
    zero-quotient family has q=0, equivalently a<b."""
    quotient, _ = divmod(a, b)
    return quotient == 0


def internal_quotient_zero(a: int, b: int) -> bool:
    """For positive quotients, digit positions refer to the decimal representation without
    leading zeros. The internal-quotient-zero family contains problems whose quotient has at least
    one zero between its first and last non-zero digits."""
    quotient, _ = divmod(a, b)
    between = str(quotient).strip("0")  # from the first non-zero digit to the last
    return quotient > 0 and "0" in between


def trailing_quotient_zero(a: int, b: int) -> bool:
    """The trailing-quotient-zero family contains problems whose quotient ends in at least one
    zero. For a positive quotient: a zero quotient is zero-quotient instead."""
    quotient, _ = divmod(a, b)
    return quotient > 0 and str(quotient).endswith("0")


def positive_quotient_zero_remainder(a: int, b: int) -> bool:
    """Positive quotients with zero remainder, where q>0 and r=0. The condition concerns the
    final remainder, not an intermediate partial remainder."""
    quotient, remainder = divmod(a, b)
    return quotient > 0 and remainder == 0


# Each operation's families, in the paper's order

FAMILIES: dict[str, tuple[tuple[str, Callable[[int, int], bool]], ...]] = {
    "+": (
        ("isolated-carry", isolated_carry),
        ("full-length-carry", full_length_carry),
    ),
    "-": (
        ("borrowing-without-crossing-zero", borrowing_without_crossing_zero),
        ("borrowing-through-zero", borrowing_through_zero),
    ),
    "*": (
        ("partial-product-carry", partial_product_carry),
        ("running-total-carry", running_total_carry),
    ),
    "/": (
        ("zero-quotient", zero_quotient),
        ("internal-quotient-zero", internal_quotient_zero),
        ("trailing-quotient-zero", trailing_quotient_zero),
        ("positive-quotient-zero-remainder", positive_quotient_zero_remainder),
    ),
}


def families(operation: str, a: int, b: int) -> tuple[str, ...]:
    """The families the problem `a operation b` belongs to, in the paper's order: none, one, or
    several (they may overlap)."""
    return tuple(name for name, belongs in FAMILIES[operation] if belongs(a, b))
