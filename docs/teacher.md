# The teacher

This document gives, for each of the four operations, the workspace layout, the exact order of
the teacher's steps, how the teacher moves, what it says, and the step limit that its
demonstrations set. Every demonstration and grid below was produced by running the teacher. The
last sections show how to print the demonstration of any problem and how the names used here
match the names in the files.

Contents:

1. [The workspace](#1-the-workspace)
2. [Layouts](#2-layouts)
3. [From a procedure to steps](#3-from-a-procedure-to-steps)
4. [The order of steps for each operation](#4-the-order-of-steps-for-each-operation)
5. [How the teacher moves](#5-how-the-teacher-moves)
6. [Utterances](#6-utterances)
7. [The step limit](#7-the-step-limit)
8. [Worked examples](#8-worked-examples)
9. [Names in the files, and printing any demonstration](#9-names-in-the-files-and-printing-any-demonstration)

## 1. The workspace

The workspace is an unbounded grid of cells, each empty or holding one ASCII character. The
coordinate x increases to the right and y increases upward, so the row at y = 1 is above the row
at y = 0. Coordinates in this document are absolute; the agent never sees them.

- **Body and arm.** Both start every problem at (0, 0), on the operation's symbol.
- **The view** is the square of (2h + 1) × (2h + 1) cells centred on the body: h = 2 for the 5×5
  view, h = 4 for the 9×9 view (the main configuration's) and h = 6 for the 13×13 view.
- **Actions.** Each step takes exactly one action:

  | Action | Argument | Effect |
  | --- | --- | --- |
  | MoveBody | a direction (dx, dy), each −1, 0 or 1, not both 0 | the body moves to that neighbouring cell, and the arm moves with it |
  | MoveArm | an offset (dx, dy) with \|dx\| ≤ h and \|dy\| ≤ h | the arm moves to that cell, counted from the body: any cell in view |
  | Write | one ASCII character | the arm's cell holds the character |
  | Erase | none | the arm's cell becomes empty |
  | Submit | none | the problem ends and the answer cells are read |
  | NoOp | none | nothing changes; it exists only with utterances |

- **Utterances.** With utterances, every step may also carry an utterance of at most 14 ASCII
  characters, which the agent hears at the next step only. Without utterances there is no
  utterance and no NoOp.
- **The end of a problem.** A problem ends at Submit, or when the step limit
  ([section 7](#7-the-step-limit)) is used up without a Submit. A Submit taken on the last
  allowed step is read as any other.
- **Reading the answer.** Each answer field is read from its cells left to right. Empty cells at
  either end are dropped; what remains must be one or more digits, or the answer is malformed.
  Leading zeros are accepted: `099` reads as 99. Division has two answer fields, the quotient and
  the remainder, and both must hold the exact result. The score compares the reading with the
  exact result computed from the problem's own operands, never with the teacher's work, so any
  method that writes the right answer solves the problem.

## 2. Layouts

Notation used throughout:

- len(n) is the number of decimal digits of n, with len(0) = 1, and L = max(len(a), len(b)).
- Each part of a layout is a row of cells. A number is right-aligned: its ones digit sits in its
  row's last cell, the ones column.
- For a row R, **R[i]** is the cell i places left of R's last cell. So R[0] is R's last cell (a
  number's ones digit), R[−1] is the cell just right of R, and R[len(R)] is the cell just left of
  R's first cell. Section 4 uses this notation for every cell the teacher reads or writes.

In the grids, `.` is an empty cell, the top row gives x, and the first column gives y. Each grid
spans the cells that the demonstration ever writes.

### Addition

| Part | Cells | Holds |
| --- | --- | --- |
| `+` | (0, 0) | the operation's symbol, where the body starts |
| a | ends at (L, 1) | a, right-aligned on the ones column x = L |
| b | ends at (L, 0) | b, under a |
| line | (0, −1) to (L, −1) | `-` in each of its L + 1 cells |
| answer | (0, −2) to (L, −2) | the sum; its leftmost cell, under the `+`, holds a final carry only |
| carries | (0, 2) to (L − 1, 2) | the carry out of each column, written over the next column to the left; nothing is written over the ones column, and the leftmost cell, over the `+`, takes a final carry |

47 + 5 at the start and at the end of its demonstration:

```text
  y\x   0  1  2
    2   .  .  .
    1   .  4  7
    0   +  .  5
   -1   -  -  -
   -2   .  .  .
body at (0, 0), arm at (0, 0)
```

```text
  y\x   0  1  2
    2   .  1  .
    1   .  4  7
    0   +  .  5
   -1   -  -  -
   -2   .  5  2
body at (0, 0), arm at (1, -2)
```

99 + 99 at the end, with a final carry over the `+` brought down into the answer:

```text
  y\x   0  1  2
    2   1  1  .
    1   .  9  9
    0   +  9  9
   -1   -  -  -
   -2   1  9  8
body at (0, 0), arm at (0, -2)
```

### Subtraction

Subtraction needs a ≥ b, so a is never shorter than b, and the ones column is x = len(a).

| Part | Cells | Holds |
| --- | --- | --- |
| `-` | (0, 0) | the operation's symbol, where the body starts |
| a | ends at (len(a), 1) | a |
| b | ends at (len(a), 0) | b, under a |
| line | (0, −1) to (len(a), −1) | `-` in each of its len(a) + 1 cells |
| answer | (1, −2) to (len(a), −2) | the difference, one digit under every digit of a, leading zeros included |
| borrows | (1, 2) to (len(a), 2) | a cell over each digit of a, holding that digit's new value once a borrow changes it: a 0 crossed by a borrow becomes 9, and the digit lent from goes down by one. Nothing lends to the ones digit, so its cell stays empty |

402 − 7, a borrow through a zero, at the start and at the end:

```text
  y\x   0  1  2  3
    2   .  .  .  .
    1   .  4  0  2
    0   -  .  .  7
   -1   -  -  -  -
   -2   .  .  .  .
body at (0, 0), arm at (0, 0)
```

```text
  y\x   0  1  2  3
    2   .  3  9  .
    1   .  4  0  2
    0   -  .  .  7
   -1   -  -  -  -
   -2   .  3  9  5
body at (0, 0), arm at (1, -2)
```

### Multiplication

Let n = len(a) + len(b), the most digits a product can have. The ones column is x = n, and the
layout is n + 1 cells wide, from the `*` to the ones column.

| Part | Cells | Holds |
| --- | --- | --- |
| `*` | (0, 0) | the operation's symbol, where the body starts |
| a | ends at (n, 1) | a |
| b | ends at (n, 0) | b, under a |
| carries | (len(b), 2) to (n − 1, 2) | the carries of the multiplication: each written, 0 included, over the next digit of a, and erased when used; the leftmost, past a's first digit, holds the last carry |
| marks | ends at (n, −1), len(b) cells | a `^` under each digit of b once it has been used, multiplied or skipped |
| line | (0, −2) to (n, −2) | `-` in each of its n + 1 cells |
| answer | (1, −3) to (n, −3) | the running total, and at the end the product |
| addition's carries | (1, −4) to (n − 1, −4) | the carries of the addition of a partial product to the running total |
| partial product | (1, −5) to (n, −5) | the partial product of a later digit of b, its zeros written first; the addition's top number |
| running total moved down | (0, −6) to (n, −6) | the running total, moved down from the answer row, with a `+` one left of the partial product's first digit; the addition's bottom number |
| addition's line | (0, −7) to (n, −7) | `-` from under the `+` to the ones column, drawn by the teacher |
| sum | (1, −8) to (n, −8) | the addition's sum, then moved up into the answer row |

The first partial product goes straight into the answer row; each later one is formed in the
partial-product row and added to the running total in the rows below the answer, which are
emptied again after each addition. 47 × 26 at the start, after the running total 282 has been
moved down for the addition of the second partial product 940, and at the end:

```text
  y\x   0  1  2  3  4
    2   .  .  .  .  .
    1   .  .  .  4  7
    0   *  .  .  2  6
   -1   .  .  .  .  .
   -2   -  -  -  -  -
   -3   .  .  .  .  .
   -4   .  .  .  .  .
   -5   .  .  .  .  .
   -6   .  .  .  .  .
   -7   .  .  .  .  .
   -8   .  .  .  .  .
body at (0, 0), arm at (0, 0)
```

```text
  y\x   0  1  2  3  4
    2   .  .  .  .  .
    1   .  .  .  4  7
    0   *  .  .  2  6
   -1   .  .  .  ^  ^
   -2   -  -  -  -  -
   -3   .  .  .  .  .
   -4   .  .  .  .  .
   -5   .  .  9  4  0
   -6   .  +  2  8  2
   -7   .  -  -  -  -
   -8   .  .  .  .  .
body at (1, -3), arm at (2, -3)
```

```text
  y\x   0  1  2  3  4
    2   .  .  .  .  .
    1   .  .  .  4  7
    0   *  .  .  2  6
   -1   .  .  .  ^  ^
   -2   -  -  -  -  -
   -3   .  1  2  2  2
   -4   .  .  .  .  .
   -5   .  .  .  .  .
   -6   .  .  .  .  .
   -7   .  .  .  .  .
   -8   .  .  .  .  .
body at (1, -4), arm at (4, -7)
```

### Division

Division writes b to the left of a bracket and a to its right. Below the bracket is the work
area, where each quotient digit's subtraction is done; to the right are the table of multiples of
b and an addition area in which the teacher forms each multiple. Let A = len(a) and B = len(b).

| Part | Cells | Holds |
| --- | --- | --- |
| `)` | (0, 0) | the bracket, where the body starts |
| b | ends at (−1, 0) | the divisor, ending next to the bracket |
| a | (1, 0) to (A, 0) | the dividend |
| a against b | (A + 1, 0) | `<` when a < b, else `>` or `=` |
| line over a | (1, 1) to (A, 1) | `-` |
| quotient | (1, 2) to (A, 2) | one quotient digit over each digit of a, 0 included; its first empty cell shows which digit of a comes down next |
| borrows | ends at (A, −3), B + 1 cells | the subtraction's borrows, over the partial dividend's digits |
| partial dividend | ends at (A, −4), B + 1 cells | the partial dividend: the remainder so far moved up one column left, then the next digit of a in its ones cell |
| `-` | (A − B − 1, −5) | the subtraction's sign |
| subtrahend | ends at (A, −5), B + 1 cells | the multiple of b that the quotient digit takes, copied from the table |
| subtraction's line | (A − B − 1, −6) to (A, −6) | `-` |
| `r` | (A − B − 1, −7) | a fixed mark |
| remainder | ends at (A, −7), B + 1 cells | the difference; after the last digit it is the answer's remainder, its leading zeros kept |
| labels | (A + 2, −3) to (A + 2, −12) | the digits 0 to 9, one beside each row of the table |
| comparison marks | (A + 3, −4) to (A + 3, −12) | `>`, `=` or `<`: the partial dividend against the multiple on that row; erased after each quotient digit |
| multiples | rows y = −3 to −12, each ending at x = A + B + 4 | row k holds k × b: 0 is a fixed `0`, 1 × b is written when the problem is laid out, and 2 × b to 9 × b, B + 1 cells each, are formed only when first needed, then kept |
| addition's carries | ends at (A + B + 3, 2), B + 1 cells | the carries of the addition forming a multiple |
| addition's top | ends at (A + B + 4, 1), B + 1 cells | the multiple above the one being formed, copied from the table |
| `+` and b | `+` at (A + 3, 0); b ends at (A + B + 4, 0) | the addition's sign, and b, written when the problem is laid out, so every multiple adds it |
| addition's line | (A + 3, −1) to (A + B + 4, −1) | `-` |
| sum | ends at (A + B + 4, −2), B + 2 cells | the multiple being formed, then moved down into its row |

987 ÷ 32 at the start, after the comparisons for the second quotient digit (the partial dividend
98 against 32, 64, 96 and 128, marked `>`, `>`, `>` and `<`) just before the quotient digit 3 is
written, and at the end (quotient 030, remainder 027):

```text
  y\x  -2 -1  0  1  2  3  4  5  6  7  8  9
    2   .  .  .  .  .  .  .  .  .  .  .  .
    1   .  .  .  -  -  -  .  .  .  .  .  .
    0   3  2  )  9  8  7  .  .  +  .  3  2
   -1   .  .  .  .  .  .  .  .  -  -  -  -
   -2   .  .  .  .  .  .  .  .  .  .  .  .
   -3   .  .  .  .  .  .  .  0  .  .  .  0
   -4   .  .  .  .  .  .  .  1  .  .  3  2
   -5   .  .  -  .  .  .  .  2  .  .  .  .
   -6   .  .  -  -  -  -  .  3  .  .  .  .
   -7   .  .  r  .  .  .  .  4  .  .  .  .
   -8   .  .  .  .  .  .  .  5  .  .  .  .
   -9   .  .  .  .  .  .  .  6  .  .  .  .
  -10   .  .  .  .  .  .  .  7  .  .  .  .
  -11   .  .  .  .  .  .  .  8  .  .  .  .
  -12   .  .  .  .  .  .  .  9  .  .  .  .
body at (0, 0), arm at (0, 0)
```

```text
  y\x  -2 -1  0  1  2  3  4  5  6  7  8  9
    2   .  .  .  0  .  .  .  .  .  .  .  .
    1   .  .  .  -  -  -  .  .  .  .  .  .
    0   3  2  )  9  8  7  >  .  +  .  3  2
   -1   .  .  .  .  .  .  .  .  -  -  -  -
   -2   .  .  .  .  .  .  .  .  .  .  .  .
   -3   .  .  .  .  .  .  .  0  .  .  .  0
   -4   .  .  .  .  9  8  .  1  >  .  3  2
   -5   .  .  -  .  .  .  .  2  >  .  6  4
   -6   .  .  -  -  -  -  .  3  >  .  9  6
   -7   .  .  r  .  .  .  .  4  <  1  2  8
   -8   .  .  .  .  .  .  .  5  .  .  .  .
   -9   .  .  .  .  .  .  .  6  .  .  .  .
  -10   .  .  .  .  .  .  .  7  .  .  .  .
  -11   .  .  .  .  .  .  .  8  .  .  .  .
  -12   .  .  .  .  .  .  .  9  .  .  .  .
body at (5, -2), arm at (5, -6)
```

```text
  y\x  -2 -1  0  1  2  3  4  5  6  7  8  9
    2   .  .  .  0  3  0  .  .  .  .  .  .
    1   .  .  .  -  -  -  .  .  .  .  .  .
    0   3  2  )  9  8  7  >  .  +  .  3  2
   -1   .  .  .  .  .  .  .  .  -  -  -  -
   -2   .  .  .  .  .  .  .  .  .  .  .  .
   -3   .  .  .  .  .  .  .  0  .  .  .  0
   -4   .  .  .  .  .  .  .  1  .  .  3  2
   -5   .  .  -  .  .  .  .  2  .  .  6  4
   -6   .  .  -  -  -  -  .  3  .  .  9  6
   -7   .  .  r  0  2  7  .  4  .  1  2  8
   -8   .  .  .  .  .  .  .  5  .  .  .  .
   -9   .  .  .  .  .  .  .  6  .  .  .  .
  -10   .  .  .  .  .  .  .  7  .  .  .  .
  -11   .  .  .  .  .  .  .  8  .  .  .  .
  -12   .  .  .  .  .  .  .  9  .  .  .  .
body at (4, -2), arm at (3, -4)
```

## 3. From a procedure to steps

### Semantic steps

Each operation's procedure is a sequence of **semantic steps**. A semantic step may have:

- the cells it **reads**, some before it and some at given points inside it;
- a **plan** utterance, said before it;
- one **thought**, the intermediate result it works with, such as `7+5=12`;
- its **sub-goals**, in order: further thoughts, and writes and erases, each write or erase
  optionally with words of its own, such as `carry 1`.

A semantic step that writes or erases ends at a milestone: the state used by teacher agreement.

**What the teacher knows.** Within a semantic step the teacher knows only the cells in its
current view and the cells it has read earlier in the same semantic step. Nothing carries over
from one semantic step to the next, so every semantic step reads again every value it uses: a
carry is read from the carry row, a borrowed digit from the borrow row, and the digit being
multiplied from b. This keeps the teacher to information that the agent also has.

**Looks.** When a semantic step reads a cell that the teacher does not know, the read becomes a
**look**: the body walks until the cell is in view. A read of a known cell costs no step.

### The order of a semantic step's actions

For each semantic step, the teacher takes, in this order:

1. a look for each cell read before the step that it does not know; with utterances, each look
   is `find <name>` (a NoOp), then the MoveBody steps that bring the cell into view, then
   `<name> <value>` (a NoOp), where the value is the cell's character or `empty`;
2. the plan utterance, if any, as a NoOp;
3. the thought, if any, as a NoOp;
4. each sub-goal in order, each preceded by looks for the cells read at that point:
   - a thought: one NoOp;
   - a write or an erase: its own words, if any, as a NoOp; then `to <field>` as a NoOp, if the
     body must move to reach the cell; then the MoveBody steps; then one MoveArm to the cell,
     unless the arm is already on it; then the Write or Erase;
5. looks for the cells read after the last sub-goal.

After the last semantic step come looks for the cells the Submit depends on, then Submit.

With utterances, every action other than a NoOp also carries its own narration, such as
`move arm 2 -2` or `write 2` ([section 6](#6-utterances)), so every step of a demonstration with
utterances has an utterance. Without utterances, every NoOp is left out and the other actions are
the same, in the same order.

## 4. The order of steps for each operation

Each operation's semantic steps are listed below in order, with what each reads (in reading
order, with the name its look would use), its plan, its thought and its sub-goals. Section 3
turns them into actions. Rows are named as in section 2. Words in `code` are said; with
utterances, each is one NoOp step unless marked as an action's narration.

### Addition

Addition's columns are one shared procedure: multiplication uses it to add each partial product
to the running total, and division to form each multiple of b. The rows below are named for
addition alone: a (the top number), b (the bottom number), carries and answer.

1. **Plan.** A semantic step with nothing to write: its plan `add from right` is said.
2. **Each column c = 0, 1, 2, …, from the ones.**
   - Reads: for the first column only, a[−1], the cell right of the ones digit (`end`), which
     shows where the ones column is. Then a[c] and b[c] (named by their rows), and for c > 0 the
     carry cell over the column, carries[c − 1] (`carries`).
   - If neither a nor b has a digit in column c (the column of the `+`), the columns are done.
   - Thought: the column's sum, a missing digit read as 0, with the carry in shown only when it
     is 1: `7+5=12`, `4+0+1=5`.
   - Write the sum's last digit into answer[c] (no words of its own).
   - If the sum is 10 or more: write 1 into carries[c], over the next column, with the words
     `carry 1`. Otherwise the thought `carry 0`, and nothing is written.
3. **A final carry.** If the leftmost column carried, one more semantic step writes the carry,
   read from over the `+`, into answer[L], the answer cell under the `+`, with the words
   `bring down 1`.
4. **Submit** (standalone addition only).

### Subtraction

Subtraction's columns are also a shared procedure, which division uses for each quotient digit.
Each column's **top digit** is the borrow cell's digit if that cell holds one (only a borrow fills
it), else a's digit. Both cells are read, the one holding the current digit first, so a look names
the digit in use. Its **bottom digit** is b's digit, 0 where b has none.

1. **Plan.** `sub from right`.
2. **Each column c = 0, 1, 2, …, from the ones.**
   - Reads: for the first column only, a[−1] (`end`). Then the column's top digit (`next`): a[c]
     and borrows[c]. Past a's first digit there is none, and the columns are done. Then b[c].
   - **Top ≥ bottom:** one semantic step. Thought: the comparison, `9>0` or `5=5`. Thought
     `borrow 0`. Write the difference into answer[c], with the words `9-0=9`.
   - **Top < bottom:** a borrow walk, then the column.
     - For each column j = c + 1, c + 2, … to the left: reads its top digit (`next`); then one
       semantic step. The first of these steps has the thought `2<7` (the column's comparison)
       and then the thought `borrow 1`. If j's top digit is 0: the thought `0 can't lend`, and 9
       is written into borrows[j] with the words `10-1=9`; the walk goes on to j + 1. Otherwise:
       the thought `4 lends`, and the digit less one is written into borrows[j] with the words
       `4-1=3`; the walk stops.
     - Back at column c: reads a[c] (`next`), which walks east along a, then answer[c]
       (`answer`) and the column's top digit again (`answer`), then b[c]. One semantic step:
       thought `2+10=12`; write the difference into answer[c], with the words `12-7=5`.
3. **Submit** (standalone subtraction only).

Every column writes its digit, 0 included, so 100 − 1 gives `099`. A borrow cell is written at
most once, since a 9 is never below a bottom digit and so never lends again.

### Multiplication

Rows: a, b, carries, marks, answer, and for the addition the addition's carries, partial
product, running total moved down, addition's line and sum ([section 2](#multiplication)). The
**target** row of a partial product is the answer row for the first partial product (while the
answer row is empty) and the partial-product row for every later one.

1. **Plan.** `mul from right`.
2. **Reads once:** b[−1], the cell right of b's ones digit (`end`).
3. **Each digit of b, at place p = 0, 1, 2, … from the ones.**
   - Reads: marks[−1] (`end`); marks[0] (`next`); answer[0], whose being empty shows that no
     running total exists yet; marks[p] (`next`); b[p] (`next`). If b has no digit at place p,
     go to 4.
   - **A zero with a digit to its left is skipped.** If b's digit is 0 and b[p + 1] (`next`)
     holds a digit: one semantic step, thought `0 skip`, writing `^` into marks[p]. Go on to
     place p + 1. (A lone 0, b = 0, is multiplied like any other digit.)
   - **The partial product** of a and the digit d, shifted by p places, into the target row:
     1. One semantic step: thought `times 6`; write `^` into marks[p]; if p > 0, write 0 into
        the target's place p − 1, with the words `shift 1` (`shift 2`, …).
     2. The other zeros, from place p − 2 down to place 0. The row above the target shows where
        the ones column is: the line for the first partial product, the answer row (the running
        total) after. Before the zero at place j, the teacher reads that row's cells at places
        j + 1 and j; then one semantic step writes 0 at place j (no words). After the zeros, it
        reads that row's cells at places 0 and −1: a digit or line in the ones column, nothing
        beyond.
     3. For each digit of a, k = 0, 1, 2, …: reads a[k] (`a`) and, for k > 0, the carry over it,
        carries[k − 1] (`carries`). If a has a digit there: reads the marks row under a's
        column k, then marks[p + 1] when k ≤ p (the empty cell left of the newest `^`) or
        marks[p] when k > p (the newest `^`), so the walk down passes the mark that shows the
        shift (`marks`); then b[p] again (`b`). One semantic step: thought `7*6=42`; if a carry
        c is in, thought `24+4=28`; then reads, on the way down from the mark, partial[p − 1],
        the target's place p and the target's place k + p (named by their rows); write the last
        digit into the target's place k + p; for k > 0, erase the carry just used; write the new
        carry, 0 included, into carries[k], over a's next digit, with the words `carry 4`.
     4. Past a's first digit, the last carry sits over that column. If it is not 0: one
        semantic step, thought `bring down 2`: erase the carry; reads the marks row and the
        target's row on the way down; write the carry into the target's place len(a) + p. If
        it is 0: one semantic step, thought `no carry`, erasing it. Then reads the partial
        product's row, whose cells show whether there is a partial product to add.
   - **The addition**, for every partial product after the first:
     1. **The `+`:** reads the cell left of the partial product's first digit; one semantic
        step, thought `draw plus`, writes `+` into the running-total row there.
     2. **The line:** one semantic step per column, from under the `+` to the ones column, each
        writing `-` into the addition's line and then reading the partial product's next cell;
        the first says the thought `draw line`.
     3. **Moving the running total down:** plan `move down`; reads answer[−1] (`end`), then
        answer[0]; for each digit v of the running total from the ones, one semantic step:
        thought `move 2`; write v into the running-total row; erase it from the answer row;
        read the next answer cell.
     4. **Adding:** addition's own columns (above), with the partial product as the top number,
        the running total as the bottom number, the addition's carries row for the carries and
        the sum row for the answer. Its plan `add from right` is said again.
     5. **Moving the sum up:** plan `move up`; reads sum[−1] (`end`), then sum[0]; for each
        digit s of the sum from the ones, one semantic step: thought `move 2`; write s into the
        answer row; erase it from the sum row; read the next sum cell.
     6. **Clearing:** plan `clear sum`; for each column from the column of the `+` to the ones
        column, one semantic step erasing that column's cells of the addition's carries, partial
        product, running total and line (those that hold something), then reading the line's
        next cell.
4. **Submit**, after the reads of step 3 find no digit of b left.

### Division

Rows as in [section 2](#division). The **partial dividend** is v, the **subtrahend** s, and the
table's rows m0 (the fixed 0) and m1 to m9; the comparison mark of row k is mark k. Looks name the
table's cells `multiple`, the comparison marks `mark` and the labels `label`. Let A = len(a) and
B = len(b).

1. **Plan.** `div from left`.
2. **a against b.** Reads: b[B], the empty cell left of b's first digit (`b`); b's digits from the
   first to the ones (`b`); then a's cells east from the bracket, as many as b has digits plus one
   (`a`), or all of a if it is shorter; if a is not longer than b, a[−1] as well (`a`). The two
   numbers are compared place by place from the left, aligned on the ones digit, a missing digit
   read as 0: if a is longer, a's first digit against b's missing 0. One semantic step: thought,
   the first comparison, such as `9>3`, `0<1` or `4=4`; each further comparison while the digits
   are equal is a thought of its own; write the result, `<`, `=` or `>`, into the cell right of a.
3. **If a < b:** reads the bracket and a's digits (`a`), and the quotient's ones cell. One
   semantic step: thought `a<b`; write 0 into the quotient's ones cell with the words `digit 0`;
   write a's digits into the remainder, from a's first digit to its ones. Then Submit.
4. **Otherwise, the first digit comes down.** Reads the quotient's cells from its ones cell west
   to one cell past the digit to come (`next`), then a's first digit (`next`). One semantic step:
   thought `bring down 9`; write the digit into v[0].
5. **For each quotient digit:**
   1. **Compare v with m1, m2, … in turn.** For k = 1, 2, …:
      - For k > 1, reads row k's ones cell (`multiple`). If it is empty, **form mk first**:
        plan `form m3`; reads row k − 1 from the cell right of its ones digit to the cell left
        of its first digit (`multiple`); one semantic step: thought `copy m2`,
        writing row k − 1's digits into the addition's top. Then addition's own columns, with
        the top as the top number, b below it as the bottom number, the addition's carries and
        the sum (plan `add from right`). Then plan `clear`: reads the cell left of the top; one
        semantic step per column from the left that holds something, erasing its addition carry
        and top digit, each ending with a read of the top's next cell (`top`). Then plan
        `move down`: reads sum[0] (`sum`); one semantic step per digit of the sum, from the
        ones: thought `move 9`; write the digit into row k; erase it from the sum; read the next
        sum cell (`sum`).
      - **The comparison.** Reads v's cells from the empty cell left of its first digit to its
        ones digit (`v`); mark 1, then mark k (`mark`), walking down the mark column; row k from
        the cell beside the mark to the cell right of its ones digit (`multiple`), since a
        multiple's place shows only from its ones end. The two numbers are compared place by
        place from the left over the longer of the two, a missing digit read as 0. One semantic
        step: thought, the first place's comparison, such as `9>3`; each further comparison while
        the digits are equal is a thought, such as `8>6`; write `>`, `=` or `<` into mark k;
        then, unless the mark is `<` or k = 9, read row k + 1's ones cell (`multiple`), whose
        being empty or not decides whether it must be formed.
      - Stop at the first `<`, or at k = 9. The quotient digit d is k − 1 (9 if no `<`).
   2. **The quotient digit.** Reads mark k (`mark`), the label beside row d (`label`), and the
      quotient's cells from its ones cell west (`next`). One semantic step: thought `digit 3`;
      write d into the quotient's first empty cell.
   3. **The subtrahend.** Reads mark k (`mark`) and row d's digits (`multiple`). One semantic
      step: thought `copy m3`, writing row d into s. For d = 0 the row is the fixed 0.
   4. **Clearing the marks.** Plan `clear marks`; for each mark from mark 1 to mark k, one
      semantic step erasing it, each ending with a read of the next mark.
   5. **The subtraction** r = v − s: subtraction's own columns, with v as the top number, s as
      the bottom number, the borrows row and the remainder row (plan `sub from right`).
   6. **Clearing the work.** Plan `clear`; for each column from v's first digit to the ones
      column, one semantic step erasing that column's borrow, v and s cells (those that hold
      something), each ending with a read of v's next cell.
   7. **The quotient full?** Reads the quotient's ones cell (`next`). If it holds a digit, every
      digit of a has come down: Submit.
   8. **Moving the remainder up.** Plan `move up`; reads the remainder's ones digit (`r`); for
      each digit from the ones, one semantic step: thought `move 7`; write the digit into v one
      column left; erase it from the remainder; read the remainder's next cell and the cell
      beyond it (`r`). When the remainder fills its row, its first digit, beside the `r`, is
      always 0 (the remainder is less than b), and is not moved: one semantic step, thought
      `0 drops`, erases it.
   9. **The next digit comes down.** Reads v from the empty cell left of its first digit to its
      ones cell (`v`), the quotient's cells from its ones cell west (`next`), then a's digit
      under the quotient's first empty cell (`next`). One semantic step: thought `bring down 8`;
      write the digit into v[0]. Then the next quotient digit (5.1).

The quotient has one digit over each digit of a, leading zeros included (987 ÷ 32 gives `030`),
and the remainder keeps every column of the last subtraction (`027`).

## 5. How the teacher moves

- **A cell in view** is reached with one MoveArm to its offset from the body, unless the arm is
  already on it.
- **A cell out of view** is first brought into view by MoveBody steps. On each axis on which the
  cell lies further from the body than the view's radius h, the body steps one cell toward it;
  so it moves diagonally while both axes need it, then straight, and stops as soon as the cell is
  in view, at the view's edge. The arm keeps its offset from the body as the body moves. Then one
  MoveArm reaches the cell.
- **The walk stays on the problem.** Where such a walk would stand the body where no cell of the
  problem is in view, the teacher takes instead the fewest moves to the same place that keep some
  cell of the problem in view, each as close as possible to the straight walk's direction. In 480
  sampled demonstrations (every operation, lengths up to 8, all three views) no walk needed this.
- **The body only moves to bring a cell into view.** It never returns to the start by itself, and
  each semantic step is worked out from wherever the body is.
- **The opening walk.** Each operation's first reads find the edges of its numbers:
  - addition and subtraction read the cell right of a's ones digit, at x = L + 1; the operand row,
    from the symbol to that cell, spans L + 2 cells, so the body walks east until that cell is in
    view;
  - multiplication reads the cell right of b's ones digit, at x = n + 1;
  - division reads b's row west to the empty cell left of b's first digit, at x = −B − 1, and a's
    row east from the bracket.

  With utterances the opening walk is said as a look: `find end`, one `move E` per MoveBody step,
  then `end empty`.

For addition and subtraction, the body moves that the teacher's demonstrations need, by operand
length and view (the opening walk, then the moves after it, to bring the `+` or `-` column back
into view):

| L | Row width | 5×5: walk | 5×5: later | 9×9: walk | 9×9: later | 13×13: walk | 13×13: later |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2 | 4 | 1 | 0 | 0 | 0 | 0 | 0 |
| 3 | 5 | 2 | 0 | 0 | 0 | 0 | 0 |
| 4 | 6 | 3 | 1 | 1 | 0 | 0 | 0 |
| 5 | 7 | 4 | 2 | 2 | 0 | 0 | 0 |
| 6 | 8 | 5 | 3 | 3 | 0 | 1 | 0 |
| 7 | 9 | 6 | 4 | 4 | 0 | 2 | 0 |
| 8 | 10 | 7 | 5 | 5 | 1 | 3 | 0 |

The opening walk is max(0, L + 1 − h) moves and the later moves max(0, L + 1 − 2h). These counts
hold for every addition and for every subtraction whose borrows stay in view. A borrow that walks
left through a run of zeros wider than the view, and then walks back east to its column, adds
moves: 1,000,000 − 1 under the 5×5 view takes 8 later moves where the table gives 4.

The layouts of multiplication and division are taller than the 9×9 view, so their
demonstrations also move the body up and down within the formation range.

## 6. Utterances

With utterances, the teacher speaks at four levels: plan, thought, sub-goal and narration.
Without utterances it says nothing and takes no NoOp. No utterance in the demonstrations of any
set is longer than 14 characters, which building the sets checks; the longest include
`add from right`, `multiple empty`, `addcarry empty` and `move arm -2 -4`. So no utterance is ever
split.

| Type | Form | When it is said | Step |
| --- | --- | --- | --- |
| Plan | `add from right`, `sub from right`, `mul from right`, `div from left`; in multiplication `move down`, `move up`, `clear sum`; in division `form m3`, `clear`, `move down`, `clear marks`, `move up` | before the semantic step that begins that part of the procedure | NoOp |
| Thought | the semantic step's intermediate result (list below) | before the step's actions, after its plan | NoOp |
| A sub-goal's thought | a further result inside a step: `carry 0`, `borrow 0`, `borrow 1`, `0 can't lend`, `4 lends`, `24+4=28`, and in division a further place's comparison such as `8>6` | at its place among the step's sub-goals | NoOp |
| A write's words | `carry 1`, `bring down 1` (addition's final carry), `10-1=9`, `4-1=3`, `12-7=5`, `shift 1`, `digit 0` (a < b) | just before the moves that reach the write's cell | NoOp |
| Look | `find <name>`, then `<name> <value>` (`end empty`, `next 0`, `multiple 4`, `partial empty`) | when a read cell is out of view and not yet read in that semantic step: before and after the MoveBody steps that bring it into view | NoOp |
| Going to a cell | `to <field>`: `to carries`, `to answer`, `to partial`, `to total`, `to addline`, `to sum`, `to addcarry`, `to remainder`, `to s`, `to v`, `to top`, `to mark`, `to multiple`, `to ab` | after a write's or an erase's words, when the body must move to reach its cell | NoOp |
| Narration | `move N`, `move NE`, `move E`, `move SE`, `move S`, `move SW`, `move W`, `move NW`; `move arm <dx> <dy>`; `write <character>`; `erase`; `submit` | on the action itself, every MoveBody, MoveArm, Write, Erase and Submit | the action |

The semantic steps' thoughts:

| Operation | Thoughts |
| --- | --- |
| Addition | a column's sum: `7+5=12`, `4+0+1=5` |
| Subtraction | a column's comparison: `9>0`, `5=5`, `2<7`; a borrowing column's ten more: `2+10=12` |
| Multiplication | `times 6`, `0 skip`, a product `7*6=42`, `bring down 2`, `no carry`, `draw plus`, `draw line`, `move 2`, and addition's sums |
| Division | a comparison: `9>3`, `0<1`, `4=4`; `a<b`, `bring down 8`, `copy m2`, `digit 3`, `move 7`, `0 drops`, and addition's sums and subtraction's comparisons |

**Names in looks.** A look names the cell `end` when it ends a number, `next` when it holds the
next digit to use, `multiple`, `mark` or `label` in division's table, and otherwise by its row.
Over demonstrations of every operation under all three views, the names that occur are `end`,
`next`, `a`, `b`, `answer`, `partial`, `marks`, `addline`, `sum`, `top`, `addcarry`, `v`, `r`,
`multiple`, `mark` and `label`. The value is the cell's character, or `empty`.

**Repairs.** The teacher also has words for repairing an agent's mistakes (`erase 7`,
`restore 4`, `4 should be 3`, `9 missing`, `1 too early`, `x not needed`). The agent imitates the
teacher's demonstrations alone, and a demonstration has no mistakes to repair, so none of these
is ever said in training.

## 7. The step limit

An agent solves a problem when it submits the exact answer within the problem's step limit:

  step limit = ⌈1.5 × T⌉,

where T is the number of steps of the teacher's demonstration of that problem under the same view
and the same utterance setting, Submit included. Every NoOp counts as a step. T is computed once
for every problem of every set when the sets are built, under each of the three views with and
without utterances (the second holdout: the 5×5 and 9×9 views with utterances, the settings of
the agents it tests), and stored with the sets ([data.md](data.md)). A problem whose limit is
used up without a Submit is unsolved. Validation and every test use this limit.

The teacher's steps T, and the step limit, for this document's examples:

| Problem | 5×5, with | 5×5, without | 9×9, with | 9×9, without | 13×13, with | 13×13, without |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 47 + 5 | 15 (23) | 8 (12) | 12 (18) | 7 (11) | 12 (18) | 7 (11) |
| 123456 + 789 | 46 (69) | 25 (38) | 37 (56) | 22 (33) | 35 (53) | 20 (30) |
| 402 − 7 | 30 (45) | 13 (20) | 26 (39) | 11 (17) | 26 (39) | 11 (17) |
| 7 × 20 | 44 (66) | 26 (39) | 24 (36) | 15 (23) | 21 (32) | 14 (21) |
| 47 × 26 | 238 (357) | 158 (237) | 154 (231) | 111 (167) | 146 (219) | 108 (162) |
| 7 ÷ 9 | 17 (26) | 12 (18) | 15 (23) | 10 (15) | 13 (20) | 8 (12) |
| 9 ÷ 4 | 195 (293) | 113 (170) | 108 (162) | 63 (95) | 94 (141) | 59 (89) |
| 987 ÷ 32 | 600 (900) | 343 (515) | 362 (543) | 202 (303) | 261 (392) | 166 (249) |

Each cell gives T, then the step limit in brackets. Because the limit is proportional, every
configuration has the same allowance relative to its own demonstrations: utterances lengthen the
demonstrations and the limit together, and so does a smaller view.

## 8. Worked examples

Each transcript gives the step number, the utterance and the action. MoveBody(1,0) is a move
east; MoveArm(2,−2) moves the arm to the cell 2 right of and 2 below the body.

### Addition: 47 + 5 under the 9×9 view

With utterances:

```text
 step  utterance        action
    1  add from right   NoOp
    2  7+5=12           NoOp
    3  move arm 2 -2    MoveArm(2,-2)
    4  write 2          Write(2)
    5  carry 1          NoOp
    6  move arm 1 2     MoveArm(1,2)
    7  write 1          Write(1)
    8  4+0+1=5          NoOp
    9  move arm 1 -2    MoveArm(1,-2)
   10  write 5          Write(5)
   11  carry 0          NoOp
   12  submit           Submit
```

Without utterances, the same actions with no NoOp:

```text
 step  utterance        action
    1                   MoveArm(2,-2)
    2                   Write(2)
    3                   MoveArm(1,2)
    4                   Write(1)
    5                   MoveArm(1,-2)
    6                   Write(5)
    7                   Submit
```

### Addition: the opening walk under the 5×5 view

123456 + 789 opens with the plan, then a look that walks the body five cells east until the cell
right of a's ones digit is in view:

```text
 step  utterance        action
    1  add from right   NoOp
    2  find end         NoOp
    3  move E           MoveBody(1,0)
    4  move E           MoveBody(1,0)
    5  move E           MoveBody(1,0)
    6  move E           MoveBody(1,0)
    7  move E           MoveBody(1,0)
    8  end empty        NoOp
    9  6+9=15           NoOp
   10  move arm 1 -2    MoveArm(1,-2)
   11  write 5          Write(5)
   12  carry 1          NoOp
   13  move arm 0 2     MoveArm(0,2)
   14  write 1          Write(1)
   15  5+8+1=14         NoOp
   16  move arm 0 -2    MoveArm(0,-2)
   17  write 4          Write(4)
   18  carry 1          NoOp
   19  move arm -1 2    MoveArm(-1,2)
   20  write 1          Write(1)
  ...  (26 more steps)
```

### Subtraction: 402 − 7 under the 9×9 view

The ones column borrows through the 0 in the tens column: the 0 becomes 9, the 4 lends and becomes
3, and the ones digit becomes 12.

```text
 step  utterance        action
    1  sub from right   NoOp
    2  2<7              NoOp
    3  borrow 1         NoOp
    4  0 can't lend     NoOp
    5  10-1=9           NoOp
    6  move arm 2 2     MoveArm(2,2)
    7  write 9          Write(9)
    8  4 lends          NoOp
    9  4-1=3            NoOp
   10  move arm 1 2     MoveArm(1,2)
   11  write 3          Write(3)
   12  2+10=12          NoOp
   13  12-7=5           NoOp
   14  move arm 3 -2    MoveArm(3,-2)
   15  write 5          Write(5)
   16  9>0              NoOp
   17  borrow 0         NoOp
   18  9-0=9            NoOp
   19  move arm 2 -2    MoveArm(2,-2)
   20  write 9          Write(9)
   21  3>0              NoOp
   22  borrow 0         NoOp
   23  3-0=3            NoOp
   24  move arm 1 -2    MoveArm(1,-2)
   25  write 3          Write(3)
   26  submit           Submit
```

### Multiplication: 7 × 20 under the 9×9 view

b's ones digit is 0 with a digit to its left, so it is skipped; the partial product of the 2,
shifted one place, goes straight into the answer row.

```text
 step  utterance        action
    1  mul from right   NoOp
    2  0 skip           NoOp
    3  move arm 3 -1    MoveArm(3,-1)
    4  write ^          Write(^)
    5  times 2          NoOp
    6  move arm 2 -1    MoveArm(2,-1)
    7  write ^          Write(^)
    8  shift 1          NoOp
    9  move arm 3 -3    MoveArm(3,-3)
   10  write 0          Write(0)
   11  7*2=14           NoOp
   12  find partial     NoOp
   13  move S           MoveBody(0,-1)
   14  partial empty    NoOp
   15  move arm 2 -2    MoveArm(2,-2)
   16  write 4          Write(4)
   17  carry 1          NoOp
   18  move arm 2 3     MoveArm(2,3)
   19  write 1          Write(1)
   20  bring down 1     NoOp
   21  erase            Erase
   22  move arm 1 -2    MoveArm(1,-2)
   23  write 1          Write(1)
   24  submit           Submit
```

### Multiplication: 47 × 26 under the 9×9 view

The first partial product, 282, is written into the answer row. The second, 940, is formed in the
partial-product row; the running total is moved down, the two are added with addition's columns,
the sum 1222 is moved up into the answer row, and the addition is cleared.

<details>
<summary>All 154 steps</summary>

```text
 step  utterance        action
    1  mul from right   NoOp
    2  find end         NoOp
    3  move E           MoveBody(1,0)
    4  end empty        NoOp
    5  times 6          NoOp
    6  move arm 3 -1    MoveArm(3,-1)
    7  write ^          Write(^)
    8  7*6=42           NoOp
    9  find partial     NoOp
   10  move S           MoveBody(0,-1)
   11  partial empty    NoOp
   12  move arm 3 -2    MoveArm(3,-2)
   13  write 2          Write(2)
   14  carry 4          NoOp
   15  move arm 2 3     MoveArm(2,3)
   16  write 4          Write(4)
   17  4*6=24           NoOp
   18  24+4=28          NoOp
   19  move arm 2 -2    MoveArm(2,-2)
   20  write 8          Write(8)
   21  move arm 2 3     MoveArm(2,3)
   22  erase            Erase
   23  carry 2          NoOp
   24  move arm 1 3     MoveArm(1,3)
   25  write 2          Write(2)
   26  bring down 2     NoOp
   27  erase            Erase
   28  move arm 1 -2    MoveArm(1,-2)
   29  write 2          Write(2)
   30  times 2          NoOp
   31  move arm 2 0     MoveArm(2,0)
   32  write ^          Write(^)
   33  shift 1          NoOp
   34  move arm 3 -4    MoveArm(3,-4)
   35  write 0          Write(0)
   36  7*2=14           NoOp
   37  move arm 2 -4    MoveArm(2,-4)
   38  write 4          Write(4)
   39  carry 1          NoOp
   40  move arm 2 3     MoveArm(2,3)
   41  write 1          Write(1)
   42  4*2=8            NoOp
   43  8+1=9            NoOp
   44  move arm 1 -4    MoveArm(1,-4)
   45  write 9          Write(9)
   46  move arm 2 3     MoveArm(2,3)
   47  erase            Erase
   48  carry 0          NoOp
   49  move arm 1 3     MoveArm(1,3)
   50  write 0          Write(0)
   51  no carry         NoOp
   52  erase            Erase
   53  draw plus        NoOp
   54  to total         NoOp
   55  move S           MoveBody(0,-1)
   56  move arm 0 -4    MoveArm(0,-4)
   57  write +          Write(+)
   58  draw line        NoOp
   59  to addline       NoOp
   60  move S           MoveBody(0,-1)
   61  write -          Write(-)
   62  move arm 1 -4    MoveArm(1,-4)
   63  write -          Write(-)
   64  move arm 2 -4    MoveArm(2,-4)
   65  write -          Write(-)
   66  move arm 3 -4    MoveArm(3,-4)
   67  write -          Write(-)
   68  move down        NoOp
   69  move 2           NoOp
   70  move arm 3 -3    MoveArm(3,-3)
   71  write 2          Write(2)
   72  move arm 3 0     MoveArm(3,0)
   73  erase            Erase
   74  move 8           NoOp
   75  move arm 2 -3    MoveArm(2,-3)
   76  write 8          Write(8)
   77  move arm 2 0     MoveArm(2,0)
   78  erase            Erase
   79  move 2           NoOp
   80  move arm 1 -3    MoveArm(1,-3)
   81  write 2          Write(2)
   82  move arm 1 0     MoveArm(1,0)
   83  erase            Erase
   84  add from right   NoOp
   85  0+2=2            NoOp
   86  to sum           NoOp
   87  move S           MoveBody(0,-1)
   88  move arm 3 -4    MoveArm(3,-4)
   89  write 2          Write(2)
   90  carry 0          NoOp
   91  4+8=12           NoOp
   92  move arm 2 -4    MoveArm(2,-4)
   93  write 2          Write(2)
   94  carry 1          NoOp
   95  move arm 1 0     MoveArm(1,0)
   96  write 1          Write(1)
   97  9+2+1=12         NoOp
   98  move arm 1 -4    MoveArm(1,-4)
   99  write 2          Write(2)
  100  carry 1          NoOp
  101  move arm 0 0     MoveArm(0,0)
  102  write 1          Write(1)
  103  bring down 1     NoOp
  104  move arm 0 -4    MoveArm(0,-4)
  105  write 1          Write(1)
  106  move up          NoOp
  107  move 2           NoOp
  108  move arm 3 1     MoveArm(3,1)
  109  write 2          Write(2)
  110  move arm 3 -4    MoveArm(3,-4)
  111  erase            Erase
  112  move 2           NoOp
  113  move arm 2 1     MoveArm(2,1)
  114  write 2          Write(2)
  115  move arm 2 -4    MoveArm(2,-4)
  116  erase            Erase
  117  move 2           NoOp
  118  move arm 1 1     MoveArm(1,1)
  119  write 2          Write(2)
  120  move arm 1 -4    MoveArm(1,-4)
  121  erase            Erase
  122  move 1           NoOp
  123  move arm 0 1     MoveArm(0,1)
  124  write 1          Write(1)
  125  move arm 0 -4    MoveArm(0,-4)
  126  erase            Erase
  127  clear sum        NoOp
  128  move arm 0 0     MoveArm(0,0)
  129  erase            Erase
  130  move arm 0 -2    MoveArm(0,-2)
  131  erase            Erase
  132  move arm 0 -3    MoveArm(0,-3)
  133  erase            Erase
  134  move arm 1 0     MoveArm(1,0)
  135  erase            Erase
  136  move arm 1 -1    MoveArm(1,-1)
  137  erase            Erase
  138  move arm 1 -2    MoveArm(1,-2)
  139  erase            Erase
  140  move arm 1 -3    MoveArm(1,-3)
  141  erase            Erase
  142  move arm 2 -1    MoveArm(2,-1)
  143  erase            Erase
  144  move arm 2 -2    MoveArm(2,-2)
  145  erase            Erase
  146  move arm 2 -3    MoveArm(2,-3)
  147  erase            Erase
  148  move arm 3 -1    MoveArm(3,-1)
  149  erase            Erase
  150  move arm 3 -2    MoveArm(3,-2)
  151  erase            Erase
  152  move arm 3 -3    MoveArm(3,-3)
  153  erase            Erase
  154  submit           Submit
```

</details>

### Division: 7 ÷ 9 under the 9×9 view

a < b, so one semantic step writes the quotient 0 and copies a into the remainder.

```text
 step  utterance        action
    1  div from left    NoOp
    2  7<9              NoOp
    3  move arm 2 0     MoveArm(2,0)
    4  write <          Write(<)
    5  a<b              NoOp
    6  digit 0          NoOp
    7  move arm 1 2     MoveArm(1,2)
    8  write 0          Write(0)
    9  to remainder     NoOp
   10  move S           MoveBody(0,-1)
   11  move S           MoveBody(0,-1)
   12  move S           MoveBody(0,-1)
   13  move arm 1 -4    MoveArm(1,-4)
   14  write 7          Write(7)
   15  submit           Submit
```

### Division: 9 ÷ 4 under the 9×9 view

The partial dividend 9 is compared with 4, then the teacher forms 8 (from 4 + 4) and compares,
then forms 12 (from 8 + 4) and finds 9 < 12. The quotient digit is the label of the row above the
first `<`, 2; 8 is copied and subtracted, leaving the remainder 1.

<details>
<summary>All 108 steps</summary>

```text
 step  utterance        action
    1  div from left    NoOp
    2  9>4              NoOp
    3  move arm 2 0     MoveArm(2,0)
    4  write >          Write(>)
    5  bring down 9     NoOp
    6  move arm 1 -4    MoveArm(1,-4)
    7  write 9          Write(9)
    8  find multiple    NoOp
    9  move E           MoveBody(1,0)
   10  multiple empty   NoOp
   11  find multiple    NoOp
   12  move E           MoveBody(1,0)
   13  multiple 4       NoOp
   14  find multiple    NoOp
   15  move E           MoveBody(1,0)
   16  multiple empty   NoOp
   17  9>4              NoOp
   18  write >          Write(>)
   19  find multiple    NoOp
   20  move S           MoveBody(0,-1)
   21  multiple empty   NoOp
   22  form m2          NoOp
   23  copy m1          NoOp
   24  move arm 3 2     MoveArm(3,2)
   25  write 4          Write(4)
   26  add from right   NoOp
   27  4+4=8            NoOp
   28  move arm 3 -1    MoveArm(3,-1)
   29  write 8          Write(8)
   30  carry 0          NoOp
   31  clear            NoOp
   32  move arm 3 2     MoveArm(3,2)
   33  erase            Erase
   34  move down        NoOp
   35  move 8           NoOp
   36  move arm 3 -4    MoveArm(3,-4)
   37  write 8          Write(8)
   38  move arm 3 -1    MoveArm(3,-1)
   39  erase            Erase
   40  9>8              NoOp
   41  move arm 1 -4    MoveArm(1,-4)
   42  write >          Write(>)
   43  find multiple    NoOp
   44  move S           MoveBody(0,-1)
   45  multiple empty   NoOp
   46  form m3          NoOp
   47  copy m2          NoOp
   48  move arm 3 3     MoveArm(3,3)
   49  write 8          Write(8)
   50  add from right   NoOp
   51  8+4=12           NoOp
   52  move arm 3 0     MoveArm(3,0)
   53  write 2          Write(2)
   54  carry 1          NoOp
   55  move arm 2 4     MoveArm(2,4)
   56  write 1          Write(1)
   57  bring down 1     NoOp
   58  move arm 2 0     MoveArm(2,0)
   59  write 1          Write(1)
   60  clear            NoOp
   61  move arm 2 4     MoveArm(2,4)
   62  erase            Erase
   63  move arm 3 3     MoveArm(3,3)
   64  erase            Erase
   65  move down        NoOp
   66  move 2           NoOp
   67  move arm 3 -4    MoveArm(3,-4)
   68  write 2          Write(2)
   69  move arm 3 0     MoveArm(3,0)
   70  erase            Erase
   71  move 1           NoOp
   72  move arm 2 -4    MoveArm(2,-4)
   73  write 1          Write(1)
   74  move arm 2 0     MoveArm(2,0)
   75  erase            Erase
   76  0<1              NoOp
   77  move arm 1 -4    MoveArm(1,-4)
   78  write <          Write(<)
   79  digit 2          NoOp
   80  move arm -2 4    MoveArm(-2,4)
   81  write 2          Write(2)
   82  copy m2          NoOp
   83  move arm -2 -3   MoveArm(-2,-3)
   84  write 8          Write(8)
   85  clear marks      NoOp
   86  move arm 1 -2    MoveArm(1,-2)
   87  erase            Erase
   88  move arm 1 -3    MoveArm(1,-3)
   89  erase            Erase
   90  move arm 1 -4    MoveArm(1,-4)
   91  erase            Erase
   92  sub from right   NoOp
   93  9>8              NoOp
   94  borrow 0         NoOp
   95  9-8=1            NoOp
   96  to remainder     NoOp
   97  move S           MoveBody(0,-1)
   98  move arm -2 -4   MoveArm(-2,-4)
   99  write 1          Write(1)
  100  clear            NoOp
  101  move arm -2 -1   MoveArm(-2,-1)
  102  erase            Erase
  103  move arm -2 -2   MoveArm(-2,-2)
  104  erase            Erase
  105  find next        NoOp
  106  move N           MoveBody(0,1)
  107  next 2           NoOp
  108  submit           Submit
```

</details>

```text
  y\x  -1  0  1  2  3  4  5  6
    2   .  .  2  .  .  .  .  .
    1   .  .  -  .  .  .  .  .
    0   4  )  9  >  .  +  .  4
   -1   .  .  .  .  .  -  -  -
   -2   .  .  .  .  .  .  .  .
   -3   .  .  .  .  0  .  .  0
   -4   .  .  .  .  1  .  .  4
   -5   -  .  .  .  2  .  .  8
   -6   -  -  -  .  3  .  1  2
   -7   r  .  1  .  4  .  .  .
   -8   .  .  .  .  5  .  .  .
   -9   .  .  .  .  6  .  .  .
  -10   .  .  .  .  7  .  .  .
  -11   .  .  .  .  8  .  .  .
  -12   .  .  .  .  9  .  .  .
body at (3, -2), arm at (1, -4)
```

### Division: 987 ÷ 32 under the 9×9 view

The first digit, 9, is less than 32 (quotient digit 0, subtrahend m0 = 0); 98 needs the multiples
up to 128 (quotient digit 3, subtrahend 96, remainder 2); 27 is less than 32 (quotient digit 0,
remainder 027).

<details>
<summary>All 362 steps</summary>

```text
 step  utterance        action
    1  div from left    NoOp
    2  9>0              NoOp
    3  move arm 4 0     MoveArm(4,0)
    4  write >          Write(>)
    5  bring down 9     NoOp
    6  move arm 3 -4    MoveArm(3,-4)
    7  write 9          Write(9)
    8  find mark        NoOp
    9  move E           MoveBody(1,0)
   10  move E           MoveBody(1,0)
   11  mark empty       NoOp
   12  find multiple    NoOp
   13  move E           MoveBody(1,0)
   14  multiple empty   NoOp
   15  find multiple    NoOp
   16  move E           MoveBody(1,0)
   17  multiple 3       NoOp
   18  find multiple    NoOp
   19  move E           MoveBody(1,0)
   20  multiple 2       NoOp
   21  find multiple    NoOp
   22  move E           MoveBody(1,0)
   23  multiple empty   NoOp
   24  0<3              NoOp
   25  move arm 0 -4    MoveArm(0,-4)
   26  write <          Write(<)
   27  find next        NoOp
   28  move W           MoveBody(-1,0)
   29  next empty       NoOp
   30  find next        NoOp
   31  move W           MoveBody(-1,0)
   32  next empty       NoOp
   33  digit 0          NoOp
   34  move arm -3 2    MoveArm(-3,2)
   35  write 0          Write(0)
   36  find multiple    NoOp
   37  move E           MoveBody(1,0)
   38  move E           MoveBody(1,0)
   39  multiple empty   NoOp
   40  copy m0          NoOp
   41  to s             NoOp
   42  move S           MoveBody(0,-1)
   43  move arm -3 -4   MoveArm(-3,-4)
   44  write 0          Write(0)
   45  clear marks      NoOp
   46  move arm 0 -3    MoveArm(0,-3)
   47  erase            Erase
   48  sub from right   NoOp
   49  9>0              NoOp
   50  borrow 0         NoOp
   51  9-0=9            NoOp
   52  to remainder     NoOp
   53  move S           MoveBody(0,-1)
   54  move S           MoveBody(0,-1)
   55  move arm -3 -4   MoveArm(-3,-4)
   56  write 9          Write(9)
   57  clear            NoOp
   58  move arm -3 -1   MoveArm(-3,-1)
   59  erase            Erase
   60  move arm -3 -2   MoveArm(-3,-2)
   61  erase            Erase
   62  find next        NoOp
   63  move N           MoveBody(0,1)
   64  next empty       NoOp
   65  find r           NoOp
   66  move S           MoveBody(0,-1)
   67  r 9              NoOp
   68  move up          NoOp
   69  move 9           NoOp
   70  move arm -4 -1   MoveArm(-4,-1)
   71  write 9          Write(9)
   72  move arm -3 -4   MoveArm(-3,-4)
   73  erase            Erase
   74  find v           NoOp
   75  move W           MoveBody(-1,0)
   76  v empty          NoOp
   77  find next        NoOp
   78  move N           MoveBody(0,1)
   79  next empty       NoOp
   80  bring down 8     NoOp
   81  move arm -2 -2   MoveArm(-2,-2)
   82  write 8          Write(8)
   83  find multiple    NoOp
   84  move E           MoveBody(1,0)
   85  multiple empty   NoOp
   86  9>3              NoOp
   87  move arm 0 -2    MoveArm(0,-2)
   88  write >          Write(>)
   89  form m2          NoOp
   90  copy m1          NoOp
   91  move arm 3 3     MoveArm(3,3)
   92  write 2          Write(2)
   93  move arm 2 3     MoveArm(2,3)
   94  write 3          Write(3)
   95  add from right   NoOp
   96  2+2=4            NoOp
   97  move arm 3 0     MoveArm(3,0)
   98  write 4          Write(4)
   99  carry 0          NoOp
  100  3+3=6            NoOp
  101  move arm 2 0     MoveArm(2,0)
  102  write 6          Write(6)
  103  carry 0          NoOp
  104  clear            NoOp
  105  move arm 2 3     MoveArm(2,3)
  106  erase            Erase
  107  move arm 3 3     MoveArm(3,3)
  108  erase            Erase
  109  move down        NoOp
  110  move 4           NoOp
  111  move arm 3 -3    MoveArm(3,-3)
  112  write 4          Write(4)
  113  move arm 3 0     MoveArm(3,0)
  114  erase            Erase
  115  move 6           NoOp
  116  move arm 2 -3    MoveArm(2,-3)
  117  write 6          Write(6)
  118  move arm 2 0     MoveArm(2,0)
  119  erase            Erase
  120  find v           NoOp
  121  move W           MoveBody(-1,0)
  122  v empty          NoOp
  123  find multiple    NoOp
  124  move E           MoveBody(1,0)
  125  multiple empty   NoOp
  126  9>6              NoOp
  127  move arm 0 -3    MoveArm(0,-3)
  128  write >          Write(>)
  129  form m3          NoOp
  130  copy m2          NoOp
  131  move arm 3 3     MoveArm(3,3)
  132  write 4          Write(4)
  133  move arm 2 3     MoveArm(2,3)
  134  write 6          Write(6)
  135  add from right   NoOp
  136  4+2=6            NoOp
  137  move arm 3 0     MoveArm(3,0)
  138  write 6          Write(6)
  139  carry 0          NoOp
  140  6+3=9            NoOp
  141  move arm 2 0     MoveArm(2,0)
  142  write 9          Write(9)
  143  carry 0          NoOp
  144  clear            NoOp
  145  move arm 2 3     MoveArm(2,3)
  146  erase            Erase
  147  move arm 3 3     MoveArm(3,3)
  148  erase            Erase
  149  move down        NoOp
  150  move 6           NoOp
  151  move arm 3 -4    MoveArm(3,-4)
  152  write 6          Write(6)
  153  move arm 3 0     MoveArm(3,0)
  154  erase            Erase
  155  move 9           NoOp
  156  move arm 2 -4    MoveArm(2,-4)
  157  write 9          Write(9)
  158  move arm 2 0     MoveArm(2,0)
  159  erase            Erase
  160  find v           NoOp
  161  move W           MoveBody(-1,0)
  162  v empty          NoOp
  163  find multiple    NoOp
  164  move E           MoveBody(1,0)
  165  multiple empty   NoOp
  166  9=9              NoOp
  167  8>6              NoOp
  168  move arm 0 -4    MoveArm(0,-4)
  169  write >          Write(>)
  170  find multiple    NoOp
  171  move S           MoveBody(0,-1)
  172  multiple empty   NoOp
  173  form m4          NoOp
  174  copy m3          NoOp
  175  move arm 3 4     MoveArm(3,4)
  176  write 6          Write(6)
  177  move arm 2 4     MoveArm(2,4)
  178  write 9          Write(9)
  179  add from right   NoOp
  180  6+2=8            NoOp
  181  move arm 3 1     MoveArm(3,1)
  182  write 8          Write(8)
  183  carry 0          NoOp
  184  find addcarry    NoOp
  185  move N           MoveBody(0,1)
  186  addcarry empty   NoOp
  187  9+3=12           NoOp
  188  move arm 2 0     MoveArm(2,0)
  189  write 2          Write(2)
  190  carry 1          NoOp
  191  move arm 1 4     MoveArm(1,4)
  192  write 1          Write(1)
  193  bring down 1     NoOp
  194  move arm 1 0     MoveArm(1,0)
  195  write 1          Write(1)
  196  clear            NoOp
  197  move arm 1 4     MoveArm(1,4)
  198  erase            Erase
  199  move arm 2 3     MoveArm(2,3)
  200  erase            Erase
  201  move arm 3 3     MoveArm(3,3)
  202  erase            Erase
  203  move down        NoOp
  204  move 8           NoOp
  205  to multiple      NoOp
  206  move S           MoveBody(0,-1)
  207  move arm 3 -4    MoveArm(3,-4)
  208  write 8          Write(8)
  209  move arm 3 1     MoveArm(3,1)
  210  erase            Erase
  211  move 2           NoOp
  212  move arm 2 -4    MoveArm(2,-4)
  213  write 2          Write(2)
  214  move arm 2 1     MoveArm(2,1)
  215  erase            Erase
  216  move 1           NoOp
  217  move arm 1 -4    MoveArm(1,-4)
  218  write 1          Write(1)
  219  move arm 1 1     MoveArm(1,1)
  220  erase            Erase
  221  find v           NoOp
  222  move W           MoveBody(-1,0)
  223  v empty          NoOp
  224  find multiple    NoOp
  225  move E           MoveBody(1,0)
  226  multiple empty   NoOp
  227  0<1              NoOp
  228  move arm 0 -4    MoveArm(0,-4)
  229  write <          Write(<)
  230  find next        NoOp
  231  move N           MoveBody(0,1)
  232  next empty       NoOp
  233  find next        NoOp
  234  move W           MoveBody(-1,0)
  235  next 0           NoOp
  236  digit 3          NoOp
  237  move arm -3 4    MoveArm(-3,4)
  238  write 3          Write(3)
  239  find mark        NoOp
  240  move S           MoveBody(0,-1)
  241  mark <           NoOp
  242  find multiple    NoOp
  243  move E           MoveBody(1,0)
  244  multiple empty   NoOp
  245  copy m3          NoOp
  246  move arm -3 -2   MoveArm(-3,-2)
  247  write 6          Write(6)
  248  move arm -4 -2   MoveArm(-4,-2)
  249  write 9          Write(9)
  250  clear marks      NoOp
  251  move arm 0 -1    MoveArm(0,-1)
  252  erase            Erase
  253  move arm 0 -2    MoveArm(0,-2)
  254  erase            Erase
  255  move arm 0 -3    MoveArm(0,-3)
  256  erase            Erase
  257  move arm 0 -4    MoveArm(0,-4)
  258  erase            Erase
  259  sub from right   NoOp
  260  8>6              NoOp
  261  borrow 0         NoOp
  262  8-6=2            NoOp
  263  move arm -3 -4   MoveArm(-3,-4)
  264  write 2          Write(2)
  265  9=9              NoOp
  266  borrow 0         NoOp
  267  9-9=0            NoOp
  268  move arm -4 -4   MoveArm(-4,-4)
  269  write 0          Write(0)
  270  find next        NoOp
  271  move W           MoveBody(-1,0)
  272  next empty       NoOp
  273  clear            NoOp
  274  move arm -3 -1   MoveArm(-3,-1)
  275  erase            Erase
  276  move arm -3 -2   MoveArm(-3,-2)
  277  erase            Erase
  278  move arm -2 -1   MoveArm(-2,-1)
  279  erase            Erase
  280  move arm -2 -2   MoveArm(-2,-2)
  281  erase            Erase
  282  find next        NoOp
  283  move N           MoveBody(0,1)
  284  next empty       NoOp
  285  find r           NoOp
  286  move S           MoveBody(0,-1)
  287  r 2              NoOp
  288  move up          NoOp
  289  move 2           NoOp
  290  move arm -3 -1   MoveArm(-3,-1)
  291  write 2          Write(2)
  292  move arm -2 -4   MoveArm(-2,-4)
  293  erase            Erase
  294  move 0           NoOp
  295  move arm -4 -1   MoveArm(-4,-1)
  296  write 0          Write(0)
  297  move arm -3 -4   MoveArm(-3,-4)
  298  erase            Erase
  299  find v           NoOp
  300  move W           MoveBody(-1,0)
  301  v empty          NoOp
  302  find next        NoOp
  303  move N           MoveBody(0,1)
  304  next empty       NoOp
  305  bring down 7     NoOp
  306  move arm -1 -2   MoveArm(-1,-2)
  307  write 7          Write(7)
  308  find multiple    NoOp
  309  move E           MoveBody(1,0)
  310  multiple 2       NoOp
  311  find multiple    NoOp
  312  move E           MoveBody(1,0)
  313  multiple empty   NoOp
  314  0=0              NoOp
  315  2<3              NoOp
  316  move arm 0 -2    MoveArm(0,-2)
  317  write <          Write(<)
  318  digit 0          NoOp
  319  move arm -3 4    MoveArm(-3,4)
  320  write 0          Write(0)
  321  copy m0          NoOp
  322  move arm -3 -3   MoveArm(-3,-3)
  323  write 0          Write(0)
  324  clear marks      NoOp
  325  move arm 0 -2    MoveArm(0,-2)
  326  erase            Erase
  327  sub from right   NoOp
  328  7>0              NoOp
  329  borrow 0         NoOp
  330  7-0=7            NoOp
  331  to remainder     NoOp
  332  move S           MoveBody(0,-1)
  333  move arm -3 -4   MoveArm(-3,-4)
  334  write 7          Write(7)
  335  2>0              NoOp
  336  borrow 0         NoOp
  337  2-0=2            NoOp
  338  move arm -4 -4   MoveArm(-4,-4)
  339  write 2          Write(2)
  340  find next        NoOp
  341  move W           MoveBody(-1,0)
  342  next 0           NoOp
  343  0=0              NoOp
  344  borrow 0         NoOp
  345  0-0=0            NoOp
  346  write 0          Write(0)
  347  find next        NoOp
  348  move W           MoveBody(-1,0)
  349  next empty       NoOp
  350  clear            NoOp
  351  move arm -3 -1   MoveArm(-3,-1)
  352  erase            Erase
  353  move arm -2 -1   MoveArm(-2,-1)
  354  erase            Erase
  355  move arm -1 -1   MoveArm(-1,-1)
  356  erase            Erase
  357  move arm -1 -2   MoveArm(-1,-2)
  358  erase            Erase
  359  find next        NoOp
  360  move N           MoveBody(0,1)
  361  next 0           NoOp
  362  submit           Submit
```

</details>

## 9. Names in the files, and printing any demonstration

Paths are from the repository's root; code is under `src/ssap_arithmetic/`.

| In this document | In the files |
| --- | --- |
| with utterances / without utterances | the workspace settings `utterances: U1` (with `max_utterance_length: 14` and `noop: true`) / `utterances: U0`; each set's conditions, such as `"9x9 U1"`, in `data/specifications/*.yaml` |
| 5×5, 9×9, 13×13 view | `fov: [2, 2]`, `fov: [4, 4]`, `fov: [6, 6]` (the radii h) |
| the workspace, its actions and the end of a problem | `environments/workspace.py` (`WorkspaceEnvironment`); its settings, `WorkspaceSettings`, in `environments/settings.py` |
| reading the answer | `bundles/arithmetic/answers.py` |
| the teacher | `ProceduralTeacher` in `teachers/teacher.py`; its settings, `TeacherSettings`, in `teachers/settings.py` |
| the teacher's settings | `teacher: {levels: [plan, semantic, subgoal, step], hand_back: after_next_step, off_problem: move_back}` in each `data/specifications/*.yaml`, and the default `knowledge: fixed` (what the teacher knows, `teachers/knowledge.py`). `off_problem: move_back` is the walk that stays on the problem; `hand_back` matters only for repairs |
| how the teacher moves | `teachers/motion.py`: `approach`, and `approach_keeping` for the walk that stays on the problem |
| semantic step, plan, thought, sub-goal, look | in `teachers/procedure.py`: `p.step(say=...)`, `p.plan`, the step's `say`, `p.say` / `p.write(..., say=...)` / `p.erase`, a `p.read` of an unknown cell |
| rows of the layouts | the fields of each `layout.yaml`; multiplication's addition rows are `addcarry`, `partial`, `total`, `addline`, `sum`; division's are `quotient`, `ab` (a against b), `borrows`, `v`, `s`, `remainder`, `addcarry`, `top`, `addb`, `sum`, `m1` to `m9` and `vs1` to `vs9` (the comparison marks) |
| the procedures | `procedure.py` beside each layout, in `bundles/arithmetic/addition/`, `subtraction/`, `multiplication/` and `division/` |
| the utterances | `templates.yaml` beside each procedure; the narration of actions and the rule that would split a long utterance in `teachers/utterances.py` |
| the step limit | `step_limit: {times_teacher_steps: 1.5}` in `configs/shared/validation.yaml`, `testing.yaml` and `holdout.yaml` |
| the teacher's steps T | `t_teach`: stored for every problem and condition in each set's `data/<part>/teacher-pass.json`, and the measurement `t_teach` of every test |

To print the demonstration of any problem, run from the repository's root, with `src` on the
Python path or the package installed:

```python
import math

from ssap_arithmetic.tasks import load_task
from ssap_arithmetic.teachers import demonstrate

# or Subtraction, Multiplication or Division
task = load_task("ssap_arithmetic.bundles.arithmetic.addition:Addition")
problem = task.problem(47, 5)
workspace = {
    "fov": [4, 4],  # the 9x9 view
    "step_limit": {"steps": 100_000},
    "utterances": "U1",  # with utterances
    "max_utterance_length": 14,
    "noop": True,
}
teacher = {
    "levels": ["plan", "semantic", "subgoal", "step"],
    "hand_back": "after_next_step",
    "off_problem": "move_back",
}

record = demonstrate(task, workspace, teacher, problem.inputs, record_id="47+5")
for n, step in enumerate(record.steps, start=1):
    action = dict(step.executed_actions["student"])
    print(n, action.pop("utterance", ""), action)
print("steps:", len(record.steps), "step limit:", math.ceil(1.5 * len(record.steps)))
```

For a demonstration without utterances, use `{"fov": [4, 4], "step_limit": {"steps": 100_000}}`.
This step limit only bounds the demonstration; the teacher never needs it.
