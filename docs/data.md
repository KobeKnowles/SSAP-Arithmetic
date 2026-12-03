# Problems and sets

This document gives the complete sampling rules of the study: the problems, the ranges of
operand length, the shortest problems, the uniform and targeted samples, the structural families
as the code defines them, the validation set, how the sets are kept apart from each other and
from training, how training draws its problems, the number of problems in every set, and how
every set is rebuilt from its specification. The names of the files and settings are matched to
the names used here in the last section.

Contents:

1. [Problems](#1-problems)
2. [Ranges and length pairs](#2-ranges-and-length-pairs)
3. [The shortest problems](#3-the-shortest-problems)
4. [The uniform sample](#4-the-uniform-sample)
5. [The targeted sample and the structural families](#5-the-targeted-sample-and-the-structural-families)
6. [The validation set](#6-the-validation-set)
7. [The sets of each round, and their counts](#7-the-sets-of-each-round-and-their-counts)
8. [Keeping sources apart](#8-keeping-sources-apart)
9. [How training draws its problems](#9-how-training-draws-its-problems)
10. [Rebuilding the sets from their specifications](#10-rebuilding-the-sets-from-their-specifications)
11. [Names in the files](#11-names-in-the-files)

## 1. Problems

- A problem is an operation (+, −, ×, ÷) and two non-negative integers a and b, in that order.
- **Valid problems:** subtraction needs a ≥ b; division needs b > 0 and includes a < b.
- **The exact result** is a + b, a − b, a × b, or, for division, the quotient and remainder (q, r)
  with a = bq + r and 0 ≤ r < b.
- **Lengths.** len(n) is the number of decimal digits of n, with len(0) = 1. A problem's
  **length pair** is (len(a), len(b)) and its **operand length** is L = max(len(a), len(b)). For
  division, a is the dividend and b the divisor.
- **The source** of a problem is its operation and its unordered pair of operands, so a + b and
  b + a share a source. In code it is the triple (operation, min(a, b), max(a, b)); the sets'
  membership files store each source as the SHA-256 digest of that triple written as compact
  JSON (for example `["+",5,47]`), so they hold no problem in readable form.

## 2. Ranges and length pairs

Three ranges of operand length, as in the paper's table of ranges and sets:

| Range | +, −, × | ÷ | Used for |
| --- | --- | --- | --- |
| Formation range | L = 1 to 5 | len(a) = 1 to 5, len(b) = 1 to 3 | training, the validation set and the in-range test set |
| Longer lengths | L = 6 to 8 | len(a) = 6 to 8, len(b) = 1 to 4 | the longer-length test set |
| Holdout lengths | L = 9 to 12 | len(a) = 9 to 12, len(b) = 1 to 6 | the first and second holdouts |

For +, − and × a range's length pairs are every (len(a), len(b)) with both lengths at least 1 and
the larger in the range. A length pair is used only if it has a valid problem, so subtraction
uses only pairs with len(a) ≥ len(b). The number of length pairs used:

| | + and × | − | ÷ |
| --- | ---: | ---: | ---: |
| Formation range (training) | 25 | 15 | 15 |
| of which the shortest problems' pairs | 3 | 2 | 3 |
| Formation range without them (validation set, in-range test set) | 22 | 13 | 12 |
| Longer lengths | 39 | 21 | 12 |
| Holdout lengths | 80 | 42 | 24 |

## 3. The shortest problems

The shortest problems are those with length pairs (1, 1), (1, 2) and (2, 1), every one of them:

| | (1, 1) | (1, 2) | (2, 1) | All |
| --- | ---: | ---: | ---: | ---: |
| Addition | 100 | 900 | 900 | 1,900 |
| Subtraction | 55 | — | 900 | 955 |
| Multiplication | 100 | 900 | 900 | 1,900 |
| Division | 90 | 900 | 810 | 1,800 |

They are the one exception to keeping sets and training apart: **training may draw any of
them, and no set holds any of them**. Their length pairs are left out of the validation set,
the test sets and the holdouts, and their sources are never reserved.

**The sample of the shortest problems.** A fixed sample of them is used where an evaluation
needs the shortest problems ([training.md](training.md)): the staged curriculum's first stage is
validated on it, and every evaluation of every configuration also records the agent's accuracy
on it. Each problem has a **kind**: its length pair, its structural families
([section 5](#5-the-targeted-sample-and-the-structural-families)), the number of digits of its
answer (of the quotient, for division), and whether it is a special case (an operand of 0, a
factor of 1 in multiplication, a divisor of 1 in division, or a difference of 0 in subtraction).
The sample keeps 8 problems of each kind, chosen by seed, and every problem of a kind that has
fewer: 88 problems for addition, 48 for subtraction, 110 for multiplication and 120 for
division. The sample is the same in the sets of every round.

## 4. The uniform sample

Every test set and holdout holds a uniform sample:

- **20 problems at each length pair** of its range that has a valid problem, the shortest
  problems' pairs left out, and **5 at (2, 2)**. Of the test sets and holdouts, only the in-range
  test set has the pair (2, 2), so only it has a pair with 5.
- **Each problem** is drawn by drawing each operand uniformly among the integers with exactly its
  number of digits (0 to 9 for one digit, 10 to 99 for two, and so on), and drawing both again
  until the problem is valid (a ≥ b for subtraction, b > 0 for division). So every valid problem
  at the length pair is equally likely.
- A problem whose source is already in the round's sets, in either operand order, is rejected and
  drawn again at the same length pair ([section 8](#8-keeping-sources-apart)).

## 5. The targeted sample and the structural families

### The families as coded

Each family is decided from the digits alone, by doing the standard written calculation column
by column from the ones, with the digits present at each step. Families may overlap, and some
problems belong to none.

**Addition.** The operand columns run from the ones column to the highest column of either
operand, a missing digit counting as 0. Each column produces an outgoing carry when its two
digits and the incoming carry sum to 10 or more. A final carry out of the highest column makes
the answer's extra digit but is not a column of its own. The **carry-chain length** is the
longest run of consecutive columns that produce a carry (0 if none does).

- **Isolated carry:** the carry-chain length is exactly 1. There may be several carries, none of
  them in adjacent columns.
- **Full-length carry:** there are at least two columns, and every column produces a carry, as in
  99 + 99.

**Subtraction.** The borrowing is the standard one: when the current top digit is smaller than
the digit below it, find the nearest non-zero digit to the left, reduce it by one, replace the
zeros in between by nines, and add ten to the current digit. The digits used are those present
when each borrow happens, after earlier borrows changed them. Each borrow crosses some number of
zeros.

- **Borrowing without crossing zero:** at least one borrow, and every borrow takes from the
  adjacent column (crosses no zero).
- **Borrowing through zero:** at least one borrow crosses one or more zeros, as in 402 − 7.

**Multiplication.** One partial product for each digit of b, from the ones digit.

- **Partial-product carry:** forming some partial product produces a non-zero carry: for some
  digit d of b and some digit x of a, (x × d + the carry in) ≥ 10, counting the carry out of a's
  last digit, so 5 × 5 = 25 belongs.
- **Running-total carry:** adding some partial product to the running total produces a carry. The
  running total starts at 0; each digit d of b at place p gives the partial product a × d × 10^p,
  which is added column by column as in addition (a zero digit's partial product is 0 and is
  added too, and never carries).

**Division.** Let q and r be the quotient and remainder of a ÷ b, and read q without leading
zeros.

- **Zero quotient:** q = 0, that is a < b.
- **Internal quotient zero:** q > 0 and q has a 0 between its first and last non-zero digits.
- **Trailing quotient zero:** q > 0 and q ends in 0.
- **Positive quotient, zero remainder:** q > 0 and r = 0. The remainder is the final one, not a
  partial remainder.

Each problem of every set carries its families. When a set is verified, these labels are compared
with the labels that the teacher's own procedure gives for the same problem (from the carries,
borrows and quotient digits it actually writes), and they must agree.

### Where each family can occur

A family is targeted at a length pair only if the pair can hold a member, by these constraints
(checked against an exhaustive search of every pair up to three digits but (3, 3)):

| Family | Length pairs that can hold a member |
| --- | --- |
| Isolated carry | every pair |
| Full-length carry | L ≥ 2 |
| Borrowing without crossing zero | len(a) ≥ 2 (and len(a) ≥ len(b), as for every subtraction) |
| Borrowing through zero | len(a) ≥ 3 |
| Partial-product carry | every pair |
| Running-total carry | len(b) ≥ 2 |
| Zero quotient | len(a) ≤ len(b) |
| Internal quotient zero | len(a) ≥ len(b) + 2 |
| Trailing quotient zero | len(a) > len(b) |
| Positive quotient, zero remainder | len(a) ≥ len(b) |

### The targeted sample

Every test set and holdout holds a targeted sample: **50 problems for each structural family**,
spread over the length pairs of its range at which the family can occur, **from L = 3** (the
shortest problems' pairs and (2, 2) never take part). The 50 are split as evenly as possible over
those pairs, in their order: each pair gets ⌊50 / n⌋ or ⌈50 / n⌉ problems for n pairs, and a seed
chooses which pairs get the extra one. Over the 80 holdout pairs of addition, for example, 50
pairs get one problem and 30 get none.

| Set | Addition | Subtraction | Multiplication | Division |
| --- | --- | --- | --- | --- |
| In-range | 2 families × 50, each over 21 pairs | 2 × 50, over 12 pairs | partial-product carry over 21 pairs, running-total carry over 18 | zero quotient over 3 pairs, internal quotient zero 6, trailing quotient zero 8, zero remainder 9 |
| Longer-length | 2 × 50, over 39 pairs | 2 × 50, over 21 | 39 and 36 pairs | 3 families × 50, over 12 pairs each; no zero quotient, since a is always longer than b |
| Holdout | 2 × 50, over 80 pairs | 2 × 50, over 42 | 80 and 76 pairs | 3 × 50, over 24 pairs each |

Within a pair, each family's problems are drawn as follows; every proposal is checked against the
family's definition above, and a sampler may make at most 100,000 proposals for one problem:

- **Isolated carry and full-length carry** are drawn exactly uniformly among the family's members
  at the pair, with no rejection: the digits of each column, from the ones, are chosen with
  weights equal to the number of ways the remaining columns can be completed so that the problem
  is in the family.
- **Internal quotient zero, trailing quotient zero, and positive quotient with zero remainder**
  are drawn as a = bq + r: b uniformly among the integers of its length (never 0); then q ≥ 1
  uniformly among the values that keep a at its length and allow the remainder (r = 0 for zero
  remainder, 0 ≤ r < b otherwise); then r uniformly among the values that keep a at its length.
  A proposal outside the family is rejected. These draws are not exactly uniform over the
  family's members.
- **Every other family** (both subtraction families, both multiplication families, zero
  quotient) is drawn by uniform proposals at the pair, as in the uniform sample, rejected until
  the problem is in the family: uniform over the family's members at the pair.

A targeted problem may belong to other families too, and carries all its families. A family's
accuracy is read on its targeted problems and compared with accuracy on the uniform-sample
problems outside the family at the same length pairs.

## 6. The validation set

The validation set holds **160 problems per operation at L = 2 to 5**, within the formation range
and without the shortest problems:

| Operand length | Problems | Length pairs (+, ×) | (−) | (÷) |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 10 | 1: (2, 2) | 1 | 1 |
| 3 | 50 | 5 | 3 | 5 |
| 4 | 50 | 7 | 4 | 3 |
| 5 | 50 | 9 | 5 | 3 |

It is spread over length pairs and over combinations of families:

1. Each operand length's problems are split as evenly as possible over its length pairs, a seed
   choosing which pairs get the extra one.
2. Each pair's share is split as evenly as possible over the **signatures** found at that pair: a
   signature is the exact set of families a problem belongs to, the empty set included. A seed
   chooses which signatures get an extra problem; a signature that gets none is left out.
3. The signatures at a pair are found by a fixed survey: 20,000 proposals at the pair, from a
   generator with seed 0, taking in turn (a) a uniform problem as in the uniform sample;
   (b) "palette" operands, each with its digits drawn uniformly from a random range [lo, hi] and
   each digit replaced by 0 with a chance of 0, 1/2 or 9/10, the leading digit of an operand of
   two or more digits never 0; (c) a problem built for the operation: for addition, column by
   column from the ones, each column carrying with one random chance where its digits allow; for
   subtraction, the difference first (uniform at a random length from 1 to len(a)), then b
   uniform over the values that keep both lengths; for division, the quotient first (uniform or
   palette, with up to len(a) − len(b) + 1 digits), then b uniform at its length and r either 0
   or uniform below b; for multiplication, palette operands. Proposals that miss the length pair
   or are not valid are discarded. Every signature that a proposal shows is kept.
4. Each (pair, signature) is filled by proposals from the same mixture, its kind chosen at random
   for each proposal, accepted only when the problem's signature is exactly that signature.

For example, addition's 50 problems at L = 3 fall over 5 pairs and 3 signatures at each pair
(no family, isolated carry, full-length carry), 3 or 4 problems in each of the 15 cells. Division's
10 at (2, 2) fall over no family (3), positive quotient with zero remainder (3) and zero quotient
(4).

**Validation accuracy** is the share of problems solved, averaged with equal weight over the
validation set's length pairs (22 for addition and multiplication, 13 for subtraction, 12 for
division). It is 1 exactly when every validation problem is solved.

**The same validation set in every round.** The validation set is drawn first in every round,
with seeds that never changed, so the 160 problems of each operation are the same, byte for byte,
in the sets of the pilot runs, the baseline, the redesign and the control. Only the test sets
were drawn anew.

## 7. The sets of each round, and their counts

Each round's sets are drawn together: the validation set, the in-range test set and the
longer-length test set. The holdouts are drawn on their own.

| Sets | Operations | Drawn | Used |
| --- | --- | --- | --- |
| The pilot runs' | +, −, ×, ÷ | first | the pilot runs; their test sets were read by the curriculum comparison, so all test sets were drawn again before the baseline |
| The baseline's | +, −, ×, ÷ | second, with a new seed for its test sets | the baseline's runs; the search and the control's longer training also reject their sources in training |
| The redesign's | +, − | third, with a new seed, avoiding every earlier test set's sources | the redesign's runs; the main configuration's baseline agents only on its longer-length problems |
| The control's | +, − | fourth, with a new seed, avoiding every earlier test set's sources | the control's runs; earlier agents only on its longer-length problems |
| The first holdout | +, −, ×, ÷ | after the baseline's sets | tested after the redesign |
| The second holdout | +, − | after the control's sets, with a new seed | tested after the control, once per agent |

Counts per operation, each as uniform sample + targeted sample:

| Set | Addition | Subtraction | Multiplication | Division | All |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validation set | 160 | 160 | 160 | 160 | 640 |
| In-range test set | 525 (425 + 100) | 345 (245 + 100) | 525 (425 + 100) | 425 (225 + 200) | **1,820** |
| Longer-length test set | 880 (780 + 100) | 520 (420 + 100) | 880 (780 + 100) | 390 (240 + 150) | **2,670** |
| First holdout | 1,700 (1,600 + 100) | 940 (840 + 100) | 1,700 (1,600 + 100) | 630 (480 + 150) | **4,970** |
| Second holdout | 1,700 (1,600 + 100) | 940 (840 + 100) | — | — | **2,640** |
| The shortest problems | 1,900 | 955 | 1,900 | 1,800 | 6,555 |
| Their sample | 88 | 48 | 110 | 120 | 366 |

The pilot runs' and the baseline's test sets have these counts, cell for cell; only their
problems differ. The redesign's and the control's test sets have the counts of addition and
subtraction above:

| Test sets of | In-range | Longer-length |
| --- | ---: | ---: |
| The pilot runs | 1,820 | 2,670 |
| The baseline | 1,820 | 2,670 |
| The redesign (+, −) | 870 (525 + 345) | 1,400 (880 + 520) |
| The control (+, −) | 870 (525 + 345) | 1,400 (880 + 520) |

## 8. Keeping sources apart

The held-out sets share no source with the training of the agents they test, and the sets of one
round share no source with each other:

1. **Within a round.** All of a round's sets are drawn into one pool, in a fixed order: the
   validation set (L = 2, then 3, 4 and 5), the in-range test set, the longer-length test set;
   within a set the uniform sample first, then each family's targeted sample in the order of
   section 5; within a sample each length pair in turn, (len(a), len(b)) increasing with len(a)
   first. A draw whose source is already in the pool, in either operand order, is rejected and
   drawn again at the same length pair. So no source appears twice in a round's sets. If 1,000
   draws in a row are rejected, the build stops with an error: a count is never filled with
   repeats or with another pair's problems.
2. **Between rounds.** The redesign's sets were drawn into a pool that already held every source
   of the pilot runs' and the baseline's in-range and longer-length test sets, so they share no
   source with them. The control's pool also held the redesign's. The validation set is not drawn
   again ([section 6](#6-the-validation-set)), so it is the same in each round.
3. **The holdouts.** Each holdout was drawn into a pool holding the baseline's sets; their
   lengths, 9 to 12 digits, are beyond every other set's anyway. The second holdout was then
   checked, source by source, against every other round's sets, the first holdout's and the
   shortest problems; had any source been shared it would have been refused and drawn with
   another salt. None was.
4. **Reservation.** Each round's folder holds the digests of every source of its sets (and a
   holdout's folder, those of the holdout). Training holds only these digests, and asks of each
   problem only whether its source is among them.
5. **Training rejects reserved sources.** A run's training rejects every source of its round's
   sets (its validation set and both test sets) and of the first holdout. A rejected problem is
   drawn again at the same length pair. The baseline's runs, the search and the longer training
   reject the baseline's sets; the redesign's runs the redesign's; the control's runs the
   control's. The sets of other rounds are not rejected: that is why an agent trained before a
   set was drawn is tested only on that set's problems beyond the formation range, which training
   cannot draw. The second holdout's lengths, 9 to 12, are also beyond the formation range.
6. **The exception.** The shortest problems are never reserved and never in a set
   ([section 3](#3-the-shortest-problems)).
7. **Checks.** Before training, each run draws problems 0 to 9,999 from its training stream over
   the whole formation range (the main configuration's draws, with the run's seed) and checks that
   none has a reserved source; a run with one stops. Each run records every set it
   opens and is checked afterwards: a run opens only the sets its validation and its tests need,
   and a holdout is opened only for the holdout test.

## 9. How training draws its problems

Training draws new problems as it runs; it never reads a stored training set.

**The main configuration.** Training problem n of a run (n = 0, 1, 2, … over the whole run) is
drawn by a generator of its own, seeded from the run's training-problem seed and n alone:

1. a length pair, uniformly among the operation's formation pairs, the shortest problems' pairs
   included (25 pairs for addition and multiplication, 15 for subtraction and division);
2. operands uniformly at that pair, both drawn again until the problem is valid, as in the
   uniform sample;
3. if the problem's source is reserved, operands drawn again at the same length pair, up to
   1,000 times (past that the run stops with an error).

So the pair (1, 1) is drawn as often as (5, 5), 1 time in 25 for addition, and each of its 100
problems recurs often. Problems are drawn in blocks of 1,000, and the teacher
produces each one's demonstration under the run's view and utterance setting (in parallel
processes, which change no demonstration). Because problem n depends only on the seed and n, a
resumed run draws exactly the problems an uninterrupted run would have drawn, and returning to an
earlier checkpoint never draws a problem again.

**The staged curriculum.** Each stage draws from its own problems ([training.md](training.md)):

- the first stage draws only the shortest problems, as passes through their whole list: pass k
  is a fresh shuffle of the list, seeded from the run's training-problem seed and k, and problem
  n is item n mod N of pass ⌊n / N⌋, for N shortest problems;
- the stage of operand length k (k = 2, …, 5) draws from the formation pairs with L = k, the
  shortest problems' pairs left out: (2, 2) alone for k = 2;
- in each stage after the first, each problem is drawn from the stage's own pairs with
  probability 0.5, and otherwise from one of the earlier stages, each equally likely: the
  shortest problems (one of them uniformly, with replacement) or an earlier operand length's
  pairs;
- within a stage's pairs, a length pair is drawn uniformly, then operands as above, reserved
  sources rejected at the same pair.

## 10. Rebuilding the sets from their specifications

Every set is a deterministic function of a specification file, one for each draw: the pilot
runs', the baseline's (which also gives the first holdout), the redesign's, the control's, and
the second holdout's. The pilot runs' specification is the baseline's without its two redraws of
the test sets. Each specification gives the root seed (2026), the operations, the three ranges,
the shortest problems' pairs, the sample of the shortest problems (8 of each kind), and the
sets: the validation set's problems per operand length and that it is spread over signatures;
the uniform sample's 20 per pair and 5 at (2, 2); the targeted sample's 50 per family from
L = 3; the redraws; and the earlier rounds' sets to avoid.

**Seeds.** All seeds come from the root seed through one rule: the seed named s under a seed r is
the first 32 random bits of Python's `random.Random(f"{r}:{s}")`.

- Each sample of each set and operation (the uniform sample, each family's targeted sample, each
  operand length of the validation set) has its own seed, named by the operation, the set and the
  sample, so adding or moving another sample changes nothing else. The names that reach a seed
  are the sets' and samples' original labels ([glossary.md](glossary.md), "Seed labels").
- A **redraw** keeps every count and draws new problems, by adding a salt to the sample's name:
  salt 1 for the baseline's test sets (all four operations), 2 for the redesign's, 3 for the
  control's, none for the pilot runs'. The first holdout has salt 1 for division and none for the
  other operations; the second holdout has salt 1 for addition and subtraction. The validation set
  and the sample of the shortest problems have none, which is why they are the same in every
  round.
- Each length pair's problems come from a generator seeded from the sample's seed and the pair;
  each draw takes the next 63 bits of that generator as its own seed. The seeds that choose which
  pairs or signatures get an extra problem are named in the same way.
- Before any problem is drawn, one example is drawn from every length pair of every sample, to
  confirm that the pair can be filled; it reserves nothing.

**Verification.** After a build, the round's sets are verified from the stored files alone:
every file's SHA-256 against the round's manifest; every problem remade from its operands equals
the stored problem; every length pair holds its count; no source is in two sets of the round, in
two samples of a set, twice in a sample, among the shortest problems, or in an earlier round's
test sets that the specification names; and every problem's families agree with the teacher's
procedure. Then the teacher demonstrates every problem, the shortest problems included, under
each view with and without utterances; every demonstration must end with the exact answer, and
its number of steps, which sets the step limit ([teacher.md](teacher.md)), is stored with the
sets. An utterance longer than 14 characters would stop the demonstrations, and when a holdout's
demonstrations are made, the longest utterance over its demonstrations and the baseline's sets
must be exactly 14 characters.

**The holdouts** are built in two steps: the problems, drawn and verified (the second holdout also
checked, source by source, against every other folder's membership file and the shortest
problems), then the teacher's demonstrations of them. A build refuses a folder that already
exists, so a set never changes once built; rebuilding means building into a new folder and
comparing.

Rebuilt into an empty folder (with copies of the earlier rounds' folders that a specification
avoids), every set file and every membership file of the four rounds comes out byte for byte
identical to the committed one. Each operation's store also holds a small `manifest.json`, which
is written with the platform's line endings; the committed ones end in LF, so on Windows these
files, and the round manifest's digests of them, differ.

## 11. Names in the files

Paths are from the repository's root; code is under `src/ssap_arithmetic/`.

| In this document | In the files |
| --- | --- |
| a round's sets: the pilot runs', the baseline's, the redesign's, the control's | the folders (each a round's *part*) `data/pilot/`, `data/baseline/`, `data/redesign/`, `data/control/` |
| the first holdout, the second holdout | the folders `data/holdout-1/`, `data/holdout-2/` |
| a set of one operation | `data/<part>/<operation>/collections/<set>.jsonl` |
| validation set (at operand length k) | the sets `validation-L2` to `validation-L5`; the assessment `validation` reads all four |
| in-range test set, longer-length test set, holdout | the sets `in-range`, `longer-length`, `holdout` |
| the shortest problems, their sample | `shortest`, `shortest-sample` (listed under `unreserved` in the manifests, by length pair; the sample by problem id) |
| uniform sample, targeted sample (family f) | the groups `uniform`, `targeted/<f>`, with f such as `isolated-carry` or `internal-quotient-zero` |
| validation spread over signatures | `stratified: true`; the group `signatures` |
| formation range, longer lengths, holdout lengths | `ranges`: `formation`, `longer-length`, `holdout` |
| a redraw with salt k | `reseed: {<set>: {<operation>: k}}`, appending `#reseed<k>` to the sample's seed name |
| the earlier rounds' sets to avoid | `against` |
| the specification files | in `data/specifications/`: `pilot.yaml`, `baseline.yaml` (the baseline's sets and the first holdout), `redesign.yaml`, `control.yaml`, `holdout-2.yaml` |
| a round's membership file, manifest, teacher's step counts | `reserved.txt`, `manifest.json`, `teacher-pass.json` (T is `t_teach`) |
| the teacher's settings for the demonstrations; the step limit of a demonstration made while building | `teacher` and `pass_budget` in each specification |
| the shortest problems' kind | `kind` in `bundles/arithmetic/sampling.py` |
| the families | `bundles/arithmetic/families.py` |
| the samplers, the survey of signatures, the length pairs that can hold a family | `bundles/arithmetic/sampling.py`: the samplers `uniform`, `family` and `signature`; `signatures`; `possible` |
| a specification turned into a plan of sets, groups and cells | `study/sets/expand.py` (`expand`); `data/plan.py` (`Plan`, `allocate`, `group_seed`, `SEED_LABELS`) |
| building, verifying, the holdouts, the membership digests | `data/build.py`, `data/verify.py`, `data/holdout.py`, `data/membership.py` |
| the training draws | `data/stream.py` (`TrainingStream`); the stages' pairs from `training_bands` in `study/sets/expand.py` (`L2` to `L5`, `shortest`, `all`) |
| the check of the training stream; the check of what a run opened | the guards `protected-sources` (with `draws: 10000` in the run settings) and `collection-access`, in `diagnostics/checks/data.py`; the access log, `data/access.py` |

A sample's seed name is `<operation>/<set label>/<group label>`, as in
`addition/interpolation/broad` for the in-range test set's uniform sample, and a length pair's
name is `lengths=<len(a)>,<len(b)>`. Each problem's provenance in the set files names its group
by the same labels.

The commands, run from the repository's root (`--root` builds into another folder, which must
hold the earlier rounds' folders that a specification avoids; `--workers` sets the processes
that make the teacher's demonstrations):

```text
python -m ssap_arithmetic.study.sets build --part pilot --specification data/specifications/pilot.yaml
python -m ssap_arithmetic.study.sets build --part baseline
python -m ssap_arithmetic.study.sets verify --part baseline --workers 8
python -m ssap_arithmetic.study.sets build --part redesign --specification data/specifications/redesign.yaml
python -m ssap_arithmetic.study.sets build --part control --specification data/specifications/control.yaml
python -m ssap_arithmetic.study.sets build-holdout --part holdout-1 --workers 8
python -m ssap_arithmetic.study.sets build-holdout --part holdout-2 --workers 8 --specification data/specifications/holdout-2.yaml
```

`build` draws a round's sets and verifies them without the teacher; `verify` verifies them again
and makes the teacher's demonstrations, writing `teacher-pass.json`; `build-holdout` builds a
holdout and makes its demonstrations. `--specification` is `data/specifications/baseline.yaml`
unless given. `build` and `build-holdout` refuse a folder that exists already.
