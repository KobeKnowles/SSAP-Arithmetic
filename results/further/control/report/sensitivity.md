# The δ rule: sensitivity to δ and to the threshold of 0.99

Script: src/ssap_arithmetic/study/control/sensitivity.py (its docstring says what each check does).
Check of the reported setting against the published reports: 0 disagreements.

## 1. Verdicts on reaching the threshold that differ from δ = 0.05, reaching 0.99

| Round | Configuration | Operation | (δ, threshold) | Reported | New |
| --- | --- | --- | --- | --- | --- |
| 2 | 13x13 view | multiplication | (0.02, 0.99) | holds | fails |
| 2 | 64 latents | division | (0.1, 0.95) | fails | holds |
| 2 | burn-in | division | (0.1, 0.95) | fails | holds |
| 3 | U0 | addition | (0.02, 0.99) | holds | fails |
| 3 | U0 | subtraction | (0.02, 0.99) | holds | fails |

## 2. Scopes (largest L) that differ

| Round | Configuration | Operation | (δ, threshold) | Reported | New |
| --- | --- | --- | --- | --- | --- |
| 3 | 5x5 view | addition | (0.02, 0.95) | 7 | 6 |
| 3 | 5x5 view | addition | (0.02, 0.99) | 7 | 6 |
| 3 | 5x5 view | addition | (0.1, 0.95) | 7 | 8 |
| 3 | 5x5 view | addition | (0.1, 0.99) | 7 | 8 |
| 3 | 5x5 view | subtraction | (0.02, 0.95) | 6 | 5 |
| 3 | 5x5 view | subtraction | (0.02, 0.99) | 6 | 5 |
| 3 | U0 | addition | (0.1, 0.95) | 5 | 6 |
| 3 | U0 | addition | (0.1, 0.99) | 5 | 6 |
| 3 | U0 | subtraction | (0.1, 0.95) | 5 | 6 |
| 3 | U0 | subtraction | (0.1, 0.99) | 5 | 6 |
| 3 | 64 latents | addition | (0.02, 0.95) | 6 | 5 |
| 3 | 64 latents | addition | (0.02, 0.99) | 6 | 5 |
| 3 | 64 latents | subtraction | (0.1, 0.95) | 5 | 6 |
| 3 | 64 latents | subtraction | (0.1, 0.99) | 5 | 6 |
| 4 | 5x5 view at 3e-4 | addition | (0.02, 0.95) | 6 | 5 |
| 4 | 5x5 view at 3e-4 | addition | (0.02, 0.99) | 6 | 5 |
| 4 | 5x5 view at 3e-4 | addition | (0.1, 0.95) | 6 | 7 |
| 4 | 5x5 view at 3e-4 | addition | (0.1, 0.99) | 6 | 7 |
| 4 | 5x5 view at 3e-4 | subtraction | (0.1, 0.95) | 5 | 6 |
| 4 | 5x5 view at 3e-4 | subtraction | (0.1, 0.99) | 5 | 6 |

## 3. Holdout widening for scopes reaching L = 8

| Round | Configuration | Operation | (δ, threshold) | Scope | Widened to | L | Accuracy [95% CI] | Diff. low | Holds | First fails |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 5x5 view | addition | (0.1, 0.95) | 8 | 10 | 9 | 0.953 [0.930, 0.976] | -0.059 | holds | 11 |
| 3 | 5x5 view | addition | (0.1, 0.95) | 8 | 10 | 10 | 0.937 [0.907, 0.967] | -0.082 | holds | 11 |
| 3 | 5x5 view | addition | (0.1, 0.95) | 8 | 10 | 11 | 0.915 [0.868, 0.962] | -0.121 | fails | 11 |
| 3 | 5x5 view | addition | (0.1, 0.95) | 8 | 10 | 12 | 0.903 [0.860, 0.946] | -0.129 | fails | 11 |
| 3 | 5x5 view | addition | (0.1, 0.99) | 8 | 10 | 9 | 0.953 [0.930, 0.976] | -0.059 | holds | 11 |
| 3 | 5x5 view | addition | (0.1, 0.99) | 8 | 10 | 10 | 0.937 [0.907, 0.967] | -0.082 | holds | 11 |
| 3 | 5x5 view | addition | (0.1, 0.99) | 8 | 10 | 11 | 0.915 [0.868, 0.962] | -0.121 | fails | 11 |
| 3 | 5x5 view | addition | (0.1, 0.99) | 8 | 10 | 12 | 0.903 [0.860, 0.946] | -0.129 | fails | 11 |

## 4. Family and teacher-agreement verdicts that differ

| Table | Round | Configuration | Operation | (δ, threshold) | Collection | Family or measure | Reported | New |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline families | 2 | main | subtraction | (0.02, 0.95) | in-range | borrowing-without-crossing-zero | holds | fails |
| baseline agreement | 2 | main | subtraction | (0.02, 0.95) | in-range | teacher agreement | holds | fails |
| baseline families | 2 | main | subtraction | (0.02, 0.99) | in-range | borrowing-without-crossing-zero | holds | fails |
| baseline agreement | 2 | main | subtraction | (0.02, 0.99) | in-range | teacher agreement | holds | fails |
| baseline families | 2 | main | division | (0.02, 0.95) | in-range | internal-quotient-zero | holds | fails |
| baseline agreement | 2 | main | division | (0.02, 0.95) | in-range | teacher agreement | holds | fails |
| baseline families | 2 | main | division | (0.02, 0.99) | in-range | internal-quotient-zero | holds | fails |
| baseline agreement | 2 | main | division | (0.02, 0.99) | in-range | teacher agreement | holds | fails |
| baseline families | 2 | main | division | (0.1, 0.95) | in-range | positive-quotient-zero-remainder | fails | holds |
| baseline families | 2 | main | division | (0.1, 0.99) | in-range | positive-quotient-zero-remainder | fails | holds |
| redesign families | 3 | 5x5 view | addition | (0.02, 0.95) | longer-length | full-length-carry | holds | fails |
| redesign families | 3 | 5x5 view | addition | (0.02, 0.99) | longer-length | full-length-carry | holds | fails |
| redesign families | 3 | 5x5 view | subtraction | (0.02, 0.95) | longer-length | borrowing-without-crossing-zero | holds | fails |
| redesign families | 3 | 5x5 view | subtraction | (0.02, 0.99) | longer-length | borrowing-without-crossing-zero | holds | fails |
| redesign families | 3 | 5x5 view | subtraction | (0.1, 0.95) | longer-length | borrowing-through-zero | fails | holds |
| redesign families | 3 | 5x5 view | subtraction | (0.1, 0.99) | longer-length | borrowing-through-zero | fails | holds |
| redesign agreement | 3 | D1 | addition | (0.02, 0.95) | longer-length | teacher agreement | holds | fails |
| redesign agreement | 3 | D1 | addition | (0.02, 0.99) | longer-length | teacher agreement | holds | fails |
| redesign agreement | 3 | D1 | subtraction | (0.02, 0.95) | longer-length | teacher agreement | holds | fails |
| redesign agreement | 3 | D1 | subtraction | (0.02, 0.99) | longer-length | teacher agreement | holds | fails |
| redesign families | 3 | D1 | subtraction | (0.1, 0.95) | longer-length | borrowing-through-zero | fails | holds |
| redesign families | 3 | D1 | subtraction | (0.1, 0.99) | longer-length | borrowing-through-zero | fails | holds |
| redesign families | 3 | U0 | addition | (0.02, 0.95) | in-range | isolated-carry | holds | fails |
| redesign families | 3 | U0 | addition | (0.02, 0.95) | in-range | full-length-carry | holds | fails |
| redesign families | 3 | U0 | addition | (0.02, 0.99) | in-range | isolated-carry | holds | fails |
| redesign families | 3 | U0 | addition | (0.02, 0.99) | in-range | full-length-carry | holds | fails |
| redesign families | 3 | U0 | subtraction | (0.1, 0.95) | in-range | borrowing-through-zero | fails | holds |
| redesign families | 3 | U0 | subtraction | (0.1, 0.95) | longer-length | borrowing-through-zero | fails | holds |
| redesign agreement | 3 | U0 | subtraction | (0.1, 0.95) | longer-length | teacher agreement | fails | holds |
| redesign families | 3 | U0 | subtraction | (0.1, 0.99) | in-range | borrowing-through-zero | fails | holds |
| redesign families | 3 | U0 | subtraction | (0.1, 0.99) | longer-length | borrowing-through-zero | fails | holds |
| redesign agreement | 3 | U0 | subtraction | (0.1, 0.99) | longer-length | teacher agreement | fails | holds |
| redesign families | 3 | 13x13 view | addition | (0.02, 0.95) | in-range | full-length-carry | holds | fails |
| redesign families | 3 | 13x13 view | addition | (0.02, 0.95) | longer-length | isolated-carry | holds | fails |
| redesign families | 3 | 13x13 view | addition | (0.02, 0.99) | in-range | full-length-carry | holds | fails |
| redesign families | 3 | 13x13 view | addition | (0.02, 0.99) | longer-length | isolated-carry | holds | fails |
| redesign families | 3 | 13x13 view | addition | (0.1, 0.95) | longer-length | full-length-carry | fails | holds |
| redesign agreement | 3 | 13x13 view | addition | (0.1, 0.95) | longer-length | teacher agreement | fails | holds |
| redesign families | 3 | 13x13 view | addition | (0.1, 0.99) | longer-length | full-length-carry | fails | holds |
| redesign agreement | 3 | 13x13 view | addition | (0.1, 0.99) | longer-length | teacher agreement | fails | holds |
| redesign families | 3 | 13x13 view | subtraction | (0.02, 0.95) | longer-length | borrowing-without-crossing-zero | holds | fails |
| redesign families | 3 | 13x13 view | subtraction | (0.02, 0.99) | longer-length | borrowing-without-crossing-zero | holds | fails |
| redesign families | 3 | 13x13 view | subtraction | (0.1, 0.95) | longer-length | borrowing-through-zero | fails | holds |
| redesign families | 3 | 13x13 view | subtraction | (0.1, 0.99) | longer-length | borrowing-through-zero | fails | holds |
| redesign families | 3 | 64 latents | addition | (0.02, 0.95) | longer-length | isolated-carry | holds | fails |
| redesign families | 3 | 64 latents | addition | (0.02, 0.99) | longer-length | isolated-carry | holds | fails |
| redesign agreement | 3 | 64 latents | subtraction | (0.02, 0.95) | in-range | teacher agreement | holds | fails |
| redesign agreement | 3 | 64 latents | subtraction | (0.02, 0.99) | in-range | teacher agreement | holds | fails |
| redesign agreement | 3 | 64 latents | subtraction | (0.1, 0.95) | longer-length | teacher agreement | fails | holds |
| redesign agreement | 3 | 64 latents | subtraction | (0.1, 0.99) | longer-length | teacher agreement | fails | holds |
| redesign agreement | 3 | burn-in | subtraction | (0.02, 0.95) | in-range | teacher agreement | holds | fails |
| redesign agreement | 3 | burn-in | subtraction | (0.02, 0.99) | in-range | teacher agreement | holds | fails |
| redesign agreement | 3 | burn-in | subtraction | (0.1, 0.95) | longer-length | teacher agreement | fails | holds |
| redesign agreement | 3 | burn-in | subtraction | (0.1, 0.99) | longer-length | teacher agreement | fails | holds |
| redesign agreement | 3 | whole episodes | addition | (0.02, 0.95) | longer-length | teacher agreement | holds | fails |
| redesign agreement | 3 | whole episodes | addition | (0.02, 0.99) | longer-length | teacher agreement | holds | fails |
| redesign families | 3 | whole episodes | subtraction | (0.1, 0.95) | longer-length | borrowing-through-zero | fails | holds |
| redesign agreement | 3 | whole episodes | subtraction | (0.1, 0.95) | in-range | teacher agreement | fails | holds |
| redesign families | 3 | whole episodes | subtraction | (0.1, 0.99) | longer-length | borrowing-through-zero | fails | holds |
| redesign agreement | 3 | whole episodes | subtraction | (0.1, 0.99) | in-range | teacher agreement | fails | holds |
| control families | 4 | main (control's test problems) | addition | (0.02, 0.95) | longer-length | isolated-carry | holds | fails |
| control families | 4 | main (control's test problems) | addition | (0.02, 0.99) | longer-length | isolated-carry | holds | fails |
| control families | 4 | 5x5 view at 3e-4 | addition | (0.02, 0.95) | longer-length | isolated-carry | holds | fails |
| control families | 4 | 5x5 view at 3e-4 | addition | (0.02, 0.99) | longer-length | isolated-carry | holds | fails |
| control agreement | 4 | main (control's test problems) | subtraction | (0.1, 0.95) | longer-length | teacher agreement | fails | holds |
| control agreement | 4 | main (control's test problems) | subtraction | (0.1, 0.99) | longer-length | teacher agreement | fails | holds |
| control families | 4 | 5x5 view at 3e-4 | subtraction | (0.02, 0.95) | longer-length | borrowing-without-crossing-zero | holds | fails |
| control families | 4 | 5x5 view at 3e-4 | subtraction | (0.02, 0.95) | longer-length | borrowing-through-zero | holds | fails |
| control families | 4 | 5x5 view at 3e-4 | subtraction | (0.02, 0.99) | longer-length | borrowing-without-crossing-zero | holds | fails |
| control families | 4 | 5x5 view at 3e-4 | subtraction | (0.02, 0.99) | longer-length | borrowing-through-zero | holds | fails |

