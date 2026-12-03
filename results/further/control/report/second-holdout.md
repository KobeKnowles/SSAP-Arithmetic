# The second holdout: the report

## Agents

main 20, 5x5 view at 1e-4 20, 5x5 view at 3e-4 20, 9x9 view at 1e-4 20

main: the baseline's main configuration (9x9 view, 3e-4); 5x5 view at 1e-4: the redesign's 5x5 view; 5x5 view at 3e-4 and 9x9 view at 1e-4: the control's.

## The paired comparison: 5x5 view at 3e-4 against main (paired t)

| Operation | L | 5x5 view at 3e-4 | main | 5x5 view at 3e-4 - main [95 % interval] | t | df |
| --- | --- | --- | --- | --- | --- | --- |
| addition | 9 | 0.902 | 0.000 | 0.902 [0.835, 0.968] | 30.591 | 9 |
| addition | 10 | 0.871 | 0.000 | 0.871 [0.777, 0.965] | 21.011 | 9 |
| addition | 11 | 0.860 | 0.000 | 0.860 [0.762, 0.959] | 19.696 | 9 |
| addition | 12 | 0.837 | 0.000 | 0.837 [0.730, 0.943] | 17.829 | 9 |
| subtraction | 9 | 0.824 | 0.001 | 0.823 [0.761, 0.884] | 30.309 | 9 |
| subtraction | 10 | 0.775 | 0.000 | 0.775 [0.710, 0.841] | 26.762 | 9 |
| subtraction | 11 | 0.760 | 0.000 | 0.760 [0.677, 0.844] | 20.517 | 9 |
| subtraction | 12 | 0.747 | 0.000 | 0.747 [0.658, 0.836] | 18.989 | 9 |

## The level test: 5x5 view at 3e-4's accuracy against its level (uncut 95 % t-interval; holds when its lower end lies above the level less δ)

| Operation | Level | L | 5x5 view at 3e-4 [uncut 95 % interval] | n | Holds |
| --- | --- | --- | --- | --- | --- |
| addition | 0.85 | 9 | 0.902 [0.835, 0.968] | 10 | yes |
| addition | 0.85 | 10 | 0.871 [0.777, 0.965] | 10 | no |
| addition | 0.85 | 11 | 0.860 [0.762, 0.959] | 10 | no |
| addition | 0.85 | 12 | 0.837 [0.730, 0.943] | 10 | no |
| subtraction | 0.70 | 9 | 0.824 [0.763, 0.885] | 10 | yes |
| subtraction | 0.70 | 10 | 0.775 [0.710, 0.841] | 10 | yes |
| subtraction | 0.70 | 11 | 0.760 [0.677, 0.844] | 10 | yes |
| subtraction | 0.70 | 12 | 0.747 [0.658, 0.836] | 10 | yes |

The level test on addition holds for L = 9.

The level test on subtraction holds for L = 9 to 12.

## Accuracy at each L (mean [95 % t-interval, cut to 0 and 1], n)

| Group | Operation | L = 9 | L = 10 | L = 11 | L = 12 |
| --- | --- | --- | --- | --- | --- |
| main | addition | 0.000 [0.000, 0.000] (10) | 0.000 [0.000, 0.000] (10) | 0.000 [0.000, 0.000] (10) | 0.000 [0.000, 0.000] (10) |
| main | subtraction | 0.001 [0.000, 0.003] (10) | 0.000 [0.000, 0.000] (10) | 0.000 [0.000, 0.000] (10) | 0.000 [0.000, 0.000] (10) |
| 5x5 view at 1e-4 | addition | 0.946 [0.916, 0.975] (10) | 0.929 [0.890, 0.967] (10) | 0.920 [0.877, 0.962] (10) | 0.905 [0.856, 0.954] (10) |
| 5x5 view at 1e-4 | subtraction | 0.842 [0.798, 0.887] (10) | 0.798 [0.752, 0.845] (10) | 0.767 [0.704, 0.831] (10) | 0.746 [0.688, 0.804] (10) |
| 5x5 view at 3e-4 | addition | 0.902 [0.835, 0.968] (10) | 0.871 [0.777, 0.965] (10) | 0.860 [0.762, 0.959] (10) | 0.837 [0.730, 0.943] (10) |
| 5x5 view at 3e-4 | subtraction | 0.824 [0.763, 0.885] (10) | 0.775 [0.710, 0.841] (10) | 0.760 [0.677, 0.844] (10) | 0.747 [0.658, 0.836] (10) |
| 9x9 view at 1e-4 | addition | 0.000 [0.000, 0.000] (10) | 0.000 [0.000, 0.000] (10) | 0.000 [0.000, 0.000] (10) | 0.000 [0.000, 0.000] (10) |
| 9x9 view at 1e-4 | subtraction | 0.001 [0.000, 0.003] (10) | 0.000 [0.000, 0.000] (10) | 0.000 [0.000, 0.000] (10) | 0.000 [0.000, 0.000] (10) |

## Structural families against their uniform-sample complement (the δ rule)

Uniform-sample complement: the uniform-sample problems outside the family, at the family's length pairs, weighted by the family's problems there.
Holds: the lower end of the difference's 95 % t-interval lies above -δ, so the family is shown within δ of its complement; "no" means not shown within δ, not shown to be worse.

| Group | Operation | Family | Accuracy | Uniform-sample complement | Difference [95 %] | Runs | Holds | Dropped pairs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5x5 view at 3e-4 | addition | isolated-carry | 0.858 | 0.873 | -0.015 [-0.041, 0.010] | 10 | yes | - |
| 5x5 view at 3e-4 | addition | full-length-carry | 0.990 | 0.864 | 0.126 [0.037, 0.216] | 10 | yes | - |
| 5x5 view at 3e-4 | subtraction | borrowing-without-crossing-zero | 0.744 | 0.740 | 0.004 [-0.031, 0.039] | 10 | yes | - |
| 5x5 view at 3e-4 | subtraction | borrowing-through-zero | 0.786 | 0.798 | -0.012 [-0.057, 0.033] | 10 | no | - |
| 5x5 view at 1e-4 | addition | isolated-carry | 0.928 | 0.915 | 0.013 [-0.015, 0.040] | 10 | yes | - |
| 5x5 view at 1e-4 | addition | full-length-carry | 0.894 | 0.929 | -0.035 [-0.136, 0.066] | 10 | no | - |
| 5x5 view at 1e-4 | subtraction | borrowing-without-crossing-zero | 0.758 | 0.737 | 0.021 [-0.020, 0.061] | 10 | yes | - |
| 5x5 view at 1e-4 | subtraction | borrowing-through-zero | 0.746 | 0.818 | -0.072 [-0.100, -0.043] | 10 | no | - |

## GPU-hours of this test alone (from each agent's model rebuild to its results; training not included)

| Group | Device | Agents | GPU-hours |
| --- | --- | --- | --- |
| main | NVIDIA GeForce RTX 4090 | 5 | 0.114 |
| main | NVIDIA GB10 | 4 | 0.054 |
| main | Quadro RTX 8000 | 11 | 0.262 |
| 5x5 view at 1e-4 | NVIDIA GeForce RTX 4090 | 5 | 0.134 |
| 5x5 view at 1e-4 | NVIDIA GB10 | 4 | 0.084 |
| 5x5 view at 1e-4 | Quadro RTX 8000 | 11 | 0.387 |
| 5x5 view at 3e-4 | Quadro RTX 8000 | 15 | 0.564 |
| 5x5 view at 3e-4 | NVIDIA GeForce RTX 4090 | 5 | 0.140 |
| 9x9 view at 1e-4 | Quadro RTX 8000 | 14 | 0.286 |
| 9x9 view at 1e-4 | NVIDIA GeForce RTX 4090 | 6 | 0.112 |

## Training lengths (largest L of any training problem)

- baseline: addition 5, subtraction 5, multiplication 5, division 5
- redesign: addition 5, subtraction 5, multiplication 5, division 5
- control: addition 5, subtraction 5, multiplication 5, division 5

## Separation

no source shared with any other part
