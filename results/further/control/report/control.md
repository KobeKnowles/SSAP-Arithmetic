# Control: the report

## 1. Comparisons: first less second

| Comparison | Operation | L | First | Second | Difference [95 % interval] | Interval | n |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5x5 against 9x9, at 3e-4 | addition | 8 | 0.922 | 0.003 | 0.919 [0.866, 0.972] | above zero | 10 |
| 5x5 against 9x9, at 3e-4 | subtraction | 8 | 0.876 | 0.019 | 0.857 [0.813, 0.902] | above zero | 10 |
| 5x5 against 9x9, at 1e-4 | addition | 8 | 0.948 | 0.000 | 0.948 [0.922, 0.974] | above zero | 10 |
| 5x5 against 9x9, at 1e-4 | subtraction | 8 | 0.894 | 0.008 | 0.886 [0.853, 0.919] | above zero | 10 |
| 9x9: 1e-4 against 3e-4 | addition | 7 | 0.302 | 0.741 | -0.439 [-0.637, -0.242] | below zero | 10 |
| 9x9: 1e-4 against 3e-4 | subtraction | 7 | 0.254 | 0.745 | -0.491 [-0.682, -0.299] | below zero | 10 |
| 9x9: 1e-4 against 3e-4 | addition | 8 | 0.000 | 0.003 | -0.003 [-0.007, 0.001] | includes zero | 10 |
| 9x9: 1e-4 against 3e-4 | subtraction | 8 | 0.008 | 0.019 | -0.011 [-0.037, 0.014] | includes zero | 10 |
| 9x9: trained longer against main | addition | 8 | 0.003 | 0.003 | -0.000 [-0.005, 0.005] | includes zero | 10 |
| 9x9: trained longer against main | subtraction | 8 | 0.022 | 0.019 | 0.004 [-0.015, 0.023] | includes zero | 10 |

## 2. Estimates (95 % intervals): the rate effect and the interaction

| Operation | L | 5x5 view at 3e-4 - 5x5 view at 1e-4 | (5x5 view at 3e-4 - main) - (5x5 view at 1e-4 - 9x9 view at 1e-4) |
| --- | --- | --- | --- |
| addition | 6 | -0.004 [-0.030, 0.023] | -0.101 [-0.163, -0.039] |
| addition | 7 | -0.023 [-0.068, 0.021] | -0.463 [-0.660, -0.266] |
| addition | 8 | -0.026 [-0.092, 0.041] | -0.029 [-0.095, 0.037] |
| subtraction | 6 | 0.004 [-0.015, 0.023] | -0.392 [-0.628, -0.155] |
| subtraction | 7 | -0.009 [-0.035, 0.018] | -0.499 [-0.681, -0.318] |
| subtraction | 8 | -0.017 [-0.063, 0.028] | -0.029 [-0.083, 0.025] |

Accuracy at L (mean [95 % interval], n):

| Operation | Cell | L = 6 | L = 7 | L = 8 |
| --- | --- | --- | --- | --- |
| addition | main | 0.924 [0.855, 0.992], 10 | 0.741 [0.631, 0.850], 10 | 0.003 [0.000, 0.007], 10 |
| addition | 5x5 view at 1e-4 | 0.980 [0.965, 0.994], 10 | 0.970 [0.957, 0.983], 10 | 0.948 [0.922, 0.974], 10 |
| addition | 5x5 view at 3e-4 | 0.976 [0.958, 0.994], 10 | 0.947 [0.910, 0.983], 10 | 0.922 [0.869, 0.975], 10 |
| addition | 9x9 view at 1e-4 | 0.826 [0.713, 0.940], 10 | 0.302 [0.075, 0.529], 10 | 0.000 [0.000, 0.000], 10 |
| addition | main trained longer | 0.900 [0.828, 0.973], 10 | 0.762 [0.650, 0.874], 10 | 0.003 [0.000, 0.007], 10 |
| subtraction | main | 0.896 [0.869, 0.922], 10 | 0.745 [0.667, 0.823], 10 | 0.019 [0.000, 0.038], 10 |
| subtraction | 5x5 view at 1e-4 | 0.941 [0.914, 0.968], 10 | 0.912 [0.881, 0.943], 10 | 0.894 [0.865, 0.922], 10 |
| subtraction | 5x5 view at 3e-4 | 0.945 [0.924, 0.966], 10 | 0.904 [0.867, 0.941], 10 | 0.876 [0.833, 0.920], 10 |
| subtraction | 9x9 view at 1e-4 | 0.500 [0.250, 0.750], 10 | 0.254 [0.081, 0.428], 10 | 0.008 [0.000, 0.019], 10 |
| subtraction | main trained longer | 0.757 [0.634, 0.879], 10 | 0.591 [0.402, 0.781], 10 | 0.022 [0.000, 0.045], 10 |

## 3. 5x5 view at 3e-4's and 9x9 view at 1e-4's accuracy and scope on the control's test problems

| Operation | Cell | In-range | Longer-length | Reaching (in-range) | Reported on | Scope (L) |
| --- | --- | --- | --- | --- | --- | --- |
| addition | 5x5 view at 3e-4 | 0.996 (SD 0.005, 0.984-1.000) | 0.945 (SD 0.052, 0.856-0.997) | 9 of 10 | longer-length | 6 |
| addition | 9x9 view at 1e-4 | 0.996 (SD 0.005, 0.989-1.000) | 0.334 (SD 0.143, 0.160-0.576) | 9 of 10 | longer-length | 5 |
| subtraction | 5x5 view at 3e-4 | 0.996 (SD 0.006, 0.985-1.000) | 0.905 (SD 0.048, 0.795-0.948) | 8 of 10 | longer-length | 5 |
| subtraction | 9x9 view at 1e-4 | 0.631 (SD 0.437, 0.000-0.988) | 0.230 (SD 0.172, 0.000-0.443) | 0 of 10 | longer-length | 5 |

## 4. Against main: differences main - variation, ratios main over variation

| Operation | Cell | Longer-length difference | Steps ratio | FLOPs ratio |
| --- | --- | --- | --- | --- |
| addition | 5x5 view at 3e-4 | -0.437 [-0.507, -0.367] | 1.080 [0.905, 1.289] | 2.141 [1.794, 2.555] |
| addition | 9x9 view at 1e-4 | 0.175 [0.093, 0.257] | 0.569 [0.490, 0.661] | 0.569 [0.490, 0.661] |
| addition | main trained longer | -0.000 [-0.078, 0.077] | 0.690 [0.633, 0.752] | 0.690 [0.633, 0.752] |
| subtraction | 5x5 view at 3e-4 | -0.394 [-0.426, -0.362] | 0.639 [0.517, 0.788] | 1.266 [1.026, 1.562] |
| subtraction | 9x9 view at 1e-4 | 0.281 [0.153, 0.409] | 1.046 [0.646, 1.695] | 1.046 [0.646, 1.695] |
| subtraction | main trained longer | 0.090 [-0.010, 0.189] | 0.533 [0.433, 0.657] | 0.533 [0.433, 0.657] |

## 5. Form records

| Operation | Cell | Started | Counted | Shortest | Training problems (mean) | Processed steps total (mean) | Processed steps selected (mean) | Updates (mean) | GPU-hours | Outcomes | Invalidations |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| addition | 5x5 view at 3e-4 | 10 | 10 | 0.999 (SD 0.001, 0.997-1.000) | 40000.000 | 1086330.500 | 1086330.500 | 1033.600 | 2.016 | mastery 10 | 0 |
| addition | 9x9 view at 1e-4 | 10 | 10 | 1.000 (SD 0.000, 1.000-1.000) | 92400.000 | 2045391.700 | 2045391.700 | 2207.400 | 4.275 | mastery 10 | 0 |
| subtraction | 5x5 view at 3e-4 | 10 | 10 | 0.999 (SD 0.002, 0.995-1.000) | 136800.000 | 4402298.700 | 3371972.800 | 3804.000 | 5.878 | patience 10 | 0 |
| subtraction | 9x9 view at 1e-4 | 10 | 10 | 0.717 (SD 0.446, 0.048-1.000) | 106800.000 | 2911662.200 | 2082039.800 | 2764.600 | 4.767 | mastery 1, patience 9 | 0 |

Main trained longer:

| Operation | Run | Start | Target | Final | Added | Overshoot | Problems added | Updates added | Processed steps total | Hours (+ training) | Device |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| addition | 1 | 1,063,504 | 1,738,997 | 1,750,349 | 686,845 | 11,352 | 31,000 | 741 | 1,750,349 | 0.129 (+ 0.161) | NVIDIA GB10 |
| addition | 2 | 1,148,938 | 1,625,982 | 1,636,659 | 487,721 | 10,677 | 22,000 | 527 | 1,636,659 | 0.092 (+ 0.033) | NVIDIA GB10 |
| addition | 3 | 1,505,184 | 1,629,575 | 1,637,225 | 132,041 | 7,650 | 6,000 | 143 | 1,637,225 | 0.025 (+ 0.312) | NVIDIA GB10 |
| addition | 4 | 1,328,670 | 1,739,003 | 1,750,087 | 421,417 | 11,084 | 19,000 | 454 | 1,750,087 | 0.080 (+ 0.277) | NVIDIA GB10 |
| addition | 5 | 1,062,864 | 1,629,632 | 1,637,112 | 574,248 | 7,480 | 26,000 | 618 | 1,637,112 | 0.113 (+ 0.224) | Quadro RTX 8000 |
| addition | 6 | 974,497 | 1,521,206 | 1,526,571 | 552,074 | 5,365 | 25,000 | 597 | 1,526,571 | 0.069 (+ 0.209) | NVIDIA A100-SXM4-80GB |
| addition | 7 | 976,428 | 1,523,332 | 1,528,691 | 552,263 | 5,359 | 25,000 | 596 | 1,528,691 | 0.072 (+ 0.254) | NVIDIA A100-SXM4-80GB |
| addition | 8 | 1,150,238 | 1,736,434 | 1,746,737 | 596,499 | 10,303 | 27,000 | 644 | 1,746,737 | 0.112 (+ 0.287) | NVIDIA GB10 |
| addition | 9 | 1,148,683 | 1,735,090 | 1,746,019 | 597,336 | 10,929 | 27,000 | 646 | 1,746,019 | 0.114 (+ 0.289) | NVIDIA GB10 |
| addition | 10 | 1,332,160 | 1,850,599 | 1,862,655 | 530,495 | 12,056 | 24,000 | 572 | 1,862,655 | 0.043 (+ 0.322) | NVIDIA GeForce RTX 4090 |
| subtraction | 1 | 2,290,296 | 5,923,007 | 5,947,863 | 3,657,567 | 24,856 | 134,000 | 3,472 | 6,815,541 | 0.482 (+ 0.287) | NVIDIA A100-SXM4-80GB |
| subtraction | 2 | 2,834,728 | 3,991,674 | 4,009,552 | 1,174,824 | 17,878 | 43,000 | 1,118 | 4,009,552 | 0.097 (+ 0.279) | NVIDIA GeForce RTX 4090 |
| subtraction | 3 | 3,165,423 | 5,148,534 | 5,154,408 | 1,988,985 | 5,874 | 73,000 | 1,889 | 6,024,010 | 0.412 (+ 0.841) | Quadro RTX 8000 |
| subtraction | 4 | 3,924,830 | 5,917,929 | 5,941,159 | 2,016,329 | 23,230 | 74,000 | 1,916 | 5,941,159 | 0.392 (+ 0.824) | NVIDIA GB10 |
| subtraction | 5 | 2,175,845 | 4,627,370 | 4,653,182 | 2,477,337 | 25,812 | 91,000 | 2,354 | 4,653,182 | 0.483 (+ 0.493) | NVIDIA GB10 |
| subtraction | 6 | 3,377,332 | 4,890,265 | 4,907,999 | 1,530,667 | 17,734 | 56,000 | 1,453 | 5,781,212 | 0.191 (+ 0.470) | NVIDIA A100-SXM4-80GB |
| subtraction | 7 | 1,525,933 | 5,154,577 | 5,158,003 | 3,632,070 | 3,426 | 133,000 | 3,447 | 5,158,003 | 0.445 (+ 0.346) | NVIDIA A100-SXM4-80GB |
| subtraction | 8 | 2,178,902 | 4,889,878 | 4,904,944 | 2,726,042 | 15,066 | 100,000 | 2,587 | 4,904,944 | 0.527 (+ 0.493) | NVIDIA GB10 |
| subtraction | 9 | 2,179,782 | 4,894,884 | 4,908,882 | 2,729,100 | 13,998 | 100,000 | 2,589 | 4,908,882 | 0.224 (+ 0.473) | NVIDIA GeForce RTX 4090 |
| subtraction | 10 | 3,057,155 | 4,770,724 | 4,781,363 | 1,724,208 | 10,639 | 63,000 | 1,635 | 4,781,363 | 0.224 (+ 0.657) | NVIDIA A100-SXM4-80GB |

## 6. Operations per step

| Operation | main | 5x5 view at 1e-4 | 5x5 view at 3e-4 | 9x9 view at 1e-4 | main trained longer |
| --- | --- | --- | --- | --- | --- |
| addition | 454729368.774 | 229394133.333 | 229394133.333 | 454729368.774 | 454729368.774 |
| subtraction | 454660992.000 | 229394176.000 | 229394176.000 | 454660992.000 | 454660992.000 |

## 7. GPU-hours by cell and device

| Operation | Cell | Device | GPU-hours |
| --- | --- | --- | --- |
| addition | 5x5 view at 3e-4 | NVIDIA GeForce RTX 4090 | 0.101 |
| addition | 5x5 view at 3e-4 | Quadro RTX 8000 | 1.915 |
| addition | 9x9 view at 1e-4 | NVIDIA GeForce RTX 4090 | 1.089 |
| addition | 9x9 view at 1e-4 | Quadro RTX 8000 | 3.185 |
| addition | main trained longer | NVIDIA A100-SXM4-80GB | 0.142 |
| addition | main trained longer | NVIDIA GB10 | 0.554 |
| addition | main trained longer | NVIDIA GeForce RTX 4090 | 0.043 |
| addition | main trained longer | Quadro RTX 8000 | 0.113 |
| subtraction | 5x5 view at 3e-4 | NVIDIA GeForce RTX 4090 | 1.432 |
| subtraction | 5x5 view at 3e-4 | Quadro RTX 8000 | 4.446 |
| subtraction | 9x9 view at 1e-4 | NVIDIA GeForce RTX 4090 | 1.024 |
| subtraction | 9x9 view at 1e-4 | Quadro RTX 8000 | 3.743 |
| subtraction | main trained longer | NVIDIA A100-SXM4-80GB | 1.343 |
| subtraction | main trained longer | NVIDIA GB10 | 1.402 |
| subtraction | main trained longer | NVIDIA GeForce RTX 4090 | 0.321 |
| subtraction | main trained longer | Quadro RTX 8000 | 0.412 |
