# v6 study: every scored cell, every post-hoc method

Gain = cACC(method) − cACC(FiNDR v1), same names, same cell, mean over seeds (B/16: 10, L/14: 3).

## 1. Pre-registered endpoint (fresh: Viet Medi set 2, DTD)

Rule: every cell ≥ +0.0 and mean ≥ +3.0. **PASSED**: mean +4.58.

| Cell | v1 cACC | v3 (merge+norm) | v4 (anchor 0.5) | v5 (anchor 0.7) | v6 (TransCLIP, pre-reg.) | v6 w/o merge | k-means (no names) | v6 worst seed |
|---|---|---|---|---|---|---|---|---|
| vnmed2/longtail | 31.57 | -0.24 | +3.21 | +1.59 | +4.56 | +4.31 | +3.32 | +4.03 |
| vnmed2/longtail_missing20 | 31.41 | -0.31 | +3.21 | +1.27 | +3.94 | +3.84 | +4.15 | +3.41 |
| dtd/longtail | 43.15 | +1.00 | +2.65 | +2.82 | +3.65 | +1.29 | -2.26 | +3.24 |
| dtd/longtail_missing20 | 39.99 | +1.73 | +5.77 | +5.34 | +6.17 | +4.31 | +1.84 | +5.59 |

## 2. All cells by group (B/16): mean gain [min] (cells < 0)

| Group | n | v3 (merge+norm) | v4 (anchor 0.5) | v5 (anchor 0.7) | v6 (TransCLIP, pre-reg.) | v6 w/o merge | v6 + size guard (post hoc) | k-means (no names) |
|---|---|---|---|---|---|---|---|---|
| Fresh confirmation of v6 (primary) | 4 | +0.55 [-0.31] (2) | +3.71 [+2.65] (0) | +2.76 [+1.27] (0) | +4.58 [+3.65] (0) | +3.44 [+1.29] (0) | +4.58 [+3.65] (0) | +1.76 [-2.26] (1) |
| Pilot C development | 8 | +1.36 [-0.51] (2) | +4.62 [+1.12] (0) | +3.57 [+2.52] (0) | +5.97 [+4.57] (0) | +5.41 [+2.95] (0) | +5.97 [+4.57] (0) | -6.51 [-25.59] (5) |
| v4 confirmation | 4 | -0.13 [-0.89] (2) | +4.17 [+2.67] (0) | +3.01 [+2.03] (0) | +5.31 [+4.03] (0) | +5.73 [+3.20] (0) | +5.31 [+4.03] (0) | -2.19 [-10.57] (2) |
| v4 second confirmation | 4 | +0.23 [-0.97] (2) | -0.02 [-1.97] (2) | +1.40 [+0.87] (0) | +2.44 [+1.81] (0) | +3.42 [+1.52] (0) | +2.44 [+1.81] (0) | -22.96 [-34.38] (4) |
| v5 confirmation | 6 | +1.77 [-0.12] (1) | +1.65 [-2.02] (2) | +2.52 [+0.64] (0) | +3.33 [+0.84] (0) | +2.66 [+1.20] (0) | +3.33 [+0.84] (0) | -13.78 [-34.19] (6) |
| New LMM runs (Aircraft, Food, Dogs) | 10 | +2.09 [+0.52] (0) | +2.83 [-1.98] (2) | +3.18 [+1.16] (0) | +4.00 [+1.58] (0) | +2.92 [+1.67] (0) | +4.00 [+1.58] (0) | -10.29 [-34.47] (10) |
| Table-1 setting (3 images/class) | 13 | -4.63 [-73.88] (3) | -3.18 [-73.88] (1) | -3.03 [-73.88] (2) | -1.87 [-73.88] (1) | +3.56 [+1.93] (0) | +4.08 [+0.49] (0) | -25.56 [-73.88] (13) |
| All cells | 49 | -0.31 [-73.88] (12) | +1.33 [-73.88] (7) | +1.32 [-73.88] (2) | +2.71 [-73.88] (1) | +3.78 [+1.20] (0) | +4.29 [+0.49] (0) | -13.54 [-73.88] (41) |

## 3. Every cell (B/16)

| Cell | group | merge call | v1 cACC | v3 | v4 | v5 | v6 | v6_nomerge | v6_guard | kmeans |
|---|---|---|---|---|---|---|---|---|---|---|
| vnmed2/longtail | v6_conf | yes | 31.57 | -0.24 | +3.21 | +1.59 | +4.56 | +4.31 | +4.56 | +3.32 |
| vnmed2/longtail_missing20 | v6_conf | yes | 31.41 | -0.31 | +3.21 | +1.27 | +3.94 | +3.84 | +3.94 | +4.15 |
| dtd/longtail | v6_conf | yes | 43.15 | +1.00 | +2.65 | +2.82 | +3.65 | +1.29 | +3.65 | -2.26 |
| dtd/longtail_missing20 | v6_conf | yes | 39.99 | +1.73 | +5.77 | +5.34 | +6.17 | +4.31 | +6.17 | +1.84 |
| pets/longtail | dev_c | yes | 75.93 | +4.16 | +1.12 | +4.07 | +5.33 | +2.95 | +5.33 | -25.59 |
| pets/longtail_missing20 | dev_c | yes | 66.54 | +4.67 | +8.42 | +6.87 | +8.77 | +6.35 | +8.77 | -16.03 |
| birds/longtail | dev_c | yes | 57.14 | +1.02 | +4.44 | +3.29 | +5.25 | +4.87 | +5.25 | -13.48 |
| birds/longtail_missing20 | dev_c | yes | 51.45 | +1.18 | +4.83 | +3.40 | +5.72 | +5.41 | +5.72 | -9.93 |
| plantnet/balanced3 | dev_c | yes | 42.74 | -0.51 | +5.07 | +2.79 | +6.22 | +6.06 | +6.22 | +4.42 |
| plantnet/longtail | dev_c | yes | 46.11 | -0.11 | +4.09 | +2.76 | +6.03 | +6.06 | +6.03 | -0.11 |
| vnmed/balanced3 | dev_c | yes | 27.73 | +0.37 | +4.86 | +2.88 | +4.57 | +6.37 | +4.57 | +4.58 |
| vnmed/longtail | dev_c | yes | 28.55 | +0.06 | +4.13 | +2.52 | +5.83 | +5.20 | +5.83 | +4.07 |
| flowers/longtail | v4_conf | yes | 83.60 | -0.66 | +2.67 | +2.03 | +4.03 | +6.80 | +4.03 | -10.57 |
| flowers/longtail_missing20 | v4_conf | yes | 72.26 | -0.89 | +5.77 | +4.25 | +6.53 | +8.71 | +6.53 | +0.57 |
| plantnet2/longtail | v4_conf | yes | 45.50 | +0.46 | +3.49 | +2.71 | +4.75 | +3.20 | +4.75 | -0.71 |
| plantnet2/longtail_missing20 | v4_conf | yes | 43.13 | +0.58 | +4.75 | +3.06 | +5.92 | +4.19 | +5.92 | +1.94 |
| cars/longtail | v4x | yes | 55.89 | -0.97 | +0.86 | +1.25 | +2.53 | +5.29 | +2.53 | -16.97 |
| cars/longtail_missing20 | v4x | yes | 49.28 | -0.44 | +2.07 | +2.06 | +3.13 | +5.07 | +3.13 | -12.49 |
| dogs/longtail | v4x | yes | 57.28 | +1.50 | -1.97 | +1.44 | +2.28 | +1.81 | +2.28 | -34.38 |
| dogs/longtail_missing20 | v4x | yes | 49.98 | +0.82 | -1.02 | +0.87 | +1.81 | +1.52 | +1.81 | -28.00 |
| dogs/balanced_published | balanced | yes | 56.18 | +3.22 | +0.26 | +3.48 | +4.11 | +4.02 | +4.11 | -33.20 |
| dogs/balanced_fresh | balanced | yes | 58.07 | +2.28 | +0.43 | +3.51 | +4.29 | +4.24 | +4.29 | -35.10 |
| cars/balanced_published | balanced | yes | 56.64 | +2.61 | +3.23 | +3.52 | +4.72 | +2.34 | +4.72 | -14.74 |
| aircraft/longtail | v5_conf | yes | 30.54 | +0.14 | +0.72 | +0.95 | +1.01 | +1.60 | +1.01 | -6.57 |
| aircraft/longtail_missing20 | v5_conf | yes | 28.65 | -0.12 | +0.69 | +0.64 | +0.84 | +2.58 | +0.84 | -5.79 |
| food/longtail | v5_conf | yes | 71.77 | +4.58 | +3.43 | +4.69 | +5.82 | +2.28 | +5.82 | -8.70 |
| food/longtail_missing20 | v5_conf | yes | 64.13 | +3.70 | +8.27 | +6.76 | +8.59 | +6.52 | +8.59 | -0.36 |
| dogs_r2/longtail | v5_conf | yes | 57.03 | +1.52 | -2.02 | +1.41 | +2.25 | +1.77 | +2.25 | -34.19 |
| dogs_r2/longtail_missing20 | v5_conf | yes | 49.01 | +0.79 | -1.18 | +0.66 | +1.47 | +1.20 | +1.47 | -27.03 |
| birds/balanced_fresh_run1 | balanced | yes | 58.07 | +0.75 | +3.37 | +2.90 | +4.75 | +4.56 | +4.75 | -14.58 |
| birds/balanced_fresh_run2 | balanced | yes | 57.78 | +0.67 | +3.86 | +2.97 | +4.82 | +4.69 | +4.82 | -14.66 |
| birds/balanced_fresh_run3 | balanced | yes | 58.16 | +0.82 | +4.06 | +3.25 | +5.04 | +4.87 | +5.04 | -15.04 |
| pets/balanced_fresh_run1 | balanced | yes | 79.33 | -73.88 | -73.88 | -73.88 | -73.88 | +1.93 | +3.51 | -73.88 |
| pets/balanced_fresh_run2 | balanced | yes | 81.63 | +1.68 | +2.06 | +2.83 | +3.55 | +2.35 | +3.55 | -32.02 |
| pets/balanced_fresh_run3 | balanced | yes | 80.22 | -0.13 | +1.06 | +0.58 | +1.40 | +2.23 | +1.40 | -30.29 |
| pets/balanced_published | balanced | yes | 85.03 | +0.14 | +0.52 | +0.90 | +1.74 | +2.10 | +1.74 | -34.71 |
| flowers/balanced_published | balanced | yes | 80.51 | +3.26 | +8.41 | +6.86 | +8.46 | +3.35 | +8.46 | -8.54 |
| aircraft_r2/longtail | lmm_repeat | yes | 31.40 | +0.76 | +1.84 | +1.82 | +2.03 | +1.86 | +2.03 | -6.46 |
| aircraft_r2/longtail_missing20 | lmm_repeat | yes | 28.86 | +0.52 | +1.69 | +1.53 | +1.58 | +2.35 | +1.58 | -4.74 |
| aircraft_r3/longtail | lmm_repeat | yes | 31.53 | +1.15 | +1.91 | +1.72 | +1.97 | +1.67 | +1.97 | -6.43 |
| aircraft_r3/longtail_missing20 | lmm_repeat | yes | 28.80 | +0.59 | +1.83 | +1.91 | +2.03 | +3.18 | +2.03 | -4.66 |
| food_r2/longtail | lmm_repeat | yes | 72.29 | +4.73 | +4.17 | +4.94 | +6.13 | +1.82 | +6.13 | -8.93 |
| food_r2/longtail_missing20 | lmm_repeat | yes | 65.02 | +2.66 | +7.95 | +5.98 | +7.98 | +6.34 | +7.98 | -1.62 |
| food_r3/longtail | lmm_repeat | yes | 71.31 | +4.56 | +3.48 | +4.74 | +5.76 | +1.99 | +5.76 | -7.62 |
| food_r3/longtail_missing20 | lmm_repeat | yes | 63.70 | +3.44 | +8.26 | +6.50 | +8.11 | +6.28 | +8.11 | -0.44 |
| dogs_r3/longtail | lmm_repeat | yes | 57.45 | +1.56 | -1.98 | +1.53 | +2.41 | +1.96 | +2.41 | -34.47 |
| dogs_r3/longtail_missing20 | lmm_repeat | yes | 49.63 | +0.91 | -0.89 | +1.16 | +2.02 | +1.72 | +2.02 | -27.57 |
| cars/balanced_fresh_run1 | balanced | yes | 58.09 | -2.23 | +0.01 | -0.20 | +0.49 | +3.78 | +0.49 | -19.58 |
| flowers/balanced_fresh_run1 | balanced | yes | 78.61 | +0.64 | +5.26 | +3.91 | +6.14 | +5.83 | +6.14 | -5.91 |

## 4. LMM variance: same discovery images, independent naming runs (v6 gain)

| Dataset / scenario | run 1 | run 2 | run 3 |
|---|---|---|---|
| aircraft/longtail | +1.01 | +2.03 | +1.97 |
| aircraft/longtail_missing20 | +0.84 | +1.58 | +2.03 |
| food/longtail | +5.82 | +6.13 | +5.76 |
| food/longtail_missing20 | +8.59 | +7.98 | +8.11 |
| dogs/longtail | +2.28 | +2.25 | +2.41 |
| dogs/longtail_missing20 | +1.81 | +1.47 | +2.02 |

## 5. sACC and NMI (all cells, B/16): mean gain [min] (cells < 0)

| Metric | v3 (merge+norm) | v4 (anchor 0.5) | v5 (anchor 0.7) | v6 (TransCLIP, pre-reg.) | v6 w/o merge | v6 + size guard (post hoc) |
|---|---|---|---|---|---|---|
| sACC | -0.60 [-43.15] (16) | -0.77 [-42.74] (23) | -0.39 [-42.79] (11) | -0.03 [-42.79] (8) | +0.88 [-0.21] (1) | +0.87 [-0.59] (7) |
| NMI | -0.77 [-59.79] (13) | +0.74 [-56.42] (10) | +0.66 [-56.93] (1) | +1.92 [-56.81] (1) | +3.08 [+1.20] (0) | +3.13 [+0.59] (0) |

## 6. Backbone ablation: CLIP ViT-L/14 as the prototype encoder (49 cells, 3 seeds)

| | v3 (merge+norm) | v4 (anchor 0.5) | v5 (anchor 0.7) | v6 (TransCLIP, pre-reg.) | v6 w/o merge | v6 + size guard (post hoc) | k-means (no names) |
|---|---|---|---|---|---|---|---|
| L/14 | -0.95 [-78.40] (12) | +1.54 [-78.40] (7) | +0.94 [-78.40] (5) | +2.42 [-78.40] (3) | +3.74 [+0.28] (0) | +4.09 [-2.50] (2) | -12.11 [-78.40] (37) |
| L/14 v1 cACC − B/16 v1 cACC (mean) | +6.31 |

## 7. Why unbounded transduction fails: does the refinement gain follow how well image clusters fit the classes?

Pearson r over 49 cells between (k-means − v3) and (method − v3): v4 0.76, v5 0.60, v6 0.59.
