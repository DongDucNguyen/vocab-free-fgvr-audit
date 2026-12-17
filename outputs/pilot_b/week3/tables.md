### Flowers (6149 ảnh test, trung bình 10 seed, KTC 95% bootstrap 1000 lần)

| Phương pháp | sACC | sACC_multi | name_accept |
|---|---:|---:|---:|
| CLIP | 77.85 [77.0; 78.7] | 79.89 [79.1; 80.6] | 63.62 [62.4; 64.8] |
| FiNDR | 56.64 [55.9; 57.3] | 78.19 [77.6; 78.7] | 38.18 [37.0; 39.5] |
| E-FineR | 53.87 [53.2; 54.5] | 62.18 [61.6; 62.8] | 24.13 [23.1; 25.2] |
| FineR | 51.14 [50.5; 51.8] | 59.96 [59.4; 60.5] | 20.51 [19.5; 21.5] |

| Hiệu | Giá trị | KTC 95% |
|---|---:|---:|
| CLIP - FiNDR | sACC | 21.22 | [20.37; 22.01] |
| CLIP - FiNDR | sACC_multi | 1.70 | [0.96; 2.48] |
| CLIP - FiNDR | name_accept | 25.44 | [23.77; 27.07] |
| FiNDR - E-FineR | sACC | 2.77 | [1.93; 3.62] |
| FiNDR - E-FineR | sACC_multi | 16.02 | [15.31; 16.69] |
| FiNDR - E-FineR | name_accept | 14.05 | [12.45; 15.59] |
| FiNDR - FineR | sACC | 5.49 | [4.74; 6.26] |
| FiNDR - FineR | sACC_multi | 18.23 | [17.57; 18.92] |
| FiNDR - FineR | name_accept | 17.67 | [16.10; 19.26] |
| E-FineR - FineR | sACC | 2.72 | [2.42; 3.04] |
| E-FineR - FineR | sACC_multi | 2.22 | [1.91; 2.50] |
| E-FineR - FineR | name_accept | 3.61 | [2.90; 4.30] |
| gap change (CLIP - FiNDR): single - multi | 19.52 | [18.88; 20.16] |
| gap change (FiNDR - E-FineR): single - multi | -13.25 | [-13.88; -12.57] |
| gap change (FiNDR - FineR): single - multi | -12.74 | [-13.38; -12.05] |
| gap change (E-FineR - FineR): single - multi | 0.51 | [0.34; 0.68] |

### Cars (8041 ảnh test, trung bình 10 seed, KTC 95% bootstrap 1000 lần)

| Phương pháp | sACC | sACC_multi | name_accept | brand | model | gen | full | hierarchical |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CLIP | 90.18 [89.8; 90.5] | 90.36 [90.0; 90.7] | 63.16 [62.2; 64.1] | 84.65 [83.9; 85.4] | 69.80 [68.8; 70.8] | 68.10 [67.1; 69.1] | 63.16 [62.2; 64.1] | 71.43 [70.6; 72.2] |
| FiNDR | 83.51 [83.2; 83.8] | 84.63 [84.3; 84.9] | 46.34 [45.3; 47.4] | 84.32 [83.6; 85.1] | 66.89 [65.9; 67.9] | 61.78 [60.8; 62.8] | 46.34 [45.3; 47.4] | 64.83 [64.0; 65.7] |
| E-FineR | 80.72 [80.4; 81.0] | 81.59 [81.3; 81.9] | 28.15 [27.2; 29.1] | 80.09 [79.3; 80.9] | 59.01 [58.0; 60.0] | 52.51 [51.4; 53.5] | 28.15 [27.2; 29.1] | 54.94 [54.1; 55.7] |
| FineR | 80.03 [79.7; 80.3] | 80.79 [80.5; 81.1] | 22.57 [21.7; 23.4] | 78.86 [78.0; 79.7] | 57.80 [56.8; 58.9] | 52.08 [51.0; 53.1] | 22.57 [21.7; 23.4] | 52.83 [52.1; 53.6] |

| Hiệu | Giá trị | KTC 95% |
|---|---:|---:|
| CLIP - FiNDR | sACC | 6.66 | [6.31; 6.99] |
| CLIP - FiNDR | sACC_multi | 5.73 | [5.40; 6.03] |
| CLIP - FiNDR | name_accept | 16.83 | [15.75; 17.85] |
| CLIP - FiNDR | brand | 0.34 | [-0.33; 1.04] |
| CLIP - FiNDR | model | 2.91 | [1.99; 3.83] |
| CLIP - FiNDR | gen | 6.32 | [5.33; 7.32] |
| CLIP - FiNDR | full | 16.83 | [15.75; 17.85] |
| CLIP - FiNDR | hierarchical | 6.60 | [5.86; 7.39] |
| FiNDR - E-FineR | sACC | 2.79 | [2.51; 3.10] |
| FiNDR - E-FineR | sACC_multi | 3.04 | [2.76; 3.36] |
| FiNDR - E-FineR | name_accept | 18.18 | [17.03; 19.36] |
| FiNDR - E-FineR | brand | 4.22 | [3.41; 4.99] |
| FiNDR - E-FineR | model | 7.88 | [6.82; 8.99] |
| FiNDR - E-FineR | gen | 9.27 | [8.10; 10.50] |
| FiNDR - E-FineR | full | 18.18 | [17.03; 19.36] |
| FiNDR - E-FineR | hierarchical | 9.89 | [9.06; 10.78] |
| FiNDR - FineR | sACC | 3.49 | [3.20; 3.80] |
| FiNDR - FineR | sACC_multi | 3.84 | [3.55; 4.14] |
| FiNDR - FineR | name_accept | 23.77 | [22.68; 25.00] |
| FiNDR - FineR | brand | 5.46 | [4.70; 6.18] |
| FiNDR - FineR | model | 9.09 | [8.07; 10.06] |
| FiNDR - FineR | gen | 9.71 | [8.62; 10.78] |
| FiNDR - FineR | full | 23.77 | [22.68; 25.00] |
| FiNDR - FineR | hierarchical | 12.01 | [11.20; 12.86] |
| E-FineR - FineR | sACC | 0.69 | [0.49; 0.91] |
| E-FineR - FineR | sACC_multi | 0.80 | [0.60; 1.01] |
| E-FineR - FineR | name_accept | 5.58 | [4.76; 6.35] |
| E-FineR - FineR | brand | 1.24 | [0.70; 1.80] |
| E-FineR - FineR | model | 1.21 | [0.51; 1.88] |
| E-FineR - FineR | gen | 0.43 | [-0.38; 1.16] |
| E-FineR - FineR | full | 5.58 | [4.76; 6.35] |
| E-FineR - FineR | hierarchical | 2.11 | [1.54; 2.64] |
| gap change (CLIP - FiNDR): single - multi | 0.93 | [0.83; 1.04] |
| gap change (FiNDR - E-FineR): single - multi | -0.25 | [-0.35; -0.16] |
| gap change (FiNDR - FineR): single - multi | -0.35 | [-0.45; -0.26] |
| gap change (E-FineR - FineR): single - multi | -0.10 | [-0.14; -0.07] |
