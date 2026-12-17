## Flowers (6149 ảnh test, trung bình 10 seed, KTC 95% bootstrap 1000 lần)

| Phương pháp | sACC đơn tên | sACC đa tên v2 | sACC đa tên v3_label | sACC đa tên v3 |
|---|---:|---:|---:|---:|
| CLIP | 77.85 [77.0; 78.7] | 79.89 [79.1; 80.6] | 79.88 [79.1; 80.6] | 80.61 [79.8; 81.3] |
| FiNDR | 56.64 [55.9; 57.3] | 78.19 [77.6; 78.7] | 77.52 [77.0; 78.1] | 79.28 [78.8; 79.8] |
| E-FineR | 53.87 [53.2; 54.5] | 62.18 [61.6; 62.8] | 61.47 [60.9; 62.1] | 62.31 [61.7; 62.9] |
| FineR | 51.14 [50.5; 51.8] | 59.96 [59.4; 60.5] | 59.37 [58.8; 59.9] | 60.35 [59.8; 60.9] |

| Phương pháp | Tỷ lệ tên đúng v2 | Tỷ lệ tên đúng v3_label | Tỷ lệ tên đúng v3 | Điểm phân cấp v2 | Điểm phân cấp v3_label | Điểm phân cấp v3 |
|---|---:|---:|---:|---:|---:|---:|
| CLIP | 63.62 [62.4; 64.8] | 63.62 [62.4; 64.8] | 63.62 [62.4; 64.8] | 67.14 [66.0; 68.3] | 67.14 [66.0; 68.3] | 68.09 [66.9; 69.2] |
| FiNDR | 38.18 [37.0; 39.5] | 37.51 [36.3; 38.7] | 41.93 [40.7; 43.2] | 67.75 [66.9; 68.6] | 67.32 [66.4; 68.2] | 69.82 [69.0; 70.7] |
| E-FineR | 24.13 [23.1; 25.2] | 22.95 [22.0; 24.0] | 24.17 [23.1; 25.2] | 40.39 [39.3; 41.4] | 38.63 [37.5; 39.7] | 39.04 [38.0; 40.1] |
| FineR | 20.51 [19.5; 21.5] | 19.45 [18.4; 20.5] | 21.36 [20.4; 22.4] | 37.98 [37.0; 39.0] | 36.25 [35.2; 37.3] | 36.86 [35.8; 37.9] |

| Hiệu giữa hai phương pháp | sACC đa tên v2 | tên đúng v2 | phân cấp v2 | sACC đa tên v3_label | tên đúng v3_label | phân cấp v3_label | sACC đa tên v3 | tên đúng v3 | phân cấp v3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CLIP − FiNDR | 1.70 [1.0; 2.5] | 25.44 [23.8; 27.1] | -0.60 [-1.9; 0.6] | 2.37 [1.6; 3.2] | 26.11 [24.4; 27.8] | -0.17 [-1.5; 1.0] | 1.34 [0.5; 2.2] | 21.69 [19.9; 23.5] | -1.74 [-3.1; -0.5] |
| FiNDR − E-FineR | 16.02 [15.3; 16.7] | 14.05 [12.4; 15.6] | 27.36 [26.1; 28.6] | 16.04 [15.3; 16.7] | 14.57 [13.0; 16.0] | 28.69 [27.5; 30.0] | 16.97 [16.2; 17.7] | 17.76 [16.3; 19.2] | 30.79 [29.6; 32.1] |
| FiNDR − FineR | 18.23 [17.6; 18.9] | 17.67 [16.1; 19.3] | 29.77 [28.5; 31.0] | 18.14 [17.5; 18.8] | 18.07 [16.6; 19.6] | 31.07 [29.9; 32.3] | 18.93 [18.3; 19.6] | 20.57 [19.1; 22.0] | 32.96 [31.8; 34.2] |
| E-FineR − FineR | 2.22 [1.9; 2.5] | 3.61 [2.9; 4.3] | 2.41 [1.9; 2.9] | 2.10 [1.8; 2.4] | 3.50 [2.8; 4.2] | 2.38 [1.8; 2.9] | 1.96 [1.7; 2.3] | 2.81 [2.1; 3.5] | 2.18 [1.7; 2.7] |

| Ảnh hưởng của danh sách (so với v2) | Giá trị | KTC 95% |
|---|---:|---:|
| CLIP | sACC_multi | v3_label - v2 | -0.01 | [-0.03; 0.01] |
| FiNDR | sACC_multi | v3_label - v2 | -0.68 | [-0.84; -0.54] |
| E-FineR | sACC_multi | v3_label - v2 | -0.70 | [-0.89; -0.53] |
| FineR | sACC_multi | v3_label - v2 | -0.59 | [-0.75; -0.42] |
| gap (CLIP - FiNDR) | sACC_multi | v3_label - v2 | 0.67 | [0.54; 0.83] |
| gap (FiNDR - E-FineR) | sACC_multi | v3_label - v2 | 0.03 | [-0.15; 0.19] |
| CLIP | name_accept | v3_label - v2 | 0.00 | [0.00; 0.00] |
| FiNDR | name_accept | v3_label - v2 | -0.67 | [-0.88; -0.47] |
| E-FineR | name_accept | v3_label - v2 | -1.18 | [-1.45; -0.93] |
| FineR | name_accept | v3_label - v2 | -1.07 | [-1.33; -0.82] |
| gap (CLIP - FiNDR) | name_accept | v3_label - v2 | 0.67 | [0.47; 0.88] |
| gap (FiNDR - E-FineR) | name_accept | v3_label - v2 | 0.51 | [0.18; 0.84] |
| CLIP | hierarchical | v3_label - v2 | 0.00 | [0.00; 0.00] |
| FiNDR | hierarchical | v3_label - v2 | -0.43 | [-0.59; -0.29] |
| E-FineR | hierarchical | v3_label - v2 | -1.76 | [-2.00; -1.50] |
| FineR | hierarchical | v3_label - v2 | -1.73 | [-1.97; -1.47] |
| gap (CLIP - FiNDR) | hierarchical | v3_label - v2 | 0.43 | [0.29; 0.59] |
| gap (FiNDR - E-FineR) | hierarchical | v3_label - v2 | 1.33 | [1.02; 1.62] |
| CLIP | sACC_multi | v3 - v2 | 0.72 | [0.62; 0.83] |
| FiNDR | sACC_multi | v3 - v2 | 1.08 | [0.84; 1.34] |
| E-FineR | sACC_multi | v3 - v2 | 0.13 | [-0.07; 0.34] |
| FineR | sACC_multi | v3 - v2 | 0.39 | [0.19; 0.59] |
| gap (CLIP - FiNDR) | sACC_multi | v3 - v2 | -0.36 | [-0.58; -0.16] |
| gap (FiNDR - E-FineR) | sACC_multi | v3 - v2 | 0.95 | [0.73; 1.17] |
| CLIP | name_accept | v3 - v2 | 0.00 | [0.00; 0.00] |
| FiNDR | name_accept | v3 - v2 | 3.75 | [3.18; 4.33] |
| E-FineR | name_accept | v3 - v2 | 0.04 | [-0.32; 0.42] |
| FineR | name_accept | v3 - v2 | 0.85 | [0.45; 1.25] |
| gap (CLIP - FiNDR) | name_accept | v3 - v2 | -3.75 | [-4.33; -3.18] |
| gap (FiNDR - E-FineR) | name_accept | v3 - v2 | 3.70 | [3.15; 4.29] |
| CLIP | hierarchical | v3 - v2 | 0.94 | [0.76; 1.16] |
| FiNDR | hierarchical | v3 - v2 | 2.08 | [1.78; 2.41] |
| E-FineR | hierarchical | v3 - v2 | -1.35 | [-1.60; -1.07] |
| FineR | hierarchical | v3 - v2 | -1.12 | [-1.37; -0.83] |
| gap (CLIP - FiNDR) | hierarchical | v3 - v2 | -1.13 | [-1.44; -0.84] |
| gap (FiNDR - E-FineR) | hierarchical | v3 - v2 | 3.43 | [3.05; 3.81] |

## Cars (8041 ảnh test, trung bình 10 seed, KTC 95% bootstrap 1000 lần)

| Phương pháp | sACC đơn tên | sACC đa tên v2 | sACC đa tên v3 |
|---|---:|---:|---:|
| CLIP | 90.18 [89.8; 90.5] | 90.36 [90.0; 90.7] | 90.36 [90.0; 90.7] |
| FiNDR | 83.51 [83.2; 83.8] | 84.63 [84.3; 84.9] | 84.63 [84.3; 84.9] |
| E-FineR | 80.72 [80.4; 81.0] | 81.59 [81.3; 81.9] | 81.59 [81.3; 81.9] |
| FineR | 80.03 [79.7; 80.3] | 80.79 [80.5; 81.1] | 80.79 [80.5; 81.1] |

| Phương pháp | Tỷ lệ tên đúng v2 | Tỷ lệ tên đúng v3 | Điểm phân cấp v2 | Điểm phân cấp v3 |
|---|---:|---:|---:|---:|
| CLIP | 63.16 [62.2; 64.2] | 63.84 [62.8; 64.9] | 71.43 [70.6; 72.3] | 72.10 [71.3; 73.0] |
| FiNDR | 46.34 [45.3; 47.4] | 47.03 [45.9; 48.0] | 64.83 [64.0; 65.6] | 65.52 [64.7; 66.3] |
| E-FineR | 28.15 [27.1; 29.1] | 28.62 [27.5; 29.6] | 54.94 [54.1; 55.8] | 55.48 [54.6; 56.3] |
| FineR | 22.57 [21.7; 23.4] | 22.99 [22.1; 23.8] | 52.83 [52.0; 53.6] | 53.38 [52.6; 54.2] |

| Hiệu giữa hai phương pháp | sACC đa tên v2 | tên đúng v2 | phân cấp v2 | sACC đa tên v3 | tên đúng v3 | phân cấp v3 |
|---|---:|---:|---:|---:|---:|---:|
| CLIP − FiNDR | 5.73 [5.4; 6.1] | 16.83 [15.7; 18.0] | 6.60 [5.8; 7.4] | 5.73 [5.4; 6.1] | 16.81 [15.7; 18.0] | 6.58 [5.8; 7.4] |
| FiNDR − E-FineR | 3.04 [2.8; 3.3] | 18.18 [17.0; 19.4] | 9.89 [9.0; 10.7] | 3.04 [2.8; 3.3] | 18.40 [17.2; 19.6] | 10.04 [9.2; 10.9] |
| FiNDR − FineR | 3.84 [3.5; 4.1] | 23.77 [22.6; 24.9] | 12.01 [11.2; 12.7] | 3.84 [3.5; 4.1] | 24.04 [22.8; 25.2] | 12.14 [11.3; 12.9] |
| E-FineR − FineR | 0.80 [0.6; 1.0] | 5.58 [4.8; 6.4] | 2.11 [1.6; 2.6] | 0.80 [0.6; 1.0] | 5.64 [4.8; 6.4] | 2.10 [1.6; 2.6] |

| Ảnh hưởng của danh sách (so với v2) | Giá trị | KTC 95% |
|---|---:|---:|
| CLIP | sACC_multi | v3 - v2 | 0.00 | [0.00; 0.00] |
| FiNDR | sACC_multi | v3 - v2 | 0.00 | [0.00; 0.00] |
| E-FineR | sACC_multi | v3 - v2 | 0.00 | [-0.00; 0.00] |
| FineR | sACC_multi | v3 - v2 | 0.00 | [-0.00; 0.00] |
| gap (CLIP - FiNDR) | sACC_multi | v3 - v2 | 0.00 | [-0.00; 0.00] |
| gap (FiNDR - E-FineR) | sACC_multi | v3 - v2 | -0.00 | [-0.00; 0.00] |
| CLIP | name_accept | v3 - v2 | 0.67 | [0.50; 0.85] |
| FiNDR | name_accept | v3 - v2 | 0.69 | [0.52; 0.87] |
| E-FineR | name_accept | v3 - v2 | 0.47 | [0.33; 0.61] |
| FineR | name_accept | v3 - v2 | 0.42 | [0.29; 0.55] |
| gap (CLIP - FiNDR) | name_accept | v3 - v2 | -0.02 | [-0.09; 0.05] |
| gap (FiNDR - E-FineR) | name_accept | v3 - v2 | 0.22 | [0.13; 0.32] |
| CLIP | hierarchical | v3 - v2 | 0.67 | [0.50; 0.85] |
| FiNDR | hierarchical | v3 - v2 | 0.69 | [0.52; 0.87] |
| E-FineR | hierarchical | v3 - v2 | 0.54 | [0.39; 0.70] |
| FineR | hierarchical | v3 - v2 | 0.56 | [0.41; 0.71] |
| gap (CLIP - FiNDR) | hierarchical | v3 - v2 | -0.02 | [-0.09; 0.05] |
| gap (FiNDR - E-FineR) | hierarchical | v3 - v2 | 0.15 | [0.08; 0.23] |

