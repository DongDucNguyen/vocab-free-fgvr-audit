### Flowers: điểm phân cấp (6149 ảnh test, trung bình 10 seed, KTC 95% bootstrap 1000 lần)

| Phương pháp | Đúng nhóm | Đúng chi | Đúng hẳn | Điểm phân cấp |
|---|---:|---:|---:|---:|
| CLIP | 68.91 [67.7; 70.1] | 68.91 [67.7; 70.1] | 63.62 [62.4; 64.8] | 67.14 [66.0; 68.3] |
| FiNDR | 82.60 [81.7; 83.6] | 82.45 [81.6; 83.4] | 38.18 [37.0; 39.5] | 67.75 [66.9; 68.6] |
| E-FineR | 48.67 [47.4; 49.9] | 48.37 [47.1; 49.5] | 24.13 [23.1; 25.2] | 40.39 [39.3; 41.4] |
| FineR | 46.76 [45.6; 48.0] | 46.65 [45.4; 47.9] | 20.51 [19.5; 21.5] | 37.98 [37.0; 39.0] |

| Hiệu | Giá trị | KTC 95% |
|---|---:|---:|
| CLIP - FiNDR | group | -13.70 | [-14.94; -12.50] |
| CLIP - FiNDR | genus | -13.55 | [-14.82; -12.36] |
| CLIP - FiNDR | full | 25.44 | [23.77; 27.07] |
| CLIP - FiNDR | hierarchical | -0.60 | [-1.88; 0.65] |
| FiNDR - E-FineR | group | 33.94 | [32.64; 35.27] |
| FiNDR - E-FineR | genus | 34.09 | [32.76; 35.41] |
| FiNDR - E-FineR | full | 14.05 | [12.45; 15.59] |
| FiNDR - E-FineR | hierarchical | 27.36 | [26.12; 28.63] |
| FiNDR - FineR | group | 35.84 | [34.53; 37.19] |
| FiNDR - FineR | genus | 35.80 | [34.47; 37.16] |
| FiNDR - FineR | full | 17.67 | [16.10; 19.26] |
| FiNDR - FineR | hierarchical | 29.77 | [28.55; 31.02] |
| E-FineR - FineR | group | 1.90 | [1.32; 2.46] |
| E-FineR - FineR | genus | 1.72 | [1.15; 2.27] |
| E-FineR - FineR | full | 3.61 | [2.90; 4.30] |
| E-FineR - FineR | hierarchical | 2.41 | [1.86; 2.95] |
