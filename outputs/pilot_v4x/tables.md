| Ô | Loại | Số tên | FiNDR v1 cACC | v3 | v4 không gộp | **v4** | Chênh v4 | sACC v1 | sACC v4 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cars/longtail | xác nhận mới (chính) | 251 | 55.88 ± 0.22 | 54.92 | 59.11 | **56.75** | +0.87 | 74.61 | 74.63 |
| cars/longtail_missing20 | xác nhận mới (chính) | 213 | 49.28 ± 0.21 | 48.85 | 52.45 | **51.35** | +2.07 | 72.87 | 73.03 |
| dogs/longtail | xác nhận mới (chính) | 132 | 57.28 ± 0.13 | 58.78 | 54.55 | **55.30** | -1.97 | 71.56 | 70.39 |
| dogs/longtail_missing20 | xác nhận mới (chính) | 113 | 49.97 ± 0.09 | 50.80 | 48.72 | **48.96** | -1.02 | 67.21 | 66.58 |
| dogs/b3_published | cân bằng 3 ảnh/lớp (Table 1) | 141 | 56.18 ± 0.24 | 59.40 | 56.42 | **56.44** | +0.27 | 69.42 | 69.28 |
| dogs/b3_fresh | cân bằng 3 ảnh/lớp (Table 1) | 130 | 58.07 ± 0.23 | 60.35 | 58.38 | **58.51** | +0.43 | 70.40 | 70.19 |
| cars/b3_published | cân bằng 3 ảnh/lớp (Table 1) | 489 | 56.66 ± 0.21 | 59.25 | 57.55 | **59.87** | +3.21 | 83.51 | 84.06 |

primary_mean_gain_v3 (4 ô Cars/Dogs mới): +0.23
primary_mean_gain_refine_nomerge (4 ô Cars/Dogs mới): +0.60
primary_mean_gain_v4 (4 ô Cars/Dogs mới): -0.01
v4 trên 4 ô Cars/Dogs (≥ +3.0): KHÔNG ĐẠT
dogs/b3_published: FiNDR v1 56.18 so với Table 1 58.1 → -1.92 (ngoài ±1.5)
dogs/b3_fresh: FiNDR v1 58.07 so với Table 1 58.1 → -0.03 (trong ±1.5)
cars/b3_published: FiNDR v1 56.66 so với Table 1 56.1 → +0.56 (trong ±1.5)
CLIP B/16 với tên đúng, cars: cACC 63.23
CLIP B/16 với tên đúng, dogs: cACC 56.88
Chi phí API: 0.5330 USD, 1336 lượt gọi