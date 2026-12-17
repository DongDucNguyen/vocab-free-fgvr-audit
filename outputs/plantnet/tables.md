### Mốc CLIP B/16 zero-shot trên test (dùng tên đúng)

| Cách viết tên lớp | Top-1 | cACC |
|---|---:|---:|
| Latin | 34.69 | 39.31 |
| Tiếng Anh (nếu có, không thì Latin) | 33.32 | 36.40 |

Số loài có tên tiếng Anh: 93/100. Bộ: plantnet.

### FiNDR với tên Qwen sinh mới

| Tập khám phá | Ảnh KP | Tên ứng viên | cACC | sACC (Latin) | sACC đa tên | NMI | Tên đúng (mọi loại) | Đúng chi |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `balanced3` | 300 | 184 | 42.75 ± 0.11 | 52.58 | 63.84 | 66.92 | 30.7% | 24.0% |
| `longtail` | 554 | 248 | 46.13 ± 0.16 | 54.97 | 67.04 | 69.59 | 33.4% | 29.1% |

Metadata (10 lần gọi): plant / species / botanist: 8, flower / species / botanist: 2

Chi phí API: 0.3217 USD cho 845 request.