### Mốc CLIP B/16 zero-shot trên test (dùng tên đúng)

| Cách viết tên lớp | Top-1 | cACC |
|---|---:|---:|
| Latin | 21.76 | 26.48 |
| Tiếng Anh (nếu có, không thì Latin) | 14.05 | 22.35 |
| Tên Việt đầu tiên | 1.55 | 7.45 |

Số loài có tên tiếng Anh: 67/100. Bộ: vnmed.

### FiNDR với tên Qwen sinh mới

| Tập khám phá | Ảnh KP | Tên ứng viên | cACC | sACC (Latin) | sACC đa tên | NMI | Tên đúng (mọi loại) | Đúng chi |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `balanced3` | 300 | 207 | 27.75 ± 0.12 | 43.51 | 54.20 | 50.72 | 16.0% | 13.3% |
| `longtail` | 554 | 316 | 28.58 ± 0.19 | 44.26 | 54.20 | 52.96 | 15.3% | 14.8% |

Metadata (10 lần gọi): plant / species / botanist: 9, tree / species / botanist: 1

Chi phí API: 0.2614 USD cho 833 request.