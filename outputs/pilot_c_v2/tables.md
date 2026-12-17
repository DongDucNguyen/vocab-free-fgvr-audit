| Bộ | Kịch bản (✓ = ô chính) | FiNDR v1 | + gộp từ vựng | + gộp từ vựng + LLM | v2 đầy đủ | Số tên chọn |
|---|---|---:|---:|---:|---:|---|
| pets | `longtail` ✓ | 75.91 | 77.90 (+1.98) | 77.98 (+2.07) | 77.98 (+2.07) | 60 → 57 |
| pets | `longtail_missing20` ✓ | 66.54 | 68.51 (+1.97) | 68.75 (+2.21) | 68.75 (+2.21) | 49 → 46 |
| birds | `longtail` ✓ | 57.14 | 57.29 (+0.14) | 57.49 (+0.35) | 57.49 (+0.35) | 196 → 194 |
| birds | `longtail_missing20` ✓ | 51.47 | 51.61 (+0.14) | 51.84 (+0.37) | 51.84 (+0.37) | 172 → 170 |
| plantnet | `balanced3`  | 42.75 | 42.75 (+0.00) | 42.86 (+0.12) | 42.86 (+0.12) | 119 → 118 |
| plantnet | `longtail` ✓ | 46.13 | 46.15 (+0.03) | 46.15 (+0.03) | 46.15 (+0.03) | 161 → 159 |
| vnmed | `balanced3`  | 27.75 | 27.72 (-0.03) | 27.15 (-0.60) | 27.15 (-0.60) | 116 → 104 |
| vnmed | `longtail` ✓ | 28.58 | 28.63 (+0.06) | 28.45 (-0.12) | 28.45 (-0.12) | 176 → 156 |

Chênh cACC trung bình trên 6 ô chính, `lexical`: +0.72
Chênh cACC trung bình trên 6 ô chính, `lexical_llm`: +0.82
Chênh cACC trung bình trên 6 ô chính, `full`: +0.82
Tiêu chí Pilot C (≥ +3.0): KHÔNG ĐẠT
Chi phí API v2: 0.0376 USD