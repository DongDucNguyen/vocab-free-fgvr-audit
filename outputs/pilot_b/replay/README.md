# Pilot B, bước 2: chấm lại sACC đa tên trên test (Flowers, Cars)

Ngày 22/11/2026. Mọi thứ chạy trên máy, không gọi API. Dùng tên Qwen tác giả công bố, cùng classifier FiNDR như Pilot A (bỏ phiếu bằng L/14, prototype B/16, alpha 0,7, 10 seed). Baseline là CLIP B/16 dùng tên lớp đúng. Discovery công bố không trùng test nên **so được với Table 1**. Mã: `pilot_b/replay.py`.

## 1. Tái lập Table 1

| | Flowers cACC | Flowers sACC | Cars cACC | Cars sACC |
|---|---:|---:|---:|---:|
| FiNDR, Table 1 | 79,8 | 56,5 | 56,1 | 64,4 |
| FiNDR, local (10 seed) | 80,51 ± 0,16 | 56,64 | 56,66 ± 0,21 | **83,51** |
| CLIP tên đúng, Table 1 | 69,7 | 77,8 | 63,1 | 66,3 |
| CLIP tên đúng, local | 69,98 | 77,85 | 63,23 | **90,18** |

- cACC khớp ở cả hai tập, lệch 0,71 và 0,56 điểm, nằm trong ngưỡng ±1,5. sACC Flowers cũng khớp.
- **sACC Cars trong Table 1 bị tính sai.** Trong `data/car196.py` của upstream, nhãn test bị trừ 1 **hai lần**: dòng 100 (`img_[4][0][0] - 1`) và dòng 111 (`self.target[idx] - 1`). Kết quả là mỗi tên dự đoán bị so với tên của **lớp liền trước**. cACC không bị ảnh hưởng vì phép ghép Hungarian không phụ thuộc thứ tự nhãn, còn sACC thì có. Khi mình tính lại với nhãn lệch đi 1, ra **64,33** (FiNDR) và **66,29** (CLIP), trùng với 64,4 và 66,3 của Table 1. Các loader Birds, Dogs, Flowers và Pets không có lỗi này.
- Với nhãn đúng, sACC Cars là 83,5 (FiNDR) và 90,2 (CLIP). Khoảng cách giữa hai bên là **6,7 điểm, chứ không phải 1,9** như bảng gốc.

## 2. sACC đa tên (danh sách v2; v1 cho kết quả gần như giống)

sACC đa tên: với mỗi ảnh, lấy cosine SBERT lớn nhất giữa tên dự đoán và {tên lớp đúng + các tên đồng nghĩa được chấp nhận}. Tỷ lệ tên đúng: phần trăm ảnh test có tên dự đoán được luật xếp vào loại "đúng" hoặc "đồng nghĩa" với lớp thật của ảnh.

| | sACC gốc | sACC đa tên | Tỷ lệ tên đúng |
|---|---:|---:|---:|
| Flowers, FiNDR | 56,64 | **78,19** | 38,2% |
| Flowers, CLIP tên đúng | 77,85 | 79,89 | 63,6% |
| **Flowers, khoảng cách CLIP − FiNDR** | **21,2** | **1,7** | 25,4 |
| Cars, FiNDR | 83,51 | 84,63 | 46,3% |
| Cars, CLIP tên đúng | 90,18 | 90,36 | 63,2% |
| **Cars, khoảng cách CLIP − FiNDR** | **6,7** | **5,7** | 16,8 |

Phân loại tên trên test (FiNDR seed 1, v2):
- Flowers: đúng 12,4%, đồng nghĩa 25,8%, hẹp hơn 30,8%, rộng hơn 5,8%, cùng chi 3,8%, chưa rõ 6,5%, sai 14,9%.
- Cars: đúng 4,8%, đồng nghĩa 41,3%, đúng dòng nhưng thiếu phiên bản/năm 8,5%, sai đời 5,2%, sai kiểu thân 6,9%, sai dòng 33,3%.

## 3. Kết luận

- **Flowers: giải thích của tác giả đúng.** Khi chấp nhận tên đồng nghĩa, khoảng cách sACC giữa FiNDR và CLIP giảm từ 21,2 xuống 1,7 điểm. Phần lớn chênh lệch sACC trên Flowers là do thước đo chỉ chấp nhận một tên. Tuy vậy, tỷ lệ tên đúng theo luật của FiNDR (38%) vẫn thấp hơn CLIP (64%), vì 31% ảnh nhận tên **hẹp hơn** lớp (giống hoặc loài cụ thể trong lớp). Tên hẹp hơn không sai, nhưng cũng không trùng tên lớp.
- **Cars: giải thích của tác giả không đúng.** Dùng nhiều tên chỉ thu hẹp khoảng cách thêm 1 điểm. Một phần ba ảnh nhận tên sai dòng xe. Quan trọng hơn, sACC Cars trong bài bị tính với nhãn lệch, nên cả hai con số 64,4 và 66,3 đều cần sửa thành khoảng 83,5 và 90,2.
- Độ lệch giữa các seed rất nhỏ (≤0,25). Bất định chính nằm ở danh sách đồng nghĩa, vốn do AI soạn và chưa qua chuyên gia: v1 và v2 chênh nhau tới 0,6 điểm sACC đa tên trên Flowers.

## 4. Lưu ý

- E-FineR trong Table 1 có Cars sACC 64,0. Loader Cars của FiNDR có ghi chú của tác giả FineR ("Miu"), nên **có thể** số của E-FineR cũng bị lỗi lệch nhãn này. Chưa kiểm chứng được nếu không có đầu ra của E-FineR.
- Cars không có ảnh train, nhưng việc chấm không cần đến chúng.

## File

- `flowers/`, `cars/`: `summary.json` (trung bình và độ lệch 10 seed, kèm hash của mã, dữ liệu, mô hình), `baseline_clip_gt.json`, `run_XX.json` (chỉ số và phân loại tên theo từng seed), `predictions_*.npz`, `vocabulary.json`.
- Chạy lại: `.\.venv\Scripts\python.exe -m pilot_b.replay --dataset all`. Lần đầu mất khoảng 7 phút trên RTX 5070 Ti; các lần sau dùng cache đặc trưng nên chỉ khoảng 30 giây.
