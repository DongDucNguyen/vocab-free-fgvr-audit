# Pilot C bản thật (v1): FiNDR với tập khám phá lớn hơn và lệch thật

Ngày 06/12/2026. Model `qwen/qwen2.5-vl-72b-instruct` qua OpenRouter (Parasail, fp8). Có 1.354 request tính tiền, tổng **0,31 USD**. Chấm điểm chạy trên máy, với mạng bị chặn. Đây là bản sao; bản gốc nằm trong `outputs/pilot_c_real/`, `outputs/results/<bộ>/pilot_c_*`, `outputs/manifests/pilot_c_*` và `configs/pilot_c_real_v1.json`.

## 1. Thiết kế

Thiết kế được chốt trong [pilot_c_real_v1.json](../../configs/pilot_c_real_v1.json) **trước khi gửi request nào**. File đó lưu hash của script và của các manifest. Script: [scripts/pilot_c_real.py](../../scripts/pilot_c_real.py).

- **Bộ dữ liệu:** Pets (37 lớp) và Birds/CUB (200 lớp). Ảnh khám phá chỉ lấy từ tập train; test là tập test chính thức đầy đủ (Pets 3.669 ảnh, Birds 5.794 ảnh). Flowers và Cars chưa làm vì pipeline chấm hiện chỉ nhận Pets và Birds.
- **Kịch bản `longtail`:**
  - Xếp ngẫu nhiên thứ tự các lớp (seed 20261206).
  - Lớp ở hạng r có round(H/√r) ảnh, tối thiểu 2. H = 50 với Pets, 30 với Birds.
  - Pets: 537 ảnh, 8–50 ảnh/lớp. Birds: 797 ảnh, 2–30 ảnh/lớp.
- **Kịch bản `longtail_missing20`:**
  - Giống `longtail`, nhưng bỏ hẳn 20% số lớp ở cuối thứ hạng: Pets bỏ 8 lớp, Birds bỏ 40 lớp.
  - Phương pháp không được biết số lớp.
  - Kịch bản này dùng lại nguyên câu trả lời VLM của `longtail`. Nó mô phỏng các lớp chưa từng được chụp, còn đầu ra của mô hình giữ nguyên.
- **Metadata:** theo đúng luật của mã gốc, tức 1 lần gọi trên ảnh đầu, giữa và cuối. Ngoài ra gọi thêm 9 lần với ảnh của 3 lớp ngẫu nhiên, chỉ để đo độ dao động, không dùng cho lượt chạy.
- **So sánh với:**
  - FiNDR cân bằng 3 ảnh/lớp, tức các lượt `fresh` của Pilot A;
  - CLIP dùng tên đúng của mọi lớp;
  - **CLIP_seen**: CLIP chỉ biết tên đúng của các lớp có ảnh khám phá.
- **Phạm vi:** lượt này đo **mốc FiNDR thật** trong điều kiện lệch, chưa thử phương pháp mới. Vì vậy tiêu chí "vượt FiNDR ≥ 3 cACC" chưa được đánh giá.

## 2. Kết quả

| Bộ | Tập khám phá | Ảnh KP | Lớp có ảnh | FiNDR cACC | FiNDR sACC | CLIP mọi lớp cACC | CLIP_seen cACC |
|---|---|---:|---:|---:|---:|---:|---:|
| Pets | cân bằng 3 ảnh/lớp (Pilot A) | 111 | 37 | 79,34 ± 0,27 | 81,58 | 81,66 | 81,66 |
| Pets | `longtail` | 537 | 37 | 75,91 ± 0,24 | 81,49 | 81,66 | 81,66 |
| Pets | `longtail_missing20` | 468 | 29 | 66,54 ± 0,21 | 75,55 | 81,66 | 64,92 |
| Birds | cân bằng 3 ảnh/lớp (Pilot A) | 600 | 200 | 58,08 ± 0,12 | 76,09 | 57,32 | 57,32 |
| Birds | `longtail` | 797 | 200 | 57,14 ± 0,16 | 76,88 | 57,32 | 57,32 |
| Birds | `longtail_missing20` | 717 | 160 | 51,47 ± 0,14 | 73,71 | 57,32 | 49,69 |

Ở các dòng cân bằng và `longtail`, mọi lớp đều có ảnh, nên CLIP_seen bằng CLIP mọi lớp.

**Metadata qua 10 lần gọi:**
- Pets: `animal / species` 6 lần, `dog / breed` 2 lần, `cat / breed` 1 lần, `pet / animal` 1 lần.
- Birds: `bird / species` 9 lần, `animal / species` 1 lần.
- Lần gọi theo luật gốc cho kết quả **Pets `animal / species`** và **Birds `bird / species`**. Hai lượt chạy dùng metadata này.

## 3. Cách đọc

1. **Tập khám phá nhiều ảnh hơn nhưng lệch thì không giúp FiNDR.**
   - Pets có gần 5 lần số ảnh nhưng cACC tụt 3,4 điểm so với 3 ảnh/lớp. Birds tụt 0,9 điểm.
   - Lý do có thể là phiếu bầu tên bị các lớp nhiều ảnh lấn át; cần kiểm tra thêm. Số tên ứng viên Pets tăng từ 50 lên 75.
2. **Khi thiếu 20% số lớp, FiNDR mất 9–10 điểm cACC** so với `longtail`. Dù vậy, FiNDR vẫn hơn CLIP_seen khoảng 1,6 (Pets) và 1,8 (Birds) điểm.
   - Một lý do: tên đoán sai trên ảnh của lớp khác đôi khi **trùng đúng tên lớp vắng mặt**.
   - Trong từ vựng được giữ có 1/8 tên lớp vắng mặt của Pets và 6/40 của Birds (so khớp sau chuẩn hóa). Nhờ vậy FiNDR "đoán trúng" một phần lớp chưa thấy.
3. **Metadata của Pets dao động thật.** Ở Pilot A, kết quả `animal / species` có thể chỉ do xui. Ở đây nó lặp lại trong 6/10 lần gọi, với các bộ ba ảnh khác nhau. Birds thì ổn định.
   - Đây là hướng cải tiến mạnh nhất hiện có cho Pilot C. Ở Pilot A, đổi metadata làm cACC đổi 7,6 điểm, vượt xa ngưỡng 3 điểm.
   - Cần thử trên Flowers, Cars và cây thuốc trước khi đề xuất thành phương pháp.

## 4. Nội dung thư mục

| Mục | Nội dung |
|---|---|
| [pilot_c_real_v1.json](../../configs/pilot_c_real_v1.json) | Protocol đã chốt: thứ tự lớp, số ảnh mỗi lớp, các lớp bị bỏ, hash manifest |
| `ket_qua/` | `report.json`, `tables.md`; với mỗi bộ và kịch bản: `summary.json`, `vocabulary.json`, CLIP_seen, kết quả parse (0 lỗi) |
| `phan_hoi_vlm/` | 10 lần gọi meta, metadata đã dùng, response gốc của API, provenance |
| `log/` | Log gửi API và log chấm điểm |

## 5. Còn lại

- **Kiểm toán tên** cho đầu ra Pilot C: chưa làm, vì có rất nhiều cặp tên mới cần gán nhãn tay.
- **Thêm Flowers và Cars:** cần viết adapter cho pipeline chấm.
- ~~**Thử phương pháp "metadata ổn định"**~~ Đã thử bản v1 (chọn metadata bằng CLIP, không cần nhãn): **không đạt**. Pets giảm 1,3–1,4 điểm, Birds không đổi. Xem [phuong_phap_chon_metadata/](metadata_selection_vi.md).
