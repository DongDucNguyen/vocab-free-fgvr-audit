# Pilot C, miền lạ: cây thuốc Việt Nam (vnmed v1)

Ngày 06/12/2026. Bộ dữ liệu: **Viet Medi Species 2026** (Kaggle, bản 2; 23,1 GB; 310.647 ảnh). Lý do chọn và so sánh với các bộ khác ở [PHAN_TICH_BO_DU_LIEU.md](dataset_choice_vi.md).
- Có 833 request tính tiền, tổng **0,26 USD**.
- Chấm điểm chạy trên máy, với mạng bị chặn.
- Ảnh giữ giấy phép GBIF của nơi đăng, nên **không chép ảnh vào thư mục này**. Ở đây chỉ có metadata, kết quả và response API.

| Bước | Trạng thái |
|---|---|
| C1. Phân tích bộ dữ liệu | Xong |
| C2. Bảng tên Latin / Anh / Việt / tên Latin đồng nghĩa (GBIF) cho 3.892 loài | Xong, xem `bang_ten/` |
| C3. Tải, đếm ảnh, kiểm tra trùng lặp | Xong |
| C4. Protocol tập con, chốt trước khi mở ảnh nào | Xong, xem [protocol/vnmed_v1.json](../../configs/vnmed_v1.json) |
| C5. Mốc CLIP với tên Latin, Anh, Việt | Xong |
| C6. FiNDR với tên Qwen sinh mới, tập khám phá 3 ảnh/lớp và đuôi dài | Xong |
| C7. Kiểm tra tên tự động | Xong. **Cần người kiểm tra một mẫu** |
| C8. Đối chứng Pl@ntNet-300K, cùng thiết kế | Xong, 0,32 USD. Xem [doi_chung_plantnet/](plantnet_control_vi.md) |

## 1. Thiết kế (vnmed v1)

- **Tập con:** loài thực vật, trạng thái ACCEPTED, có ít nhất một tên Việt và ít nhất 40 ảnh trong kho. Có 2.144 loài đủ điều kiện; rút ngẫu nhiên **100 loài** với seed 20261206.
  - 67/100 loài có tên tiếng Anh.
  - Chỉ 5 chi có 2 loài được chọn. Vì vậy bộ này **đa dạng hơn là chi tiết**: có cả dương xỉ, cỏ, cây gỗ, lan.
- **Lọc ảnh:** giữ 11.437 ảnh, bỏ 31 ảnh trùng trong cùng loài. Không có ảnh lỗi và không có ảnh trùng giữa hai loài. Mỗi loài có 41–130 ảnh.
- **Chia dữ liệu:** mỗi loài 60% train / 40% test, tức 6.860 / 4.577 ảnh. Tập khám phá chỉ lấy từ train.
  - `balanced3`: 3 ảnh/loài, tổng 300 ảnh.
  - `longtail`: round(30/√hạng) ảnh/loài, tối thiểu 2, tổng 554 ảnh.
- **Tên đúng (GT)** là tên Latin. sACC đa tên lấy cosine lớn nhất với bất kỳ tên nào của loài: Latin, Latin đồng nghĩa, Anh, Việt.
- **Metadata:** theo luật của mã gốc. Kết quả là `plant / species / botanist`. Trong 10 lần gọi, 9 lần ra kết quả này, 1 lần ra `tree / species`, nên metadata **ổn định**, khác với Pets.

## 2. Kết quả

### Mốc CLIP B/16 khi được cho tên đúng của 100 loài

| Cách viết tên lớp | Top-1 | cACC |
|---|---:|---:|
| Latin | 21,76% | 26,48 |
| Tiếng Anh (nếu có, không thì Latin) | 14,05% | 22,35 |
| Tên Việt đầu tiên | 1,55% | 7,45 |

### FiNDR với tên Qwen sinh mới (10 seed)

| Tập khám phá | Ảnh KP | Tên ứng viên | cACC | sACC (Latin) | sACC đa tên | NMI | Tên đúng (mọi loại) | Chỉ đúng chi |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `balanced3` | 300 | 207 | 27,75 ± 0,12 | 43,51 | 54,20 | 50,72 | 16,0% | 13,3% |
| `longtail` | 554 | 316 | 28,58 ± 0,19 | 44,26 | 54,20 | 52,96 | 15,3% | 14,8% |

"Tên đúng" gồm đúng tên Latin (13,0%), đúng tên Latin đồng nghĩa, hoặc đúng tên Anh. Không có ảnh nào được gọi bằng tên Việt, vì prompt yêu cầu tên tiếng Anh.

## 3. Cách đọc

1. **Đây đúng là miền lạ.**
   - CLIP được cho đủ tên Latin đúng mà chỉ đạt 21,8% top-1. Con số này trên Flowers là khoảng 70%, trên Pets khoảng 82%.
   - Với tên Việt, CLIP gần như đoán mò: 1,6%, trong khi mức ngẫu nhiên là 1%.
   - Tên tiếng Anh còn kém tên Latin, có lẽ vì tên Anh của cây thuốc thường ít gặp, ví dụ "emetic-nut", "Council tree".
2. **Qwen chỉ gọi đúng tên khoảng 15–16% số ảnh**, so với khoảng 56% trên Birds. Thêm 13–15% ảnh chỉ đúng chi, ví dụ *Ocimum basilicum* → *Ocimum tenuiflorum*, *Ficus altissima* → *Ficus microcarpa*.
3. **FiNDR vẫn nhỉnh hơn CLIP dùng tên đúng một chút** (27,75 so với 26,48 cACC). Hiện tượng này giống Flowers: tên VLM sai nhưng ảnh khám phá giúp bộ phân loại. Ở miền này cả hai đều thấp.
4. **Tập khám phá đuôi dài không làm FiNDR tụt** (+0,8 cACC), khác với Pets (−3,4).
5. **sACC Latin (43,5) đánh giá thấp kết quả hơn sACC đa tên (54,2)**, chênh khoảng 10,7 điểm. Lý do là có nhiều tên đồng nghĩa và tên thường gọi. Điều này củng cố kết luận của Pilot B: chỉ dùng sACC một tên là không đủ.
6. **Đối chứng Pl@ntNet-300K** (cùng thiết kế) cho thấy phần lớn khoảng cách là do miền lạ. Trên Pl@ntNet:
   - CLIP với tên đúng đạt 39,31 cACC, so với 26,48 ở cây thuốc.
   - FiNDR đạt 42,75 / 46,13, so với 27,75 / 28,58.
   - Qwen gọi đúng 29,7% tên, so với 16,0%.

   Điều này đúng dù tập con Pl@ntNet chi tiết hơn: 20 chi có từ 2 loài trở lên, so với 5 chi. Chi tiết ở [doi_chung_plantnet/](plantnet_control_vi.md).

## 4. Giới hạn

- **Kiểm tra tên chỉ so khớp chính xác** với bảng tên. Tên tiếng Anh khác với bảng bị tính "khác", ví dụ "Sea Purslane" và "Shoreline Seapurslane". Vì vậy tỷ lệ tên đúng là **cận dưới**. Cần người kiểm tra một mẫu.
- **Ảnh lấy từ GBIF** gồm cả ảnh mẫu khô, ảnh vẽ và ảnh chỉ có một phần cây. Chưa lọc loại ảnh.
- **Chỉ có một lượt sinh tên.** ± chỉ là độ lệch giữa các seed tăng cường ảnh.
- **Tập con rút ngẫu nhiên nên ít loài cùng chi.** Muốn thử độ chi tiết như FiNDR, cần thêm một tập con chọn theo chi, ví dụ *Ficus*, *Ardisia*, *Dendrobium*.

## 5. Nội dung thư mục

| Thư mục | Nội dung |
|---|---|
| [PHAN_TICH_BO_DU_LIEU.md](dataset_choice_vi.md) | Phân tích và xếp hạng các bộ dữ liệu, nguồn |
| `bang_ten/` | `names.csv` (3.892 loài: Latin, Anh, Việt, tên Latin đồng nghĩa, họ, chi) và thống kê |
| `protocol/` | `vnmed_v1.json` (100 loài, hash), `extract_report.json` (lọc, số ảnh mỗi loài), `zip_index.json` |
| `ket_qua/` | Mốc CLIP, `report.json`, `tables.md`; với mỗi kịch bản: `summary.json`, `vocabulary.json`, `name_check.csv`, kết quả parse |
| `phan_hoi_vlm/` | 10 lần gọi meta, metadata đã dùng, 823 response gốc |
| `log/` | Log pipeline, log chấm điểm, log bảng tên |
| [doi_chung_plantnet/](plantnet_control_vi.md) | Đối chứng Pl@ntNet-300K: protocol, bảng tên, kết quả, response API |

Mã nguồn: `ma_nguon/vnmed_names.py`, `vnmed_prepare.py`, `vnmed_run.py` (có `--dataset plantnet`), `plantnet_prepare.py`.

## 6. Bước tiếp theo

1. ~~Chạy đối chứng Pl@ntNet-300K~~ Xong (mục 3.6).
2. Thêm một tập con chọn theo chi để thử độ chi tiết.
3. Nhờ người kiểm tra mẫu `name_check.csv` và bổ sung tên tiếng Anh còn thiếu.
