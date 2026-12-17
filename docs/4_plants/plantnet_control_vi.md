# Đối chứng Pl@ntNet-300K cho phần cây thuốc (plantnet v1)

Ngày 06/12/2026.

**Câu hỏi:** điểm thấp ở bộ cây thuốc Việt Nam là do **cây thuốc Việt Nam lạ** với CLIP và Qwen, hay do **thực vật nói chung khó**?

**Cách làm:** chạy lại đúng thiết kế vnmed v1 (100 loài, cùng seed, cùng các mốc, cùng prompt) trên Pl@ntNet-300K. Đây là bộ thực vật phần lớn là cây châu Âu, gần với dữ liệu các mô hình đã thấy hơn.

- **API:** 845 request tính tiền, **0,32 USD**. Có 140 lần provider báo HTTP 429; tất cả được thử lại và không tính tiền.
- **Chấm điểm:** chạy trên máy, với mạng bị chặn.
- **Ảnh:** không chép ảnh vào đây. Ảnh Pl@ntNet-300K theo giấy phép CC BY.

## 1. Thiết kế

- **Nguồn:** bản Hugging Face `mikehemberger/plantnet300K`. Số ảnh mỗi split khớp bản Zenodo v1.1: 243.916 / 31.118 / 31.112 ảnh, 1.081 mã lớp.
  - Tên loài lấy từ `metadata.csv` của bản này, dạng Latin không có tên tác giả.
- **Chốt protocol trước khi mở ảnh:** [protocol/plantnet_v1.json](../../configs/plantnet_v1.json). Script: `ma_nguon/plantnet_prepare.py`.
  - **Loại tên trùng:** 57 tên loài dùng chung cho 2–3 mã lớp, có lẽ vì mất tên tác giả. Các lớp này bị loại vì không biết đúng tên.
  - **Điều kiện:** ít nhất 25 ảnh train và 16 ảnh test chính thức. Có 213 lớp đủ điều kiện; rút ngẫu nhiên **100 loài** với seed 20261206.
  - **Số ảnh mỗi loài:** tối đa 75 ảnh train làm kho rút ảnh khám phá, tối đa 50 ảnh test chính thức. Tổng 7.500 ảnh train và 3.857 ảnh test.
  - **Lọc ảnh:** không có ảnh lỗi, ảnh trùng trong loài, ảnh trùng giữa hai loài hay ảnh train trùng ảnh test.
- **Tập khám phá** rút giống vnmed: `balanced3` 3 ảnh/loài (300 ảnh); `longtail` round(30/√hạng), tối thiểu 2 (554 ảnh).
- **Bảng tên:** từ API công khai GBIF, xem `bang_ten/`.
  - Tên Latin đồng nghĩa: 97 loài có ít nhất một tên.
  - Tên tiếng Anh: 93 loài có tên ưu tiên, trung bình 5,3 tên/loài.
  - 16 tên trong Pl@ntNet hiện là tên đồng nghĩa trong GBIF, ví dụ *Anemone hepatica* → *Hepatica nobilis*. Tên được chấp nhận trong GBIF được tính là tên đồng nghĩa.

## 2. Kết quả, so với cây thuốc Việt Nam

| Chỉ số | Cây thuốc VN (vnmed v1) | Pl@ntNet-300K | Chênh |
|---|---:|---:|---:|
| CLIP với tên Latin đúng: top-1 | 21,76% | 34,69% | +12,9 |
| CLIP với tên Latin đúng: cACC | 26,48 | 39,31 | +12,8 |
| CLIP với tên tiếng Anh (thiếu thì Latin): top-1 | 14,05% | 33,32% | +19,3 |
| FiNDR `balanced3`: cACC | 27,75 ± 0,12 | 42,75 ± 0,11 | +15,0 |
| FiNDR `longtail`: cACC | 28,58 ± 0,19 | 46,13 ± 0,16 | +17,6 |
| FiNDR `balanced3`: sACC Latin / đa tên | 43,51 / 54,20 | 52,58 / 63,84 | +9,1 / +9,6 |
| FiNDR `balanced3`: NMI | 50,72 | 66,92 | +16,2 |
| FiNDR − CLIP tên Latin (cACC), `balanced3` / `longtail` | +1,27 / +2,10 | +3,44 / +6,82 | |
| Qwen gọi đúng tên, cùng luật*, `balanced3` | 16,0% | 29,7% | +13,7 |
| Qwen chỉ đúng chi, `balanced3` | 13,3% | 24,0% | +10,7 |
| Metadata trong 10 lần gọi | plant / species 9, tree / species 1 | plant / species 8, flower / species 2 | |

\* "Cùng luật" nghĩa là khớp chính xác với tên Latin, tên Latin đồng nghĩa hoặc **một** tên tiếng Anh ưu tiên. Nếu chấp nhận mọi tên tiếng Anh trong GBIF, Pl@ntNet đạt 30,7% (`balanced3`) và 33,4% (`longtail`). Bộ cây thuốc không có danh sách tên tiếng Anh đầy đủ, nên không tính được con số tương ứng.

Bảng gốc: [ket_qua/tables.md](../../outputs/plantnet/tables.md).

## 3. Cách đọc

1. **Phần lớn khoảng cách là do "lạ", không phải do thực vật khó.** Trên Pl@ntNet, mọi chỉ số đều cao hơn rõ:
   - CLIP biết tên đúng: +12,8 cACC.
   - Qwen gọi đúng tên: gần gấp đôi.
   - FiNDR: +15 đến +17,6 cACC.

   **Điều này không phụ thuộc vào độ chi tiết của tập con.** Tập con Pl@ntNet có 20 chi chứa từ 2 loài trở lên, ví dụ *Sedum* 8 loài, *Anemone* và *Trifolium* mỗi chi 6 loài. Tập con cây thuốc chỉ có 5 chi như vậy. Tức là Pl@ntNet khó hơn về độ chi tiết mà vẫn được điểm cao hơn.
2. **Dù vậy, thực vật vẫn khó hơn chó mèo và chim.**
   - Ngay trên Pl@ntNet, CLIP chỉ đạt 34,7% top-1 khi biết tên đúng.
   - Qwen gọi đúng khoảng 30% tên, so với khoảng 56% trên Birds.
3. **Khi mô hình quen miền hơn, FiNDR hơn CLIP-tên-đúng nhiều hơn**: +3,4 đến +6,8 điểm trên Pl@ntNet, so với +1,3 đến +2,1 trên cây thuốc.
   - Lý do: bộ phân loại của FiNDR học thêm từ đặc trưng ảnh khám phá. Phần này chỉ có ích khi tên VLM và phiếu bầu CLIP đủ tốt.
   - Ở miền lạ, cả tên lẫn phiếu bầu đều yếu, nên phần hơn bị thu hẹp.
4. **Tập khám phá đuôi dài giúp FiNDR trên Pl@ntNet** (+3,4 cACC), trên cây thuốc thì gần như không đổi (+0,8), còn trên Pets thì tụt (−3,4).
   - Một cách giải thích: thực vật có nhiều cơ quan khác nhau (hoa, lá, quả, vỏ). Ảnh nhiều hơn cho mỗi loài giúp phủ các góc nhìn đó.
   - Chưa kiểm chứng; cần thử nhiều lượt rút ảnh.
5. **sACC Latin vẫn đánh giá thấp hơn sACC đa tên khoảng 11 điểm.** Kết luận của Pilot B, rằng chỉ dùng sACC một tên là không đủ, đúng cho cả hai bộ thực vật.

## 4. Giới hạn

- **Có thể đã thấy dữ liệu:** ảnh Pl@ntNet công khai, có thể nằm trong dữ liệu huấn luyện của CLIP hoặc Qwen. Ảnh của bộ cây thuốc cũng từ GBIF. Vì vậy "quen" ở đây nghĩa là quen loài và quen ảnh, không tách riêng được.
- **Phân bố loại ảnh khác nhau:** Pl@ntNet chủ yếu là ảnh hoa và lá từ ứng dụng. Bộ cây thuốc có cả ảnh mẫu khô và ảnh vẽ.
- **Ba tên GBIF chỉ khớp đến chi hoặc họ:** *Anemone pulsatilla*, *Sedum forsterianum*, *Sedum sediforme*. Script lấy bản ghi cấp loài trùng tên thay thế. Với *Anemone pulsatilla*, bản ghi được chọn có thể không đúng loài (GBIF chọn *Pulsatilla pratensis*). Ảnh hưởng chỉ ở sACC đa tên và kiểm tra tên của 1 loài.
- **Hash script không còn khớp file hiện tại:** sau khi chốt protocol, tôi sửa phần tra tên GBIF trong `plantnet_prepare.py`, ở bước `names`. Phần chọn loài và ảnh không đổi.
- **Kiểm tra tên** chỉ so khớp chính xác, nên tỷ lệ tên đúng là cận dưới. Chỉ có một lượt sinh tên.

## 5. Nội dung thư mục

| Thư mục | Nội dung | Bản gốc |
|---|---|---|
| `protocol/` | `plantnet_v1.json` (100 loài, danh sách file train/test cố định), `extract_report.json` | `configs/`, `datasets/plantnet300k/` |
| `bang_ten/` | `names.csv` (Latin, tên GBIF được chấp nhận, đồng nghĩa, tên Anh ưu tiên và mọi tên Anh), thống kê | `datasets/plantnet300k/` |
| `ket_qua/` | Mốc CLIP, `report.json`, `tables.md`; với mỗi kịch bản: `summary.json`, `vocabulary.json`, `name_check.csv`, kết quả parse (0 lỗi) | `outputs/plantnet/` |
| `phan_hoi_vlm/` | 10 lần gọi meta, metadata đã dùng, 835 response gốc, provenance | `outputs/plantnet/` |
| `log/` | Log trích ảnh, log gửi API (đã bỏ các dòng retry) | |

**Chạy lại** từ thư mục gốc Nexus. Các bước chấm điểm không cần API:

```powershell
.venv\Scripts\python.exe scripts\plantnet_prepare.py extract
.venv\Scripts\python.exe scripts\vnmed_run.py clip --dataset plantnet
.venv\Scripts\python.exe scripts\vnmed_run.py import --dataset plantnet
.venv\Scripts\python.exe scripts\vnmed_run.py eval --dataset plantnet
.venv\Scripts\python.exe scripts\vnmed_run.py names --dataset plantnet
.venv\Scripts\python.exe scripts\vnmed_run.py report --dataset plantnet
```

Đọc parquet cần `pyarrow` 17. Bản mới nhất đòi NumPy 2, không dùng được trong môi trường này.
