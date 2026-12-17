# Kiểm tra bằng AI thay cho chuyên gia (16/12/2026)

Không có chuyên gia, nên các việc dưới đây do **Claude (AI)** làm. Claude có tra thêm cơ sở dữ liệu tên GBIF.
Kết quả **không phải xác nhận độc lập của chuyên gia**. Trong bài, ghi: *"checked by an LLM assistant with GBIF name resolution; not verified by a botanist"*.

## 1. Tên cây do Qwen sinh (cây thuốc VN, Pl@ntNet; cả `balanced3` và `longtail`)

**Cách làm:**
- Lấy mọi cặp (lớp đúng, tên dự đoán) bị so khớp tự động xếp vào `khac`: 711 cặp khác nhau.
- Tra từng tên dự đoán bằng GBIF species/match.
  - Cùng loài theo GBIF: tính là đúng (đồng nghĩa).
  - Cùng chi: đúng chi.
  - GBIF khớp chắc chắn (EXACT hoặc FUZZY, độ tin ≥ 90) sang chi khác: sai.
- Còn lại 115 cặp GBIF không tra được, chủ yếu là tên thông thường tiếng Anh. Claude duyệt từng cặp theo tên, không xem ảnh.
- Kiểm tra ngẫu nhiên 50 cặp bị gán "sai" tự động: 50/50 đúng là sai. Có 1 ca ranh giới: Hebe xếp trong Veronica theo phân loại mới.

**Kết quả** (% ảnh discovery):

| Bộ, kịch bản | Đúng loài: tự động → sau duyệt | Chỉ đúng chi: tự động → sau duyệt |
|---|---|---|
| Cây thuốc `balanced3` | 16,0 → **16,3** | 13,3 → 14,3 |
| Cây thuốc `longtail` | 15,3 → **15,3** | 14,8 → 15,0 |
| Pl@ntNet `balanced3` | 30,7 → **31,0** | 24,0 → 25,7 |
| Pl@ntNet `longtail` | 33,4 → **33,9** | 29,1 → 31,2 |

**Kết luận:** con số tự động gần như chính xác. Phần đúng loài chỉ tăng 0,0–0,5 điểm. Những tên rơi vào `khac` hầu hết là tên cây khác thật, không phải đồng nghĩa bị bỏ sót.

File:
- `*_name_review_pairs.csv`: kết quả tự động.
- `*_name_review_claude.csv`: phán quyết của Claude cho 115 cặp.
- `plant_name_review_summary.json`.

## 2. Nhận dạng ảnh Flowers-102 (Claude xem lại 8 ảnh mỗi lớp)

| Lớp | Nhận dạng | Mức tin | Căn cứ |
|---|---|---|---|
| Orange Dahlia | **Tithonia rotundifolia** (hướng dương Mexico) | cao | Hoa đơn, 8–13 cánh cam; đĩa vàng; lá to, chia thùy, mặt nhung. Không có đặc điểm thược dược |
| Tree Mallow | **Malva trimestris** (lavatera một năm), không phải M. arborea | khá | Hoa to hình phễu, hồng có gân đậm, có dạng trắng 'Mont Blanc'. M. arborea là cây bụi, hoa nhỏ hơn, tím đậm ở họng. Chưa loại trừ hẳn Malva × clementii |

Ảnh minh hoạ: `Orange_Dahlia.jpg` và `Tree_Mallow.jpg`.
Lưu ý: lần nhận dạng đầu (29/11) cũng do Claude làm, nên lần xem lại này **không độc lập** với lần đầu.

## 3. Năm tên hoa `khong_chac`

| Lớp | Tên | Phán quyết cho `v3_label` (theo nhãn) | Theo ảnh (`v3`) | Ảnh hưởng điểm |
|---|---|---|---|---|
| Bishop of Llandaff | Dahlia pinnata (broader) | giữ ở mức broader. Giống là D. ×hortensis; D. pinnata là cha mẹ, chỉ còn đúng ở mức chi Dahlia | như nhãn | FiNDR có dự đoán "Dahlia Pinnata", nhưng điểm phân cấp vẫn chỉ cho mức chi. **Không đổi điểm** |
| Tree Mallow | sea mallow, Malva arborea, Lavatera arborea | đúng: là tên của loài danh nghĩa M. arborea | sai: ảnh là M. trimestris | **Không phương pháp nào dự đoán các tên này**, không đổi điểm |
| Tree Mallow | tree lavatera (broader) | giữ broader | sai | không đổi điểm |

Vì vậy **không cần chấm lại Pilot B**. Kết quả `v3_label` hiện có giữ nguyên.

## 4. Những gì AI không thay được
- Danh sách xe vẫn là "Claude duyệt theo ủy quyền", không phải chuyên gia.
- Nhãn kiểm toán tên **mới** (Pilot A, 06/12) do AI gán. Chỉ bộ tên công bố từng được người (Quỳnh) kiểm mẫu: Pets đồng ý 100%, Birds 95,6%.
- Nếu sau này có chuyên gia, nên ưu tiên xác nhận 2 nhận dạng ảnh ở mục 2.
