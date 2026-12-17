# Kết quả duyệt, danh sách đồng nghĩa v3 và chấm lại Pilot B (29/11/2026)

Ở bước này mình nhận lại 3 file đã duyệt, lập danh sách v3, chấm lại 4 phương pháp và đo mức đồng ý giữa người duyệt và AI. Không gọi API, không dùng mạng.

## 1. Người duyệt và độ phủ

| File | Người duyệt (ghi trong file) | Đã duyệt |
|---|---|---:|
| Hoa | Claude-AI tra cứu, Nguyên kiểm tra | 481/481 tên (đủ cả ưu tiên 1 và 2) |
| Xe | Chien/Claude (ủy quyền) | 36/36 lớp ưu tiên 1, 32/160 lớp ưu tiên 2 (20%) |
| Kiểm toán tên | Quỳnh (có xem ảnh) | 184/184 ảnh |

**Lưu ý về tính độc lập.**
- File xe do Claude duyệt theo ủy quyền. Như vậy là AI kiểm tra lại danh sách do AI soạn, chưa phải chuyên gia độc lập kiểm tra.
- File hoa do AI tra cứu, người kiểm tra lại. Phần nhận dạng theo ảnh ([THEO ẢNH]) cũng do AI làm, và chính người duyệt ghi rằng vài lớp cần chuyên gia xác nhận (Orange Dahlia, Tree Mallow).
- Chỉ file kiểm toán tên là do người duyệt trực tiếp, có xem ảnh.

## 2. Danh sách v3

Mã: `pilot_b/review_v3.py`. Mỗi thay đổi đều lấy từ một dòng CSV; nhật ký đầy đủ nằm trong `v3_changes.json`.

| Danh sách | Cách lập | Số thay đổi so với v2 |
|---|---|---:|
| Hoa `v3_label` | Chỉ áp các phán quyết **không dựa trên ảnh**, nên tên vẫn được so với loài danh nghĩa của lớp | 30 |
| Hoa `v3` | Áp **mọi** phán quyết, kể cả phán quyết theo ảnh, nên tên được so với cây thật có trong ảnh | 98 |
| Xe `v3` | Sửa năm cho 3 lớp (Infiniti G IPL, Daewoo Nubira, Fisker Karma); thêm xe song sinh Express ↔ Savana; thêm tên Q60 IPL | 6 lớp |

Quy tắc áp phán quyết:
- `dung` và `khong_chac`: giữ nguyên.
- `sai`: bỏ tên. Nếu người duyệt ghi tên đúng thì thêm tên đó vào cùng nhóm.
- `chuyen`: chuyển tên sang nhóm mà người duyệt ghi.

Có vài thay đổi phán quyết ngụ ý nhưng không ghi thẳng vào ô, ví dụ chi mới của 9 lớp đã đối chiếu theo ảnh, hay 3 tên người duyệt chỉ đề xuất trong ghi chú. Các thay đổi này nằm trong các bảng `TARGET`, `IMAGE_TAXON`, `EXTRA` và `CARS_PATTERNS`, mỗi dòng có ghi lý do.

## 3. Mức đồng ý với AI

Chi tiết: `agreement.md`.

- **Hoa:** giữ nguyên 399/481 tên (83,0%, KTC [79,3; 86,0]); 45 tên đổi nhóm, 32 tên bị bỏ, 5 tên còn chưa chắc.
  - Tên mà Wikidata trỏ tới mục khác (`muc_khac`) hầu hết vẫn đúng: 47/51 tên được giữ.
  - Tên chưa được đối chiếu (`chua_kiem`) có tỷ lệ phải sửa cao nhất (34/142).
- **Xe:** ưu tiên 1 có 4/36 lớp sai (11%); ưu tiên 2 có 2/32 lớp sai (6%, KTC [1,7; 20,1]).
  - Cả hai lỗi ở ưu tiên 2 đều là lệch 1 năm.
  - Suy rộng ra, khoảng 8 lớp trong 128 lớp chưa duyệt có thể có lỗi tương tự.
- **Kiểm toán tên:**
  - Pets: đồng ý 67/67 (100%). Tỷ lệ tên đúng 75,7% của bản kiểm toán AI được giữ nguyên.
  - Birds: đồng ý 95,6% sau khi tính trọng số theo tầng.
    - Trong 40 ảnh nhãn "sai", có 2 ảnh mà **nhãn GT của CUB bị gán nhầm** và dự đoán mới đúng: Laughing Gull nằm trong lớp Long-tailed Jaeger, Grey-hooded Warbler nằm trong lớp Hooded Warbler. Thêm 2 ảnh người duyệt chưa chắc.
    - Tính lại theo đó, tỷ lệ tên đúng hoặc đồng nghĩa của Birds tăng từ 55,2% lên khoảng **57,3%**.

## 4. Chấm lại (test, trung bình 10 seed, KTC 95% bootstrap ghép cặp 1.000 lần)

Bảng đầy đủ: `rescore.md`.

### Flowers

| | v2 (AI) | v3_label | v3 (theo ảnh) |
|---|---:|---:|---:|
| sACC đa tên, CLIP − FiNDR | 1,70 [1,0; 2,5] | 2,37 [1,6; 3,2] | 1,34 [0,5; 2,2] |
| Tỷ lệ tên đúng FiNDR (CLIP 63,6 ở cả ba) | 38,2 | 37,5 | 41,9 |
| Điểm phân cấp, CLIP − FiNDR | −0,60 [−1,9; 0,6] | −0,17 [−1,5; 1,0] | **−1,74 [−3,1; −0,5]** |
| sACC đa tên, FiNDR − E-FineR | 16,0 | 16,0 | 17,0 |

- **Kết luận Pilot B trên Flowers giữ nguyên.** Khi tính đồng nghĩa, khoảng cách CLIP − FiNDR co từ 21,2 xuống còn 1,3–2,4 điểm với cả ba danh sách. Khoảng cách FiNDR − E-FineR thì nở ra.
- Theo điểm phân cấp, v2 và v3_label vẫn cho kết quả "không khác nhau có ý nghĩa". Với v3, FiNDR **hơn** CLIP 1,7 điểm và KTC không chứa 0. Kết luận này phụ thuộc vào việc có chấp nhận các phán quyết theo ảnh hay không.
- **Phát hiện mới: 9 lớp Flowers-102 có ảnh không phải cây mà tên lớp chỉ.** Chín lớp này gồm 591 ảnh, tức 9,6% tập test:

  | Lớp | Ảnh thực tế (theo người duyệt) | FiNDR (Qwen) gọi là |
  |---|---|---|
  | Watercress | Tropaeolum majus (sen cạn) | Nasturtium |
  | Geranium | Pelargonium zonal | Zonal Geranium |
  | Ball Moss | Tillandsia cyanea | Tillandsia Cyanea |
  | Bromelia | Guzmania | Guzmania Lingulata |
  | Mallow | Abutilon | Abutilon Megapotamicum |
  | Prince Of Wales Feathers | Celosia argentea nhóm Plumosa | Celosia Argentea |
  | Orange Dahlia | Tithonia rotundifolia | Mexican Sunflower |
  | Pelargonium | Alyogyne huegelii | Common Mallow, Hibiscus Syriacus |
  | Thorn Apple | phần lớn là Datura inoxia/wrightii | Jimsonweed, White Angel Trumpet |

  CLIP cũng cho thấy điều tương tự: với ảnh lớp Geranium, CLIP chọn tên lớp "Pelargonium" ở 87/94 ảnh. Như vậy Qwen thường gọi đúng **cây trong ảnh**, nhưng sACC đơn tên lại tính đó là sai. Đây là thêm một lý do để không dùng sACC đơn tên trên Flowers.

  Chưa kiểm tra được người duyệt có xem dự đoán của FiNDR khi nhận dạng ảnh hay không. Nếu có, hai nguồn này không độc lập với nhau.
- Lớp Osteospermum: FiNDR mất 41 ảnh, vì người duyệt bỏ tên ghép lỗi "African daisies osteospermum" và chuyển "African daisy" sang nhóm mơ hồ.

### Cars

v3 chỉ làm thay đổi kết quả của lớp GMC Savana: dự đoán "Chevrolet Express" giờ được tính là đồng nghĩa.
- Tỷ lệ tên đúng của mỗi phương pháp tăng 0,4–0,7 điểm.
- Các khoảng cách giữa phương pháp hầu như không đổi: CLIP − FiNDR là 16,83 với v2 và 16,81 với v3.
- sACC đa tên không đổi, vì cặp xe song sinh mới chỉ được thêm vào luật xếp loại, không thêm vào `alt_names`.

**Kết luận Pilot B trên Cars giữ nguyên.**

### Pilot C: trần lợi ích của việc gộp tên

Với v3, trần là Flowers +2,19 và Cars +2,98 điểm cACC (v2: +2,50 và +2,99). Vẫn dưới 3 điểm, nên kết luận "chỉ gộp tên thì không đủ" không đổi. Kết quả trong `merge_headroom_v3.json`.

## 5. Còn lại

1. Chọn danh sách hoa chính để báo cáo. **Đề xuất:** dùng `v3_label` làm bản chính, vì nó giữ đúng nghĩa nhãn của benchmark và chưa dựa vào nhận dạng ảnh. Báo cáo `v3` như phân tích độ nhạy, kèm phát hiện về 9 lớp Flowers-102 ở trên. Nên đổi sang `v3` làm bản chính sau khi nhà thực vật học xác nhận các nhận dạng ảnh.
2. Các điểm cần xác nhận thêm:
   - nhận dạng ảnh của Orange Dahlia và Tree Mallow;
   - 5 tên hoa còn `khong_chac`;
   - "Mexican sunflower" (tên thường gọi của Tithonia rotundifolia) chưa có trong danh sách. Nếu thêm vào v3, FiNDR được tính đúng thêm 47 ảnh (+0,76 điểm tỷ lệ tên đúng).
3. Xe: nếu cần kết quả đã qua người duyệt độc lập, phải nhờ một người (không phải AI) kiểm tra 36 lớp ưu tiên 1 và một mẫu ưu tiên 2. Các lỗi đến nay đều là lệch năm, ảnh hưởng dưới 1 điểm.
4. Hai ảnh CUB gán nhầm nhãn (mục 3) có thể đưa vào phần nói về nhiễu nhãn của bài.

## 6. Chạy lại

Chạy từ thư mục gốc Nexus:

```powershell
.\.venv\Scripts\python.exe scripts\pilot_b_review_agreement.py
.\.venv\Scripts\python.exe scripts\pilot_b_v3_rescore.py          # khoảng 2 phút, dùng dự đoán đã lưu
.\.venv\Scripts\python.exe scripts\pilot_c_merge_headroom_v3.py
.\.venv\Scripts\python.exe -m pytest -q                            # 30 test
```

| File | Nội dung |
|---|---|
| `ho_so_da_duyet/` | Bản sao 3 file CSV đã duyệt; mã đọc từ `outputs/review/reviewed/` |
| `agreement.*` | Mức đồng ý giữa người duyệt và AI |
| `rescore.*` | Chấm lại 4 phương pháp với v2, v3_label và v3 |
| `changed_classes.json` | Các lớp có tỷ lệ tên đúng thay đổi, theo từng phương pháp |
| `v3_changes.json` | Nhật ký từng thay đổi từ v2 sang v3 |
| `merge_headroom_v3.json` | Trần lợi ích của việc gộp tên, tính với v3 |
