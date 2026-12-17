# Dàn ý bài ICCV 2027, hướng A: kiểm toán và đo đúng

Bản nháp 16/12/2026, cập nhật theo câu chuyện v6 ngày 17/12/2026. Các con số lấy từ TONG_HOP_CONG_VIEC.md (tuần 1–5, mục 1.15), week6/README.md và outputs/study/tables.md. Bản thảo đầy đủ: `paper/main_final.tex`.

**Tên tạm:** *Beyond the Leaderboard: Auditing Vocabulary-Free Fine-Grained Recognition* (tên khác: *What Does Vocabulary-Free Recognition Really Measure?*)

**Thông điệp một câu:** Kết quả của FiNDR tái lập được trong đúng thiết lập của bài. Nhưng ba điều làm thay đổi cách đọc bảng xếp hạng: một bước tự sinh metadata dễ vỡ, một thước đo tên chỉ chấp nhận một tên, và một tập khám phá cân bằng không thực tế. Metadata, gộp tên và tinh chỉnh prototype có neo yếu đều không tổng quát; suy luận chuyển dịch (transductive) có ràng buộc văn bản (TransCLIP) trên tên của FiNDR thì đạt xác nhận trên 2 bộ mới (+4,58) và, khi bỏ bước gộp bằng LLM, dương trên cả 49 ô.

## 1. Mở đầu
- Vocabulary-free FGVR đang được báo cáo bằng cACC/sACC trên 5 bộ cân bằng 3 ảnh/lớp.
- Câu hỏi: khẳng định "vượt CLIP có tên đúng" có đứng vững khi (i) chạy lại VLM, (ii) đo tên đúng nghĩa, (iii) đưa vào thiết lập thực tế không?
- Đóng góp:
  1. Kiểm toán tái lập trên 5 bộ, kèm biến thiên VLM.
  2. Phát hiện về độ nhạy metadata và lỗi dữ liệu.
  3. sACC đa tên kèm danh sách đồng nghĩa đã duyệt.
  4. Benchmark đuôi dài / thiếu lớp, cùng miền lạ cây thuốc Việt Nam.
  5. Nghiên cứu có đăng ký trước về 6 cách sửa: 4 âm tính / phụ thuộc miền, giải thích bằng cận trôi và 49 ô; v6 (TransCLIP) được xác nhận.

## 2. Liên quan
FineR, E-FineR, FiNDR (cùng nhóm tác giả); CLIP zero-shot; các nghiên cứu về khả năng tái lập và về thước đo tên.

## 3. Tái lập có kiểm toán (Pilot A + week6)

**Bảng 1. FiNDR cACC, chạy lại so với Table 1** (10 seed; FiNDR v1 theo mã gốc)

| Bộ | Table 1 | Tên công bố | Tên Qwen mới | Kết luận |
|---|---:|---:|---:|---|
| Birds | 58,8 | 57,70\* | 58,08 / 57,78 / 58,18 (3 lượt, 58,01 ± 0,21) | đạt |
| Pets | 86,5 | 85,03 | 79,34 / 81,64 / 80,22 (metadata tự sinh, 80,40 ± 1,16); 86,93 (metadata upstream) | đạt chỉ khi metadata đúng |
| Dogs | 58,1 | 56,18 | **58,07** | đạt với tên mới |
| Cars | 56,1 | **56,66** | — | đạt |
| Flowers | 79,8 | **80,51** | — | đạt |

\*Birds công bố: 600 ảnh discovery thuộc tập test CUB, nên chỉ chấm trên phần test còn lại.

- Các dòng CLIP với tên đúng khớp Table 1: Pets 81,66; Dogs 56,88; Cars 63,23.
- **Phát hiện cho mục này:**
  1. Ảnh discovery Birds công bố rò rỉ từ tập test.
  2. Bước tự sinh metadata của Pets ra `animal / species` ở **3/3 lượt chạy lại**, và 6/10 lần trong Pilot C. Hệ quả là mất 7,6 cACC. Lỗi này hệ thống, không phải ngẫu nhiên.
  3. `car196.py` trừ 1 vào nhãn hai lần, làm sACC của Cars bị tính sai trong cả 3 repo. Bài chỉ nêu sự việc; không gửi báo lỗi.
- Biến thiên VLM giữa 3 lượt: Birds SD 0,21 cACC; Pets SD 1,16. Cả hai đều nhỏ hơn nhiều so với hiệu ứng metadata (7,6).
- Kiểm toán tên: Pets đúng 67,6%; Birds đúng 51,5% cộng 4,3% đồng nghĩa. Có người duyệt mẫu cho tên công bố: Pets đồng ý 100%, Birds 95,6%.

## 4. Đo tên đúng nghĩa (Pilot B)
- **sACC chỉ chấp nhận một tên.** Trên Flowers, sau khi chấp nhận đồng nghĩa (danh sách chính `v3_label`), khoảng cách CLIP − FiNDR co từ 21,2 xuống **2,37 [1,6; 3,2]**. Danh sách `v3` (theo ảnh) dùng làm phân tích độ nhạy: 1,34.
- Cars không co lại. sACC nén khác biệt, nên cần thêm điểm phân cấp hãng / dòng / đời.
- Kết luận ổn định với 4 mô hình nhúng.
- Phát hiện: 9 lớp Flowers-102 có ảnh không khớp tên lớp.
- Hạn chế: danh sách xe do AI duyệt theo ủy quyền, nên không gọi là expert-verified.

## 5. Thiết lập thực tế (Pilot C)
- Tập khám phá đuôi dài và thiếu 20% lớp, trên Pets, Birds, Flowers, Pl@ntNet, cây thuốc Việt Nam, Cars và Dogs.
  - FiNDR mất từ 1 đến khoảng 10 cACC so với 3 ảnh/lớp.
  - Nguyên nhân chính là phân mảnh tên.
- Miền lạ: cây thuốc Việt Nam, có đối chứng Pl@ntNet. CLIP có tên Latin đúng chỉ đạt 21,8% top-1.
- **Nghiên cứu âm tính có kiểm soát.** Mỗi phương pháp có protocol cố định trước và được xác nhận trên ô mới:

| Phương pháp | Ô xác nhận | Chênh cACC |
|---|---|---:|
| v1 chọn metadata | Pets, Birds | âm |
| v2 gộp tên | 6 ô | +0,82 |
| v3 + chuẩn hoá hàng | 6 ô | +1,84 |
| v4 + tinh chỉnh transductive | Flowers, PlantNet-2 | **+4,18** |
| v4, giữ nguyên | **Cars, Dogs** | **−0,01** |
| v5: v4 với neo 0,7 | Aircraft, Food-101 | +3,25 (thấp nhất +0,64) |
| **v6: v3 + TransCLIP** | **Viet Medi 2, DTD** | **+4,58 (thấp nhất +3,65)** |

- Trần phân tích, dùng nhãn: gộp hoàn hảo +2,86; VLM hoàn hảo +4,15.
- v1–v4: phụ thuộc miền. Tinh chỉnh neo 0,5 giúp thực vật và xe, nhưng hại chó (đã được CLIP tách tốt). Gộp bằng LLM hại các miền có nhiều tên gần nhau (đời xe, loài cùng chi).
- **Chấm lại toàn bộ 49 ô × 8 phương pháp × 2 backbone** (Bảng 3, Hình 4):
  - v6 +2,71 (1 ô âm); **v6 không gộp +3,78, 0 ô âm (B/16), +3,74, 0 ô âm (L/14)**; guard > 8 tên +4,29 (hậu kiểm); k-means −13,5 (41 ô âm).
  - Ô hỏng duy nhất do LLM gộp 46 giống Pets thành "cat"/"dog" → **bước gộp là khâu yếu**; khuyến nghị v6 không gộp làm mặc định (hậu kiểm).
  - Gain ổn định qua 3 lượt LMM (Aircraft +0,8–2,0; Food +5,8–8,6; Dogs +1,5–2,4) và trong thiết lập 3 ảnh/lớp của FiNDR (Cars +4,7, Flowers +8,5).
- **Vì sao phải neo vào văn bản:** cận trôi ∠(c, c⁰) ≤ arcsin((1−a)/a): 25,4° với a = 0,7, 90° với a = 0,5. k-means kém FiNDR ở 41/49 ô; gain v4 bám chất lượng cụm ảnh (r = 0,76). TransCLIP neo mềm bằng số hạng KL về dự đoán văn bản.

## 6. Cải tiến classifier có giám sát (phụ lục, không vocabulary-free)

| Bộ | Mốc | Tốt nhất B/16 | Tốt nhất tổng thể (L/14) |
|---|---:|---:|---:|
| Pets | 85,03 | 88,28 | 89,86 |
| Birds (sạch) | 58,08 | 58,75 | 64,37 |
| Dogs | 58,12 | 66,88 | 73,85 |
| Cars | 56,59 | 58,30 | 66,42 |
| Flowers | 80,52 | 86,03 | 90,38 |

Gần như toàn bộ phần tăng đến từ việc đổi encoder.

## 7. Thảo luận và hạn chế
- Provider Parasail fp8 là provider duy nhất.
- Không có chuyên gia: tên thực vật được kiểm tra bằng LLM + GBIF (khớp tự động gần như chính xác, lệch ≤ 0,5 điểm); nhận dạng ảnh Flowers (Orange Dahlia = Tithonia rotundifolia, Tree Mallow = Malva trimestris) và danh sách xe do LLM duyệt. Ghi rõ trong bài là không có chuyên gia xác nhận.
- Ô dev và ô xác nhận được tách bạch; ghi rõ ô nào đã bị nhìn thấy.
- Chi phí toàn bộ API: khoảng 5 USD (hơn 8.200 lượt).
- v4–v6 là transductive (cần cả tập test một lượt). Guard và việc bỏ bước gộp là hậu kiểm, chưa xác nhận trên dữ liệu mới. Gain trên Aircraft nhỏ.

## 8. Việc cần làm để hoàn thiện bản thảo
1. (Tuỳ chọn) Nếu sau này có chuyên gia: xác nhận 2 nhận dạng ảnh Flowers (hiện do AI kiểm tra, xem week6/kiem_tra_ai/).
2. ~~Vẽ hình~~: đã có 5 hình (`fig_repeats`, `fig_metric_gap`, `fig_settings`, `fig_v6_cells_paper`, và `fig_v4_cells` / `fig_v5_cells` dự phòng).
3. ~~Viết bản thảo theo khuôn ICCV~~: xong, 7 trang gồm tài liệu tham khảo (17/12, đã viết lại theo v6).
4. Xác nhận guard của bước gộp (hoặc v6 không gộp) trên một bộ dữ liệu mới, với protocol mới và API key mới.
5. Thêm một họ LMM thứ hai nếu có provider.
