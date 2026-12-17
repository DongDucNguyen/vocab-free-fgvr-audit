# Pilot A: kết quả local và bàn giao VLM

Ngày 10/11/2026: chuẩn bị local và replay đầu ra tác giả, 0 lời gọi API.
**Cập nhật 06/12/2026:** đã chạy Pilot A với tên VLM sinh mới. Kết quả ở mục ngay dưới đây; các mục sau giữ nguyên nội dung ngày 10/11.

## Pilot A với tên VLM mới (06/12/2026)

Model `qwen/qwen2.5-vl-72b-instruct` qua OpenRouter. Lúc chạy, model chỉ còn một provider là **Parasail, bản lượng tử fp8**. Bản này có thể khác cấu hình tác giả đã dùng. Mã gửi: `scripts/send_vlm_openrouter.py`. Prompt và cách parse giống phần bàn giao bên dưới. Chấm điểm chạy local với mạng bị chặn, 10 lượt tăng cường ảnh.

| Lượt | Metadata (loại / đơn vị / chuyên gia) | cACC | sACC | Table 1 | cACC − Table 1 | Tiêu chí ±1,5 |
|---|---|---:|---:|---:|---:|---|
| Pets `fresh` (chính) | animal / species / zoologist | 79,34 ± 0,27 | 81,58 ± 0,07 | 86,5 / 83,7 | −7,16 | **không đạt** |
| Pets `fresh_meta_upstream` (biến thể) | pet / breed / zoologist | 86,93 ± 0,17 | 87,63 ± 0,07 | 86,5 / 83,7 | +0,43 | đạt |
| Birds `fresh` (chính, discovery sạch) | bird / species / ornithologist | 58,08 ± 0,12 | 76,09 ± 0,06 | 58,8 / 76,9 | −0,72 | **đạt** |

Để đối chiếu, cùng mã chấm cho các kết quả sau:
- Pets, replay tên tác giả công bố: 85,03 / 83,63.
- CLIP dùng tên đúng: Pets 81,66 / 87,80; Birds (test đầy đủ 5.794 ảnh) 57,32 / 80,63.
- Số tên ứng viên / số tên được giữ: Pets `fresh` 50/40, biến thể 48/40, Birds 244/194.
- SD là độ lệch giữa 10 seed tăng cường ảnh. Cả 10 lượt dùng **một** bộ tên, nên SD không đo độ ngẫu nhiên của VLM.

**Cách đọc:**
1. **Birds tái lập được** trên tập Birds sạch: 600 ảnh discovery lấy từ train, test đầy đủ không trùng discovery. Đây là lần đầu có kết quả Birds so được với Table 1, vì đầu ra tác giả công bố dùng ảnh test làm discovery.
2. **Pets theo đúng quy trình mã gốc (`META_INFO_AUTO = True`) không đạt**, lệch 7,16 điểm. Bước tự tạo metadata trả về `animal / species`, nên prompt hỏi "exact animal species":
   - 13/111 ảnh nhận tên chung chung như "Domestic Cat" hay "Canis lupus familiaris";
   - 5 giống không có tên nào (Birman, Bombay, Havanese, Russian Blue, Staffordshire Bull Terrier).
3. **Biến thể `fresh_meta_upstream`** dùng metadata thủ công có sẵn trong `upstream/FiNDR/data/generate_classnames.py`, khối pets, nhánh `META_INFO_AUTO = False`. Câu trả lời tác giả công bố cũng bắt đầu bằng "The pet in the provided image", cho thấy họ dùng loại "pet". Với metadata này, Pets đạt (+0,43).
   - Biến thể được khai báo **sau khi** đã thấy kết quả `fresh`, nên chỉ là phân tích bổ sung, không thay kết quả chính.
   - Nguồn và lý do ghi trong `outputs/vlm_runs/pets/meta_upstream/meta_source.json`.
   - sACC của biến thể (87,63) cao hơn Table 1 3,9 điểm. Chưa kiểm tra nguyên nhân.
4. **Kết luận cho bài:** kết quả của FiNDR phụ thuộc mạnh vào bước tự tạo metadata. Chỉ đổi `species` thành `breed` đã làm cACC đổi 7,6 điểm. Mã gốc không cố định metadata này, và bài không báo nó. Đây là nguồn bất ổn định khi tái lập, cần nêu cùng phát hiện về discovery Birds.

### Kiểm toán tên mới

Cùng 5 loại và cùng cách làm như kiểm toán tên công bố: Claude gán nhãn chỉ dựa vào tên, không xem ảnh. **Trước khi công bố, cần người kiểm tra một mẫu.** Script: `scripts/audit_fresh_names.py`. Mọi cặp GT–tên không khớp đều được gán nhãn riêng, không có nhãn mặc định.

| Lượt | Đúng | Đồng nghĩa | Rộng hơn | Sai | Chưa rõ | Cosine SBERT TB |
|---|---:|---:|---:|---:|---:|---:|
| Pets `fresh` | 67,6% | 0,0% | 11,7% | 19,8% | 0,9% | 0,786 |
| Pets `fresh_meta_upstream` | 79,3% | 0,0% | 0,9% | 19,8% | 0,0% | 0,870 |
| Pets, tên công bố (v1) | 75,7% | 0,0% | 3,6% | 18,9% | 1,8% | 0,826 |
| Birds `fresh` (discovery sạch) | 51,5% | 4,3% | 1,2% | 41,7% | 1,3% | 0,808 |
| Birds, tên công bố (v1, discovery là ảnh test) | 51,2% | 4,0% | 0,8% | 42,7% | 1,3% | 0,800 |

- Tỷ lệ tên đúng của Birds gần như giống lần tác giả công bố. Khoảng 42% ảnh chim vẫn nhận tên loài khác. sACC không thấy được điều này: tên sai vẫn có cosine trung bình 0,59 với GT.
- Có 1 ảnh Birds nhận tên không có thật ("Yellow-rumped Shama").

### Chi phí và lời gọi

- **Số request có tính tiền:** 824. Gồm 2 meta, 111 Pets, 111 Pets biến thể, 600 Birds. Biến thể không gọi meta.
- **Tổng chi phí: 0,19 USD.** Đề cương ước 17 USD vì giả định 2.000 token vào và 800 token ra mỗi lượt. Thực tế khoảng 300 token vào và 12 token ra.
- Provider trả nhiều lỗi HTTP 429. Các lỗi đó được retry và không tính tiền.
- Tổng hợp máy đọc được: [pilot_a_fresh_report.json](../../outputs/results/pilot_a_fresh_report.json). Response gốc lưu ở `outputs/vlm_runs/`.

### Ghi chú về `summary.json`

`run_local.py` ghi `data_provenance.source` và `limitations[0]` là "Published VLM outputs reused" cho mọi lượt. Với các lượt `fresh`, hai chuỗi này **sai**; trường `vlm_source: imported_outputs` thì đúng. Không sửa `run_local.py`, để mã hash của các replay cũ vẫn khớp. `pilot_a_fresh_report.json` ghi lại nguồn đúng.

## Kết quả đã đo (10/11/2026)

| Thí nghiệm | Ảnh discovery / test | Lượt | cACC (mean ± sample SD) | sACC (mean ± sample SD) |
|---|---:|---:|---:|---:|
| Pets, tên Qwen công bố | 111 / 3.669 | 10 | 85.03 ± 0.27 | 83.63 ± 0.09 |
| Birds, chẩn đoán trên test đã loại discovery | 600 / 5.194 | 10 | 57.70 ± 0.20 | 76.57 ± 0.09 |

Các giá trị theo thang 100; SD là độ lệch chuẩn giữa 10 seed tăng cường ảnh, không phải khoảng tin cậy và không đo biến thiên VLM.

Pets lệch **1.4714 điểm** so với mốc Table 1 là 86,5: nằm trong tiêu chí ±1,5 nhưng sát biên. Kết luận chỉ áp dụng cho mốc làm tròn của Table 1 và replay này. Không dùng nó để khẳng định mọi cấu hình hoặc VLM mới sẽ đạt cùng kết quả.

Baseline CLIP tên GT trên Pets: cACC **81.66**, sACC **87.80**, sát các mốc 81,7/87,8. Tên ứng viên/được giữ: 56/43 cho Pets và 259/201 cho Birds.

Nguồn mốc đối chiếu: [bài FiNDR, Table 1](https://arxiv.org/pdf/2512.18897v1). Số thực nghiệm local: [Pets JSON](../../outputs/results/pets/published/summary.json), [Birds JSON](../../outputs/results/birds/published_holdout/summary.json).

## Phát hiện về Birds

Toàn bộ 600 ảnh trong JSON công bố thuộc test CUB chính thức, xác nhận bằng annotation gốc đã kiểm tra MD5. Đây là phát hiện đối với **artifact công bố**, không đủ bằng chứng để quy kết cấu hình thí nghiệm gốc.

Đã loại 600 ảnh đó khỏi test khi chạy chẩn đoán. Vì test còn 5.194 ảnh, kết quả Birds bên trên **không được dùng để xác nhận Table 1 hay tiêu chí ±1,5**.

Đã tạo tập Birds sạch: 600 ảnh từ train, đúng 3 ảnh/lớp, seed 1; test đầy đủ 5.794 ảnh, không trùng discovery. Đã trích xuất xong L/14 cho discovery, B/16 cho test, và B/16 cho 11 view/ảnh ở cả 10 seed. Các vector này sẵn sàng cho tên VLM mới.

## Kiểm chứng triển khai

- Hàm classifier gốc được chạy qua AST, giữ nguyên thân hàm, với adapter đường dẫn, model local, manifest và thứ tự set cố định. Với Pets seed 1: sai khác classifier tối đa **0**, dự đoán trùng **100% của 3.669 ảnh**.
- Đã kiểm tra **36 file đặc trưng**: đúng shape, toàn bộ giá trị hữu hạn, lưu SHA256; hash code và manifest khớp run đã thực hiện.
- Bộ kiểm thử kiểm tra Hungarian, cosine sACC, fusion không normalize cuối, preprocessing Pets, ánh xạ tên file, lọc output lỗi, parser không thực thi mã, chặn mạng, và chặn discovery/test overlap.
- Đầu ra replay gồm dự đoán mỗi ảnh, chỉ số mỗi seed, vocabulary, classifier và provenance. Trọng số model/dữ liệu đều nằm local; mã upstream không sửa.

## Kiểm toán tên

| Đầu ra công bố | Tên khớp GT sau chuẩn hóa chữ/dấu | Cần kiểm tra ngữ nghĩa riêng |
|---|---:|---:|
| Pets (111 ảnh) | 56 | 55 |
| Birds (600 ảnh) | 284 | 316 |

Tên không khớp có thể là đồng nghĩa, tên rộng hơn, hoặc sai. Chưa gán chúng thành “sai” và chưa báo tỷ lệ đồng nghĩa chưa được kiểm chứng. CSV review ở `outputs/audit/*_published_name_review.csv`. Đây là kiểm toán chuỗi tên theo ảnh, tách biệt khỏi sACC.

## Phần để lại cho VLM

Hai meta jobs đã xuất; main jobs sẽ được dựng từ **meta response thật**. Dự kiến 2 meta + 711 main = **713 request**, chưa tính retry. Không có service API. Model dự kiến `qwen/qwen2.5-vl-72b-instruct`; chưa xác nhận provider/giá/khả dụng tại thời điểm chạy sau.

Để phần service chạy local, main prompt thêm yêu cầu JSON `class_name`. Đây là biến thể được khai báo; không giả định tương đương hoàn toàn với prompt + service Qwen của tác giả. API sender chưa chạy; gói local chỉ chuẩn bị/import jobs. Sau khi có phản hồi, chạy parser và classifier local bằng các lệnh trong [README](../setup_and_commands_vi.md).

Tài liệu phương pháp và quyết định tái lập: [PILOT_A_ANALYSIS.md](analysis_vi.md). Trạng thái máy đọc được: [readiness.json](../../outputs/audit/readiness.json).
