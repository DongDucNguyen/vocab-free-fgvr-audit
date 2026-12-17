# Cải tiến local Pilot A: Pets

Ngày 13/11/2026. 0 lời gọi API. Giữ nguyên 111 ảnh discovery và 56 tên Qwen đã công bố; không thêm tên GT vào classifier. Bản tái lập gốc được giữ nguyên.

## Kết quả test đã khóa cấu hình

Đánh giá 3.669 ảnh test chính thức, 10 seed tăng cường. Mean ± sample SD; cả hai chỉ số càng cao càng tốt.

Riêng phương án L/14 được chọn có alpha=1, nên không dùng visual prototype: 10 seed cho cùng một classifier và cùng dự đoán. SD bằng 0 là hệ quả không còn thành phần ngẫu nhiên này, **không phải** bằng chứng không có bất định hay 10 lần xác nhận độc lập.

| Phương án | cACC | sACC | Tăng so với bản gốc: cACC / sACC |
|---|---:|---:|---:|
| Tái lập gốc B/16 | 85.03 | 83.63 | — |
| Cải tiến B/16 | 88.28 ± 0.07 | 84.58 ± 0.03 | +3.25 / +0.96 |
| Tốt nhất trên validation | 89.86 ± 0.00 | 85.64 ± 0.00 | +4.83 / +2.01 |

Đây là kết quả tốt nhất **trong tập cấu hình đã thử trên validation**, không phải bảo đảm tối ưu toàn cục. Phương án overall có thể dùng encoder lớn hơn B/16; không quy toàn bộ lợi ích cho thuật toán. Tuning dùng **740 ảnh validation có nhãn** từ trainval; đây là nguồn giám sát bổ sung cho chọn tham số, nên không phải tái lập nguyên protocol vocabulary-free ban đầu.

## Những yếu điểm và bằng chứng

1. **Tiền xử lý không thống nhất:** mã Pets dùng ImageNet mean/std cho bỏ phiếu/test, còn TTA dùng CLIP mean/std. Thử chuẩn CLIP cho bỏ phiếu và đánh giá; không mặc định rằng đổi này chắc chắn tăng điểm.
2. **Độ dài mixed prototype ảnh hưởng quyết định:** dot product của mã gốc không chuẩn hóa prototype sau trộn. So sánh dot với cosine để đo tác động thực tế.
3. **Tên thô thiếu ngữ cảnh:** so sánh tên thô với trung bình embedding ba câu mô tả ảnh chung; không thêm thông tin nhãn chuẩn.
4. **Lọc top-1 có thể loại tên:** so sánh chỉ giữ tên nhận phiếu với giữ toàn bộ 56 tên, dùng text prototype cho tên không có ảnh gán. Thêm tên có thể gây nhiễu, nên phải đo.
5. **Hệ số 0,7 chưa chắc hợp Pets:** thử 0,3/0,5/0,7/0,9/1,0. Chọn bằng validation; không nhìn test để sửa hệ số.
6. **Encoder B/16 hạn chế thông tin:** thử L/14 cho classifier cuối, báo riêng với phương án B/16. Chi phí trích xuất/inference cao hơn; vẫn chạy local trên RTX 5070 Ti.
7. **Tên sai/thiếu hoặc tên gần nghĩa vẫn là nút thắt:** cải tiến đặc trưng không thể tự tạo một tên đúng chưa có trong từ vựng. VLM mới và kiểm toán đồng nghĩa vẫn là bước sau; không tự sửa tên theo đáp án test.
8. **Bỏ phiếu nhạy độ chính xác số học:** dùng FP32 cho phép nhân similarity và ghép prototype, vẫn giữ encoder FP16. Trên 111 ảnh, có một phiếu đổi từ `British Shorthair` sang `British Shorthair Cat`, làm giảm phân mảnh hai tên gần nhau. Đây là thay đổi thuật toán số học cần khai báo, không coi nó là điều chỉnh alpha đơn thuần. Bằng chứng ở `precision_audit.json`.

Các thí nghiệm thay một yếu tố trên **validation** (không phải test):

| Cấu hình | cACC validation | sACC validation |
|---|---:|---:|
| `B16_legacy_raw_voted_dot_a0.7` | 84.31 | 82.65 |
| `B16_clip_raw_voted_dot_a0.7` | 81.43 | 82.90 |
| `B16_legacy_raw_voted_cos_a0.7` | 84.55 | 82.91 |
| `B16_legacy_ensemble_voted_dot_a0.7` | 82.14 | 83.24 |
| `B16_legacy_raw_all_dot_a0.7` | 84.31 | 82.65 |
| `L14_legacy_raw_voted_dot_a0.7` | 85.64 | 83.81 |

`legacy` là ImageNet normalization của mã Pets; `clip` là CLIP normalization. `raw` dùng tên thô; `ensemble` dùng ba template. `voted` chỉ giữ tên có phiếu; `all` giữ mọi tên. `dot` không chuẩn hóa cuối; `cos` chuẩn hóa mixed prototype. Dòng raw baseline trong grid dùng phép ghép/logit FP32; baseline tham chiếu được chấm riêng từ classifier FP16 đã lưu, nên không nhầm thay đổi độ chính xác số học với tác động của một thành phần.

## Cấu hình được chọn

- **B16**: `{"encoder": "B16", "preprocessing": "legacy", "prompt": "raw", "retention": "all", "normalize_mixed": false, "alpha": 0.9}`.
- **overall**: `{"encoder": "L14", "preprocessing": "legacy", "prompt": "raw", "retention": "voted", "normalize_mixed": true, "alpha": 1.0}`.

Ở B/16 alpha=0,9, giữ tất cả tên và chỉ giữ tên có phiếu cho điểm validation giống nhau; `all` được chọn bởi tie-break ID đã định trước. Vì vậy không kết luận việc giữ thêm tên tự nó tạo ra mức cải thiện. Thay đổi chính có bằng chứng là phép tính FP32 và giảm trọng số visual prototype; L/14 đem lại lợi ích thêm với chi phí encoder lớn hơn.

Đã đăng ký trước 160 cấu hình = 2 encoder × 2 chuẩn hóa × 2 prompt × 2 cách giữ tên × 2 cách chuẩn hóa prototype × 5 alpha. Tiêu chí: cACC validation trung bình cao nhất với sACC không thấp hơn baseline validation quá 0,1 điểm; tie-break sACC rồi ID. Baseline validation: 83.34 cACC / 82.91 sACC.

Hai cấu hình B/16 và overall được ghi vào `frozen_selection.json` **trước khi chấm test**. Không chọn lại theo điểm test. 20 ảnh/lớp được lấy từ trainval sau khi bỏ discovery và file có cùng SHA256 với discovery/test. Ground truth chỉ dùng chia validation, chọn hyperparameter và tính metric; không dùng để tạo tên, pseudo-label hoặc visual prototype.

## Sai số và lớp còn khó

Bootstrap ghép cặp 500 lần trên ảnh test, mỗi lần tính lại Hungarian rồi lấy trung bình 10 seed:

- B16: khoảng percentile 95% cho mức tăng cACC: **[2.43; 3.95] điểm**.
- overall: khoảng percentile 95% cho mức tăng cACC: **[3.75; 5.87] điểm**.

Các khoảng này phụ thuộc split, bộ từ vựng và cấu hình đã chọn; không đo đầy đủ rủi ro chuyển miền hoặc thay VLM. SD giữa seed chỉ phản ánh tăng cường ảnh.

Năm lớp có recall cluster thấp nhất với phương án overall:

| Lớp GT | Recall cluster gốc → mới | sACC gốc → mới | Tên thường dự đoán, seed 1 |
|---|---:|---:|---|
| Ragdoll | 51.3 → 20.0 | 69.6 → 73.8 | Ragdoll Cat, Ragdoll Kitten, Siamese Cat, Persian Cat, Maine Coon |
| American Bulldog | 46.0 → 25.0 | 82.2 → 78.5 | American Staffordshire Terrier, English Bulldog, Boxer Dog, Staffordshire Bull Terrier, Saint Bernard |
| English Cocker Spaniel | 85.1 → 63.0 | 96.5 → 92.4 | English Cocker Spaniel, Cocker Spaniel, English Setter |
| Chihuahua | 72.7 → 72.0 | 85.9 → 85.0 | Chihuahua, Miniature Pinscher, Jack Russell Terrier, Japanese Chin, Pomeranian Dog |
| Birman | 44.4 → 79.0 | 24.3 → 26.0 | Ragdoll Cat, Siamese Cat, Ragdoll Kitten, Persian Cat |

Recall ở đây dùng Hungarian chỉ để đánh giá, không phải tỷ lệ tên đúng theo exact-match và không đưa phép ánh xạ GT vào inference. Tất cả 37 lớp nằm trong `error_analysis_overall.json`.

## Mã và cách dùng

- Tìm cấu hình: `pilot_a/improve.py`, protocol cố định: `configs/improve_pets_v1.json`.
- Chạy các giai đoạn: `python -m pilot_a.improve prepare`, `select`, rồi `test` bằng Python trong `.venv`.
- Test đã có kết quả thì script từ chối ghi đè; thí nghiệm mới cần version mới. Thư mục nguồn `pilot_a/run_local.py` và các kết quả replay không thay đổi.
- Dự đoán một ảnh: `.\.venv\Scripts\python.exe -m pilot_a.predict --classifier outputs/improvement/pets_v1/classifiers/overall/seed_1.pt --image <duong_dan_anh>`.
- Similarity trả ra không phải xác suất đã hiệu chuẩn. Điểm báo cáo là trung bình 10 classifier; ví dụ lệnh trên dùng classifier seed 1.

Artifacts: [kết quả test](../../outputs/improvement/pets_v1/test_results.json), [cấu hình đã khóa](../../outputs/improvement/pets_v1/frozen_selection.json), [phân tích lỗi](../../outputs/improvement/pets_v1/analysis.json).

Birds sạch vẫn chờ tên VLM như kế hoạch trước. Chưa chuyển điểm cải thiện Pets thành tuyên bố cải thiện Birds. Muốn áp dụng cấu hình sang Birds cần đánh giá riêng; không tối ưu trên test Birds hoặc dùng lại discovery bị trùng test.
