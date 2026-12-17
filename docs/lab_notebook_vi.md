# Lab notebook (Vietnamese)

Dated logs of every experiment, merged in chronological order. Links point to the files of this repository; folders that only existed in the working copy are plain text.


---

<!-- source: week2/README.md -->
## Tuần 2: kết quả Pilot A

Ngày 21/11/2026. Tuần này không gọi API suy luận nào và không dùng `experiments/local_vlm`. Thư mục này là **bản sao** kết quả. Bản gốc vẫn nằm trong `outputs/` và có thể sinh lại bằng các lệnh ở cuối file.

| Việc | Trạng thái |
|---|---|
| 1. Chạy Pilot A với tên VLM mới, so với Table 1 (±1,5 cACC) | **Chưa chạy, dời sang tuần sau.** Script gửi API đã viết xong và đã chạy thử ở chế độ dry-run, nhưng còn thiếu API key và kinh phí |
| 2. Kiểm toán tên (đúng / đồng nghĩa / sai / chưa rõ) | Xong cho tên công bố (Pets 111, Birds 600). Cần người kiểm tra lại một phần |
| 3. Đánh giá cấu hình cải tiến trên Birds bằng validation lấy từ train | Xong. Đã khóa cấu hình trước khi chấm test |
| 4. Bắt đầu Pilot B: danh sách đồng nghĩa cho Flowers và Cars | Xong bước 1: có danh sách v1 và đã áp lên tên công bố. Chi tiết trong [4_pilot_b_dong_nghia/](2_name_metrics/synonym_lists_vi.md) |

### 1. Phần nối VLM qua API (chưa chạy)

- `ma_nguon/send_vlm_openrouter.py`: mặc định chỉ dry-run. Muốn gửi thật phải có cả `--send` và biến môi trường `OPENROUTER_API_KEY`; key không được ghi ra file. Response được lưu sau từng request nên chạy lại sẽ tiếp tục từ chỗ dừng.
- Tổng cộng 2 request meta và 711 request main. Đã dry-run cả hai bước meta; bước main cần có meta response thật trước.
- Tham số request giống mã gốc: Qwen2.5-VL-72B, không đặt temperature, vai chuyên gia gửi dạng message `developer`, ảnh JPEG với `detail: high`. Có hai điểm khác đã ghi rõ: `image_url` dùng dạng object chuẩn, và prompt main yêu cầu trả JSON.

### 2. Kiểm toán tên Qwen công bố

Đơn vị đếm là ảnh discovery: so tên VLM sinh cho ảnh đó với nhãn đúng của ảnh. Nhãn kiểm toán do Claude (AI) gán **chỉ dựa trên tên, không xem ảnh**, nên cần người kiểm tra lại trước khi công bố.

| Loại | Pets (111) | Birds (600) |
|---|---:|---:|
| Đúng (khác cách viết, thêm "Cat"/"Dog", tên chính thức đầy đủ) | 84 (75,7%) | 307 (51,2%) |
| Đồng nghĩa (tên khác của cùng loài/giống) | 0 | 24 (4,0%) |
| Rộng hơn ("Domestic Cat", "Cormorant"…) | 4 (3,6%) | 5 (0,8%) |
| Sai (loài/giống khác, hoặc tên không có thật) | 21 (18,9%) | 256 (42,7%) |
| Chưa rõ (GT ở mức chi, hoặc phân loại cũ/mới khác nhau) | 2 (1,8%) | 8 (1,3%) |

- So với khớp chuỗi tự động, tỷ lệ đúng tăng từ 50,5% lên 75,7% với Pets, và từ 47,3% lên 51,2% với Birds. Nếu tính cả đồng nghĩa thì Birds lên 55,2%. Phần lớn chênh lệch giữa hai cách đo đến từ khác biệt về cách viết tên, không phải từ đồng nghĩa.
- **Liên quan đến Pilot B:** cosine SBERT trung bình (thước đo sACC dùng) cho tên **sai** là 0,53 (Pets) và 0,59 (Birds), trong khi tên **đồng nghĩa** ở Birds chỉ được 0,75. Tức là sACC vẫn cho tên sai hơn một nửa điểm, còn tên đồng nghĩa thì không được đủ điểm. Đây là bằng chứng định lượng đầu tiên cho thấy sACC cần được hiệu chỉnh.
- Có 6 ảnh Birds nhận tên có vẻ không phải loài có thật, ví dụ "Gemin Dust-eater White-eye" và "Village Weaver Starling".
- Các file: `2_kiem_toan_ten/`. CSV có thêm các cột `human_category`, `evidence` (lý do), `sbert_cosine` và `reviewer`.

### 3. Cải tiến classifier trên Birds

Thiết lập: dùng 259 tên Qwen công bố, 600 ảnh discovery công bố, và 5.194 ảnh test sau khi đã loại ảnh discovery (giống bản chẩn đoán `published_holdout`). Validation gồm **2.000 ảnh lấy từ train** (10 ảnh/lớp, seed 20261121), không trùng discovery sạch hay test (kiểm tra cả SHA256). Đăng ký trước 80 cấu hình (2 encoder × 2 prompt × 2 cách giữ tên × 2 cách chuẩn hóa × 5 giá trị alpha) và dùng cùng tiêu chí chọn như Pets. Bốn cấu hình được khóa trước khi chấm test. **Không so được với Table 1**, vì discovery công bố thuộc test chính thức.

| Phương án (10 seed) | Cấu hình | cACC | sACC | Thay đổi cACC / sACC | KTC 95% của thay đổi cACC |
|---|---|---:|---:|---:|---:|
| Tái lập gốc B/16 | alpha 0,7, dot | 57,70 | 76,57 | — | — |
| Chọn trên Birds, B/16 | `B16_clip_raw_all_cos_a0.5` | 57,42 | 76,11 | −0,28 / −0,46 | [−0,99; 0,59] |
| Chọn trên Birds, tốt nhất | `L14_clip_ensemble_all_cos_a0.7` | **63,46** | **78,88** | **+5,76 / +2,31** | [4,54; 6,94] |
| Cấu hình Pets B/16 áp nguyên | `B16_clip_raw_all_dot_a0.9` | 56,93 | 76,33 | −0,77 / −0,24 | [−1,48; 0,01] |
| Cấu hình Pets L/14 áp nguyên | `L14_clip_raw_voted_cos_a1.0` | 61,86 | 79,20 | +4,16 / +2,63 | [2,86; 5,19] |

Kết luận:

- **Các thay đổi trên B/16 không chuyển được sang Birds.** Mức tăng +3,25 cACC của B/16 trên Pets không lặp lại: trên Birds, khoảng tin cậy chứa 0 hoặc nghiêng về giảm. Vì vậy không nên báo các thay đổi này như một cải tiến tổng quát.
- **Lợi ích trên Birds chủ yếu đến từ encoder L/14** (validation: L/14 đạt 63,99 so với B/16 58,44 ở cùng alpha 0,7 và dot). Ensemble prompt giúp thêm khi dùng L/14. Cái giá là encoder lớn hơn.
- Phương án tốt nhất làm 117/200 lớp tốt lên và 69 lớp tệ đi. Các lớp sẻ (Brewer, Clay-colored, Lincoln), Fish Crow và Eared Grebe có recall bằng 0. Riêng Eared Grebe: từ vựng có "Black Necked Grebe" là tên đồng nghĩa, nhưng ảnh test vẫn bị gom vào Western/Horned Grebe. Điều này cho thấy nút thắt nằm ở từ vựng, đúng với kết quả kiểm toán tên.
- Phần tuning dùng nhãn validation nên không còn đúng protocol vocabulary-free. Cần báo cáo tách riêng khỏi phần tái lập.

Các file: `3_birds_cai_tien/`, gồm test_results, frozen_selection, leaderboard 80 cấu hình, phân tích lỗi theo lớp và dự đoán của 10 seed.

### 4. Pilot B: danh sách đồng nghĩa Flowers và Cars

Đã soạn danh sách đồng nghĩa cho 102 lớp hoa và 196 lớp xe, rồi áp lên tên Qwen tác giả công bố trên ảnh discovery.

- **Flowers:** 28,4% ảnh nhận tên đồng nghĩa, chủ yếu là tên khoa học. sACC hiện tại chỉ cho các tên này 0,51 cosine, gần bằng tên sai (0,39). Khi so với danh sách đồng nghĩa, chúng được 0,98, và điểm trung bình tăng từ 0,577 lên 0,816. Kết quả này ủng hộ giải thích của tác giả.
- **Cars:** tên đồng nghĩa vốn đã được 0,92 nên dùng nhiều tên chỉ thêm khoảng 0,01. Trong khi đó tên sai dòng xe vẫn được 0,72. Vấn đề trên Cars là sACC gần như không phân biệt được đúng với sai, không phải do thiếu đồng nghĩa.
- Các số này là trên ảnh discovery, không phải sACC test.
- **22/11, đã đối chiếu Wikidata/Wikipedia và lập danh sách v2** ([chi tiết](2_name_metrics/wikipedia_crosscheck_vi.md)):
  - Flowers: gắn được 100/102 lớp; sửa 36 tên (24 sai hoặc mơ hồ, 12 thực ra là tên chi); thêm 39 tên; xác định được Bolero Deep Blue là lisianthus.
  - Cars: khoảng năm khớp Wikipedia ở 161/196 lớp; sửa 4 lớp; 24/24 cặp rebadge được xác nhận.
  - Kết luận không đổi. Danh sách vẫn cần chuyên gia duyệt.
- **22/11, đã tải Flowers 102 (nguồn Oxford, MD5 khớp) và Cars 196 (link của tác giả FiNDR).** Discovery công bố của cả hai tập không trùng test. Cars không có ảnh train. Chi tiết trong [4_pilot_b_dong_nghia/README.md](2_name_metrics/synonym_lists_vi.md).
- **22/11, chấm lại sACC đa tên trên test** ([chi tiết](../outputs/pilot_b/replay/README.md)):
  - cACC của FiNDR khớp Table 1: Flowers 80,51, Cars 56,66.
  - Flowers: khoảng cách sACC giữa CLIP và FiNDR giảm từ 21,2 xuống 1,7 khi chấp nhận đồng nghĩa. Cars: chỉ giảm từ 6,7 xuống 5,7.
  - **sACC Cars trong Table 1 bị tính sai** vì `data/car196.py` của upstream trừ 1 vào nhãn hai lần. Tính lại với nhãn lệch thì ra đúng 64,3 và 66,3 như bảng gốc.

### Mã mới (bản sao trong `ma_nguon/`)

| File | Vai trò |
|---|---|
| `pilot_a/improve_birds.py`, `configs/improve_birds_v1.json` | Ba bước prepare / select / test cho Birds; không sửa `improve.py` hay pets_v1 |
| `scripts/report_improvement_birds.py` | Bootstrap 500 lần và phân tích theo lớp |
| `scripts/audit_published_names.py` | Gán nhãn kiểm toán tên, tính cosine SBERT |
| `scripts/send_vlm_openrouter.py` | Gửi job VLM qua API (chưa chạy) |

Chạy lại (từ thư mục gốc Nexus):

```powershell
.\.venv\Scripts\python.exe scripts\audit_published_names.py
.\.venv\Scripts\python.exe -m pilot_a.improve_birds prepare   # select, test: script từ chối ghi đè kết quả test đã có
.\.venv\Scripts\python.exe scripts\report_improvement_birds.py
```

Mã Pilot B nằm trong `4_pilot_b_dong_nghia/ma_nguon/`, chạy lại bằng `.\.venv\Scripts\python.exe scripts\pilot_b_synonyms.py`.

Đạt 19 test: 14 test cũ và 5 test mới cho Pilot B.

### Tuần sau

1. Xin API key và kinh phí, chạy meta, build-main rồi main cho Birds sạch và Pets. Sau đó import và chạy `run_local` với tag `fresh`, rồi so với Table 1.
2. Kiểm toán tên mới bằng cùng script; nhờ người kiểm tra lại một mẫu nhãn AI đã gán.
3. Khi đã có tên Birds sạch, chạy lại phần 3 trên discovery sạch, dùng một version thí nghiệm mới.
4. Pilot B: đã chấm lại FiNDR và CLIP. Còn lại: tìm đầu ra của FineR và E-FineR để chấm theo cùng cách, và kiểm tra xem Cars sACC của E-FineR có bị cùng lỗi lệch nhãn không; nhờ chuyên gia duyệt danh sách đồng nghĩa.


---

<!-- source: week3/README.md -->
## Tuần 3: Pilot B (chấm lại FineR, E-FineR, FiNDR, CLIP) và Pilot C mô phỏng offline

Ngày 24–25/11/2026. Tuần này chỉ làm các việc **không cần API**. Không gọi LLM/VLM nào; mã chấm điểm chạy với mạng bị chặn. Mạng chỉ dùng để clone hai repo công khai FineR và E-FineR, và để tải gói pypdf dùng đọc Table 1 trong PDF. Các phần bổ sung ngày 25/11 (mục 3–6) không dùng mạng: các mô hình nhúng đều đã có sẵn trong cache trên máy. Thư mục này là bản sao; bản gốc nằm trong `outputs/`. Quá trình thực hiện từng bước ghi trong [NHAT_KY.md](lab_notebook_vi.md).

| Việc | Trạng thái |
|---|---|
| 1. Chạy lại FineR và E-FineR trên Flowers và Cars bằng tên tác giả công bố | Xong. cACC khớp Table 1 ở 7/8 ô (ô còn lại lệch 1,74) |
| 2. Chấm sACC gốc, sACC đa tên và tỷ lệ tên đúng cho cả 4 phương pháp, có KTC bootstrap | Xong |
| 3. Thước đo có cấu trúc cho Cars (hãng / dòng / đời / đúng hẳn) | Xong |
| 4. Kiểm tra xem lỗi nhãn Cars có ảnh hưởng tới FineR và E-FineR không | **Có**, cả ba repo đều có lỗi này |
| 5. Hồ sơ để chuyên gia duyệt danh sách đồng nghĩa và nhãn kiểm toán | Đã duyệt xong (29/11); danh sách v3 và kết quả chấm lại ở [6_ket_qua_duyet/](2_name_metrics/review_results_vi.md) |
| 6. Bản nháp báo lỗi gửi tác giả | Đã viết, **chưa gửi** |
| 7. Thước đo phân cấp cho Flowers (nhóm / chi / đúng hẳn), 25/11 | Xong (mục 3) |
| 8. Độ nhạy của sACC khi đổi mô hình nhúng câu, 25/11 | Xong (mục 4) |
| 9. Pilot C mô phỏng offline: tập khám phá ít ảnh, mất lớp, đuôi dài, 25/11 | Xong (mục 5) |
| 10. Pilot C: trần lợi ích của việc hợp nhất tên đồng nghĩa, 25/11 | Xong (mục 6) |
| Chạy Pilot A với tên VLM mới | Chưa làm, vì cần API key và kinh phí |

### 1. Kết quả chính (test, trung bình 10 seed, danh sách đồng nghĩa v2)

#### Flowers-102 (6.149 ảnh test)

| Phương pháp | cACC (mình / bài báo) | sACC (mình / bài báo) | sACC đa tên | Tỷ lệ tên đúng |
|---|---|---|---:|---:|
| CLIP tên đúng | 69,98 / 69,7 | 77,85 / 77,8 | 79,89 | 63,6% |
| FiNDR | 80,51 / 79,8 | 56,64 / 56,5 | **78,19** | 38,2% |
| E-FineR | 64,99 / 64,8 | 53,87 / 54,0 | 62,18 | 24,1% |
| FineR | 62,06 / 63,8 | 51,14 / 51,3 | 59,96 | 20,5% |

#### Cars-196 (8.041 ảnh test)

| Phương pháp | cACC (mình / bài báo) | sACC lệch nhãn như bài báo (mình / bài báo) | **sACC nhãn đúng** | sACC đa tên | Tỷ lệ tên đúng | Điểm phân cấp |
|---|---|---|---:|---:|---:|---:|
| CLIP tên đúng | 63,23 / 63,1 | 66,29 / 66,3 | **90,18** | 90,36 | 63,2% | 71,4 |
| FiNDR | 56,66 / 56,1 | 64,33 / 64,4 | **83,51** | 84,63 | 46,3% | 64,8 |
| E-FineR | 51,29 / 51,2 | 63,90 / 64,0 | **80,72** | 81,59 | 28,2% | 54,9 |
| FineR | 50,62 / 49,2 | 62,97 / 63,5 | **80,03** | 80,79 | 22,6% | 52,8 |

Định nghĩa các cột:
- **sACC đa tên:** cosine SBERT lớn nhất giữa tên dự đoán và {tên lớp + các tên đồng nghĩa}.
- **Tỷ lệ tên đúng:** phần trăm ảnh có tên dự đoán được luật xếp vào loại "đúng" hoặc "đồng nghĩa".
- **Điểm phân cấp:** trung bình của 4 mức lồng nhau: đúng hãng, đúng dòng xe, không sai đời, đúng hẳn. Bảng đầy đủ kèm KTC 95% nằm trong [2_phan_tich/tables.md](../outputs/pilot_b/week3/tables.md).

### 2. Kết luận

1. **Tái lập được cả 4 phương pháp.** cACC lệch không quá 1,5 điểm ở 7/8 ô. Ô còn lại là FineR trên Flowers, lệch 1,74 điểm. FineR dùng tăng cường ảnh ngẫu nhiên mạnh (độ lệch chuẩn giữa các seed là 0,57), nên chuỗi số ngẫu nhiên khác với bản gốc có thể gây ra mức lệch này. Mã tăng cường của mình đã được test là giống hệt mã FineR.
2. **Lỗi nhãn Cars có trong cả FineR, E-FineR và FiNDR**, vì ba repo dùng chung file `data/car196.py`. Khi lệch nhãn đi 1, mình ra lại cả bốn số sACC Cars của Table 1, sai khác tối đa 0,5 điểm. Với nhãn đúng, thứ hạng vẫn giữ nguyên (CLIP > FiNDR > E-FineR > FineR), nhưng khoảng cách thay đổi:
   - CLIP − FiNDR là 6,7 điểm, không phải 1,9;
   - FiNDR − E-FineR là 2,8 điểm, không phải 0,4.
3. **Flowers: chấp nhận đồng nghĩa làm thay đổi kết luận của bài.**
   - Khoảng cách CLIP − FiNDR giảm từ 21,2 xuống 1,7 điểm (KTC của mức giảm: [18,9; 20,2]).
   - Khoảng cách FiNDR − E-FineR tăng từ 2,8 lên 16,0 điểm. Lý do là Qwen hay trả tên khoa học hoặc tên thường gọi khác, nên được lợi nhiều khi tính đồng nghĩa (+21,6). FineR/E-FineR lại hay trả tên mô tả như "Pink Purple Gradient Flower", nên chỉ được thêm khoảng +8,5.
4. **Cars: chấp nhận đồng nghĩa gần như không đổi gì**, mức thay đổi không quá 1 điểm. Vấn đề trên Cars nằm ở thước đo: sACC nén các khác biệt lại. Ví dụ:

   | Hiệu | sACC | Điểm phân cấp | Tỷ lệ tên đúng |
   |---|---:|---:|---:|
   | FiNDR − E-FineR | 2,8 | 9,9 | 18,2 |

   Với Cars, nên báo cáo thêm điểm phân cấp hoặc tỷ lệ tên đúng thay vì chỉ dùng sACC.
5. Theo tiêu chí thành công của Pilot B trong đề cương ("khoảng cách thu hẹp có ý nghĩa, hoặc chứng minh không thu hẹp"):
   - Flowers đạt vế thứ nhất;
   - Cars đạt vế thứ hai;
   - ngoài ra phát hiện thêm lỗi nhãn ở Cars.

### 3. Bổ sung 25/11: thước đo phân cấp cho Flowers

Ba mức lồng nhau cho mỗi tên dự đoán: **đúng nhóm** (tên rộng hơn hợp lệ), **đúng chi** (đúng chi khoa học, kể cả khi đoán sang loài khác cùng chi), **đúng hẳn** (tên đúng hoặc đồng nghĩa). Điểm phân cấp là trung bình ba mức. Bảng đầy đủ: [2_phan_tich/flowers_hierarchy.md](../outputs/pilot_b/week3/flowers_hierarchy.md).

| Phương pháp | Đúng chi | Đúng hẳn | Điểm phân cấp |
|---|---:|---:|---:|
| CLIP tên đúng | 68,9 | 63,6 | 67,1 |
| FiNDR | **82,5** | 38,2 | **67,8** |
| E-FineR | 48,4 | 24,1 | 40,4 |
| FineR | 46,7 | 20,5 | 38,0 |

- FiNDR gọi đúng chi nhiều hơn CLIP 13,6 điểm, vì Qwen hay trả tên khoa học, trong đó có tên chi. Ngược lại, CLIP gọi đúng hẳn nhiều hơn 25,4 điểm.
- Theo điểm phân cấp, CLIP − FiNDR = −0,6, KTC [−1,9; 0,7]: **không khác nhau có ý nghĩa**. Kết luận này khớp với sACC đa tên (khoảng cách 1,7).
- FiNDR hơn E-FineR 27,4 điểm, rộng hơn nhiều so với 2,8 điểm của sACC gốc.
- Giới hạn: mức "đúng chi" chỉ nhận tên chi khoa học. Tên thường gọi của chi (như "passion flower") không được tính, nên mức này là cận dưới với các phương pháp hay trả tên thường (FineR, E-FineR).

### 4. Bổ sung 25/11: kết luận có phụ thuộc mô hình nhúng câu không?

Chấm lại toàn bộ dự đoán bằng 4 bộ mã hóa văn bản, đều chạy cục bộ: all-mpnet-base-v2 (bài báo dùng), all-MiniLM-L6-v2, multilingual-e5-base và phần văn bản của CLIP ViT-L/14. Bảng đầy đủ: [2_phan_tich/sbert_sensitivity.md](../outputs/pilot_b/week3/sbert_sensitivity.md).

| Flowers, CLIP − FiNDR | Đơn tên | Đa tên |
|---|---:|---:|
| mpnet | 21,2 | 1,7 |
| MiniLM | 22,0 | 0,4 |
| e5 | 6,4 | 2,0 |
| CLIP L/14 | 12,7 | 1,4 |

- **Thứ hạng giữ nguyên với cả 4 mô hình, trên cả 2 tập**: CLIP > FiNDR > E-FineR > FineR.
- Trên Flowers, khoảng cách CLIP − FiNDR luôn co lại còn tối đa 2 điểm khi tính đồng nghĩa, còn khoảng cách FiNDR − E-FineR luôn nở ra. Kết luận ở mục 2 không phụ thuộc vào việc chọn mpnet.
- Trên Cars, CLIP vẫn hơn FiNDR 3,4–8,3 điểm sau khi tính đồng nghĩa, với mọi mô hình.
- **Giá trị tuyệt đối thì phụ thuộc mạnh vào mô hình.** e5 cho mọi tên điểm từ 85 trở lên. Với e5, FiNDR − E-FineR trên Cars chỉ còn 0,2 điểm, nên sACC theo e5 gần như không phân biệt được các phương pháp. Muốn so sánh thì phải cố định mô hình nhúng.

### 5. Bổ sung 25/11: Pilot C mô phỏng offline

Tên do Qwen sinh được tác giả công bố theo từng ảnh khám phá. Vì vậy có thể mô phỏng tập khám phá nhỏ hơn hoặc lệch hơn bằng cách **bỏ bớt ảnh khám phá cùng tên của chúng**, rồi chạy lại toàn bộ pipeline FiNDR trên phần còn lại. Không cần gọi VLM. Mỗi kịch bản rút 10 lần.

So sánh với "CLIP_seen": CLIP được biết tên đúng của đúng những lớp có ảnh khám phá. Đây là cận trên công bằng hơn khi có lớp bị mất. FiNDR không dùng số lớp K ở bất kỳ bước nào, nên thiết lập "không biết K" thực ra là mặc định của nó.

Kịch bản `balanced_3` cho kết quả **trùng khớp tới từng chữ số** với lần chạy lại tuần 2, nên mô phỏng không làm lệch pipeline.

cACC, trung bình ± độ lệch chuẩn qua 10 lần rút; mỗi ô ghi FiNDR / CLIP_seen:

| Kịch bản | Flowers | Cars | Pets |
|---|---|---|---|
| 3 ảnh/lớp (bài báo) | **80,5** / 70,0 | 56,7 / **63,2** | **85,0** / 81,7 |
| 2 ảnh/lớp | **83,6** / 70,0 | 57,3 / **63,2** | **82,7** / 81,7 |
| 1 ảnh/lớp | **76,0** / 70,0 | 53,3 / **63,2** | 73,3 / **81,7** |
| mất 10% số lớp | **75,3** / 65,6 | 53,9 / **58,7** | **78,0** / 74,1 |
| mất 25% số lớp | **66,2** / 55,7 | 49,3 / **52,2** | **67,6** / 63,9 |
| mất 50% số lớp | **51,1** / 43,3 | 38,1 / 37,8 | **49,7** / 45,5 |
| đuôi dài 3-2-1-0 ảnh | **65,6** / 57,4 | 47,9 / **51,6** | **63,6** / 61,4 |

Bảng đầy đủ, kèm sACC và sACC đa tên: [5_pilot_c_mo_phong/offline_discovery/tables.md](../outputs/pilot_c/offline_discovery/tables.md).

Nhận xét:
1. **Khẳng định "vượt cận trên" phụ thuộc vào việc có đủ 3 ảnh mỗi lớp.** Với 1 ảnh mỗi lớp, FiNDR trên Pets tụt xuống dưới CLIP (73,3 so với 81,7). Trên Flowers FiNDR vẫn hơn, nhưng mức hơn giảm từ 10,5 xuống 6,0 điểm.
2. **Khi tập khám phá thiếu lớp hoặc lệch đuôi dài, cả FiNDR lẫn CLIP_seen đều tụt mạnh.** Phần lớn mức tụt là do mất tên của các lớp vắng mặt; cả hai phương pháp đều không nhận ra được những lớp này. Đây là điểm yếu rõ nhất mà Pilot C có thể khai thác.
3. Kịch bản đuôi dài 3-2-1-0 làm FiNDR mất 15 điểm cACC trên Flowers, 9 điểm trên Cars và 21 điểm trên Pets so với thiết lập của bài báo.
4. Trên Flowers, 2 ảnh mỗi lớp cho cACC cao hơn 3 ảnh (83,6 so với 80,5). Có thể do ít ảnh thì ít tên trùng nghĩa bị tách thành cụm riêng (145 → 115 tên). Điều này dẫn tới mục 6.

### 6. Bổ sung 25/11: hợp nhất tên đồng nghĩa giúp được bao nhiêu?

Thí nghiệm gộp sau các tên dự đoán đồng nghĩa trên dự đoán đã lưu, rồi tính lại cACC. Chi tiết: [5_pilot_c_mo_phong/merge_headroom.md](../outputs/pilot_c/merge_headroom.md).

| Cách gộp | Flowers | Cars | Pets |
|---|---:|---:|---:|
| Không gộp | 80,51 | 56,66 | 85,03 |
| Gộp theo chuẩn hóa chuỗi | +0,10 | 0,00 | 0,00 |
| **Gộp theo danh sách đồng nghĩa (trần, có dùng nhãn)** | **+2,50** | **+2,99** | n/a |
| Gộp theo SBERT, ngưỡng tốt nhất của mỗi tập | +1,62 (ngưỡng 0,7) | +2,64 (ngưỡng 0,95) | 0,00 (ngưỡng 0,95) |

- **Gộp tên sau khi phân loại chỉ đem lại tối đa khoảng 3 điểm cACC**, ngay cả khi biết chính xác tên nào đồng nghĩa. Tiêu chí thành công của Pilot C là vượt FiNDR ít nhất 3 điểm, nên chỉ gộp tên sau thì không đủ. Cần thêm một bước khác, ví dụ suy luận chéo nhiều ảnh, hoặc xử lý các lớp vắng mặt như ở mục 5.
- Gộp theo SBERT không có ngưỡng chung: ngưỡng tốt cho tập này lại làm hỏng tập kia (Cars ở ngưỡng 0,7: −23 điểm; Pets: mọi mức gộp đều làm giảm). Bảng này chỉ báo toàn bộ dải ngưỡng, không chọn ngưỡng dựa trên tập test.

### 7. Giới hạn

- Các số ở mục 1–6 dùng danh sách v2 do AI soạn. Ngày 29/11 đã có kết quả duyệt và danh sách v3; mọi kết luận ở mục 2 vẫn giữ nguyên ([6_ket_qua_duyet/](2_name_metrics/review_results_vi.md)). Danh sách xe do Claude duyệt theo ủy quyền, chưa phải chuyên gia độc lập.
- Ảnh discovery của FineR/E-FineR được lấy theo bộ của tác giả FiNDR. File mô tả của FineR chỉ ghi khóa dạng `tên_lớp_số`, không ghi tên file ảnh, nên không đối chiếu trực tiếp được. Việc cACC khớp Table 1 là bằng chứng gián tiếp rằng hai bộ ảnh trùng nhau.
- Các dòng khác của Table 1 (WordNet, BLIP-2…) có thể cũng bị lỗi nhãn Cars, nhưng chưa kiểm tra được vì không có đầu ra của các phương pháp đó.
- Mô phỏng Pilot C chỉ bỏ bớt ảnh, không thêm được ảnh: mỗi lớp có tối đa 3 ảnh có tên công bố. Vì vậy chưa mô phỏng được đuôi dài thật, kiểu lớp đầu có hàng chục ảnh. Muốn có thì cần gọi VLM cho ảnh mới, tức là cần API.
- Mô phỏng chỉ áp dụng được cho FiNDR. FineR và E-FineR sinh danh sách tên cho cả tập cùng lúc, không theo từng ảnh, nên không bỏ ảnh riêng lẻ được.

### 8. Thư mục

| Thư mục | Nội dung |
|---|---|
| `1_finer_efiner/` | `summary.json`, `run_XX.json`, dự đoán và từ vựng của FineR và E-FineR; summary của FiNDR và CLIP (tuần 2) để so sánh |
| `2_phan_tich/` | `analysis.json`, `tables.md`: bootstrap ghép cặp 1.000 lần, mọi hiệu số kèm KTC 95%. `flowers_hierarchy.*`: điểm phân cấp Flowers. `sbert_sensitivity.*`: độ nhạy theo mô hình nhúng |
| `3_bao_loi_car196/` | Bản nháp báo lỗi bằng tiếng Anh, **chưa đăng**; cần bạn đồng ý trước khi gửi |
| `4_ho_so_duyet/` | 3 file CSV (481 tên hoa, 196 lớp xe, 184 nhãn kiểm toán) và hướng dẫn duyệt |
| `6_ket_qua_duyet/` | Ngày 29/11: 3 file CSV đã duyệt, mức đồng ý với AI, danh sách v3 (Flowers `v3_label` và `v3`, Cars `v3`), chấm lại 4 phương pháp |
| `5_pilot_c_mo_phong/` | `offline_discovery/`: kết quả 7 kịch bản × 10 lần rút cho Flowers, Cars, Pets (`summary.json`, `draws.json`, `tables.md`). `merge_headroom.*`: thí nghiệm gộp tên |
| `ma_nguon/` | Mã mới: `replay_baselines.py`, `pilot_b_week3_analysis.py`, `pilot_b_review_packets.py`, `pilot_b_flowers_hierarchy.py`, `pilot_b_sbert_sensitivity.py`, `offline_discovery.py` (gói `pilot_c/`), `pilot_c_merge_headroom.py`, `test_week3.py` |
| `log/` | Log chạy FineR/E-FineR, mô phỏng Pilot C và phân tích độ nhạy |

Chạy lại (từ thư mục gốc Nexus; cần chạy `pilot_b.replay` của tuần 2 trước để có cache đặc trưng):

```powershell
.\.venv\Scripts\python.exe -m pilot_b.replay_baselines --dataset all --method all   # ~10 phút
.\.venv\Scripts\python.exe scripts\pilot_b_week3_analysis.py
.\.venv\Scripts\python.exe scripts\pilot_b_review_packets.py
.\.venv\Scripts\python.exe scripts\pilot_b_flowers_hierarchy.py
.\.venv\Scripts\python.exe scripts\pilot_b_sbert_sensitivity.py                     # vài phút
.\.venv\Scripts\python.exe -m pilot_c.offline_discovery --dataset all               # dưới 1 phút, dùng cache đặc trưng
.\.venv\Scripts\python.exe scripts\pilot_c_merge_headroom.py
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider                          # 26 test
```

### 9. Việc còn lại

1. **Cần API:** chạy Pilot A với tên VLM mới (Pets, Birds sạch), sau đó kiểm toán tên mới.
2. ~~**Cần người:** duyệt hồ sơ trong `4_ho_so_duyet/`, rồi lập danh sách v3 và chấm lại.~~ Xong ngày 29/11, xem [6_ket_qua_duyet/](2_name_metrics/review_results_vi.md). Còn lại: xác nhận nhận dạng ảnh của vài lớp hoa, và nhờ người duyệt độc lập cho danh sách xe.
3. **Cần bạn quyết định:** có gửi báo lỗi `car196.py` cho tác giả hay không, và gửi qua kênh nào (GitHub issue hay email).
4. Đã xong ngày 25/11: thước đo phân cấp Flowers, độ nhạy theo mô hình nhúng, mô phỏng Pilot C, thí nghiệm gộp tên.
5. **Hướng cho Pilot C, cần API:** chạy VLM trên tập khám phá lớn hơn và lệch thật (đuôi dài, không giới hạn 3 ảnh mỗi lớp), và thử bước phát hiện lớp vắng mặt. Mục 5–6 cho thấy đây là chỗ có khoảng trống lớn hơn 3 điểm, còn gộp tên đơn thuần thì không đủ.


---

<!-- source: week3/NHAT_KY.md -->
## Nhật ký thực hiện tuần 3

Ghi lại theo thứ tự thời gian: đã làm gì, vì sao, gặp vấn đề gì. Ngày 24/11/2026.

### Bước 1. Chọn việc

Mình lấy các việc trong "Kế hoạch tuần tới" của báo cáo tuần 2 và loại những việc cần API (Pilot A với tên VLM mới). Còn lại 5 việc làm được trên máy:
- chấm FineR và E-FineR;
- kiểm tra lỗi nhãn Cars trong E-FineR;
- thước đo có cấu trúc cho Cars;
- chuẩn bị hồ sơ cho chuyên gia duyệt;
- viết bản nháp báo lỗi.

### Bước 2. Tìm đầu ra của FineR và E-FineR

- Clone hai repo công khai: `OatmealLiu/FineR` (commit `6a98db0`) và `demidovd98/e-finer` (commit `3415595`), lưu vào `upstream/`. Ngoài lần này, mạng chỉ được dùng thêm một lần nữa, để tải gói pypdf (xem dưới).
- **FineR** công bố danh sách tên đoán được cho từng mức discovery, gồm `experiments/<ds>/guess/*_llm_gussed_names_3.json`: 1.586 tên Cars, 700 tên Flowers. Như vậy không cần gọi lại GPT-3.5 hay BLIP-2.
- **E-FineR** dùng cùng danh sách tên đó (đã kiểm tra: giống hệt từng phần tử, cùng thứ tự), cộng thêm câu ngữ cảnh, khoảng 100 câu cho mỗi tên, trong `data/incontext_sentences/`. Mọi tên đều có câu ngữ cảnh. File này cũng giống hệt bản đi kèm FiNDR.
- Đọc mã để biết từng phương pháp làm gì:
  - FineR `grouping.py`: thuật toán giống FiNDR (bỏ phiếu bằng L/14, prototype B/16, alpha 0,7) nhưng **tăng cường ảnh khác hẳn**: chọn ngẫu nhiên giữa các kiểu cắt ảnh, đổi màu, xoay và biến dạng phối cảnh, chuẩn hóa theo ImageNet.
  - E-FineR `eval.py` (`run/eval_*.sh`): `use_context_for_filtration = True` và `use_context_for_classification = True`. Vector chữ là trung bình các câu ngữ cảnh. Tăng cường ảnh giống FiNDR (`data/utils.py` của hai repo giống hệt nhau); dùng cấu hình `expts/`, tức ViT-B/16.
- Bảng giá trị FineR và E-FineR trong Table 1 được trích từ PDF bài báo bằng pypdf. Gói này cài vào thư mục tạm, không cài vào `.venv`.

### Bước 3. Kiểm tra lỗi nhãn Cars ở các repo khác

Cả FineR và E-FineR đều có hai dòng `- 1` trong `data/car196.py`, giống FiNDR. Đã thêm test `test_upstream_car_loader_subtracts_label_twice` cho cả 3 repo để ghi lại phát hiện này.

### Bước 4. Viết và chạy `pilot_b/replay_baselines.py`

- Dùng lại cache đặc trưng của FiNDR từ tuần 2: ảnh discovery qua L/14, ảnh test qua B/16, và (riêng E-FineR) 11 view tăng cường. Lý do là ảnh, phép biến đổi và seed đều giống nhau. Riêng FineR phải tính lại các view với phép tăng cường của FineR.
- Phép tăng cường của FineR được chép nguyên văn, và có test `test_finer_transforms_match_upstream` so sánh với bản gốc. Lần đầu test hỏng vì regex xóa địa chỉ bộ nhớ của lambda chưa đúng; đã sửa regex.
- FineR dùng `RandomChoice`, mà hàm này lấy số ngẫu nhiên từ module `random` của Python chứ không phải torch. Vì vậy mỗi seed đặt cả `torch.manual_seed` và `random.seed`.
- Chạy cả 4 tổ hợp (2 phương pháp × 2 tập dữ liệu) trong một tiến trình, mất khoảng 10 phút:
  - E-FineR Flowers: 64,99 / 53,87 so với 64,8 / 54,0 trong bảng.
  - E-FineR Cars: sACC lệch nhãn 63,90 so với 64,0.
  - FineR Cars: cACC 50,62 so với 49,2.
  - FineR Flowers: cACC 62,06 so với 63,8. Đây là ô duy nhất lệch quá 1,5 điểm (lệch 1,74).

### Bước 5. Phân tích: `scripts/pilot_b_week3_analysis.py`

- Với mỗi ảnh test, lấy trung bình 10 seed của từng chỉ số; bootstrap 1.000 lần trên ảnh test, dùng cùng các chỉ số ảnh cho mọi phương pháp nên các hiệu số là ghép cặp.
- Thước đo phân cấp cho Cars được suy ra từ luật xếp loại sẵn có:
  - mức hãng: hãng dự đoán trùng hãng thật, hoặc luật đã khớp được dòng xe;
  - mức dòng xe: loại khác "sai";
  - mức đời: thêm điều kiện loại khác "sai đời";
  - mức đúng hẳn: loại "đúng" hoặc "đồng nghĩa".

  Đã thêm test cho hàm tách hãng và các mức.
- Kết quả và KTC nằm trong `2_phan_tich/`.

### Bước 6. Hồ sơ duyệt: `scripts/pilot_b_review_packets.py`

- Flowers: 481 dòng, mỗi dòng một tên, kèm kết quả đối chiếu Wikidata. 167 dòng được đánh dấu ưu tiên, gồm:
  - tên không tìm thấy hoặc trỏ tới mục khác;
  - tên mới thêm ở v2;
  - tên đã chuyển nhóm;
  - tên thuộc lớp có độ tin cậy thấp.
- Cars: 196 dòng, mỗi dòng một lớp. 36 dòng ưu tiên, gồm các lớp chưa khớp Wikipedia, đã sửa năm, hoặc có độ tin cậy thấp.
- Kiểm toán tên: 184 ảnh, lấy mẫu phân tầng theo nhãn AI (tối đa 40 ảnh mỗi nhóm, seed 20261124), có đường dẫn ảnh để người duyệt mở xem.
- Viết hướng dẫn duyệt `HUONG_DAN_DUYET.md` bằng tiếng Việt, không cần biết lập trình.

### Bước 7. Bản nháp báo lỗi

Viết bằng tiếng Anh vì gửi cho tác giả, gồm bảng bằng chứng cho cả 4 phương pháp và cách sửa một dòng. **Chưa đăng**: đây là hành động công khai nên cần người dùng đồng ý.

### Bước 8. Kiểm tra và sao lưu

- `pytest`: đạt 24/24 test (19 test cũ và 5 test mới).
- Chép kết quả, mã và log vào `week3/`, tổng khoảng 1 MB. Không chép cache đặc trưng và ảnh.

---

## Phần 2, ngày 25/11/2026: làm tiếp các việc không cần API

### Bước 9. Chọn việc

Lấy 2 việc còn ghi ở mục "Việc còn lại" (thước đo phân cấp Flowers, độ nhạy theo mô hình nhúng). Thêm phần Pilot C làm được mà không cần VLM, theo khoảng trống số 2 và số 3 trong `P04_FiNDR.md` (tập khám phá mất cân bằng; hợp nhất tên đồng nghĩa).

### Bước 10. Thước đo phân cấp Flowers: `scripts/pilot_b_flowers_hierarchy.py`

- Ba mức lồng nhau: đúng nhóm, đúng chi, đúng hẳn. Các mức được suy từ luật xếp loại sẵn có, cộng thêm một phép kiểm tra: tên dự đoán có chứa tên chi khoa học của lớp không. Phép kiểm tra này để tính cả trường hợp đoán sang loài khác cùng chi mà lại là một lớp khác, ví dụ "Iris germanica" cho Yellow Iris; luật cũ xếp trường hợp này là "sai".
- Ban đầu định làm cả mức họ, nhưng muốn vậy phải tra họ cho từng tên dự đoán dạng tự do, nhiều tên không tra được. Vì vậy dừng ở mức chi và ghi rõ giới hạn.
- Thêm test `test_flower_levels`.
- Kết quả: CLIP − FiNDR theo điểm phân cấp là −0,6, KTC [−1,9; 0,7].

### Bước 11. Độ nhạy theo mô hình nhúng: `scripts/pilot_b_sbert_sensitivity.py`

- Kiểm tra cache HuggingFace trên máy: có all-MiniLM-L6-v2 và multilingual-e5-base dạng sentence-transformers. bge-m3 chỉ có bản ONNX nên bỏ qua. Thêm phần văn bản của CLIP L/14, có sẵn trong `assets/models`. Chạy với `HF_HUB_OFFLINE=1`, không tải gì.
- e5 được thêm tiền tố "query: " như model card hướng dẫn.
- Chấm lại toàn bộ dự đoán đã lưu, dùng cùng chỉ số bootstrap cho mọi mô hình. Chạy mất khoảng 1–2 phút.
- Sửa một lỗi nhỏ ở tiêu đề bảng Flowers (thừa dấu "; ").

### Bước 12. Pilot C mô phỏng offline: `pilot_c/offline_discovery.py`

- Ý tưởng: tên Qwen được công bố theo từng ảnh khám phá, còn đặc trưng ảnh đã có trong cache từ tuần 2 (Flowers/Cars) và từ Pilot A (Pets). Bỏ bớt ảnh khám phá là mô phỏng được tập khám phá nhỏ hoặc lệch mà không gọi VLM. Mỗi lần rút đều chạy lại đầy đủ: L/14 bỏ phiếu trên từ vựng của các ảnh còn lại, rồi B/16 với prototype tăng cường.
- Đọc lại mã để xác nhận FiNDR không dùng số lớp K ở bất kỳ bước nào.
- Trước khi chạy hết, chạy thử 2 lần rút của `balanced_3` trên Flowers. cACC/sACC trùng khớp với `run_01`/`run_02` của lần chạy lại tuần 2 (80,3545 và 80,7123), nên mô phỏng đúng pipeline.
- Chạy 7 kịch bản × 10 lần rút × 3 tập dữ liệu, mất dưới 1 phút nhờ dùng cache đặc trưng.
- Thêm cận trên CLIP_seen: CLIP được biết tên đúng của những lớp có ảnh khám phá.
- Thêm test `test_pilot_c_class_counts`.

### Bước 13. Thí nghiệm gộp tên: `scripts/pilot_c_merge_headroom.py`

- Thấy Flowers với 2 ảnh mỗi lớp cho cACC cao hơn 3 ảnh mỗi lớp, nên đo xem tách một lớp ra nhiều tên đồng nghĩa làm mất bao nhiêu cACC.
- Ba cách gộp, áp lên dự đoán đã lưu: chuẩn hóa chuỗi; theo danh sách đồng nghĩa (đây là trần, vì có dùng thông tin lớp); theo SBERT với cả dải ngưỡng.
- Không chọn ngưỡng trên tập test; báo toàn bộ dải. Kết quả: trần khoảng +2,5 đến +3,0 điểm cACC, và không có ngưỡng SBERT nào dùng chung được cho cả ba tập.

### Bước 14. Kiểm tra và sao lưu

- `pytest`: đạt 26/26 test.
- Chép kết quả vào `2_phan_tich/` và `5_pilot_c_mo_phong/`, mã vào `ma_nguon/`, log vào `log/`. Cập nhật `README.md` (mục 3–6, giới hạn, thư mục, lệnh chạy lại).
- Không dùng mạng, không gọi API.

---

## Phần 3, ngày 29/11/2026: nhận kết quả duyệt, lập danh sách v3

### Bước 15. Kiểm tra file nhận về

- Ba file CSV nằm ở thư mục gốc. So từng dòng với bản gửi đi: không thiếu, không thừa dòng nào. Ngoài 4 cột duyệt, chỉ khác ở cách Excel ghi số (`1.0000` thành `1`).
- Chép vào `outputs/review/reviewed/` để mã đọc từ đó. Bản ở thư mục gốc giữ nguyên.
- Ghi nhận người duyệt:
  - Xe: "Chien/Claude (ủy quyền)", tức AI duyệt lại danh sách của AI;
  - Hoa: AI tra cứu, người kiểm tra;
  - Kiểm toán tên: người duyệt trực tiếp, có xem ảnh.

### Bước 16. Lập danh sách v3: `pilot_b/review_v3.py`

- Áp phán quyết theo quy tắc ghi trong hướng dẫn duyệt.
- Có 62 dòng hoa ghi [THEO ẢNH] (phán quyết dựa trên ảnh), nên tách hai biến thể:
  - `v3_label`: bỏ qua các dòng này;
  - `v3`: áp tất cả.
- Những gì phán quyết ngụ ý mà không ghi thẳng vào ô (chi mới của lớp, các tên chỉ được đề xuất trong ghi chú) được đưa vào bảng tường minh, mỗi dòng có lý do.
- Kiểm tra: không tên nào nằm trong hai nhóm cùng lúc; mọi dòng `sai` và `chuyen` đều được áp. Thêm 4 test, tổng cộng 30/30 test đạt.

### Bước 17. Chấm lại và đo mức đồng ý

- `scripts/pilot_b_v3_rescore.py`: dùng cùng bootstrap như tuần 3. Số liệu với v2 khớp tuần 3 (ví dụ tỷ lệ tên đúng của FiNDR trên Cars là 46,34), nên mã chấm mới không làm lệch kết quả.
- `scripts/pilot_b_review_agreement.py`: tính mức đồng ý theo từng tầng, có trọng số theo cỡ tầng.
- `scripts/pilot_c_merge_headroom_v3.py`: tính lại trần lợi ích của việc gộp tên với v3.
- Xem dự đoán phổ biến nhất ở các lớp có thay đổi. Trong 9 lớp mà ảnh không khớp tên lớp, Qwen gọi đúng loài ở 6 lớp và đúng chi ở thêm 1 lớp (Mallow: Abutilon megapotamicum). CLIP chọn "Pelargonium" cho ảnh lớp Geranium. Kết quả nằm trong `6_ket_qua_duyet/README.md`.
- Không dùng mạng, không gọi API.


---

<!-- source: week4/README.md -->
## Tuần 4: Pilot A với tên VLM sinh mới qua API

Ngày 06/12/2026. Đây là lần đầu dự án gọi API suy luận. Cùng ngày còn chạy Pilot C bản thật v1 (mục 6 trong bảng dưới), phần cây thuốc (mục 7) và đối chứng Pl@ntNet (mục 8). Tổng chi phí API cả ngày khoảng **1,27 USD**. Model là `qwen/qwen2.5-vl-72b-instruct` qua OpenRouter.
- Có **824 request tính tiền**, tổng **0,19 USD**.
- Chấm điểm và kiểm toán tên chạy trên máy, với mạng bị chặn.
- Thư mục này là **bản sao**; bản gốc nằm trong `outputs/`.
- Quá trình thực hiện ghi trong [NHAT_KY.md](lab_notebook_vi.md). Các câu hỏi và trả lời trong buổi làm việc (ước tính chi phí, cách lấy API key, phần còn lại của Pilot B, Pilot C là gì) ghi trong [HOI_DAP_SESSION.md](1_reproduction/lmm_session_qa_vi.md).

| Việc | Trạng thái |
|---|---|
| 1. Gửi meta và main cho Pets (111 ảnh) và Birds sạch (600 ảnh) | Xong, 0 response lỗi định dạng |
| 2. Chấm cACC/sACC, 10 lượt, so với Table 1 theo ngưỡng ±1,5 | Xong. **Birds đạt, Pets không đạt** |
| 3. Biến thể Pets dùng metadata thủ công của upstream | Xong, đạt. Là phân tích bổ sung, khai báo sau khi thấy kết quả chính |
| 4. Kiểm toán tên mới (đúng / đồng nghĩa / rộng hơn / sai / chưa rõ) | Xong, AI gán nhãn. **Cần người kiểm tra một mẫu** |
| 5. Cập nhật `docs/PILOT_A_RESULTS.md` và `TONG_HOP_CONG_VIEC.md` | Xong |
| Chạy lại cải tiến Birds trên discovery sạch | Chưa làm. Đây là thí nghiệm mới, cần protocol và tập validation riêng |
| 6. **Pilot C bản thật v1:** tập khám phá lớn hơn và lệch (đuôi dài, thiếu 20% lớp) trên Pets và Birds | Xong, 0,31 USD. Xem [5_pilot_c_that/](3_realistic_discovery/pilot_c_v1_vi.md) |
| 7. **Pilot C, miền lạ cây thuốc Việt Nam:** phân tích bộ dữ liệu, bảng tên, mốc CLIP, FiNDR, kiểm tra tên | Xong, 0,26 USD. **Cần người kiểm tra mẫu tên.** Xem [6_cay_thuoc/](4_plants/vietnamese_medicinal_plants_vi.md) |
| 8. **Đối chứng Pl@ntNet-300K** cho phần cây thuốc, cùng thiết kế | Xong, 0,32 USD. Xem [6_cay_thuoc/doi_chung_plantnet/](4_plants/plantnet_control_vi.md) |

### 1. Kết quả chính

| Lượt | Metadata (loại / đơn vị / chuyên gia) | cACC | sACC | Table 1 | cACC − Table 1 | ±1,5 | Tên đúng |
|---|---|---:|---:|---:|---:|---|---:|
| Pets `fresh` (chính) | animal / species / zoologist | 79,34 ± 0,27 | 81,58 ± 0,07 | 86,5 / 83,7 | −7,16 | **không đạt** | 67,6% |
| Pets `fresh_meta_upstream` (biến thể) | pet / breed / zoologist | 86,93 ± 0,17 | 87,63 ± 0,07 | 86,5 / 83,7 | +0,43 | đạt | 79,3% |
| Birds `fresh` (chính, discovery sạch) | bird / species / ornithologist | 58,08 ± 0,12 | 76,09 ± 0,06 | 58,8 / 76,9 | −0,72 | **đạt** | 51,5% (+4,3% đồng nghĩa) |

Đọc bảng:
- ± là độ lệch chuẩn giữa 10 seed tăng cường ảnh. Cả 10 lượt dùng **một** bộ tên, nên con số này không đo độ ngẫu nhiên của VLM.
- "Tên đúng" là tỷ lệ ảnh discovery được xếp loại "đúng" theo nghĩa nghiêm, chưa có người kiểm tra.

Các mốc đối chiếu, tính bằng cùng mã chấm:
- Pets, replay tên tác giả công bố: 85,03 / 83,63; tên đúng 75,7%.
- CLIP dùng tên đúng: Pets 81,66 / 87,80; Birds 57,32 / 80,63.

Bảng đầy đủ: [1_ket_qua_pilot_a/pilot_a_fresh_tables.md](../outputs/results/pilot_a_fresh_tables.md). Bảng kiểm toán: [3_kiem_toan_ten/fresh_name_audit_v1_tables.md](../outputs/audit/fresh_name_audit_v1_tables.md).

### 2. Kết luận

1. **Birds tái lập được** (−0,72) trên tập Birds sạch: discovery lấy từ train, test đầy đủ 5.794 ảnh. Đây là con số Birds đầu tiên so được với Table 1, vì đầu ra tác giả công bố dùng ảnh test làm discovery (phát hiện ngày 10/11).
2. **Pets theo đúng mã gốc (`META_INFO_AUTO = True`) không tái lập được** (−7,16).
   - Bước tự tạo metadata trả về `animal / species`, nên prompt hỏi "What is the exact animal species…".
   - 13/111 ảnh nhận tên chung chung, ví dụ "Domestic Cat" ×7, "Canis lupus familiaris" ×3.
   - 5 giống không có tên nào: Birman, Bombay, Havanese, Russian Blue, Staffordshire Bull Terrier.
3. **Dùng metadata thủ công có sẵn trong mã upstream (`pet / breed / zoologist`) thì Pets đạt** (+0,43). Nhóm tên chung chung giảm từ 11,7% xuống 0,9%.
   - Câu trả lời tác giả công bố cũng bắt đầu bằng "The pet in the provided image…".
   - Biến thể này được khai báo **sau khi** đã thấy kết quả `fresh`, nên chỉ là phân tích bổ sung. Nguồn và lý do ghi trong [meta_source.json](../outputs/vlm_runs/pets/meta_upstream/meta_source.json).
4. **Phát hiện cho bài:** bước tự tạo metadata làm cACC dao động **7,6 điểm** trên Pets, gấp 5 lần ngưỡng tái lập. Mã gốc không cố định bước này và bài cũng không báo. Đây là một nguồn bất ổn định của FiNDR, và có thể là một hướng cải tiến cho Pilot C.
5. **Tên Birds vẫn sai khoảng 42%**, gần bằng tên tác giả công bố (42,7%). Tên sai vẫn có cosine SBERT trung bình 0,59 với GT. Điều này củng cố kết luận của Pilot B: sACC không phân biệt được tên đúng với tên sai.

### 3. Lưu ý khi báo cáo

- **Provider:** lúc chạy chỉ còn Parasail, bản lượng tử **fp8**. Bản này có thể khác cấu hình tác giả đã dùng. Từng response đều lưu `provider`, `model`, `usage` và `request_id`.
- **Prompt:** prompt main thêm yêu cầu trả JSON `class_name` để parse trên máy, thay cho bước service model. Đây là thay đổi protocol đã khai báo từ 10/11.
- **Sai nguồn trong `summary.json`:** `run_local.py` ghi `data_provenance.source` và `limitations[0]` là "Published VLM outputs reused" cho mọi lượt. Với các lượt `fresh`, hai chuỗi này sai; trường `vlm_source: imported_outputs` thì đúng. Không sửa `run_local.py`, để mã hash của các replay cũ vẫn khớp. Nguồn đúng ghi trong [pilot_a_fresh_report.json](../outputs/results/pilot_a_fresh_report.json).
- **Chi phí thật:** 0,19 USD, so với 17 USD trong đề cương. Đề cương giả định 2.000 token vào và 800 token ra mỗi lượt; thực tế khoảng 300 token vào và 12 token ra. Provider trả nhiều lỗi HTTP 429; các lỗi này được retry và không tính tiền.
- **API key:** key đã bị dán vào chat trong buổi làm việc. Nên xóa key đó trên OpenRouter. Không file nào trong dự án chứa key; đã kiểm tra bằng grep.

### 4. Nội dung thư mục

| Thư mục | Nội dung | Bản gốc |
|---|---|---|
| `1_ket_qua_pilot_a/` | Báo cáo tổng hợp (JSON + bảng). Mỗi lượt có `summary.json`, `vocabulary.json` và kết quả parse | `outputs/results/`, `outputs/imported/` |
| `2_phan_hoi_vlm/` | Metadata, response gốc của API, provenance của prompt và lượt chạy | `outputs/vlm_runs/`, `outputs/vlm_pending/` |
| `3_kiem_toan_ten/` | CSV kiểm toán từng ảnh và bảng tổng hợp | `outputs/audit/` |
| `ma_nguon/` | Mã đã sửa hoặc thêm trong tuần: `send_vlm_openrouter.py` và `vlm_boundary.py` (thêm `--variant`), `audit_fresh_names.py`, `report_pilot_a_fresh.py`, `test_week4.py` | `scripts/`, `pilot_a/`, `tests/` |
| `log/` | Log gửi API và log chấm điểm | Log task, `outputs/logs/` |
| [5_pilot_c_that/](3_realistic_discovery/pilot_c_v1_vi.md) | Pilot C bản thật v1: protocol, kết quả, response API, log | `outputs/pilot_c_real/`, `configs/pilot_c_real_v1.json` |
| [6_cay_thuoc/](4_plants/vietnamese_medicinal_plants_vi.md) | Cây thuốc Việt Nam: phân tích bộ dữ liệu, bảng tên, protocol, kết quả; đối chứng Pl@ntNet-300K | `datasets/vn_medicinal/`, `datasets/plantnet300k/`, `outputs/vnmed/`, `outputs/plantnet/` |
| `bao_cao/` | Bản sao `docs/PILOT_A_RESULTS.md` và `TONG_HOP_CONG_VIEC.md` sau khi cập nhật | `docs/`, thư mục gốc |

`pytest`: đạt 32/32 test, gồm 2 test mới cho thư mục biến thể và luật kiểm toán.

### 5. Chạy lại

Chạy từ thư mục gốc Nexus. Các bước chấm điểm không cần API:

```powershell
.venv\Scripts\python.exe -m pilot_a.run_local --dataset birds --records outputs\imported\birds\fresh\records.json --tag fresh
.venv\Scripts\python.exe -m pilot_a.run_local --dataset pets --records outputs\imported\pets\fresh\records.json --tag fresh
.venv\Scripts\python.exe -m pilot_a.run_local --dataset pets --records outputs\imported\pets\fresh_meta_upstream\records.json --tag fresh_meta_upstream
.venv\Scripts\python.exe scripts\audit_fresh_names.py
.venv\Scripts\python.exe scripts\report_pilot_a_fresh.py
```

Gửi lại API thì cần key trong biến môi trường `OPENROUTER_API_KEY`. Các bước giống mô tả ở đầu `scripts/send_vlm_openrouter.py`. Biến thể thì thêm `--variant meta_upstream` vào `vlm_boundary build-main` và vào bước gửi `main`.

### 6. Còn lại

1. Nhờ người kiểm tra một mẫu nhãn kiểm toán tên mới, như đã làm với tên công bố ngày 29/11.
2. Quyết định cách báo cáo Pets trong bài. **Đề xuất:**
   - báo `fresh` là kết quả chính (không đạt), kèm giải thích về metadata;
   - báo `fresh_meta_upstream` là phân tích độ nhạy, nói rõ được khai báo sau khi thấy kết quả.
3. Tùy chọn: chạy thêm 2–3 lượt sinh tên để đo độ ngẫu nhiên của VLM. Mỗi lượt cho cả hai bộ tốn khoảng 0,17 USD. Có thể thêm vài lượt tự tạo metadata Pets, để biết `animal / species` xuất hiện thường xuyên đến mức nào.
4. Chạy lại cải tiến Birds trên discovery sạch, dưới một version thí nghiệm mới.


---

<!-- source: week4/NHAT_KY.md -->
## Nhật ký tuần 4 (06/12/2026)

Các bước đi theo đúng thứ tự đã làm. Lệnh chạy từ thư mục gốc Nexus, bằng Python trong `.venv`.

### 1. Ước tính chi phí trước khi chạy

- **Đếm việc cần làm:** `outputs/vlm_pending/*/plan.json` ghi 2 request meta và 711 request main (Birds 600, Pets 111).
- **Đo token ảnh:** đo kích thước thật của 711 ảnh, rồi quy ra token theo cách Qwen2.5-VL tính (mỗi ô 28×28 px là 1 token).
  - Birds trung bình khoảng 232 token/ảnh, Pets khoảng 257.
  - Tổng input khoảng 250.000 token.
- **Tra giá OpenRouter** cho `qwen/qwen2.5-vl-72b-instruct`:
  - chỉ còn một endpoint, Parasail, bản fp8;
  - giá 0,80 USD / 1 triệu token vào, 1,00 USD / 1 triệu token ra;
  - không có phí theo ảnh hay theo request.
- **Ước tính:** khoảng 0,2–0,3 USD. Thực tế hết 0,19 USD.

### 2. Pets: meta và thử 5 ảnh

- **Dry-run meta:** 1 request kèm 3 ảnh. Sau đó gửi thật.
- **Meta trả về:** `animal / species / zoologist`.
  - Request này dùng 933 token vào, 48 token ra, tốn 0,0008 USD.
  - Giá trị mặc định thủ công của upstream cho Birds, Flowers, Pets cũng dùng `zoologist`/`botanist`, nên tên chuyên gia hợp lý. Tuy vậy, `species` khác với giá trị upstream cho Pets là `breed`. Lúc này chưa nhận ra chỗ khác đó.
- **Build-main:** `vlm_boundary build-main --dataset pets` tạo 111 job.
- **Gửi thử 5 ảnh** (`--limit 5`):
  - cả 5 response đều là JSON đúng dạng;
  - ảnh thường khoảng 280–315 token vào, ảnh 1600×1200 khoảng 2.514 token;
  - khoảng 0,00025 USD/ảnh, khớp ước tính.
- **Lỗi 429:** đã gặp HTTP 429 ngay từ đầu. Script tự retry sau 5 và 10 giây.

### 3. Pets: gửi phần còn lại, import, chấm

- **Gửi 106 ảnh còn lại** với `--retries 8`. Lỗi 429 xuất hiện thường xuyên, tốc độ khoảng 7 ảnh/phút. Log: `log/send_pets_fresh_main.log`. Log này không có 5 ảnh thử ở bước 2.
- **Import:** `vlm_boundary import --tag fresh` đọc được cả 111/111 response, không lỗi.
- **Chấm:** `run_local --tag fresh` cho cACC 79,34, sACC 81,58. Lệch Table 1 là 7,16, **không đạt**.
- **Tìm nguyên nhân:**
  - 13 ảnh nhận tên chung chung;
  - 5 giống không có tên nào;
  - đối chiếu với mã gốc thì thấy:
    - `upstream/FiNDR/data/generate_classnames.py` có giá trị thủ công cho pets là `pet / breed / zoologist`;
    - câu trả lời tác giả công bố bắt đầu bằng "The pet in the provided image".
- **Phát hiện lỗi ghi nguồn:** `summary.json` ghi `data_provenance.source` và `limitations[0]` theo mẫu "published outputs" cho cả lượt `fresh`.

### 4. Birds: meta và main

- **Meta trả về:** `bird / species / ornithologist`. Build-main tạo 600 job.
- **Gửi 600 ảnh** chạy nền với `--retries 10`, mất khoảng 1,5 giờ.
  - Lúc đầu lỗi 429 dày, tốc độ chỉ khoảng 6 ảnh/phút. Về cuối tăng lên khoảng 20 ảnh/phút.
  - Log: `log/send_birds_fresh_main.log`.

### 5. Biến thể Pets `meta_upstream` (gửi song song với Birds)

- **Thêm tùy chọn `--variant`** vào `pilot_a/vlm_boundary.py` (hàm `jobs_dir`) và `scripts/send_vlm_openrouter.py`.
  - Job của biến thể ghi vào `outputs/vlm_pending/pets/variants/meta_upstream/`.
  - Response ghi vào `outputs/vlm_runs/pets/meta_upstream/`.
  - Không ghi đè lượt `fresh`.
- **Metadata:** `outputs/vlm_runs/pets/meta_upstream/meta.json` lấy nguyên từ mã upstream, không gọi API. Nguồn, hash file upstream và lý do ghi trong `meta_source.json`.
- **Khai báo sau khi thấy kết quả:** biến thể được khai báo **sau khi** đã thấy kết quả `fresh`. Vì vậy nó chỉ là phân tích bổ sung.
- **Gửi 111 ảnh** với `--retries 12`. Log: `log/send_pets_meta_upstream_main.log`.
- **Kết quả:**
  - import được 111/111 response;
  - `run_local --tag fresh_meta_upstream` cho cACC 86,93, sACC 87,63, lệch +0,43, đạt.
  - Log chấm: `log/pets_fresh_meta_upstream_run.log`.

### 6. Kiểm toán tên mới

- **Viết `scripts/audit_fresh_names.py`.** Script dùng cùng 5 loại và cùng người gán nhãn (Claude, chỉ dựa vào tên) như `audit_published_names.py`. Thứ tự luật:
  1. Khớp sau chuẩn hóa thì là "đúng".
  2. Chỉ khác sở hữu cách hoặc thêm từ chung (cat/dog/duck/bird/kitten) thì cũng là "đúng".
  3. Còn lại tra bảng nhãn riêng cho tên mới, sau đó tra bảng nhãn của tên công bố.
  4. Cặp nào chưa có nhãn thì script báo lỗi. Không có nhãn mặc định.
- **Gán nhãn Pets:** đã gán tay 16 cặp mới cho `fresh` và 8 cặp cho biến thể.
- **Gán nhãn Birds:** sau các luật tự động còn 211 cặp GT–tên.
  - 10 cặp có nhãn riêng:
    - 3 cặp chỉ khác cách viết;
    - 1 cặp đồng nghĩa: Nelson's Sparrow là tên hiện hành của Nelson's Sharp-tailed Sparrow;
    - 3 cặp chưa rõ do loài đã bị tách hoặc GT ở mức chi: Pacific Wren, Northern Shrike, Say's Phoebe;
    - 2 cặp rộng hơn: "Eurasian shrike", "Kittiwake";
    - 1 tên không có thật: "Yellow-rumped Shama".
  - 201 cặp còn lại đều đã được xem từng cặp và là loài khác. Chúng được liệt kê rõ trong script.
- **Kết quả:** Pets `fresh` đúng 67,6%; biến thể 79,3%; Birds đúng 51,5% và đồng nghĩa 4,3%.

### 7. Báo cáo và bản sao

- **Viết `scripts/report_pilot_a_fresh.py`.** Script gom metric, mốc đối chiếu, chi phí, token, provider và kiểm toán vào `outputs/results/pilot_a_fresh_report.json` và `pilot_a_fresh_tables.md`. Nó cũng ghi rõ hai trường sai nguồn trong `summary.json`.
- **Tổng chi phí:** 0,1935 USD, tính từ trường `usage.cost` của từng response.
- **Cập nhật tài liệu:**
  - `docs/PILOT_A_RESULTS.md`: thêm mục ngày 06/12;
  - `TONG_HOP_CONG_VIEC.md`: thêm mục 1.9, sửa bảng 1.7 và mục 2.1.
- **Test:** thêm `tests/test_week4.py`. `pytest` đạt 32/32 test.
- **Kiểm tra key:** dùng `grep "sk-or-"` trên `week4/`, `outputs/` và mã nguồn. Không file nào chứa key.

### 8. Phần cây thuốc và đối chứng Pl@ntNet-300K

- **Cây thuốc (vnmed v1):**
  - Bảng tên GBIF cho 3.892 loài.
  - Protocol 100 loài chốt trước khi mở ảnh; trích 11.437 ảnh.
  - Mốc CLIP với tên Latin, Anh, Việt.
  - FiNDR trên tập 3 ảnh/loài và tập đuôi dài, rồi kiểm tra tên tự động.
  - 833 request, 0,26 USD.
- **Pl@ntNet-300K:**
  - Tải bản Hugging Face, 30 GB parquet. Cài `pyarrow` 17, vì bản mới nhất đòi NumPy 2.
  - Loại 57 tên loài trùng giữa nhiều mã lớp, rồi chốt protocol 100 loài (`configs/plantnet_v1.json`) trước khi mở ảnh. Trích 7.500 ảnh train và 3.857 ảnh test.
  - Bảng tên GBIF: 3 loài chỉ khớp đến chi hoặc họ, nên `plantnet_prepare.py names` được sửa để lấy bản ghi cấp loài thay thế. Việc sửa này làm hash script trong protocol không còn khớp; phần chọn loài và ảnh không đổi.
  - `scripts/vnmed_run.py` được thêm `--dataset plantnet`. Đã kiểm tra rằng báo cáo vnmed chạy lại cho cùng số liệu.
  - 845 request, 0,32 USD; 140 lần HTTP 429 được thử lại.
- **Kết quả chính:**

  | Chỉ số | Cây thuốc VN | Pl@ntNet |
  |---|---:|---:|
  | CLIP với tên Latin đúng, cACC | 26,48 | 39,31 |
  | FiNDR cACC, 3 ảnh/loài | 27,75 | 42,75 |
  | FiNDR cACC, đuôi dài | 28,58 | 46,13 |
  | Qwen gọi đúng tên | 16,0% | 29,7% |

  Cây thuốc Việt Nam là miền lạ thật, không chỉ do thực vật khó.
- **Kiểm tra key:** chạy `grep` cho cả hai key trên `week4/`, `outputs/plantnet/`, `configs/`, `scripts/`. Không file nào chứa key.


---

<!-- source: week5/README.md -->
## Tuần 5: Pilot C, phân tích nguyên nhân, phương pháp v2 (hợp nhất tên) và v3

Ngày 09/12/2026. **Kết luận chung: Pilot C không đạt tiêu chí +3** (v2 +0,82; v3 +1,84; xem mục 7). **v2 không đạt:** Chênh cACC trung bình trên 6 ô đuôi dài là +0,82, so với tiêu chí ≥ +3. Có 16 request API, tổng **0,0376 USD**.

Bản gốc nằm ở `scripts/pilot_c_v2.py`, `configs/pilot_c_v2.json`, `outputs/pilot_c_v2/` và `tests/test_pilot_c_v2.py`. Thư mục này là bản sao.

### 1. Vì sao FiNDR tụt điểm trong thiết lập thực tế

#### 1.1. Nguyên nhân chính: phân mảnh tên

Tập khám phá đuôi dài làm FiNDR giữ **nhiều tên hơn số lớp**:

- Pets `longtail` giữ 60 tên cho 37 lớp. Trong đó có 24 tên là "tên thứ hai" của một lớp đã có tên.
  - Ví dụ chỉ khác cách viết: `Abyssinian` và `Abyssinian cat`; `Cocker Spaniel` và `English Cocker Spaniel`.
  - Ví dụ là giống khác nhưng lấy mất ảnh: `American Eskimo Dog` lấy 54 ảnh test Samoyed; `Savannah cat` lấy 35 ảnh Bengal; `Pekingese` lấy ảnh Japanese Chin.
- Ở bộ cân bằng 3 ảnh/lớp chỉ có 5 tên thừa như vậy. Lý do: lớp đầu có nhiều ảnh, nên có nhiều cơ hội để một tên lạc thắng vài ảnh.

cACC ghép một cụm với một lớp (Hungarian). Vì vậy mỗi tên thừa mà lấy được ảnh test đều làm mất điểm.

#### 1.2. Trần của việc hợp nhất tên

Để đo trần, so cACC với độ chính xác "nhiều-một" của cùng dự đoán. Độ chính xác nhiều-một giả sử gộp được mọi tên thừa vào đúng lớp. Phép đo này dùng nhãn, nên **chỉ dùng để phân tích**. Nguồn: `ket_qua/merge_ceiling.json`, trung bình 10 seed.

| Ô | Số lớp có ảnh | Tên được chọn | FiNDR cACC | Nhiều-một | Trần lợi ích |
|---|---:|---:|---:|---:|---:|
| Pets `longtail` | 37 | 60 | 75,91 | 84,69 | **+8,78** |
| Pets `longtail_missing20` | 29 | 49 | 66,54 | 73,26 | +6,72 |
| Birds `longtail` | 200 | 196 | 57,14 | 58,86 | +1,72 |
| Birds `longtail_missing20` | 160 | 172 | 51,47 | 52,82 | +1,35 |
| Pl@ntNet `longtail` | 100 | 161 | 46,13 | 53,55 | +7,42 |
| Cây thuốc `longtail` | 100 | 176 | 28,58 | 35,08 | +6,51 |
| Pl@ntNet `balanced3` | 100 | 119 | 42,75 | 47,14 | +4,39 |
| Cây thuốc `balanced3` | 100 | 116 | 27,75 | 31,43 | +3,69 |

**Cách đọc:**
- Trên 6 ô đuôi dài, trần trung bình là **+5,4 điểm**. Vậy tiêu chí +3 chỉ đạt được nếu một bước hợp nhất không dùng nhãn lấy lại được hơn một nửa phần trần.
- Ở Birds, phân mảnh không phải vấn đề chính, vì trần chỉ khoảng +1,5. Giới hạn ở Birds là chất lượng tên: 40 lớp không có tên đúng nào.
- Ở hai bộ thực vật, tên thừa phần lớn là **các tên loài Latin khác nhau** cho cùng một loài. Chúng không phải biến thể chính tả, nên quy tắc từ vựng không bắt được.

#### 1.3. Gộp theo độ giống nhau là không đủ

Đã thử dùng cosine giữa các nguyên mẫu ảnh và cosine giữa các tên (CLIP L/14) để đoán cặp tên nào nên gộp. Kết quả:
- AUC là 0,73–0,84 trên Pets và 0,90–0,94 trên Birds.
- Nhưng trong các cặp giống nhau nhất, khoảng một nửa là **hai lớp thật khác nhau**, ví dụ Ragdoll và Siamese, hay Yellow-billed và Black-billed Cuckoo.
- Gộp theo ngưỡng vì vậy sẽ gộp nhầm các lớp gần nhau. Đây chính là các lớp khó của bài toán phân loại chi tiết.

Lọc tên theo số phiếu cũng đã thử: giúp Pets (+5) nhưng làm Birds tụt khoảng 3 điểm, vì lớp đuôi ở Birds chỉ có 2 ảnh. Hướng này bị loại. Hai thử nghiệm ở mục này chỉ chạy trên Pets và Birds, là tập phát triển.

### 2. Phương pháp v2

Protocol chốt trong [pilot_c_v2/pilot_c_v2.json](../configs/pilot_c_v2.json) lúc 09/12. Protocol được chốt trước mọi request v2 và trước khi chấm v2 trên Pl@ntNet và cây thuốc. Script: [ma_nguon/pilot_c_v2.py](../scripts/pilot_c_v2.py).

1. **Metadata từ nhiều ảnh (cần API).**
   - Gọi 3 lần, mỗi lần với 9 ảnh khám phá ngẫu nhiên (seed 20261209).
   - Prompt yêu cầu đơn vị mịn nhất mà chuyên gia dùng để phân biệt.
   - Lấy cặp (category, unit) xuất hiện nhiều nhất trong 3 lần.
   - Chỉ khi cặp này khác v1 thì mới đặt tên lại toàn bộ ảnh khám phá; nếu không thì dùng lại tên v1.
2. **Hợp nhất từ vựng (không cần API).**
   - Gộp các tên giống nhau sau khi bỏ hoa/thường và dấu câu.
   - Gộp một tên vào tên khác nếu tập từ của nó nằm trọn trong tập từ của **đúng một** tên khác.
3. **Hợp nhất bằng LLM (cần API).** Mỗi bộ gọi 1 lần, chỉ gửi chữ. Cùng mô hình Qwen2.5-VL-72B nhóm các tên chỉ **cùng một** loài/giống: đồng nghĩa, tên thường và tên khoa học. Prompt cấm gộp các loài gần nhau.
4. **Chấm điểm** giống FiNDR. Sau bước bầu bằng CLIP, mỗi tên được thay bằng tên đại diện của nhóm. Bộ phân loại của nhóm là `combine` gốc áp lên phiếu bầu đã gộp.

**Tiêu chí:** chênh cACC trung bình giữa v2 đầy đủ và FiNDR v1, tính trên 6 ô đuôi dài, phải ≥ +3. Mọi ô đều được báo, kèm ablation.

**Lưu ý trung thực:** bước 2 đã được thử trên Pets và Birds trước khi chốt protocol. Pl@ntNet và cây thuốc là tập xác nhận.

### 3. Kết quả

#### 3.1. Metadata từ nhiều ảnh (12 request)

Cả 12/12 lần gọi trả về **đúng metadata của v1**:

| Bộ | Metadata trả về |
|---|---|
| Pets | `animal / species`, cả 3 lần |
| Birds | `bird / species` |
| Pl@ntNet, cây thuốc | `plant / species` |

- Theo protocol, vì metadata không đổi nên không bộ nào phải đặt tên lại ảnh.
- Với Pets, prompt "đơn vị mịn nhất" vẫn không khiến Qwen trả lời `breed`. Lý do có thể là mẫu ảnh có cả chó lẫn mèo, nên Qwen chọn `animal`, rồi chọn `species` cho đơn vị.
- Đòn bẩy +7,6 điểm của Pilot A vì vậy không lấy lại được bằng cách hỏi tự động.

#### 3.2. Hợp nhất bằng LLM (4 request, chỉ gửi chữ)

- **Pets, Birds, Pl@ntNet:** mỗi bộ có 4 nhóm hợp lý.
  - Ví dụ: `Abyssinian` = `Abyssinian cat`; `Vermilion` = `Vermillion Flycatcher`; `St. Johns wort` = `Hypericum perforatum`.
  - Có 1 nhóm đáng ngờ ở Pl@ntNet: `Alocasia amazonica` = `Alocasia regal shield`.
- **Cây thuốc:** Qwen **không làm theo prompt**. Nó trả về 198 nhóm, phần lớn gộp **các loài khác nhau trong cùng chi**, ví dụ 3 loài Artemisia, kèm nhiều tên lặp. Theo protocol, các nhóm vẫn được áp dụng nguyên trạng, và điều này được ghi lại ở đây.

#### 3.3. Bảng chính (cACC, trung bình 10 seed)

Nguồn: [pilot_c_v2/ket_qua/tables.md](../outputs/pilot_c_v2/tables.md).

| Ô | FiNDR v1 | + gộp từ vựng | v2 đầy đủ (từ vựng + LLM) | Chênh | Tên được chọn |
|---|---:|---:|---:|---:|---|
| Pets `longtail` | 75,91 | 77,90 | 77,98 | **+2,07** | 60 → 57 |
| Pets `longtail_missing20` | 66,54 | 68,51 | 68,75 | **+2,21** | 49 → 46 |
| Birds `longtail` | 57,14 | 57,29 | 57,49 | +0,35 | 196 → 194 |
| Birds `longtail_missing20` | 51,47 | 51,61 | 51,84 | +0,37 | 172 → 170 |
| Pl@ntNet `longtail` | 46,13 | 46,15 | 46,15 | +0,03 | 161 → 159 |
| Cây thuốc `longtail` | 28,58 | 28,63 | 28,45 | −0,12 | 176 → 156 |
| Pl@ntNet `balanced3` | 42,75 | 42,75 | 42,86 | +0,12 | 119 → 118 |
| Cây thuốc `balanced3` | 27,75 | 27,72 | 27,15 | −0,60 | 116 → 104 |

**Chênh trung bình trên 6 ô chính:** gộp từ vựng +0,72; v2 đầy đủ **+0,82**. **Pilot C không đạt.**

#### 3.4. Cách đọc

1. **Bước hợp nhất tên chỉ lấy lại được khoảng 15% phần trần.** Trần là +5,4, v2 đạt +0,82.
   - Phần lớn tên thừa **không phải đồng nghĩa**. Đó là tên của một giống hoặc loài khác có thật nhưng sai, ví dụ `American Eskimo Dog` cho ảnh Samoyed, hay tên Latin sai ở thực vật.
   - Gộp đồng nghĩa, dù bằng quy tắc hay bằng LLM, không chạm tới các tên này.
2. **Gộp theo chi gây hại.** Ở cây thuốc, LLM lỡ gộp theo chi: số tên giảm 20 nhưng cACC giảm 0,1–0,6. Đây là bằng chứng ngoài dự kiến rằng gộp thô theo chi làm mất các loài khác nhau trong cùng chi.
3. **Metadata của Pets là đòn bẩy lớn nhất nhưng không tự động sửa được.** Qwen luôn chọn `animal / species` khi thấy cả chó lẫn mèo, dù đã dùng prompt "mịn nhất" với 9 ảnh.
4. **Kết luận cho đề cương:** trong thiết lập đuôi dài, khoảng cách FiNDR có thể lấy lại nằm ở **tên sai nhưng có thật**, không phải ở đồng nghĩa.
   - Vì vậy, muốn vượt +3 cần một bước **kiểm chứng bằng ảnh**: VLM so sánh ảnh của hai tên nghi trùng.
   - Một bước "hợp nhất tên" thuần văn bản là không đủ.

### 4. API

| Bước | Request | Chi phí |
|---|---:|---:|
| `meta` | 12 | khoảng 0,03 USD |
| `merge` | 4 | 0,0095 USD |
| `main` | 0 (metadata không đổi) | 0 |
| **Tổng** | 16 | **0,0376 USD** |

- Provider duy nhất là Parasail (fp8). Bị HTTP 429 rất nhiều do "upstream shared pool", không phải do key; phải chờ khoảng 45 phút mới qua.
- Không file nào chứa key (đã kiểm tra bằng `grep "sk-or-"`).

### 6. Nội dung thư mục

| Mục | Nội dung |
|---|---|
| `pilot_c_v2/pilot_c_v2.json` | Protocol đã chốt: prompt, mẫu ảnh cho meta, hash đầu vào v1 |
| `pilot_c_v2/ket_qua/<bộ>/<kịch bản>/{v1,lexical,llm,lexical_llm}.json` | Kết quả 10 seed, các cặp tên đã gộp |
| `pilot_c_v2/phan_hoi_vlm/<bộ>/` | `meta_calls.json` (3 lần gọi), `meta.json` (metadata được chọn), `merge_call.json` (response gốc của bước gộp bằng LLM) |
| `pilot_c_v2/ket_qua/merge_ceiling.json` | Trần hợp nhất (dùng nhãn, chỉ để phân tích) |
| `pilot_c_v2/ket_qua/report.json`, `tables.md` | Tổng hợp |
| `pilot_c_v2/log/` | Log chạy offline |
| `ma_nguon/` | Script v2, script đo trần, test (5 test mới; `pytest` toàn dự án đạt 37/37) |

### 7. Phân tích trần và phương pháp v3

#### 7.1. Trần của từng hướng

Phần này dùng nhãn, nên **chỉ để phân tích**. Nguồn: [pilot_c_v3/phan_tich_tran/oracles.json](../outputs/pilot_c_v3_analysis/oracles.json). Số liệu là chênh cACC so với FiNDR v1.

| Ô | Gộp hoàn hảo theo ảnh khám phá | VLM đặt tên đúng mọi ảnh | Thêm đúng tên lớp vắng mặt |
|---|---:|---:|---:|
| Pets `longtail` | +11,75 | +8,58 | không áp dụng |
| Pets `longtail_missing20` | +3,11 | +0,52 | +7,14 |
| Birds `longtail` | −0,34 | +5,01 | không áp dụng |
| Birds `longtail_missing20` | −1,26 | +1,72 | +5,98 |
| Pl@ntNet `longtail` | +2,68 | +4,05 | không áp dụng |
| Cây thuốc `longtail` | +1,23 | +4,99 | không áp dụng |
| **Trung bình 6 ô** | **+2,86** | **+4,15** | — |

1. **Kiểm chứng bằng ảnh (hướng đề xuất sau v2) không thể đạt +3, kể cả khi làm hoàn hảo** (+2,86). Vì vậy hướng này không chạy.
2. **Ngay cả một VLM hoàn hảo cũng chỉ cho +4,15 trung bình**, nếu vẫn giữ bộ phân loại của FiNDR. Muốn đạt +3 thì phải lấy lại khoảng 72% trần.
3. **Thêm tên cho lớp chưa từng được chụp:**
   - Hai ô `missing20` có thể tăng +6 đến +7, nhưng chỉ khi thêm đúng tên còn thiếu, và phải cộng thêm một độ lệch để bù điểm cho dòng chỉ có văn bản.
   - Nếu thêm tên của mọi lớp, tức có tên trùng với lớp đã thấy, cACC giảm 2 đến 17 điểm.
   - Một danh sách do LLM sinh ra chắc chắn có tên trùng, nên hướng này rủi ro hơn lợi ích. Không chạy.

#### 7.2. Phương pháp v3: v2 + chuẩn hoá dòng của bộ phân loại

- **Ý tưởng.** Mã gốc của FiNDR không chuẩn hoá dòng `0,7·text + 0,3·mean(ảnh)`. Khi tập khám phá lệch, độ dài của dòng phụ thuộc vào số ảnh và độ đa dạng ảnh của mỗi tên. v3 chuẩn hoá mỗi dòng về độ dài 1. α giữ nguyên 0,7, không chỉnh.
- **Chi phí.** Không cần request mới; v3 dùng lại các nhóm LLM của v2.
- **Protocol.** Chốt trong [pilot_c_v3/pilot_c_v3.json](../configs/pilot_c_v3.json) trước khi chấm ô thực vật nào. Phần chuẩn hoá đã được thử trước trên 4 ô Pets/Birds (dev).

Nguồn: [pilot_c_v3/ket_qua/tables.md](../outputs/pilot_c_v3/tables.md).

| Ô | FiNDR v1 | Chỉ chuẩn hoá | v2 | **v3** | Chênh v3 |
|---|---:|---:|---:|---:|---:|
| Pets `longtail` (dev) | 75,91 | 78,09 | 77,98 | 80,07 | **+4,16** |
| Pets `longtail_missing20` (dev) | 66,54 | 68,98 | 68,75 | 71,23 | **+4,69** |
| Birds `longtail` (dev) | 57,14 | 57,85 | 57,49 | 58,21 | +1,07 |
| Birds `longtail_missing20` (dev) | 51,47 | 52,28 | 51,84 | 52,66 | +1,20 |
| Pl@ntNet `longtail` (xác nhận) | 46,13 | 45,79 | 46,15 | 46,00 | −0,13 |
| Cây thuốc `longtail` (xác nhận) | 28,58 | 28,48 | 28,45 | 28,60 | +0,03 |
| Pl@ntNet `balanced3` | 42,75 | 42,13 | 42,86 | 42,12 | −0,62 |
| Cây thuốc `balanced3` | 27,75 | 28,98 | 27,15 | 28,10 | +0,36 |

- **Trung bình 6 ô chính: +1,84**, so với v2 +0,82 và chỉ chuẩn hoá +0,95. **Không đạt.**
- **Hai ô xác nhận: −0,05.** Lợi ích của chuẩn hoá chỉ thấy ở các ô đã dùng để phát triển; nó không lặp lại trên thực vật.
- Pets vượt +3 ở cả hai kịch bản. Tuy vậy, đó là ô dev, nên chỉ được báo là kết quả thăm dò.

#### 7.3. Kết luận Pilot C

1. **Tiêu chí +3 không đạt** sau 3 phương pháp có khai báo trước:
   - v1 (chọn metadata): −0,7 trên các ô Pets/Birds;
   - v2 (hợp nhất tên): +0,82;
   - v3 (v2 + chuẩn hoá): +1,84.
   Tổng chi phí API của Pilot C khoảng 0,64 USD.
2. **Phân tích trần cho thấy lý do**: trong khung FiNDR, phần lấy lại được có giới hạn.
   - Gộp hoàn hảo cho +2,9; VLM hoàn hảo cho +4,2.
   - Ở miền lạ (cây thuốc), CLIP không hiểu tên, nên tên tốt hơn cũng chỉ giúp ít.
   - Phần lớn mất mát nằm ở **tên sai nhưng có thật** và ở **lớp chưa được chụp**, không nằm ở tên đồng nghĩa.
3. **Phát hiện có thể báo cáo:**
   - Phân mảnh tên là cơ chế chính làm FiNDR tụt điểm khi tập khám phá đuôi dài (Pets).
   - Chuẩn hoá dòng bộ phân loại là một sửa lỗi nhỏ, rẻ và không hại; nó giúp rõ ở tập có tên tốt nhưng không giúp ở miền lạ.
   - Trong thiết lập thực tế, khoảng cách tới một hệ thống tốt bị chặn bởi khả năng CLIP hiểu tên và bởi các lớp vắng mặt, chứ không phải bởi bước hợp nhất tên.
4. **Đề xuất:** đóng Pilot C với kết quả âm tính có phân tích trần. Đưa "lớp chưa thấy" và "miền lạ" vào giai đoạn phát triển chính. Hướng này cần thay đổi lớn hơn bộ phân loại của FiNDR, ví dụ dùng bộ mã hoá ảnh làm chính và tên chỉ để đặt nhãn.

#### 7.4. Việc còn lại (không chặn kết luận)

- Nhờ người kiểm tra mẫu tên cây thuốc và Pl@ntNet.
- Thêm Flowers và Cars (cần adapter), nếu muốn thêm ô xác nhận.
- Thu hồi key OpenRouter đã dán vào chat. Key tự hết hạn ngày 10/12.

| Mục v3 | Nội dung |
|---|---|
| `pilot_c_v3/pilot_c_v3.json` | Protocol v3 |
| `pilot_c_v3/ket_qua/` | `<bộ>/<kịch bản>/{v1,norm,v2,v3}.json`, `report.json`, `tables.md` |
| `pilot_c_v3/phan_tich_tran/` | `oracle_discovery_merge.json`, `oracles.json` |
| `ma_nguon/pilot_c_v3*.py` | Script v3, các script đo trần, thử bộ phân loại trên dev |

### 8. Phân tích lần cuối: hướng v4, tinh chỉnh transductive có neo

#### 8.1. Khám phá

Phần này dùng 8 ô cũ, tất cả giờ được coi là dev. Script: `ma_nguon/pilot_c_v4_explore_*.py`.

- **Ý tưởng.** cACC là thước đo phân cụm, trong khi FiNDR không dùng cấu trúc của ảnh test chưa gán nhãn. Vì vậy, sau v3, tinh chỉnh các nguyên mẫu trên ảnh test (k-means cầu) và giữ một **neo** về nguyên mẫu ban đầu:
  `C_j ← chuẩn hoá(0,5·C0_j + 0,5·trung bình ảnh test gán cho j)`, lặp 10 lần.
- **Kết quả.**
  - Chênh trung bình trên 6 ô: neo 0,3 / 0,5 / 0,7 cho +4,19 / **+4,50** / +3,81, nên kết quả không phụ thuộc vào một giá trị neo may mắn.
  - Không neo, 1 bước cho +3,17; nhiều bước thì Pets tụt tới −10, vì các cụm của tên thừa trôi đi.
- **Từng ô với neo 0,5:**

  | Ô | Chênh |
  |---|---:|
  | Pets `longtail` | +1,14 |
  | Pets `longtail_missing20` | +8,42 |
  | Birds `longtail` | +4,45 |
  | Birds `longtail_missing20` | +4,81 |
  | Pl@ntNet `longtail` | +4,07 |
  | Cây thuốc `longtail` | +4,10 |

- **Lưu ý.** Giá trị neo và số bước được chọn **sau khi** xem các ô này, nên đây chỉ là thăm dò. Phương pháp cũng là **transductive**: nó dùng cả tập ảnh test chưa gán nhãn cùng lúc, và điều này phải ghi rõ khi báo cáo.

#### 8.2. Protocol v4 và tập xác nhận mới

Protocol chốt ngày 09/12 trong [pilot_c_v4/pilot_c_v4.json](../configs/pilot_c_v4.json), trước khi mở ảnh của tập mới và trước mọi request. Script: [ma_nguon/pilot_c_v4.py](../scripts/pilot_c_v4.py).

- **Tập xác nhận.** 4 ô chưa từng dùng trong Pilot C:
  - **Flowers-102**: `longtail` (372 ảnh, 102 lớp) và `longtail_missing20` (330 ảnh, 81 lớp). Test là 6.149 ảnh.
  - **Pl@ntNet, 100 loài mới** (không trùng 100 loài của v1): `longtail` (554 ảnh) và `longtail_missing20` (494 ảnh, 80 lớp). Test là 3.917 ảnh.
  - Cars bị loại, vì máy không có ảnh train ngoài 3 ảnh/lớp.
- **Tiêu chí.** Chênh cACC trung bình của v4 so với FiNDR v1 trên 4 ô mới phải ≥ +3.
- **Đã xong, không cần API:**
  - chạy lại v4 đã đóng băng trên dev, khớp đúng +4,50 (`pilot_c_v4/ket_qua_dev/`);
  - manifest và đặc trưng CLIP cho cả 2 tập mới.
- **Phần API, đã chạy 09/12, 18:45–20:30:** Qwen2.5-VL-72B qua OpenRouter (Parasail). Gồm 2 lần gọi meta, đặt tên 926 ảnh (Flowers 372, Pl@ntNet 554) và 2 lần gọi gộp tên. Chi phí **0,3721 USD**. Nhà cung cấp báo quá tải (HTTP 429) nhiều lần; script tự chờ và thử lại, không mất request nào. Log nằm ở `pilot_c_v4/log/main_log.txt`.

#### 8.3. Kết quả xác nhận: **ĐẠT**

Phần này đã được chốt trước trong protocol (sha256 `5fb6bbe5…`). Bảng đầy đủ: [pilot_c_v4/tables.md](../outputs/pilot_c_v4/tables.md) và [pilot_c_v4/report.json](../outputs/pilot_c_v4/report.json). Kết quả từng ô: `pilot_c_v4/ket_qua_xac_nhan/`.

| Ô mới | FiNDR v1 | v3 | v4 không gộp | **v4** | Chênh v4 | sACC v4 − v1 |
|---|---:|---:|---:|---:|---:|---:|
| Flowers `longtail` | 83,59 | 82,94 | 88,13 | **86,27** | +2,68 | +0,45 |
| Flowers `longtail_missing20` | 72,24 | 71,37 | 80,14 | **78,03** | +5,78 | −0,23 |
| Pl@ntNet mới `longtail` | 45,49 | 45,96 | 47,35 | **49,00** | +3,51 | −0,92 |
| Pl@ntNet mới `longtail_missing20` | 43,14 | 43,71 | 46,04 | **47,89** | +4,75 | −1,13 |
| **Trung bình** | | −0,12 | +4,30 | **+4,18** | | |

- **Tiêu chí ≥ +3 trên 4 ô mới: ĐẠT (+4,18).** Kết quả này gần với mức dev +4,50, nên phương pháp chuyển được sang dữ liệu mới chưa từng thấy.
- **Phần đóng góp chính là bước tinh chỉnh transductive có neo, không phải bước gộp tên:**
  - v3 (gộp tên + chuẩn hoá) trên ô mới chỉ đạt −0,12;
  - tinh chỉnh không gộp đạt +4,30.
- **Bước gộp tên bằng LLM gộp quá tay trên Flowers.** Nó gộp các loài khác nhau cùng chi thành một: *Iris germanica / pseudacorus*, *Primula veris / vulgaris*, *Crocus sativus / vernus*, *Echinops* với *Eryngium*… Vì vậy v4 thấp hơn bản không gộp khoảng 2 điểm trên Flowers. Trên Pl@ntNet mới, gộp tên (chủ yếu ghép tên Latin với tên thường) lại giúp thêm khoảng 1,7 điểm.
- **sACC hầu như không đổi** (từ −1,1 đến +0,5), vì tên được giữ nguyên, chỉ thay đổi cách gán ảnh vào cụm.
- **Giới hạn cần ghi khi báo cáo:**
  1. Phương pháp là **transductive**: nó cần có sẵn toàn bộ ảnh test chưa gán nhãn cùng lúc.
  2. Kết quả trên Flowers chỉ đạt +2,68 ở ô `longtail`; mức đạt dựa vào trung bình 4 ô.
  3. Cars không được xác nhận.
  4. Tên cây trong bảng chưa được người có chuyên môn kiểm tra.
- **Kết luận:** Pilot C **đạt** với v4. Bước "hợp nhất tên" theo đề bài vẫn được giữ trong phương pháp. Báo cáo nên nói rõ phần lớn mức tăng đến từ tinh chỉnh nguyên mẫu trên ảnh test, và bước gộp tên bằng LLM cần thận trọng ở mức loài trong cùng chi.


---

<!-- source: week6/README.md -->
## Tuần 6: Vá 3 lỗ hổng trước khi viết bài ICCV 2027

Bắt đầu ngày 16/12/2026. Thư mục này là **bản sao**. Bản gốc nằm ở `scripts/pilot_v4x.py`, `scripts/vlm_repeats.py`, `configs/pilot_v4x.json`, `outputs/pilot_v4x/`, `outputs/vlm_runs/*/repeat_*`, `outputs/results/*/fresh_repeat_*`.
Chạy `sh week6/sync.sh` để cập nhật bản sao. Lệnh này không sao chép ảnh và feature `.pt`.

### Ba lỗ hổng

| # | Lỗ hổng | Cách vá | Trạng thái |
|---|---|---|---|
| 1 | Chưa có bộ Dogs, trong khi bài hứa đủ 5 bộ | Tải Stanford Dogs (120 lớp, 12.000 train / 8.580 test). Chấm FiNDR ở setting Table 1 bằng tên tác giả công bố và bằng tên Qwen mới | Dữ liệu xong; đang gửi VLM |
| 2 | Cars chưa từng là ô xác nhận của v4 | 4 ô mới chưa từng dùng: Cars và Dogs, mỗi bộ có `longtail` và `longtail_missing20`. v4 giữ nguyên | Dogs xong dữ liệu; Cars đang tải tập train |
| 3 | Bước sinh tên VLM mới chạy 1 lượt | Chạy lại toàn bộ (meta + từng ảnh) thêm 2 lượt r2, r3 cho Birds và Pets | Đang gửi VLM |

### Protocol (cố định trước khi mở ảnh, `configs/pilot_v4x.json`)

- **Thiết kế đuôi dài giống hệt v4:**
  - thứ tự lớp ngẫu nhiên theo seed 20261216;
  - mỗi lớp lấy `round(20/sqrt(hạng))` ảnh, tối thiểu 2;
  - `missing20` bỏ ceil(20%) số lớp: Cars 40 lớp, Dogs 24 lớp.
- Ảnh train trùng byte với một ảnh test thì bị loại khỏi pool.
- **Phương pháp v4 giữ nguyên.** Script import trực tiếp `pilot_c_v4.py`, kèm kiểm tra hash: alpha 0,7, anchor 0,5, 10 bước.
- **Mốc chính:** chênh cACC trung bình của v4 so với FiNDR v1 trên 4 ô Cars/Dogs mới, so với ngưỡng +3.
- **Mốc Dogs Table 1:** FiNDR v1 nằm trong ±1,5 so với 58,1 cACC.
- **Tiền xử lý (đã khai báo):** ảnh dùng để bỏ phiếu và ảnh test dùng ImageNet mean/std, như `car196.py` và `dog120.py` upstream. TTA dùng CLIP mean/std.
- **Nguồn dữ liệu Cars train:** mirror HuggingFace `iharabukhouski/stanford_cars`, vì trang Stanford đã chết. Ảnh test của mirror trùng byte với bản gốc trên máy. Nhãn train lấy từ devkit gốc.

### Nhật ký

**16/12 01:00–01:10**
- Tải Dogs từ trang chính thức. Tải Cars train từ mirror; HuggingFace trả 429 ở khoảng 5.400/8.144 ảnh, đã tải tiếp có thử lại.
- Dựng manifest Dogs: `longtail` 408 ảnh / 120 lớp; `missing20` 360 ảnh / 96 lớp; `b3` có 360 ảnh tác giả công bố, **tất cả thuộc tập train, không trùng test**, nên so được với Table 1.
- Metadata VLM nhận được:
  - Dogs `b3` và `lt`: dog / breed.
  - Birds r2 và r3: bird / species.
  - **Pets r2 và r3: animal / species, giống hệt r1.** Lỗi metadata của Pets lặp lại ổn định, không phải ngẫu nhiên.
- Tốc độ gửi khoảng 8 request mỗi phút cho mỗi luồng, chưa gặp 429 từ OpenRouter. Dự kiến khoảng 2.760 request, 0,6–0,8 USD.

### Kết quả

Chưa có. Sẽ điền khi chạy xong, gồm các bảng `pilot_v4x/ket_qua/tables.md` và `lap_vlm/ket_qua/vlm_repeats_tables.md`.

**16/12 ~01:13, kết quả sớm Dogs (setting Table 1, tên tác giả công bố, 10 seed, chưa có ablation v4)**

| | cACC | sACC | Table 1 | Lệch cACC |
|---|---:|---:|---:|---:|
| CLIP B/16 với tên đúng | 56,88 | | 56,9 | **−0,02** |
| FiNDR v1, tên công bố (141 tên ứng viên → 120 tên được chọn) | 56,18 | 69,42 | 58,1 / 71,0 | **−1,92 (ngoài ±1,5)** |

- Dòng CLIP khớp Table 1, nên dữ liệu test và tiền xử lý ImageNet là đúng.
- Phần lệch của FiNDR nằm ở bước khám phá hoặc phân loại, không nằm ở dữ liệu.
- Ghi chú kỹ thuật: sau khi cố định protocol, `pilot_v4x.py` được sửa một chỗ duy nhất: `import` bỏ qua ô chưa có manifest (trước đó lỗi khi Cars chưa tải xong). Phần chấm điểm không đổi. Vì vậy script in cảnh báo hash.

**16/12 ~01:15, Dogs `b3_published` đủ các biến thể (khám phá, ô cân bằng, không phải ô chính)**
- Lượt gộp tên: 141 tên → 2 nhóm. Cars tên công bố: 489 tên → 132 nhóm, có thể gộp quá tay giữa các đời xe; cần kiểm tra khi chấm.

| Biến thể | cACC | sACC |
|---|---:|---:|
| FiNDR v1 | 56,18 | 69,42 |
| v3 (gộp + chuẩn hoá hàng) | **59,40** | 70,98 |
| v4 không gộp | 56,42 | 69,32 |
| v4 | 56,44 | 69,28 |

- Trên ô cân bằng này, bước tinh chỉnh transductive gần như không thêm gì: +0,26.
- Phần tăng lại nằm ở v3, với +3,22.
- Điều này ngược với các ô đuôi dài. Cần đối chiếu khi có 4 ô chính.

**16/12 ~01:30, Dogs xong toàn bộ (10 seed mỗi ô)**

| Ô | Loại | FiNDR v1 | v3 | v4 không gộp | v4 | Chênh v4 |
|---|---|---:|---:|---:|---:|---:|
| Dogs `longtail` | **ô chính** | 57,28 | 58,78 | 54,55 | 55,30 | **−1,98** |
| Dogs `longtail_missing20` | **ô chính** | 49,97 | 50,80 | 48,72 | 48,96 | **−1,01** |
| Dogs `b3_published` | Table 1, tên công bố | 56,18 | 59,40 | 56,42 | 56,44 | +0,26 |
| Dogs `b3_fresh` | Table 1, tên Qwen mới | **58,07** | 60,35 | 58,38 | 58,51 | +0,44 |

- **Tái lập Dogs bằng tên mới ĐẠT:** 58,07 so với 58,1 trong Table 1, lệch −0,03. Tên tác giả công bố lại cho 56,18, lệch −1,92.
- **v4 KHÔNG tổng quát sang Dogs.** Trên 2 ô đuôi dài của Dogs, phần tinh chỉnh transductive làm **giảm** điểm (refine_nomerge −2,7 và −1,3 so với v1). Bước gộp tên + chuẩn hoá hàng (v3) vẫn dương: +1,50 và +0,83.
- Phải chờ Cars mới tính được mốc chính trên 4 ô. Nhưng với Dogs −1,5 trung bình, Cars sẽ phải đạt khoảng +7,5 thì mới bù được.

**16/12 ~01:30, Birds improvement v2 (discovery sạch, tên Qwen mới; so được với Table 1)**

| Cấu hình (chọn trên validation, khoá trước test) | v1 (published holdout) | **v2 (sạch)** | Mốc của v2 (`birds/fresh`) |
|---|---:|---:|---:|
| B16 tốt nhất | 57,42 | **58,75** (+0,67) | 58,08 |
| Tổng thể (L14) | 63,46 | **64,37** (+6,29) | 58,08 |
| Chuyển từ Pets, B16 | 56,93 | 57,55 (−0,53) | |
| Chuyển từ Pets, tổng thể | 61,86 | 63,17 (+5,09) | |

- Cấu hình tổng thể được chọn là `L14_clip_raw_all_dot_a0.7`: dùng encoder L/14 cho cả bước phân loại test, thay cho B/16.
- Phần tăng lớn chủ yếu đến từ việc đổi encoder. Nếu giữ B/16 như bài gốc thì chỉ tăng +0,67.
- So với Table 1 (58,8): v2 tổng thể đạt 64,37, tức +5,57 cACC; sACC 79,33 so với 76,9.

**Lặp VLM, Birds r2:** cACC 57,78 / sACC 75,71 (r1: 58,08). Chờ r3 và Pets.

**16/12 ~01:40, Cars với tên tác giả công bố (manifest Pilot B, 3 ảnh/lớp; khám phá)**

| | cACC | sACC | Table 1 |
|---|---:|---:|---:|
| CLIP B/16 với tên đúng | 63,23 | | 63,1 |
| FiNDR v1 | **56,66** | 83,51 | 56,1 / 64,4 |
| v3 | 59,25 | 83,76 | |
| v4 không gộp | 57,55 | 84,34 | |
| v4 | 59,87 (+3,21) | 84,06 | |

- **cACC của Cars tái lập được:** lệch +0,56 so với Table 1. Dòng CLIP cũng khớp.
- sACC ở đây cao hơn Table 1 rất nhiều (83,5 so với 64,4). Nhiều khả năng là do nhãn test lấy từ devkit đúng, như Pilot B, liên quan đến lỗi nhãn `car196.py` phát hiện ở tuần 3. Chưa kiểm chứng riêng, nên **không** so trực tiếp với cột sACC của Table 1.
- Lượt gộp tên trên tên công bố của Cars (132 nhóm) không làm hại điểm: v3 tăng +2,59.

**16/12 ~01:45, Cars đuôi dài xong. MỐC CHÍNH v4x: KHÔNG ĐẠT**

| Ô chính | FiNDR v1 | v3 | v4 không gộp | v4 | Chênh v4 |
|---|---:|---:|---:|---:|---:|
| Cars `longtail` | 55,88 | 54,92 | 59,11 | 56,75 | +0,87 |
| Cars `longtail_missing20` | 49,28 | 48,85 | 52,45 | 51,35 | +2,07 |
| Dogs `longtail` | 57,28 | 58,78 | 54,55 | 55,30 | −1,97 |
| Dogs `longtail_missing20` | 49,97 | 50,80 | 48,72 | 48,96 | −1,02 |
| **Trung bình chênh** | | +0,23 | +0,60 | **−0,01** | ngưỡng +3 → **KHÔNG ĐẠT** |

**Cách đọc:**
- v4 đạt trên Flowers và PlantNet-2 (+4,18, tuần 5), nhưng **không lặp lại trên Cars/Dogs**. Không thể báo cáo v4 như một phương pháp tổng quát.
- Hai thành phần đi ngược nhau theo miền:
  - **Tinh chỉnh transductive:** giúp Cars (+3,2 khi không gộp) nhưng hại Dogs (−2,7 / −1,3).
  - **Gộp tên bằng LLM:**
    - hại Cars đuôi dài: 251 tên → 29 nhóm, v4 thấp hơn v4-không-gộp 1,1–2,4 điểm;
    - giúp Dogs và Cars ở ô cân bằng.
- Giả thuyết cần kiểm tra:
  - Dogs là tập con của ImageNet, CLIP đã tách tốt, nên kéo prototype về phía cụm test làm nhoè các giống gần nhau.
  - Với Cars, LLM gộp các đời xe khác nhau của cùng một model.

**Tái lập Table 1 (FiNDR v1, 3 ảnh/lớp):**

| Bộ | Kết quả | So với Table 1 | Đánh giá |
|---|---:|---:|---|
| Dogs, tên mới | 58,07 | 58,1 | ĐẠT (−0,03) |
| Dogs, tên công bố | 56,18 | 58,1 | lệch −1,92 |
| Cars, tên công bố | 56,66 | 56,1 | ĐẠT (+0,56) |

Hai dòng CLIP với tên đúng đều khớp Table 1: Dogs 56,88, Cars 63,23.

**Chi phí API v4x:** 0,533 USD cho 1.336 lượt gọi.

**16/12 ~02:00, lặp VLM xong (lỗ hổng 3)**: toàn bộ quy trình đặt tên chạy lại 3 lượt; mỗi lượt chấm 10 seed

| Bộ | r1 | r2 | r3 | Trung bình ± SD giữa lượt | Table 1 | Số lượt trong ±1,5 |
|---|---:|---:|---:|---:|---:|---|
| Birds | 58,08 | 57,78 | 58,18 | **58,01 ± 0,21** | 58,8 | 3/3 |
| Pets (metadata tự sinh) | 79,34 | 81,64 | 80,22 | **80,40 ± 1,16** | 86,5 | 0/3 |

- **Birds:** biến thiên do VLM rất nhỏ (SD 0,21). Kết luận tái lập Birds vững.
- **Pets:** cả 3 lượt đều ra metadata `animal / species`.
  - FiNDR theo đúng mã gốc **không tái lập được Pets ở cả 3 lượt** (thấp hơn Table 1 từ 4,9 đến 7,2 điểm).
  - Biến thiên giữa các lượt (SD 1,16) nhỏ hơn rất nhiều so với khoảng cách tới Table 1 (6,1).
- Bảng gốc: `lap_vlm/ket_qua/vlm_repeats_tables.md`.

**16/12 ~02:05, cải tiến có giám sát trên Dogs** (`pilot_a/improve_v4x.py`; lưới giống Pets, 160 cấu hình; validation 10 ảnh/lớp lấy từ train; chọn và khoá trước khi chấm test)

| Cấu hình (test, 10 seed) | cACC | sACC |
|---|---:|---:|
| Mốc FiNDR v1 (`B16_legacy_raw_voted_dot_a0.7`) | 58,12 | 70,41 |
| B16 tốt nhất (`B16_clip_ensemble_all_dot_a0.9`) | **66,88** (+8,76) | 75,73 |
| Tổng thể (`L14_clip_ensemble_voted_cos_a1.0`) | **73,85** (+15,73) | 79,98 |
| Chuyển từ Pets, B16 | 62,51 | 72,70 |
| Chuyển từ Pets, tổng thể | 69,28 | 76,84 |
| Chuyển từ Birds v2, tổng thể | 66,78 | 75,11 |

Phân rã phần tăng (cACC trên validation, đi từ mốc 56,95):

| Thay đổi | cACC | Chênh |
|---|---:|---:|
| đổi sang chuẩn hoá CLIP | 57,03 | ~0 |
| thêm tổ hợp 3 câu nhắc | 61,16 | +4,1 |
| giữ mọi tên + alpha 0,9 | 66,13 | +5,0 |
| đổi encoder sang L/14 (cùng cấu hình mốc) | 64,86 | +7,9 so với mốc |

- Cấu hình tổng thể có alpha 1,0: chỉ dùng prototype chữ. Thực chất đây là CLIP L/14 zero-shot trên các tên FiNDR tìm được.
- Ý nghĩa: trên Dogs, phần ảnh trong prototype và bước chọn tên theo phiếu lại **kéo điểm xuống**.

**16/12 ~02:10, cải tiến có giám sát trên Cars** (tên tác giả công bố, manifest Pilot B)

| Cấu hình (test, 10 seed) | cACC | sACC |
|---|---:|---:|
| Mốc FiNDR v1 | 56,59 | 83,52 |
| B16 tốt nhất (`B16_clip_ensemble_all_dot_a0.9`) | 58,30 (+1,71) | 84,63 |
| Tổng thể (`L14_clip_ensemble_all_dot_a0.9`) | **66,42** (+9,83) | 87,00 |
| Chuyển từ Pets, B16 | 57,04 | 84,02 |
| Chuyển từ Pets, tổng thể | 63,23 | 86,60 |
| Chuyển từ Birds v2, tổng thể | 64,76 | 86,20 |

**Tổng kết phụ lục cải tiến có giám sát (5 bộ, cACC test):**

| Bộ | Mốc | B16 tốt nhất | Tổng thể (L/14) |
|---|---:|---:|---:|
| Pets | 85,03 | 88,28 | 89,86 |
| Birds (sạch) | 58,08 | 58,75 | 64,37 |
| Dogs | 58,12 | 66,88 | 73,85 |
| Cars | 56,59 | 58,30 | 66,42 |
| Flowers | 80,52 | 86,03 | 90,38 |

Cách chọn cấu hình giống nhau ở cả 4 bộ, và đều được khoá trên validation trước khi chấm test. Riêng B/16, mức tăng rất khác nhau giữa các bộ: từ +0,7 đến +8,8.

### Đợt 16/12: hoàn tất

Ba lỗ hổng đã được vá:
1. Dogs đã có và tái lập được.
2. Cars/Dogs đã xác nhận v4. Kết quả là **v4 không đạt**.
3. Đã có số đo biến thiên VLM.

Ngoài ra, Birds improvement v2 cũng đã xong. Toàn bộ chi phí API của đợt là khoảng 0,9 USD; xem `lap_vlm/ket_qua` và `pilot_v4x/ket_qua/report.json`.

**16/12 ~02:40, cải tiến có giám sát trên Flowers** (`pilot_a/improve_flowers.py`; dùng lại nguyên code `improve_v4x`; protocol `configs/improve_flowers.json`; tên tác giả công bố; manifest Pilot B)

| Cấu hình (test, 10 seed) | cACC | sACC |
|---|---:|---:|
| Mốc FiNDR v1 (khớp Pilot B 80,51) | 80,52 | 56,65 |
| B16 tốt nhất (`B16_legacy_ensemble_all_cos_a0.5`) | **86,03** (+5,51) | 59,49 |
| Tổng thể (`L14_clip_ensemble_all_dot_a0.7`) | **90,38** (+9,86) | 59,83 |
| Chuyển từ Pets, B16 | 78,20 | 55,13 |
| Chuyển từ Pets, tổng thể | 82,26 | 56,93 |
| Chuyển từ Birds v2, tổng thể | 86,69 | 58,31 |

- Phụ lục cải tiến có giám sát giờ đã đủ 5 bộ.
- Tổ hợp câu nhắc và giữ mọi tên giúp cả 5 bộ.
- Cấu hình chuyển nguyên từ Pets sang lại **hại** Flowers (−2,3 với B16). Cấu hình phải chọn riêng cho từng bộ.

**16/12 ~02:50, hình và bản thảo**
- `paper/make_figures.py` tạo 4 hình (PDF + PNG) từ file kết quả, không gõ tay số nào:
  - `fig_settings`: cACC của FiNDR ở 3 thiết lập discovery;
  - `fig_metric_gap`: khoảng cách CLIP − FiNDR theo 4 thước đo tên;
  - `fig_v4_cells`: chênh của v4 trên 8 ô xác nhận;
  - `fig_repeats`: 3 lượt chạy lại so với Table 1.
- matplotlib được cài riêng vào `paper/.figlib`, để không đụng vào `.venv` đã khoá.
- `paper/main.tex`: bản thảo tiếng Anh, khoảng 6 trang, theo hướng A.
  - Bố cục: tái lập; đo tên; discovery thực tế + nghiên cứu âm tính; phụ lục có giám sát; hạn chế.
  - Số trong bài khớp với week6 và TONG_HOP.
  - **Chưa biên dịch ra PDF trên máy**: lệnh chạy Tectonic vừa tải về bị chặn. Có thể biên dịch trên Overleaf, hoặc cho phép chạy Tectonic.
- Cần bổ sung trước khi nộp:
  - khuôn ICCV 2027 chính thức;
  - trích dẫn đầy đủ cho E-FineR và Viet Medi Species (đang đánh dấu màu cam).
- Bản sao: `week6/ban_thao/`.

**16/12, hoàn thiện bản thảo**
- Khuôn: lấy `cvpr.sty` và `ieeenat_fullname.bst` từ github.com/cvpr-org/author-kit (nhánh `cvpr2027`), đặt `\confName{ICCV}`, `\confYear{2027}`, bản review ẩn danh. Khuôn ICCV 2027 chính thức chưa phát hành; khi có thì chỉ cần thay file `.sty`.
- Đã bỏ `\eg`/`\etal` tự định nghĩa vì khuôn đã có. Bản cũ (article) lưu ở `paper/main_article_backup.tex`.
- Trích dẫn chuyển sang BibTeX (`paper/main.bib`):
  - E-FineR: Demidov, Zaheer, Thawakar, Khan, Khan. ICCVW 2025, tr. 4275–4284.
  - Viet Medi Species 2026: Tran và cs. WWW Companion '26, tr. 258–265, DOI 10.1145/3774905.3795608; dữ liệu DOI 10.34740/KAGGLE/DSV/19337728.
  - Thêm CLIP, Qwen2.5-VL, Sentence-BERT, CUB, Stanford Cars, Stanford Dogs, Flowers-102, Oxford Pets.
  - Một số mục ghi "and others" cho tác giả; nên kiểm lại danh sách tác giả đầy đủ trước khi nộp.
- PDF: biên dịch bằng `paper/.tools/tectonic.exe -X compile main.tex` (tự chạy BibTeX), hoặc tải thư mục `paper/` (trừ `.figlib`, `.tools`) lên Overleaf.
- 16/12 ~03:00: đã biên dịch được `paper/main.pdf` (6 trang: 4,5 trang nội dung + tài liệu tham khảo, 0 tham chiếu lỗi). Đã xem từng trang và sửa Bảng 2 (tràn sang cột phải) cùng chữ hoa trong 2 mục tham khảo; đã biên dịch lại và xem lại, Bảng 2 nằm gọn trong cột. Còn 3 cảnh báo bảng rộng hơn cột 8–11pt (Bảng 1, 2, 3), nhìn không thấy lỗi.
- 16/12: thêm tác giả Đông Đức Nguyên; Lê Như Quỳnh; Đặng Văn Chiến, viết kiểu quốc tế **Duc Nguyen Dong, Nhu Quynh Le, Van Chien Dang** (tên trước, họ sau, không dấu). Bản review (`main.tex`) vẫn ẩn danh theo luật ICCV, tên chỉ hiện ở bản camera-ready (`paper/main_final.tex`, dùng `[final]`). Còn thiếu đơn vị công tác và email.

**16/12, hồ sơ nộp Vòng 2 (Chung khảo) — hạn 23:59 17/12/2026**
- Nguồn ở `chung_khao/`, file nộp ở `chung_khao/out/` (bản sao: `week6/nop_chung_khao/`):
  - `Progress_Report.pdf` (BCTD, bắt buộc): 10 trang, tiếng Anh, A4, chữ Times 12, giãn dòng 1,5, trích dẫn IEEE; mọi hình và bảng có số, tiêu đề và nguồn.
  - `Slides.pdf` (SLIDE, bắt buộc): 9 slide 16:9 cho 5–7 phút.
  - Minh chứng (không bắt buộc): `Evidence_Links.pdf`, `Paper_Draft.pdf`, `code_results.zip` (705 file, 6,6 MB; đã quét không có khóa API hay email).
- `Evidence_Links.pdf` còn 2 chỗ TODO (link GitHub, Google Drive): sửa `LINKS` trong `chung_khao/make_evidence.py` rồi chạy lại.

**16/12, gói GitHub**
- `github_release/` sắp xếp lại theo chủ đề, không chia theo tuần, không trùng lặp: 1.067 file, 76 MB (`scripts/make_github_release.py`). Ghi chú các tuần gộp thành `docs/lab_notebook_vi.md`, ghi chú theo phần nằm ở `docs/1_reproduction` … `docs/5_ai_checks`, log ở `outputs/logs/`; 107 link Markdown đều trỏ đúng. Không có ảnh, dữ liệu, trọng số, `*.pt`, `upstream/`, zip, trang bài gốc; đã quét không có khóa API hay email cá nhân.

**16/12, slide Vòng 2 làm lại**
- Thông tin cuộc thi lấy từ thể lệ chính thức (cie.ptit.edu.vn): NEXUS 2026 – Student Research & Innovation Forum, Trung tâm Đào tạo Quốc tế, PTIT; đề tài thuộc Bảng A (Research Track), định hướng "Artificial Intelligence, Generative AI and Machine Learning Applications". Chung kết 20/12/2026.
- `Slides.pdf` 12 slide, sắp theo tiêu chí chấm Vòng 2 Bảng A; thêm tên cuộc thi, trường, sơ đồ pipeline, ô "Finding" mỗi slide kết quả, nguồn dưới mỗi hình, tài liệu tham khảo.
- `Progress_Report.pdf`: thêm cuộc thi và trường ở trang đầu; sửa kế hoạch theo ngày Chung kết 20/12 (trước ghi Tuần 1–6); đánh dấu đã công khai mã trên GitHub.
- Thể lệ còn yêu cầu nộp Research Log và AI Usage Declaration ở Vòng 2.

**16/12, minh chứng và logo**
- `code_results.zip` thay bằng `Code_and_Results.zip` (9,1 MB, 1.044 file), sắp theo loại minh chứng: `01_paper`, `02_preregistered_protocols`, `03_data` (danh sách ảnh theo `<bộ dữ liệu>/<thiết lập>.json`), `04_results` (mỗi câu hỏi RQ1–RQ4 một thư mục), `05_research_log`, `06_source_code`; có README tiếng Anh giải thích tên. Dựng bằng `chung_khao/make_evidence.py` từ `github_release/`.
- Logo PTIT tải từ ptit.edu.vn (`chung_khao/logos/`): thêm vào slide (trang bìa, chân trang) và trang đầu báo cáo; ghi "PTIT, Hanoi, Vietnam".
- 16/12: mốc mới trên hệ thống: đóng nộp hồ sơ Chung khảo 23:59 17/12; **thuyết trình Chung khảo 08:00–12:00 20/12**; công bố đội vào Chung kết 21–23/12; ngày Chung kết chưa có. Đã sửa kế hoạch trong báo cáo (mục 6) và slide 11 (trước ghi nhầm Chung kết 20/12).

**17/12, kiểm chứng độc lập Pilot C v4** (`week6/kiem_tra_v4/verify_v4.py`, kết quả `verify_out.json`)
- Tính lại từ feature đã lưu: v1 và v4 khớp `outputs/pilot_c_v4/*.json` tới 0,01 trên cả 4 ô mới và 6 ô dev. Theo từng seed, v4 − v1 luôn dương (thấp nhất +2,46 / +5,22 / +3,14 / +4,08), sd 0,14–0,36.
- Protocol vẫn nguyên: hash script khớp, protocol cố định lúc 17:22 ngày 09/12, trước khi tạo manifest, feature, gọi API và chấm điểm. Không có ảnh trùng giữa discovery và test; 100 loài PlantNet-2 không trùng loài nào của plantnet v1 (chỉ trùng 21 chi).
- Không phụ thuộc mạnh vào tham số: số bước 5/10/20 chênh ≤ 0,3; anchor 0,3 thậm chí tốt hơn 0,5 trên ô mới.
- Hạn chế: (1) cả 4 ô "mới" thực chất chỉ là 2 bộ dữ liệu, cùng miền thực vật/hoa, và missing20 dùng chung tập test và câu trả lời VLM; (2) đổ một lần VLM, nên 10 seed không đo được phương sai do đặt tên; (3) baseline v1 không transductive. k-means trên ảnh test, không dùng tên, với K đúng: PlantNet-2 47,3 (v4 49,0/47,9); vnmed dev 34,5 > v4 32,7; (4) Cars/Dogs không đạt (−0,01), trung bình 8 ô mới ≈ +2,1 < +3.
- Kết luận: số liệu đúng và tái lập được. Chỉ được báo cáo là "đạt trên Flowers + PlantNet-2, phương pháp transductive", không báo cáo là phương pháp tổng quát.

**17/12, Pilot C v5: mục tiêu "không ô nào âm"** (`scripts/pilot_c_v5.py`, protocol `configs/pilot_c_v5.json`, kết quả `outputs/pilot_c_v5/`)
- Thăm dò trên cả 19 ô đã thấy (8 dev, 4 ô mới của v4, 7 ô v4x; tất cả giờ đều là dev). Các cách đã thử, đều không dùng nhãn:
  - anchor 0,6–0,8;
  - co rút theo cỡ cụm n/(n+τ);
  - lọc theo margin;
  - refine mềm;
  - ensemble C0 + C;
  - trust region theo tỉ lệ đổi dự đoán;
  - gộp tên: không gộp, chỉ gộp từ vựng, gộp bằng LLM.
- Chỉ có **anchor 0,7 + gộp LLM** giữ mọi ô ≥ 0. Chạy qua pipeline chính thức trên 19 ô: **trung bình +2,99, thấp nhất +0,87 (Dogs missing20), 0 ô âm**. So với v4 (+2,95, thấp nhất −1,97), trung bình gần như giữ nguyên, còn ô tệ nhất tăng khoảng 2,9 điểm; đổi lại Flowers/PlantNet mất 1–2 điểm. Co rút và lọc margin làm Dogs tụt tới −18.
- sACC v5 − v1 vẫn âm trên vnmed (−0,7/−1,0) và PlantNet-2 (−0,5/−0,8). Mục tiêu đặt trên cACC.
- Vì anchor được chọn sau khi xem 19 ô, cần xác nhận trên dữ liệu mới. Protocol cố định lúc 17/12 ~16:5x, trước khi mở ảnh:
  - FGVC-Aircraft (100 lớp, test 3.333);
  - Food-101 (101 lớp, test 50 ảnh/lớp = 5.050);
  - mỗi bộ có `longtail` và `longtail_missing20`;
  - mốc chính: **cả 4 ô mới đều có chênh v5 − v1 ≥ 0**.
  - Phụ (stress test): Dogs đuôi dài với câu trả lời VLM mới (`dogs_r2`).
- Đã xong manifest và feature. **Còn thiếu: gọi VLM** (3 meta + 1.146 ảnh + 3 merge, ước tính ~0,45 USD), cần OPENROUTER_API_KEY.

**17/12 ~18:30, Pilot C v5 xác nhận trên dữ liệu mới: ĐẠT** (`outputs/pilot_c_v5/tables.md`)

| Ô | FiNDR v1 | v4 | **v5** | Chênh v5 | sACC v5 − v1 |
|---|---:|---:|---:|---:|---:|
| aircraft/longtail (chính) | 30,56 | 31,26 | **31,49** | +0,94 | −0,41 |
| aircraft/longtail_missing20 (chính) | 28,65 | 29,34 | **29,28** | +0,64 | −0,66 |
| food/longtail (chính) | 71,78 | 75,20 | **76,46** | +4,68 | +0,95 |
| food/longtail_missing20 (chính) | 64,13 | 72,39 | **70,89** | +6,76 | +1,36 |
| dogs_r2/longtail (phụ, tên VLM mới) | 57,03 | 55,01 | **58,44** | +1,41 | +0,43 |
| dogs_r2/longtail_missing20 (phụ) | 49,01 | 47,83 | **49,67** | +0,66 | +0,29 |

- Mốc chính (cả 4 ô mới ≥ 0): **ĐẠT**, trung bình +3,25.
- Theo từng seed, không seed nào âm. Seed thấp nhất của Aircraft missing20 chỉ +0,09, nên trên Aircraft biên an toàn rất mỏng.
- Dogs với tên VLM mới: v4 lại âm (−2,0/−1,2), còn v5 dương (+1,41/+0,66). Điều này khớp với lý do chọn anchor 0,7.
- Hạn chế:
  - sACC trên Aircraft hơi âm.
  - Trên Aircraft, gộp tên LLM làm giảm điểm (v5_nomerge cao hơn v5 0,5–1,6).
  - Trên Food missing20, v5 thấp hơn v4 1,5 điểm.
  - Phương pháp vẫn là transductive.
- Sai khác so với protocol (đã khai báo): 1 ảnh Food (`peking_duck/388951`) có `class_name` rỗng sau 3 lần gọi. Ảnh này được giữ thành bản ghi lỗi, không có tên, giống cách upstream xử lý lời gọi lỗi; xem `parse_audit.json`.
- Chi phí API v5: 0,546 USD.

**17/12 ~17:50, cập nhật hồ sơ nộp Vòng 2 với v5**
- `Progress_Report.pdf` (10 trang):
  - tóm tắt, bảng mục tiêu, bảng dữ liệu (thêm Aircraft và Food-101), tiến độ ngày 17/12, mục RQ4 (bảng v1–v5), đóng góp, kết luận, hạn chế, kế hoạch;
  - thêm mục **"Why a strong anchor is safe"**: chặn góc lệch ∠(c, c0) ≤ arcsin((1−a)/a), bằng 25,4° với a = 0,7, và bảng chẩn đoán theo bộ dữ liệu;
  - kết quả chẩn đoán: mức lợi của v4 tương quan với độ khớp giữa cụm ảnh và lớp (r = 0,91). Riêng Dogs, cụm ảnh kém hơn bộ phân loại văn bản 31 điểm (`outputs/pilot_c_v5/analysis/why_anchor.json`).
- `Slides.pdf` (13 slide): slide RQ4 làm lại theo v5, thêm slide lý giải anchor.
- Giảng viên hướng dẫn Thi Thuy Quynh Dao (Đào Thị Thúy Quỳnh) được thêm vào báo cáo, slide, README, Evidence_Links và lời cảm ơn trong `paper/main_final.tex`. Tóm tắt của bài báo cũng được cập nhật theo v5.
- Đã dựng lại `github_release/`, `Code_and_Results.zip` và `Evidence_Links.pdf`.
- `github_release/.git` không còn, và repo GitHub `vocab-free-fgvr-audit` hiện không tồn tại. Đã `git init` lại (nhánh main, remote origin trỏ tới URL đó) nhưng chưa commit.

### 17/12 (tối) — v6: so sánh đầy đủ + xác nhận mới

- `scripts/study_cells.py` (49 ô), `study_methods.py` (v4/v5, k-means, TransCLIP tự cài lại), `study_score.py` (10 seed B/16, 3 seed L/14), `study_report.py` → `outputs/study/tables.md`, `report.json`, `paper/figures/fig_v6_cells.*`.
- Thăm dò trên 33 ô: TransCLIP (mặc định) thắng v5 trên 32/33 → đóng băng `configs/pilot_c_v6.json` (v6 = tên FiNDR + gộp v2 + v3 + TransCLIP) TRƯỚC khi mở ảnh Viet Medi bộ 2 (100 loài mới, không trùng v1) và DTD (split 1).
- API: 3.604 lượt, ~US$1,63 (vnmed2, dtd, aircraft r2/r3, food r2/r3, dogs r3, cars/flowers balanced lần đầu, 17 lượt gộp). Lỗi 402 cuối cùng → có thể đã hết tín dụng.
- **Kết quả chính: v6 ĐẠT** — vnmed2 +4.56/+3.94, DTD +3.65/+6.17, TB +4.58, mọi seed dương (thấp nhất +3.24).
- 49 ô B/16: v6 dương 48/49; ô hỏng duy nhất pets/balanced_fresh_run1 (−73.9) do LLM gộp 46 giống vào "cat"/"dog". v6 không gộp: 49/49 dương (B/16 và L/14). Guard >8 tên (hậu kiểm, chưa xác nhận) sửa ô này nhưng L/14 còn 2 ô Cars âm do gộp đời xe.
- k-means kém FiNDR trên 41/49 ô; r(k-means−v3, v4−v3)=0.76.
- Cập nhật báo cáo (10 tr), slide (13), abstract bài báo; repo sạch dựng lại vào `vocab-free-fgvr-audit/`.

### 17/12 (khuya) — viết lại bài báo theo v6

- `paper/main_final.tex` và `main.tex` (bản ẩn danh): viết lại mục 6.1 thành 6 cách sửa (Bảng 2 thêm v5/v6), thêm Bảng 3 (49 ô, B/16 và L/14), Hình 4 `figures/fig_v6_cells_paper.pdf` (bản gọn 7 in cho figure*), đoạn "LLM merge is the weak step" (khuyến nghị v6 không gộp, ghi rõ là hậu kiểm), cận trôi (1); cập nhật đóng góp, dữ liệu (Aircraft, Food-101, DTD, Viet Medi 2), chi phí (~US$5), thảo luận, hạn chế, kết luận. 7 trang gồm tham khảo; không còn overfull. Sao lưu: `week6/ban_thao/main*_backup_1712_v5.tex`.
- `scripts/study_report.py`: hình v6 thêm chấm "v6 w/o merge", nhãn nhóm không còn chồng nhau, chú thích ô −74; sinh thêm bản gọn cho bài báo. Slide 10 dựng lại.
- `TONG_HOP_CONG_VIEC.md` (mục 1.15) và `week6/DAN_Y_BAI.md` cập nhật theo câu chuyện v6.
