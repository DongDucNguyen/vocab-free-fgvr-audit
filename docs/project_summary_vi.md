# Tổng hợp công việc dự án P04 FiNDR

Cập nhật: 17/12/2026 (mục 1.15: v5, so sánh 49 ô, v6 **ĐẠT**, bài báo viết lại theo v6; xem `PROGRESS.md`). Trước đó: 16/12/2026 (mục 1.14: Dogs, xác nhận v4 trên Cars/Dogs **không đạt**, lặp VLM, cải tiến Birds v2/Dogs/Cars; chọn hướng bài A, xem [week6/](lab_notebook_vi.md)). Trước đó: 09/12/2026 (Pilot C v2–v4, mục 1.12–1.13). Trước đó: 06/12/2026 (Pilot A với tên VLM mới, mục 1.9; Pilot C, mục 1.10–1.11). Trước đó: 29/11/2026 (kết quả duyệt, mục 1.8). Tổng hợp từ [README.md](setup_and_commands_vi.md), [docs/](.), [week2/README.md](lab_notebook_vi.md), [week3/README.md](lab_notebook_vi.md), [week4/README.md](lab_notebook_vi.md), [week3/NHAT_KY.md](lab_notebook_vi.md) và [experiments/local_vlm/](../experiments/local_vlm/README.md).

**Tóm tắt:** Mọi việc làm được trên máy, không cần API, đã xong: tái lập local, kiểm toán tên, cải tiến classifier, Pilot B (đồng nghĩa và chấm lại 4 phương pháp), Pilot C mô phỏng offline. Ngày 06/12 đã chạy Pilot A với tên VLM mới qua API: 824 request, tổng chi phí 0,19 USD. Birds đạt tiêu chí ±1,5. Pets chỉ đạt khi dùng metadata thủ công của upstream (mục 1.9). Pilot C bản thật v1 đã chạy trên Pets và Birds: 0,31 USD (mục 1.10). Phần cây thuốc Việt Nam đã bắt đầu. Các việc còn lại đang chờ **người duyệt có chuyên môn**, **quyết định của bạn**, hoặc là thí nghiệm mới (phương pháp mới cho Pilot C).

---

## Phần 1. Các việc đã làm

### 1.1. Chuẩn bị và phân tích trước tái lập (10/11)

- Đọc bài arXiv v1 và mã FiNDR chính thức (commit `93ca20b`), ghi các chỗ bài và mã khác nhau trong [docs/PILOT_A_ANALYSIS.md](1_reproduction/analysis_vi.md). Ví dụ: sACC trong mã là cosine Sentence-BERT chứ không phải tỷ lệ tên đúng; 10 lượt đánh giá dùng lại cùng một JSON tên.
- Dựng môi trường `.venv` trên Windows. Tải dữ liệu Birds (CUB), Pets, Flowers, Cars và trọng số CLIP B/16, L/14, all-mpnet-base-v2. Mọi file đều có MD5/SHA256 và provenance.
- **Phát hiện:** cả 600 ảnh Birds trong JSON tác giả công bố đều thuộc tập test chính thức của CUB. Đã tạo tập Birds sạch: 600 ảnh lấy từ train (3 ảnh/lớp), giữ đủ 5.794 ảnh test.

### 1.2. Pilot A: replay tên tác giả công bố (10/11)

| Thí nghiệm | cACC | sACC | Ghi chú |
|---|---:|---:|---|
| Pets, tên Qwen công bố | 85,03 ± 0,27 | 83,63 ± 0,09 | Lệch 1,47 so với Table 1 (86,5), vẫn trong ngưỡng ±1,5 nhưng sát biên |
| Birds, test đã loại 600 ảnh discovery | 57,70 ± 0,20 | 76,57 ± 0,09 | Chỉ để chẩn đoán, không dùng so với Table 1 |
| CLIP tên đúng trên Pets | 81,66 | 87,80 | Khớp bài (81,7 / 87,8) |

- Chạy hàm classifier gốc qua AST: classifier sai khác 0, dự đoán trùng 100% trên 3.669 ảnh Pets.
- Kiểm tra 36 file đặc trưng. Đặc trưng cho Birds sạch đã trích xong, sẵn sàng khi có tên VLM mới.
- Đã viết phần nối VLM (`pilot_a/vlm_boundary.py`): plan, build-main, import. Có 2 meta job và 711 main job đang chờ.

### 1.3. Cải tiến classifier trên Pets (13/11)

- Đăng ký trước 160 cấu hình, chọn trên 740 ảnh validation, khóa cấu hình trước khi chấm test.
- B/16: **88,28 / 84,58** (+3,25 cACC). L/14: **89,86 / 85,64** (+4,83 cACC). Chi tiết ở [docs/PILOT_A_IMPROVEMENTS.md](1_reproduction/classifier_improvements_vi.md).
- Phần này dùng nhãn validation nên không còn đúng protocol vocabulary-free. Báo cáo tách riêng khỏi phần tái lập.

### 1.4. Thử VLM chạy hoàn toàn local: Qwen3.5-9B (13/11)

- Hai bản Q4_K_M và Q8_0 chạy qua Ollama 0.40.16 portable trên RTX 5070 Ti 16 GB. Bản llama.cpp bị Smart App Control chặn; không đổi chính sách Windows.
- Pets: 80,79 / 82,96 (cả hai bản). Birds sạch: Q4 50,84 / 70,08; Q8 51,58 / 72,08. Kết quả ở [experiments/local_vlm/RESULTS.md](../experiments/local_vlm/RESULTS.md).
- Metadata Pets bị chọn `species` thay vì `breed`, nên một số ảnh nhận tên chung chung (`Felis catus`). Chưa sửa.

### 1.5. Tuần 2 (21–22/11)

- **Script gửi API** `scripts/send_vlm_openrouter.py`: đã dry-run bước meta, chưa gửi thật.
- **Kiểm toán tên công bố** (AI gán nhãn, chưa có người duyệt):
  - Pets: đúng 75,7%, sai 18,9%.
  - Birds: đúng 51,2%, đồng nghĩa 4,0%, sai 42,7%.
  - sACC vẫn cho tên sai khoảng 0,53–0,59 cosine. Đây là bằng chứng định lượng đầu tiên rằng thước đo cần hiệu chỉnh.
- **Cải tiến trên Birds:** cấu hình L/14 tốt nhất đạt 63,46 / 78,88 (+5,76 cACC). Các thay đổi riêng cho B/16 không lặp lại được trên Birds; lợi ích chủ yếu đến từ encoder L/14.
- **Pilot B bước 1:** lập danh sách đồng nghĩa v1, rồi v2 sau khi đối chiếu Wikidata/Wikipedia, cho 102 lớp hoa và 196 lớp xe. Đã chấm lại FiNDR và CLIP trên test.
- **Phát hiện:** `data/car196.py` trừ 1 vào nhãn hai lần, nên sACC Cars trong Table 1 bị tính sai.

### 1.6. Tuần 3 (24–25/11)

- **Chấm lại FineR và E-FineR** bằng tên tác giả công bố: cACC khớp Table 1 ở 7/8 ô. Ô còn lại là FineR trên Flowers, lệch 1,74.
- **Lỗi nhãn Cars có trong cả 3 repo.** Với nhãn đúng, CLIP − FiNDR là 6,7 điểm chứ không phải 1,9.
- **Flowers:** khi chấp nhận đồng nghĩa, khoảng cách sACC giữa CLIP và FiNDR giảm từ 21,2 xuống 1,7 điểm. Điểm phân cấp (nhóm / chi / đúng hẳn) cho thấy hai phương pháp không khác nhau có ý nghĩa.
- **Cars:** chấp nhận đồng nghĩa gần như không đổi gì. Vấn đề là sACC nén các khác biệt, nên cần báo thêm điểm phân cấp (hãng / dòng / đời) hoặc tỷ lệ tên đúng.
- **Độ nhạy theo mô hình nhúng:** thử 4 mô hình. Thứ hạng các phương pháp giữ nguyên với mọi mô hình; giá trị tuyệt đối thì phụ thuộc mạnh vào mô hình.
- **Pilot C mô phỏng offline**, 7 kịch bản × 10 lần rút × 3 tập:
  - Với 1 ảnh mỗi lớp, FiNDR trên Pets tụt xuống dưới CLIP (73,3 so với 81,7).
  - Khi tập khám phá có phân bố đuôi dài, FiNDR mất 9–21 điểm cACC.
- **Gộp tên đồng nghĩa:** ngay cả khi biết chính xác tên nào đồng nghĩa, gộp chỉ thêm tối đa khoảng 3 điểm cACC. Mức này chưa đủ cho tiêu chí Pilot C.
- **Hồ sơ duyệt** cho chuyên gia, kèm hướng dẫn tiếng Việt:
  - 481 tên hoa, trong đó 167 tên ưu tiên;
  - 196 lớp xe, trong đó 36 lớp ưu tiên;
  - 184 nhãn kiểm toán.
- **Bản nháp báo lỗi `car196.py`** bằng tiếng Anh: chưa gửi.
- `pytest`: đạt 26/26 test.

### 1.8. Kết quả duyệt và danh sách v3 (29/11)

Chi tiết ở [week3/6_ket_qua_duyet/](2_name_metrics/review_results_vi.md).

- **Người duyệt:**
  - Hoa: duyệt đủ 481 tên, do AI tra cứu và Nguyên kiểm tra.
  - Xe: duyệt 36/36 lớp ưu tiên và 32/160 lớp còn lại. Người duyệt là Claude theo ủy quyền, nên chưa phải chuyên gia độc lập.
  - Kiểm toán tên: Quỳnh duyệt đủ 184 ảnh, có xem ảnh.
- **Mức đồng ý với AI:**
  - Hoa: giữ nguyên 83,0% số tên.
  - Xe: sai 11% ở nhóm ưu tiên, 6% ở mẫu còn lại; đều là lệch năm.
  - Kiểm toán: Pets 100%, Birds 95,6%. Có 2 ảnh CUB bị gán nhầm nhãn GT. Tỷ lệ tên đúng của Birds tăng từ 55,2% lên khoảng 57,3%.
- **Chấm lại với v3:** kết luận Pilot B không đổi.
  - Flowers: khoảng cách sACC đa tên CLIP − FiNDR là 1,3–2,4 điểm (v2: 1,7).
  - Cars: các khoảng cách thay đổi dưới 0,3 điểm.
  - Trần lợi ích của việc gộp tên vẫn dưới 3 điểm.
- **Phát hiện:** 9 lớp Flowers-102 (9,6% ảnh test) có ảnh không phải cây mà tên lớp chỉ, ví dụ Watercress thực ra là sen cạn, Geranium là Pelargonium. Qwen thường gọi đúng cây trong ảnh. Nếu chấm theo ảnh, FiNDR hơn CLIP 1,7 điểm phân cấp, và KTC không chứa 0.

### 1.9. Pilot A với tên VLM mới (06/12)

Chi tiết ở [docs/PILOT_A_RESULTS.md](1_reproduction/results_vi.md) và [week4/](lab_notebook_vi.md).

- **Cách chạy:** Qwen2.5-VL-72B qua OpenRouter. Provider duy nhất còn lại là Parasail, bản fp8. Có 824 request tính tiền, tổng 0,19 USD; đề cương ước 17 USD.
- **Birds sạch:** cACC 58,08 so với 58,8 trong Table 1, lệch 0,72, **đạt**. sACC 76,09 so với 76,9.
- **Pets, đúng quy trình mã gốc:** cACC 79,34 so với 86,5, lệch 7,16, **không đạt**.
  - Metadata do Qwen tự tạo là `animal / species`.
  - 13/111 ảnh nhận tên chung chung, 5 giống không có tên nào.
- **Pets, biến thể dùng metadata thủ công của upstream** (`pet / breed / zoologist`): cACC 86,93, lệch +0,43, đạt.
  - Biến thể này được khai báo sau khi đã thấy kết quả chính, nên chỉ là phân tích bổ sung.
  - Phát hiện: bước tự tạo metadata làm cACC dao động 7,6 điểm.
- **Kiểm toán tên mới** (AI gán nhãn, chưa có người kiểm tra):
  - Pets: đúng 67,6% (biến thể 79,3%).
  - Birds: đúng 51,5% và đồng nghĩa 4,3%, gần bằng tỷ lệ của tên tác giả công bố.
- **Lỗi ghi nguồn:** `summary.json` của `run_local` ghi sai nguồn tên ở hai trường cho các lượt `fresh`. Báo cáo `outputs/results/pilot_a_fresh_report.json` ghi lại nguồn đúng.

### 1.10. Pilot C bản thật v1 (06/12)

Chi tiết ở [week4/5_pilot_c_that/](3_realistic_discovery/pilot_c_v1_vi.md). Protocol được chốt trước khi gửi request. Có 1.354 request, tốn 0,31 USD.

- **Tập khám phá đuôi dài** lấy từ train, lớn hơn trước: Pets 537 ảnh, Birds 797 ảnh. So với 3 ảnh/lớp, FiNDR tụt 3,4 điểm (Pets, 75,91) và 0,9 điểm (Birds, 57,14). Có nhiều ảnh hơn nhưng lệch thì không giúp được.
- **Thiếu 20% số lớp:** FiNDR mất thêm khoảng 9–10 điểm (Pets 66,54, Birds 51,47). Dù vậy, FiNDR vẫn hơn CLIP chỉ biết các lớp đã thấy khoảng 1,6–1,8 điểm, vì một số tên đoán sai trùng đúng tên lớp vắng mặt.
- **Metadata Pets dao động:** 6/10 lần gọi ra `animal / species`. Birds ổn định 9/10. Làm metadata ổn định là hướng cải tiến mạnh nhất hiện có.
- **Phương pháp v1, chọn metadata bằng CLIP không cần nhãn:** **không đạt**. Pets giảm 1,3–1,4 điểm; Birds chọn lại đúng metadata cũ nên không đổi. Chi phí 0,16 USD. Nguyên nhân chính: `pet / breed` (ứng viên tốt ở Pilot A) không xuất hiện lần nào trong 10 lần gọi meta. Chi tiết ở [week4/5_pilot_c_that/phuong_phap_chon_metadata/](3_realistic_discovery/metadata_selection_vi.md).

### 1.11. Pilot C, miền lạ: cây thuốc Việt Nam và đối chứng Pl@ntNet-300K (06/12)

Chi tiết ở [week4/6_cay_thuoc/](4_plants/vietnamese_medicinal_plants_vi.md). Hai bộ dùng cùng thiết kế:
- 100 loài rút ngẫu nhiên với seed 20261206; protocol chốt trước khi mở ảnh.
- Tập khám phá 3 ảnh/loài và đuôi dài; tên Qwen sinh mới; 10 seed.
- Chi phí 0,26 USD (cây thuốc) và 0,32 USD (Pl@ntNet).

| Chỉ số | Cây thuốc VN (Viet Medi Species 2026) | Pl@ntNet-300K |
|---|---:|---:|
| CLIP với tên Latin đúng: top-1 / cACC | 21,76% / 26,48 | 34,69% / 39,31 |
| CLIP với tên Việt đúng: top-1 | 1,55% | không áp dụng |
| FiNDR cACC, 3 ảnh/loài / đuôi dài | 27,75 / 28,58 | 42,75 / 46,13 |
| sACC Latin / sACC đa tên (3 ảnh/loài) | 43,51 / 54,20 | 52,58 / 63,84 |
| Qwen gọi đúng tên / chỉ đúng chi (3 ảnh/loài) | 16,0% / 13,3% | 29,7% / 24,0% |

- **Cây thuốc Việt Nam là miền lạ thật.**
  - CLIP biết tên Latin đúng mà chỉ đạt 21,8% top-1; với tên Việt thì gần như đoán mò.
  - Đối chứng Pl@ntNet cho thấy phần lớn khoảng cách (khoảng 13–18 điểm) là do lạ, không phải do thực vật nói chung khó. Tập con Pl@ntNet còn chi tiết hơn: 20 chi có từ 2 loài trở lên, so với 5.
- **FiNDR vẫn hơn CLIP-tên-đúng**, nhưng ít hơn ở miền lạ: +1,3 đến +2,1 điểm ở cây thuốc, so với +3,4 đến +6,8 ở Pl@ntNet.
- **sACC một tên thấp hơn sACC đa tên khoảng 11 điểm** ở cả hai bộ. Điều này củng cố kết luận Pilot B.
- **Còn lại:** nhờ người kiểm tra mẫu tên, vì kiểm tra tự động chỉ khớp chính xác nên là cận dưới. Có thể thêm một tập con chọn theo chi.

### 1.12. Pilot C, phân tích nguyên nhân, phương pháp v2 và v3 (09/12)

Chi tiết ở [week5/](lab_notebook_vi.md). **Kết quả: không đạt**, chênh trung bình +0,82 trên 6 ô đuôi dài. Có 16 request API, tổng 0,0376 USD.

- **Nguyên nhân tụt điểm là phân mảnh tên.** Ví dụ Pets `longtail` giữ 60 tên cho 37 lớp.
  - Trần của việc hợp nhất tên (độ chính xác nhiều-một trừ cACC, chỉ để phân tích): Pets +8,8 / +6,7; Pl@ntNet +7,4; cây thuốc +6,5; Birds chỉ +1,4–1,7.
  - Trung bình trên 6 ô đuôi dài là +5,4.
- **Gộp theo độ giống nhau CLIP không dùng được:** trong các cặp giống nhau nhất, khoảng một nửa là hai lớp thật khác nhau.
- **Lọc tên theo số phiếu cũng bị loại:** Pets +5 nhưng Birds −3.
- **Phương pháp v2**, protocol `configs/pilot_c_v2.json`, gồm ba bước: metadata từ nhiều ảnh, hợp nhất từ vựng, hợp nhất bằng LLM.
  - Chỉ riêng bước hợp nhất từ vựng (offline): Pets +2,0, các bộ khác từ 0 đến +0,1, trung bình **+0,72**, không đạt.
  - Ở thực vật, tên thừa là các tên loài khác nhau, không phải biến thể chính tả.
- **Metadata từ nhiều ảnh:** 12/12 lần gọi trả về đúng metadata v1. Pets vẫn là `animal / species`, nên không bộ nào cần đặt tên lại.
- **Hợp nhất bằng LLM:**
  - Pets, Birds, Pl@ntNet: mỗi bộ có 4 nhóm hợp lý.
  - Cây thuốc: LLM gộp sai theo chi, làm cACC giảm 0,1–0,6.
- **v2 đầy đủ:**
  - Pets +2,07 / +2,21; Birds +0,35 / +0,37; Pl@ntNet +0,03; cây thuốc −0,12.
  - Chỉ lấy lại được khoảng 15% phần trần.
- **Kết luận v2:** tên thừa chủ yếu là tên sai nhưng có thật, không phải đồng nghĩa.
- **Phân tích trần** (dùng nhãn, chỉ để phân tích), trung bình 6 ô:
  - gộp hoàn hảo theo ảnh: +2,86, nên kiểm chứng bằng ảnh không thể đạt +3 và không được chạy;
  - VLM đặt tên hoàn hảo: +4,15;
  - thêm đúng tên lớp vắng mặt: +6 đến +7 ở hai ô `missing20`, nhưng có tên trùng thì giảm 2 đến 17 điểm.
- **v3 = v2 + chuẩn hoá dòng bộ phân loại** (không tốn API, protocol `configs/pilot_c_v3.json`):
  - trung bình **+1,84**, không đạt;
  - Pets +4,16 / +4,69, nhưng là ô dev;
  - hai ô xác nhận (thực vật): −0,05.
- **Đề xuất lúc đó:** đóng Pilot C với kết quả âm tính. Đề xuất này đã được thay bằng v4 (mục 1.13).

### 1.13. Pilot C v4: tinh chỉnh transductive có neo, **ĐẠT** (09/12)

Chi tiết ở [week5/README.md](lab_notebook_vi.md), mục 8. Protocol `configs/pilot_c_v4.json` chốt trước khi mở dữ liệu mới.

- **Phương pháp.** Lấy v3, rồi tinh chỉnh nguyên mẫu trên ảnh test chưa có nhãn:
  - `C_j ← chuẩn hoá(0,5·C0_j + 0,5·trung bình ảnh test gán cho j)`, lặp 10 lần;
  - neo 0,5 giữ các cụm không trôi đi.
- **Dev:** 6 ô cũ cho **+4,50**. Đây chỉ là thăm dò, vì tham số được chọn sau khi xem các ô này.
- **Xác nhận trên 4 ô mới** (Flowers-102 và 100 loài Pl@ntNet mới; 926 ảnh đặt tên lại; 0,37 USD):
  - Flowers +2,68 / +5,78; Pl@ntNet mới +3,51 / +4,75;
  - trung bình **+4,18 ≥ +3: ĐẠT**.
- **Phần đóng góp chính là bước tinh chỉnh**, không phải bước gộp tên:
  - không gộp: +4,30;
  - v3 (chỉ gộp + chuẩn hoá): −0,12.
  - Bước gộp tên bằng LLM gộp quá tay các loài cùng chi trên Flowers (−2 điểm), nhưng giúp thêm khoảng 1,7 điểm trên Pl@ntNet.
- **Giới hạn:**
  - phương pháp transductive cần toàn bộ ảnh test cùng lúc;
  - Cars không được xác nhận;
  - tên cây chưa có người có chuyên môn kiểm tra.

### 1.14. Vá 3 lỗ hổng trước khi viết bài (16/12)

Chi tiết ở [week6/README.md](lab_notebook_vi.md); dàn ý bài ở [week6/DAN_Y_BAI.md](paper_outline_vi.md). Có khoảng 2.760 request API, tổng khoảng 0,9 USD.

- **Dogs (Stanford Dogs, 120 lớp; tập test 8.580 ảnh).**
  - CLIP với tên đúng: 56,88 (Table 1: 56,9).
  - FiNDR với tên Qwen mới: **58,07** (Table 1: 58,1), **đạt**. Với tên tác giả công bố: 56,18, lệch −1,92.
  - 360 ảnh discovery tác giả công bố đều thuộc tập train.
- **Cars với tên công bố:** **56,66** (Table 1: 56,1), đạt. CLIP với tên đúng: 63,23. Ảnh train của Cars lấy từ mirror HuggingFace; ảnh test của mirror trùng byte với bản gốc.
- **Xác nhận v4 trên 4 ô mới** (Cars và Dogs, mỗi bộ có `longtail` và `missing20`; protocol `configs/pilot_v4x.json` chốt trước khi mở ảnh):
  - Cars +0,87 / +2,07; Dogs −1,97 / −1,02.
  - Trung bình **−0,01, KHÔNG ĐẠT**.
  - Bước tinh chỉnh giúp Cars nhưng hại Dogs. Bước gộp tên bằng LLM hại Cars ở thiết lập đuôi dài.
  - **v4 phụ thuộc miền, không được trình bày như phương pháp tổng quát.**
- **Biến thiên VLM, 3 lượt chạy lại toàn bộ:**
  - Birds 58,01 ± 0,21: cả 3 lượt đạt.
  - Pets 80,40 ± 1,16: cả 3 lượt không đạt, và cả 3 đều ra metadata `animal / species`. Lỗi metadata của Pets mang tính hệ thống.
- **Cải tiến có giám sát** (khoá trên validation trước khi chấm test), cACC test:

  | Bộ | Mốc | Tốt nhất giữ B/16 | Tổng thể (L/14) |
  |---|---:|---:|---:|
  | Birds v2 (discovery sạch) | 58,08 | 58,75 | 64,37 |
  | Dogs | 58,12 | 66,88 | 73,85 |
  | Cars | 56,59 | 58,30 | 66,42 |
  | Flowers (thêm 16/12, sau cùng) | 80,52 | 86,03 | 90,38 |

- **Quyết định của bạn:**
  - chọn hướng bài A: kiểm toán và đo đúng;
  - danh sách hoa chính là `v3_label`;
  - không gửi báo lỗi `car196.py`.
- **Dọn dự án:**
  - đã `git init` và bổ sung `.gitignore`; chưa commit;
  - đã xoá hai thư mục `pytest-cache-files-*`.

### 1.15. v5, so sánh đầy đủ 49 ô và v6 (17/12)

Chi tiết ở [week6/README.md](lab_notebook_vi.md), mục 17/12, và [outputs/study/tables.md](../outputs/study/tables.md). API: 3.604 lượt, khoảng 1,63 USD; lượt cuối nhận HTTP 402 (có lẽ hết tín dụng). Toàn dự án: hơn 8.200 lượt, khoảng 5 USD.

- **v5** = v4 với neo 0,7 (đóng băng trước dữ liệu mới). Xác nhận trên Aircraft và Food-101 (4 ô): **ĐẠT**, mọi ô ≥ 0, TB +3,25, ô thấp nhất +0,64.
- **So sánh 49 ô × 8 phương pháp × 2 backbone** (B/16 10 seed, L/14 3 seed). 49 ô gồm mọi ô cũ, 2 lượt chạy lại LMM cho Aircraft/Food/Dogs, tên mới cho Cars/Flowers ở thiết lập 3 ảnh/lớp và tên công bố.
- **v6** = tên FiNDR + gộp v2 + prototype v3 + TransCLIP zero-shot (tham số mặc định, không tinh chỉnh hằng số). Protocol `configs/pilot_c_v6.json` chốt trước khi mở Viet Medi bộ 2 (100 loài mới) và DTD.
  - **ĐẠT:** vnmed2 +4,56 / +3,94; DTD +3,65 / +6,17; TB **+4,58**; mọi seed dương (thấp nhất +3,24).
  - Trên 49 ô (B/16): v6 +2,71, âm 1 ô; **v6 không gộp +3,78, không ô nào âm (thấp nhất +1,20)**; L/14: +3,74, thấp nhất +0,28.
  - Ô hỏng duy nhất: pets/balanced_fresh_run1 (−73,9), do LLM gộp 46 giống vào "cat"/"dog". Guard bỏ nhóm gộp > 8 tên sửa được (hậu kiểm, chưa xác nhận).
  - **Bước gộp bằng LLM là khâu yếu.** Khuyến nghị trong bài: dùng v6 không gộp làm mặc định (lựa chọn hậu kiểm; trên 4 ô xác nhận v6 nó cũng đạt: +3,44, thấp nhất +1,29).
  - k-means trên ảnh test kém FiNDR ở 41/49 ô; gain của v4 bám theo chất lượng cụm ảnh (r = 0,76); cận trôi arcsin((1−a)/a) giải thích vì sao phải neo vào văn bản.
- **Tài liệu:** báo cáo vòng 2 (10 trang), slide (13), hồ sơ nộp ở `chung_khao/out/`. **Bài báo** `paper/main_final.tex` / `main.tex` đã viết lại phần thân theo v6 (17/12 tối): mục 6.1 (Bảng 2 có v5/v6, Bảng 3 = 49 ô, Hình 4 = `fig_v6_cells_paper.pdf`, cận trôi), thảo luận, hạn chế, kết luận; 7 trang gồm tài liệu tham khảo. Bản sao lưu: `week6/ban_thao/main*_backup_1712_v5.tex`.
- **Repo sạch** `vocab-free-fgvr-audit/` thay cho `github_release/`; remote `DongDucNguyen/vocab-free-fgvr-audit`.

### 1.7. Đối chiếu với tiêu chí của đề cương

| Pilot | Tiêu chí thành công | Trạng thái |
|---|---|---|
| A | Lệch cACC ≤ 1,5 điểm khi dùng tên VLM sinh mới | **Birds sạch đạt (−0,72).** Pets theo quy trình gốc không đạt (−7,16) do metadata tự tạo; với metadata thủ công của upstream thì đạt (+0,43). Đã kiểm toán tên (AI gán nhãn, chưa có người kiểm tra) |
| B | Khoảng cách sACC FiNDR − CLIP thu hẹp có ý nghĩa, hoặc chứng minh được là không | **Đạt:** Flowers thu hẹp, Cars không thu hẹp. Kết luận giữ nguyên với danh sách v3 đã duyệt (29/11) |
| C | Vượt FiNDR ít nhất 3 điểm cACC trong thiết lập thực tế | Đã đo mốc FiNDR thật trên tập lệch (v1, 06/12) và trên miền lạ cây thuốc Việt Nam, có đối chứng Pl@ntNet (mục 1.11). Phương pháp v1 (chọn metadata) **không đạt**. v2 (hợp nhất tên, 09/12): +0,82; v3 (v2 + chuẩn hoá bộ phân loại): +1,84, không đạt (mục 1.12). v4 (thêm tinh chỉnh transductive có neo): đạt +4,18 trên Flowers và Pl@ntNet mới (mục 1.13), **nhưng không đạt trên Cars/Dogs (−0,01, mục 1.14)**. v5 (neo 0,7) đạt trên Aircraft/Food-101 (+3,25). **v6 (TransCLIP) ĐẠT trên Viet Medi 2 và DTD: +4,58, mọi ô và seed dương (mục 1.15)**; không có bước gộp LLM thì dương trên cả 49 ô với 2 backbone |

---

## Phần 2. Các việc còn lại

### 2.1. Cần API key và kinh phí

Ưu tiên cao nhất, vì đây là việc chặn Pilot A.

1. ~~**Chạy Pilot A với tên VLM mới**~~ Xong 06/12 (mục 1.9).
2. ~~**Kiểm toán tên mới**~~ Xong 06/12 bằng `scripts/audit_fresh_names.py`. Còn lại: nhờ người kiểm tra một mẫu nhãn, như đã làm với tên công bố.
   - ~~Đo độ ngẫu nhiên của VLM~~: xong 16/12, 3 lượt (mục 1.14).
3. ~~**Chạy lại cải tiến Birds trên discovery sạch.**~~ Xong 16/12, `birds_v2` (mục 1.14).
4. **Pilot C bản thật:**
   - ~~chạy VLM trên tập khám phá lớn hơn và lệch thật~~: xong v1 ngày 06/12 trên Pets và Birds (mục 1.10). Flowers và Cars cần adapter cho pipeline chấm;
   - thử một phương pháp mới, có khai báo protocol trước: bản v1 (chọn metadata bằng CLIP) đã thử và không đạt. Bản v2 (hợp nhất tên + metadata nhiều ảnh) chạy ngày 09/12, không đạt (+0,82), xem week5/. v3 (+1,84) cũng không đạt; kiểm chứng bằng ảnh không thể đạt +3 kể cả khi hoàn hảo. v4 (tinh chỉnh transductive có neo) **đạt +4,18** trên 4 ô xác nhận mới (mục 1.13) nhưng không đạt trên Cars/Dogs. v5 và **v6 đạt** (mục 1.15). Còn lại: xác nhận guard của bước gộp trên bộ mới (cần API key mới và protocol mới). Các hướng mở rộng: sinh metadata từ nhiều ảnh, hỏi trực tiếp tên cụ thể nhất, phát hiện lớp vắng mặt, suy luận chéo nhiều ảnh;
   - ~~miền lạ cây thuốc Việt Nam~~: xong 06/12, kèm đối chứng Pl@ntNet-300K (mục 1.11). Kiểm tra tên: Claude + GBIF ngày 16/12 (thay cho người). Tỷ lệ đúng loài chỉ tăng 0–0,5 điểm so với khớp tự động. Có thể thêm tập con chọn theo chi.

### 2.2. Cần người duyệt có chuyên môn

5. ~~**Duyệt hồ sơ**~~ (xong 29/11) trong [week3/4_ho_so_duyet/](../outputs/review/HUONG_DAN_DUYET.md): duyệt các dòng ưu tiên trước, rồi kiểm tra ngẫu nhiên khoảng 20% số dòng còn lại.
6. ~~Từ kết quả duyệt, **lập danh sách đồng nghĩa v3 và chấm lại** toàn bộ Pilot B.~~ Xong 29/11: kết luận không đổi.
   - ~~Xác nhận ảnh Orange Dahlia / Tree Mallow và 5 tên `khong_chac`~~: không có chuyên gia, Claude (AI) kiểm tra ngày 16/12. Kết quả: Tithonia rotundifolia, Malva trimestris; không đổi điểm Pilot B ([week6/kiem_tra_ai/](5_ai_checks/README_vi.md)). Không phải xác nhận độc lập.
   - ~~Chọn danh sách hoa chính~~: đã chọn `v3_label` (16/12); `v3` là phân tích độ nhạy.
   - Nếu cần, nhờ người (không phải AI) duyệt lại danh sách xe.
7. ~~**Nhờ người kiểm tra lại một mẫu nhãn kiểm toán**~~ (xong 29/11: Pets đồng ý 100%, Birds 95,6%) do AI gán, cho Pets và Birds, trước khi công bố các tỷ lệ đúng / sai.

### 2.3. Cần bạn quyết định

8. ~~Có gửi báo lỗi `car196.py` cho tác giả không~~: **không gửi** (16/12). Bài chỉ nêu sự việc.

### 2.4. Làm được trên máy, ưu tiên thấp hơn

9. **Sửa metadata Pets của Qwen3.5-9B local** (đang chọn `species` thay vì `breed`). Phải làm thành một biến thể riêng, chọn bằng validation, không dựa vào test.
10. **Mở rộng thước đo phân cấp Flowers:** tính cả tên thường gọi của chi, và nếu tra được thì thêm mức họ.
11. **Kiểm tra lỗi nhãn Cars ở các dòng khác của Table 1** (WordNet, BLIP-2…). Hiện chưa có đầu ra của các phương pháp này.
12. **Dọn dự án:** đã `git init`, bổ sung `.gitignore` và xoá `pytest-cache-files-*` (16/12). Còn lại: commit lần đầu khi bạn muốn. Repo phát hành `vocab-free-fgvr-audit/` đã có commit đầu cục bộ (17/12); bạn cần tạo repo public trên GitHub rồi `git push -u origin main`. Các file `week*.zip` (mỗi file dưới 1,5 MB) giữ nguyên.
13b. ~~Cải tiến có giám sát cho Flowers~~: xong 16/12 (86,03 / 90,38), phụ lục đủ 5 bộ.

### 2.5. Các giai đoạn sau theo đề cương

13. **Phát triển chính** (khoảng 7 tuần), xây trên những phát hiện đã có:
    - đề xuất thước đo sACC đa tên hoặc phân cấp;
    - xử lý tập khám phá thiếu lớp hoặc lệch đuôi dài;
    - suy luận chéo ảnh.
14. **Viết bài** (khoảng 4 tuần), nhắm ICCV 2027, theo **hướng A**: kiểm toán và đo đúng, dàn ý ở [week6/DAN_Y_BAI.md](paper_outline_vi.md). Đã có số liệu cho cả 5 bộ (Dogs xong 16/12). **Bản thảo đầu tiên** (tiếng Anh) và 4 hình đã có ở [paper/main.tex](../paper/main.tex) và `paper/figures/` (16/12). Đã chuyển sang khuôn CVPR/ICCV (author-kit nhánh cvpr2027, đặt `\\confName=ICCV`; khuôn ICCV 2027 chính thức chưa phát hành) và BibTeX `paper/main.bib`, đủ trích dẫn E-FineR (ICCVW 2025, tr. 4275–4284) và Viet Medi Species (WWW Companion 2026, DOI 10.1145/3774905.3795608), thêm trích dẫn CLIP, Qwen2.5-VL, SBERT và 5 bộ dữ liệu. Biên dịch PDF: xem `week6/README.md`. Phần thân đã viết lại theo v6 ngày 17/12 (mục 1.15). Tác giả: Duc Nguyen Dong, Nhu Quynh Le, Van Chien Dang (Đông Đức Nguyên; Lê Như Quỳnh; Đặng Văn Chiến; chỉ hiện ở bản camera-ready `paper/main_final.tex`; bản nộp vẫn ẩn danh).
