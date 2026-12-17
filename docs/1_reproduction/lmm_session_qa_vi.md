# Hỏi đáp trong buổi làm việc 06/12/2026

Đây là bản sao các câu trả lời đưa ra trong buổi làm việc, đã cập nhật theo kết quả cuối cùng. Ở những chỗ số liệu đã thay đổi so với lúc trả lời, có ghi chú rõ.

## 1. Chạy API hết khoảng bao nhiêu tiền?

**Trả lời lúc đó:** khoảng 0,2–0,3 USD, tức dưới 1 USD kể cả khi phải retry. Đề cương ước 17 USD là quá cao.

**Cách tính:**
- **Số request:** 713 (Birds 1 meta + 600 main, Pets 1 meta + 111 main).
- **Giá OpenRouter** lúc tra: chỉ còn provider Parasail, bản fp8. Giá 0,80 USD / 1 triệu token vào, 1,00 USD / 1 triệu token ra.
- **Token ảnh:** đo kích thước thật của từng ảnh. Birds trung bình khoảng 232 token/ảnh, Pets khoảng 257. Tổng khoảng 168.000 token.
- **Token chữ:** khoảng 110 token/request, tổng khoảng 80.000 token. Output khoảng 20 token/request.

| Phần | Token | Chi phí |
|---|---:|---:|
| Input (ảnh + chữ) | khoảng 250.000 | khoảng 0,20 USD |
| Output | khoảng 15.000 | khoảng 0,015 USD |

**Thực tế:** có thêm biến thể Pets, nên tổng là 824 request và hết **0,19 USD**. Mỗi ảnh khoảng 300 token vào và 12 token ra.

## 2. Hướng dẫn lấy API key và chạy

1. Tạo tài khoản ở https://openrouter.ai.
2. Nạp credit ở Settings → Credits. Mức tối thiểu là đủ.
3. Tạo key ở Settings → Keys.
   - Nên đặt **credit limit** khoảng 2 USD.
   - Key chỉ hiện một lần.
   - Không dán key vào chat hay vào file.
4. Kiểm tra Settings → Privacy. Nếu bộ lọc chính sách dữ liệu chặn Parasail, request sẽ báo lỗi "No endpoints found matching your data policy".
5. Trong PowerShell, đặt key vào biến môi trường: `$env:OPENROUTER_API_KEY = "..."`. Key chỉ có hiệu lực trong cửa sổ đó.
6. Dry-run trước, rồi chạy lần lượt theo hướng dẫn ở đầu `scripts/send_vlm_openrouter.py`:
   1. gửi meta;
   2. `vlm_boundary build-main`;
   3. gửi thử `main --limit 5` và xem trường `usage`;
   4. gửi hết `main`;
   5. `vlm_boundary import`;
   6. `run_local`.
7. Lỗi thường gặp:

   | Lỗi | Nghĩa |
   |---|---|
   | 401 | Key sai |
   | 402 | Hết credit hoặc chạm credit limit |
   | `meta.json already exists` | Script đang chặn việc gửi lại meta |

   Nếu bị ngắt giữa chừng, chạy lại lệnh gửi `main`; script tiếp tục từ chỗ dừng.

**Lưu ý:** trong buổi này, key đã bị dán vào chat. **Nên xóa key đó** ở https://openrouter.ai/settings/keys.

## 3. Chấm xong có tự chạy trên máy, không cần API không?

Có. Chỉ bước gửi request cần API. Hai bước chấm chạy hoàn toàn trên máy:
- `vlm_boundary import` đọc response đã lưu;
- `run_local` dùng CLIP và các mô hình đã tải sẵn.

Cả hai đều gọi `deny_network()`, hàm này chặn mọi kết nối mạng. Vì vậy chấm lại bao nhiêu lần cũng không tốn tiền.

## 4. Chấm xong là xong Pilot A chưa?

Lúc đó còn ba việc:
1. So với Table 1 theo ngưỡng ±1,5.
2. Kiểm toán tên mới (đúng / đồng nghĩa / sai).
3. Ghi kết quả vào tài liệu.

Cả ba đã xong trong ngày (xem [README.md](../lab_notebook_vi.md)). Tiêu chí của Pilot A: Birds đạt; Pets đạt khi dùng metadata của upstream, không đạt khi metadata do Qwen tự tạo.

Những việc còn mở:
- người kiểm tra một mẫu nhãn kiểm toán;
- quyết định cách báo cáo Pets trong bài;
- tùy chọn: chạy thêm vài lượt sinh tên để đo độ ngẫu nhiên của VLM.

## 5. Pilot B còn cần làm gì?

Pilot B **đã đạt tiêu chí**: Flowers thu hẹp khoảng cách, Cars không thu hẹp, và kết luận giữ nguyên với danh sách v3. Phần còn lại không cần API.

**Cần bạn quyết định:**
1. Chọn danh sách hoa chính. Đề xuất `v3_label`; `v3` báo như phân tích độ nhạy.
2. Có thêm "Mexican sunflower" vào danh sách không. Nếu thêm, FiNDR được tính đúng thêm 47 ảnh (+0,76 điểm tỷ lệ tên đúng).
3. Có gửi báo lỗi `car196.py` cho tác giả không, và gửi qua kênh nào.

**Cần người xác nhận:**
1. Nhà thực vật học xác nhận nhận dạng ảnh của Orange Dahlia và Tree Mallow, cùng 5 tên còn `khong_chac`.
2. Kiểm tra người duyệt hoa có xem dự đoán của FiNDR khi nhận dạng ảnh không. Việc này ảnh hưởng đến tính độc lập của kết quả chấm theo ảnh.
3. Danh sách xe do Claude duyệt theo ủy quyền. Cần một người kiểm tra 36 lớp ưu tiên và một mẫu phần còn lại, nếu muốn ghi là "đã qua chuyên gia duyệt".

**Ưu tiên thấp:**
- mở rộng thước đo phân cấp Flowers (tên chi, mức họ);
- kiểm tra lỗi nhãn Cars ở các dòng khác của Table 1;
- đưa 2 ảnh CUB bị gán nhầm nhãn vào phần nói về nhiễu nhãn.

## 6. Pilot C làm gì?

**Mục tiêu** theo đề cương: thử FiNDR trong điều kiện thực tế:
- tập khám phá phân bố đuôi dài;
- không biết trước số lớp;
- thêm miền lạ, ví dụ cây thuốc Việt Nam.

Sau đó đề xuất một cải tiến **vượt FiNDR gốc ít nhất 3 điểm cACC**.

**Đã làm ở tuần 3: mô phỏng offline, không tốn API.** Mình rút bớt hoặc làm lệch tên tác giả công bố, mỗi kịch bản 10 lần:
- `balanced_3/2/1`: mỗi lớp có 3, 2 hoặc 1 ảnh;
- `missing_10/25/50`: 10%, 25% hoặc 50% số lớp không có ảnh;
- `longtail_3210`: số ảnh mỗi lớp lệch kiểu đuôi dài.

**Phát hiện:**
- Với 1 ảnh mỗi lớp, FiNDR trên Pets tụt xuống dưới CLIP (73,3 so với 81,7).
- Đuôi dài làm mất 9–21 điểm cACC.
- Gộp tên đồng nghĩa chỉ thêm tối đa khoảng 3 điểm (v3: Flowers +2,19, Cars +2,98), nên chưa đủ tiêu chí.

**Chưa làm:**
- chạy VLM thật trên tập khám phá lệch, chi phí dự kiến cỡ vài USD;
- tìm cải tiến mạnh hơn gộp tên, ví dụ phát hiện lớp vắng mặt hoặc suy luận chéo nhiều ảnh;
- xây bộ dữ liệu cây thuốc Việt Nam.

**Gợi ý mới từ Pilot A:** bước tự tạo metadata làm cACC Pets dao động 7,6 điểm. Làm bước này ổn định hơn có thể là một hướng cải tiến cho Pilot C. Cần thử trên nhiều bộ dữ liệu trước khi kết luận.
