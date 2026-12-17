# Hướng dẫn duyệt danh sách đồng nghĩa và nhãn kiểm toán

Các file trong thư mục này do AI (Claude) soạn và đã đối chiếu tự động với Wikidata/Wikipedia. Chúng cần người có chuyên môn kiểm tra trước khi dùng làm kết quả chính thức. Không cần biết lập trình: mở các file CSV bằng Excel hoặc Google Sheets (mã hóa UTF-8).

**Nên duyệt dòng `priority = 1` trước.** Đây là những dòng máy chưa tự kết luận được. Các dòng `priority = 2` có thể duyệt theo mẫu ngẫu nhiên, khoảng 20%.

## Điền 4 cột cuối

| Cột | Cách điền |
|---|---|
| `reviewer_verdict` | Ghi `dung` nếu giữ nguyên, `sai` nếu bỏ tên/nhãn này, `chuyen` nếu đúng nhưng sai nhóm (xem bên dưới), `khong_chac` nếu chưa quyết được |
| `reviewer_correct_name` | Nếu chọn `chuyen` thì ghi nhóm đúng. Nếu chọn `sai` mà biết tên hay nhãn đúng thì ghi vào đây |
| `reviewer_note` | Nguồn tham khảo hoặc lý do ngắn. Ví dụ: POWO, sách, trang của hãng xe |
| `reviewer` | Tên viết tắt của người duyệt |

## 1. `flowers_synonyms_review.csv` (481 tên, 167 tên ưu tiên)

Mỗi dòng là một tên thuộc một lớp hoa. Cột `field` cho biết tên đó đang nằm ở nhóm nào:

- `scientific`, `common`: tên khoa học hoặc tên thường gọi **của đúng loài/nhóm của lớp**. Chỉ những tên này được tính là "đồng nghĩa".
- `narrower`: loài hoặc giống cụ thể nằm trong lớp.
- `broader`: tên nhóm rộng hơn lớp, ví dụ tên chi.
- `ambiguous`: tên mơ hồ, có thể chỉ nhiều loài khác nhau.
- `same_genus`: loài khác thuộc cùng chi.

Cột `wiki_status` là kết quả đối chiếu tự động:

| Giá trị | Ý nghĩa |
|---|---|
| `cung_muc` | Wikidata trỏ tên này tới cùng loài với lớp |
| `to_tien` | Trỏ tới taxon cha, ví dụ chi |
| `muc_khac` | Trỏ tới một loài/mục khác, **cần xem kỹ** |
| `khong_tim_thay` | Wikipedia và Wikidata đều không có |
| `v2_them` | Tên do bản v2 thêm từ Wikidata |
| `chua_kiem` | Chưa được đối chiếu |

Câu hỏi cần trả lời: một người gọi bông hoa của lớp này bằng tên ở cột `name`, như vậy có được coi là gọi đúng không, và tên đó có đang nằm đúng nhóm `field` không?

## 2. `cars_synonyms_review.csv` (196 lớp, 36 lớp ưu tiên)

Mỗi dòng là một lớp xe. Cần kiểm tra mấy điều sau:

- `years_v2`: khoảng năm của **đời xe (generation)** chứa năm ghi trong tên lớp. Một tên dự đoán có năm nằm ngoài khoảng này sẽ bị coi là sai đời.
- `body`, `body_alt`, `cab`: kiểu thân và kiểu cabin hợp lệ.
- `twins_rebadge`: các xe cùng mẫu nhưng mang hãng hoặc tên khác, được coi là đồng nghĩa.
- `alt_names`: các tên thay thế đọc được.
- `wiki_range_check`: `khop` nghĩa là khớp Wikipedia; `lech` là lệch mốc năm; `khong_doc_duoc` là không đọc được năm từ Wikipedia.

## 3. `name_audit_sample.csv` (184 ảnh, Pets và Birds)

Đây là mẫu phân tầng của nhãn kiểm toán mà AI đã gán, **chỉ dựa trên tên, chưa xem ảnh**. Hãy mở ảnh theo cột `image_path` (đường dẫn tính từ thư mục gốc Nexus) và cho biết `ai_category` có đúng không. Giá trị `ai_category` gồm: `dung`, `dong_nghia`, `rong_hon`, `sai`, `chua_ro`.

Cột `stratum_size` là số ảnh thuộc nhóm đó trong toàn bộ tập. Cột này dùng để quy đổi tỷ lệ lỗi từ mẫu ra toàn tập.

## Sau khi duyệt

Gửi lại các file CSV đã điền. Bước tiếp theo sẽ là:
- tạo danh sách v3 từ các ý kiến duyệt;
- chấm lại sACC đa tên;
- báo cáo tỷ lệ đồng ý giữa người duyệt và AI.
