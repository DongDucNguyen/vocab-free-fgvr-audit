# Đối chiếu danh sách đồng nghĩa với Wikidata và Wikipedia

Ngày 22/11/2026. Mình chỉ đọc API công khai của Wikimedia, không gửi thông tin cá nhân. Tổng cộng 754 request. Wikipedia giới hạn tốc độ 73 lần, còn Wikidata SPARQL chặn hẳn nên phải chuyển sang API tìm kiếm của Wikidata. Toàn bộ phản hồi gốc được lưu ở `outputs/pilot_b/wiki_cache/` (783 file, 65 MB; không chép vào week2). Chạy lại script sẽ dùng cache, không cần mạng.

## Flowers (102 lớp)

Mỗi lớp được gắn với một mục Wikidata. Mình tìm theo tên khoa học (P225); nếu lớp không có tên khoa học thì dùng tên lớp qua Wikipedia. Sau đó kiểm từng tên trong danh sách: nó trỏ tới cùng mục, tới tên đồng nghĩa mà Wikidata ghi nhận (P1420), tới taxon cha (chuỗi P171), tới một mục khác, hay không tìm thấy.

| Loại tên trong v1 | Cùng mục | Taxon cha | Mục khác | Không tìm thấy |
|---|---:|---:|---:|---:|
| Tên lớp | 89 | 1 | 7 | 3 |
| Tên khoa học phụ | 4 (là đồng nghĩa trên Wikidata) | — | 13 | 3 |
| Tên thường gọi | 112 | 12 | 32 | 29 |
| Tên rộng hơn | 8 | 64 | 18 | 3 |

- Gắn được 100/102 lớp. Hai lớp còn lại là Orange Dahlia và Pink-yellow Dahlia; đây là lớp theo màu nên không có taxon tương ứng. Chi (genus) khớp với chuỗi taxon ở 96 lớp.
- **Bolero Deep Blue đã xác định được loài.** Ở v1 lớp này để "chưa rõ". Wikipedia chuyển hướng tên này sang *Eustoma russellianum* (lisianthus).
- **Tìm ra 24 tên v1 sai hoặc mơ hồ** và đã sửa trong v2:
  - Xoá vì trỏ tới thứ khác. Ví dụ: "Christmas flower" là *Cattleya maxima*; "storksbill" là *Erodium*; "brown-eyed susan" là *Rudbeckia triloba*; "impala lily" là *Adenium multiflorum*; "calla" là chi *Calla*; "cup of gold" là tên một cuốn sách.
  - Chuyển sang nhóm mơ hồ. Ví dụ: "marguerite", "Cape daisy", "corn rose".
  - Chuyển sang nhóm hẹp hơn (đó là một loài trong chi). Ví dụ: "wild bergamot", "Indian blanket", "temple tree".
  - Chuyển 12 tên thường gọi sang nhóm "rộng hơn", vì Wikipedia trỏ chúng tới **chi** chứ không phải loài. Ví dụ: "gerbera" và "gerbera daisy" là chi *Gerbera*; "calendula"; "antirrhinum"; "lavatera" (nay đã gộp vào *Malva*).
- **Thêm 39 tên từ Wikidata** sau khi mình duyệt tay. Ví dụ: *Cirsium lanceolatum*, *Rudbeckia purpurea*, *Datura tatula*, "water flag", "Mexican primrose". Phần lớn trong 116 alias Wikidata đề xuất là tên tiếng nước khác, viết sai chính tả hoặc mơ hồ (như "buttercups" cho Pink Primrose, "nightshade family" cho Petunia), nên mình không thêm tự động.
- 13 tên khoa học phụ trỏ tới "mục khác" **không phải lỗi**. Wikidata thường tách tên đồng nghĩa thành mục riêng (ví dụ *Lilium tigrinum*, *Cheiranthus cheiri*). Riêng *Romneya coulteri* là chủ ý, vì "tree poppy" chỉ cả hai loài.
- 29 tên thường gọi không tìm thấy trên Wikipedia hay Wikidata, ví dụ "honeypot sugarbush" và "queen of the Alps". Mình giữ chúng nhưng đánh dấu là chưa xác minh được.

## Cars (196 lớp)

Mình tìm bài Wikipedia của từng xe, đọc mọi infobox "Infobox automobile", rồi so khoảng năm sản xuất/đời xe với khoảng năm trong v1 (cho phép lệch ±1 năm).

| Lượt | Cách làm | Khớp |
|---|---|---:|
| 1 | Bài đầu tiên của kết quả search | 109 |
| 2 | Trong 5 kết quả search, chọn bài có đời xe chứa năm của lớp | +25 |
| 3 | Đọc bài đúng đời do mình chỉ định tên | +27 |
| **Tổng khớp** | | **161 / 196** |

Với 35 lớp còn lại:
- **Sửa 4 lớp trong v2:**
  - Chevrolet Monte Carlo: đời xe là 2000–2007; năm 2006 chỉ là facelift. v1 ghi sai thành 2006–2007.
  - Hai lớp Dodge Caliber 2007 và 2012: Wikipedia ghi chung một đời 2007–2012. Cách v1 tách hai lớp theo facelift không có căn cứ.
  - Infiniti QX56: đời Z62 kéo dài 2011–2024.
  - Mitsubishi Lancer: đời CY kéo dài 2007–2019.
- **22 lớp lệch mốc năm nhưng không mâu thuẫn**, nên mình giữ nguyên:
  - Phần lớn là do Wikipedia ghi năm sản xuất, còn v1 dùng năm model Bắc Mỹ. Ví dụ: Fiesta 2009–2017 so với 2011–2019; Veracruz 2006–2015 so với 2007–2012; Fiat 500, Ferrari 458 Spider, Maybach Landaulet.
  - Một số bài chỉ có khoảng năm chung cho mọi đời: ba lớp Audi TT, Express/Savana, Sprinter, Neon, Volvo XC90. Ngoài ra có bài chọn chưa đúng: Infiniti G, Ram C/V. Các lớp này chưa được xác minh đến mức đời xe.
- **9 lớp không đọc được năm từ infobox**: Virage (2 lớp), Veyron (2), Gallardo, McLaren 12C, Spyker C8 (2), Tesla Model S. Các lớp này cũng chưa được xác minh.
- **Xe rebadge hoặc đổi tên: 24/24 cặp được bài Wikipedia nhắc tới**, ví dụ Sprinter của Dodge, Mercedes và Freightliner; Eagle Talon và Mitsubishi Eclipse; QX56 và QX80.

## Ảnh hưởng tới kết quả (v1 → v2, trên tên Qwen công bố)

| | v1 | v2 |
|---|---:|---:|
| Flowers: đúng hoặc đồng nghĩa | 47,7% | 47,4% |
| Flowers: điểm SBERT trung bình, so với GT + đồng nghĩa | 0,816 | 0,815 |
| Cars: đúng hoặc đồng nghĩa | 58,0% | 58,7% |

Kết luận ở bước 1 vẫn giữ nguyên:
- **Flowers:** tên đồng nghĩa chỉ được khoảng 0,51 điểm khi so với tên GT, nhưng được 0,98 khi so với cả danh sách đồng nghĩa.
- **Cars:** tên sai dòng xe vẫn được 0,72 điểm.

## File

- `wiki_check_flowers_v1.json`: kết quả kiểm cho từng tên, kèm QID và nhãn Wikidata.
- `wiki_check_cars_v1.json`: kết quả của 3 lượt, kèm bài Wikipedia và các khoảng năm đọc được.
- `wiki_check_stats.json`: số request của lượt chạy cuối.
- Danh sách v2: `../flowers102_synonyms_v2.json` và `../cars196_synonyms_v2.json`. Mọi chỉnh sửa và bằng chứng của từng sửa đổi nằm trong `PATCHES` của `ma_nguon/*_synonyms_v2.py`.

Chạy lại (từ thư mục gốc Nexus; nếu đã có cache thì không cần mạng):

```powershell
.\.venv\Scripts\python.exe scripts\pilot_b_verify_wiki.py
.\.venv\Scripts\python.exe scripts\pilot_b_verify_cars_pass3.py
.\.venv\Scripts\python.exe scripts\pilot_b_synonyms.py v2
```

**Giới hạn:** Wikidata và Wikipedia không phải nguồn phân loại học chuẩn như POWO hay WFO. Việc chọn bài ở lượt 3 và duyệt alias là do mình (AI) làm. Lớp có độ tin cậy thấp vẫn cần người duyệt.
