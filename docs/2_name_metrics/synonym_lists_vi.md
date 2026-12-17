# Pilot B, bước 1: danh sách đồng nghĩa cho Flowers và Cars

Ngày 21/11/2026. Bước này không gọi API và không cần ảnh. Thư mục này là bản sao; bản gốc nằm ở `outputs/pilot_b/`, mã ở `pilot_b/` và `scripts/pilot_b_synonyms.py`.

## Đã làm

1. **Danh sách đồng nghĩa v1**
   - [flowers102_synonyms_v1.json](../../outputs/pilot_b/synonyms/flowers102_synonyms_v1.json): 102 lớp. Mỗi lớp có bậc phân loại, tên khoa học và tên khoa học cũ (118 tên), tên thường gọi khác (186), tên nhóm rộng hơn (98) và các tên mơ hồ cần xem ảnh (32).
   - [cars196_synonyms_v1.json](../../outputs/pilot_b/synonyms/cars196_synonyms_v1.json): 196 lớp. Mỗi lớp có đời xe (khoảng năm của thế hệ), kiểu thân xe và cabin, mẫu tên khớp (264), xe rebadge hoặc đổi tên (24), dòng xe mẹ (65) và tên thay thế dạng đọc được (37).
   - Mỗi mục có ghi chú và mức tin cậy. Các lớp có độ tin cậy thấp: Prince of Wales Feathers, Cape Flower, Bolero Deep Blue, Mallow, Bromelia (Flowers) và hai lớp Dodge Caliber (Cars).
2. **Bộ so khớp theo luật** ([ma_nguon/matching.py](../../pilot_b/matching.py)) và 18 test.
3. **Áp lên tên Qwen tác giả công bố**: 306 ảnh discovery Flowers và 588 ảnh discovery Cars. Kết quả theo từng ảnh nằm trong `*_published_name_match_v1.csv`.

## Kết quả

### Flowers (306 ảnh)

| Loại | Số ảnh | % | Cosine SBERT với tên GT (như sACC) | Cosine max với GT + đồng nghĩa |
|---|---:|---:|---:|---:|
| Đúng tên lớp | 59 | 19,3 | 0,991 | 0,991 |
| **Đồng nghĩa** | **87** | **28,4** | **0,507** | **0,981** |
| Hẹp hơn (loài/giống trong lớp) | 72 | 23,5 | 0,551 | 0,770 |
| Rộng hơn | 17 | 5,6 | 0,509 | 0,679 |
| Loài khác cùng chi | 20 | 6,5 | 0,345 | 0,749 |
| Chưa rõ (cần xem ảnh) | 22 | 7,2 | 0,339 | 0,474 |
| Sai | 29 | 9,5 | 0,393 | 0,469 |
| Trung bình | 306 | 100 | 0,577 | 0,816 |

### Cars (588 ảnh)

| Loại | Số ảnh | % | Cosine với tên GT | Cosine max với GT + tên thay thế |
|---|---:|---:|---:|---:|
| Đúng tên lớp | 37 | 6,3 | 0,996 | 0,996 |
| Đồng nghĩa (cùng xe, cùng đời; tính cả rebadge) | 304 | 51,7 | 0,921 | 0,934 |
| Đúng dòng xe, thiếu hoặc khác phiên bản, hoặc thiếu năm | 63 | 10,7 | 0,834 | 0,847 |
| Đúng dòng xe, sai đời | 61 | 10,4 | 0,876 | 0,877 |
| Đúng dòng xe, sai kiểu thân hoặc cabin | 43 | 7,3 | 0,853 | 0,860 |
| Sai dòng xe | 80 | 13,6 | 0,722 | 0,727 |
| Trung bình | 588 | 100 | 0,880 | 0,889 |

## Nhận xét

- **Flowers khớp với giải thích của tác giả.** Có 28% ảnh nhận tên đồng nghĩa, phần lớn là tên khoa học, ví dụ "Helianthus annuus" cho Sunflower. Với sACC hiện tại, các tên này chỉ được khoảng 0,51 cosine, gần như bằng tên sai (0,39). Khi cho phép so với danh sách đồng nghĩa, chúng được 0,98. Điểm trung bình tăng từ 0,577 lên 0,816. Đây là bằng chứng định lượng đầu tiên cho thấy sACC thấp trên Flowers phần lớn là do thước đo.
- **Cars không khớp với giải thích đó.** Tên đồng nghĩa vốn đã được 0,92 nên dùng nhiều tên chỉ tăng thêm khoảng 0,01. Trường hợp rebadge kiểu "Mercedes/Dodge Sprinter" chỉ có 7 ảnh. Đáng chú ý hơn, **tên sai dòng xe vẫn được 0,72**, và tên sai đời được điểm gần bằng tên đúng. Nghĩa là trên Cars, sACC gần như không phân biệt được tên đúng với tên sai; vấn đề không nằm ở việc thiếu đồng nghĩa.
- Nếu tính theo luật chặt, chỉ chấp nhận tên đúng hoặc đồng nghĩa, tỷ lệ tên chấp nhận được trên discovery là 47,7% (Flowers) và 58,0% (Cars). Tỷ lệ khớp chuỗi tương ứng chỉ là 19,3% và 6,3%.

## Giới hạn

- Danh sách do Claude (AI) soạn từ kiến thức chung, **chưa đối chiếu Wikidata/POWO hay chuyên gia**. Nhãn của từng ảnh do luật gán và mới được rà tay một lượt.
- Đây là tên trên ảnh **discovery**, trước bước lọc bằng CLIP, chưa phải dự đoán trên test. Vì vậy các số trên **không phải sACC test**.
- Một số lớp Oxford có tên thường gọi mơ hồ, như Watercress, Geranium, Bromelia và Mallow; cần xem ảnh để quyết định.

## Cập nhật 22/11: đối chiếu Wikidata/Wikipedia → danh sách v2

Chi tiết trong [doi_chieu_wiki/README.md](wikipedia_crosscheck_vi.md).

- **Flowers:** gắn được 100/102 lớp với mục Wikidata. Xác định được *Bolero Deep Blue* là lisianthus (*Eustoma russellianum*). Sửa 24 tên sai hoặc mơ hồ, chuyển 12 tên "thường gọi" thực ra là tên chi sang nhóm rộng hơn, và thêm 39 tên đã duyệt từ Wikidata.
- **Cars:** 161/196 lớp có khoảng năm khớp với Wikipedia. Sửa 4 lớp (Monte Carlo, hai lớp Dodge Caliber, QX56, Lancer). 24/24 cặp rebadge được xác nhận.
- Kết luận ở bước 1 không đổi. Tỷ lệ đúng hoặc đồng nghĩa ở v2: Flowers 47,4%, Cars 58,7%.

## Cập nhật 22/11: đã tải Flowers và Cars

Dữ liệu nằm ở `datasets/flowers/` và `datasets/cars/cars_196/`. Bản kiểm tra là [du_lieu/data_check.json](../../outputs/pilot_b/data_check.json), do `scripts/pilot_b_check_data.py` tạo.

| | Flowers 102 | Cars 196 |
|---|---|---|
| Nguồn | Trang chính thức của Oxford VGG | Link của tác giả FiNDR trong README upstream. Link Stanford gốc đã chết (404) |
| Kiểm tra toàn vẹn | MD5 khớp với `flower102.py` của upstream (3/3 file) | Không có checksum chính thức; MD5 được ghi lại ở lần tải đầu (`a92b1ae2…`) |
| Ảnh | 8.189 ảnh (train 1.020, val 1.020, test 6.149) | test 8.041 ảnh; có annotation cho 8.144 ảnh train **nhưng không có ảnh train** |
| Discovery công bố | 306 ảnh, 3 ảnh/lớp, tất cả thuộc train hoặc val, **không trùng test** | 588 ảnh, 3 ảnh/lớp, nhãn khớp `cars_train_annos`, không ảnh nào trùng byte với test |

- Cả hai tập đều không có rò rỉ discovery sang test, khác với Birds. Vì vậy chấm trên toàn bộ test chính thức là so được với Table 1.
- Manifest để chấm lại nằm ở `outputs/manifests/flowers_published.json` và `cars_published.json`.
- Tên lớp 173 của Cars ghi "Ram CV" trong upstream nhưng là "Ram C/V" trong `cars_meta.mat`. Mình giữ tên của upstream.
- Thiếu ảnh train của Cars nên chưa tạo được discovery sạch hay validation từ train cho Cars. Nếu cần, có thể lấy từ một bản mirror (ví dụ HuggingFace) rồi đối chiếu với annotation.

## Cập nhật 22/11: chấm lại sACC đa tên trên test

Chi tiết trong [cham_lai_test/README.md](../../outputs/pilot_b/replay/README.md). Chạy local, không gọi API, 10 seed.

| | sACC gốc | sACC đa tên (v2) |
|---|---:|---:|
| Flowers: FiNDR / CLIP tên đúng | 56,64 / 77,85 | 78,19 / 79,89 |
| Flowers: khoảng cách | **21,2** | **1,7** |
| Cars: FiNDR / CLIP tên đúng | 83,51 / 90,18 | 84,63 / 90,36 |
| Cars: khoảng cách | **6,7** | **5,7** |

- cACC khớp Table 1 ở cả hai tập: Flowers 80,51 so với 79,8; Cars 56,66 so với 56,1.
- **Phát hiện lỗi trong upstream:** `data/car196.py` trừ 1 vào nhãn test hai lần, nên sACC Cars trong Table 1 (64,4 và 66,3) là điểm so với tên của lớp liền trước. Tính lại với nhãn lệch đi 1 thì ra đúng 64,33 và 66,29.
- Flowers: chấp nhận đồng nghĩa thì khoảng cách gần như biến mất. Cars: khoảng cách hầu như không thu hẹp.

## Bước tiếp theo

1. Nhờ người duyệt các mục có độ tin cậy thấp và các lớp chưa xác minh được.
2. Đã tải Flowers và Cars, đã chấm lại FiNDR và CLIP (xem trên).
3. Thu thập đầu ra của FineR và E-FineR để chấm lại theo cùng cách.
4. Với Cars, thử thêm một thước đo có cấu trúc (hãng / dòng / đời / kiểu thân) thay cho cosine SBERT.

Chạy lại (từ thư mục gốc Nexus): `.\.venv\Scripts\python.exe scripts\pilot_b_synonyms.py`
