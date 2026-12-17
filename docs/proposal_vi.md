# P04: FiNDR, nhận dạng hạt mịn không cần từ vựng bằng LMM có suy luận

> **Cập nhật kiểm toán 10/11/2026:** Xem [phân tích Pilot A](1_reproduction/analysis_vi.md) trước khi dùng các nhận định/dự toán bên dưới. Mã chính thức tính sACC bằng cosine Sentence-BERT, không phải tỷ lệ tên đúng; lọc tên bằng phiếu top-1 CLIP. Mười lượt đánh giá tái sử dụng cùng JSON tên, không gọi lại VLM mười lần. Đã phát hiện 600/600 ảnh Birds trong JSON công bố thuộc test chính thức; Pilot A sạch phải sinh tên lại từ train. Các mục bên dưới được giữ làm hồ sơ đề xuất ban đầu, không phải kết quả đã tái lập.

**Bài gốc:** Thinking Beyond Labels: Vocabulary-Free Fine-Grained Recognition using Reasoning-Augmented LMMs, CVPR 2026, Demidov và cộng sự (MBZUAI). arXiv 2512.18897.

## Tóm tắt đánh giá

| Tiêu chí | Đánh giá |
|---|---|
| Giá trị khoa học | Cao: chạm vào giả định lâu nay về "cận trên" của từ vựng do người đặt |
| Độ khó kỹ thuật | Trung bình |
| Mức cạnh tranh | Trung bình, chưa quá đông |
| Khả năng tái lập | Tốt: kho mã có sẵn, giấy phép MIT, gọi API với chi phí thấp |
| Kinh phí | Thấp |
| Khuyến nghị | **Một trong hai đề tài nên chọn nhất.** Rẻ, có điểm yếu đo được, có thể đưa về miền Việt Nam |

## 1. Bài báo giải quyết vấn đề gì

Phân loại hạt mịn là phân biệt các lớp rất giống nhau, như loài chim hay dòng xe. Thông thường cần chuyên gia đặt danh sách tên lớp. Bài toán không từ vựng bỏ danh sách đó: hệ thống chỉ có vài ảnh chưa nhãn và phải tự tìm ra tên lớp, sau đó phân loại ảnh mới.

Các phương pháp trước như FineR tách thành nhiều bước qua nhiều mô hình, nên lỗi lan truyền. FiNDR cho một LMM nhìn thẳng vào ảnh và suy luận ra tên.

## 2. Cách hoạt động

1. **Lấy siêu thông tin.** Đưa 3 ảnh ngẫu nhiên cho LMM, hỏi nhóm phân loại lớn, đơn vị phân loại và tên chuyên gia. Ví dụ: chim, loài, nhà điểu học.
2. **Đoán tên.** Với từng ảnh trong tập khám phá (3 ảnh mỗi lớp), LMM đóng vai chuyên gia và đưa ra một tên lớp. Hậu xử lý chuẩn hóa và loại tên hỏng.
3. **Lọc tên.** Dùng CLIP ViT-L/14 tính độ khớp trung bình giữa mỗi tên và toàn bộ ảnh khám phá, giữ tên điểm cao.
4. **Ghép thị giác và ngôn ngữ.** Với CLIP ViT-B/16, gán nhãn giả, tăng cường mỗi ảnh 10 lần, lấy trung bình thành nguyên mẫu ảnh, rồi trộn với nguyên mẫu văn bản theo hệ số α = 0,7.
5. **Suy luận.** Ảnh mới được gán theo cosine với bộ phân loại kết hợp, không cần gọi LMM nữa.

LMM dùng trong bài là Qwen2.5-VL-72B-Instruct qua OpenRouter.

## 3. Kết quả chính

| Phương pháp | Birds cACC/sACC | Cars | Dogs | Flowers | Pets | Trung bình |
|---|---:|---:|---:|---:|---:|---:|
| CLIP có tên đúng | 57,4 / 80,5 | 63,1 / 66,3 | 56,9 / 75,5 | 69,7 / 77,8 | 81,7 / 87,8 | 65,8 / 77,6 |
| E-FineR | 52,1 / 70,1 | 51,2 / 64,0 | 51,8 / 67,1 | 64,8 / 54,0 | 71,7 / 76,2 | 58,4 / 66,3 |
| **FiNDR** | 58,8 / 76,9 | 56,1 / 64,4 | 58,1 / 71,0 | 79,8 / 56,5 | 86,5 / 83,7 | 67,9 / 70,6 |

cACC đo độ gom cụm đúng, không quan tâm tên. sACC đo tên có đúng nghĩa hay không.

Trên Birds, lời nhắc thiết kế tốt đưa Qwen2.5-VL mã mở lên 76,65 sACC, tiệm cận Gemini 2.5 Flash có suy luận nội tại ở 78,04.

## 4. Điểm yếu cần nhìn thẳng

**Đây là phát hiện quan trọng nhất của phân tích này.** Bài nói FiNDR vượt cận trên là CLIP có tên đúng. Đọc kỹ bảng thì:

- Trung bình cACC: FiNDR 67,9 cao hơn CLIP 65,8, đúng.
- Theo từng bộ: FiNDR cao hơn ở 4 bộ, nhưng trên Cars thì 56,1 **thấp hơn** CLIP 63,1.
- Về sACC: FiNDR **thấp hơn** CLIP trên cả 5 bộ dữ liệu, trung bình 70,6 so với 77,6.

Tức khẳng định chỉ đúng với độ gom cụm, không đúng với độ đúng của tên lớp. Tác giả giải thích sACC thấp do thước đo chỉ chấp nhận một tên chuẩn, ví dụ "Helianthus annuus" và "sunflower", "Mercedes Sprinter" và "Dodge Sprinter". Giải thích này hợp lý nhưng chưa được đo định lượng. Khoảng trống này có thể thành đóng góp chính.

Các điểm yếu khác:

- Lời văn bài ghi Dogs tăng 6,3 và 3,9 so với E-FineR, còn dòng chênh lệch trong bảng ghi 0,2 và 0,4 vì so với kết quả tốt nhất từng có ở mỗi cột (SCD 57,9 và WordNet 70,6). Khi trích dẫn phải nói rõ so với ai.
- Trên Flowers, sACC 56,5 của FiNDR thấp hơn cả BLIP-2 (59,1).
- Tập khám phá được lấy đều 3 ảnh mỗi lớp, tức ngầm biết số lớp cân bằng, điều khó có trong thực tế.
- Năm bộ dữ liệu đều nổi tiếng, LMM có thể đã thấy trong huấn luyện. Khả năng trên miền lạ chưa rõ.
- Số tên cuối giữ lại là bao nhiêu khi không biết trước số lớp vẫn cần kiểm tra trong mã.

## 5. Bản đồ công trình liên quan

| Công trình | Đóng góp | Quan hệ |
|---|---|---|
| CaSED | Lọc danh từ từ cơ sở chú thích | Baseline từ vựng cố định |
| FineR | Mô tả rồi suy luận bằng LLM | Tiền thân, đa bước |
| E-FineR | Thêm ngữ cảnh theo lớp bằng LLM, cùng tác giả, ICCV 2025 Workshop | Tiền thân trực tiếp |
| RAR | Truy xuất rồi xếp hạng cho MLLM | Hướng song song |
| P03 Conti | Thước đo thế giới mở | Bổ sung thước đo |
| GRASP-HO | Khung sinh mở cho tương tác người-vật | Lan sang tác vụ khác |

## 6. Khoảng trống có thể khai thác

1. **sACC đa tên.** Xây từ điển đồng nghĩa tự động từ Wikidata và LLM, đo lại toàn bộ phương pháp. Kiểm chứng trực tiếp giải thích của tác giả.
2. **Tập khám phá mất cân bằng và số lớp chưa biết.** Thiết lập thực tế hơn, nhiều khả năng làm tụt điểm mạnh.
3. **Hợp nhất tên đồng nghĩa.** Khi một lớp có nhiều tên, hợp nhất thay vì coi là nhiều lớp.
4. **Suy luận chéo ảnh.** Cho LMM nhìn nhóm ảnh cùng cụm thay vì từng ảnh riêng để sinh tên ổn định.
5. **Miền tri thức mỏng.** Động thực vật Việt Nam, nơi LMM ít dữ liệu. Có thể ghép công cụ tìm kiếm của P02.

## 7. Yếu tố liên quan

- **Dữ liệu:** 5 bộ công khai, nhỏ.
- **Mã:** `demidovd98/FiNDR`, giấy phép MIT, đã kiểm tra kho có mã đánh giá và cấu hình.
- **Hạ tầng:** một GPU cho CLIP, LMM qua API. Có thể chạy LMM tại chỗ nếu có 2 GPU lớn.
- **Nhân lực:** 3 đến 4 người. Không cần chuyên gia RL.
- **Rủi ro:** tác giả gốc tiếp tục ra bản nâng cấp vì đây là chuỗi nghiên cứu của họ; giá API thay đổi.

## 8. Thời gian

| Giai đoạn | Thời lượng |
|---|---|
| Tái lập | 2 tuần |
| Pilot | 4 tuần |
| Phát triển chính | 7 tuần |
| Đánh giá, viết bài | 4 tuần |
| **Tổng** | **Khoảng 4 tháng (17 tuần)**, vừa bằng thời gian tới ICCV 2027 và chưa trừ Tết, nên muốn kịp thì phải thu hẹp phạm vi |

## 9. Kinh phí

Một lượt tái lập đầy đủ cần 655 lớp nhân 3 ảnh nhân 10 lần chạy, tức 19.650 lượt gọi. Với giả định 2.000 token vào và 800 token ra mỗi lượt, tính theo giá 0,80 và 1,00 USD cho một triệu token, chi phí khoảng 47 USD. Pilot A chỉ chạy Birds và Pets nên tốn khoảng 17 USD, dự toán để 50 USD cho các lần chạy thử.

| Hạng mục | RTX 4090 (giờ) | A100 (giờ) | Lưu trữ (GB-tháng) | API và dịch vụ (USD) | Tổng tiền mặt có dự phòng 20% (USD) | Quy ra triệu đồng | Công (người-tháng) | Phụ cấp nếu có trả (triệu đồng) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pilot A | 40 | 0 | 100 | 50 | 97 | 2,6 | 1 | 5,0 |
| Pilot B | 60 | 0 | 100 | 80 | 145 | 3,8 | 2 | 10,0 |
| Pilot C | 120 | 0 | 200 | 40 | 146 | 3,9 | 2 | 10,0 |
| Toàn bộ | 300 | 50 | 1.200 | 400 | 926 | 24,5 | 15 | 75,0 |


## 10. Phương án pilot

**Pilot A, tái lập có kiểm toán (2 tuần).** Chạy lại trên Birds và Pets, lưu toàn bộ tên sinh ra. Thành công khi lệch cACC không quá 1,5 điểm. Thống kê tỉ lệ tên đúng, đồng nghĩa, sai.

**Pilot B, sACC đa tên (4 tuần).** Xây danh sách đồng nghĩa cho Flowers và Cars, chấm lại FineR, E-FineR, FiNDR, CLIP. Thành công khi khoảng cách sACC giữa FiNDR và CLIP thu hẹp có ý nghĩa, hoặc chứng minh được rằng không thu hẹp, kết quả nào cũng công bố được.

**Pilot C, thiết lập thực tế (4 đến 5 tuần).** Tập khám phá phân bố đuôi dài, không biết số lớp, thêm miền lạ như cây thuốc Việt Nam. Đề xuất bước hợp nhất tên. Thành công khi vượt FiNDR gốc trong thiết lập này ít nhất 3 điểm cACC.

## 11. Khuyến nghị

Chọn P04 làm đề tài chính, nhập P03 làm khung đánh giá. Làm Pilot A và B song song trong 4 tuần đầu. Đề cương nộp bài: "Khẳng định vượt cận trên có đứng vững không, và cách thực sự vượt qua trong điều kiện thực tế".

## Nguồn

- [Bài CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Demidov_Thinking_Beyond_Labels_Vocabulary-Free_Fine-Grained_Recognition_using_Reasoning-Augmented_LMMs_CVPR_2026_paper.html), [arXiv đầy đủ](https://arxiv.org/html/2512.18897v1)
- [E-FineR](https://arxiv.org/pdf/2507.23070), [Công trình liên quan](https://fugumt.com/fugumt/paper_check/2512.18897v1_enmode)
- [Giá Qwen2.5-VL-72B trên OpenRouter](https://www.llmreference.com/provider/openrouter/qwen2.5-vl-72b)
