# Pilot A: phân tích trước tái lập

Ngày kiểm toán: 10/11/2026, Asia/Saigon. Phạm vi: Birds và Pets.

## Kết luận quyết định cách chạy

1. Chạy toàn bộ CLIP, tăng cường ảnh, ghép prototype, dự đoán và đo chỉ số trên máy này. Chưa gửi bất kỳ yêu cầu suy luận API nào.
2. Dùng đầu ra Qwen do tác giả công bố để kiểm tra phần local. Đây là **replay đầu ra công bố**, không phải sinh lại bằng Qwen.
3. **Birds có vấn đề chia tập:** 600/600 ảnh trong `birds_qwen.json` khớp ảnh thuộc test chính thức CUB-200-2011. Pets có 0/111 ảnh thuộc test. Kết luận này được tính trực tiếp từ file gốc có checksum, không suy ra từ tên thư mục.
4. Chuẩn bị lại 600 ảnh Birds từ train, 3 ảnh/lớp, seed 1; giữ nguyên 5.794 ảnh test. Chỉ tập này dùng cho lần chạy VLM mới.
5. Có thể kiểm tra kỹ thuật bằng tên Birds đã công bố trên **5.194 ảnh test còn lại**, sau khi loại 600 ảnh discovery. Kết quả này phải ghi là chẩn đoán trên tập test thay đổi; không dùng ngưỡng ±1,5 điểm để tuyên bố tái lập Table 1.

## Nguồn và phiên bản

- [Bài báo arXiv v1](https://arxiv.org/pdf/2512.18897v1), đã tải về `assets/FiNDR_arxiv_v1.pdf`, 15 trang. Đã đọc phần phương pháp, thực nghiệm, phụ lục và kiểm tra hình các trang 5, 6, 11, 12 bằng render. Liên kết CVPR trong tài liệu cũ trả HTTP 403, vì thế phân tích này không giả định đã đối chiếu bản camera-ready CVPR.
- [Mã FiNDR chính thức](https://github.com/demidovd98/FiNDR/tree/93ca20b70fdee7430d3ddada6544ce359b6ed8d3), commit `93ca20b70fdee7430d3ddada6544ce359b6ed8d3`. Bản clone nguyên trạng ở `upstream/FiNDR`, giấy phép MIT.
- [CUB chính thức](https://data.caltech.edu/records/65de6-vp158), MD5 `97eceeb196236b17998738112f37df78`.
- [Oxford Pets chính thức](https://www.robots.ox.ac.uk/~vgg/data/pets/), MD5 ảnh `5c4f3ee8e5d25df40f4fd59a7f44e54c`, annotation `95a8c909bbe2e81eed6a22bccdf3f68f`.
- File tải, URL và SHA256 được lưu trong `assets/*.provenance.json`. Bản sao CUB từ Hugging Face chỉ được chấp nhận sau khi MD5 trùng nguồn Caltech.

## Bài báo đề xuất gì

FiNDR khám phá từ vựng từ ít ảnh chưa nhãn, rồi xây bộ phân loại bằng CLIP. Qwen suy ra ngữ cảnh và tên; encoder lớn lọc tên; encoder nhỏ ghép thông tin ảnh và chữ. Phương trình (3) mô tả điểm trung bình; (5) trộn hai prototype; (6) dùng cosine. Table 1 báo Birds 58,8/76,9 và Pets 86,5/83,7 cACC/sACC, trung bình 10 lượt. Phụ lục minh họa prompt chính ngắn và một prompt service riêng. [Nguồn: bài báo, §3–4, Appendix A.1–A.2.](https://arxiv.org/pdf/2512.18897v1)

Phần còn lại dưới đây là phân tích **mã đã phát hành và dữ liệu tải về**, cùng các quyết định của bản triển khai local.

## Thuật toán thực sự trong mã phát hành

### 1. Discovery và nguồn tên

`data/generate_classnames.py` bật Qwen trả phí, model ID `qwen/qwen2.5-vl-72b-instruct`. Meta được lấy **một lần cho dataset** với ảnh đầu, giữa, cuối của danh sách duyệt thư mục; không phải một lần meta cho mỗi ảnh. Đây cũng không phải phép lấy mẫu ngẫu nhiên rõ ràng như mô tả bằng lời.

Cấu hình mặc định là `MAIN_PROMPT_TYPE="basic"`, `PROMPT_DESIGN="base_meta-category_expert"`. Có vai chuyên gia và một câu hỏi tên đối tượng. Nhánh `step_by_step` có tồn tại nhưng không được bật mặc định. Không tự ý bật nhánh đó trong replay rồi gọi là cùng cấu hình.

Sau mỗi main response, mã gọi lại **cùng Qwen 72B bằng văn bản** để trích xuất tên sang dictionary. Đây là service inference thật, không chỉ là hàm làm sạch chuỗi. Mã còn dùng `eval(response_text)` để đọc dictionary; bản local không thực thi đầu ra mô hình dưới dạng mã.

`eval.py` lấy top-1 theo khóa ưu tiên `0`, `1`, `a`, chỉ nhận bản ghi có cả hai cờ thành công. Sau đó xóa `*`, `_`, dấu nháy và loại trùng phân biệt hoa thường. Nó không dùng một danh sách GT để hợp nhất đồng nghĩa. Các thao tác `.title()` ở nhánh in thống kê không được nhầm với từ vựng classifier thực tế.

Đã kiểm kê: Birds 600 bản ghi, 259 tên duy nhất; Pets 111 bản ghi, 56 tên duy nhất; không có bản ghi bị loại bởi cờ thành công. Các cờ do tác giả lưu không đủ chứng minh main/service không từng lỗi: mã tái sử dụng biến `success` khi ghi cả hai trường. Vì vậy lưu nguyên phản hồi và nguồn là cần thiết.

### 2. Lọc tên và gán nhãn giả

Nhánh thực thi là `modality='cross'`, không phải nhánh `single`. CLIP **ViT-L/14** mã hóa ảnh discovery và tên thô. Với từng ảnh:

`assignment[i] = argmax_j normalize(image_L14[i]) · normalize(text_L14[j])`.

Chỉ các tên thắng ít nhất một phiếu được giữ. Số lớp cuối do số tên nhận phiếu quyết định; không đặt top-K bằng số lớp GT. Mã không thực hiện ranking bằng trung bình cosine toàn tập, và không có ngưỡng giữ tên công khai tương ứng với mô tả đó.

Chính phiếu L/14 này cũng nhóm các ảnh dùng để tạo prototype B/16. Không gán lại nhãn giả bằng B/16. Thay điểm này sẽ thay thuật toán.

### 3. Tăng cường và prototype

`get_tta_exemplars` tạo **11 view/ảnh**: một ảnh Resize(240)+CenterCrop(224), cộng 10 ảnh Resize(240)+RandomCrop(224,padding=16)+RandomHorizontalFlip(0.5). Nội suy bicubic. Tất cả view dùng CLIP mean/std.

ViT-B/16 mã hóa từng view, chuẩn hóa từng vector trước, rồi lấy trung bình trên toàn bộ view của toàn bộ ảnh nhận cùng pseudo-label. Không chuẩn hóa lại trung bình ảnh.

Text B/16 dùng **tên thô**, không thêm mặc định `a photo of a ...`, không dùng các câu E-FineR. Vector chữ được chuẩn hóa. Classifier là `0.7 * text + 0.3 * mean_image`.

`main_eval` chuẩn hóa vector ảnh test, nhưng **không chuẩn hóa classifier sau khi trộn**. Phép tính thực tế là dot product với mixed prototype, không phải cosine hoàn chỉnh. Bản local bảo toàn điều này; sửa thành cosine sẽ là một biến thể, cần báo riêng.

### 4. Tiền xử lý Pets khác Birds

Birds discovery để bỏ phiếu và test dùng CLIP mean/std. Pets ở hai bước đó dùng **ImageNet mean/std**, theo `data/pet37.py:_transform`. TTA của cả hai vẫn dùng CLIP mean/std. Đây là sự không đồng nhất trong mã, nhưng thay nó âm thầm sẽ cản trở đối chiếu số liệu. Bản local giữ nguyên và có test riêng.

### 5. cACC và sACC

cACC lập bảng số lượng giữa cluster dự đoán và lớp GT, tìm ghép một-một tối ưu bằng Hungarian. Nó bất biến với việc đổi số hiệu cluster, nhưng phạt khi một lớp bị tách nhiều cluster. Không cần một lời gọi mô hình ngoài máy.

sACC trong mã là trung bình cosine của embedding **`sentence-transformers/all-mpnet-base-v2`** giữa tên dự đoán của từng ảnh và tên GT tương ứng. Không Hungarian trước khi chấm tên, không ngưỡng đúng/sai, không đổi `(cos+1)/2`, không phải exact-match. Việc mã hóa một lần các tên duy nhất rồi tra lại theo từng ảnh giữ nguyên trọng số số lượng ảnh.

Do đó cách diễn giải cũ rằng sACC “chỉ chấp nhận một tên đúng” là sai. Nó đã thưởng một phần cho tên gần nghĩa, nhưng vẫn phụ thuộc vào encoder và một tên GT đại diện. Từ số sACC không thể suy ra trực tiếp bao nhiêu phần trăm ảnh được gọi tên chính xác. Kiểm toán `đúng / đồng nghĩa / sai / chưa rõ` là một phép đánh giá riêng, cần bằng chứng, không được gán tự động mọi tên khác GT thành sai.

### 6. Mười lượt chạy và chi phí

`run/eval_birds.sh` và `run/eval_pets.sh` gọi 10 lượt. Trong `eval.py`, JSON tên và thư mục discovery không thay đổi qua lượt; thay đổi chủ yếu do tăng cường ảnh và RNG. Không có gọi API trong vòng lặp này. Vì vậy 10 lượt không tương đương 10 lần sinh tên độc lập, cũng không đo được biến thiên nhà cung cấp VLM.

Nếu làm lại toàn bộ discovery cho cả hai tập theo mã gốc, chưa tính retry: 2 meta + 711 main + 711 service = **1.424 request**. Theo ràng buộc hiện tại, bỏ service API, yêu cầu main trả JSON rồi parse local: **713 request** dự kiến. Đây là số request, không phải báo giá; token ảnh, token trả lời, provider và retry chưa biết. Lần làm việc hiện tại: **0 request suy luận**.

## Kiểm toán chia tập: bằng chứng và cách xử lý

`outputs/audit/birds_data.json` liệt kê đủ 600 khóa trùng test. Ví dụ tên `Horned_Puffin_0050_100645.jpg` ánh xạ tới image ID 6157, label 105, official split=test. Việc prefix thư mục discovery là 105 nhưng thư mục CUB là 106 là do offset chỉ số; phép ánh xạ sử dụng tên ảnh gốc và annotation, không dựa vào offset đó.

Trong mã tạo discovery Birds, dataset khởi tạo bằng `BirdDataset(..., train=False)`. Điều này phù hợp với phát hiện trên, nhưng **không chứng minh được chính xác cấu hình tác giả đã dùng để tạo Table 1**. Không có archive đầy đủ các run/seed để kết luận xa hơn.

Ba manifest phục vụ ba mục đích:

| Manifest | Discovery | Test | Ý nghĩa |
|---|---:|---:|---|
| `pets.json` | 111 ảnh trainval đã công bố | 3.669 | Replay local, có thể đối chiếu mốc Pets |
| `birds_published_holdout.json` | 600 ảnh test đã công bố | 5.194 ảnh test khác | Chẩn đoán kỹ thuật, không phải tái lập Table 1 |
| `birds.json` | 600 ảnh train mới, seed 1 | 5.794 | Pilot A sạch; chờ VLM |

Các nhãn GT chỉ dùng để thiết lập split cân bằng, baseline và chấm điểm. Không đưa tên file có nhãn, đường dẫn thư mục, tên dataset hay GT vào nội dung gửi VLM. Các job tham chiếu ảnh bằng ID vô nghĩa và chỉ gửi byte ảnh khi chạy API sau.

## Ranh giới API và thay đổi cần khai báo

`pilot_a.vlm_boundary` chỉ xuất kế hoạch và nhập kết quả, không có HTTP client hay lệnh gửi request. Hai meta job dùng prompt gốc. Khi có meta response, `build-main` tạo prompt hỏi tên + vai chuyên gia, **thêm yêu cầu JSON một trường `class_name`**. Đây là biến thể có chủ ý để đáp ứng “chỉ VLM gọi API, phần khác local”; không được gọi nó là replay prompt tuyệt đối.

Parser local chỉ chấp nhận JSON hợp lệ, một tên, không khóa trùng, không `eval`, không đoán tên từ câu văn mơ hồ. Nếu không hợp lệ, lưu lỗi và dừng việc phát hành records để đánh giá; không âm thầm làm mất ảnh hoặc bịa tên. Raw response và metadata provider/usage được giữ khi nhập.

Muốn giữ nguyên service inference của tác giả mà vẫn không gọi API service thì phải bổ sung một LLM local và đánh giá tác động riêng. Không giả định parser quy tắc tương đương hoàn toàn với Qwen 72B.

## Giới hạn của kết luận khoa học

So sánh FiNDR với CLIP tên GT không chỉ thay nguồn tên. Trong mã, baseline GT là text-only, còn FiNDR dùng thêm ảnh discovery và prototype ghép. Vì vậy kết quả vượt baseline chưa tách được lợi ích của tên mới khỏi lợi ích của ghép thị giác-ngôn ngữ và encoder L/14 ở bước bỏ phiếu. “Upper bound” ở đây là tên gọi cho baseline, không phải một cận toán học. Muốn kiểm chứng riêng giả thuyết về từ vựng, cần đối chứng cùng cơ chế ghép nhưng dùng tên GT; đó là thí nghiệm bổ sung, không trộn vào số replay hiện tại.

Ba ảnh mỗi lớp là thiết kế benchmark có dùng nhãn khi tạo tập, dù classifier không nhìn nhãn. Nó không chứng minh hệ thống tự khám phá đầy đủ trong dữ liệu mất cân bằng. Mười lượt trên cùng ảnh và cùng tên chỉ đo một phần biến thiên tính toán. Việc LMM có từng thấy benchmark trong huấn luyện hay không chưa được kiểm chứng ở đây. Không suy ra xác suất tên đúng từ cosine sACC.

## Khác biệt kỹ thuật của bản local

- Windows paths và manifest rõ ràng thay cho duyệt thư mục phụ thuộc hệ điều hành.
- Sắp thứ tự tên cố định thay `list(set(...))`. Có thể đổi tie-breaking trong trường hợp điểm bằng nhau.
- Seed 1–10 tách biệt và ghi lại; mã gốc seed một lần rồi để RNG chạy tiếp. Báo mean và sample standard deviation; không giả định khớp từng bit.
- Chia batch và cache embedding thay vì giữ mọi ảnh TTA trên GPU. FP16 CLIP theo cách nạp chuẩn của CLIP trên CUDA; không train/fine-tune.
- Python 3.12/PyTorch 2.7.1 CUDA 12.8 thay môi trường cũ Python 3.9/PyTorch 2.1, vì GPU RTX 5070 Ti. Phiên bản cài thực tế lưu bằng pip freeze.
- Cache định danh theo hash manifest, code, model, runtime/device; không dùng lại khi nguồn thay đổi. Luồng đánh giá tắt kết nối mạng trong tiến trình và dùng đường dẫn trọng số local.

Kiểm chứng thực tế: dùng thân hàm classifier upstream với adapter thứ tự set cố định, cùng ảnh và seed, cho classifier bằng chính xác và dự đoán Pets khớp 100%. Lượt kiểm tra ban đầu không cố định thứ tự set cho số tên được chọn khác; vì vậy không được bỏ qua điều kiện thứ tự tên trong phát biểu tương đương. Bản cuối giữ bỏ phiếu từng ảnh và mã hóa toàn bộ danh sách tên cùng lúc như upstream. SBERT được cố định revision `e8c3b32edf5434bc2275fc9bab85f82640a19130`.

## Điều kiện báo cáo

Pets replay chỉ đạt tiêu chí cACC nếu trung bình 10 lượt lệch không quá 1,5 **điểm phần trăm** so với 86,5. Kết quả replay không chứng minh VLM mới đạt cùng chất lượng. Birds clean chỉ có thể kết luận sau khi có phản hồi VLM cho 600 ảnh train mới. Chẩn đoán Birds holdout không được gắn cờ pass/fail Table 1.

Kết quả định lượng, dự đoán mỗi ảnh, từ vựng giữ/lọc và classifier sẽ nằm trong `outputs/results` và `outputs/classifiers`. Bảng review tên để trạng thái `pending` đến khi có kiểm chứng; không trình bày số đồng nghĩa/sai chưa được xác nhận như kết quả thực nghiệm.

Kết quả đã hoàn tất được tổng hợp trong [PILOT_A_RESULTS.md](results_vi.md).
