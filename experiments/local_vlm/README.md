# Qwen3.5-9B local: Q4_K_M và Q8_0

Hai biến thể cùng model, thử tuần tự trên RTX 5070 Ti 16 GB. Đây là thí nghiệm
thay VLM của FiNDR, không phải tái lập nguyên Qwen2.5-VL-72B trong bài báo.

- `qwen35_9b_q4/`: trọng số 4-bit, phản hồi và kết quả riêng.
- `qwen35_9b_q8/`: trọng số 8-bit, phản hồi và kết quả riêng.
- `shared/`: vision projector F16 chung, runtime và kho model riêng.
- Không thay `.venv`, `pilot_a/run_local.py`, `upstream/FiNDR` hoặc kết quả cũ.
- Model GGUF từ Unsloth, revision và SHA256 cố định trong `download.py`.
- Tải trọng số cần mạng. Suy luận dùng **Ollama 0.40.16** có chữ ký Authenticode hợp lệ,
  server riêng tại `127.0.0.1:18766`, `OLLAMA_NO_CLOUD=1`;
  không gửi ảnh đến dịch vụ bên ngoài và không cần API key trả phí.

Bản llama.cpp b10000 đầu tiên bị Windows Smart App Control chặn DLL chưa ký
(`0xC0E90002`). Log thất bại được giữ lại; không tắt hoặc thay đổi chính sách bảo vệ.
Ollama được giải nén portable trong dự án, không chạy installer hay thêm service.
Kho model nằm trong dự án; Ollama có thể tạo khóa/cấu hình chuẩn ở `~/.ollama` nếu
chưa tồn tại. Dịch vụ Ollama có sẵn của người dùng không bị dừng hay sửa.

## Thiết kế cố định trước khi đánh giá

Pets: 111 ảnh discovery; Birds: 600 ảnh discovery sạch từ train. Mỗi model tự
suy luận metadata từ cùng ba ảnh đầu/giữa/cuối; không đưa tên GT, đường dẫn hay
tên dataset vào nội dung model nhận. Các ảnh chính dùng prompt chuyên gia từ
metadata thật. So sánh này bao gồm cả tác động của quantization lên metadata.

Đặt non-thinking, greedy (`temperature=0`), seed cố định, JSON có ràng buộc schema,
context 8192, xử lý một request mỗi lượt. Ollama nhận ảnh JPEG gốc và dùng tiền xử lý
vision của runtime; không áp dụng cờ 1024 image tokens của bản llama.cpp chưa chạy được.
Đây là các lựa chọn
triển khai riêng, không giả định bằng mặc định tác giả hoặc tối ưu mọi model.
Q4_K_M là lượng tử hóa hỗn hợp, không phải mọi tensor đều 4-bit; projector giữ F16.

Sau khi có đủ tên, giữ classifier tham chiếu: voter L/14, classifier B/16,
alpha 0.7, không chuẩn hóa prototype cuối, 10 seed tăng cường. Không chọn lại
tham số theo test. Không dùng classifier cải tiến đã tune bằng validation ở đây,
để tránh trộn ảnh hưởng VLM với thay đổi classifier.

## Chạy từ thư mục gốc Nexus

```powershell
.\.venv\Scripts\python.exe experiments\local_vlm\download.py
.\.venv\Scripts\python.exe experiments\local_vlm\download_ollama.py
# Smoke test: cùng 12 vị trí trải đều trên danh sách discovery của mỗi dataset.
.\.venv\Scripts\python.exe experiments\local_vlm\run_ollama.py infer --quant q4 --limit 12
.\.venv\Scripts\python.exe experiments\local_vlm\run_ollama.py infer --quant q8 --limit 12
# Sinh đủ tên, tiếp tục từ các phản hồi đã lưu; rồi đánh giá toàn bộ test.
.\.venv\Scripts\python.exe experiments\local_vlm\run_ollama.py all --quant q4
.\.venv\Scripts\python.exe experiments\local_vlm\run_ollama.py all --quant q8
.\.venv\Scripts\python.exe experiments\local_vlm\verify.py --quant q4
.\.venv\Scripts\python.exe experiments\local_vlm\verify.py --quant q8
.\.venv\Scripts\python.exe experiments\local_vlm\report.py
```

Không chạy hai server đồng thời. Script kiểm tra checksum model, ảnh và protocol;
nếu protocol đổi, phải tạo version thí nghiệm mới. JSON thiếu/lỗi không được bỏ qua
để báo điểm trên tập con. `--limit` chỉ để kiểm tra kỹ thuật, không tính cACC test.

`responses.json` giữ toàn bộ phản hồi, usage và thời gian; `records.json` chỉ xuất
khi đủ discovery. `evaluation.json` báo cACC/sACC trên toàn bộ test. Các file
`gpu_memory_*.json` là mức dùng VRAM toàn GPU được lấy mẫu mỗi giây, bao gồm desktop,
không phải VRAM riêng của model. 10 seed không đo biến thiên VLM độc lập.

`verification.json` xác nhận đủ ảnh, đúng ID/hash, đủ 10 seed, đúng nhãn test và
cACC tính lại khớp file dự đoán. Trên Windows, nếu gặp lỗi khóa file khi ghi JSON,
script dừng để giữ phản hồi đã lưu; kiểm tra file `.tmp` trước khi tiếp tục. Một lỗi
như vậy đã được khôi phục ở lượt Q4, giữ nguyên prompt và cấu hình.

Nguồn: [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B),
[GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF),
[llama.cpp b10000](https://github.com/ggml-org/llama.cpp/releases/tag/b10000).
[Ollama 0.40.16](https://github.com/ollama/ollama/releases/tag/v0.40.16).
