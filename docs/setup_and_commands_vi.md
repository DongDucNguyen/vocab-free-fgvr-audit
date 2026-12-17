# FiNDR Pilot A — local trước, VLM API sau

Phân tích chi tiết và các sai khác giữa bài/mã: [docs/PILOT_A_ANALYSIS.md](1_reproduction/analysis_vi.md).

Kết quả đã chạy và trạng thái bàn giao: [docs/PILOT_A_RESULTS.md](1_reproduction/results_vi.md).

Cải tiến local ngày 13/11: [phân tích và kết quả Pets](1_reproduction/classifier_improvements_vi.md). B/16 đạt 88,28 cACC / 84,58 sACC; L/14 đạt 89,86 / 85,64 trên test sau khi khóa cấu hình bằng 740 ảnh validation có nhãn. Không gọi API. Đây là thí nghiệm cải tiến riêng, giữ nguyên bản tái lập.

Tuần 2 (21/11): [kiểm toán tên + cải tiến trên Birds](lab_notebook_vi.md). Trên Birds, chỉ L/14 còn giữ được mức tăng (63,46 / 78,88, tức +5,76 cACC); các thay đổi riêng cho B/16 không chuyển được từ Pets sang. Phần gửi VLM qua API đã viết xong nhưng chưa chạy.

Tuần 3 (24/11): [Pilot B, chấm lại FineR, E-FineR, FiNDR và CLIP trên Flowers/Cars](lab_notebook_vi.md). Phát hiện lỗi lệch nhãn Cars dùng chung trong cả ba repo; sACC đa tên thu hẹp khoảng cách CLIP − FiNDR trên Flowers từ 21,2 xuống 1,7 điểm.

Tuần 4 (06/12): [Pilot A với tên VLM sinh mới qua OpenRouter](lab_notebook_vi.md). Có 824 request, tốn 0,19 USD.
- Birds sạch đạt tiêu chí ±1,5: cACC 58,08 so với 58,8.
- Pets theo đúng quy trình gốc không đạt (79,34 so với 86,5). Nguyên nhân là metadata do Qwen tự tạo (`animal / species`).
- Với metadata thủ công của upstream (`pet / breed`), Pets đạt 86,93. Biến thể này là phân tích bổ sung.

Thử VLM hoàn toàn local: [Qwen3.5-9B Q4_K_M và Q8_0](../experiments/local_vlm/README.md),
[kết quả quan sát](../experiments/local_vlm/RESULTS.md). Hai bản dùng thư mục riêng, runtime
Ollama có chữ ký hợp lệ và cùng classifier FiNDR gốc để so sánh nguồn tên. Đây là
biến thể thay Qwen2.5-VL-72B, không thay thế trạng thái tái lập VLM gốc bên dưới.

Chạy classifier cải tiến đã lưu trên một ảnh:

```powershell
.\.venv\Scripts\python.exe -m pilot_a.predict --classifier outputs/improvement/pets_v1/classifiers/overall/seed_1.pt --image <duong_dan_anh>
```

**Chưa gọi API suy luận.** Các lệnh local chặn kết nối mạng. Tải dữ liệu/trọng số là bước chuẩn bị riêng.

**Phát hiện cần biết:** 600 ảnh Birds trong JSON tác giả thuộc test chính thức. `birds.json` dùng 600 ảnh train mới và chờ VLM; `birds_published_holdout.json` chỉ dùng để kiểm tra kỹ thuật trên 5.194 ảnh test còn lại. Pets có 111 ảnh discovery không trùng test.

## Môi trường Windows

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install setuptools==78.1.0 wheel
.\.venv\Scripts\python.exe -m pip install -r requirements-local.txt
.\.venv\Scripts\python.exe -m pip install --no-build-isolation git+https://github.com/openai/CLIP.git@a1d071733d7111c9c014f024669f959182114e33
```

Không cài toàn bộ `upstream/FiNDR/envs/pip_requirements.txt`: đó là môi trường lớn có nhiều thành phần không cần cho Pilot A và wheel Linux/GPU cũ.

## Tải và chuẩn bị

```powershell
git clone https://github.com/demidovd98/FiNDR.git upstream/FiNDR
git -C upstream/FiNDR checkout 93ca20b70fdee7430d3ddada6544ce359b6ed8d3
.\.venv\Scripts\python.exe scripts/download_assets.py --only data
# Nếu nguồn gốc chậm: thêm --mirror; vẫn bắt buộc MD5 trùng nguồn gốc.
.\.venv\Scripts\python.exe scripts/download_assets.py --only models
.\.venv\Scripts\python.exe -m pilot_a.prepare --dataset all
```

## Chạy local

Chạy trọn quy trình local, kiểm tra với hàm gốc và xuất báo cáo:

```powershell
.\.venv\Scripts\python.exe scripts/run_pilot_a.py
```

Hoặc chạy từng bước:

```powershell
# Replay Pets bằng tên tác giả; 10 lượt tăng cường, không gọi VLM.
.\.venv\Scripts\python.exe -m pilot_a.run_local --dataset pets --runs 10

# Birds diagnostic: tập test đã loại discovery, không so pass/fail Table 1.
.\.venv\Scripts\python.exe -m pilot_a.run_local --dataset birds --runs 10 --manifest outputs/manifests/birds_published_holdout.json --tag published_holdout

# Chuẩn bị tất cả đặc trưng cho Birds sạch, chờ tên từ API sau.
.\.venv\Scripts\python.exe -m pilot_a.run_local --dataset birds --runs 10 --prepare-only

.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
.\.venv\Scripts\python.exe scripts/finalize_report.py
```

Kết quả: `outputs/results/<dataset>/<tag>/summary.json`; có dự đoán và chỉ số mỗi lượt. Đặc trưng cache ở `outputs/features`, classifier ở `outputs/classifiers`. Chạy lại cùng cấu hình sẽ dùng cache; nếu thay code/manifest/trọng số thì cache tách mới. Batch mặc định 32, có thể dùng `--batch-size 64` khi đủ VRAM.

## Chỗ nối VLM để sau

```powershell
.\.venv\Scripts\python.exe -m pilot_a.vlm_boundary plan --dataset birds
.\.venv\Scripts\python.exe -m pilot_a.vlm_boundary plan --dataset pets

# Sau khi có kết quả metadata từ VLM:
.\.venv\Scripts\python.exe -m pilot_a.vlm_boundary build-main --dataset birds --input meta_birds.json

# Sau khi có đủ main responses (xem schema bên dưới):
.\.venv\Scripts\python.exe -m pilot_a.vlm_boundary import --dataset birds --input responses_birds.json --tag fresh
.\.venv\Scripts\python.exe -m pilot_a.run_local --dataset birds --records outputs/imported/birds/fresh/records.json --tag fresh
```

Các lệnh này **không gửi API**. `outputs/vlm_pending` chứa meta jobs, số request và bảng ánh xạ ảnh local. `main_jobs.json` chỉ được tạo sau khi có meta response thật, không điền meta GT thay cho VLM.

Response file là object theo `custom_id`; mỗi giá trị gồm `raw_text`, `model`, cùng `provider`, `usage`, `request_id` nếu dịch vụ trả về. `raw_text` phải là JSON `{"class_name":"..."}`. Lưu toàn bộ response gốc trước khi chuyển đổi. Không đặt API key trong file này hay source code.

Mẫu cấu trúc (chỉ minh họa, không phải kết quả):

```json
{
  "<custom_id từ main_jobs.json>": {
    "raw_text": "{\"class_name\":\"<tên VLM trả về>\"}",
    "model": "qwen/qwen2.5-vl-72b-instruct",
    "provider": "<provider thực tế>",
    "usage": {},
    "request_id": "<request id>"
  }
}
```

Main prompt thêm ràng buộc JSON để bỏ service API; đây là thay đổi protocol có ghi nhận. Tổng dự kiến 713 request ảnh/meta cho hai tập, chưa tính retry; hiện tại 0 request. Chưa thể gọi Pilot A đầy đủ hoàn tất trước khi sinh lại và kiểm toán tên trên tập Birds sạch. *(Cập nhật 06/12: đã chạy và kiểm toán xong, xem [week4/README.md](lab_notebook_vi.md).)*

