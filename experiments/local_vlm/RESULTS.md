# Kết quả thử Qwen3.5-9B local

Hai mức lượng tử hóa cùng model; không dùng API suy luận bên ngoài.

| Model | Dataset | Discovery đã xử lý | Giây/ảnh (trung vị) | cACC | sACC |
|---|---|---:|---:|---:|---:|
| q4 | pets | 111/111 | 0.23 | 80.79 ± 0.14 | 82.96 ± 0.08 |
| q4 | birds | 600/600 | 0.23 | 50.84 ± 0.21 | 70.08 ± 0.14 |
| q8 | pets | 111/111 | 0.28 | 80.79 ± 0.14 | 82.96 ± 0.08 |
| q8 | birds | 600/600 | 0.28 | 51.58 ± 0.17 | 72.08 ± 0.09 |

VRAM toàn GPU cao nhất quan sát cho q4: **7597 MiB**.

VRAM toàn GPU cao nhất quan sát cho q8: **10792 MiB**.

Classifier giữ nguyên B/16 alpha=0,7 của bản replay. Điểm là trung bình 10 seed tăng cường,
tái sử dụng một bộ tên VLM. Birds dùng discovery train sạch và toàn bộ 5.794 ảnh test;
không so trực tiếp với Birds published_holdout 5.194 ảnh. Pets dùng 3.669 ảnh test.

Thời gian bao gồm xử lý ảnh, prompt và sinh JSON tại localhost. VRAM bao gồm desktop và
các ứng dụng khác. Các số này không chứng minh model nào tốt nhất ở mọi dữ liệu.

## Kiểm tra tên và metadata

- pets: tên giữa Q4 và Q8 trùng sau bỏ khác biệt hoa/thường/khoảng trắng ở 102/111 ảnh (91.89%). Đây là **độ đồng thuận**, không phải độ chính xác.
- q4 pets: category=`animal`, unit=`species`, 45 tên duy nhất trước lọc.
- q8 pets: category=`animal`, unit=`species`, 47 tên duy nhất trước lọc.
- birds: tên giữa Q4 và Q8 trùng sau bỏ khác biệt hoa/thường/khoảng trắng ở 440/600 ảnh (73.33%). Đây là **độ đồng thuận**, không phải độ chính xác.
- q4 birds: category=`bird`, unit=`species`, 293 tên duy nhất trước lọc.
- q8 birds: category=`bird`, unit=`species`, 269 tên duy nhất trước lọc.

Metadata Pets có thể chọn `species` thay vì `breed`, dẫn đến tên chung như
`Felis catus` hoặc `Canis lupus familiaris`. Không sửa metadata theo GT hoặc chọn lại prompt
sau khi đọc test trong thí nghiệm này. Muốn sửa cần một biến thể và validation riêng.

Pets replay Qwen2.5-VL-72B của tác giả: 85,03 cACC / 83,63 sACC, cùng test và classifier.
Đây là đối chiếu thực nghiệm với artifact công bố, không phải hai VLM được chạy cùng runtime/prompt.
Không so các số này với 89,86 / 85,64 của classifier L/14 đã tune như thể chỉ thay VLM.

Đã dùng Ollama 0.40.16 với chữ ký hợp lệ; llama.cpp b10000 standalone ban đầu bị
Smart App Control chặn trước khi có suy luận. Không thay đổi chính sách Windows.

Xem [protocol và cách chạy](README.md).

**Vì sao Pets bằng điểm?** Hai bản sinh tên khác nhau ở một số ảnh, nhưng bước bỏ phiếu
L/14 giữ cùng 37 tên. Đã kiểm tra: tên dự đoán trên từng ảnh test giống nhau
ở cả 10 seed; không phải chỉ trùng số làm tròn.

Kiểm chứng artifact đã đạt: q4, q8.
