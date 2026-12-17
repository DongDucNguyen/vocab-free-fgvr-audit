# Pilot C, phương pháp v1: chọn metadata không cần nhãn

Ngày 06/12/2026. **Kết quả: không đạt.** Pets giảm 1,3–1,4 điểm cACC. Birds không đổi, vì phương pháp chọn lại đúng metadata cũ. Chi phí API là 0,16 USD.

## Phương pháp

Protocol được chốt trong [pilot_c_metasel_v1.json](../../configs/pilot_c_metasel_v1.json) **trước khi gửi request mới**. Script: [pilot_c_meta_select.py](../../scripts/pilot_c_meta_select.py).

1. **Ứng viên:** các metadata khác nhau trong 10 lần gọi meta của Pilot C v1. Pets có 4 ứng viên, Birds có 2.
2. **Thăm dò:** với mỗi ứng viên, hỏi VLM tên của cùng 40 ảnh khám phá, chọn ngẫu nhiên với seed 20261207.
3. **Chấm điểm:** tính cosine CLIP ViT-L/14 giữa mỗi ảnh và tên VLM trả cho ảnh đó, rồi lấy trung bình. Ảnh không parse được thì tính 0. Ứng viên có điểm cao nhất thắng. Bước này không dùng nhãn nào.
4. **Chạy lại:** nếu ứng viên thắng khác metadata của v1, chạy lại toàn bộ tập khám phá `longtail` với metadata đó và chấm như v1.
5. **Tiêu chí:** cACC cao hơn v1 ít nhất 3 điểm.

## Kết quả chọn

| Pets: ứng viên | Số lần gặp trong 10 lần gọi | Cosine CLIP TB | Ảnh có tên khớp nhất với chính nó | Lỗi parse |
|---|---:|---:|---:|---:|
| **pet / animal / veterinarian** (thắng) | 1 | **0,268** | 75% | 0/40 |
| animal / species / zoologist (v1) | 6 | 0,260 | 68% | 0/40 |
| dog / breed / canine specialist | 2 | 0,219 | 73% | 6/40 |
| cat / breed / feline specialist | 1 | 0,187 | 48% | 10/40 |

- **Birds:** `bird / species / ornithologist` thắng với 0,2781, so với 0,2776 của ứng viên kia. Đây trùng với metadata v1, nên phương pháp không đổi gì.
- **Lỗi parse ở `dog / breed` và `cat / breed`:** khi prompt hỏi giống chó mà ảnh là mèo (hoặc ngược lại), VLM trả lời sai định dạng. Theo luật, mỗi lỗi bị tính 0 điểm, nên hai ứng viên này thua.

## Kết quả chấm (cACC, 10 seed)

| Bộ | Kịch bản | v1 | Phương pháp | Chênh | ≥ +3 |
|---|---|---:|---:|---:|---|
| Pets | `longtail` | 75,91 | 74,60 | −1,32 | không |
| Pets | `longtail_missing20` | 66,54 | 65,11 | −1,43 | không |
| Birds | `longtail` | 57,14 | 57,14 | 0 | không |
| Birds | `longtail_missing20` | 51,47 | 51,47 | 0 | không |

## Vì sao không đạt

1. **Ứng viên tốt nhất không có trong danh sách.** Ở Pilot A, `pet / breed` làm cACC Pets tăng 7,6 điểm. Nhưng trong 10 lần gọi meta, VLM không lần nào trả về `pet / breed`. Chọn trong một danh sách không có đáp án tốt thì không thể thắng nhiều.
2. **Cosine CLIP không phản ánh độ cụ thể của tên.**
   - Ứng viên thắng (`pet / animal`) và ứng viên v1 (`animal / species`) hơn kém nhau chỉ 0,008 điểm cosine. Mức chênh này quá nhỏ để phân biệt.
   - Với metadata mới, Pets có nhiều tên ứng viên hơn: 82, so với 75 ở v1. Nhưng cACC vẫn thấp hơn.
3. **Kết luận:** chỉ chọn lại metadata trong số các câu trả lời có sẵn là không đủ.

Các hướng tiếp theo **chưa thử**, và sẽ cần protocol mới trước khi chạy:
- sinh metadata từ nhiều ảnh hơn trong một lần gọi;
- yêu cầu VLM chọn đơn vị phân loại mịn nhất mà các ảnh cho phép;
- bỏ hẳn metadata, hỏi trực tiếp tên cụ thể nhất.

## Nội dung thư mục

| File | Nội dung |
|---|---|
| `pilot_c_metasel_v1.json` | Protocol: ứng viên, số lần gặp, 40 ảnh thăm dò |
| `<bộ>/selection.json` | Điểm từng ứng viên, ứng viên thắng |
| `<bộ>/probe_*.json` | Response gốc của các lần thăm dò |
| `pets/responses.json`, `pets/*_summary.json`, `pets/*_vocabulary.json` | Lượt chạy lại Pets và kết quả chấm |
| `report.json`, `tables.md` | Tổng hợp |
