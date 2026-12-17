# Pilot C, miền lạ: phân tích các bộ dữ liệu cây thuốc Việt Nam

Ngày 06/12/2026. Tài liệu này kiểm tra lại bảng xếp hạng bạn gửi. Mỗi bộ dữ liệu được đối chiếu với nguồn công khai và, ở chỗ làm được, với chính file dữ liệu. Nguồn của từng con số ghi ở cuối.

## 1. Kết luận nhanh

| Hạng | Bộ dữ liệu | Kiểm chứng được | Quyết định |
|---|---|---|---|
| 1 | **Viet Medi Species 2026** | Có bài ACM (28/05/2026), dữ liệu trên Kaggle (bản 2, cập nhật 01/09/2026), mã và metadata trên GitHub. Đã đọc metadata và trang Kaggle qua API | **Bộ chính.** Đã tải và chạy xong (xem [README.md](vietnamese_medicinal_plants_vi.md)) |
| 2 | Pl@ntNet-300K | Có trên Zenodo. Bản 1.1 nặng 31,7 GB, gồm 306.146 ảnh và 1.081 loài. Bản 2.0 (02/2026) nặng 41,8 GB, gồm 1.000 loài | Đối chứng miền quen. Bạn đã đồng ý; đang tải bản 1.1 |
| 3 | Vietnamese Herbal Leaves (iciplab) | **Không tìm thấy.** Không có tài khoản `iciplab` trên GitHub hay Hugging Face, và không có dataset trùng tên. Có vài bộ lá cây thuốc Việt Nam khác nhưng không khớp tên | Tạm loại. Cần đường link gốc nếu bạn có |
| 4 | VNPlant-200 | Có bài Springer 2020 và repo GitHub `kencoca/VietNam-Medicinal-Plant`: 200 loài, 20.000 ảnh, chia 60/40. Ảnh nằm trên Google Drive; chưa thử tải | Tùy chọn. Có thể dùng làm tập kiểm tra thứ hai |

## 2. Viet Medi Species 2026: những gì đã kiểm tra

**Metadata đã tải về:**
- File: `datasets/vn_medicinal/raw_meta/`, lấy từ GitHub `trientran/VietMediSpecies`, nhánh `feature/update`.
- Bảng loài có 4.799 dòng, đều ở bậc loài.
  - Theo giới: 4.667 Plantae, 120 Fungi, 9 Chromista, 3 Bacteria. Như vậy bộ này **có cả nấm và vi khuẩn**, phải lọc bỏ.
  - Theo trạng thái phân loại: 4.723 ACCEPTED, 76 DOUBTFUL.

**Thống kê ảnh** (`image_statistics.json` trong repo):
- 310.647 ảnh của 3.570 loài có ảnh, trong đó 3.450 loài thực vật với 297.320 ảnh.
- Trung bình 87 ảnh/loài, trung vị 35, từ 1 đến 130 ảnh. Đây là phân bố đuôi dài tự nhiên.
- Trang Kaggle cho biết ảnh giữ **độ phân giải gốc**, tổng 23,1 GB. File thống kê trên GitHub ghi 1,19 GB và kích thước trung bình 497×539; hai con số này chỉ tính trên 17.103 ảnh JPEG, tức là thống kê cũ hoặc một phần, nên không dùng.

**Tên gọi** (chỉ tính 4.596 loài thực vật ACCEPTED):

| Loại tên | Số loài |
|---|---:|
| Có tên Việt | 3.892 |
| Có tên tiếng Anh | 1.823 |
| Có cả hai | 1.684 |

- Mỗi loài có trung bình 2,3 tên Việt, nhiều nhất 13 tên. Danh sách tên này có thể dùng trực tiếp cho sACC đa tên của Pilot B.
- Có 304 họ và 1.797 chi. 234 chi có từ 5 loài trở lên, ví dụ *Ficus* 46 loài, *Ardisia* 33, *Cyperus* 29. Như vậy bộ này **rất chi tiết** (nhiều loài cùng chi), giống điều kiện của FiNDR.

**Nguồn ảnh và giấy phép** (đọc từ mô tả trên Kaggle qua API):
- Ảnh tải từ các bản ghi GBIF có ảnh, tối đa 130 ảnh mỗi loài.
- Tên Việt được tác giả duyệt tay hơn 320 giờ, mỗi tên đối chiếu từ ít nhất hai nguồn.
- **Metadata, tên Việt, danh sách lớp và cách chia dữ liệu: CC BY 4.0.**
- **Ảnh: giữ giấy phép GBIF của nơi đăng**, thường là CC0, CC BY hoặc CC BY-NC. Dùng cho nghiên cứu thì được, nhưng **không phát hành lại ảnh** khi chưa kiểm tra giấy phép từng ảnh.
- Cần trích dẫn bài ACM và DOI dữ liệu 10.34740/KAGGLE/DSV/19337728.

**Chưa khớp được số ảnh mỗi loài:** các file đếm ảnh trong repo (`2655_with_image_counts.csv`, `image_counts.csv`) không khớp với con số 310.647 của bản Kaggle. Số ảnh mỗi loài sẽ đếm lại sau khi tải ảnh về.

## 3. Lý do xếp như vậy

- **Viet Medi Species** có đủ ba thứ FiNDR cần cho một miền lạ: nhiều loài gần nhau, phân bố ảnh tự nhiên lệch (từ vài ảnh đến khoảng 100 ảnh mỗi loài), và tên chuẩn hóa theo GBIF kèm tên Việt và tên Anh. Có tên chuẩn hóa thì chấm tên đúng hay sai được, không chỉ dựa vào sACC.
- **Pl@ntNet-300K** là miền "quen" (thực vật châu Âu). Bộ này giúp tách hai câu hỏi: FiNDR yếu vì cây thuốc Việt Nam lạ, hay vì cây cối nói chung khó.
- **VNPlant-200** cân bằng (100 ảnh mỗi loài) và nhỏ, nên hợp làm tập kiểm tra thứ hai hơn là bộ chính.

## 4. Kế hoạch các bước cho phần cây thuốc

| Bước | Việc | Cần gì | Trạng thái |
|---|---|---|---|
| C1 | Phân tích bộ dữ liệu (tài liệu này) | — | Xong |
| C2 | Bảng tên cho mỗi loài: Latin, Anh, các tên Việt, tên Latin đồng nghĩa từ GBIF backbone (`scripts/vnmed_names.py`) | API công khai của GBIF | Xong |
| C3 | Tải ảnh Viet Medi Species, đếm ảnh mỗi loài, kiểm tra trùng lặp (SHA256) | Kaggle API token (đã có) | Xong |
| C4 | Khai báo trước tập con và protocol (xem bên dưới) | C2, C3 | Xong |
| C5 | Mốc CLIP zero-shot với tên Latin, tên Anh, tên Việt (đo mức "lạ" với CLIP) | C4 | Xong |
| C6 | FiNDR với tên Qwen sinh mới, tập khám phá cân bằng 3 ảnh/lớp và đuôi dài | API OpenRouter, khoảng 0,1–0,5 USD | Xong (0,26 USD) |
| C7 | Chấm tên đúng / đồng nghĩa / sai tự động bằng bảng tên C2, rồi nhờ người kiểm tra một mẫu | C2, C6 | Tự động xong; chờ người kiểm tra mẫu |
| C8 | Đối chứng Pl@ntNet-300K | Tải 31,7 GB (bạn đã đồng ý) | Xong (bản Hugging Face, 30 GB; 0,32 USD API). Xem [doi_chung_plantnet/](plantnet_control_vi.md) |

**Đề xuất tập con, sẽ khai báo trước khi tải ảnh:**
- Lấy loài thực vật, trạng thái ACCEPTED, có ít nhất một tên Việt, và có ≥ 60 ảnh trong bản Kaggle.
- Rút ngẫu nhiên 100 loài, seed cố định. Báo cáo kèm số loài cùng chi.
- Mỗi loài chia 60% train và 40% test. Tập khám phá chỉ lấy từ train.
- Tên GT là tên Latin. Các tên khác (Anh, Việt, tên Latin đồng nghĩa) dùng cho sACC đa tên và cho việc chấm tên đúng.

**Hai điểm cần sửa trong pipeline:**
- `pilot_a/run_local.py` hiện chỉ nhận `pets` và `birds`, nên cần thêm adapter cho bộ dữ liệu mới: danh sách ảnh, phép tiền xử lý ảnh, và manifest.
- Mã gốc của FiNDR không cố định metadata, và Pilot A/C đã cho thấy bước này dao động. Với cây thuốc, cần ghi rõ dùng metadata tự tạo hay cố định trước.

## Nguồn

- [Viet Medi Species 2026, ACM](https://dl.acm.org/doi/10.1145/3774905.3795608)
- [Viet Medi Species 2026, Kaggle](https://www.kaggle.com/datasets/trientran/viet-medi-species-2026), DOI 10.34740/KAGGLE/DSV/19337728
- [GitHub trientran/VietMediSpecies](https://github.com/trientran/VietMediSpecies)
- [MDPI IoT 7(3):57 dùng Viet Medi Species](https://www.mdpi.com/2624-831X/7/3/57)
- [Pl@ntNet-300K v1.1, Zenodo](https://zenodo.org/records/5645731)
- [Pl@ntNet-300K v2.0, Zenodo](https://zenodo.org/records/4726653/latest)
- [GitHub plantnet/PlantNet-300K](https://www.github.com/plantnet/PlantNet-300K)
- [VNPlant-200, Springer](https://link.springer.com/chapter/10.1007/978-3-030-49264-9_37)
- [GitHub kencoca/VietNam-Medicinal-Plant](https://github.com/kencoca/VietNam-Medicinal-Plant)
- [ViMeLeafID, FAIR 2025](https://vap.ac.vn/Portals/0/TuyenTap/2026/1/30/dffa65a93e904a47a65ede6e0145edc1/Part103_opt-ebook-FAIR2025.pdf) (các bộ lá cây thuốc Việt Nam khác)
