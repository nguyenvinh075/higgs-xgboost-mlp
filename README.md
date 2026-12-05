# Chủ đề 7 So sánh XGBoost và MLP trên HIGGS

Đề tài khảo sát cách ROC-AUC và thời gian huấn luyện thay đổi khi tăng số sự kiện HIGGS. Phần thứ hai đo tác động của bảy đặc trưng vật lý thiết kế sẵn bằng cách chạy cùng mô hình với 21 và 28 cột. [UCI HIGGS](https://archive.ics.uci.edu/dataset/280/higgs)

## Tái lập từ dữ liệu gốc

Các lệnh dưới đây chạy trong PowerShell tại thư mục dự án. Cần Python 3.11 và `curl.exe`. Tệp `requirements.txt` ghi các phiên bản thư viện đã dùng. Script tải các đoạn byte của bản HDF5 chính thức, đối chiếu phiên bản và phạm vi trả về, rồi ghép nhãn với đúng dòng đặc trưng.

```powershell
python -m pip install -r requirements.txt
python download_higgs.py data/uci
python higgs_benchmark.py run data/uci/higgs_thi_nghiem.npz --out ket_qua_lap_lai --sizes 10000 100000 300000 --seeds 17 29 43 --epochs 20 --threads 4
```

Bộ thí nghiệm lấy ba khối 120.000 sự kiện trong 10,5 triệu dòng đầu. Seed 42 chia 30.000 dòng validation và 330.000 dòng ứng viên train. Phần test gồm 100.000 dòng cuối, nằm trọn trong vùng 500.000 dòng test chính thức. Mỗi seed tạo các tập train lồng nhau tại ba mốc. Tất cả mô hình dùng chung validation và test. Với mỗi mốc và seed, 21 và 28 cột dùng đúng cùng các dòng.

`higgs_provenance.json` ghi nguồn tải, vị trí các khối theo chỉ số bắt đầu từ 0, tỷ lệ nhãn và SHA-256 của bộ dữ liệu đã chuẩn bị. Trong thư mục dự án gốc đã có `data/uci/higgs_thi_nghiem.npz`. Có thể dùng trực tiếp tệp này. Gói mã ZIP chứa metadata và kết quả, còn dữ liệu được tạo bằng lệnh tải trên.

Để kiểm tra nhanh trước khi chạy đủ 36 lượt, chạy 4 lượt với một kích thước, một seed và hai epoch tối đa cho MLP.

```powershell
python higgs_benchmark.py run data/uci/higgs_thi_nghiem.npz --out kiem_tra_nhanh --sizes 10000 --seeds 17 --epochs 2 --threads 4
```

Nếu UCI thay bản HDF5 hoặc máy chủ trả khoảng byte khác, lấy `HIGGS.csv.gz` từ trang UCI rồi dùng `prepare`. Phương án dưới đây mở rộng sang tập test chính thức đầy đủ và tạo một giao thức khác cần báo cáo riêng.

```powershell
python higgs_benchmark.py prepare HIGGS.csv.gz data/higgs_day_du.npz
python higgs_benchmark.py run data/higgs_day_du.npz --out ket_qua_day_du
```

## Đọc mã theo thứ tự chạy

| Tệp hoặc hàm | Xem để hiểu gì |
|---|---|
| `download_higgs.py` → `BLOCKS`, `fetch_array`, `main` | Chọn vị trí dòng, xác minh phạm vi byte, ghép nhãn, tạo ba tập và ghi nguồn |
| `higgs_benchmark.py` → `FEATURE_SETS` | Cột 0 là nhãn. Hai nhóm đặc trưng là các cột Python `1:22` và `1:29` |
| `higgs_benchmark.py` → `xgboost_scores`, `mlp_scores` | Cấu hình cây và mạng, chuẩn hóa MLP, dừng sớm theo AUC validation |
| `higgs_benchmark.py` → `run_benchmark` | Các vòng lặp theo cỡ mẫu và seed, chọn cùng dòng rồi ghi ROC-AUC và thời gian từng lượt |
| `higgs_benchmark.py` → `summarize` | Tính trung bình và độ lệch chuẩn, ghép cặp 28 với 21 cột, xuất biểu đồ |
| `tao_tai_lieu/make_report.py` | Đọc kết quả gốc, tính số liệu báo cáo và tạo tệp Word cùng dữ liệu đầu vào cho slide |
| `tao_tai_lieu/noi_dung.mjs`, `tao_tai_lieu/make_slides.mjs` | Cách tổ chức 16 slide, nguồn số liệu, lời thoại và mã xuất PowerPoint |

Nếu xem mã để giải thích một con số, lần từ `results.csv` đến `summary.csv` hoặc `feature_effect.csv`, sau đó đối chiếu với bảng trong báo cáo. Ví dụ `model=mlp`, `train_rows=300000` trong `feature_effect.csv` có `mean≈0.069145`, ứng với **+0,0691 AUC** trên slide 14.

## Đầu ra và cách đọc

| Tệp | Nội dung |
|---|---|
| `ket_qua/results.csv` | ROC-AUC test, thời gian fit và bước tốt nhất của từng lượt |
| `ket_qua/summary.csv` | Trung bình, độ lệch chuẩn và số lượt tại từng cấu hình |
| `ket_qua/feature_effect.csv` | Chênh lệch ROC-AUC giữa 28 và 21 cột, ghép cặp theo seed |
| `ket_qua/auc.png` và `ket_qua/fit_seconds.png` | Biểu đồ theo số dòng train |
| `ket_qua/run_info.txt` | Cấu hình chạy, kích thước tập dữ liệu và phiên bản thư viện |
| `bai_nop_nhom4/Bao_cao_HIGGS_Nhom_4.docx` | Báo cáo nhóm về phương pháp, kết quả và giới hạn của thí nghiệm |
| `bai_nop_nhom4/Thuyet_trinh_HIGGS_Nhom_4.pptx` | 16 slide, tên người nói ở chân slide, lời thoại trong Notes |
| `bai_nop_nhom4/Kich_ban_thuyet_trinh_4_nguoi.md` | Lời thoại theo slide, phần cần đọc và câu hỏi ôn tập của từng người |

Q1 so sánh hai mô hình tại cùng kích thước và cùng 28 cột. Đọc mức tăng AUC từ mốc đầu đến mốc cuối, khoảng cách ở từng mốc và chi phí thời gian. Q2 đọc `AUC(28) − AUC(21)` theo mô hình và theo cỡ mẫu. Ba seed thể hiện biến thiên giữa các lượt chạy trong cùng giao thức. Các split validation và test được giữ cố định.
