# PCB Inspection – Kiểm tra, phân loại và đếm linh kiện trên cụm mạch điện tử

Luồng: **căn chỉnh Homography (SIFT + RANSAC + ECC, mã giai đoạn 2 của nhóm) → YOLOv8s (19 lớp) chạy trên ảnh ĐÃ căn chỉnh →
ghép với cấu hình PCB chuẩn → báo lỗi MISSING / EXTRA / WRONG_TYPE / WRONG_POSITION → giao diện Streamlit.**

## Cài đặt & chạy

```bash
pip install -r requirements.txt
python tools/make_samples.py          # sinh bộ mẫu demo (đã có sẵn trong samples/)
streamlit run app/main.py             # giao diện
pytest -q tests                       # 23 test
python evaluation/evaluate_registration.py
python evaluation/evaluate_inspection.py
python evaluation/evaluate_real_board.py advanced     # bo thật + model thật (~5 phút CPU)
python evaluation/compare_registration.py
```

CLI:
```bash
python inspect_cli.py --image test.jpg --ref configs/PCB_01/pcb_reference.json            # model thật
python inspect_cli.py --image samples/03_missing.jpg --ref samples/pcb_reference.json \
                      --detections samples/03_missing.detections.json                      # demo mô phỏng
```

## Quy trình dùng với PCB thật

1. Chụp **một bo chuẩn** (đã xác nhận đúng) → tab *Tạo cấu hình chuẩn* (hoặc `src/reference/builder.py`).
   Model đề xuất danh sách vị trí → **đối chiếu với bo thật, xóa/thêm/sửa loại, đổi ID theo sơ đồ mạch** → lưu.
   Ảnh chuẩn phải rõ, chụp thẳng, đủ sáng, nhiều chi tiết (silkscreen, pad) để Homography bám tốt.
2. Chụp bo cần kiểm tra (góc nghiêng/xoay vừa phải, thấy rõ cả bo) → giao diện hoặc CLI.
3. Hệ thống: detect → căn chỉnh về ảnh chuẩn → ghép → kết luận PASS / FAIL / REVIEW.

## Cấu trúc

| Thành phần | File |
|---|---|
| Detector YOLO (có tiling tùy chọn) | `src/detection/detector.py` |
| Căn chỉnh Homography đơn giản (SIFT+RANSAC) + adapter | `src/registration/homography.py` |
| Căn chỉnh nâng cao của nhóm (giai đoạn 2: SIFT/AKAZE/ORB, lật gương, ECC, NCC) | `src/registration/pcb_registration.py`, `evaluation/registration_eval_team.py` |
| Cấu hình PCB chuẩn (JSON) + sinh bản nháp từ ảnh | `src/reference/board.py`, `builder.py` |
| Ghép Hungarian + luật phân loại lỗi | `src/matching/component_matching.py` |
| Pipeline tích hợp, vẽ kết quả | `src/pipeline.py`, `src/utils/visualization.py` |
| Giao diện | `app/main.py` |
| Đánh giá | `evaluation/` → `results/tables`, `results/figures` |
| Bo mô phỏng, mẫu demo | `tools/synthetic.py`, `tools/make_samples.py`, `samples/` |
| Trọng số (đã `strip_optimizer`, 22MB) | `models/best.pt` |

## Thuật toán so khớp (tóm tắt)

* Detection được đưa về hệ tọa độ ảnh chuẩn bằng H (chỉ biến đổi **tâm bbox**).
* Hai ngưỡng tin cậy: detection `conf ≥ conf_thr` (chắc chắn) được phép sinh lỗi; detection yếu
  (`conf_low ≤ conf < conf_thr`) **chỉ dùng để xác nhận** vị trí chuẩn đúng loại → giảm báo MISSING oan.
* Ghép tối ưu toàn cục (Hungarian), mỗi detection / vị trí chỉ ghép 1 lần → không đếm một linh kiện vào nhiều lỗi.
  Chi phí = khoảng cách chuẩn hóa + phạt khác loại; chỉ ghép khi khoảng cách ≤ `gate` (2 × đường chéo bbox chuẩn).
* Luật: ghép được & khác loại → `WRONG_TYPE`; cùng loại & khoảng cách > `tol` (0.5 × đường chéo) → `WRONG_POSITION`;
  vị trí không ghép được → `MISSING`; detection chắc chắn không ghép được → `EXTRA`.
* Nhầm loại trong nhóm dễ nhầm (Resistor/Capacitor/Inductor, LED/Diode, …) với conf < 0.6 → `UNCERTAIN`
  (kết luận `REVIEW`, không `FAIL`) vì model còn yếu ở Inductor (mAP50 51%).
* Linh kiện dịch xa hơn `gate` sẽ thành 1 `MISSING` + 1 `EXTRA` (ghi rõ trong code). Tăng `gate_ratio` nếu muốn.

## Kết quả trên ẢNH PCB THẬT của nhóm (`real_board/`)

Bo thật 2000×1333 (ảnh `pcb_reference.jpg` của giai đoạn 2). Model phát hiện **67 linh kiện** (42 Resistor, 21 Capacitor,
4 IC, conf 0.7–0.9) và bỏ đúng các vị trí chưa hàn. Cấu hình chuẩn nháp: `real_board/pcb_reference.json`
(ID tự sinh R1.., chưa khớp mã silkscreen trên bo).

**Phát hiện quan trọng:** model nhận diện tốt khi bo xoay 0°/90°/180° (65–67 linh kiện) và ±15°, nhưng **xoay chéo
30°–60° / 120°–150° chỉ còn 24–43 linh kiện**. Vì vậy pipeline căn chỉnh TRƯỚC rồi mới chạy YOLO trên ảnh đã căn chỉnh
(`detect_on_aligned=True`, mặc định).

Thử 52 ảnh sinh từ bo thật (xoay bất kỳ ±180°, nghiêng, tỉ lệ 0.7–1.05, đổi sáng/nhiễu/mờ; 20 ảnh bo tốt + 8 ảnh/loại lỗi):

| | YOLO trên ảnh gốc | YOLO trên ảnh đã căn chỉnh |
|---|---|---|
| Căn chỉnh thành công | 100% | 100% |
| Bo tốt kết luận PASS | 3/20 | **17/20** |
| Báo lỗi oan trung bình / bo tốt | 8.5 | **0.25** |
| Recall MISSING | 8/8 | 8/8 |
| Recall EXTRA | 5/8 | 6/8 |
| Recall WRONG_TYPE | 5/8 | 6/8 |
| Recall WRONG_POSITION | 5/8 | 8/8 |

Chạy lại: `python evaluation/evaluate_real_board.py advanced` (và `... advanced original` cho cột trái).
Ca mẫu: `real_board/test_cases/` (+ `ground_truth.json`); `python inspect_cli.py --image real_board/test_cases/02_missing.jpg --ref real_board/pcb_reference.json`.

**Giới hạn của phép đo này:** mọi ảnh đều từ CÙNG MỘT bức ảnh (cùng ánh sáng, không thị sai thật); lỗi được tạo bằng
chỉnh sửa ảnh (xóa bằng inpaint, dán thêm / dời / đổi linh kiện), không phải lỗi hàn thật. Các ca mẫu trong
`real_board/test_cases/` được chọn từ những lần chạy cho kết quả đúng để minh họa, không đại diện cho tỉ lệ thành công
(xem bảng trên). Lỗi còn lại tập trung ở dãy linh kiện dày (khoảng cách ~43 px, ví dụ R17/R18, R24/R26): khi một linh kiện
bị mất conf, ghép nhầm với hàng xóm. Cân nhắc bỏ các vị trí dễ nhầm khỏi cấu hình hoặc tăng độ phân giải.

## So sánh với mã căn chỉnh của giai đoạn 2

`evaluation/compare_registration.py` (23 ảnh test của nhóm, sai số theo ground truth, ngưỡng đạt 3 px):

| | Bộ của nhóm (`pcb_registration.py`) | Bộ SIFT đơn giản (`homography.py`) |
|---|---|---|
| Đạt ≤ 3 px | 23/23 | 23/23 |
| Sai số trung vị | **0.025 px** | 0.31 px |
| Thời gian / ảnh 2000×1333 | 2.6 s | **0.64 s** |

Bộ của nhóm đầy đủ hơn (dự phòng AKAZE/ORB, thử ảnh lật gương, ECC sub-pixel, NCC, hold-out RMSE) và là bộ mặc định
(`registration_method="advanced"`). Sai số 0.3 px của bộ đơn giản vẫn rất nhỏ so với dung sai vị trí (~30 px) nên khác biệt
này không ảnh hưởng kết luận lỗi; bộ đơn giản chỉ có lợi khi cần tốc độ. Cả hai đều chỉ được thử trên ảnh sinh từ chính
ảnh chuẩn: chưa có ảnh chụp lại thật ở góc khác.

## Kết quả trên bo MÔ PHỎNG (kiểm thử logic và hình học)

**Căn chỉnh** (90 góc chụp, 3 bo, sai số tại tâm linh kiện, đơn vị px trên ảnh chuẩn 1200×900):

| Mức nghiêng | SIFT trung bình | ORB trung bình | Không căn chỉnh |
|---|---|---|---|
| nhẹ (xoay ≤10°) | 0.10 | 0.44 | 82 |
| vừa (≤25°) | 0.13 | 0.45 | 106 |
| mạnh (≤45°) | 0.27 | 0.69 | 192 |

Tất cả 90/90 ca căn chỉnh thành công. Không căn chỉnh → 100% bo đạt bị báo lỗi oan khi chụp lệch góc.

**Toàn luồng** (detector mô phỏng, `evaluation/evaluate_inspection.py`, bảng chi tiết trong `results/tables/`):
phát hiện lỗi vị trí tốt (F1 ≈ 0.94), recall của 4 loại lỗi > 0.93, **nhưng tỉ lệ báo lỗi oan trên bo tốt phụ thuộc rất mạnh
vào chất lượng detector** (xem phần giới hạn).

## Giới hạn quan trọng – ĐỌC TRƯỚC KHI BÁO CÁO

1. Số liệu trên **bo mô phỏng** dùng detection mô phỏng (tham số nhiễu là *giả định*, `PRESETS` trong `evaluate_inspection.py`);
   không trình bày chúng như hiệu năng thật. Số liệu trên **ảnh bo thật** (phần trên) dùng model thật nhưng chỉ từ một bức
   ảnh gốc duy nhất và lỗi chỉnh sửa ảnh, nên vẫn lạc quan. Chưa có ảnh chụp lại bo ở nhiều lần/góc thật.
2. **Độ tin cậy mức bo bị chặn bởi độ chính xác từng linh kiện** (trên bo thật 67 linh kiện: 17/20 bo tốt PASS khi dò trên
   ảnh đã căn chỉnh; 3/20 khi dò trên ảnh gốc xoay chéo). Với ~30 linh kiện, nếu mỗi linh kiện sai 2–3% thì
   khoảng 1/3 bo tốt vẫn bị báo lỗi. Mô phỏng cho: detector "good" → ~36% bo tốt bị FAIL, "typical" → ~76%, "poor" → ~97%.
   Model thật có recall 84% / precision 84% (ở conf 0.001, tập test V6) nên cần đo trên ảnh bo thật cụ thể.
   Hướng giảm: chọn bo ít linh kiện và chỉ các lớp model làm tốt; chụp độ phân giải cao + `tile`; bật
   `recheck`; đặt ngưỡng conf theo lớp; dùng trạng thái REVIEW thay vì FAIL cứng.
3. `recheck` (detect lại vùng cắt quanh vị trí nghi lỗi) và `tile` đã chạy được nhưng **chưa được kiểm chứng** trên ảnh thật.
4. Homography giả định bo phẳng. Linh kiện cao chụp nghiêng mạnh sẽ lệch (thị sai) → tăng dung sai hoặc giới hạn góc chụp.
5. Model chưa nhận Pin Header (không có mẫu test) và yếu ở Inductor; không nên dùng các lớp này làm điểm kiểm tra chính.
6. Lỗi `WRONG_POSITION` được đánh giá với độ dịch 0.7–1.6 × đường chéo linh kiện; dịch nhỏ hơn dung sai coi là PASS.
7. Chưa làm: rig camera cố định (Extended 3), ảnh lỗi vật lý thật, đo Counting MAE trên dữ liệu thật.

## Việc cần làm tiếp với ảnh thật (ưu tiên)

1. Chọn 1 PCB, chụp ≥1 ảnh chuẩn + 20–50 ảnh test (góc/ánh sáng khác nhau); tạo + sửa `pcb_reference.json`.
2. Gán nhãn đúng cho ảnh test (danh sách linh kiện thật) → đo P/R/F1 từng lớp, Counting MAE, tỉ lệ bo tốt bị báo lỗi.
3. Tạo lỗi thật có kiểm soát (gỡ/đổi/xoay linh kiện, hoặc dán/tháo vật thay thế) → đo recall từng loại lỗi.
4. Chạy lại `evaluation/` bằng ảnh thật (thay bo mô phỏng), có / không Homography, có / không `recheck`.
