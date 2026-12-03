# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (giữ cố định cho baseline và toàn bộ các vòng `round0`, `round1`, `round2`; cấu hình chuẩn `epochs=50`, `imgsz=640`, `batch=8`, `freeze=23`, `optimizer=AdamW`, `lr0=0.001`).
- **Số ảnh test và số box theo từng lớp:** 30 ảnh cố định (10 ảnh/đoạn từ 3 đoạn ghi `R04`, `R05`, `R06`, chốt mã băm `labels/test.sha256` trước khi chạy baseline và train), gồm tổng cộng **100 box**:
  - `car`: **82 box**
  - `truck`: **10 box**
  - `pedestrian`: **8 box**
  - Có 4 ảnh không có vật đạt tiêu chí (0 box, đã duyệt): `d19_035.jpg`, `d19_068.jpg`, `d19_139.jpg`, `d19_267.jpg`.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Dùng lệnh `python3 tools/al.py init --seed 42` để lấy 20 ảnh rải đều toàn bộ 7 đoạn ghi trong pool (`R01`, `R02`, `R03`, `R07`, `R08`, `R09` mỗi đoạn 3 ảnh; `R10` 2 ảnh), đảm bảo hai ảnh cùng đoạn cách nhau ít nhất 3 giây. Kiểm tra trước khi gán cho thấy tập 20 ảnh này bao phủ đa dạng ánh sáng/bối cảnh và chứa đủ cả 3 lớp (`car`: 34, `truck`: 5, `pedestrian`: 5) cùng 4 ảnh âm tính (0 box) giúp model học phân biệt nền, nên giữ nguyên danh sách gợi ý để khởi tạo vòng 0 khách quan.
- **Quy ước tôi tự thêm khi gán nhãn:** Áp dụng chặt chẽ [GUIDELINE.md](docs/GUIDELINE.md) cho cả bộ test và mọi vòng train, đồng thời giữ nhất quán các trường hợp biên:
  - Xe pickup thùng thấp chuẩn (kể cả khi đang kéo rơ-moóc như `d19_037.jpg`, `d19_220.jpg` hoặc pickup bán tải ở `d19_084.jpg`, `d19_184.jpg`, `d19_212.jpg`, `d19_029.jpg`, `d19_286.jpg`) luôn gán `car` và bỏ hẳn rơ-moóc kéo theo.
  - Rơ-moóc khung lưới che kín xe kéo phía trước (`d19_007.jpg`, `d19_047.jpg`, `d19_029.jpg`, `d19_113.jpg`, `d19_119.jpg`) bỏ hẳn vì không thấy rõ xe kéo.
  - Pickup có thùng chuyên dụng cao hơn cabin hoặc giá công trình (`d19_070.jpg`, `d19_191.jpg`), xe tải thùng/RV thân hộp (`d19_272.jpg`, `d19_133.jpg`) và xe van giao hàng thân kín không cửa kính bên (`d19_024.jpg`, `d19_084.jpg`, `d19_008.jpg`) gán `truck`.
  - Bỏ tuyệt đối xe buýt/shuttle (`d19_084.jpg`, `d19_156.jpg`, `d19_184.jpg`, `d19_093.jpg`), người đang đạp xe (`d19_253.jpg`), tài xế ngồi trong cabin (`d19_037.jpg`), nắp capo xe ghi hình, bóng phản chiếu và mọi box cao dưới 16 px.

## 2. Kết quả từng phase

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.684 | 0.806 | 0.790 | 0.798 | 0.900 | 0.349 | 0.802 |
| round0 | 20 | 0.723 | 0.871 | 0.810 | 0.839 | 0.942 | 0.496 | 0.732 |
| round1 | 35 | 0.754 | 0.875 | 0.840 | 0.857 | 0.948 | 0.521 | 0.792 |
| round2 | 50 | 0.782 | 0.827 | 0.860 | 0.843 | 0.954 | 0.580 | 0.813 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 61 / 1 / 1 / 6 / 14 | `d19_089.jpg` (uncertainty `0.9129`), `d19_153.jpg` (`0.8670`), `d19_177.jpg` (`0.8564`), `d19_029.jpg` (`0.8490`): ngược sáng mạnh khiến dãy xe đỗ xa chồng lấn khó tách (như `d19_177.jpg` bị gộp 2 xe vào 1 box), xe bị người đi bộ cắt ngang (`d19_085.jpg`), biển hiệu/tòa nhà dễ nhận nhầm thành `truck` (`d19_086.jpg`), và xe tải kín phía sau rơ-moóc (`d19_029.jpg`). |
| round2 | 15 / 15 | 38 / 0 / 2 / 4 / 5 | `d19_088.jpg` (uncertainty `0.6780`), `d19_157.jpg` (`0.6690`), `d19_207.jpg` (`0.6643`), `d19_133.jpg` (`0.5964`), `d19_008.jpg` (`0.5600`): ánh sáng gắt/ngược sáng làm model bỏ sót hẳn xe tải thùng trắng giữa đường (`d19_133.jpg`) và bỏ sót xe tải/người đi bộ ở ngã tư xa (`d19_088.jpg`), đồng thời phân vân giữa `car` và `truck` trên xe van giao hàng thân kín (`d19_008.jpg`) và xe công trình có giá cao (`d19_191.jpg`). |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** So với `baseline` (YOLO26n COCO chưa train, `mAP50 = 0.684`, `Precision = 0.806`, `Recall = 0.790`, `F1 = 0.798`), mô hình tăng đều `mAP50` qua từng vòng active learning: `0.723` (`round0`, +0.039) → `0.754` (`round1`, +0.031) → `0.782` (`round2`, +0.028), đạt tổng mức tăng **+0.098 mAP50** và **+0.070 Recall** (`0.790` → `0.860`). Xét từng lớp từ `baseline` đến `round2`:
  - `car`: AP50 tăng từ `0.900` lên `0.954` (+0.054), Recall tăng từ `0.829` lên `0.927` (`tp` tăng `68` → `76`, `fn` giảm `14` → `6`).
  - `truck`: AP50 tăng mạnh từ `0.349` lên `0.580` (+0.231), `fp` giảm sâu từ `9` xuống `2` (Precision tăng `0.400` → `0.714`).
  - `pedestrian`: AP50 giảm tạm ở `round0` (`0.802` → `0.732`) do tập train vòng đầu chỉ có 5 box người đi bộ, nhưng sau khi vòng 1 và vòng 2 bổ sung thêm mẫu, AP50 hồi phục và vượt baseline lên `0.813` (+0.011).
  - Lưu ý ở `round2`, dù `mAP50` và `Recall` tăng tốt nhất, `Precision` tại ngưỡng cố định `0.25` giảm nhẹ từ `0.875` (`round1`) xuống `0.827` (kéo F1 từ `0.857` xuống `0.843`) do tăng thêm vài dự đoán tự tin thấp-trung bình ở vùng ranh giới.
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **Cải thiện nhiều nhất: `truck` (+0.231 AP50, `0.349` → `0.580`).** Nguyên nhân chính là sự lệch định nghĩa giữa COCO và guideline của bài lab: model COCO mặc định gán các xe pickup thùng thấp và rơ-moóc là `truck` (tạo ra tới 9 FP trên 10 GT của bộ test). Khi được học đúng quy ước của lab (pickup là `car`, bỏ rơ-moóc, bổ sung thêm xe tải ngược sáng và xe công trình ở vòng 2), model giảm mạnh nhận nhầm.
  - **Kém nhất: vẫn là `truck` (`0.580` AP50 ở `round2`, `tp=5, fp=2, fn=5`).** Dù cải thiện mạnh nhất, toàn bộ 50 ảnh train mới chỉ có **13 box `truck`** (so với 135 box `car`), trong khi ngoại hình `truck` rất đa dạng (xe tải thùng kín, xe van kín không cửa sổ, pickup độ thùng chuyên dụng, xe RV/công trình) và dễ trùng đặc trưng với `car` ở kích thước nhỏ.
- **Lỗi theo ID ảnh (trên `round2`, tổng `fn = 14`, `fp = 18` tại `conf >= 0.25`):**
  - **Ví dụ bỏ sót (FN):**
    - `d19_042.jpg` — bỏ sót `pedestrian` đứng trên vỉa hè bên phải gần cột đèn (nhãn test `[369, 132, 380, 165]`, cao 32,7 px; không có dự đoán nào trùng khớp). **Giả thuyết:** Người đi bộ mặc đồ tối đứng trong bóng râm dưới tán cây, độ tương phản thấp với thân cây và cột biển báo phía sau; số mẫu `pedestrian` trong 50 ảnh train còn ít (9 box) nên model yếu ở tình huống người đứng đơn lẻ trong bóng tối.
    - `d19_070.jpg` — bỏ sót `truck` trên xe pickup lắp thùng dụng cụ cao hơn cabin `SVS` (nhãn test `[325, 124, 480, 194]`), thực tế model dự đoán đúng vị trí (`IoU = 0.928`) nhưng gắn nhầm nhãn `car` (`conf = 0.2768`). **Giả thuyết:** Phần cabin và đầu xe giống hệt pickup thường (vốn được gán `car` trong tập train), trong khi số mẫu pickup lắp thùng cao trong tập train quá ít.
  - **Ví dụ nhận nhầm (FP):**
    - `d19_024.jpg` — nhận nhầm `car` (`conf = 0.7794`, box `[39, 146, 84, 173]`) cho một `truck` (xe van giao hàng thân kín không cửa kính bên có giá thang trên nóc, `IoU = 0.967` với GT `truck`). **Giả thuyết:** Chiều cao vật thể nhỏ (27 px) khiến chi tiết "thân kín không kính bên" mờ đi ở đầu phát hiện (`freeze=23`), nên model nghiêng về lớp đa số `car`.
    - `d19_184.jpg` — nhận nhầm `truck` (`conf = 0.7772`, box `[0, 130, 26, 177]`) cho phần đuôi một xe shuttle/buýt trắng bị cắt sát mép trái ảnh (vốn bị loại theo guideline). **Giả thuyết:** Mảnh bị cắt ở mép chỉ lộ khối hộp trắng cao rất giống thùng xe tải, và tập train có ít ảnh xe buýt bị cắt mép làm mẫu âm.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**
  - Tập vòng 0 (`seed 42`) phân bố đều theo thời gian nên có tỷ lệ ảnh đường vắng cao (4/20 ảnh có 0 box) và mật độ thấp (~2,2 box/ảnh).
  - Ngược lại, ảnh model chọn ở vòng 1 (~4,6 box/ảnh) và vòng 2 (~2,9 box/ảnh, gồm 2 ảnh 0 box như `d19_057.jpg`, `d19_061.jpg` do quy tắc chọn tối đa 2 ảnh không có box mỗi vòng) tập trung vào **tình huống khó sát ranh giới quyết định**: cảnh đông xe che khuất chồng lấn, ngược sáng nặng làm sót xe tải (`d19_133.jpg`), giao lộ nhiều vật nhỏ (`d19_088.jpg`, `d19_153.jpg`), và các xe biên giữa `car`/`truck` (`d19_008.jpg`, `d19_188.jpg`, `d19_191.jpg`). Ngoài ra, số box phải xóa giảm mạnh từ **14** (vòng 1) xuống **5** (vòng 2) và điểm bất định top-1 giảm từ `0.9129` xuống `0.6780`, cho thấy chất lượng pre-label cải thiện rõ rệt qua từng vòng.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?**
  - Kích thước mẫu quá nhỏ cho các lớp thiểu số: chỉ có **10 box `truck`** và **8 box `pedestrian`** trên toàn bộ test. Chỉ một dự đoán đúng hoặc sai đã làm Recall của `pedestrian` nhảy ±12,5% và của `truck` nhảy ±10%, nên chênh lệch vài phần trăm ở AP50/F1 mang nhiều nhiễu thống kê.
  - 30 ảnh chỉ đến từ 3 đoạn ghi ban ngày (`R04`, `R05`, `R06`), có tính tương quan bối cảnh cao và không đại diện cho điều kiện trời mưa, ban đêm, đường cao tốc hay khu vực đông người đi bộ. Do đó kết quả `mAP50 = 0.782` chỉ phản ánh hiệu năng trên miền giao thông ban ngày tương tự tập dữ liệu này, chưa thể khái quát hóa ra ngoài thực tế.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**
  - Tôi dừng ở **vòng 2** (tổng 50 ảnh train) vì đã hoàn thành đủ quy trình so sánh 3 phase (`round0` → `round1` → `round2`) theo yêu cầu, đạt mức tăng `mAP50` ổn định qua cả ba vòng (`0.684` → `0.782`), và đã lưu sẵn danh sách `selections/round3.txt` cùng `prelabels/round3.xml`.
  - Nếu có thêm 2 giờ, tôi sẽ: (1) tiếp tục soát nhãn và train **vòng 3** (15 ảnh mới trong `selections/round3.txt`) để bổ sung thêm mẫu cho `truck` và `pedestrian` trong bóng râm/ngược sáng; (2) chạy thí nghiệm riêng (tách khỏi bảng so sánh chuẩn) với weight lớn hơn (`yolo26s.pt`) và thử giảm `freeze` để tinh chỉnh thêm tầng đặc trưng khi số ảnh train đạt 65 ảnh; (3) phân tích đường cong Precision-Recall theo từng lớp để chọn ngưỡng confidence tối ưu riêng cho `car`, `truck`, `pedestrian` thay vì dùng chung ngưỡng `0.25`.
