# Cây thuốc Việt Nam — PWA nhận diện + Grad-CAM (on-device)

Demo chạy thử: **https://phuongfanta.github.io/caythuoc-vnmedi31-app/**

Nhận diện 31 loại cây thuốc Việt Nam từ ảnh chụp/upload, chạy hoàn toàn trên
thiết bị (ONNX Runtime Web, không gửi ảnh lên server), có Grad-CAM và top-5.

## Model

**LHAN (Lightweight Hybrid Attention Network)** — backbone EdgeNeXt-xx-small
(pretrained) trích 2 nhánh đặc trưng:

- **Local** (Stage3, 88 kênh, 14×14): kết cấu cục bộ — gân lá, màu sắc.
- **Global** (Stage4, 168 kênh, 7×7) qua 2 khối Window Self-Attention: hình
  dạng tổng thể.

Hai nhánh được Global-Average-Pool, ghép lại (256-d), đi qua một cổng
gated-SE rồi một lớp chiếu (Linear → GELU → LayerNorm) trước khi vào lớp
phân loại cuối (Linear, 31 lớp). Tham số: ~1.95M.

**Phiên bản model đang dùng: v2 (huấn luyện lại)**. Model v1 ban đầu (từ
`eval_test_results.csv` gốc) cho top-1 = 99.2%, top-5 = 100% trên tập test,
nhưng người dùng phản ánh kết quả không chính xác trên ảnh thực tế, và tập
`val` gốc bị thiếu dữ liệu (chỉ 3/31 lớp). Đã huấn luyện lại từ đầu
(`retrain/train.py`): tách val mới 15% từ `train` (stratified theo lớp,
seed=42, giữ nguyên `test` để so sánh công bằng), cùng công thức augmentation/
optimizer/lịch LR như cấu hình gốc, 60 epoch trên CPU. Kết quả trên **test
set gốc, không đổi**: **top-1 = 99.19%, top-5 = 99.73%** — gần như y hệt
model v1 (top-1 trùng khớp, top-5 kém 1 ảnh trong tổng 372 ảnh). Nếu vấn đề
người dùng gặp là trên ảnh thực tế ngoài tập test, nguyên nhân nhiều khả
năng là do phân phối ảnh train/test khác ảnh chụp thực tế, chứ không phải do
quy trình huấn luyện — cần thêm dữ liệu đa dạng điều kiện chụp (ánh sáng,
nền, góc) để cải thiện thêm.

## Vì sao không dùng CAM cổ điển như app chó/mèo

Ở app chó/mèo, đầu phân loại chỉ là GlobalAvgPool→Linear nên CAM cổ điển
(ReLU(Σ W·feature_map)) **chính là** Grad-CAM. Model này phức tạp hơn: sau
pooling còn có gate + projection phi tuyến (Sigmoid/GELU/LayerNorm) trước
lớp phân loại, nên không thể áp dụng công thức đó trực tiếp.

Giải pháp: ONNX chỉ xuất `logits` + 2 feature map (`local_feat`, `global_feat`,
**trước** pooling). Phần "đầu" nhỏ còn lại (gate+proj+head, ~110K tham số,
~420KB) được xuất riêng (`model/head_weights.bin`) và cả **forward lẫn
backward** của nó được viết tay bằng công thức đạo hàm chuỗi ngay trong
`app.js` (hàm `headForwardBackward`) — tức là tính **Grad-CAM thật** (đúng
định nghĩa gốc: lấy đạo hàm của logit theo feature map), không phải xấp xỉ,
mà không cần autograd trong trình duyệt. Đã kiểm chứng: công thức JS cho
logits khớp ONNX với sai số ~1e-6 trên cả 31 lớp.

Grad-CAM hiển thị gồm 3 phần: CAM của nhánh **local**, CAM của nhánh
**global**, và CAM **tổng hợp** (trung bình 2 nhánh sau khi chuẩn hoá) dùng
cho overlay chính — phản ánh đúng thiết kế "đa tỉ lệ" (multi-scale) của model.

## Quyết định kỹ thuật: không quantize int8

Model chó/mèo (MobileNetV2) quantize int8 gần như không đổi độ chính xác.
Với model này (nhiều Attention/LayerNorm), quantize dynamit int8 làm logits
lệch khá nhiều (~0.18 so với ~0.0001 ở model trước) — rủi ro đổi nhãn dự
đoán giữa các loài lá giống nhau. Vì đây là demo cho bài báo, ưu tiên **độ
chính xác** hơn dung lượng: dùng thẳng model fp32 (~7.7MB thay vì ~2.4MB).
Tổng dung lượng app (gồm runtime ONNX Runtime Web ~11MB) vẫn ở mức chấp
nhận được cho PWA tải 1 lần rồi cache.

## Tiền xử lý ảnh

Theo đúng `crop_pct: 0.875` lúc train/eval (khác app chó/mèo dùng stretch-resize):
resize cạnh ngắn về `224/0.875 = 256`, rồi center-crop 224×224 (không stretch).

## Lưu ý

- Service Worker (cache offline) đã verify hoạt động đúng với app chó/mèo
  trước (cùng code), nhưng khi test app này trên trình duyệt tự động của
  Claude thì báo lỗi đăng ký — có thể do giới hạn riêng của trình duyệt đó
  với site ngoài. Cần tự kiểm tra "Thêm vào màn hình chính" + offline trên
  điện thoại thật.
- Nhãn lớp giữ nguyên như `class_to_idx.json` gốc (có lớp viết hoa kèm tên
  khoa học, có lớp chỉ viết thường/không dấu — dữ liệu gốc không đồng nhất).

## Chạy local

```
python -m http.server 8421 --directory web
```
(hoặc dùng cấu hình `herbs-preview` trong `.claude/launch.json` nếu mở lại dự án này)
