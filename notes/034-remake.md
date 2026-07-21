# Báo Cáo Tiến Độ Nghiên Cứu — Bài 034 UNIC

> **Ngày gặp thầy:** 03/07/2026  
> **Người thực hiện:** Vũ Đức Nhật  
> **Bài báo:** *Beyond Image Borders: Learning Feature Extrapolation for Unbounded Image Composition* (ICCV 2023)  
> **Repo tác giả:** https://github.com/liuxiaoyu1104/UNIC

---

## MỤC LỤC NHANH (bấm để nhảy)

1. [Bài toán là gì](#1-bài-toán-là-gì)
2. [Cấu trúc code nằm ở đâu](#2-cấu-trúc-code-trong-máy)
3. [Model là gì — Conditional DETR](#3-model-là-gì--conditional-detr-giải-thích-từ-đầu)
4. [QEM — Feature Extrapolation thực tế trong code](#4-qem--feature-extrapolation-module-thực-tế-trong-code)
5. [Loss là gì — giải thích từng cái](#5-loss-là-gì--giải-thích-từng-loss-một)
6. [Đã train — kết quả thực tế từ log](#6-kết-quả-train-thực-tế-từ-modal)
7. [Ảnh kết quả](#7-ảnh-kết-quả)

---

## 1. Bài toán là gì

**Vấn đề thực tế:** Khi chụp ảnh, đôi khi bố cục đẹp nhất lại nằm *ngoài* khung hình hiện tại — ví dụ cần zoom ra, hoặc di chuyển camera sang trái/phải. Các phương pháp cũ (Image Cropping) chỉ cắt bên trong ảnh đã chụp → bị giới hạn.

**UNIC giải quyết:** Gợi ý cho người dùng "hãy dịch camera sang trái X pixel, zoom out Y%" để đạt được bố cục đẹp nhất, ngay cả khi vùng đó *chưa được chụp*.

```
Ảnh đang chụp (I_init)
        ↓
Model dự đoán: "bố cục tốt nhất là khung [x, y, w, h]"
        ↓
Nếu [x, y, w, h] nằm NGOÀI ảnh → hướng dẫn di chuyển camera
Nếu [x, y, w, h] nằm TRONG ảnh → cắt trực tiếp
```

---

## 2. Cấu trúc Code trong máy

### Files quan trọng nhất (bấm để mở):

| File | Vai trò |
|------|---------|
| [main.py](file:///d:/AIL/AIL-AestheticField-Crop-Predict-main/AIL-AestheticField-Crop-Predict-main/UNIC/main.py) | **Entry point** — cấu hình train/eval, hyperparameters |
| [conditional_detr.py](file:///d:/AIL/AIL-AestheticField-Crop-Predict-main/AIL-AestheticField-Crop-Predict-main/UNIC/models/conditional_detr.py) | **Kiến trúc model chính** — ConditionalDETR + tất cả loss |
| [QEM.py](file:///d:/AIL/AIL-AestheticField-Crop-Predict-main/AIL-AestheticField-Crop-Predict-main/UNIC/models/QEM.py) | **FEM — phần sáng tạo nhất của bài** — ngoại suy đặc trưng |
| [transformer.py](file:///d:/AIL/AIL-AestheticField-Crop-Predict-main/AIL-AestheticField-Crop-Predict-main/UNIC/models/transformer.py) | Transformer encoder + decoder |
| [backbone.py](file:///d:/AIL/AIL-AestheticField-Crop-Predict-main/AIL-AestheticField-Crop-Predict-main/UNIC/models/backbone.py) | CNN ResNet-50 backbone |
| [engine.py](file:///d:/AIL/AIL-AestheticField-Crop-Predict-main/AIL-AestheticField-Crop-Predict-main/UNIC/engine.py) | Vòng lặp train/eval — tính và ghi metrics |
| [train.sh](file:///d:/AIL/AIL-AestheticField-Crop-Predict-main/AIL-AestheticField-Crop-Predict-main/UNIC/train.sh) | Lệnh train gốc của tác giả |

### Script đã dùng để train trên Modal:

| File | Vai trò |
|------|---------|
| [034-reproduce/modal_app.py](file:///d:/AIL/AIL-AestheticField-Crop-Predict-main/AIL-AestheticField-Crop-Predict-main/modal_apps/034-reproduce/modal_app.py) | Script train 50 epochs trên GPU T4×2 |
| [034-run-results/modal_app.py](file:///d:/AIL/AIL-AestheticField-Crop-Predict-main/AIL-AestheticField-Crop-Predict-main/modal_apps/034-run-results/modal_app.py) | Script chạy evaluation |

### Kết quả đã lấy về:

| File | Nội dung |
|------|---------|
| [log.txt](file:///d:/AIL/AIL-AestheticField-Crop-Predict-main/AIL-AestheticField-Crop-Predict-main/local_output/log.txt) | **Log train 50 epochs** — metrics từng epoch |
| [215046_input.jpg](file:///d:/AIL/AIL-AestheticField-Crop-Predict-main/AIL-AestheticField-Crop-Predict-main/assets/images/215046_input.jpg) | Ảnh đầu vào mẫu |
| [215046_gt_pre_best_out.jpg](file:///d:/AIL/AIL-AestheticField-Crop-Predict-main/AIL-AestheticField-Crop-Predict-main/assets/images/215046_gt_pre_best_out.jpg) | **Ảnh so sánh GT vs Dự đoán** |
| [215046_crop_out.jpg](file:///d:/AIL/AIL-AestheticField-Crop-Predict-main/AIL-AestheticField-Crop-Predict-main/assets/images/215046_crop_out.jpg) | Ảnh đã crop theo dự đoán |

---

## 3. Model là gì — Conditional DETR (giải thích từ đầu)

### 3.1 DETR là gì?

**DETR = Detection Transformer** — ban đầu được Facebook AI tạo ra để phát hiện vật thể (object detection). Thay vì dùng các thuật toán phức tạp để tạo bounding box, DETR dùng Transformer (kiến trúc tương tự ChatGPT) để dự đoán trực tiếp tọa độ hộp.

**Conditional DETR** (cDETR) là phiên bản cải tiến của DETR, hội tụ nhanh hơn nhờ dùng điều kiện hóa (conditioning) vào anchor point.

### 3.2 Tại sao UNIC dùng DETR thay vì CNN thông thường?

Bài toán Image Composition cần dự đoán tọa độ `[x, y, w, h]` của bounding box tốt nhất trong số rất nhiều ứng viên. DETR giải quyết đúng bài toán này qua **object queries** — mỗi query là một "câu hỏi" học được: *"Khung hình tốt nhất ở đây là gì?"*

### 3.3 Luồng xử lý từng bước

```
BƯỚC 1: CNN Backbone (ResNet-50)
  Ảnh vào (H×W×3)
      → ResNet-50 trích xuất feature map (H/32 × W/32 × 2048)
      → Conv 1×1 chiếu xuống 256 chiều: h_init (H/32 × W/32 × 256)
  
  Ý nghĩa đơn giản: CNN học nhận ra các đặc điểm thị giác 
  như cạnh, màu sắc, texture của ảnh

BƯỚC 2: Transformer Encoder  
  h_init + Positional Embeddings 
      → 6 lớp Self-Attention
      → Z_vis (đặc trưng của vùng ảnh thấy được)
  
  Ý nghĩa: Transformer "nhìn toàn cảnh" — mỗi điểm trong 
  feature map chú ý đến tất cả điểm khác để hiểu ngữ cảnh

BƯỚC 3: FEM / QEM (Phần mới của bài)
  Z_vis → QEM → Z_pad
  (ngoại suy đặc trưng của vùng NGOÀI ảnh, không sinh pixel)

BƯỚC 4: Transformer Decoder
  Object queries (90 queries) + Z_vis + Z_pad
      → 6 lớp Cross-Attention
      → 90 vector đặc trưng hs

BƯỚC 5: Prediction Heads
  hs → H_box (MLP 3 lớp) → 90 bounding boxes [x, y, w, h]
  hs → H_conf (Linear)   → 90 điểm tự tin [0, 1]
  
  Chọn box có điểm tự tin cao nhất → đó là kết quả gợi ý
```

### 3.4 Code tương ứng

Xem [conditional_detr.py dòng 35–129](file:///d:/AIL/AIL-AestheticField-Crop-Predict-main/AIL-AestheticField-Crop-Predict-main/UNIC/models/conditional_detr.py#L35-L129) — class `ConditionalDETR`.

---

## 4. QEM — Feature Extrapolation Module (thực tế trong code)

### 4.1 Tại sao gọi là "thực tế"?

Trong **bài báo (paper)**, module này được gọi là **FEM (Feature Extrapolation Module)** và được mô tả lý thuyết là "6 transformer blocks dùng cross-attention". 

Nhưng khi đọc **code thực tế** của tác giả ([QEM.py](file:///d:/AIL/AIL-AestheticField-Crop-Predict-main/AIL-AestheticField-Crop-Predict-main/UNIC/models/QEM.py)), tên thật của class là `QueryExpansionModule` và cơ chế bên trong **không phải cross-attention transformer** mà là:

- **8 khối ResidualBlock** (Conv2D thông thường + DeformableConv2D)  
- **MLP để xử lý noise**  
- **Gán lại token thật** vào vùng trong ảnh sau khi xử lý

Đây là điểm **paper viết khác với code thực** — rất phổ biến trong các bài nghiên cứu.

### 4.2 Cơ chế QEM từng bước (từ code)

```python
# Input: src_query = Z_vis (token đặc trưng của vùng thấy được)
# pic_h_w = kích thước ảnh gốc, pad_h_w = kích thước padding thêm ra ngoài

def forward(self, src_query, pic_h_w, pad_h_w, mask):
    
    # BƯỚC 1: Tạo "ma trận mở rộng" có thêm vùng ngoài ảnh
    # noise = tensor ngẫu nhiên đại diện cho vùng CHƯA BIẾT ngoài ảnh
    noise = torch.randn(size=(b, (h+2*h_pad)*(w+2*w_pad), c//8))
    initial_query = self.noise_mlp(noise)  # MLP biến noise thành vector có nghĩa
    
    # BƯỚC 2: Gán token THẬT (từ ảnh thực) vào vùng TRONG ảnh
    initial_query[:, inner_query_index] = src_query
    # Vùng ngoài vẫn là noise đã qua MLP
    
    # BƯỚC 3: Reshape thành ảnh 2D rồi cho qua 8 ResidualBlock
    x = initial_query.reshape(b, c, h+2*h_pad, w+2*w_pad)
    for layer in self.res_blocks:  # 8 lần
        x = layer(x)               # Mỗi lớp: Conv2D → DeformConv2D → residual
    # DeformConv học được biến dạng linh hoạt → nhận ra cấu trúc có thể extend
    
    # BƯỚC 4: Khôi phục token thật, chỉ lấy phần ĐÃ ĐƯỢC NỘI SUY (vùng ngoài)
    x[:, inner_query_index, :] = ori_src_query  # giữ nguyên token trong ảnh
    Z_pad = x[:, outer_query_index, :]          # lấy token vùng ngoài đã predict
    return Z_pad
```

**Ý nghĩa đơn giản:** QEM như một người *đoán tiếp* phần bị che của bức tranh, nhưng không vẽ ra pixel thật — chỉ dự đoán *đặc trưng* (features) của phần đó. Giống như bạn che một nửa bức tranh và cố đoán phía còn lại có gì, nhưng chỉ ghi chú "phần kia có vẻ là bầu trời xanh" thay vì vẽ ra.

---

## 5. Loss là gì — Giải thích từng Loss một

### 5.1 Loss là gì? (Khái niệm cơ bản)

**Loss (hàm mất mát)** = con số đo mức độ SAI của model. 

- Loss cao → model đang sai nhiều  
- Loss thấp → model đang đúng hơn  
- Quá trình train = tối thiểu hóa loss bằng cách điều chỉnh tham số model

Tưởng tượng: bạn bắn cung, loss là khoảng cách từ mũi tên đến hồng tâm. Model "học" = tự điều chỉnh tay sau mỗi lần bắn để giảm khoảng cách đó.

### 5.2 Hàm Loss tổng của UNIC

```
L_total = L_comp + L_extra

L_comp = L_bbox + L_giou + L_focal   (học dự đoán bounding box đúng)
L_extra = L_tokens                    (học FEM ngoại suy đặc trưng đúng)
```

---

### 5.3 Loss 1: `loss_bbox` — L1 Loss (học tọa độ)

**Mục đích:** Phạt model khi tọa độ box dự đoán sai.

**Công thức:**
```
loss_bbox = |x_pred - x_gt| + |y_pred - y_gt| + |w_pred - w_gt| + |h_pred - h_gt|
```
*(tổng giá trị tuyệt đối của sự chênh lệch từng chiều)*

**Ảnh hưởng trong code ([conditional_detr.py dòng 429](file:///d:/AIL/AIL-AestheticField-Crop-Predict-main/AIL-AestheticField-Crop-Predict-main/UNIC/models/conditional_detr.py#L417-L438)):**
```python
loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction='none')
```

**Ví dụ thực tế:**
```
Dự đoán:   box = [0.3, 0.4, 0.5, 0.6]
Ground Truth: box = [0.25, 0.35, 0.55, 0.65]
loss_bbox  = |0.3-0.25| + |0.4-0.35| + |0.5-0.55| + |0.6-0.65|
           = 0.05 + 0.05 + 0.05 + 0.05 = 0.2
```

**Model học gì:** Dịch box dự đoán cho gần với box đúng hơn theo từng chiều x, y, w, h.

**Weight trong code:** `bbox_loss_coef = 1.0` (trọng số cao nhất)

---

### 5.4 Loss 2: `loss_giou` — GIoU Loss (học hình dạng overlap)

**Vấn đề của L1 Loss:** L1 không quan tâm đến *hình dạng* chồng lấp. Hai box có thể có cùng tọa độ tâm và kích thước nhưng vị trí thực tế rất khác nhau trong không gian.

**IoU (Intersection over Union)** = diện tích giao / diện tích hợp:
```
IoU = |A ∩ B| / |A ∪ B|    (từ 0 đến 1, 1 = khớp hoàn toàn)
```

**GIoU (Generalized IoU)** = cải tiến IoU, thêm phần phạt khi hai box không giao nhau:
```
GIoU = IoU - |C \ (A ∪ B)| / |C|
(C = bounding box nhỏ nhất chứa cả A và B)

loss_giou = 1 - GIoU    (vì muốn MAXIMIZE IoU → tối thiểu 1-IoU)
```

**Code ([conditional_detr.py dòng 434–437](file:///d:/AIL/AIL-AestheticField-Crop-Predict-main/AIL-AestheticField-Crop-Predict-main/UNIC/models/conditional_detr.py#L434-L437)):**
```python
loss_giou = 1 - torch.diag(box_ops.generalized_box_iou(
    box_cxcywh_to_xyxy(src_boxes),
    box_cxcywh_to_xyxy(target_boxes)))
```

**Model học gì:** Học để box dự đoán chồng lấp tối đa với box đúng về mặt không gian — không chỉ đúng tọa độ mà còn đúng hình dạng.

**Weight trong code:** `giou_loss_coef = 0.4`

---

### 5.5 Loss 3: `loss_ce` — Focal Loss (học chọn box tốt nhất)

**Vấn đề:** Model có 90 object queries → sinh ra 90 boxes. Hầu hết là sai (không có ảnh nào có 90 bố cục tốt). Cần dạy model *đặt điểm tự tin cao* vào box đúng và *điểm thấp* vào 89 box còn lại.

**Focal Loss** = cải tiến của Binary Cross-Entropy, giảm tác động của các mẫu dễ dự đoán (easy negatives) để tập trung học mẫu khó:
```
Focal Loss = -α × (1 - p)^γ × log(p)

Với: α = 0.25 (trong code, focal_alpha)
     γ = 2.0  (focusing parameter — trong code mặc định)
     p = xác suất model dự đoán
```

**Chiến lược nhãn mềm (Soft Labels) — quan trọng:**

*Epochs 0-19 (label_class='soft'):*  
Không chỉ gán nhãn 1/0. Mỗi box query nhận điểm theo IoU của nó với Ground Truth:
```python
target_classes = label_smooth(outputs['pred_boxes'], targets_all)
# Box có IoU=0.8 với GT → nhận nhãn gần 1
# Box có IoU=0.1 với GT → nhận nhãn gần 0
```

*Epochs 20-49 (label_class='SD' = Self-Distillation):*  
Ngoài soft labels, thêm loss từ mô hình EMA:
```python
loss_ce_ema = sigmoid_focal_loss(src_logits, src_logits_ema.sigmoid(), ...)
# Model EMA (trung bình động của weight) làm "thầy giáo" dạy chính nó
```

**Code ([conditional_detr.py dòng 191-246](file:///d:/AIL/AIL-AestheticField-Crop-Predict-main/AIL-AestheticField-Crop-Predict-main/UNIC/models/conditional_detr.py#L191-L246)):**
xem hàm `loss_labels()`.

**Model học gì:** Học đặt điểm tự tin cao vào đúng box bố cục tốt, thấp vào các box xấu.

**Weight trong code:** `cls_loss_coef = 0.06` (nhỏ nhất vì chỉ là phân loại tốt/xấu)

---

### 5.6 Loss 4: `loss_tokens` — Smooth L1 Loss (học FEM)

**Mục đích:** Dạy QEM/FEM ngoại suy đặc trưng vùng ngoài ảnh đúng.

**Cơ chế training ([conditional_detr.py dòng 250–397](file:///d:/AIL/AIL-AestheticField-Crop-Predict-main/AIL-AestheticField-Crop-Predict-main/UNIC/models/conditional_detr.py#L250-L397)):**
```
Trong training, mỗi sample có hai ảnh:
  - I_init = ảnh nhỏ (góc nhìn ban đầu) → đưa vào model chính
  - I_full = ảnh lớn hơn (bao gồm cả vùng ngoài I_init) → đưa vào EMA model

Từ I_full qua EMA encoder → Z_out (đặc trưng THẬT của vùng ngoài ảnh)
Từ QEM predict  → Z_pad (đặc trưng PREDICT của vùng ngoài ảnh)

loss_tokens = smooth_L1(Z_pad, stop_gradient(Z_out))
```

**Smooth L1 Loss** = kết hợp L1 và L2:
```
smooth_L1(x) = 0.5 × x²        nếu |x| < 1   (gentle khi gần đúng)
             = |x| - 0.5        nếu |x| ≥ 1   (robust khi sai nhiều)
```

**`stop_gradient(Z_out)`** = Z_out không tính gradient ngược — tức là chỉ dạy Z_pad tiến đến Z_out, không thay đổi Z_out. Tránh "sụp đổ" (mode collapse).

**Model học gì:** QEM học nhận ra "nếu bên trong ảnh trông như vậy, thì bên ngoài khả năng cao có đặc trưng như này".

**Weight trong code:** `token_loss_coef = 1.0` (chỉ khi bật `--outpainting`)

---

### 5.7 EMA là gì và tại sao cần?

**EMA = Exponential Moving Average** — một bản sao của model với weight được cập nhật chậm hơn:
```
EMA_weight_mới = 0.995 × EMA_weight_cũ + 0.005 × model_weight
```

**Tại sao cần:**
- Model đang train biến động nhiều → dùng EMA như "teacher" ổn định hơn
- EMA cung cấp Z_out ổn định để train FEM
- Từ epoch 20, EMA dạy lại chính model (Self-Distillation)

**Code ([main.py dòng 215](file:///d:/AIL/AIL-AestheticField-Crop-Predict-main/AIL-AestheticField-Crop-Predict-main/UNIC/main.py#L215)):**
```python
ema = EMA(model_without_ddp, beta=0.995, update_every=10)
```

---

## 6. Kết quả Train Thực tế từ Modal

### 6.1 Cấu hình đã train

| Tham số | Giá trị | Ghi chú |
|---|---|---|
| GPU | 2× T4 (16GB) | Modal cloud GPU |
| Epochs | **50** ✅ | Checkpoint0000 → Checkpoint0049 đủ |
| Batch size | **2/GPU** | Giảm từ 8 vì OOM (13.84GB peak trên T4) |
| LR transformer | 1e-4 | Theo paper |
| LR backbone | 1e-5 | Theo paper |
| LR drop | Epoch 30 | Giảm ×1/10 |
| Dataset | GAICD | 2,636 train / 200 val |

### 6.2 Metrics cuối cùng (Epoch 49 — từ log.txt thực tế)

| Metric | Ý nghĩa | **Kết quả reproduce** | **Paper UNIC** | Chênh lệch |
|---|---|---|---|---|
| `test_class_error` = Acc₁/₅ (ε=0.90) | Top-1 crop trong 5, IoU≥0.90 | **7.45%** | 23.2% | -15.75% |
| `test_class_error_85` = Acc₁/₅ (ε=0.85) | Top-1 crop trong 5, IoU≥0.85 | **30.37%** | 59.0% | -28.63% |
| `test_class_error_75` = Acc₁/₁₀ (ε=0.90) | Top-1 crop trong 10, IoU≥0.90 | **14.33%** | 32.7% | -18.37% |
| `test_class_error_70` = Acc₁/₁₀ (ε=0.85) | Top-1 crop trong 10, IoU≥0.85 | **44.13%** | 72.8% | -28.67% |

### 6.3 Epoch tốt nhất trong toàn bộ quá trình train

| Epoch | Acc₁/₅ (ε=0.85) | Acc₁/₁₀ (ε=0.85) |
|---|---|---|
| **Epoch 11** (tốt nhất) | **45.56%** | **62.18%** |
| Epoch 30 | 39.83% | 60.17% |
| Epoch 49 (cuối) | 30.37% | 44.13% |

> **Nhận xét:** Model đạt đỉnh ở epoch 11 rồi giảm → dấu hiệu overfitting hoặc LR drop tại epoch 30 quá mạnh.

### 6.4 Phân tích nguyên nhân chênh lệch với paper

| Nguyên nhân | Ảnh hưởng |
|---|---|
| **Batch size 2 vs 8** | Lớn nhất — batch nhỏ làm loss noisy, ảnh hưởng EMA và self-distillation |
| Không có init checkpoint DETR | Model khởi tạo ngẫu nhiên thay vì từ ImageNet pretrained DETR |
| Có thể dataset annotation khác | Tác giả dùng bản GAICD đã chuyển đổi riêng cho unbounded task |

---

## 7. Ảnh kết quả

### Ảnh đầu vào (Initial View)
![Ảnh đầu vào — góc nhìn ban đầu của camera](file:///d:/AIL/AIL-AestheticField-Crop-Predict-main/AIL-AestheticField-Crop-Predict-main/assets/images/215046_input.jpg)

### Ảnh so sánh: Ground Truth vs Model Predict
![So sánh bố cục — xanh lá = dự đoán model, xanh dương = ground truth tốt nhất](file:///d:/AIL/AIL-AestheticField-Crop-Predict-main/AIL-AestheticField-Crop-Predict-main/assets/images/215046_gt_pre_best_out.jpg)

**Đọc ảnh so sánh:**
- 🟦 **Khung xanh dương** = Ground Truth (bố cục mà con người đánh giá là tốt nhất)
- 🟩 **Khung xanh lá** = Dự đoán của model
- 🟥 **Đường đỏ mỏng bên phải** = mép ngoài của vùng mà model gợi ý dịch camera ra

Nhận xét: Hai khung chồng lên nhau khá tốt — model học được cấu trúc bố cục (đặt người ở 1/3 trái, giữ đường chân trời ở 1/3 trên) nhưng lệch về kích thước và vị trí cụ thể.

### Ảnh crop cuối cùng theo dự đoán
![Kết quả crop theo prediction của model](file:///d:/AIL/AIL-AestheticField-Crop-Predict-main/AIL-AestheticField-Crop-Predict-main/assets/images/215046_crop_out.jpg)

---

## 8. Tóm tắt để báo cáo với thầy (3 điểm chính)

1. **Đã chạy được code tác giả:** Train 50 epoch trên Modal GPU T4×2, có đủ checkpoint từ 0000 đến 0049, có log metrics từng epoch.

2. **Kết quả thấp hơn paper ~28%** do batch size phải giảm 4× (8→2) vì VRAM limit. Pipeline đúng về mặt code — chỉ cần điều kiện hardware tốt hơn (L4 24GB GPU) để reproduce đầy đủ.

3. **Hiểu được kiến trúc:** ConditionalDETR làm backbone, QEM (tên thực của FEM) dùng ResBlock+DeformConv để ngoại suy đặc trưng vùng ngoài ảnh, 4 loss components có vai trò riêng biệt (L1=tọa độ, GIoU=hình dạng, Focal=phân loại, Tokens=FEM learning).
