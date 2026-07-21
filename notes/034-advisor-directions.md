---
paper_id: "034"
title: "Phân tích 3 hướng đề xuất sau buổi thảo luận với GVHD (mục tiêu: conference / Q4)"
worker: "gobal-orchestrator (advisory)"
date: "2026-07-07"
sources:
  - notes/034-remake.md (code thật + kết quả reproduce)
  - notes/034-summary.md, notes/034-pipeline.md (paper UNIC)
  - notes/008-pipeline.md (3D Aesthetic Field)
  - notes/research-gap-unic-034.md
  - README.md (đề xuất Gaussian AFF)
---

# Phân tích 3 hướng đề xuất — độ khả thi thực nghiệm & mức đóng góp

> Nguyên tắc của tài liệu này: mọi nhận định đều dựa trên (a) code thật của UNIC đã đọc,
> (b) kết quả reproduce thật ngày 03/07/2026, (c) các paper đã distill trong `notes/`.
> Chỗ nào là suy luận chưa kiểm chứng thực nghiệm sẽ ghi rõ **[cần thực nghiệm]**.

---

## 0. Nền tảng phải sửa TRƯỚC KHI làm bất kỳ hướng nào (quan trọng nhất)

Kết quả reproduce hiện tại: **Acc1/5(ε=0.85) = 30.37% @ epoch 49 vs paper 59.0%**, và
epoch tốt nhất thực tế là **epoch 11 (45.56%)** — mô hình *suy giảm* sau đó.
Nguyên nhân đã xác định trong `034-remake.md`: batch_size=2 (paper dùng 8, OOM trên T4),
không có checkpoint DETR pretrain.

**Hệ quả logic:** nếu baseline của mình chỉ đạt 30%, thì mọi "cải tiến" cộng thêm đều
không có ý nghĩa khoa học — reviewer sẽ hỏi ngay "baseline của anh sao thấp hơn paper 29
điểm?". Vì vậy bước 0 bắt buộc:

1. **Gradient accumulation** để mô phỏng batch 8 trên T4: `batch=2 × accum_steps=4`
   (sửa trong `engine.py`: gọi `optimizer.step()` mỗi 4 iteration). Chi phí: ~0đ, chỉ
   chậm hơn ~không đáng kể. Hoặc thuê L4 24GB trên Modal (~$0.80/h) chạy batch=8 thật.
2. Chạy lại 50 epoch → có **baseline nội bộ đáng tin** (kỳ vọng tiến gần 59% hơn).
3. Mọi ablation sau này so với baseline nội bộ này, cùng seed, cùng config.

Không có bước 0 thì cả 3 hướng dưới đây đều không thể viết thành paper.

---

## 1. Hướng 1 — Đổi backbone sang "conVigNET" + cho transformer học từ epoch 30

### 1a. Tên model
Không tồn tại model tên "conVigNET". Theo mô tả "chạy song song CNN với Transformer",
các ứng viên thật là:

| Tên thật | Cấu trúc | Ghi chú |
|---|---|---|
| **Conformer** (Peng et al., ICCV 2021) | 2 nhánh song song CNN + ViT, nối bằng Feature Coupling Units | Khớp mô tả "song song" nhất |
| **Mobile-Former** (CVPR 2022) | MobileNet ∥ Transformer, cầu nối 2 chiều | Song song, nhẹ |
| ConvNeXt (CVPR 2022) | **Thuần CNN** (hiện đại hoá ResNet) | KHÔNG song song — nếu thầy nói tên này thì mô tả "song song" là nhầm |
| ConViT / CvT | Transformer có inductive bias conv | Không phải 2 nhánh song song |

→ Cần hỏi lại thầy tên chính xác. Nếu chỉ cần "backbone mạnh hơn ResNet-50" thì
ConvNeXt-T hoặc Swin-T là lựa chọn chuẩn, có sẵn trong `timm`, thay được trong
`UNIC/models/backbone.py` (vị trí duy nhất định nghĩa backbone).

### 1b. Đánh giá "cho transformer học từ epoch 30 để tránh overfit"
**Không có cơ sở — và ngược với thực hành chuẩn.**
- Trong UNIC, transformer (encoder + decoder + heads) chính là bộ phận *tạo ra dự đoán*.
  Đóng băng nó 30 epoch nghĩa là 30 epoch đầu chỉ train CNN với gradient đi qua một
  decoder ngẫu nhiên → tín hiệu học vô nghĩa.
- Thực hành chuẩn là **ngược lại** (kiểu ULMFiT/fine-tuning): đóng băng phần *pretrained*
  (backbone) trước, train phần mới trước, rồi unfreeze dần. UNIC đã làm bản mềm của việc
  này bằng **LR phân tầng**: backbone 1e-5, transformer 1e-4 (thấy trong `main.py`).
- Overfit quan sát được trong lần reproduce (best epoch 11, sau đó tụt) khả năng cao do
  **batch=2 gây gradient nhiễu + self-distillation bật từ epoch 20 trên nền mô hình còn
  yếu**, không phải do "transformer học từ đầu".

### 1c. Phản biện của thầy ("loss của transformer đã có cơ chế chống overfit")
Đúng một phần, và có thể chỉ ra chính xác trong code (`conditional_detr.py`):
- **Soft-label + Focal loss**: epoch 0–19 dùng soft label theo IoU (quality guidance),
  hoạt động như label smoothing — một dạng regularization thật.
- **EMA self-distillation** (epoch 20+, beta=0.995): teacher trung bình hoá trọng số làm
  mượt nhãn — cũng là regularizer.
- **Deep supervision (aux losses)** ở mọi lớp decoder (chuẩn DETR) + dropout trong
  transformer.

**Nhưng** dữ liệu thật của chính mình cho thấy các cơ chế này *không đủ* khi batch=2:
mô hình vẫn suy giảm sau epoch 11. Đây là lập luận tốt để trình bày lại với thầy:
"cơ chế có, nhưng điều kiện huấn luyện (batch nhỏ) phá vỡ nó — em sẽ sửa bằng gradient
accumulation trước".

### 1d. Kết luận hướng 1
- Đổi backbone **một mình** = đóng góp yếu ("backbone swap"), reviewer hội nghị cũng
  thường từ chối. Chỉ nên làm như **một dòng trong bảng ablation** kèm hướng 2/3.
- Ý "transformer học từ epoch 30": **bỏ**. Thay bằng: sửa batch (bước 0) + cân nhắc
  early-stopping theo validation (best epoch 11 là bằng chứng).

---

## 2. Hướng 2 — Thầy đề xuất "thêm 1 loss" (bạn chưa hiểu thêm loss gì)

### 2a. Loss hiện có trong code (để biết mình đang thêm vào đâu)
```
L_total = L_comp + L_extra
L_comp  = 1.0·loss_bbox(L1) + 0.4·loss_giou + 0.06·loss_ce(Focal, soft-label)
L_extra = 1.0·loss_tokens(smooth-L1, chỉ bật khi --outpainting)
```

### 2b. Các ứng viên loss THÊM được — xếp theo (dễ làm → khó), tất cả chạy được trên GAICD

| # | Loss đề xuất | Ý nghĩa | Chi phí cài đặt | Cơ sở |
|---|---|---|---|---|
| L-A | **Ranking loss trên MOS của GAICD** (pairwise hinge hoặc listwise) | GAICD có điểm MOS cho ~90 crop/ảnh; hiện UNIC chỉ dùng qua soft-label ce. Ép thứ hạng p_pred khớp thứ hạng MOS → tối ưu trực tiếp metric Acc1/K | Thấp: thêm ~30 dòng trong `conditional_detr.py`, không thêm model nào | GAIC (Zeng et al., TPAMI 2020) đã chứng minh ranking loss hiệu quả cho chính dataset này |
| L-B | **Depth-consistency loss cho vùng ngoại suy** | Ép Z_pad nhất quán với depth prior ở biên (độ sâu biến thiên trơn qua biên ảnh) | Trung bình: cần depth map (khớp hướng 3) | Kết hợp tự nhiên với hướng 3 — hai đóng góp khoá vào nhau |
| L-C | **Aesthetic distillation loss** (distill từ VEN/CLIP-aesthetic vào Z_vis∪Z_pad) | Bản "lite" của C2 trong README, lấy ý từ paper 008 nhưng ở 2D, không cần 3DGS | Trung bình-cao: cần chạy teacher model | Paper 008 đã chứng minh distill aesthetic feature khả thi |

**[cần thực nghiệm]** — không cam kết trước loss nào sẽ tăng điểm; đó chính là nội dung
bảng ablation của paper.

### 2c. "Thêm 1 loss có đủ Q4 không?"
Trung thực: **một mình một loss = mỏng**, kể cả Q4. Công thức đủ cho Q4 / hội nghị
(Scopus-indexed) thường là:

> 1 động cơ rõ (limitation UNIC tự nhận: *không dùng depth*) + 2 thành phần kỹ thuật
> (nhánh depth + 1 loss mới) + ablation đầy đủ trên GAICD + test chéo FLMS + phân tích
> định tính (ảnh minh hoạ).

→ **Hướng 2 và hướng 3 nên gộp thành MỘT paper**, không tách.

---

## 3. Hướng 3 — Nhánh depth song song ResNet (đề xuất của bạn)

### 3a. Chỉnh lại cách trình bày (chỗ bạn nói chưa chuẩn với thầy)
Cách bạn nói: *"để nó học tốt hơn và giảm loss nhanh hơn"* — **sai trọng tâm**. Thêm
depth không có lý do gì làm "giảm loss nhanh hơn" (thậm chí thêm tham số có thể hội tụ
chậm hơn). Cách trình bày đúng về mặt học thuật:

1. **Bố cục ảnh phụ thuộc cấu trúc không gian**: tách chủ thể/hậu cảnh, đường dẫn mắt,
   tỷ lệ chiếm khung — đều là thuộc tính *hình học*, mà feature RGB của ResNet chỉ mã
   hoá gián tiếp.
2. **Chính tác giả UNIC liệt kê "không dùng depth" là limitation** (Conclusion, đã ghi
   trong `notes/034-summary.md`) → mình đang lấp một khoảng trống tác giả tự thừa nhận,
   không phải bịa ra vấn đề.
3. **Paper 008 là bằng chứng gián tiếp**: đưa cấu trúc 3D vào giúp đánh giá thẩm mỹ tốt
   hơn (VEN score 2.03 vs 1.61 của UNIC). Mình làm phiên bản 2D-friendly: depth prior
   thay vì 3DGS đầy đủ.
4. Kỳ vọng cụ thể, đo được: bbox gợi ý tôn trọng ranh giới chủ thể theo chiều sâu hơn
   → tăng Acc1/5, Acc1/10; **[cần thực nghiệm]** để xác nhận.

### 3b. Thiết kế cài đặt (chạy được thật, xếp theo độ rẻ)

**Bước tiền xử lý chung (offline, rẻ):** chạy **Depth Anything V2 Small (~25M, frozen)**
trên toàn bộ GAICD (2636 train + 500 test) MỘT LẦN, lưu depth map ra file `.npy`.
Không train depth model — chỉ dùng như prior. Chạy được trên chính Modal T4 hiện có,
ước lượng < 1 giờ.

| Phương án fusion | Cách làm | Sửa ở đâu | Độ rủi ro |
|---|---|---|---|
| **F1 — Depth như kênh thứ 4** | Concat depth (1 kênh) vào RGB → conv1 nhận 4 kênh (copy weight kênh R cho kênh mới) | `backbone.py` vài dòng + dataloader | Thấp nhất, nhưng phá pretrain conv1 một phần |
| **F2 — Nhánh depth nhẹ song song** (khuyến nghị) | Encoder nhỏ (4–5 conv block hoặc ResNet-18 cắt ngắn) ăn depth map → feature D; fuse với h_init bằng concat + 1×1 conv (hoặc cộng có trọng số học được) trước khi vào Transformer Encoder | `backbone.py` + `conditional_detr.py` chỗ ghép feature | Trung bình — đúng ý "song song" bạn trình bày với thầy |
| **F3 — Depth làm bias vị trí cho attention** | Đưa depth embedding vào positional encoding của encoder | `transformer.py` | Cao hơn, để dành ablation phụ |

**VRAM:** nhánh F2 nhỏ (~2–11M tham số) — vẫn vừa T4 khi kết hợp gradient accumulation
của bước 0.

### 3c. Quy trình thực nghiệm cụ thể (trả lời "chạy như thế nào")

```
Tuần 1  — Bước 0: gradient accumulation, re-train baseline 50 epoch trên Modal
          → có số baseline nội bộ đáng tin + biết best-epoch policy
Tuần 2  — Precompute depth maps (Depth Anything V2 Small, offline)
          Cài F2 (nhánh depth + fusion), train cùng config/seed với baseline
Tuần 3  — Thêm loss (chọn L-A ranking loss trước vì rẻ nhất; L-B nếu kịp)
          Train biến thể: baseline / +depth / +loss / +depth+loss
Tuần 4  — Test chéo FLMS, ảnh định tính, viết ablation table
Chỉ số  — Acc1/5, Acc1/10 (ε=0.90 và 0.85), IoU, Disp — script eval đã có sẵn
          trong engine.py, không phải viết mới
```

Tổng chi phí GPU ước tính: 4–5 lần train 50-epoch ≈ trong khả năng Modal T4/L4 hiện có.

---

## 4. Về nỗi sợ "lộ trình Q1 trên git chỉ là lý thuyết / GS-FEM có khả thi không"

Trả lời trung thực, hai vế:

**Vế bạn ĐÚNG:** 3DGS *nguyên bản* (như paper 008) cần multi-view + camera pose
(COLMAP/GPS — chính paper 008 ghi limitation này). GAICD là ảnh 2D đơn, không pose
→ **3DGS đầy đủ trên bài toán này là không khả thi**. Trực giác của bạn chuẩn.

**Vế bạn CHƯA BIẾT:** GS-FEM trong README **không cần môi trường render 3D**. Tồn tại
dòng nghiên cứu **2D Gaussian Splatting trên mặt phẳng ảnh** — tiêu biểu
*GaussianImage* (Zhang et al., ECCV 2024): biểu diễn ảnh bằng các Gaussian 2D
(μ∈R², Σ 2×2, feature/màu), rasterize khả vi thuần PyTorch/CUDA, không cần pose,
không cần 3D. GS-FEM = phiên bản feature-space của ý này: mỗi patch nhìn thấy →
một Gaussian 2D mang feature; vì Gaussian có đuôi trải vô hạn, việc "splat" tự nhiên
**lan feature ra ngoài biên** — đó chính là cơ sở toán học cho ngoại suy, thay cho
QEM (lưu ý: FEM trong code thật là QEM — ResBlock + DeformableConv, không phải
transformer như paper viết).

**Đánh giá rủi ro:** GS-FEM khả thi về cài đặt nhưng **rủi ro nghiên cứu trung-cao**
(không có gì bảo đảm thắng DeformableConv của QEM). Chiến lược hợp lý:

```
Paper 1 (hội nghị/Q4, ~1-2 tháng): Depth branch + 1 loss mới  ← chắc ăn, chạy được ngay
Paper 2 (Q1, sau đó):             GS-FEM thay QEM, tái dùng toàn bộ hạ tầng Paper 1
```

Không cần "dám hay không dám" đề xuất lộ trình Q1 với thầy — đề xuất **theo giai đoạn**:
làm phần chắc trước, phần Q1 để làm follow-up khi đã có baseline + depth pipeline chạy ổn.

---

## 5. Tóm tắt phán quyết

| Hướng | Phán quyết | Lý do ngắn |
|---|---|---|
| 0. Sửa baseline (batch, accumulation) | **BẮT BUỘC, làm đầu tiên** | Baseline 30% vs 59% → mọi so sánh vô nghĩa |
| 1a. Đổi backbone | Chỉ làm như ablation phụ | Backbone swap một mình = đóng góp yếu |
| 1b. Transformer học từ epoch 30 | **Bỏ** | Ngược thực hành chuẩn; decoder random 30 epoch là vô nghĩa |
| 2. Thêm loss (L-A ranking là rẻ nhất) | Làm, nhưng **gộp với hướng 3** | Một loss đơn lẻ mỏng cho cả Q4 |
| 3. Nhánh depth song song (F2) | **Làm — đây là core của paper hội nghị** | Lấp limitation tác giả tự nhận; 008 là bằng chứng gián tiếp; chạy được trên hạ tầng sẵn có |
| GS-FEM (Q1 roadmap) | Khả thi kỹ thuật (2D GS, không cần 3D render), để làm Paper 2 | Rủi ro trung-cao, cần baseline vững trước |

## Thuật ngữ (Glossary)

| English | Tiếng Việt | Giải thích ngắn |
|---|---|---|
| gradient accumulation | tích luỹ gradient | Cộng dồn gradient qua nhiều batch nhỏ rồi mới update — mô phỏng batch lớn trên GPU nhỏ |
| ranking loss | hàm mất mát xếp hạng | Phạt khi thứ tự điểm dự đoán sai so với thứ tự ground-truth (MOS) |
| monocular depth estimation | ước lượng độ sâu đơn ảnh | Dự đoán depth map từ 1 ảnh RGB (Depth Anything, MiDaS) |
| label smoothing / soft label | nhãn mềm | Nhãn không phải 0/1 tuyệt đối → giảm overconfidence, một dạng regularization |
| deep supervision (aux loss) | giám sát sâu | Đặt loss ở mọi lớp decoder trung gian (chuẩn DETR) |
| 2D Gaussian Splatting | splatting Gaussian 2D | Biểu diễn ảnh/feature bằng Gaussian trên mặt phẳng ảnh, rasterize khả vi, không cần pose 3D |
