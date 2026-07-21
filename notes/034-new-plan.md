---
paper_id: "034"
title: "Kế hoạch Q4 chi tiết — AUFE-Q4 (bỏ Q1), kèm đánh giá 3 hướng: backbone swap · depth · loss"
worker: "gobal-orchestrator (Q4 execution plan)"
date: "2026-07-15"
scope: "CHỈ Q4 — mọi thành phần Q1 (AUFE-Field/2D-GS, active multi-step) bị loại khỏi phạm vi"
sources:
  - notes/034-combined-design.md (thiết kế AUFE, công thức gốc)
  - notes/034-independent-proposal.md (budget, Modal, baseline fix)
  - notes/034-advisor-directions.md (3 hướng GVHD, bác bỏ freeze-epoch-30)
  - papers/034 (full-text đã đọc 2026-07-15 — xác nhận LR decay epoch 30, limitation depth + out-of-border object)
  - papers/008 (full-text đã đọc 2026-07-15 — VEN teacher layer 23, 32-dim, frozen; không thấy code link)
ledger: C-005
---

# Kế hoạch Q4 — AUFE-Q4

## 0. Venue Claim Card

- **Proposal:** AUFE-Q4 — ngoại suy đặc trưng có thẩm mỹ + bất định hiệu chỉnh trên khung
  QEM sẵn có của UNIC (aesthetic distillation + heteroscedastic uncertainty + reliability
  gating), cộng ranking loss; depth fuse và backbone swap chỉ là ablation phụ.
- **Novelty tier:** T1 (recipe mạnh) — thêm 2 head tuyến tính nhỏ + 1 loss hợp nhất +
  gating 2 scalar; **không** thay đổi kiến trúc module (QEM giữ nguyên lõi). Theo rubric
  §1 research-proposal-integrity, đây chưa phải T2.
- **Venue band:** hội nghị Scopus / tạp chí Q4. Điều kiện lên đỉnh band: (i) baseline tái
  lập được ~59% hoặc internal baseline được nói rõ trong paper; (ii) ablation ≥5 nhánh;
  (iii) cross-dataset FLMS; (iv) hình định tính heatmap $s_i$.
- **Downgrade triggers:** teacher thẩm mỹ không tải được · related-work scan phát hiện
  prior "uncertainty-/aesthetic-aware feature extrapolation for cropping" · pilot cho
  thấy $s_i$ collapse/explode không khắc phục được · baseline không chạy lại được.
- **Confidence:** medium-high — cơ chế đều là kỹ thuật đã kiểm chứng, rủi ro chính nằm ở
  teacher và baseline, cả hai đều kiểm tra được trước khi tốn tiền GPU.
- **Ledger:** C-005 (notes/claims-ledger.md).

---

## 1. Đánh giá 3 hướng bạn nêu

### 1.1. Thay backbone CNN (→ CNN+Transformer hoặc CNN khác) — ƯU TIÊN THẤP NHẤT

Hiện trạng: UNIC = **ResNet-50 → Transformer Encoder 6 lớp → QEM → Decoder 6 lớp**,
khởi tạo từ checkpoint DETR-R50. Tức là mô hình *vốn đã là* CNN+Transformer — "thay
backbone" nghĩa là thay riêng phần trích đặc trưng ResNet-50 (bằng ConvNeXt-T, Swin-T,
EfficientNet…).

Vì sao xếp cuối:

1. **Mất khởi tạo DETR-R50** — chính việc thiếu checkpoint này là một trong hai nguyên
   nhân baseline hiện tại chỉ đạt 30–45% thay vì 59%. Đổi backbone thì không còn
   checkpoint DETR tương thích, phải train từ ImageNet-only → lặp lại đúng cái hố đang
   phải sửa, tốn thêm nhiều epoch/tiền để hội tụ.
2. **Không có câu chuyện khoa học**: theo rubric, backbone swap là ví dụ điển hình của
   T1-recipe; reviewer coi là engineering, không phải đóng góp. Nó không giải thích
   *vì sao* kết quả tốt hơn ngoài "backbone mới mạnh hơn".
3. Chi phí: mỗi biến thể backbone = 1 run full ~\$12 (2×T4, 10h) + công chỉnh LR.

**Vai trò đúng:** nếu dư budget sau khi các run chính có số dương — chạy ĐÚNG 1 biến thể
(khuyên ConvNeXt-Tiny, có ImageNet-1k pretrain, drop-in thay ResNet dễ) trên config tốt
nhất, đưa vào **bảng phụ** như bằng chứng phương pháp không phụ thuộc backbone. Không
đưa vào phần đóng góp.

### 1.2. "Deepwise" — bạn đang nhớ đến **Depth Anything V2** (mô hình ước lượng độ sâu)

Phân biệt tên trước: *depthwise (separable) convolution* là kỹ thuật tích chập nhẹ
(MobileNet), **không liên quan** độ sâu cảnh. Theo mô tả của bạn ("hiểu được độ sâu của
ảnh"), thứ đã bàn là **Depth Anything V2 Small** — mô hình monocular depth estimation,
frozen, chạy offline.

Cơ chế đã thiết kế (mục 3.8 của 034-combined-design.md):

1. Chạy Depth Anything V2 **một lần offline** trên toàn GAICD → lưu depth map $D$ ra file
   (không tốn GPU lúc train).
2. Fuse vào đặc trưng **TRƯỚC Transformer Encoder** (bạn nhớ "thêm vào bên trong
   transformer phía sau" — gần đúng: nó vào *đầu vào* của encoder, để mọi tầng phía sau,
   kể cả QEM, đều nhìn thấy):

$$
h^{fused} = h_{init} + \mathrm{Conv}_{1\times1}\big(E_d(D)\big)
$$

   với $E_d$ là encoder nhẹ. Token vùng nhìn thấy mang thêm cấu trúc hình học → module
   ngoại suy phía sau có "nền" tốt hơn khi đoán vùng ngoài biên.
3. Tuỳ chọn: loss trơn depth ở biên (phạt depth ước lượng của vùng ngoại suy sát biên
   nếu nhảy bậc so với vùng thấy).

**Giới hạn thật (đánh giá trung thực, giữ nguyên từ combined-design):** depth chỉ biết
vùng *nhìn thấy* — vùng ngoài biên thì depth cũng mù. Vì vậy nó cải thiện ngoại suy
**gián tiếp** (nền tốt hơn) chứ không trực tiếp "dự đoán ngoại biên hiểu độ sâu" như bạn
nhớ. Paper 034 tự nhận "more scene information (e.g., depth) could be leveraged" trong
Limitation — tức có chỗ dựa để đưa vào, nhưng vai trò đúng là **1 nhánh ablation**
(run R5), không phải trụ đóng góp.

### 1.3. Hàm loss đề xuất — đây là TRỤ CHÍNH của Q4, và đúng như bạn đoán

Loss tổng Q4:

$$
\mathcal{L}^{Q4} = \mathcal{L}_{comp} + \mathcal{L}_{ext}^{AU} + \lambda_r\,\mathcal{L}_{rank}
$$

- $\mathcal{L}_{comp}$: giữ nguyên của UNIC (bbox L1 + GIoU + focal).
- $\mathcal{L}_{ext}^{AU}$: **loss ngoại suy hợp nhất** — cái "làm ngoại suy đỡ mù hơn"
  theo đúng HAI nghĩa:

  **(a) Đỡ mù về NỘI DUNG — aesthetic distillation.** QEM gốc chỉ ngoại suy đặc trưng
  thị giác thô. Ta thêm head $H_{aes}: z_i \to a_i$ và bắt $a_i$ khớp đặc trưng thẩm mỹ
  $A_{out}$ do teacher frozen chấm trên ảnh full-view (chỉ có lúc train). Ngoại suy học
  đúng đại lượng bài toán cần ("ngoài kia có đẹp không") thay vì "ngoài kia trông giống gì".

  **(b) Đỡ mù về ĐỘ TIN — heteroscedastic uncertainty.** Head $H_{unc}: z_i \to s_i$;
  residual kép $r_i$ (thị giác + thẩm mỹ) được bọc Laplace NLL:

$$
\mathcal{L}_{ext}^{AU} = \frac{1}{N}\sum_{i=1}^{N}\big[e^{-s_i}\,r_i + s_i\big], \qquad r_i = \mathrm{smooth}\text{-}\ell_1\big(z_i, \mathrm{sg}(z^{out}_i)\big) + \lambda_a\,\mathrm{smooth}\text{-}\ell_1\big(a_i, \mathrm{sg}(a^{out}_i)\big)
$$

  Điểm dừng đạo hàm $s_i^{*} = \ln r_i$: vùng không thể đoán (vật thể lạ ngoài biên) tự
  nhận $s_i$ cao. Rồi **reliability gating** đưa $s_i$ vào suy luận:

$$
\tilde{z}_i = z_i \cdot \sigma\big(\alpha\cdot(-s_i) + \beta\big)
$$

  → decoder tự bớt tin token bịa. Đây là mảnh sửa ĐÚNG failure case UNIC tự nhận trong
  Section 5 ("unexpected people near the border... may affect aesthetics quality").

- $\mathcal{L}_{rank}$: ranking loss trên MOS của GAICD — cái này đúng là loại "đổi loss
  cho học tốt hơn": nó ép head confidence xếp hạng khung đúng thứ tự người chấm, khớp
  trực tiếp với metric Acc1/5. Tiền lệ: GAIC (TPAMI 2020). Đóng góp phụ, rẻ.

**Quan hệ với 2 hướng kia:** ba hướng TRỰC GIAO (không phụ thuộc nhau) — loss thay đổi
*cái được học và mức tin*, depth/backbone cải thiện *đầu vào*. Kết hợp được, nhưng câu
chuyện của paper Q4 nằm ở loss + gating; backbone và depth chỉ là dòng bảng phụ.

---

## 2. Trình tự thực hiện (thứ tự ưu tiên BẮT BUỘC)

```
Bước 0  Sửa baseline (bắt buộc, chưa xong thì không làm gì khác)
        - load checkpoint DETR-R50 (verify main.py:121)
        - effective batch 8 (2 GPU × batch 2 × grad accumulation 2)
        - giữ LR decay ×0.1 tại epoch 30 cho CẢ backbone lẫn transformer
          (paper xác nhận — KHÔNG phải freeze; đề xuất freeze của GVHD không có căn cứ)
        - mục tiêu: Acc1/5(ε=0.85) tiệm cận 59% · nếu không đạt → mọi so sánh dùng
          INTERNAL baseline và paper nói rõ điều đó
Bước 1  Xác minh tiền đề (mục 4 — checklist, làm trước khi viết code mới)
Bước 2  Pilot ~$5: +H_aes +H_unc +gating, vài epoch / subset
        - theo dõi s_i: clamp [-5,5], λ_unc ramp-up, LR head unc thấp hơn 10×
Bước 3  Full runs + ablation (mục 3)
Bước 4  Eval GAICD test + FLMS cross-dataset + hình định tính heatmap s_i
Bước 5  Viết paper theo chain paper-writing-integrity §6
```

**Budget (2×T4 Modal, ~\$11.8/run full 50 epochs):** Bước 0 một run ~\$12 · pilot ~\$5 ·
4 run chính ~\$47 · eval ~\$2 → **lõi ~\$66**; thêm R5 (depth) +\$12, R6 (backbone) +\$12
nếu dư. (Cao hơn ước tính \$40–45 cũ vì tính đủ run baseline-fix riêng.)

---

## 3. Ma trận ablation cho bài báo

| Run | Config | Trả lời câu hỏi |
|---|---|---|
| R0 | UNIC baseline đã sửa (bước 0) | mốc so sánh |
| R1 | R0 + aesthetic distillation ($H_{aes}$, $\lambda_a$) | thẩm mỹ một mình giúp bao nhiêu |
| R2 | R0 + uncertainty + gating ($H_{unc}$) | bất định một mình giúp bao nhiêu |
| R3 | R0 + cả hai (AUFE core) | hai cơ chế có bổ trợ không |
| R4 | R3 + ranking loss = **full Q4** | số headline |
| R5 *(tuỳ chọn)* | R4 + depth fuse | depth có đáng giữ không |
| R6 *(tuỳ chọn)* | R4 với ConvNeXt-T | phương pháp có phụ thuộc backbone không |

Metric: GAICD Acc1/5, Acc1/10 (ε∈{0.90, 0.85}), IoU, Disp; FLMS: IoU, Disp.
Hình định tính "ăn tiền": heatmap $s_i$ chồng lên vùng ngoài biên — case có vật thể lạ
sát biên (đúng failure case Section 5 của paper gốc).

---

## 4. Checklist xác minh TRƯỚC khi code (chặn rủi ro bằng 0 đồng GPU)

1. **Teacher thẩm mỹ.** VEN (paper 008) — bản arXiv **không kèm link code**; giả định
   không public. Fallback theo thứ tự: LAION aesthetic predictor (CLIP ViT-L/14, public
   trên HF) → NIMA (AVA). Lưu ý từ full-text 008: họ dùng layer 23 của VEN
   ($14\times14\times512$) làm distillation target và nén xuống 32-dim — với teacher thay
   thế phải TỰ chọn layer trung gian tương đương và quyết định số chiều $a_i$.
   `[phải xác minh tải được trước khi chốt]`
2. **Format MOS per-crop của GAICD** trong dataloader thật (cho $\mathcal{L}_{rank}$).
3. **Alignment**: resolution feature map teacher ↔ lưới token ngoại suy — quyết định
   trước khi precompute $A$ ra `.npy`.
4. **Checkpoint DETR-R50** tải được (cho bước 0).
5. **Related-work scan**: "uncertainty-aware / aesthetic-aware feature extrapolation,
   image composition" — làm sau khi có số, trước khi viết.

---

## 5. Rủi ro & cách xử lý

| Rủi ro | Mức | Xử lý |
|---|---|---|
| Teacher không tải được | Trung bình | Checklist mục 4.1 chặn trước; 3 ứng viên dự phòng |
| $s_i$ nổ / collapse | Thấp | clamp [-5,5] + λ_unc ramp-up + LR head thấp 10× — theo dõi ở pilot |
| Baseline không lên ~59% | Trung bình | internal baseline + khai thật trong paper (integrity §5.3) |
| Depth vô ích (R5 không cải thiện) | Trung-cao | chấp nhận — nó là ablation, kết quả âm vẫn báo cáo được |
| Prior work trùng ý | Thấp-trung | scan mục 4.5; nếu trùng → reframe phần novelty, không rút claim lặng lẽ (ledger §3) |

---

## Thuật ngữ (Glossary)

| English | Tiếng Việt | Giải thích ngắn |
|---|---|---|
| backbone swap | thay xương sống | Đổi mạng trích đặc trưng (ResNet-50 → ConvNeXt…); T1-recipe, không phải đóng góp |
| monocular depth estimation | ước lượng độ sâu đơn ảnh | Dự đoán depth map từ 1 ảnh (Depth Anything V2) |
| aesthetic distillation | chưng cất thẩm mỹ | Bắt đặc trưng ngoại suy khớp đặc trưng thẩm mỹ của teacher frozen |
| heteroscedastic uncertainty | bất định dị phương sai | Mỗi vị trí dự đoán kèm độ bất định riêng $s_i$ |
| reliability gating | cổng tin cậy | Nén biên độ token theo $s_i$ trước khi vào decoder |
| internal baseline | baseline nội bộ | Kết quả tự chạy lại, dùng làm mốc khi không tái lập được số paper |
