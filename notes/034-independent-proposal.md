---
paper_id: "034"
title: "Đề xuất cải tiến ĐỘC LẬP cho UNIC (chỉ từ paper 034 + code thật) — mục tiêu Q4, lộ trình Q1, ngân sách $60–90"
worker: "gobal-orchestrator (independent proposal)"
date: "2026-07-07"
constraint: "Ngân sách GPU $60 (tối đa $90 qua 3 tài khoản Modal) · 2×T4 hoặc 2×L4 · one-shot, không được phép thất bại"
sources:
  - notes/034-summary.md, notes/034-pipeline.md (paper)
  - notes/034-remake.md (code thật + log reproduce 03/07/2026)
  - UNIC/main.py (verify trực tiếp ngày 07/07/2026: resume + EMA + checkpoint format)
---

# Đề xuất độc lập: UA-FEM — Uncertainty-Aware Feature Extrapolation

> Đề bài: quên mọi đề xuất trên git (depth, Gaussian AFF). Chỉ nhìn paper 034 + code
> thật + log reproduce, với $60 GPU, một phát ăn ngay — thì cải tiến gì?

---

## 1. Chẩn đoán độc lập: mắt xích yếu nhất của UNIC nằm ở đâu?

Đọc paper + code, điểm yếu **rẻ nhất để khai thác** không phải backbone, không phải
depth, mà là:

**UNIC ngoại suy feature "mù" và decoder tin các feature bịa ra đó tuyệt đối.**

- QEM (tên thật của FEM trong code) sinh `Z_pad` từ noise MLP + 8 ResBlock. `Z_pad` là
  feature **được bịa ra** (hallucinated) — không có pixel thật nào phía sau.
- Decoder nhận `Z_vis ∪ Z_pad` và **đối xử hai loại token như nhau** — không có cơ chế
  nào cho decoder biết "token này là đồ thật, token kia là đồ đoán, độ tin cậy bao nhiêu".
- Hệ quả chính là limitation tác giả tự nhận trong Conclusion: *"unexpected objects
  outside the border"* — model đề xuất box lấn ra vùng mà nó đoán sai nhưng không hề
  biết mình đoán sai.
- `L_extra = smooth-L1(Z_pad, sg(Z_out))` ép mọi vị trí phải khớp ground-truth **với
  trọng số bằng nhau**, kể cả những vị trí về nguyên tắc không thể đoán được (vật thể
  mới xuất hiện ngoài biên). Đây là mô hình hồi quy đồng phương sai (homoscedastic) cho
  một bài toán bản chất dị phương sai (heteroscedastic).

→ Cải tiến tự nhiên, có nền tảng lý thuyết vững, và **gần như miễn phí về tham số/VRAM**:
dạy model **ước lượng độ bất định (uncertainty) của chính phần ngoại suy**, rồi dùng độ
bất định đó ở 2 chỗ: (a) trọng số hoá loss, (b) điều tiết thông tin vào decoder.

---

## 2. Lý thuyết chi tiết (Q4 core)

### 2.1. Thành phần A — Heteroscedastic extrapolation loss (thay L_extra)

Nền tảng: Kendall & Gal, *"What Uncertainties Do We Need in Bayesian Deep Learning for
Computer Vision?"*, NeurIPS 2017 — learned loss attenuation cho aleatoric uncertainty.

Thêm **một linear head** $H_u$ (d_model → 1) trên đầu ra QEM, dự đoán log-scale
$s_i = \log b_i$ cho từng token ngoại suy $i$. Vì loss gốc là smooth-L1 (họ Laplace),
negative log-likelihood Laplace cho ta:

$$
\mathcal{L}_{extra}^{UA} = \frac{1}{|\mathcal{Z}_{pad}|} \sum_{i} \left[ \text{smooth-}L_1\big(z_{pad,i},\, sg(z_{out,i})\big) \cdot e^{-s_i} + s_i \right]
$$

Cơ chế tự cân bằng (không cần hyperparameter mới):
- Vị trí **đoán được** (texture liên tục, bầu trời, tường): model hạ $s_i$ → trọng số
  $e^{-s_i}$ tăng → học kỹ.
- Vị trí **không thể đoán** (vật thể mới ngoài biên): residual lớn không giảm được →
  cách duy nhất hạ loss là tăng $s_i$ → tự động giảm trọng số, nhưng bị phạt $+s_i$
  chống thoái hoá ($s_i \to \infty$).
- Dự đoán $s_i$ thay vì $b_i$ trực tiếp để ổn định số học (chuẩn Kendall-Gal).

Đây là **regularizer có cơ sở xác suất** thay cho việc ép khớp mù — trả lời luôn được
câu phản biện "loss đã có cơ chế chống overfit": cơ chế cũ (soft-label/EMA) nằm ở nhánh
classification; nhánh extrapolation chưa hề có.

### 2.2. Thành phần B — Reliability gating vào decoder

Độ bất định đã có thì phải **dùng** nó, không chỉ để weight loss. Cách rẻ nhất, không
đụng vào attention internals:

$$
\tilde{z}_{pad,i} = z_{pad,i} \cdot \sigma\big(\alpha \cdot (-s_i) + \beta\big)
$$

với $\alpha, \beta$ là 2 scalar học được, $\sigma$ là sigmoid. Token ngoại suy càng bất
định thì biên độ càng bị nén → cross-attention của decoder tự nhiên chú ý ít hơn vào
vùng không đáng tin. Chi phí: ~10 dòng trong `conditional_detr.py`, 2 tham số.

(Biến thể mạnh hơn — attention bias $-\lambda s_i$ cộng vào logits của các key thuộc
Z_pad — để làm ablation phụ nếu dư budget; phải sửa `transformer.py`.)

### 2.3. Thành phần C — Ranking loss trên MOS của GAICD (đóng góp phụ)

GAICD có điểm MOS cho nhiều crop/ảnh nhưng UNIC chỉ dùng gián tiếp qua soft-label focal.
Metric chấm bài (Acc1/K) là metric **xếp hạng**, nên tối ưu trực tiếp thứ hạng:

$$
\mathcal{L}_{rank} = \sum_{(j,k):\, s^{MOS}_j > s^{MOS}_k + \delta} \max\big(0,\; m - (p_j - p_k)\big)
$$

trên các cặp anchor đã match, $\delta$ = ngưỡng cách biệt MOS (đề xuất 0.5), $m$ = margin
(đề xuất 0.1). Tiền lệ trực tiếp: GAIC (Zeng et al., TPAMI 2020) dùng ranking-aware loss
trên chính dataset này. Chi phí: ~30 dòng, không thêm model.

### 2.4. Loss tổng

$$
\mathcal{L} = \mathcal{L}_{comp} + \mathcal{L}_{extra}^{UA} + \lambda_r \mathcal{L}_{rank}, \quad \lambda_r = 0.1 \text{ (khởi điểm, ablate nếu dư budget)}
$$

### 2.5. Câu chuyện paper (narrative cho reviewer)

> "UNIC extrapolates features beyond image borders but treats hallucinated features as
> equally reliable as observed ones, causing failures the authors themselves acknowledge
> (unexpected out-of-border objects). We introduce uncertainty-aware feature
> extrapolation: the model learns *what it cannot know*, attenuates supervision on
> unpredictable regions, and gates unreliable extrapolated features before they influence
> composition decisions."

Một câu chuyện, hai cơ chế khoá vào nhau, giải đúng limitation tác giả tự nhận —
đủ khung cho hội nghị Scopus / tạp chí Q4. **[Điều kiện: phải scan related work xác nhận
chưa ai làm uncertainty cho feature extrapolation trong image composition — làm trước
khi viết, sau khi có số.]**

### 2.6. Tại sao đề xuất này hợp ràng buộc "$60, một phát ăn ngay"

| Tiêu chí | UA-FEM | So sánh: depth branch | So sánh: đổi backbone |
|---|---|---|---|
| Tham số thêm | ~1 linear head + 2 scalar (≈ d_model + 3) | encoder phụ 2–11M | đổi 25M |
| VRAM thêm | ≈ 0 | +1–2 GB | +0–3 GB |
| Model ngoài | Không | Depth Anything (precompute) | timm |
| Dataloader | Không đổi | Phải thêm kênh depth | Không đổi |
| Rủi ro code hỏng | Thấp nhất | Trung bình | Trung bình |
| Gắn với limitation tác giả nêu | Trực tiếp ("unexpected objects") | Trực tiếp ("no depth") | Không |

Rủi ro thấp nhất trên mọi trục = đúng cho ngân sách một-phát-ăn-ngay.

---

## 3. Sửa nền TRƯỚC (bắt buộc, phát hiện mới từ code)

`main.py:121`: `--resume` **mặc định** là `./output/train_init/detr-r50_1.pth` — code
vốn thiết kế để khởi tạo từ checkpoint DETR-R50 pretrain (COCO). Lần reproduce trước
thiếu file này → một trong hai nguyên nhân tụt 29 điểm.

Bước sửa nền (trong cùng run, không tốn run riêng):
1. **Init checkpoint**: tải DETR-R50 chính thức của Facebook
   (`https://dl.fbaipublicfiles.com/detr/detr-r50-e632da11.pth`) hoặc Conditional-DETR
   R50 từ repo Atten4Vis/ConditionalDETR; đặt làm init (load `strict=False` — code đã
   dùng `strict=False` sẵn ở main.py:227 nên key lệch sẽ tự bỏ qua; **cần chạy thử load
   trong pilot để xem bao nhiêu key khớp**).
2. **Batch hiệu dụng 8**: 2×L4 (24GB) batch=4/GPU → global batch 8 thật; hoặc 2×T4
   batch=2/GPU + gradient accumulation ×2 (sửa `engine.py`: gọi `optimizer.step()` +
   `ema.update()` mỗi 2 iteration).
3. **Best-epoch policy**: giữ checkpoint theo best val Acc1/5(ε=0.85) (log cũ: best là
   epoch 11, không phải epoch cuối) — chọn model báo cáo theo val, chuẩn practice.

---

## 4. Kế hoạch thực nghiệm one-shot (ngân sách hoá từng đô)

Đơn giá Modal (đã trải nghiệm thật): 2×T4 ≈ $1.18/h, run 50 epoch ≈ 10h ≈ **$12**.
2×L4 ≈ $1.60/h, L4 nhanh hơn T4 ~1.5–2× và VRAM 24GB → ước 6–7h ≈ **$10–11/run** và
được batch 8 thật → **khuyến nghị 2×L4** (xác nhận lại thời gian thực trong pilot).

### Giai đoạn P — Pilot (khử rủi ro trước khi đốt tiền) — ~$5
| Run | Cấu hình | Thời lượng | Chi phí ước |
|---|---|---|---|
| P1 | Baseline-fixed (init DETR-R50 + batch 8), 5 epoch | ~40–60 phút | ~$1.5 |
| P2 | + UA-FEM (loss A + gating B), 5 epoch | ~40–60 phút | ~$1.5 |
| P3 | + UA-FEM + L_rank, 5 epoch | ~40–60 phút | ~$1.5 |

Tiêu chí qua cổng (gate): (i) không crash/OOM, (ii) loss các nhánh đều giảm,
(iii) $s_i$ không phát nổ (theo dõi mean/max của $s$), (iv) val Acc epoch 5 của P2/P3
không *tệ hơn hẳn* P1. Fail ở đâu sửa ở đó — pilot chính là bảo hiểm "một phát ăn ngay".

### Giai đoạn F — Full runs — ~$33
| Run | Cấu hình | 50 epoch | Chi phí |
|---|---|---|---|
| F1 | Baseline-fixed | bắt buộc (số baseline để so) | ~$11 |
| F2 | UA-FEM (A+B) | đóng góp chính | ~$11 |
| F3 | UA-FEM + L_rank | full model | ~$11 |

Ablation table của paper = F1 vs F2 vs F3 (+ P-runs làm sanity). Eval FLMS (test chéo,
chỉ inference) ≈ $0.6/lần × 3 = ~$2.

**Tổng: ~$40–45 → nằm trong $60 của MỘT tài khoản, chưa cần đụng 2 tài khoản còn lại.**
$45 dự phòng còn lại dùng cho: 1 run sửa lỗi nếu pilot phát hiện vấn đề, hoặc ablation
phụ (attention-bias variant, λ_r sweep).

---

## 5. Swap account trên Modal — khả thi, đã verify trong code

**Kết luận: khả thi.** Bằng chứng từ `main.py` (đọc trực tiếp 07/07/2026):
- Checkpoint lưu **đủ 5 thành phần**: `model`, `ema`, `optimizer`, `lr_scheduler`,
  `epoch` (main.py:266-273) — lưu mỗi epoch (`checkpoint{epoch:04}.pth`).
- `--resume` khôi phục đủ cả 5, kể cả EMA (main.py:220-237) và tự đặt
  `start_epoch = epoch + 1` → train tiếp **liền mạch**, self-distillation (phụ thuộc
  EMA) không đứt gãy.

Quy trình swap (ví dụ hết credit ở epoch 24 trên account A):
```bash
# Máy local — cấu hình sẵn nhiều profile
modal profile activate acc-a
modal volume get unic-vol output/checkpoint0024.pth ./ckpt/   # tải về (~vài trăm MB)

modal profile activate acc-b
modal volume put unic-vol-b ./ckpt/checkpoint0024.pth /output/  # đẩy lên acc B
# (dataset GAICD cũng phải được upload sẵn vào volume của acc B — làm 1 lần từ đầu)
# Sửa modal_app.py của acc B: thêm --resume /vol/output/checkpoint0024.pth
modal run modal_app.py   # train tiếp từ epoch 25
```

Lưu ý vận hành:
- **Chuẩn bị volume của cả 3 account NGAY TỪ ĐẦU** (upload GAICD + code một lần) — lúc
  hết credit giữa chừng không phải cuống.
- Chỉ swap ở **ranh giới epoch** (checkpoint mỗi epoch có sẵn, không mất gì).
- Giữ **y nguyên config** (batch, LR, seed) giữa các account — khác config là kết quả
  hết so sánh được.
- Download/upload volume trên Modal không tính phí GPU; chỉ tốn thời gian (~phút).
- Rủi ro phi kỹ thuật (nói thẳng): dùng nhiều account để cộng dồn free credit có thể vi
  phạm ToS của Modal — nếu bị khoá account giữa run thì mất thời gian chứ không mất
  checkpoint (vì mình đã tải checkpoint về local mỗi lần swap; nên tải định kỳ).

---

## 6. Lộ trình Q1 (nói thật về giới hạn $90)

UA-FEM + ranking + ablation trên GAICD/FLMS = **tầm hội nghị Scopus / Q4**. Để lên Q1
(TIP/TCSVT) cần thêm chiều sâu khái niệm + độ rộng thực nghiệm:

1. **Uncertainty-guided ACTIVE multi-step adjustment** (đóng góp khái niệm cho Q1):
   UNIC có multi-step inference nhưng chọn bước đi thụ động. Khi đã có bản đồ $s_i$
   theo không gian, bước camera tiếp theo có thể chọn **chủ động**: di chuyển về phía
   vùng có (điểm thẩm mỹ kỳ vọng cao × độ bất định cao) — khung active perception /
   information gain. Multi-step từ "trick suy luận" thành "chính sách thăm dò có lý
   thuyết". Đây là nâng cấp *ý tưởng*, tái dùng 100% model đã train — chi phí chủ yếu
   là suy luận + viết, không phải GPU.
2. **Độ rộng bắt buộc cho Q1**: pretrain trên CPC (10.800 ảnh, ~4× thời gian GAICD
   ≈ $40–45/run trên L4), thêm benchmark (FCDB), ablation đầy đủ (λ_r, gating vs
   attention-bias, số ResBlock), phân tích định tính bản đồ uncertainty (hình rất "ăn
   tiền" với reviewer: heatmap $s_i$ chồng lên vùng ngoài biên).
3. **Ước tính thật**: gói Q1 cần thêm ~$100–150 GPU nữa so với gói Q4. Với $90 hiện tại:
   **làm Q4 trước, dùng kết quả Q4 xin thầy/trường hỗ trợ compute cho vòng Q1** —
   đó là con đường thực tế, không phải "một phát lên Q1".

---

## 7. Tóm tắt quyết định

| Hạng mục | Quyết định |
|---|---|
| Đóng góp chính (Q4) | UA-FEM: heteroscedastic L_extra (Kendall-Gal) + reliability gating vào decoder |
| Đóng góp phụ | L_rank trên MOS GAICD (tiền lệ GAIC TPAMI 2020) |
| Sửa nền | Init DETR-R50 (code vốn expect — main.py:121) + batch hiệu dụng 8 + best-epoch theo val |
| GPU khuyến nghị | 2×L4 (batch 8 thật, ~$10–11/run 50 epoch) |
| Ngân sách | Pilot $5 + Full $33 + eval $2 ≈ **$40–45**, trong hạn mức 1 account |
| Swap account | Khả thi — checkpoint đủ model/ema/optimizer/scheduler/epoch, resume liền mạch; swap ở ranh giới epoch |
| Q1 | Active multi-step (uncertainty-guided) + CPC pretrain — cần thêm ~$100–150, làm sau khi Q4 có số |

## Thuật ngữ (Glossary)

| English | Tiếng Việt | Giải thích ngắn |
|---|---|---|
| aleatoric uncertainty | độ bất định nội tại của dữ liệu | Phần không thể đoán dù model hoàn hảo (vd. vật thể mới ngoài biên ảnh) |
| heteroscedastic regression | hồi quy dị phương sai | Mỗi điểm dữ liệu có phương sai nhiễu riêng, model dự đoán cả giá trị lẫn phương sai |
| learned loss attenuation | suy giảm loss học được | Model tự hạ trọng số loss ở vùng không thể đoán, bị phạt log-scale để không lạm dụng |
| reliability gating | cổng điều tiết theo độ tin cậy | Nén biên độ feature ngoại suy kém tin cậy trước khi vào decoder |
| ranking loss | hàm mất mát xếp hạng | Phạt khi thứ tự điểm dự đoán trái với thứ tự MOS ground-truth |
| active perception | tri giác chủ động | Chọn hành động quan sát tiếp theo để thu thông tin giá trị nhất (nền cho multi-step Q1) |
| gradient accumulation | tích luỹ gradient | Cộng dồn gradient nhiều mini-batch trước khi update — mô phỏng batch lớn trên GPU nhỏ |
