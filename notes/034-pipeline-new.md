---
paper_id: "034"
title: "Pipeline AUFE-Q4 — UNIC cải tiến với aesthetic distillation + uncertainty (scope Q4, C-005)"
worker: "gobal-orchestrator (Q4 pipeline)"
date: "2026-07-15"
derived_from: "notes/034-pipeline.md (kiến trúc UNIC gốc — KHÔNG chỉnh sửa file đó)"
sources:
  - notes/034-pipeline.md (pipeline gốc)
  - notes/034-combined-design.md §3 (toàn bộ công thức mới)
  - notes/034-q4-plan.md (scope Q4, ma trận ablation, C-005)
  - papers/034 full-text (kiến trúc, L_comp, L_extra, EMA)
  - papers/008 full-text (cơ chế distill teacher thẩm mỹ — chỉ lấy Ý TƯỞNG, bản 2D là thiết kế riêng)
---

# Pipeline: AUFE-Q4 (UNIC + Aesthetic + Uncertainty)

Bản sao có chú giải của pipeline UNIC gốc, thêm các khối Q4. **Quy ước màu trạng thái:**

| Trạng thái | Ý nghĩa |
|---|---|
| *(giữ nguyên)* | Y hệt UNIC gốc, không đụng |
| **(MỚI)** | Thành phần Q4 thêm vào — trụ đóng góp |
| *(tuỳ chọn R5)* | Depth fuse — nhánh ablation, KHÔNG bắt buộc |

Lưu ý tên gọi: module ngoại suy trong paper gọi là **FEM**, trong code thật tên là
**QEM** (theo notes/034-remake.md: noise-MLP + 8 ResBlock + DeformableConv). Q4 **giữ
nguyên lõi module này** — chỉ gắn thêm head lên đầu ra của nó.

## 1. Kiến trúc tổng thể Q4 (Overall Architecture)

```mermaid
flowchart TD
    %% Define highly visible orange color for all arrows/lines
    linkStyle default stroke:#FF9900,stroke-width:2px,fill:none;

    subgraph MAIN ["Main Pipeline (AUFE-Q4)"]
        A["Initial View I_init"] --> B["CNN Backbone (giữ nguyên)"]
        B --> C["Feature Patches h_init"]
        DEP["Depth Anything V2 → E_d → Conv1x1\n(tuỳ chọn R5 — KHÔNG bắt buộc)"] -. "h_fused = h_init + Conv1x1(E_d(D))" .-> C
        C --> D["Transformer Encoder (giữ nguyên)"]
        D --> E["Z_vis (Visible Features)"]

        E --> F["FEM/QEM (giữ nguyên lõi)"]
        F --> G["z_i (token ngoài biên)"]

        G --> HA["H_aes (MỚI)\nz_i → a_i (32-dim, đặc trưng thẩm mỹ)"]
        G --> HU["H_unc (MỚI)\nz_i → s_i (độ bất định)"]
        G --> GT
        HU --> GT["Gating (MỚI)\nz̃_i = z_i · σ(α·(−s_i)+β)"]
        GT --> UI
        HA --> UI["Conv1x1 (MỚI)\nu_i = Conv1x1([z̃_i ; a_i])"]

        E --> H["Transformer Decoder\n+ Anchor Queries (giữ nguyên)"]
        UI --> H

        H --> I["H_box Head (giữ nguyên)"]
        H --> J["H_conf Head (giữ nguyên)"]
        I --> K["c_pred (Predicted Crop)"]
        J --> L["p_pred (Confidence)"]
    end

    subgraph TRAINING ["Training Supervision (chỉ lúc train)"]
        M["Full View Image I"] --> N["CNN + Encoder (EMA, frozen)\n(giữ nguyên)"]
        N --> O["Z_out (GT thị giác)"]
        M --> TA["Teacher thẩm mỹ frozen (MỚI)\nLAION/NIMA — precompute offline"]
        TA --> AO["A_out (GT thẩm mỹ)"]
        MOS["MOS per-crop của GAICD"] --> RK["L_rank (MỚI)"]

        P["L_comp (giữ nguyên)"]
        Q["L_ext^AU (MỚI — thay L_extra)\nmean[ e^(−s_i)·r_i + s_i ]"]
        O --> Q
        AO --> Q
        P & Q & RK --> R["L_Q4 = L_comp + L_ext^AU + λ_r·L_rank"]
    end

    %% Connections between Main and Training
    K -.-> P
    L -.-> P
    L -.-> RK
    G -.-> Q
    HA -.-> Q
    HU -.-> Q

    subgraph INFERENCE ["Multi-step Adjustment (Inference) — GIỮ NGUYÊN UNIC gốc"]
        direction LR
        S["Capture I_init"] --> T["Predict c_pred"]
        T --> U["Adjust Camera"]
        U --> S
        T -. "Max Confidence" .-> W["Final Composition"]
    end
```

## 2. Luồng xử lý — cái gì đổi ở từng bước

1. **Trích xuất đặc trưng** *(giữ nguyên)*: $I_{init}$ → CNN → $h_{init}$ → patches +
   positional embeddings. *(Tuỳ chọn R5)*: cộng residual đặc trưng depth vào $h_{init}$
   TRƯỚC encoder — xem mục 5.
2. **Transformer Encoder** *(giữ nguyên)* → $\mathcal{Z}_{vis}$.
3. **Ngoại suy — FEM/QEM** *(giữ nguyên lõi)* → token ngoài biên $z_i$. Điểm khác duy
   nhất: đầu ra $z_i$ giờ đi qua 3 nhánh mới thay vì vào thẳng decoder.
4. **Ba nhánh mới trên $z_i$ (MỚI — trụ Q4):**
   - $H_{aes}: z_i \to a_i \in \mathbb{R}^{32}$ — "vùng ngoài biên này *đẹp/hợp bố cục*
     ra sao" (1 lớp linear).
   - $H_{unc}: z_i \to s_i \in \mathbb{R}$ — "model *tin* dự đoán ở vị trí này tới đâu"
     (1 lớp linear).
   - **Gating**: $\tilde{z}_i = z_i \cdot \sigma(\alpha\cdot(-s_i)+\beta)$ — token càng
     bất định càng bị nén biên độ, decoder tự bớt tin vùng bịa. **[design — cần thực nghiệm]**
   - **Hợp nhất**: $u_i = \mathrm{Conv}_{1\times1}([\tilde{z}_i\,;\,a_i])$ — token vào
     decoder mang CẢ thị giác lẫn thẩm mỹ. **[design — cần thực nghiệm]**
5. **Decoder + 2 head** *(giữ nguyên)*: $\mathcal{Z}_{vis}$ + $u_i$ → $c_{pred}$, $p_{pred}$.

## 3. Huấn luyện — loss Q4

$$
\mathcal{L}^{Q4} = \mathcal{L}_{comp} + \mathcal{L}_{ext}^{AU} + \lambda_r\,\mathcal{L}_{rank}
$$

### 3.1. $\mathcal{L}_{comp}$ *(giữ nguyên UNIC)*
L1 + GIoU + Focal sau bipartite matching, soft label chuyển từ quality guidance sang
self-distillation EMA — y hệt paper gốc. **[cited — paper 034, Eqn 5]**

### 3.2. $\mathcal{L}_{ext}^{AU}$ **(MỚI — thay thế và TỔNG QUÁT HOÁ $\mathcal{L}_{extra}$)**

Residual kép tại mỗi vị trí ngoài biên $i$ (thị giác + thẩm mỹ):

$$
r_i = \mathrm{smooth}\text{-}\ell_1\big(z_i,\, \mathrm{sg}(z^{out}_i)\big) + \lambda_a\,\mathrm{smooth}\text{-}\ell_1\big(a_i,\, \mathrm{sg}(a^{out}_i)\big)
$$

bọc bằng độ bất định $s_i$ (Laplace NLL — **[cited: Kendall & Gal 2017]**; việc áp vào
feature extrapolation là **[design — cần thực nghiệm]**):

$$
\mathcal{L}_{ext}^{AU} = \frac{1}{N}\sum_{i=1}^{N}\big[e^{-s_i}\,r_i + s_i\big]
$$

- $z^{out}_i$: GT thị giác từ nhánh EMA trên ảnh full $I$ *(cơ chế có sẵn của UNIC)*.
- $a^{out}_i$: GT thẩm mỹ **(MỚI)** — teacher thẩm mỹ frozen chạy trên $I$, cắt phần
  ngoài biên. Precompute offline một lần, lưu `.npy`, không tốn GPU lúc train.
- **Sanity check (tính nhất quán ngược):** đặt $\lambda_a = 0$ và $s_i \equiv 0$ thì
  $\mathcal{L}_{ext}^{AU}$ rơi đúng về $\mathcal{L}_{extra}$ gốc của paper — đây là
  tổng quát hoá, không phải loss chắp vá. **[derived — kiểm tra bằng thay trực tiếp]**

### 3.3. $\mathcal{L}_{rank}$ **(MỚI — đóng góp phụ)**

$$
\mathcal{L}_{rank} = \sum_{(j,k):\, m_j > m_k + \delta} \max\big(0,\; \tau - (p_j - p_k)\big)
$$

$m$ = MOS per-crop của GAICD; ép $p_{pred}$ xếp hạng khung đúng thứ tự người chấm —
khớp trực tiếp metric Acc1/5. **[cited — tiền lệ GAIC, Zeng et al. TPAMI 2020]**

## 4. Cơ chế aesthetic distillation — giải thích một đoạn

Lúc train, UNIC vốn đã có ảnh full-view $I$ (nhìn được cả vùng "ngoài biên" của
$I_{init}$) để làm GT thị giác. Q4 tận dụng đúng cơ chế đó thêm một lần: cho $I$ qua một
**teacher thẩm mỹ đã huấn luyện sẵn, đông cứng** → được bản đồ đặc trưng thẩm mỹ $A$;
cắt phần ngoài biên thành $A_{out}$ làm **đáp án**. Head $H_{aes}$ của model đoán $a_i$
từ token ngoại suy, loss ép $a_i \approx A_{out}$. Sau khi train xong, teacher vứt đi —
model đã học được "nhìn mép ảnh, đoán *độ đẹp* vùng kế bên". Ý tưởng distill lấy từ paper
008 (VEN → 3D Gaussian, 32-dim); bản của ta là 2D trên token, **không cần pose/3D** —
điểm khác biệt phải ghi rõ khi viết related work.

## 5. Depth — KHÔNG bắt buộc (nhánh ablation R5)

- **Vai trò nếu bật:** bơm cấu trúc hình học vào token vùng nhìn thấy:
  $h^{fused} = h_{init} + \mathrm{Conv}_{1\times1}(E_d(D))$, $D$ = Depth Anything V2
  Small precompute offline. Zero-init $\mathrm{Conv}_{1\times1}$ để epoch 0 y hệt baseline. **[design]**
- **Vì sao không bắt buộc:** depth mù vùng ngoài biên → chỉ giúp gián tiếp; câu chuyện
  Q4 đứng vững bằng aesthetic + uncertainty. Kết quả âm ở R5 vẫn báo cáo được.
- **Chi phí nếu bật:** depth phải chạy cả lúc inference (nằm trên đường suy luận chính).

## 6. Train-only vs Inference

| Thành phần | Train | Inference |
|---|---|---|
| Teacher thẩm mỹ, $A_{out}$ | ✅ (precomputed) | ❌ vứt bỏ |
| Nhánh EMA, $\mathcal{Z}_{out}$ | ✅ | ❌ vứt bỏ *(như UNIC gốc)* |
| MOS / $\mathcal{L}_{rank}$ | ✅ | ❌ |
| $H_{aes}, H_{unc}$, gating, $u_i$ | ✅ | ✅ (nhẹ — 2 linear + 1 conv1x1) |
| Depth fuse | chỉ khi bật R5 | chỉ khi bật R5 |
| Multi-step adjustment | — | ✅ giữ nguyên UNIC gốc |

→ Inference gần như y hệt UNIC gốc về chi phí; mọi thứ nặng đều train-only.

## Thuật ngữ (Glossary)

| English | Tiếng Việt | Giải thích ngắn |
|---|---|---|
| aesthetic distillation | chưng cất thẩm mỹ | Ép đặc trưng ngoại suy khớp đặc trưng thẩm mỹ của teacher frozen trên ảnh full-view |
| heteroscedastic uncertainty | bất định dị phương sai | Mỗi vị trí ngoại suy dự đoán kèm độ bất định riêng $s_i$ |
| reliability gating | cổng tin cậy | Nén biên độ token theo $s_i$ trước khi vào decoder |
| stop gradient (sg) | chặn gradient | GT không nhận gradient — chỉ student học theo teacher |
| train-only branch | nhánh chỉ-lúc-train | Thành phần dùng để giám sát, vứt bỏ khi suy luận |
| ablation branch | nhánh ablation | Thành phần tuỳ chọn được bật/tắt để đo đóng góp riêng (depth = R5) |
