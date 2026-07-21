# 034 — AUFE-Q4: thuật toán & cơ chế vận hành (nên hiểu như thế nào)

- Paper id: 034 — UNIC "Beyond Image Borders" · Đề xuất: AUFE-Q4 (claims-ledger **C-005**, tier T1, band Scopus/Q4)
- Worker: gobal-orchestrator (code phase) · Ngày: 2026-07-17
- File song song (trích block code chi tiết): `notes/034-q4-code-report.md`
- Code: `UNIC_Q4/` (9 file) + `modal_apps/034-q4/modal_app.py` — không sửa một dòng nào trong `UNIC/`.

---

## 1. Bài toán một câu

UNIC crop ảnh **vượt ra ngoài biên**: nó phải "tưởng tượng" đặc trưng của vùng ảnh chưa tồn tại (feature extrapolation), rồi chọn khung crop trên bản đồ đặc trưng đã nới rộng đó. AUFE-Q4 hỏi tiếp một câu mà UNIC bỏ ngỏ: **model có biết nó đang tưởng tượng tệ đến mức nào không, và phần tưởng tượng đó có "đẹp" không?**

## 2. UNIC gốc vận hành ra sao (nền tảng cần hiểu trước)

Hai nhánh chạy song song trong lúc train:

1. **Nhánh student (part=True):** ảnh crop sẵn → ResNet-50 → Transformer encoder → bản đồ token. Bản đồ được **đệm thêm vành 20%** bốn phía bằng `mask_token` (ô trống), rồi một neck Transformer (FEM/QEM) **điền** đặc trưng dự đoán $z_i$ vào các ô trống đó. Decoder với 90 anchor query đọc bản đồ đã nới rộng và xuất (điểm, hộp crop).
2. **Nhánh EMA (part=False):** ảnh **nguyên gốc** (chưa crop) đi qua bản sao EMA của model → bản đồ token "thật" $z^{out}_i$ của chính vùng biên đó. Đây là **GT ảo** — không cần nhãn người.

Loss ngoại suy gốc: $\mathcal{L}_{extra} = \frac{1}{N}\sum_i \mathrm{smooth}\text{-}\ell_1(z_i, \mathrm{sg}(z^{out}_i))$ — ép phần "tưởng tượng" giống phần "nhìn thấy thật". sg = stop-gradient: chỉ student học, EMA không bị kéo.

**Điểm yếu (động cơ của AUFE):** mọi vị trí biên được đối xử NHƯ NHAU. Vùng trời đơn điệu dễ ngoại suy và một mảng vật thể phức tạp bị cắt cụt khó ngoại suy đều đóng góp như nhau vào loss, và decoder tin chúng như nhau khi chấm điểm crop.

## 3. AUFE — ba ý tưởng, một điểm chèn

Toàn bộ can thiệp nằm ở **một điểm duy nhất**: ngay sau khi FEM sinh $z_i$, trước khi decoder đọc.

### 3.1 Nhánh thẩm mỹ $a_i$ — "vùng tưởng tượng này có đẹp không?"

$$
a_i = H_{aes}(z_i) \in \mathbb{R}^{32}
$$

Một lớp linear chiếu token 256-d xuống 32-d "không gian thẩm mỹ". Nó học bằng cách bắt chước một **teacher**: bản đồ đặc trưng thẩm mỹ per-patch trích từ LAION aesthetic predictor (CLIP ViT-L/14 + head MLP, lấy activation 64-d trung gian, nén PCA đông cứng → 32-d, lưới 16×16 mỗi ảnh) **[design — cần thực nghiệm]**, đúng tinh thần paper 008 dùng lớp trung gian VEN nén 32-d. Teacher chạy **offline một lần** (precompute), train chỉ đọc file `.npy` — chi phí train tăng không đáng kể.

Trực giác: crop tốt của GAICD tương quan với chất lượng thẩm mỹ; nếu đặc trưng ngoại suy còn dự đoán được cả "độ đẹp" của vùng ngoài biên thì nó mang thông tin hữu ích hơn cho việc chấm điểm crop vượt biên.

### 3.2 Nhánh bất định $s_i$ — "tôi đang tưởng tượng tệ đến đâu?"

$$
s_i = H_{unc}(z_i) \in \mathbb{R}, \qquad
\mathcal{L}_{ext}^{AU} = \frac{1}{N}\sum_i \big[e^{-s_i}\, r_i + s_i\big]
$$

với residual kép $r_i = \mathrm{smooth}\text{-}\ell_1(z_i, \mathrm{sg}(z^{out}_i)) + \lambda_a\,\mathrm{smooth}\text{-}\ell_1(a_i, \mathrm{sg}(a^{out}_i))$.

Dạng loss là **heteroscedastic uncertainty NLL** của Kendall & Gal (NeurIPS 2017) **[cited]**; việc áp nó lên residual ngoại suy đặc trưng là đóng góp ứng dụng **[design]**. Cơ chế tự cân bằng nằm ngay trong công thức:

- Vị trí *khó* (r lớn): model được "xả" bằng cách tăng $s_i$ → trọng số $e^{-s_i}$ nhỏ → không bị phạt nặng vì thứ vốn không thể đoán. Nhưng $+s_i$ đứng ngoài chặn việc khai $s$ lớn bừa bãi.
- Vị trí *dễ* (r nhỏ): tối ưu đẩy $s_i$ âm → trọng số >1 → ép chính xác hơn nữa.
- Cực trị theo $s_i$: $\partial/\partial s_i = -e^{-s_i}r_i + 1 = 0 \Rightarrow s_i^\* = \log r_i$ — tức $s_i$ hội tụ về **log của residual thật**, nghĩa là nó THÀNH một bộ đo lỗi ngoại suy được học không cần nhãn **[derived]**.

### 3.3 Gating — bất định điều tiết những gì decoder được thấy

$$
\tilde{z}_i = z_i \cdot \sigma(\alpha(-s_i) + \beta), \qquad
u_i = \mathrm{fuse}([\tilde{z}_i \,\|\, a_i])
$$

Token càng bất định → gate càng nhỏ → decoder tự động **giảm tin** vào vùng tưởng tượng kém, thay vì tin mù như UNIC gốc. `fuse` ghép kênh thẩm mỹ vào lại token để tín hiệu "đẹp/xấu" đi thẳng đến bộ chấm crop. $\alpha,\beta$ là 2 scalar học được **[design]**.

**Chi tiết then chốt (dễ hiểu nhầm):** loss so sánh **$z_i$ thô**, không phải $u_i$. Nếu so $u_i$, fuse có thể "gian lận" hạ biên độ để giảm loss giả tạo. Trong code, `outputs['memory']` giữ nguyên map $z$ thô cho loss, `memory_fused` là map $u$ cho decoder — hai dòng chảy tách bạch.

### 3.4 L_rank — dạy thứ tự, không chỉ giá trị

$$
\mathcal{L}_{rank} = \sum_{(j,k):\, m_j > m_k + \delta} \max\big(0,\ \tau - (p_j - p_k)\big), \quad \delta=0.5,\ \tau=0.1
$$

GAICD chấm mỗi crop một điểm MOS trung bình nhiều người; **thứ hạng** giữa các crop mới là thứ metric Acc1/5 đo. Loss hinge theo cặp **[cited: GAIC TPAMI 2020]** phạt khi crop được người chấm cao hơn rõ rệt ($\delta$) mà model chấm thấp hơn (thiếu margin $\tau$). $p_j$ = sigmoid logit của query khớp GIoU tốt nhất với crop $j$ — cùng logic gán GT→anchor mà UNIC dùng nội bộ. Chỉ áp ở lớp decoder cuối.

## 4. Tổng loss và vì sao "an toàn bằng cấu trúc"

$$
\mathcal{L}^{Q4} = \mathcal{L}_{comp} + \mathcal{L}_{ext}^{AU} + \lambda_r \mathcal{L}_{rank}
$$

Sanity check trung tâm của kế hoạch **[derived]**: đặt $\lambda_a=0,\ s\equiv0$ thì $e^0 r + 0 = r$ → $\mathcal{L}_{ext}^{AU}$ **trùng từng bit** với $\mathcal{L}_{extra}$ gốc. Code biến tính chất giấy này thành sự thật cấu trúc:

- **Identity init:** $H_{unc}$ khởi tạo bằng 0 (nên $s=0$ *chính xác* tại bước 0), fuse khởi tạo $[I\,|\,0]$ (nên $u \approx z$), gate $\approx \sigma(4) = 0.982$. Bước 0 của mọi run ≈ UNIC baseline; khác biệt về sau chỉ có thể do học.
- **Test T2 tự động:** chạy cùng input ngẫu nhiên qua criterion upstream và criterion Q4 (chế độ tắt) — sai khác < 1e-6.
- **Ablation là công tắc, không phải nhánh code:** R0 (tắt hết) → R4 (bật hết) chỉ khác nhau cờ CLI; R0 đi qua đúng đường code baseline.

Ba lá chắn rủi ro từ kế hoạch (đều nằm trong code): clamp $s \in [-5,5]$ chống nổ; ramp $s$-weight tuyến tính 5 epoch đầu (loss khởi đầu thuần residual); LR nhóm AUFE = 0.1× LR chính.

## 5. Cơ chế bảo lưu train trên Modal (hết credit thì sao?)

Nguyên tắc: **trạng thái bền vững luôn dừng ở một epoch trọn vẹn, và toàn bộ trạng thái nằm trong MỘT file tự chứa.**

```
mỗi epoch = 1 subprocess:  python -m UNIC_Q4.train_q4 --epochs <n> [--resume ckpt]
        │ xong epoch
        ▼
checkpoint.tmp → rename nguyên tử → checkpoint.pth  (+ sha256 sidecar)
        │
        ▼
vol.commit()   ← điểm "đóng băng" trên Modal Volume
```

- Checkpoint chứa: model + EMA + optimizer + lr_scheduler + epoch + **RNG states** (torch/cuda/numpy/random). Có RNG nên run resume tái lập đúng thứ tự shuffle/augmentation như run liền mạch — "không gây sai lệch cấu trúc dữ liệu" theo nghĩa mạnh nhất.
- Credit chết giữa epoch N: Volume vẫn giữ epoch N−1 (đã commit); ghi dở chỉ mất file `.tmp` nhờ atomic rename.
- **Đổi account:** `volume get` tải checkpoint về → so SHA-256 với sidecar (phát hiện hỏng khi truyền) → `modal token new` → `volume create/put` → `modal run ...::train` — hàm train thấy `checkpoint.pth` là tự resume, không cần cờ đặc biệt. Teacher maps deterministic (PCA đông cứng trong `aes_pca.npz`) nên sinh lại ở account mới vẫn y hệt.

## 6. Vòng đời một run từ A đến Z

```
[một lần]  modal run ...::download_pretrained      # DETR-R50 (fix lỗi init âm thầm)
[một lần]  modal volume put unic-q4 ./GAIC2 /GAIC2 # dataset
[một lần]  modal run ...::precompute               # teacher maps 16×16×32 / ảnh
[rẻ]       modal run ...::smoke                    # ~15 phút: pipeline sống, loss hữu hạn
[chính]    modal run ...::train --run-name R0 --preset R0   # baseline-fixed
           ... R1 R2 R3 R4 (ma trận ablation của kế hoạch)
[cuối]     modal run ...::evaluate --run-name R4   # Acc1/5, Acc1/10 @ IoU .90/.85 (metric gốc)
```

Dữ liệu để viết bài Q4 = bảng R0→R4 (mỗi công tắc đóng góp bao nhiêu) + so R0 với 59% của paper (baseline-fixed có tái lập được không). **Chưa có số nào trong hai file báo cáo này — mọi ô kết quả là [TODO: chờ run] cho đến khi user chạy Modal.**

## 7. Điều đã kiểm chứng vs điều còn mở (trung thực)

| Đã kiểm chứng (CPU, 0 đồng) | Còn mở (cần GPU + tiền, chờ user) |
|---|---|
| Bước 0 ≡ baseline (T1) | Baseline-fixed có đạt ~59% không |
| Tắt AUFE ⇒ loss trùng gốc < 1e-6 (T2) | AUFE có cải thiện Acc1/5 thật không |
| Forward+backward end-to-end, gradient về heads (T3) | Teacher per-patch (off-distribution) có tín hiệu tốt không |
| Resume đúng từng bit kể cả RNG (T4) | Hành vi hội tụ 40 epoch, tương tác 3 loss |
| L_rank phạt đúng chiều (T5) | Chi phí thật/epoch trên A10G |

Rủi ro trung thực nhất: nhánh thẩm mỹ dùng head LAION theo kiểu per-patch mà nó không được train — nếu tín hiệu yếu, ablation R1 sẽ lộ ra ngay (đó chính là lý do ma trận R0–R4 tồn tại).

## Thuật ngữ (Glossary)

| English | Tiếng Việt | Giải thích ngắn |
|---|---|---|
| feature extrapolation | ngoại suy đặc trưng | Dự đoán đặc trưng của vùng ảnh ngoài biên chưa quan sát |
| heteroscedastic uncertainty | bất định dị phương sai | Mỗi vị trí có phương sai (độ tin) riêng, được học cùng lúc với dự đoán |
| stop-gradient (sg) | chặn gradient | Nhánh GT ảo không nhận gradient — chỉ student học |
| gating | cổng điều tiết | Nhân token với hệ số σ(·) ∈ (0,1) để giảm ảnh hưởng token kém tin |
| pairwise ranking loss | loss xếp hạng theo cặp | Phạt khi thứ tự dự đoán ngược thứ tự MOS, với margin |
| MOS | điểm ý kiến trung bình | Mean Opinion Score — điểm người chấm trung bình mỗi crop trong GAICD |
| ablation matrix | ma trận cắt bỏ | Dãy run R0→R4 bật dần từng thành phần để đo đóng góp riêng |
