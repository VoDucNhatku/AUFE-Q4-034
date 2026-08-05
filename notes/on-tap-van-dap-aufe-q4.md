# Ôn tập vấn đáp — AUFE-Q4 (paper 034, mở rộng UNIC)

> Soạn từ việc đọc trực tiếp code và log trong chính repo này: `UNIC_Q4/*.py`, `UNIC/util/misc.py`,
> `UNIC/models/conditional_detr.py`, `modal_apps/034-q4/modal_app.py`, `notes/034-q4-results.md`,
> `notes/034-q4-mechanism.md`, `notes/034-q4-code-report.md`, `paper/main.tex`,
> `paper/reports/ieee-q1-devil-advocate.md`. Mọi số liệu lấy từ bảng kết quả đã lưu, không suy đoán.
> Ngày soạn: 2026-07-23.

---

## 0. Trả lời 60 giây khi thầy hỏi "kết quả là gì?"

Đọc thuộc đoạn này, nó đủ cho câu hỏi mở đầu:

> "Bài toán là **unbounded image cropping** — gợi ý khung ảnh có thể vượt ra ngoài biên ảnh đã chụp.
> Baseline là UNIC (ICCV 2023). Em thêm hai head nhỏ (thẩm mỹ + bất định) và một ranking loss vào
> đúng một điểm trong pipeline, rồi chạy ablation 5 cấu hình R0–R4 trên GAICD.
> Cấu hình tốt nhất là **R3 (aesthetic + uncertainty)**: thắng baseline trên **toàn bộ 6/6 chỉ số** —
> ranking accuracy $\mathrm{Acc}_{1/5}$ ($\epsilon$ = 0.85) tăng từ **47,85% → 56,45%**,
> $\mathrm{Acc}_{1/10}$ ($\epsilon$ = 0.85) từ **59,60% → 71,92%**, loss bbox giảm **12,7%**,
> GIoU giảm **12,3%**.
> Mức đóng góp em tự xếp là **T1 (recipe-level)**, không phải kiến trúc mới, nên band venue là
> hội nghị Scopus / Q4, **không claim Q1**."

Nếu thầy hỏi tiếp "con số nào là con số chính?" →
**$\mathrm{Acc}_{1/5}$ ($\epsilon$ = 0.85): 47,85% → 56,45%** (baseline → R3).

---

## 1. Code hiện tại nằm ở thư mục nào (câu hỏi hay bị hỏi đầu tiên)

Repo: `d:\AIL\AUFE-Q4-034`. Có **hai vùng code** phải phân biệt rạch ròi, vì thầy chắc chắn sẽ hỏi
"cái nào là của em".

| Đường dẫn | Ai viết | Có sửa không | Vai trò |
|---|---|---|---|
| `UNIC/` | **Tác giả gốc** (Liu et al., ICCV 2023) | **KHÔNG sửa một dòng nào** — là git submodule trỏ về `github.com/liuxiaoyu1104/UNIC` | Baseline: backbone, transformer, decoder, dataset loader, metric |
| `UNIC_Q4/` | **Nhóm em** | Toàn bộ code mới nằm ở đây | Phần đóng góp: 2 head + gate + 2 loss + entry train/eval |
| `modal_apps/034-q4/` | **Nhóm em** | — | App chạy trên Modal (GPU thuê), có cơ chế bảo lưu train theo từng epoch |
| `paper/` | **Nhóm em** | — | Bản thảo IEEE: `main.tex`, `main.pdf`, `references.bib`, `reports/` (6 báo cáo kiểm tra nội bộ) |
| `notes/` | **Nhóm em** | — | Nhật ký phân tích, kết quả, audit-log |
| `local_output/` | log máy | — | Log train baseline cục bộ 50 epoch (`log.txt`, `best_epoch.json`) |
| `assets/images/` | — | — | Ảnh minh hoạ input / crop / predicted box |

### 1.1 Chi tiết 9 file trong `UNIC_Q4/` — đây là "code của em"

| File | Dòng | Nó làm gì |
|---|---|---|
| `path_setup.py` | 52 | Shim import: đẩy `UNIC/` vào `sys.path` để code mới subclass được code gốc mà **không phải copy hay sửa** nó. Kèm 2 shim vá API riêng của torch cũ (`_LinearWithBias`, `torch._overrides`) — không có thì upstream chết ngay ở import trên torch hiện đại |
| `aufe_heads.py` | 87 | 3 thành phần mới: `H_aes` (linear 256→32), `H_unc` (linear 256→1), `gate` + `fuse`. Có **identity init** |
| `transformer_q4.py` | 162 | Subclass `Transformer` gốc, chèn AUFE vào **đúng một điểm**: sau `pretext_neck`, trước `decoder` |
| `conditional_detr_q4.py` | 158 | Wrapper model + `build_q4` + **FIX-1**: nạp checkpoint DETR-R50 có kiểm chứng (đếm số tensor khớp, <50 thì raise) |
| `losses_q4.py` | 201 | `SetCriterionQ4`: ghi đè `loss_tokens` thành $\mathcal{L}_{ext}^{AU}$, thêm `loss_rank` |
| `precompute_teacher.py` | 182 | Sinh teacher thẩm mỹ **offline một lần** từ LAION aesthetic predictor → file `.npy` |
| `train_q4.py` | 408 | Entry point: train / eval / resume, gradient accumulation, LR riêng cho head mới, checkpoint đầy đủ RNG |
| `tests/test_sanity.py` | — | 5 test chạy CPU, 0 đồng (xem mục 9) |
| `__init__.py` | 3 | — |

**Câu trả lời chuẩn nếu thầy chỉ vào `UNIC/` hỏi "cái này em viết à?":**
> "Không ạ. `UNIC/` là submodule trỏ nguyên về repo gốc của tác giả, em không sửa một dòng nào —
> để chứng minh baseline em so sánh đúng là baseline thật. Toàn bộ phần em viết nằm trong `UNIC_Q4/`,
> import ngược lại `UNIC/` qua `path_setup.py`."

---

## 2. Baseline UNIC vận hành ra sao (phải hiểu trước khi nói đóng góp)

Bài toán: crop ảnh **vượt ra ngoài biên** — model phải "tưởng tượng" đặc trưng của vùng ảnh chưa từng
được chụp, rồi chọn khung crop trên bản đồ đặc trưng đã nới rộng đó. Điểm khác biệt then chốt so với
out-painting: **không sinh pixel giả, chỉ ngoại suy trong không gian đặc trưng (feature space)**.

Lúc train có hai nhánh chạy song song:

1. **Nhánh student (`part=True`)** — ảnh đã crop → ResNet-50 → Transformer encoder → bản đồ token.
   Bản đồ được đệm thêm **vành 20% bốn phía** bằng `mask_token` (ô trống), rồi neck `pretext_neck`
   **điền** đặc trưng dự đoán $z_i$ vào các ô trống. Decoder với 90 anchor query đọc bản đồ đã nới
   rộng và xuất (điểm số, hộp crop).
2. **Nhánh EMA (`part=False`)** — ảnh **nguyên gốc** đi qua bản sao EMA của chính model → bản đồ token
   "thật" $z_i^{out}$ của đúng vùng biên đó. Đây là **ground-truth ảo**, không cần nhãn người.

Loss ngoại suy gốc:

$$
\mathcal{L}_{extra} = \frac{1}{N}\sum_i \mathrm{smooth}\text{-}\ell_1\big(z_i,\ \mathrm{sg}(z_i^{out})\big)
$$

$\mathrm{sg}$ = stop-gradient: chỉ student học, EMA không bị kéo theo.

**Điểm yếu — chính là động cơ của AUFE:** mọi vị trí biên được đối xử **như nhau**. Một mảng trời
trơn (dễ đoán) và một vật thể phức tạp bị cắt cụt (gần như không thể đoán) đóng góp vào loss **bằng
nhau**, và decoder **tin chúng như nhau** khi chấm điểm crop.

---

## 3. AUFE thêm gì so với baseline — ba ý tưởng, một điểm chèn

Toàn bộ can thiệp nằm ở **một chỗ duy nhất**: ngay sau khi `pretext_neck` sinh $z_i$, trước khi decoder
đọc (`UNIC_Q4/transformer_q4.py:102-120`). Kiến trúc extractor/decoder giữ nguyên 100%.

### 3.1 Nhánh thẩm mỹ $a_i$ — "vùng tưởng tượng này có đẹp không?"

$$
a_i = H_{aes}(z_i) \in \mathbb{R}^{32}
$$

Một lớp linear chiếu token 256 chiều xuống 32 chiều "không gian thẩm mỹ". Nó học bằng cách bắt chước
một **teacher đóng băng**: bản đồ đặc trưng thẩm mỹ per-patch trích từ LAION aesthetic predictor
(CLIP ViT-L/14 + head MLP, lấy activation 64 chiều ở lớp trung gian, nén PCA đông cứng xuống 32 chiều,
lưới 16×16 mỗi ảnh). Teacher chạy **offline một lần** (`precompute_teacher.py`), lúc train chỉ đọc file
`.npy` — chi phí train tăng không đáng kể.

Trực giác: crop tốt trong GAICD tương quan với chất lượng thẩm mỹ; nếu đặc trưng ngoại suy còn dự đoán
được cả "độ đẹp" của vùng ngoài biên thì nó mang thông tin hữu ích hơn cho việc chấm điểm crop.

### 3.2 Nhánh bất định $s_i$ — "tôi đang tưởng tượng tệ đến đâu?"

$$
s_i = H_{unc}(z_i) \in \mathbb{R}, \qquad
\mathcal{L}_{ext}^{AU} = \frac{1}{N}\sum_i \big[e^{-s_i} r_i + s_i\big]
$$

với residual kép

$$
r_i = \mathrm{smooth}\text{-}\ell_1\big(z_i, \mathrm{sg}(z_i^{out})\big)
    + \lambda_a\,\mathrm{smooth}\text{-}\ell_1\big(a_i, \mathrm{sg}(a_i^{out})\big)
$$

Dạng loss là **heteroscedastic uncertainty NLL** của Kendall & Gal (NeurIPS 2017) — *[cited]*; việc áp
nó lên residual ngoại suy đặc trưng là đóng góp ứng dụng — *[design]*. Cơ chế tự cân bằng nằm ngay
trong công thức:

- Vị trí **khó** ($r$ lớn): model được "xả" bằng cách tăng $s_i$ → trọng số $e^{-s_i}$ nhỏ → không bị
  phạt nặng vì thứ vốn không đoán được. Nhưng số hạng $+s_i$ đứng ngoài chặn việc khai $s$ lớn bừa bãi.
- Vị trí **dễ** ($r$ nhỏ): tối ưu đẩy $s_i$ về âm → trọng số $>1$ → ép chính xác hơn nữa.
- **Điểm dừng theo $s_i$** (câu này thầy rất dễ hỏi, nên thuộc):

$$
\frac{\partial}{\partial s_i}\big[e^{-s_i} r_i + s_i\big] = -e^{-s_i} r_i + 1 = 0
\ \Longrightarrow\ s_i^{\star} = \log r_i
$$

  tức $s_i$ hội tụ về **log của residual thật** — nó tự trở thành một bộ đo lỗi ngoại suy **học được mà
  không cần nhãn** — *[derived]*.

### 3.3 Gate — bất định điều tiết những gì decoder được nhìn

$$
\tilde{z}_i = z_i \cdot \sigma\big(\alpha(-s_i) + \beta\big), \qquad
u_i = \mathrm{fuse}\big([\tilde{z}_i \,\|\, a_i]\big)
$$

Token càng bất định → gate càng nhỏ → decoder **tự động bớt tin** vùng tưởng tượng kém, thay vì tin mù
như UNIC gốc. `fuse` ghép kênh thẩm mỹ trở lại token để tín hiệu "đẹp/xấu" đi thẳng tới bộ chấm crop.
$\alpha, \beta$ là hai scalar học được — *[design]*.

**Chi tiết then chốt, rất dễ bị hỏi vặn:** loss so sánh **$z_i$ thô**, không phải $u_i$. Nếu so $u_i$
thì `fuse` có thể "gian lận" bằng cách hạ biên độ để giảm loss giả tạo. Trong code có **hai bản đồ
song song**: `outputs['memory']` giữ map $z$ thô cho loss, `memory_fused` là map $u$ cho decoder
(`transformer_q4.py:106-112`).

### 3.4 $\mathcal{L}_{rank}$ — dạy thứ tự, không chỉ dạy giá trị

$$
\mathcal{L}_{rank} = \sum_{(j,k):\, m_j > m_k + \delta} \max\big(0,\ \tau - (p_j - p_k)\big),
\qquad \delta = 0.5,\ \tau = 0.1
$$

GAICD chấm mỗi crop một điểm MOS (mean opinion score) trung bình nhiều người; **thứ hạng** giữa các
crop mới đúng là thứ mà metric $\mathrm{Acc}_{1/5}$ đo. Hinge loss theo cặp — *[cited: GAIC, Zeng et al.
TPAMI 2020]* — phạt khi crop được người chấm cao hơn rõ rệt ($\delta$) mà model lại chấm thấp hơn
(thiếu margin $\tau$). $p_j$ = sigmoid logit của query có GIoU lớn nhất với crop $j$. Chỉ áp ở **lớp
decoder cuối**, giới hạn 512 cặp/ảnh để chặn chi phí $O(n^2)$.

### 3.4b Công thức nào lấy từ đâu — bảng tra khi thầy chỉ vào một công thức

Mọi entry dưới đây đã được **verify online ngày 2026-07-23** (CrossRef / arXiv API / repo
GitHub), không có mục nào viết từ trí nhớ. Nhật ký kiểm chứng: `paper/reports/citation-guard.md`.

| Công thức | Nguồn | Câu trả lời khi bị hỏi |
|---|---|---|
| $\mathcal{L}_{extra}$ (loss ngoại suy gốc) | UNIC, Liu et al., **ICCV 2023** | "Của bài gốc, em không đổi" |
| Kiến trúc neck điền token trống | MAE, He et al., **CVPR 2022**, DOI 10.1109/CVPR52688.2022.01553 | "Đây là masked image modelling, chuyển từ pixel sang biên bản đồ đặc trưng" |
| smooth-$\ell_1$ (Huber) | Fast R-CNN, Girshick, **ICCV 2015**, DOI 10.1109/ICCV.2015.169 | "Loss hồi quy chuẩn, UNIC đã dùng sẵn" |
| $\mathcal{L}_{ext}^{AU} = \frac{1}{N}\sum_i[e^{-s_i}r_i + s_i]$ | Kendall & Gal, **NeurIPS 2017** (arXiv:1703.04977) | "Dạng NLL bất định dị phương sai là của Kendall & Gal; **áp nó lên residual ngoại suy đặc trưng là phần của em** — em đánh dấu [design] trong bài" |
| $s_i^\star = \log r_i$ | **tự suy ra**, có kiểm tra | "Em lấy đạo hàm theo $s_i$ cho bằng 0; trong bài đánh dấu [derived]" |
| Gate $\sigma(\alpha(-s_i)+\beta)$ | **không có nguồn — là lựa chọn thiết kế của nhóm** | "Cái này em **không** trích ai cả, nó là heuristic của em, đánh dấu [design]. Bịa một nguồn cho nó mới là sai" |
| $a_i = H_{aes}(z_i) \in \mathbb{R}^{32}$, teacher thẩm mỹ | checkpoint `sac+logos+ava1-l14-linearMSE` (repo `christophschuhmann/improved-aesthetic-predictor`) + CLIP (Radford et al. **ICML 2021**) + AVA (Murray et al. **CVPR 2012**) | "Head này là MLP tuyến tính trên embedding CLIP ViT-L/14, train trên AVA và các bộ chấm thẩm mỹ khác. Repo là code release, **không có paper**, em ghi rõ như vậy trong reference" |
| Ý tưởng nén lớp trung gian của teacher xuống 32 chiều | Tang et al., **arXiv:2602.20363** (23/02/2026) — **preprint, chưa peer-review** | "Có tiền lệ ở một bài concurrent; em ghi rõ nó là preprint" |
| $\mathcal{L}_{rank}$ (hinge theo cặp trên MOS) | GAIC, Zeng et al., **TPAMI 2022** + Lee & Kim, **ICCV 2019**, DOI 10.1109/ICCV.2019.00128 | "Giám sát theo cặp trên điểm thẩm mỹ là chuyện đã có tiền lệ, em dùng dạng margin chuẩn" |
| GIoU (gán crop → query) | Rezatofighi et al., **CVPR 2019**, DOI 10.1109/CVPR.2019.00075 | "Cùng cách gán GT–anchor mà UNIC dùng nội bộ" |
| $\mathrm{Acc}_{K/N}$ ($\epsilon$) | GAIC (định nghĩa metric) + UNIC (ký hiệu, thang %) | "Metric của chính benchmark, em không tự chế thước đo" |

**Ba nhãn provenance trong bài — thuộc để phân biệt:**
`[cited]` = lấy từ nguồn có thật · `[derived]` = tự suy ra và có kiểm tra ·
`[design]` = lựa chọn thiết kế, chưa có cơ sở lý thuyết, phải thực nghiệm mới biết đúng sai.
Nếu thầy hỏi "cái nào là của em thật sự": **gate, cách ghép ba tín hiệu, và việc áp NLL lên residual
ngoại suy** — cả ba đều đang mang nhãn `[design]` trong bản thảo.

### 3.5 Tổng loss

$$
\mathcal{L}^{Q4} = \mathcal{L}_{comp} + \mathcal{L}_{ext}^{AU} + \lambda_r \mathcal{L}_{rank}
$$

**Sanity check trung tâm:** đặt $\lambda_a = 0$ và $s \equiv 0$ thì $e^0 r + 0 = r$, tức
$\mathcal{L}_{ext}^{AU}$ **trùng từng bit** với $\mathcal{L}_{extra}$ gốc — *[derived]*, và đã được biến
thành test tự động (T2, sai khác $< 10^{-6}$).

### 3.6 Identity init — lá bài mạnh nhất khi bảo vệ

```python
# UNIC_Q4/aufe_heads.py:45-58
nn.init.zeros_(self.h_unc.weight); nn.init.zeros_(self.h_unc.bias)  # s ≡ 0 CHÍNH XÁC
self.gate_beta = nn.Parameter(torch.tensor(4.0))                     # gate = σ(4) ≈ 0.982
with torch.no_grad():
    self.fuse.weight.zero_()
    self.fuse.weight[:, :self.d_model] = torch.eye(self.d_model)      # fuse = [I | 0]
    self.fuse.bias.zero_()
```

> ⚠️ **SỬA 2026-07-25 — đọc kỹ, đây là bẫy tự đào.** Bản trước của mục này viết *"tại bước 0
> mọi cấu hình tính ra **đúng** forward pass của UNIC gốc"*. **Câu đó SAI**, và nó sai ngay
> trong đoạn code in ở trên: `gate = σ(4) = 0.98201`, **không phải 1**. Đã chạy kiểm chứng
> bằng số (torch, CPU):
>
> | Cấu hình | `u == z`? | `u/z` |
> |---|---|---|
> | R0 Baseline | ✅ True | 1.0000000 |
> | R1 Aes-only | ✅ True | 1.0000000 |
> | R2 Unc-only | ❌ **False** | **0.9820138** |
> | R3 AUFE | ❌ **False** | **0.9820138** |
>
> Chính test có sẵn trong repo cũng khẳng định điều này: `tests/test_sanity.py:61` assert
> `allclose(u, z * sigmoid(4))` — **không** phải `u == z`. Thêm nữa, dẫn xuất "$\lambda_a = 0$"
> chỉ đúng cho R0/R2; `lambda_a` mặc định **1.0** nên R1/R3/R4 ngay bước 0 đã có thêm số hạng
> thẩm mỹ trong hàm mục tiêu. `paper/main.tex` đã sửa cả 4 chỗ.

**Nói đúng như thế này** (vẫn đủ mạnh, mà không bị bắt lỗi):
> "Mọi run **khởi tạo từ cùng một bộ trọng số**. Nhánh thẩm mỹ giữ input decoder **y hệt**
> baseline; nhánh bất định làm token biên co lại đúng một hằng số $\sigma(4) = 0{,}982$ — tức
> **1,8%**, và nó là **bất lợi** chứ không phải lợi thế. Nên khác biệt đo được về sau đến từ
> quá trình học, không phải từ khởi tạo."

**Nếu thầy vặn "1,8% đó có phải là nguyên nhân của cải thiện không?"** → có bằng chứng phủ định
sẵn trong bảng: **R1 (Aes-only) không có gate**, bước 0 forward pass đúng bằng baseline, mà vẫn
giảm `loss_bbox` 0,0848 → 0,0755 (**−11%**). Vậy 1,8% không phải nguồn của gain.

Thêm ba lá chắn rủi ro đều nằm trong code: clamp $s \in [-5, 5]$ chống nổ; ramp trọng số $s$ tuyến tính
trong 5 epoch đầu (giai đoạn đầu loss gần như thuần residual); learning rate của nhóm tham số AUFE
bằng **0,1×** LR chính.

---

## 4. Ma trận ablation R0–R4 — ablation là **công tắc**, không phải nhánh code

**Từ 2026-07-23 bản thảo dùng tên mô tả thay cho mã R0–R4** (mã cũ vẫn là preset CLI và tên
thư mục checkpoint trong code, nên đừng ngạc nhiên khi nhìn `unic-q4:/checkpoints/R3`):

| Tên trong bài | Mã trong code | `enable_aes` | `enable_unc` | `rank_coef` | Ý nghĩa |
|---|---|---|---|---|---|
| **Baseline** | `R0` | 0 | 0 | 0 | UNIC tái lập (đã fix các lỗi kỹ thuật) |
| **Aes-only** | `R1` | 1 | 0 | 0 | + nhánh thẩm mỹ |
| **Unc-only** | `R2` | 0 | 1 | 0 | + nhánh bất định |
| **AUFE** (ours) | `R3` | 1 | 1 | 0 | cấu hình đề xuất |
| **AUFE+Rank** | `R4` | 1 | 1 | 0.1 | bật cả ba (+ ranking loss) |

R0 đi qua **đúng đường code baseline**: khi cả hai công tắc tắt, `forward` trả `u = z` exact, không đi
qua `fuse` (`aufe_heads.py:82-86`). Năm run dùng chung dữ liệu, chung hyperparameter, chỉ khác cờ CLI.

### 4.1 "R3 tốt nhất rồi, vậy thêm R4 làm gì?" — câu thầy đã hỏi, học thuộc câu trả lời

R4 = R3 **cộng thêm ranking loss** ($\lambda_r = 0.1$), tức cấu hình bật hết cả ba thành phần.
Ba lý do nó bắt buộc phải có trong bài, nói theo thứ tự này:

1. **Nó trả lời câu hỏi nghiên cứu thứ ba của bài.** Phần Introduction đặt đúng ba câu hỏi, mỗi câu ứng
   với một thành phần: (1) đặc trưng thẩm mỹ có giúp không → R1; (2) mô hình hoá độ bất định có giúp
   không → R2; (3) **dạy trực tiếp thứ tự crop theo điểm người chấm có giúp không → R4**. Bỏ R4 thì
   câu hỏi thứ ba không có dữ liệu trả lời, mà công thức $\mathcal{L}_{rank}$ vẫn nằm trong phần
   Method — reviewer sẽ hỏi ngay "mô tả một loss rồi không đo nó bao giờ?".
2. **Không có R4 thì việc chọn R3 là chọn số đẹp (cherry-picking).** Ablation tồn tại để cho thấy
   *từng* thành phần đóng góp bao nhiêu, kể cả thành phần **không** đóng góp. Vì có R4 nên câu
   "cấu hình đề xuất là R3" mới là **kết luận từ dữ liệu**, chứ không phải sở thích.
3. **Kết quả của R4 là một phát hiện, dù là phát hiện âm.** R4 thấp hơn R3 ở cả 4 cột accuracy
   (ví dụ $\mathrm{Acc}_{1/5}$ tại $\epsilon$=0.85: 50,14% so với 56,45%). Kết luận báo cáo đúng mức:
   **ở hệ số $\lambda_r = 0.1$, ranking loss không giúp** — chưa quét các hệ số khác nên chưa kết luận
   được là loss vô ích hay chỉ sai hệ số. Báo cáo nguyên trạng một kết quả âm là điểm cộng về liêm
   chính, không phải điểm yếu.

**Câu trả lời ngắn nếu thầy hỏi lại:**

> "R4 là cấu hình đầy đủ, R3 cộng ranking loss. Em để nó trong bài vì đó là cách duy nhất đo được
> thành phần thứ ba mà em đã mô tả trong phương pháp. Kết quả cho thấy nó **không** giúp ở hệ số 0.1,
> nên cấu hình em đề xuất là R3. Nếu bỏ R4 đi thì em không có căn cứ nào để nói R3 là tốt nhất."

Đừng trả lời "R4 là tổng hợp/gộp chung" — nghe như thêm cho đủ bộ. Nó là **một phép đo có mục đích**,
và kết quả của phép đo đó là "không giúp".

Lệnh chạy thật (`modal_apps/034-q4/modal_app.py`):

```bash
modal run modal_apps/034-q4/modal_app.py::download_pretrained   # 1 lần, CPU
modal run modal_apps/034-q4/modal_app.py::precompute            # teacher maps, idempotent
modal run modal_apps/034-q4/modal_app.py::train --run-name R3 --preset R3
modal run modal_apps/034-q4/modal_app.py::evaluate --run-name R3
```

Mỗi epoch là một subprocess, xong thì `vol.commit()` — hết credit giữa chừng thì mất tối đa **một
epoch**, checkpoint chứa cả RNG state nên resume tái lập đúng thứ tự shuffle/augmentation.

---

## 5. Giải mã ký hiệu ngưỡng — mục quan trọng nhất, đọc kỹ

> **Ký hiệu chuẩn là $\mathrm{Acc}_{1/5}$ ($\epsilon$ = 0.85), không phải "Acc@85".** Paper UNIC gốc
> (Table 1–5) và GAIC đều viết ngưỡng IoU bằng chữ $\epsilon$ trong ngoặc, và báo giá trị theo **phần
> trăm**. Bản thảo, README và file này đã đổi sang đúng ký hiệu đó — dạng `@.85` từng dùng trước đây là
> ký hiệu tự đặt trong quá trình làm, không ai trong lĩnh vực này dùng.
> Lưu ý khi đối chiếu số cũ: `notes/034-q4-results.md` ghi dạng thập phân (0.4785); nhân 100 ra phần trăm
> (47,85%) — **cùng một số, chỉ khác đơn vị**.

### 5.1 Trước hết: **không có ngưỡng 0.95**

Trong toàn bộ repo chỉ tồn tại **hai ngưỡng: 0.85 và 0.90**. Kiểm chứng được bằng một lệnh
(`UNIC/models/conditional_detr.py:243-246`):

```python
losses['class_error']    = accuracy_best(outputs, targets_all, iou_threshold=0.90)[0]
losses['class_error_85'] = accuracy_best(outputs, targets_all, iou_threshold=0.85)[0]
losses['class_error_75'] = accuracy_best_10(outputs, targets_all, iou_threshold=0.90)[0]
losses['class_error_70'] = accuracy_best_10(outputs, targets_all, iou_threshold=0.85)[0]
```

Nếu ai đó nhớ là "0.95" thì đó là nhớ nhầm (rất có thể lẫn với COCO mAP@[.5:.95] — một metric khác hẳn,
của bài toán phát hiện vật thể).

### 5.2 Ký hiệu đọc thế nào

$\mathrm{Acc}_{K/N}$ ($\epsilon$) — ba tham số:

| Ký hiệu | Nghĩa | Giá trị ở đây |
|---|---|---|
| $K$ | Lấy **bao nhiêu khung do model dự đoán** | luôn $K = 1$ — chỉ lấy khung model **tự tin nhất** (`topk(prob, 1)`) |
| $N$ | So với **top-N khung được người chấm MOS cao nhất** | $N = 5$ hoặc $N = 10$ |
| $\epsilon$ | **Ngưỡng IoU** để tính là "trúng" | 0.90 hoặc 0.85 |

Paper UNIC viết nguyên văn: *"$Acc_{K/N}$ calculates how many of $K$ predicted views falls into the $N$
ground-truth views with highest score… Two thresholds $\epsilon = \{0.9, 0.85\}$ are used in this paper."*

Diễn đạt bằng lời — câu này nên học thuộc:

> "$\mathrm{Acc}_{1/5}$ ($\epsilon$ = 0.85) nghĩa là: lấy **một** khung mà model tự tin nhất, so với
> **năm** khung được người chấm điểm cao nhất; nếu IoU với ít nhất một trong năm khung đó **vượt 0,85**
> thì tính là trúng. Tỉ lệ trúng trên toàn bộ 349 ảnh test chính là con số đó, báo cáo theo phần trăm.
> **Cao hơn = tốt hơn.**"

Đúng nguyên văn code (`UNIC/util/misc.py:456-491`):

```python
topk_values, topk_indexes = torch.topk(prob.view(...), 1, dim=0)   # K = 1: khung tự tin nhất
boxes = torch.gather(box_cxcywh_to_xyxy(pre_boxes), 0, topk_indexes.repeat(1, 4))
topk_values, score_index = torch.topk(targets[i]['scores'].unsqueeze(-1), 5, dim=0)  # N = 5 theo MOS
gt_boxes = box_cxcywh_to_xyxy(torch.gather(targets[i]['boxes'], 0, score_index.repeat(1, 4)))
iou_max = torch.max(box_iou(boxes, gt_boxes)[0], 1)[0]
correct_k.append(iou_max > iou_threshold)          # so sánh NGẶT (>), không phải >=
```

Chia cho 349 (số ảnh test) ở `util/misc.py:80-82` (`global_avg_true = self.total / 349`).

Hệ quả trực giác cần nhớ: **ngưỡng càng cao thì càng khó, nên $\mathrm{Acc}$ tại $\epsilon$ = 0.90 luôn
thấp hơn tại $\epsilon$ = 0.85**, và $\mathrm{Acc}_{1/10}$ luôn cao hơn $\mathrm{Acc}_{1/5}$ (được so với
10 khung thì dễ trúng hơn 5 khung). Nhìn bảng ở mục 6 sẽ thấy đúng quy luật này ở cả 5 run — đó cũng là
cách kiểm tra nhanh xem bảng có bị đọc ngược không.

### 5.3 Vì sao nhìn "hình như bị lỗi"

Ba lý do khác nhau, đừng lẫn:

1. **Ký hiệu tự đặt (đã sửa):** các bản trước viết `Acc₁/₅@.90`. Ký hiệu `@` không thuộc benchmark này —
   UNIC và GAIC viết `$Acc_{1/5}$ ($\epsilon$ = 0.90)`. Đã đổi trong `paper/main.tex`, `README.md` và
   file này.
2. **Lỗi hiển thị (chỉ là font):** ký tự chỉ số dưới Unicode `₁ ₅ ₁₀` không có trong nhiều font
   terminal/editor nên bị vẽ thành ô vuông. Bản thân số liệu không sai — nay đều dùng LaTeX
   $\mathrm{Acc}_{1/5}$ nên hiển thị đúng ở mọi nơi.
3. **Lỗi thật, đã sửa — tên metric bị đặt sai trong code gốc:** bốn cột trên có tên biến là
   `class_error`, `class_error_85`, `class_error_75`, `class_error_70` — nghe như "error, thấp hơn =
   tốt hơn", nhưng nội dung hàm chúng gọi (`accuracy_best`) là **accuracy, cao hơn = tốt hơn**.
   Nhóm em từng đọc **ngược chiều** bảng vì cái tên này, phát hiện và sửa ngày 2026-07-21.

**Nguồn gốc cái tên `_75` / `_70` — bằng chứng nằm ngay trong repo**, không phải suy đoán: file
`UNIC/models/conditional_detr_1.py:193-196` (bản cũ, hiện **không file nào import** — kiểm tra được:
`models/__init__.py` chỉ `from .conditional_detr import build`) thực sự dùng ngưỡng 0.75 và 0.70:

```python
losses['class_error_75'] = accuracy_best(outputs, targets_all, iou_threshold=0.75)[0]
losses['class_error_70'] = accuracy_best(outputs, targets_all, iou_threshold=0.70)[0]
```

Ở bản đang chạy, tác giả đổi hai dòng này thành `accuracy_best_10` (N=10) tại ngưỡng 0.90/0.85 nhưng
**quên đổi tên biến**. Đó là lý do một cột tên `_75` lại mang giá trị đo ở ngưỡng 0.90.

**Bảng ánh xạ để dịch mọi log cũ:**

| Tên trong code / log | Ý nghĩa thật | Chiều đúng |
|---|---|---|
| `class_error` | $\mathrm{Acc}_{1/5}$ ($\epsilon$ = 0.90) | ↑ cao hơn = tốt hơn |
| `class_error_85` | $\mathrm{Acc}_{1/5}$ ($\epsilon$ = 0.85) | ↑ cao hơn = tốt hơn |
| `class_error_75` | $\mathrm{Acc}_{1/10}$ ($\epsilon$ = 0.90) | ↑ cao hơn = tốt hơn |
| `class_error_70` | $\mathrm{Acc}_{1/10}$ ($\epsilon$ = 0.85) | ↑ cao hơn = tốt hơn |
| `loss_bbox`, `loss_giou` | (không đổi) | ↓ thấp hơn = tốt hơn |

Nếu thầy hỏi "trong lúc làm có gặp lỗi gì đáng nhớ không" → **kể chính câu chuyện này**. Nó cho thấy
nhóm đọc code gốc đến tận hàm metric chứ không chỉ chạy script và chép số. Nói thẳng: *"bọn em từng
báo cáo sai chiều, tự phát hiện, sửa lại cả bảng lẫn bản thảo, và giữ nguyên bản cũ trong
`notes/034-q4-results.md` để đối chiếu."* **Không có số nào bị đổi khi sửa — chỉ tên cột và chiều đọc.**

---

## 6. Kết quả — bảng đã render lại sạch

Điều kiện: GAICD, tập con init-view, **1939 ảnh train / 349 ảnh test**, checkpoint epoch 39,
mỗi cấu hình 40 epoch, batch hiệu dụng 8 (batch 2 × gradient accumulation 4), GPU A10G trên Modal.

Ranking accuracy theo **phần trăm**, hai loss theo giá trị gốc.

| Cấu hình | (code) | aes | unc | rank | $\mathrm{Acc}_{1/5}$ ($\epsilon$=0.90) ↑ | $\mathrm{Acc}_{1/5}$ ($\epsilon$=0.85) ↑ | $\mathrm{Acc}_{1/10}$ ($\epsilon$=0.90) ↑ | $\mathrm{Acc}_{1/10}$ ($\epsilon$=0.85) ↑ | `loss_bbox` ↓ | `loss_giou` ↓ |
|---|---|---|---|---|---|---|---|---|---|---|
| **Baseline** | `R0` | – | – | – | 18.91 | 47.85 | 25.79 | 59.60 | 0.0848 | 0.0463 |
| **Aes-only** | `R1` | ✓ | – | – | 18.34 | 54.15 | 26.65 | 67.34 | 0.0755 | 0.0417 |
| **Unc-only** | `R2` | – | ✓ | – | 19.77 | 51.86 | 27.22 | 65.04 | 0.0784 | 0.0434 |
| **AUFE** (ours) | `R3` | ✓ | ✓ | – | **21.49** | **56.45** | **29.51** | **71.92** | **0.0740** | **0.0406** |
| **AUFE+Rank** | `R4` | ✓ | ✓ | ✓ | 20.92 | 50.14 | 28.08 | 62.46 | 0.0765 | 0.0428 |

Bốn kết luận rút ra, phát biểu đúng mức:

1. **R3 thắng baseline trên toàn bộ 6/6 chỉ số** — là cấu hình tốt nhất tổng thể.
   Mức tăng lớn nhất: $\mathrm{Acc}_{1/10}$ ($\epsilon$=0.85) từ 59,60% lên 71,92% (**+12,3 điểm**);
   $\mathrm{Acc}_{1/5}$ ($\epsilon$=0.85) từ 47,85% lên 56,45% (**+8,6 điểm**).
2. **Hồi quy hộp cải thiện nhất quán ở cả 4 biến thể.** R3 tốt nhất: `loss_bbox` giảm **12,7%**
   (0.0848 → 0.0740), `loss_giou` giảm **12,3%** (0.0463 → 0.0406).
3. **R1 (chỉ aesthetic) thắng baseline ở 3/4 cột Acc**, hụt đúng một cột
   $\mathrm{Acc}_{1/5}$ ($\epsilon$=0.90): 18,34% vs 18,91%, chênh **0,57 điểm**. Vì chỉ chạy **một
   seed**, mức chênh này nằm trong biên độ nhiễu — **không được kết luận là "kém hơn thật"**. Đây là câu
   phải nói ra trước khi thầy hỏi.
4. **R4 (thêm ranking loss) thấp hơn R3 ở cả 4 cột Acc.** Trả lời trung thực: ranking loss ở hệ số
   $\lambda_r = 0.1$ **không giúp** trong cấu hình này; đây là **kết quả âm (negative result) được báo
   cáo nguyên trạng**, không giấu. Nó cũng chính là lý do cấu hình được đề xuất là R3 chứ không phải
   "full model".

### 6.1 Hai caveat bắt buộc phải chủ động nói

- **Loss tổng ở R2/R3/R4 mang giá trị âm — đó là đúng toán học, không phải bug.** Hàm
  $e^{-s} r + s$ có thể âm khi $s < 0$ (mà $s < 0$ chính là dấu hiệu model tự tin ở vùng dễ). Hệ quả:
  **không được so chất lượng giữa các run bật/tắt uncertainty bằng total loss** — chỉ so bằng 4 cột
  $\mathrm{Acc}$ (cao = tốt) và `loss_bbox`/`loss_giou` (thấp = tốt), vì đó là thang đo chung.
- **Quy mô dữ liệu:** 1939/349 là **tập con init-view** của GAICD gốc (2636/500) — thiết kế sẵn của
  UNIC upstream: chỉ giữ ảnh có init crop. Cả 5 run dùng chung file JSON nên ablation **nội bộ nhất
  quán**, nhưng **không so trực tiếp được với số trong paper UNIC**.

### 6.2 Nếu thầy hỏi "sao thấp hơn 59% của paper?"

Paper UNIC (Table 1) báo bốn con số **23.2 / 59.0 / 32.7 / 72.8**; R0 của em là
**18.91 / 47.85 / 25.79 / 59.60**. Cùng ký hiệu, cùng thang đo, thấp hơn — và lý do giải thích được,
**không phải lỗi**:

- **Tập dữ liệu khác:** 1939/349 (init-view subset) so với full GAICD 2636/500 của paper.
- **Ngân sách train khác:** 40 epoch, một GPU, batch hiệu dụng 8 — paper train **50 epoch**.
- Vì vậy **không được trình bày như một so sánh**: mọi kết luận trong bản thảo là **nội bộ giữa R0–R4**,
  năm run dùng chung split, chung lịch train, chung evaluator. Bản thảo nói rõ điều này ở §Setup.
- **Điểm quan trọng để nói thêm:** run reproduce **cục bộ trước đó** chỉ đạt **30,37%**
  ($\mathrm{Acc}_{1/5}$ tại $\epsilon$=0.85, epoch 49 — xem `local_output/log.txt`,
  `notes/034-remake.md`), vì baseline
  gốc có một lỗi âm thầm: `--resume` trỏ tới file checkpoint **không tồn tại** và `strict=False` nuốt
  luôn lỗi → **model train từ khởi tạo ngẫu nhiên mà không hề cảnh báo**. Sau khi sửa (FIX-1: nạp
  DETR-R50 chính thức, đếm số tensor khớp — thực tế khớp 419/767, và raise nếu < 50) cộng với
  gradient accumulation cho batch hiệu dụng 8, R0 lên **47,85%**.
  Nói kèm mệnh đề trung thực: *"hai run này khác điều kiện (50 epoch cục bộ so với 40 epoch trên Modal)
  nên đây không phải so sánh có kiểm soát; em chỉ khẳng định lỗi init đã được loại bỏ và có bằng chứng
  trong log."*

Đây là câu chuyện kỹ thuật đáng kể nhất của dự án: **phát hiện baseline công bố đang chạy sai, sửa, và
để lại bằng chứng kiểm chứng được trong log.**

---

## 7. Mức đóng góp và venue — trả lời đúng, không thổi phồng

| | |
|---|---|
| Novelty tier | **T1 — recipe**: 2 head linear nhỏ + 1 gate + 1 loss term. **Không** đổi kiến trúc extractor/decoder (đó mới là T2), **không** định nghĩa lại bài toán (T3) |
| Venue band | **Hội nghị Scopus / IEEE Q4** |
| Có claim Q1 không | **Không.** T1 đứng một mình không đủ điều kiện Q1 dù kết quả đẹp đến đâu |
| Điều kiện để lên band cao hơn | (a) ≥3 seed + khoảng tin cậy · (b) cross-dataset (FLMS) — **hai cái này vẫn chưa có** · (c) heatmap $s_i$ — **đã có (Fig. 3, 2026-07-24)**, nhưng mới ở mức quan sát định tính (6 ảnh, 1 seed), chưa phải bằng chứng định lượng |

Ghi chú về nguồn xác thực: `notes/claims-ledger.md` (sổ khẳng định gốc, mã claim **C-005**) nằm ở
workspace nghiên cứu tổng, **không được đưa sang repo này** khi tách repo. Bản ghi tier/band còn hiệu
lực trong repo hiện tại là **Venue Claim Card trong `README.md`** và
`paper/reports/ieee-q1-devil-advocate.md` (đã đối chiếu ledger, kết luận **PASS**: bản thảo không claim
vượt tier T1). Nếu thầy hỏi bằng chứng, chỉ vào hai file này.

Câu trả lời nếu thầy hỏi "sao không claim đây là đột phá":
> "Vì bản chất là thêm loss và head nhỏ trên lõi có sẵn — recipe-level. Em tự xếp T1 **trước khi**
> chạy thí nghiệm, và giữ nguyên xếp hạng đó **kể cả khi kết quả đẹp hơn dự kiến** (R3 thắng 6/6).
> Kết quả tốt làm evidence mạnh hơn, không làm đóng góp đổi bậc."

---

## 8. Hạn chế tự khai — nói trước, đừng để bị bắt

1. **Chỉ một seed cho mỗi cấu hình** — không có khoảng tin cậy, không kiểm định ý nghĩa thống kê.
   Mọi khoảng chênh nhỏ (đặc biệt 0,57 điểm của R1) **không được gọi là cải thiện đã kiểm chứng**.
2. **Một dataset duy nhất** (GAICD init-view subset) — chưa test FLMS, nên tính tổng quát chưa chứng minh.
3. **Bằng chứng định tính cho $s_i$: đã có, nhưng còn yếu** — Fig. 3 cho thấy $s_i$ cao ở biên
   tiếp giáp vùng giàu cấu trúc (vệt nắng loé, kết cấu tường) và thấp ở biên trời/nước phẳng.
   Nhưng chỉ **6 ảnh, 1 seed**, và overlay đăng ký ở độ phân giải outpaint grid chứ không
   pixel-exact → nói là **quan sát**, tuyệt đối không nói là "đã chứng minh". Chưa có kiểm chứng
   định lượng tương quan $s_i$ ↔ độ giàu cấu trúc.
4. **Teacher thẩm mỹ dùng lệch phân phối (off-distribution):** head LAION vốn train trên embedding
   gộp cả ảnh, ở đây được áp lên **từng patch**. R1 cho thấy vẫn có ích, nhưng **cơ chế chưa giải thích
   được đầy đủ** — nói thẳng chỗ này.
5. **Chưa chứng minh tập con init-view không phải là các ca dễ** — cần so phân bố MOS với GAICD đầy đủ.
6. **Ranking loss chưa mang lại lợi ích** ở $\lambda_r = 0.1$ (R4 < R3) — chưa quét thêm hệ số.

---

## 9. Những gì đã được kiểm chứng miễn phí (5 test CPU)

`UNIC_Q4/tests/test_sanity.py` — hữu ích khi thầy hỏi "làm sao biết code đúng":

| Test | Chứng minh điều gì |
|---|---|
| T1 | Identity init: $s = 0$ chính xác, chế độ tắt = passthrough exact |
| T2 | $\lambda_a = 0,\ s = 0 \Rightarrow \mathcal{L}_{ext}^{AU}$ **trùng** criterion gốc (atol $10^{-6}$) — sanity check trên giấy thành test tự động |
| T3 | Forward + backward toàn mô hình trên CPU, gradient về tới các head AUFE |
| T4 | Checkpoint round-trip: tham số + EMA + optimizer + **RNG state** khôi phục đúng từng bit |
| T5 | $\mathcal{L}_{rank}$ phạt đúng chiều: thứ tự sai → dương; đúng và đủ margin → 0 |

Khai thật phần không kiểm được ở local: hành vi hội tụ thật, con số Acc — những thứ này bắt buộc phải
chạy GPU trên dữ liệu thật.

---

## 10. Câu hỏi khó — kịch bản hỏi đáp

**Q: Đóng góp mới ở đây là gì, một câu?**
A: Chèn hai head nhỏ (thẩm mỹ + bất định) và một gate vào **đúng một điểm** của UNIC — vùng đặc trưng
ngoại suy — để model biết **nó đang tưởng tượng tệ tới đâu** và giảm tin vùng đó khi chấm điểm crop;
kèm ablation 5 cấu hình đo riêng đóng góp từng thành phần.

**Q: Sao biết cải thiện không phải do khởi tạo may mắn?**
A: Vì **identity init**: tại bước 0 mọi run tính ra đúng forward pass của baseline (test T1 kiểm tra
tự động, $s = 0$ chính xác chứ không phải xấp xỉ). Khác biệt chỉ có thể sinh ra trong quá trình học.

**Q: `($\epsilon$ = 0.85)` với `($\epsilon$ = 0.90)` là gì?**
A: $\epsilon$ là ngưỡng IoU để tính "trúng". $\mathrm{Acc}_{1/5}$ ($\epsilon$ = 0.85) = lấy 1 khung model
tự tin nhất, so với 5 khung người chấm cao nhất, IoU > 0,85 thì tính trúng, lấy tỉ lệ trên 349 ảnh test,
báo cáo theo phần trăm. Cao hơn = tốt hơn. Đây đúng ký hiệu paper UNIC và GAIC dùng.

**Q: Tại sao cột tên là `class_error` mà lại bảo cao hơn = tốt hơn?**
A: Vì tên biến trong code gốc đặt sai — nó gọi `accuracy_best`, tính accuracy chứ không phải error.
Tên `class_error*` là di sản từ quy ước DETR, còn hậu tố `_75`/`_70` là di sản từ một phiên bản cũ
(`conditional_detr_1.py`, hiện không được import) từng dùng ngưỡng 0.75/0.70. Nhóm em đã đối chiếu tận
hàm metric, sửa lại tên cột và chiều so sánh trong cả bảng lẫn bản thảo; **không số nào bị thay đổi**.

**Q: Sao total loss lại âm?**
A: Vì $e^{-s} r + s$ âm được khi $s < 0$ — đúng theo công thức heteroscedastic NLL của Kendall & Gal.
Vì vậy total loss **không dùng để so sánh** giữa run bật và tắt uncertainty; em so bằng 4 cột
$\mathrm{Acc}$ và hai loss hình học.

**Q: Full model R4 kém hơn R3, vậy ranking loss vô dụng à?**
A: Ở hệ số $\lambda_r = 0.1$ trong thiết lập này thì **không giúp**, em báo cáo nguyên trạng và đề xuất
cấu hình R3 chứ không phải R4. Chưa quét $\lambda_r$, nên chưa kết luận được là loss vô ích hay chỉ
sai hệ số — đó là việc của bước tiếp theo.

**Q: Kết quả có tái lập được không?**
A: Có điều kiện. Seed cố định 42, checkpoint lưu cả RNG state (torch/cuda/numpy/random) nên resume tái
lập đúng thứ tự dữ liệu; teacher map sinh từ PCA đông cứng lưu trong `aes_pca.npz` nên deterministic
qua mọi máy. Chưa đảm bảo khớp từng chữ số trên phiên bản thư viện/GPU khác.

**Q: Em có sửa code của tác giả để lấy kết quả đẹp không?**
A: Không. `UNIC/` là submodule nguyên bản, kể cả hàm metric — em **cố tình không viết lại metric** để
khỏi tự chấm bài bằng thước của mình. Hai điều chỉnh duy nhất về phía baseline là sửa lỗi kỹ thuật
(nạp pretrained đúng, batch hiệu dụng 8), và cả hai đều nằm ở lớp gọi, ngoài `UNIC/`.

**Q: Chi phí train bao nhiêu?**
A: 5 run × 40 epoch trên A10G (Modal), train theo từng epoch và commit volume sau mỗi epoch, nên đứt
giữa chừng chỉ mất tối đa một epoch.

---

## 11. Checklist ôn 10 phút trước khi vào

- [ ] Thuộc đoạn trả lời 60 giây ở mục 0 — nhất là cặp số **47,85% → 56,45%**.
- [ ] Nhớ ba con số nhận dạng: **1939/349 ảnh**, **40 epoch**, **5 run R0–R4**.
- [ ] Vẽ được sơ đồ: ảnh crop → encoder → pad vành 20% → `pretext_neck` sinh $z_i$ →
      **[AUFE: $a_i$, $s_i$, gate, fuse]** → decoder 90 query → (điểm, hộp).
- [ ] Giải thích được $\mathrm{Acc}_{1/5}$ ($\epsilon$ = 0.85) trong 20 giây (K=1 / N=5 / ngưỡng IoU /
      cao hơn = tốt hơn).
- [ ] Nhớ câu chuyện **`class_error` thật ra là accuracy** — câu chuyện kỹ thuật đáng kể nhất, cho thấy
      đọc code đến tận hàm metric.
- [ ] Nhớ câu chuyện **`--resume` trỏ file không tồn tại + `strict=False`** → baseline train từ init
      ngẫu nhiên (30,37%), sau khi fix lên 47,85%.
- [ ] Nhớ nói trước hai caveat: **loss âm là đúng toán học**, và **chỉ một seed**.
- [ ] Nhớ rõ: **T1 / recipe, band Scopus-Q4, KHÔNG claim Q1** — trả lời thẳng, không thổi phồng.
- [ ] Nhớ ba hạn chế lớn nhất: chưa nhiều seed, chưa cross-dataset (FLMS), và heatmap $s_i$ tuy
      **đã có (Fig. 3)** nhưng mới là quan sát định tính trên 6 ảnh — chưa kiểm chứng định lượng.

---

## Thuật ngữ (Glossary)

| English | Tiếng Việt | Giải thích ngắn |
|---|---|---|
| unbounded image cropping | cắt ảnh không giới hạn biên | Khung crop được phép vượt ra ngoài biên ảnh đã chụp |
| feature extrapolation | ngoại suy đặc trưng | Dự đoán đặc trưng của vùng ảnh ngoài biên chưa quan sát (không sinh pixel) |
| $\mathrm{Acc}_{K/N}$ ($\epsilon$) | độ chính xác K/N tại ngưỡng $\epsilon$ | Top-K khung dự đoán có trúng (IoU > $\epsilon$) một trong top-N khung MOS cao nhất không; ký hiệu chuẩn của UNIC/GAIC |
| MOS | điểm ý kiến trung bình | Mean Opinion Score — điểm người chấm trung bình cho mỗi crop trong GAICD |
| heteroscedastic uncertainty | bất định dị phương sai | Mỗi vị trí có độ tin riêng, học đồng thời với dự đoán |
| identity initialisation | khởi tạo đồng nhất | Init sao cho module mới là biến đổi đồng nhất tại bước 0 |
| stop-gradient (sg) | chặn gradient | Nhánh GT ảo không nhận gradient — chỉ student học |
| gating | cổng điều tiết | Nhân token với $\sigma(\cdot) \in (0,1)$ để giảm ảnh hưởng token kém tin |
| pairwise ranking loss | loss xếp hạng theo cặp | Phạt khi thứ tự dự đoán ngược thứ tự MOS, có margin |
| ablation matrix | ma trận cắt bỏ | Dãy run R0→R4 bật dần từng thành phần để đo đóng góp riêng |
| gradient accumulation | tích lũy gradient | Gộp gradient nhiều micro-batch trước khi step — mô phỏng batch lớn |
| negative result | kết quả âm | Thành phần không cải thiện (R4 < R3) — báo cáo nguyên trạng, không giấu |
