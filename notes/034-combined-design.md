---
paper_id: "034"
title: "Thiết kế KẾT HỢP: AUFE (Aesthetic-Uncertainty Feature Extrapolation) — phân tách Q4 / Q1 với công thức"
worker: "gobal-orchestrator (combined design)"
date: "2026-07-07"
constraint: "2D image (không 3DGS render) · buildable trên code UNIC · ngân sách ~$60–90 Modal · một-phát-ăn-ngay"
sources:
  - notes/034-independent-proposal.md (UA-FEM: uncertainty)
  - notes/034-advisor-directions.md (depth branch + ranking loss)
  - notes/008-pipeline.md (aesthetic distillation VEN → 3DGS, bằng chứng)
  - notes/034-remake.md (code thật QEM, loss, EMA)
  - README.md (git: Gaussian AFF C1/C2/C3)
---

# AUFE — kết hợp 3 tín hiệu, tách bạch đâu là Q4 đâu là Q1

> Tài liệu này trả lời thẳng 3 câu hỏi của bạn:
> (1) Vì sao UA-FEM một mình CHƯA đủ Q1 — bạn nói đúng.
> (2) Kết hợp UA-FEM (uncertainty) + depth + aesthetic thế nào cho Q4 và Q1, có công thức.
> (3) "Aesthetic field / ngoại suy kiểu aesthetic" trong git nghĩa là gì, khả thi không.

---

## 0. Trả lời thẳng: vì sao UA-FEM một mình KHÔNG đủ Q1 (bạn đúng)

Bạn cảm thấy "không có novelty module" — chính xác. Phân tích trung thực:

- **Uncertainty (heteroscedastic loss) là kỹ thuật đã biết** (Kendall & Gal 2017). Áp
  vào một chỗ mới (feature extrapolation) là *đóng góp gia tăng* (incremental) — reviewer
  hội nghị chấp nhận, nhưng reviewer Q1 (TIP/TCSVT) sẽ nói "chỉ là áp dụng lại một loss
  có sẵn".
- Nó **không thay đổi module** — chỉ thêm 1 head nhỏ + đổi hàm loss. Đúng như bạn thấy.
- Active multi-step (đề xuất Q1 lần trước) là *ý tưởng ở tầng inference*, mạnh về khái
  niệm nhưng **một mình vẫn mỏng** làm trụ Q1.

→ **Kết luận:** UA-FEM = trụ tốt cho **Q4/hội nghị**. Để lên **Q1 thì phải có novelty ở
tầng MODULE** — tức là *định nghĩa lại chính module ngoại suy QEM*, không chỉ thêm loss.
Đó là chỗ việc kết hợp 3 tín hiệu tạo ra giá trị thật. Phần dưới thiết kế điều đó.

---

## 1. Ý tưởng thống nhất (cái làm cho kết hợp CÓ NGHĨA, không phải chắp vá)

Nhìn lại QEM (module ngoại suy thật trong code): nó nhận `Z_vis`, sinh ra `Z_pad` — các
token đặc trưng cho vùng ngoài biên — bằng noise MLP + 8 ResBlock, **mù và đơn nghĩa**:
mỗi vị trí ngoài biên chỉ có 1 vector đặc trưng thị giác thô, không mang thông tin gì
khác.

**Reframe (tái định nghĩa vấn đề):** thay vì ngoại suy *một đặc trưng thị giác mù*, ta
ngoại suy **một "trường" (field) có cấu trúc** — mỗi vị trí ngoài biên mang **3 đại lượng**:

| Ký hiệu | Đại lượng | Ý nghĩa | Vì sao cần (bằng chứng) |
|---|---|---|---|
| $z_i$ | đặc trưng thị giác | như QEM cũ | giữ tương thích |
| $a_i$ | **embedding thẩm mỹ** | vùng này "đẹp/hợp bố cục" ra sao | bài toán LÀ chấm thẩm mỹ — ngoại suy đặc trưng thô là lệch mục tiêu; paper 008 chứng minh distill thẩm mỹ khả thi |
| $s_i$ | **độ bất định** | model tin vị trí này tới đâu | ngoại suy vốn bất định — chính failure case UNIC tự nhận |

Ba đại lượng **không rời rạc** — chúng khoá vào nhau bằng một quan hệ logic:

> *Ngoại suy cái gì (thẩm mỹ) — biết tin tới đâu (bất định) — và có nền hình học đúng
> (depth).*

Đây là điều biến "3 trick cộng lại" thành "một cách nhìn mới về bài toán ngoại suy" —
tiêu chí để lên Q1.

---

## 2. Giải thích "Aesthetic Field / ngoại suy kiểu aesthetic" (câu hỏi 3 của bạn)

### 2.1. Trong git (README C2) và paper 008 nó là gì?

Paper 008 làm thế này (đã đọc trong `008-pipeline.md`): có một mạng **VEN** (View
Evaluation Network) đã huấn luyện sẵn, *đông cứng* (frozen), biết chấm một ảnh/góc nhìn
đẹp tới đâu. Người ta **chưng cất (distill)** kiến thức của VEN vào biểu diễn 3D: mỗi
Gaussian mang thêm một vector 32 chiều $f_{aes}$ — "chất thẩm mỹ" của điểm đó trong không
gian. Kết quả: cái trường 3D không chỉ biết *hình dạng*, mà biết *chỗ nào đẹp*.

README C2 muốn bê ý này vào UNIC: khi UNIC ngoại suy ra vùng ngoài biên, đừng ngoại suy
đặc trưng thị giác thô, mà **ngoại suy luôn "chất thẩm mỹ"** của vùng đó → quyết định bố
cục sẽ dựa trên "ngoài kia có đẹp không" chứ không phải "ngoài kia trông giống gì".

### 2.2. Cơ chế cụ thể (2D, KHÔNG cần render 3D — điểm mấu chốt)

Đây là chỗ bạn lo "3DGS cần môi trường 3D". **Aesthetic distillation KHÔNG cần 3D.** Nó
chỉ là dạy học trò (Z_pad của ta) bắt chước thầy (VEN) trên ảnh 2D:

```
Ảnh đầy đủ I  ──►  Teacher thẩm mỹ T (frozen)  ──►  bản đồ đặc trưng thẩm mỹ A
                                                     │
                        A tách thành: A_in (trong biên) | A_out (ngoài biên)
                                                     │
Module ngoại suy của ta  ──►  a_i (dự đoán thẩm mỹ vùng ngoài)
                                                     │
             Loss: bắt a_i khớp A_out  ◄────────────┘  (chưng cất)
```

- **Teacher $T$**: lý tưởng là VEN của paper 008. **Rủi ro thật:** code 008 "likely not
  public" (ghi trong CLAUDE.md) → nếu không có VEN, **thay bằng teacher thẩm mỹ công
  khai**: NIMA (huấn luyện trên AVA), hoặc LAION aesthetic predictor (CLIP-based, public),
  hoặc bộ chấm thẩm mỹ của GAIC/SAMPNet. Cơ chế y hệt, chỉ đổi thầy. **[phải xác minh
  teacher nào tải được trước khi chốt]**.
- Chạy teacher **offline một lần** trên toàn GAICD, lưu bản đồ $A$ ra `.npy` — không tốn
  GPU lúc train, giống hệt cách xử lý depth.

### 2.3. Khả thi không? Có, và logic

- Về tính toán: chỉ là thêm 1 head $H_{aes}$ (chiếu $z_i \to a_i$) + 1 loss distill. Rẻ.
- Về logic: **rất chặt** — bài toán này bản chất là thẩm mỹ, nên ngoại suy đặc trưng
  *thẩm mỹ* đúng mục tiêu hơn ngoại suy đặc trưng thị giác thô mà QEM đang làm. Đây là
  lập luận mạnh cho reviewer.
- Khác biệt với 008: 008 distill vào **Gaussian 3D** (cần multi-view + pose); ta distill
  vào **token ngoại suy 2D** (không cần pose). Ta lấy *ý tưởng distill*, bỏ *gánh nặng 3D*.

---

## 3. Kiến trúc kết hợp AUFE — thiết kế chi tiết + công thức

### 3.1. Ký hiệu (theo đúng code UNIC)

- $I_{init}$: ảnh vào (nhìn thấy). $I$: ảnh lớn hơn (chỉ có lúc train, theo cơ chế
  supervision sẵn có của UNIC).
- CNN + Encoder $\to \mathcal{Z}_{vis}$ (token vùng nhìn thấy).
- Module ngoại suy (QEM nâng cấp) $\to$ với mỗi vị trí ngoài biên $i$: bộ ba
  $(z_i, a_i, s_i)$.
- EMA(CNN+Encoder) chạy trên $I \to \mathcal{Z} = [\mathcal{Z}_{in}, \mathcal{Z}_{out}]$;
  $\mathcal{Z}_{out}$ là ground-truth thị giác (đã có trong `L_extra`).
- Teacher thẩm mỹ $T$ chạy trên $I \to A = [A_{in}, A_{out}]$; $A_{out}$ là ground-truth
  thẩm mỹ (mới).

### 3.2. Ba head trên đầu ra module ngoại suy

| Head | Ánh xạ | Số tham số thêm |
|---|---|---|
| $H_{vis}$ (đã có) | $\to z_i$ | 0 (có sẵn) |
| $H_{aes}$ (mới) | $z_i \to a_i \in \mathbb{R}^{32}$ | 1 linear, nhỏ |
| $H_{unc}$ (mới) | $z_i \to s_i \in \mathbb{R}$ | 1 linear (d_model→1) |

### 3.3. Loss ngoại suy hợp nhất (trụ Q4 — có uncertainty + aesthetic trong MỘT công thức)

Bước 1 — residual kép (thị giác + thẩm mỹ) tại mỗi vị trí ngoài biên:

$$
r_i = \mathrm{smooth}\text{-}\ell_1\big(z_i,\, \mathrm{sg}(z^{out}_i)\big) + \lambda_a \cdot \mathrm{smooth}\text{-}\ell_1\big(a_i,\, \mathrm{sg}(a^{out}_i)\big)
$$

Bước 2 — bọc bằng một độ bất định chung $s_i$ (Laplace NLL, theo Kendall & Gal 2017):

$$
\mathcal{L}_{ext}^{AU} = \frac{1}{N}\sum_{i=1}^{N} \Big[ e^{-s_i}\, r_i + s_i \Big]
$$

Diễn giải (đây là phần "tính toán chặt" bạn cần):
- $e^{-s_i}$ là **trọng số tin cậy**. Vị trí đoán được (trời, tường) $\Rightarrow r_i$
  nhỏ, model hạ $s_i$ $\Rightarrow$ trọng số $e^{-s_i}$ lớn $\Rightarrow$ học kỹ.
- Vị trí *không thể đoán* (vật thể mới ngoài biên) $\Rightarrow r_i$ lớn dai dẳng; cách
  duy nhất để hạ tổng là **tăng $s_i$** $\Rightarrow$ tự giảm trọng số $e^{-s_i}$.
- Số hạng $+s_i$ là **hình phạt** chống model "lười" đẩy $s_i \to \infty$ mọi nơi. Điểm
  cân bằng đạo hàm: $\partial/\partial s_i = -e^{-s_i} r_i + 1 = 0 \Rightarrow s_i^\* =
  \ln r_i$ — tức **độ bất định tối ưu = log của độ khó thật**. Đây là lý do nó tự cân
  bằng, không cần chỉnh tay.
- **Dùng một $s_i$ chung** cho cả thị giác lẫn thẩm mỹ (không phạt $+s_i$ hai lần): giả
  định "vùng khó đoán thị giác cũng khó đoán thẩm mỹ" — hợp lý; tách riêng $s_i^{vis},
  s_i^{aes}$ để làm **ablation**.

### 3.4. Reliability gating — dùng $s_i$ điều tiết vào decoder (không chỉ để weight loss)

$$
\tilde{z}_i = z_i \cdot \sigma\big(\alpha \cdot (-s_i) + \beta\big), \qquad \alpha,\beta \text{ học được}
$$

Token càng bất định $\Rightarrow$ biên độ càng bị nén $\Rightarrow$ cross-attention của
decoder tự nhiên bớt tin vùng bịa. ~10 dòng trong `conditional_detr.py`, 2 scalar.

### 3.5. Đưa thẩm mỹ vào quyết định bố cục (aesthetic-conditioned decoder)

Token vào decoder mang cả thị giác lẫn thẩm mỹ:

$$
u_i = \mathrm{Conv}_{1\times1}\big([\, \tilde{z}_i \,;\, a_i \,]\big)
$$

$\Rightarrow$ head confidence $H_{conf}$ quyết định "khung này đẹp không" dựa trực tiếp
trên đặc trưng thẩm mỹ, đúng mục tiêu bài toán.

### 3.6. Ranking loss (đóng góp phụ, tối ưu đúng metric)

$$
\mathcal{L}_{rank} = \sum_{(j,k):\, m_j > m_k + \delta} \max\big(0,\; \tau - (p_j - p_k)\big)
$$

$m$ = điểm MOS của GAICD; $\delta$ = ngưỡng cách biệt (khởi 0.5); $\tau$ = margin (khởi
0.1). Tiền lệ: GAIC (Zeng et al., TPAMI 2020).

### 3.7. Loss tổng — Q4

$$
\mathcal{L}^{Q4} = \mathcal{L}_{comp} + \mathcal{L}_{ext}^{AU} + \lambda_r \mathcal{L}_{rank}
$$

($\mathcal{L}_{comp}$ = bbox L1 + GIoU + Focal, giữ nguyên của UNIC; thẩm mỹ đã nằm
trong $\mathcal{L}_{ext}^{AU}$).

### 3.8. Depth — vai trò TRUNG THỰC (bạn intuit đúng: nó là mắt xích yếu nhất)

Bạn nói thêm depth thấy "miễn cưỡng" — **tôi đồng ý depth là trụ yếu nhất** trong 3 tín
hiệu cho bài toán 2D này. Lý do: vùng *ngoài biên* thì depth cũng không biết (ngoài tầm
nhìn). Nên depth **không** nên là trụ chính. Vai trò đúng, khiêm tốn và tính được của nó:

1. **Cải thiện mã hoá vùng NHÌN THẤY**: fuse depth feature vào $h_{init}$ trước Encoder
   $\Rightarrow$ $\mathcal{Z}_{vis}$ mang cấu trúc hình học $\Rightarrow$ nền ngoại suy tốt hơn.
   $$ h^{fused} = h_{init} + \mathrm{Conv}_{1\times1}(E_d(D)) $$
   với $D$ = depth map (Depth Anything V2 Small, frozen, precompute), $E_d$ = encoder nhẹ.
2. **Prior trơn ở biên** (depth-consistency, chính là L-B trong advisor-directions):
   $$ \mathcal{L}_{depth} = \sum_{i \in \partial} \big\| \nabla \hat{d}_i \big\|_1 $$
   phạt depth ước lượng của vùng ngoại suy sát biên $\partial$ nếu nhảy bậc so với biên.

$\Rightarrow$ Depth vào **Q1 như MỘT ablation/thành phần phụ**, không phải trụ Q4. Đây là
đánh giá trung thực, không cố nhồi cho đủ.

---

## 4. Phân tách Q4 vs Q1 (câu hỏi chính của bạn)

### 4.1. Q4 (hội nghị / Scopus) — "một ý tưởng, hai cơ chế khoá nhau"

**Nội dung:** Aesthetic-Uncertainty Feature Extrapolation — mục 3.3–3.7.
- Trụ 1: ngoại suy **đặc trưng thẩm mỹ** (distill từ teacher công khai) thay vì đặc trưng thô.
- Trụ 2: **độ bất định hiệu chỉnh** (heteroscedastic) + gating.
- Phụ: ranking loss.
- Thực nghiệm: GAICD (ablation: baseline / +aes / +unc / +cả hai / +rank) + test chéo FLMS
  + hình định tính (heatmap $s_i$ chồng lên vùng ngoài biên — "ăn tiền").

**Vì sao đủ Q4:** không còn là "một loss lẻ" — mà là một câu chuyện hoàn chỉnh giải đúng
failure case tác giả tự nhận, hai cơ chế bổ trợ, có ablation. Ngân sách: **~$40–45**
(theo `034-independent-proposal.md`).

### 4.2. Q1 (TIP / TCSVT) — novelty Ở TẦNG MODULE + framework inference

Đây là chỗ trả lời "tại sao Q1": **thay hẳn QEM bằng một module mới** = novelty kiến trúc.

**(a) Module mới — AUFE-Field thay QEM.** Định nghĩa lại ngoại suy thành *dự đoán một
trường có cấu trúc* $(z_i, a_i, s_i)$ trên lưới ngoài biên, có nền depth (mục 3.8).
Hai mức thực hiện, chọn theo khẩu vị rủi ro:

| Mức | Cơ chế | Novelty | Rủi ro |
|---|---|---|---|
| **AUFE-safe** | Giữ khung QEM (ResBlock+DeformConv) + 3 head + depth fuse | Trung bình (redesign nhẹ) | Thấp |
| **AUFE-GS** | Thay QEM bằng **2D Gaussian Splatting**: mỗi patch nhìn thấy → 1 Gaussian 2D $(\mu, \Sigma, \alpha)$ mang $(z, a, s)$; splat khả vi ra ngoài biên | Cao (module hoàn toàn mới) | Trung-cao |

**AUFE-GS — cơ sở toán, không cần 3D render:** dựa trên GaussianImage (Zhang et al.,
ECCV 2024) — ảnh biểu diễn bằng Gaussian 2D trên mặt phẳng ảnh, rasterize khả vi thuần
PyTorch, **không pose, không 3D**. Đặc trưng tại vị trí ngoài biên $p$:

$$
F(p) = \sum_{g} w_g(p)\, \phi_g, \qquad w_g(p) = \alpha_g \exp\!\Big(-\tfrac{1}{2}(p-\mu_g)^\top \Sigma_g^{-1} (p-\mu_g)\Big)
$$

với $\phi_g = (z_g, a_g, s_g)$ là "tải trọng" của Gaussian $g$ (từ patch nhìn thấy). Vì
đuôi Gaussian trải vô hạn, các patch biên **tự nhiên lan** đặc trưng ra ngoài $\Rightarrow$
đây chính là **cơ chế ngoại suy có nền hình học tường minh**, thay cho noise-MLP mù của
QEM. Depth khởi tạo $\Sigma_g$ (patch xa → Gaussian trải rộng hơn) $\Rightarrow$ C3 của
git có chỗ đứng thật.

**(b) Framework inference — Uncertainty-guided active multi-step.** Tái dùng model đã
train, biến multi-step thụ động của UNIC thành chính sách thăm dò. Với ứng viên góc nhìn
kế tiếp $v$:

$$
\mathcal{A}(v) = \underbrace{\hat{q}(v)}_{\text{chất lượng/thẩm mỹ kỳ vọng}} + \beta \underbrace{\bar{u}(v)}_{\text{lượng tin thu được} = \text{mean }s_i \text{ vùng mới lộ}}
$$

chọn $v^\* = \arg\max_v \mathcal{A}(v)$. Đây là dạng acquisition kiểu UCB (explore–exploit)
trong active perception / Bayesian optimization — **có nền lý thuyết**, không bịa. $\beta$
điều tiết khai thác vs thăm dò.

**Vì sao (a)+(b) đủ Q1:** (i) module mới thật (không chỉ thêm loss) — đúng cái bạn thấy
thiếu; (ii) framework inference có lý thuyết; (iii) độ rộng thực nghiệm journal đòi hỏi
(pretrain CPC, thêm FCDB, ablation từng thành phần, phân tích trường bất định). Đây là
"reformulation of feature extrapolation", không phải "one trick".

### 4.3. Mạch logic Q4 → Q1 (tái dùng, không làm lại)

```
Q4: aesthetic + uncertainty trên khung QEM sẵn có   (rẻ, chắc, ~$45)
        │  giữ nguyên 3 head + loss, chỉ thay lõi module
        ▼
Q1(a): thay QEM → AUFE-Field (safe hoặc GS) + depth  (novelty module)
        │  tái dùng model đã train
        ▼
Q1(b): dùng s_i cho active multi-step               (novelty framework, tốn suy luận > GPU)
```

Q4 là **tập con** của Q1 — làm Q4 xong không vứt đi gì, chỉ nâng lõi module + mở rộng thực
nghiệm. Đó là lý do lộ trình *doable*, không phải hai dự án rời.

---

## 5. Bảng rủi ro trung thực (không tô hồng)

| Thành phần | Khả thi tính toán | Rủi ro nghiên cứu | Ghi chú thẳng |
|---|---|---|---|
| Uncertainty (heteroscedastic) | Cao | Thấp | Kỹ thuật đã kiểm chứng; lo $s_i$ phát nổ → theo dõi trong pilot |
| Aesthetic distillation | Cao (nếu có teacher) | Trung bình | **Rủi ro chính: VEN có thể không public** → phải xác minh teacher thay thế trước |
| Depth | Cao | Trung-cao (có thể vô ích) | Bạn intuit đúng — trụ yếu nhất; để làm ablation, đừng làm trụ |
| AUFE-safe module | Cao | Trung bình | Redesign QEM giữ backbone conv |
| AUFE-GS module | Trung bình | **Cao** | 2D GS khả thi (GaussianImage) nhưng chưa chắc thắng DeformConv — chỉ làm khi Q4 đã có số |
| Active multi-step | Cao | Trung bình | Cần môi trường multi-step của UNIC chạy được; tái dùng model |

**Nguyên tắc một-phát-ăn-ngay:** Q4 chỉ dùng 2 thành phần rủi ro thấp-trung (aesthetic +
uncertainty). Depth và GS-module để dành Q1, **chỉ đụng sau khi Q4 có baseline + số dương**.

---

## 6. Việc phải xác minh TRƯỚC khi code (không được bỏ qua)

1. **Teacher thẩm mỹ nào tải được?** VEN (008) → nếu không public, chốt NIMA hoặc LAION
   aesthetic. Không có teacher thì trụ aesthetic sụp.
2. **Related-work scan**: đã có ai làm "uncertainty-aware / aesthetic-aware feature
   extrapolation cho image composition" chưa? Làm trước khi viết (sau khi có số).
3. **GAICD có sẵn MOS per-crop** để làm ranking loss? (Có theo tài liệu, nhưng verify
   format annotation thật trong dataloader.)
4. **Format $A_{out}$**: teacher xuất feature map độ phân giải nào, align với lưới token
   ngoại suy ra sao — quyết định trước khi precompute.

## Thuật ngữ (Glossary)

| English | Tiếng Việt | Giải thích ngắn |
|---|---|---|
| aesthetic distillation | chưng cất thẩm mỹ | Dạy học trò bắt chước đặc trưng thẩm mỹ của một teacher đã huấn luyện |
| heteroscedastic loss | loss dị phương sai | Mỗi vị trí có độ bất định riêng, model dự đoán cả giá trị lẫn độ bất định |
| reliability gating | cổng tin cậy | Nén biên độ token kém tin cậy trước khi vào decoder |
| 2D Gaussian Splatting | splatting Gaussian 2D | Biểu diễn ảnh/đặc trưng bằng Gaussian trên mặt phẳng ảnh, rasterize khả vi, không cần pose 3D |
| acquisition function | hàm thu nhận | Điểm số chọn hành động quan sát tiếp theo (khai thác + thăm dò) trong active perception/BO |
| structured field | trường có cấu trúc | Mỗi vị trí không gian mang nhiều đại lượng (thị giác, thẩm mỹ, bất định) thay vì một |
