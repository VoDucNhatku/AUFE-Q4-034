# 034 — Kế hoạch thiết kế slide (báo cáo với thầy)

- Paper id: 034 · AUFE-Q4 · Worker: gobal-orchestrator · Ngày: 2026-07-25
- Bám đúng outline trên bảng: ① Introduction (Context & Background → Problem → Main
  Contribution) · ② Related Work · ③ Main Contribution · ④ Experiment Results · ⑤ Conclusion
- **Tổng: 19 slide chính + 6 slide dự phòng (backup)** — mục tiêu **18–20 phút** trình bày,
  còn lại để hỏi đáp.
- Mọi số trong kế hoạch này lấy từ `paper/main.tex` và `notes/034-q4-results.md`. Không có
  số nào bịa. Hình lấy sẵn từ `paper/figures/`.
- Chuẩn bị hỏi đáp: dùng `notes/on-tap-van-dap-aufe-q4.md` (đã có 11 mục + kịch bản câu khó).

---

## Phân bổ thời lượng

| Phần | Slide | Thời lượng | Ghi chú |
|---|---|---|---|
| Mở đầu | 1 | 0:30 | |
| ① Introduction | 2–5 | 4:00 | Phần bán ý tưởng — đầu tư nhất |
| ② Related Work | 6–7 | 2:00 | Nhanh, đừng sa đà |
| ③ Main Contribution | 8–12 | 6:00 | Trọng tâm kỹ thuật |
| ④ Experiment Results | 13–17 | 5:30 | |
| ⑤ Conclusion | 18–19 | 1:30 | |
| **Tổng** | **19** | **~19:30** | |

---

## Slide 1 — Trang bìa

- Tên đề tài (rút gọn từ title 3 vế của paper):
  **"Aesthetic- and Uncertainty-Aware Feature Extrapolation for Unbounded Image Cropping"**
- Dòng phụ: *Mở rộng UNIC ở mức training recipe · Ablation 5 nhánh trên GAICD*
- Tên · lớp · GVHD · ngày
- Góc dưới: `paper 034 · claims-ledger C-005 · tier T1 · band Scopus/Q4`
  → để thầy thấy ngay mình **tự chấm mức đóng góp**, không thổi phồng

---

# ① INTRODUCTION (slide 2–5)

## Slide 2 — Context: bài toán cắt ảnh và giới hạn của nó

- **Trái:** 1 ảnh minh hoạ crop truyền thống (khung nằm *bên trong* ảnh)
- **Phải:** 1 ảnh cùng cảnh nhưng khung *vượt ra ngoài* biên
- 3 gạch đầu dòng:
  - Cắt ảnh (image cropping) = chọn khung có bố cục đẹp nhất
  - Hệ thống hiện nay **chỉ cắt vào trong** — mù trước lỗi khung phổ biến nhất:
    **chủ thể bị cắt cụt ở biên**
  - Muốn sửa lỗi đó thì khung phải **nới ra ngoài** ảnh gốc → *unbounded image cropping*
- Câu chốt: *"Ảnh không xấu vì cắt sai, mà vì máy ảnh đã dừng quá sớm."*

## Slide 3 — Background: UNIC làm được điều đó bằng cách nào

- **Dùng lại nửa trên của Fig. 1** (`paper/main.pdf` trang 2) — chỉ hàng: ảnh vào →
  extractor → **FEM** → decoder → crop
- Giải thích 3 ý, mỗi ý 1 dòng:
  - `extractor` mã hoá ảnh thành **bản đồ token**
  - **FEM** (Feature Extrapolation Module, 6 transformer block) đệm thêm **vành 20% mỗi
    cạnh** rồi *tưởng tượng* đặc trưng cho vùng chưa từng thấy → $z_i$
  - Nhánh **EMA** mã hoá ảnh **chưa cắt** → làm ground truth ảo $z_i^{out}$, nên
    **không cần người gán nhãn** vùng ngoài biên
- Công thức $\mathcal{L}_{extra}$ (smooth-$\ell_1$) — chỉ chiếu, không giảng sâu
- ⚠️ Nhớ gọi **FEM**, đừng gọi "neck" (neck là tên biến trong code)

## Slide 4 — Problem: điểm yếu mà đề tài nhắm vào

- **Hình đối chiếu 2 ô** (tự cắt từ ảnh test):
  - ô trái: biên là **bầu trời phẳng** → dễ tưởng tượng
  - ô phải: biên là **vật thể bị cắt cụt, nhiều cấu trúc** → khó tưởng tượng
- Vấn đề, in đậm 1 câu: **UNIC đối xử hai vùng này y hệt nhau.**
  - Loss ngoại suy phạt **cùng trọng số**
  - Decoder **tin tưởng như nhau** khi chấm điểm khung
- Đối chiếu trực giác: *"Người biên tập ảnh không làm vậy — họ biết chỗ nào mình đoán chắc,
  chỗ nào đoán bừa."*
- Câu chốt: **"Bài toán là *uniform in confidence* — thiếu khái niệm độ tin cậy theo vị trí."**

## Slide 5 — Main Contribution (bản teaser) + 3 câu hỏi nghiên cứu

- **Trên:** 3 câu hỏi nghiên cứu (đúng như Introduction của paper)
  1. **Aesthetic prior** theo vị trí, chưng cất từ mô hình chấm thẩm mỹ đóng băng — có cải
     thiện bố cục trên canvas mở rộng không?
  2. Mô hình hoá **độ bất định ngoại suy theo vị trí** rồi **gate** đầu vào decoder — có cho
     crop tốt hơn không?
  3. **Ranking loss** trên điểm MOS của người — có biến đặc trưng tốt hơn thành **thứ tự
     crop** tốt hơn không (thứ mà benchmark thực sự đo)?
- **Dưới:** AUFE = 2 head nhỏ + 1 gate + 1 số hạng loss, tại **đúng một điểm chèn**
- Nhấn: **không đụng extractor, không đụng decoder** → mọi cải thiện quy được về tín hiệu
  thêm vào, không phải do tăng dung lượng mô hình

---

# ② RELATED WORK (slide 6–7)

## Slide 6 — Bốn nhóm công trình liên quan

Trình bày dạng **bảng 4 dòng**, mỗi dòng 1 câu — tuyệt đối không liệt kê tuần tự kiểu
"A làm X, B làm Y":

| Nhóm | Công trình | Ta thừa kế / khác gì |
|---|---|---|
| Cắt ảnh & bố cục | GAIC (Zeng, TPAMI 2020) · UNIC (2023) | GAICD + metric $\mathrm{Acc}_{K/N}$; UNIC là **baseline ta xây trên** |
| Bất định trong dự đoán dày đặc | Kendall & Gal 2017 | Mượn **nguyên dạng** heteroscedastic NLL, nhưng áp lên **residual ngoại suy đặc trưng** — chỗ nó chưa từng được thiết kế cho |
| Thẩm mỹ & chưng cất | CLIP (Radford 2021) · LAION-Aesthetics | Không chấm điểm crop đã xong, mà chưng cất **kích hoạt trung gian theo từng patch** |
| Backbone phát hiện | DETR · Conditional DETR | **Thừa kế nguyên vẹn** từ UNIC, không sửa |

## Slide 7 — Ta đứng ở đâu

- 1 sơ đồ Venn / 3 khối đơn giản: `UNIC (ngoại suy)` ∩ `Uncertainty` ∩ `Aesthetic`
- Khoảng trống: **chưa ai gắn độ tin cậy theo vị trí vào chính bước ngoại suy đặc trưng**
- Nói thẳng mức đóng góp (**đừng để thầy phải hỏi**):
  > "Đây là đóng góp mức **recipe (T1)** — thêm loss, thêm head, không đổi kiến trúc. Em
  > định vị nó ở dải **hội nghị/Scopus-Q4**, không phải Q1."

---

# ③ MAIN CONTRIBUTION (slide 8–12)

## Slide 8 — Toàn cảnh pipeline ⭐ *slide quan trọng nhất*

- **Chiếu nguyên Fig. 1** (`paper/main.pdf` trang 2, full width)
- Cách nói: **3 tầng, đi từ trên xuống**
  1. Hàng trên: cả luồng — mọi hộp **xám** là UNIC không đổi, **đúng một hộp cam** là phần
     của em → "em chỉ đụng một chỗ"
  2. Khối zoom giữa: bên trong AUFE — **chỉ token vành** đi qua 2 head → gate → fuse; lưới
     thứ 2 cho thấy vành bị ghi đè thành $u_i$; **token nhìn thấy đi thẳng xuống decoder**
  3. Hàng dưới nét đứt: chỉ có lúc train — mũi tên **đỏ** cho thấy loss đọc **$z_i$ thô**,
     không đọc $u_i$ đã gate
- Nếu thầy hỏi *"vì sao loss phải đọc $z_i$ thô?"* → vì nếu đọc $u_i$ thì `fuse` có thể **co
  đầu ra lại** để hạ loss một cách giả tạo. Trong code hai tensor tách riêng.

## Slide 9 — Nhánh thẩm mỹ $a_i$

- Công thức: $a_i = H_{aes}(z_i) \in \mathbb{R}^{32}$ — **1 lớp linear**, 256→32
- Sơ đồ teacher (4 bước, dạng chuỗi mũi tên):
  ảnh → CLIP ViT-L/14 → head LAION `sac+logos+ava1-l14-linearMSE` → **kích hoạt 64-d ở lớp
  trung gian** → PCA 64→32 → lưới **16×16** lưu `.npy`
- 2 điểm phải nói:
  - Teacher **đóng băng, tính offline một lần** → lúc train chỉ đọc file, **chi phí mỗi bước
    không đổi**
  - Nhánh EMA **không tham gia** vào target này
- ⚠️ **Tự khai rủi ro trước khi bị hỏi:** dùng mô hình chấm **toàn ảnh** ở mức **từng patch**
  là **off-distribution** → đây là lý do tồn tại nhánh ablation **Aes-only**, để đo xem tín
  hiệu có ích thật không. Nhãn: *[design — cần thực nghiệm]*

## Slide 10 — Nhánh bất định $s_i$ + gate

- Công thức 1 — loss:
  $\mathcal{L}_{ext}^{AU} = \frac{1}{N}\sum_i [\,e^{-s_i} r_i + s_i\,]$ *[cited: Kendall & Gal]*
- Công thức 2 — residual: $r_i = \mathrm{smooth}\text{-}\ell_1(z_i, \mathrm{sg}(z_i^{out})) + \lambda_a\,\mathrm{smooth}\text{-}\ell_1(a_i, a_i^{out})$
- Công thức 3 — gate: $\tilde z_i = z_i \cdot \sigma(\alpha(-s_i)+\beta)$ *[design]*
- **Cơ chế tự cân bằng** (vẽ mũi tên 2 chiều):
  - $r_i$ lớn → head nâng $s_i$ → trọng số $e^{-s_i}$ nhỏ lại
  - Số hạng $+s_i$ chặn không cho $s_i$ phồng vô hạn
- **Điểm dừng** *[derived]* — nên viết ra bảng, thầy hay hỏi:
  $\partial\mathcal{L}/\partial s_i = -e^{-s_i}r_i + 1 = 0 \Rightarrow s_i^\star = \log r_i$
  → head hội tụ về **log của residual thật** = ước lượng sai số ngoại suy **không cần nhãn**
- Kết: chính đại lượng đó điều khiển gate → decoder tự động **bớt tin** vùng tưởng tượng kém

## Slide 11 — Ranking loss + tổng loss

- Vì sao cần: metric của benchmark đo **thứ tự** crop, không đo giá trị tuyệt đối
- Tập cặp: $\mathcal{P} = \{(j,k) : m_j > m_k + \delta\}$, $\delta = 0.5$
- Hinge: $\mathcal{L}_{rank} = \frac{1}{|\mathcal{P}|}\sum \max(0, \tau - (p_j - p_k))$, $\tau = 0.1$
- **Tách bạch 2 hằng số** (đây là chỗ dễ bị hỏi vặn):
  - $\delta$ = ngưỡng **chọn cặp** → cặp MOS gần nhau (nhãn không đáng tin) **không sinh gradient**
  - $\tau$ = **biên** → chỉ cần $p_j$ hơn $p_k$ đúng $\tau$ là hết phạt
  - ⇒ loss ràng buộc **thứ tự**, không ràng buộc giá trị
- $p_j$ **không phải output mới**: là sigmoid của logit phân loại sẵn có, của query có GIoU
  lớn nhất với crop $j$ → **0 tham số thêm**
- Tổng: $\mathcal{L} = \mathcal{L}_{comp} + \mathcal{L}_{ext}^{AU} + \lambda_r\,\mathcal{L}_{rank}$

## Slide 12 — Safety by construction (identity init) ⭐ *slide dễ bị bắt lỗi nhất*

- Chiếu **Algorithm 1** hoặc chỉ dòng 1 của nó
- Khởi tạo: $H_{unc} \to 0$ (nên $s_i \equiv 0$) · `fuse` $\to [I \mid 0]$ · gate bias $\beta \to 4$
- **PHÁT BIỂU ĐÚNG — học thuộc, đừng nói "trùng từng bit":**
  > "Mọi run **khởi tạo từ cùng một bộ trọng số**. Nhánh thẩm mỹ giữ input decoder **y hệt**
  > baseline. Nhánh bất định làm token vành **co đúng một hằng số $\sigma(4) = 0{,}982$**, tức
  > **1,8%** — và đó là **bất lợi**, không phải lợi thế. Nên chênh lệch đo được về sau đến từ
  > **quá trình học**, không phải từ khởi tạo."
- Nếu thầy vặn *"vậy 1,8% có phải nguyên nhân của cải thiện không?"* → **có phản chứng sẵn
  trong bảng:** **Aes-only không có gate**, bước 0 forward pass đúng bằng baseline, mà vẫn
  giảm `loss_bbox` 0,0848 → 0,0755 (**−11%**). Vậy 1,8% không phải nguồn của gain.
- Nói thêm 1 câu ghi điểm: *"Bản thảo trước em viết là 'bit-for-bit'; em tự chạy kiểm tra
  bằng số, phát hiện sai và đã sửa lại trong paper."*

---

# ④ EXPERIMENT RESULTS (slide 13–17)

## Slide 13 — Setup + ma trận ablation

- **Dữ liệu:** GAICD, tập con **init-view: 1.939 train / 349 test**
  → tự khai ngay: đây là **ràng buộc của loader upstream**, không phải em lọc
- **Cấu hình:** DETR-R50 khởi tạo từ checkpoint công khai · **40 epoch** · **1× A10G** ·
  batch hiệu dụng **8** (2 × tích luỹ gradient 4) · LR nhóm AUFE = **0,1×**
- **Bảng ablation** (ablation là **công tắc**, không phải 5 cài đặt khác nhau):

| Run | aes | unc | rank | Tên trong bài |
|---|---|---|---|---|
| R0 | – | – | – | Baseline |
| R1 | ✓ | – | – | Aes-only |
| R2 | – | ✓ | – | Unc-only |
| R3 | ✓ | ✓ | – | **AUFE** (đề xuất) |
| R4 | ✓ | ✓ | ✓ | AUFE+Rank ($\lambda_r = 0{,}1$) |

## Slide 14 — Sửa nhận dạng metric ⭐ *câu chuyện ghi điểm nhất*

Slide này chứng minh **đọc code đến tận gốc**, thầy rất thích.

- Code UNIC gốc báo 4 field tên `class_error`, `class_error_{85,75,70}`
- Chiếu **đúng 2 dòng code**:
  - `conditional_detr.py:241` → `# TODO this should probably be a separate loss, not hacked in this one here`
  - `util/misc.py:467,472` → `topk(prob, 1)` (K=1) và `topk(scores, 5)` (N=5), rồi `total/349`
- Kết luận: **4 field đó KHÔNG phải class error.** Chúng đúng là
  $\mathrm{Acc}_{1/5}$ và $\mathrm{Acc}_{1/10}$ — **accuracy, CAO HƠN = TỐT HƠN**
- Hệ quả: bản phân tích trước của em đọc ngược chiều nên **báo nhầm có trade-off**. Đọc đúng
  thì **không có trade-off nào cả**.
- Câu chốt: *"Số liệu không đổi một chữ nào — chỉ tên cột và chiều đọc được sửa."*

## Slide 15 — Kết quả chính ⭐

- **Chiếu Table I** (`paper/main.pdf`) + **Fig. 2** (2 biểu đồ cột) cạnh nhau

| Cấu hình | Acc₁/₅ .90 ↑ | Acc₁/₅ .85 ↑ | Acc₁/₁₀ .90 ↑ | Acc₁/₁₀ .85 ↑ | bbox ↓ | giou ↓ |
|---|---|---|---|---|---|---|
| Baseline | 18.91 | 47.85 | 25.79 | 59.60 | 0.0848 | 0.0463 |
| Aes-only | 18.34 | 54.15 | 26.65 | 67.34 | 0.0755 | 0.0417 |
| Unc-only | 19.77 | 51.86 | 27.22 | 65.04 | 0.0784 | 0.0434 |
| **AUFE** | **21.49** | **56.45** | **29.51** | **71.92** | **0.0740** | **0.0406** |
| AUFE+Rank | 20.92 | 50.14 | 28.08 | 62.46 | 0.0765 | 0.0428 |

- 3 phát hiện, mỗi cái 1 dòng:
  1. **Định vị hộp cải thiện ở MỌI biến thể** — AUFE tốt nhất: **−12,7%** bbox, **−12,3%** GIoU
  2. **AUFE thắng baseline ở cả 6/6 metric** — không có đánh đổi
  3. Aes-only chỉ hụt **1 trong 6 cột**, chênh **0,57 điểm** → 1 seed, nằm trong nhiễu,
     **không kết luận là kém thật**
- ⚠️ Tự khai: **không so total loss giữa run bật/tắt uncertainty** (khác thang đo)

## Slide 16 — Vì sao loss âm (và vì sao đó không phải lỗi)

- Số thật: total loss cuối — Unc-only **≈ −3,08** · AUFE **≈ −2,55** · AUFE+Rank **≈ −2,57**
  · Baseline **≈ +1,03**
- Giải thích, không né:
  - $e^{-s}r + s$ âm khi $r < -s\,e^{s}$
  - Tại điểm dừng, giá trị số hạng $= 1 + \log r$, **âm khi $r < e^{-1} \approx 0{,}368$**
  - Run của em có $r \approx 5\times10^{-2}$ → nằm sâu trong vùng đó
- Kết: **loss âm = phần lớn vị trí biên có residual nhỏ, và head đã học được để nói ra điều
  đó.** Không phải phân kỳ.
- Câu chốt: *"Đây là tính chất của hàm mục tiêu, không phải triệu chứng hỏng."*

## Slide 17 — Định tính + tự khai hạn chế

Chia 3 cột:

1. **Fig. 3 — heatmap $s_i$**: vành biên tô theo $s_i$, khung đỏ = crop top-1.
   Số kiểm chứng được: **18/20 ảnh** có crop vượt ít nhất một biên, xa nhất **14,3% canvas**
   (đúng bằng toàn bộ bề rộng vành). $s_i$ lớn ở biên **nhiều cấu trúc**, nhỏ ở **trời/nước phẳng**.
   → khai rõ: **quan sát định tính, KHÔNG phải phép đo**
2. **Table II — IoU trung bình với GT**: 5 biến thể **hoà nhau** (toàn dải chênh 0,0081;
   AUFE hơn baseline 0,0008 = nhiễu). **Chủ động nói ra**, đừng giấu.
3. **Fig. 4 — 5 ảnh bất đồng nhất trong 349**: tiêu chí chọn **mù với việc run nào đúng**.
   Kết quả **không run nào áp đảo**; AUFE+Rank thắng 2 hàng nhưng tụt IoU 0,30 ở 1 hàng.
   → *"Em cố tình chọn hình khó nhất, không phải hình đẹp nhất."*

---

# ⑤ CONCLUSION (slide 18–19)

## Slide 18 — Kết luận + hạn chế tự khai

- **Làm được gì** (3 dòng):
  - 2 head + 1 gate + 1 ranking term tại 1 điểm chèn → cải thiện định vị **nhất quán** (−12,7% / −12,3%)
  - Sửa được lỗi đọc ngược metric → **không có trade-off** như bản trước báo
  - Head bất định hội tụ về ước lượng sai số ngoại suy **không cần nhãn**
- **Hạn chế — nói trước, đừng để bị bắt** (4 dòng):
  - **1 seed / cấu hình**, không có khoảng tin cậy
  - Chỉ 1 dataset (**chưa có FLMS**)
  - Dùng **tập con init-view**, chưa đối chiếu phân phối MOS với GAICD đầy đủ
  - Teacher thẩm mỹ dùng **off-distribution** ở mức patch

## Slide 19 — Hướng tiếp theo

Tách **rõ ràng 2 loại** (đây là điểm thầy hay chấm):

| | Nội dung | Có nâng tier không? |
|---|---|---|
| **Mở rộng bằng chứng** | ≥3 seed + kiểm định ý nghĩa · thêm FLMS · chạy GAICD đầy đủ · đo định lượng tương quan $s_i$ ↔ độ giàu cấu trúc | **Không** — làm claim hiện tại **chắc hơn**, không đổi bản chất |
| **Đổi về chất** | Làm **chính bộ ngoại suy** biết bất định ($s_i$ quyết định *cách tưởng tượng* biên, không chỉ *mức tin* sau đó) · thay teacher bằng loại huấn luyện **native theo patch** | **Có** — đây mới là câu hỏi kiến trúc |

- Câu kết: *"Bài này dừng ở mức recipe và em khai đúng như vậy. Muốn lên mức cao hơn thì phải
  làm nhóm thứ hai, không phải chồng thêm trick vào nhóm thứ nhất."*

---

# SLIDE DỰ PHÒNG (backup — để cuối, dùng khi bị hỏi)

| # | Nội dung | Dùng khi thầy hỏi |
|---|---|---|
| B1 | Cây thư mục `UNIC_Q4/` + vai trò 9 file | *"Code em nằm đâu?"* (thầy hay hỏi đầu tiên) |
| B2 | 5 test CPU (T1–T5), nhất là **T2**: $\lambda_a{=}0, s{=}0$ → loss trùng upstream, sai khác `<1e-6` | *"Sao chứng minh không phá baseline?"* |
| B3 | So với số UNIC gốc (23.2/59.0/32.7/72.8) — **khác data, khác schedule, KHÔNG so được** | *"Sao thấp hơn paper gốc?"* |
| B4 | Bảng provenance công thức: `[cited]` / `[derived]` / `[design]` | Thầy chỉ vào một công thức bất kỳ |
| B5 | Cơ chế chống mất checkpoint: 1 epoch/subprocess + commit volume + sha256 · đã sống sót preempt thật ở R1/R2/R4 | *"Chạy trên gì? Mất điện thì sao?"* |
| B6 | Vì sao R4 (thêm rank) **không** thắng R3 | *"R3 tốt nhất rồi thì R4 để làm gì?"* |

---

## Nguyên tắc thiết kế xuyên suốt

1. **Mỗi slide một ý.** Slide 8, 14, 15 là 3 slide quyết định — dành thời gian nhất.
2. **Tự khai hạn chế trước khi bị hỏi.** Slide 9, 12, 15, 17, 18 đều có mục tự khai. Bị bắt
   một lỗi giấu đi đắt hơn nhiều so với chủ động nói ra.
3. **Không dùng chữ "SOTA", "vượt trội", "Q1".** Mức đóng góp đã chốt: **T1 · Scopus/Q4**.
4. **Mọi số phải chỉ được nguồn.** Nếu thầy hỏi "số này ở đâu ra" → `notes/034-q4-results.md`.
5. **Gọi đúng tên:** **FEM** (không phải "neck"), **$\mathrm{Acc}_{K/N}$** (không phải
   "class error"), **$\mathcal{L}$** (không phải "$\mathcal{L}^{Q4}$").

## Thuật ngữ (Glossary)

| English | Tiếng Việt | Giải thích ngắn |
|---|---|---|
| unbounded cropping | cắt ảnh không giới hạn | Khung đề xuất được phép vượt ra ngoài biên ảnh gốc |
| FEM (feature extrapolation module) | mô-đun ngoại suy đặc trưng | 6 transformer block, điền đặc trưng cho vành 20% |
| heteroscedastic NLL | NLL phương sai thay đổi | $e^{-s}r + s$; cho phép loss âm hợp lệ |
| identity initialisation | khởi tạo đồng nhất | Khởi tạo sao cho module mới gần như không đổi hành vi ở bước 0 |
| ablation switch | công tắc ablation | 5 run chung một code path, chỉ bật/tắt cờ |
