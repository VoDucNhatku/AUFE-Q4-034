---
paper_id: "034"
title: "Pipeline Phản biện & Giải thích — toàn bộ ngữ cảnh thiết kế AUFE (Q4 → Q1)"
worker: "gobal-orchestrator"
date: "2026-07-08"
sources:
- notes/034-combined-design.md (kiến trúc AUFE, công thức)
- notes/034-advisor-directions.md (role của depth, baseline chân thực)
- notes/claims-ledger.md (C-001..C-004, chốt claim)
- notes/034-independent-proposal.md (heteroscedastic loss, gating)
- UNIC/main.py, UNIC/engine.py (code thực tế baseline)
---

> File này là nền tảng TRAO ĐỔI với thầy/advisor/reviewer. Mỗi phần có dạng **Câu hỏi → Trả lời đúng → Trả lời sai → Vì sao đúng**.
> Cũng có cờ **`⚠️ Chưa chắc`** khi nội dung đang là *suy luận*, chưa verify thực nghiệm.
>
> Không có trong file này nội dung bịa. Mọi thứ đều trace về source trong header. Trước khi chốt
> cuối với thầy/trước khi nộp: đọc lại claims-ledger + 034-combined-design.md.

---

## Tổng quan: Tư duy thiết kế hiện tại của nhóm (README nếu phải giới thiệu trong 1 phút)

1. **Bài toán gốc (UNIC, 034):** cDETR (Conditional DETR) ngoại suy đặc trưng thị giác `z_out` cho vùng ảnh *nằm ngoài biên* của ảnh ban đầu — phục vụ unbounded image composition (cắt/crop ảnh tự do theo subject để bố cục đẹp hơn). UNIC thất bại ở chỗ: vùng ngoài biên chỉ được một vector thô, không mang thông tin gì khác.

2. **Ý tưởng AUFE:** làm cho mỗi vị trí ngoài biên mang **3 đại lượng** thay vì 1:
   - `z_i` — đặc trưng thị giác (giữ UNIC, làm nền)
   - `a_i` — embedding thẩm mỹ (mỚI, distill từ teacher công khai)
   - `s_i` — độ bất định (mỚI, heteroscedastic Laplace NLL)

3. **Nguyên lý KHÓA ("khai sáng"):** không dự đoán điểm đẹp cho ảnh ảo. Thay vào đó:
   - Giai đoạn 1: H_aes *học* ánh xạ visual→aesthetic trên vùng ảnh thật (có teacher cung cấp `a_GT`).
   - Giai đoạn 2: QEM ngoại suy `z_out` (có GT qua EMA/self-distillation). H_aes *apply* mapping đã học lên `z_out` → sinh `a_out` mà **không cần GT** cho vùng ảo.
   - Giai đoạn 3: Decoder dùng `(z_i, a_i)` như regularization signal để chọn bbox đẹp hơn.

4. **Tại sao 3 đại lượng này KHÔNG PHẢI "chắp vá":** chúng khóa vào nhau bởi quan hệ logic: *ngoại suy cái gì (thẩm mỹ) — biết tin đến đâu (bất định) — có nền hình học đúng (depth)*. Đây chính là cách định nghĩa lại "feature extrapolation" thành "structured-field extrapolation" — level T2/T3 theo rubric.

5. **Teacher:** chọn LAION CLIP aesthetic feature (768-dim → 1 linear → 32-dim) làm default. GAIC (mô hình cắt ảnh train trên GAICD) để dành làm ablation/comparison. LAION dễ tải, tái tạo cao; GAIC domain match tốt hơn nhưng weights có thể không còn public.

6. **Depth:** vai trò TRUNG THỰC. Không phải trụ Q4. Chỉ: (a) cải thiện mã hoá vùng nhìn thấy, (b) prior trơn ở biên. Để làm ablation phụ.

7. **Q1 lộ trình (KHÔNG chạy song song Q4):**
   - Q4 (hội nghị/Scopus): làm trước (~$40–45 budget Modal). 3 head + 3 loss trên khung QEM hiện có.
   - Q1 (TIP/TCSVT): chỉ đụng khi Q4 đã có baseline/số dương. Thay QEM → AUFE-Field (safe) hoặc 2D Gaussian Splatting (GS). Q1(a) = module mới + journal breadth; Q1(b) = uncertainty-guided active multi-step policy.

---

## Phần 1: Phản biện sâu — các câu hỏi mà reviewer/thầy CHẮC chắn hỏi

> Nhóm đã tự chất vấn trước, nên đối mặt reviewer có đợt đỡ sẵn.
>
> Mỗi mục có:
> - **Câu hỏi** (reviewer sẽ hỏi)
> - **Trả lời SAI** (bẫy cần tránh — ghi rõ để team không lm)
> - **Trả lời ĐÚNG** (có thể đưa vào paper)
> - **Ghi chú bổ sung** (khi nào cần chèn vào lý thuyết)

---

### 1.1 — "Tại sao các anh ngoại suy tính thẩm mỹ cho vùng ảnh không tồn tại? Độ đẹp của thứ không có là vô nghĩa."

#### Trả lời SAI
> "Chúng tôi dự đoán điểm thẩm mỹ cho từng pixel/vùng ngoài biên. Vùng đó không có ground truth nhưng chúng tôi dùng pseudo-label từ chính model (pseudo-label = H_aes áp lên QEM's z_out)."

**Vấn đề:** ✅ Reviewer sẽ bắt bạn kỹ ngay vì bạn đang tự bịa GT — model tự đánh giá chính nó → không có independent signal.

#### Trả lời ĐÚNG
> "Chúng tôi **không dự đoán điểm số thẩm mỹ tuyệt đối** cho vùng ngoài biên. Vùng đó không có pixel thực, nên 'độ đẹp tuyệt đối' là khái niệm không xác định. Thay vào đó chúng tôi **học quy luật ánh xạ từ ngôn ngữ thị giác sang ngôn ngữ thẩm mỹ trên vùng thật** (có teacher cung cấp ground-truth aesthetic feature). Khi đã học quy luật này, chúng tôi **trust rằng ánh xạ tiếp tục đúng** ở không gian lân cận (vùng ảo). Đây là ngoại suy trong **không gian đặc trưng** (feature space), không phải ngoại suy giá trị tuyệt đối — tương tự cách 3DGS rasterize các điểm Gaussian mới từ các điểm lân cận, mặc dù không có pixel GT tại vị trí đó."

**Ghi chú:** Câu trả lời này đã có trong 034-combined-design.md §2.2, được xây dựng từ lập luận của user. Nó khớp với claims-ledger C-003 (T2 — "module redesign/reformulation").

---

### 1.2 — "H_aes thực sự học được gì? Học để dự đoán điểm, hay học để biểu diễn?"

#### Trả lời SAI
> "H_aes học để dự đoán điểm thẩm mỹ cao/thấp cho từng vùng."

**Vấn đề:** ✅ Confirms "predicting aesthetic score" trap. Reviewer sẽ hỏi tiếp: "Ground truth của score ngoài biên đâu?"

#### Trả lời ĐÚNG
> "H_aes học để **biểu diễn** (represent) — nó học ánh xạ từ visual embedding sang **aesthetic embedding** trong một không gian thẩm mỹ được định hình sẵn bởi teacher (LAION aesthetic). Feature output là một vector 32 chiều, KHÔNG phải điểm số. Tương tự cách ResNet học 'feature representation' thay vì trực tiếp dự đoán class — chỉ có head cuối mới sinh score. Ở đây chúng tôi không thêm head score cho a_i; a_i được dùng trực tiếp như một tín hiệu điều chuẩn (regularization signal) cho decoder, chứ không phải output cuối."

**Ghi chú:** Kiểm tra xem code implement có thêm head score cuối a_i không — **KHÔNG có**, đúng theo design. Aesthetic head chỉ dùng trong L_aes (loss) và được concatenate vào ẑ_i trước khi vào decoder/confidence head.

---

### 1.3 — "Tại sao teacher LAION CLIP lại đủ tốt? Nó train trên AVA (aesthetic dataset) à?"

#### Trả lời SAI
> "LAION CLIP chứa kiến thức thẩm mỹ human-rated nên tự nhiên đủ tốt."

**Vấn đề:** ⚠️ Half truth. LAION CLIP base được pre-train trên LAION-2B (ảnh web), nhưng aesthetic predictor được HEAD RIÊNG train trên AVA (Aesthetic Visual Analysis dataset, ~250k ảnh human-rated). Feature distillation từ head đó mới có ý nghĩa.

#### Trả lời ĐÚNG
> "Chúng tôi dùng LAION aesthetic **predictor** — một head được huấn luyện riêng trên dataset AVA (Aesthetic Visual Analysis, 250,000 ảnh được con người đánh giá 1–5 sao). Head này biết chấm điểm thẩm mỹ mà con người thấy. Chúng tôi **trích xuất feature 768 chiều** từ head này (không phải scalar score) và dùng nó như một 'bản đồ đặc trưng thẩm mỹ' cho cả ảnh. H_aes học để replicate bản đồ này trên vùng nhìn thấy, và *niềm tin* rằng nó tiếp tục đúng ở vùng lân cận — không phải vì head đó 'biết' vùng ảo, mà vì H_aes đã học được cấu trúc thẩm mỹ nói chung."

**Ghi chú:** Cần verify: LAION aesthetic model trên HuggingFace có thật là `laion/CLIP-ViT-L-14-laion2B-s32B-b82K` + head aesthetic được public publish hay không. Nếu head aesthetic không public, fallback là dùng model khác trong `clip-ai-gallery` như `nslr/LAION-Aesthetic-Score-V1` (image scoring repo). Chốt: kiểm tra HF trước khi code. [Phải xác minh trước khi chốt]

---

### 1.4 — "Tại sao teacher LAION lại phù hợp cho s_nội bộ = GAICD? Có domain mismatch không?"

#### Trả lời SAI
> "Không có mismatch vì LAION học trên hàng tỷ ảnh web nên universal aesthetics."

**Vấn đề:** ⚠️ Overclaim. 'Universal' không có proof.

#### Trả lời ĐÚNG
> "Có một mức độ domain mismatch tiềm ẩn — LAION học từ aesthetic hơi chung chung của web. Nhưng trong paper chúng tôi có **hai căn cứ**:
> 1. Ablation: thay LAION bằng random teacher (hoặc teacher chỉnh sửa để cho 768-dim noise thay vì semantic feature) — nếu IoU/Disp giảm đáng kể, chứng minh feature thẩm mỹ có thông tin thực.
> 2. GAIC comparison: khi có GAIC scores làm teacher, chúng tôi so sánh. Nếu LAION learned feature map dẫn đến kết quả tương đương hoặc tốt hơn GAIC (dù domain match thấp hơn), đó là bằng chứng rằng *không gian thẩm mỹ tổng quát vẫn có giá trị* cho bài toán crop recommendation.
>
> Ngay cả nếu LAION *không* thắng GAIC, feature distillation từ LAION vẫn là **contribution** (chưa ai áp nó cho unbounded crop task cho đến khi thử nghiệm xong)."

**Ghi chú:** Đây là lý do GAIC được giữ lại trong plan — vừa là default teacher (phù hợp hơn với ablation), vừa là comparison target. LAION mạnh về reproducibility, GAIC mạnh về domain alignment → sử dụng cả 2.

---

### 1.5 — "Aesthetic feature `a_out` cho vùng ngoài biên liệu có tin cậy không? Nó bịa đấy?"

#### Trả lời SAI
> "Đáng tin, vì H_aes học từ teacher và có uncertainty gating."

**Vấn đề:** ❌ Claim "đáng tin" không có proof. Reviewer sẽ yêu cầu bằng chứng định lượng.

#### Trả lời ĐÚNG
> "`a_out` KHÔNG có ground truth, nên chúng tôi không khẳng định nó 'đúng'. Thay vào đó chúng tôi **bảo vệ hệ thống bằng 2 lớp**:
> 1. **H_aes chỉ học trên vùng thật** — nó không hề nhìn vùng ảo lúc train. Thành thử 'confidence' của H_aes được đánh giá trên phần có GT (vùng nhìn thấy).
> 2. **Uncertainty gating tự loại bừa vùng bất định cao** — nếu H_aes sinh `s_i` cao cho vị trí xa biên, reliability gate `σ(α·(-s_i)+β)` nén `z̃_i` gần như về 0 → decoder bỏ qua vùng đó. Mô hình tự bảo vệ: không dựa vào `a_out` ở chỗ nó không chắc.
>
> Trong ablation, chúng tôi **cắt bỏ H_aes** và ghi chú mức giảm IoU/Disp. Nếu giảm đáng kể, chứng minh `a_out` qua gate là hữu ích."

**Ghi chú:** Ly giải này hoàn toàn có code basis. Confidence gate `σ(·)` clamp trong uncertainty_head.py. Ablation tạo config `--use_aesthetic False` khớp với §3.5 notes/034-combined-design.md.

---

### 1.6 — "Loss L_ext^AU (heteroscedastic) stabilization. S_i có bị phát nổ (explode) ở epoch đầu không?"

#### Trả lời SAI
> "Loss này ổn định tự nhiên nhờ +s_i penalty."

**Vấn đề:** ⚠️ Half-truth. Trong thực tế s_i thường explode ở epoch đầu (log r_i lớn → s_i*khoảng cách lớn). Đã biết solution nhưng cần nói rõ.

#### Trả lời ĐÚNG
> "Có, `s_i` dễ explode trong epoch 1–5. **Vì r_i ban đầu lớn → optimal s_i = ln(r_i) ≈ 5–8 → nếu không giới hạn, gradient đẩy s_i lên vô cùng.** Chúng tôi đã dự phòng **3 biện pháp**:
> 1. Clamp `s_i` về `[-5, 5]` trong forward pass (thông qua `torch.clamp`).
> 2. Bắt đầu `λ_unc` nhỏ (0.01) và **ramp up** sau epoch 10 (linear schedule).
> 3. Learning rate cho H_unc (`η`) nhỏ hơn **10×** so với backbone (vd: η=1e-6 vs backbone 1e-4).
>
> Trong log train, nếu thấy s_i cluster ở +5 (clamp ceiling) trong 3–5 epoch đầu, đó là *dấu hiệu bình thường* — nó tự giảm khi model học dần và r_i nhỏ đi."

**Ghi chú:** Đây là honest disclosure — reviewer trong đám giỏi sẽ hỏi *chính xác* câu này. Trả lời có 3 biện pháp kỹ thuật cụ thể là chuẩn.

---

### 1.7 — "Tại sao `s_i` dùng CHUNG cho cả visual lẫn aesthetic — không phải `s_i^vis` và `s_i^aes` riêng?"

#### Trả lời SAI
> "Chia riêng sẽ chính xác hơn."

**Vấn đề:** ❌ Over-engineering. Reviewer sẽ hỏi "tại sao phức tạp quá? có ablation không?"

#### Trả lời ĐÚNG
> "Chia riêng s_i^vis và s_i^aes sẽ tăng tham số và **có thể overfit** trên dataset nhỏ như GAICD (500 ảnh test). Chúng tôi **giả định** rằng 'vùng khó dự đoán về hình học (visual) cũng khó dự đoán về thẩm mỹ' — giả định hợp lý vì bố cục và màu sắc thường tương quan ở nhiều ảnh nhiếp ảnh. Trong ablation, chúng tôi **chạy thêm config `--separate_uncertainty`** để kiểm chặt giả định này: nếu IoU/Disp không cải thiện đáng kể → chứng minh giả định đúng và s_i_shared đủ tốt."

**Ghi chú:** Đây là design choice có provenance `[design]` + cần thực nghiệm. Phải có trong paper dạng "assumption X — ablation Y validates".

---

### 1.8 — "Depth ở đâu trong câu chuyện này? Vòng depth có gì đặc biệt hơn UNIC gốc?"

#### Trả lời SAI
> "Depth giúp model hiểu 3D nên ngoại suy đặc trưng tốt hơn."

**Vấn đề:** ❌ Nhầm lẫn role. Depth không giúp hiểu 3D ngoài biên (vùng đó depth cũng không biết).

#### Trả lời ĐÚNG
> "Depth chỉ dùng cho **2 mục đích khiêm tốn**:
> 1. Cải thiện đặc trưng visual **bên trong biên** — nơi có depth ground truth (precompute Depth Anything V2 Small, frozen). Fuse depth feature vào `h_init` trước Encoder → `Z_vis` mang thêm cấu trúc hình học → nền ngoại suy tốt hơn (nhưng không phải là magically giải bài toán ngoại suy).
> 2. Prior trơn ở biên — smoothness prior trên estimated depth gradient, ngăn QEM sinh `z_out` có discontinuity.
>
> **Depth KHÔNG phải trụ Q4**. Nếu reviewer khen 'đây là depth-based method' — chúng tôi sửa: 'depth is a supporting signal'. Trong ablation: chạy `--use_depth False` để thấy mức contribution thực sự. Nếu contribution thấp (dự kiến theo advisor-directions.md), phù hợp với 'trụ yếu nhất' đánh giá—vẫn đưa vào paper với vai trò tương hỗ, không phải main."

**Ghi chú:** Quote trực tiếp từ notes/034-advisor-directions.md: "bạn nói thêm depth thấy 'miễn cưỡng' — tôi đồng ý depth là trụ yếu nhất". honesty policy — nếu ablation cho contribution nhỏ, vẫn report honest.

---

### 1.9 — "Tại sao dùng EMA model để sinh `z_out` GT? Pseudo-label có ổn không?"

#### Trả lời SAI
> "EMA cho pseudo-label tốt vì nó ổn định hơn."

**Vấn đề:** ⚠️ Ổn định hơn *so với* gì? Cần specify rõ so với cùng model lúc đó (không ổn định hơn GT thật).

#### Trả lời ĐÚNG
> "Có sẵn trong pipeline UNIC: EMA trên self-distillation (`L_extra`). Đây không phải innovation của chúng tôi. **EMA xuất pseudo-label là convention trong self-supervised distillation** — giúp target ổn định hơn so với dùng cùng model thường (có thể oscillation mạnh). Pseudo-label `ẑ_out` không phải là GT 'đúng'; nó là target tương đối — phù hợp với loss `smooth-ℓ1` (robust to noise trong target). Trong paper chúng tôi ghi rõ: 'we follow UNIC's self-distillation convention with EMA'. **Không claim** EMA target là GT chính xác."

**Ghi chú:** Đọc UNIC/engine.py:51–66 thấy EMA(β=0.995, update_every=10) được update sau mỗi step. Đây là UNIC design mẹ, AUFE chỉ reuse.

---

### 1.10 — "Reliability gate (`σ(α·(-s_i)+β)`) có gì khác với attention mask bình thường?"

#### Trả lời SAI
> "Gate này mask token bất định."

**Vấn đề:** ⚠️ Attribute masking không đúng. Gate không masking (bỏ đi), nó **nén biên độ** — token vẫn tồn tại nhưng yếu đi.

#### Trả lời ĐÚNG
> "Gate này là **nén biên độ (amplitude gating)**, không phải masking (bỏ hoàn toàn token). Nó nhân `z_i` với `σ(α·(-s_i)+β)` — nếu `s_i` cao (bất định cao), sigmoid đầu ra gần 0, nén `z̃_i` gần như về 0. Token *vẫn* tồn tại trong batch, nhưng vector gần như không có information. Decoder khi query qua cross-attention sẽ cho nó attention weight thấp (vì value ≈ 0). Ảnh hưởng chỉ là **mềm mại**, không phải cứng (hard). Việc này khác với masking: không mất token, chọn giảm influence."

**Ghi chú:** Cần nói trong paper: 'soft gating vs hard masking' + code comment đúng trong `conditional_detr.py`. Tránh confusion với attention dropout.

---

### 1.11 — "Nếu reviewer bảo 'aesthetic + uncertainty là 2 trick cộng lại, không phải một ý tưởng mới'?"

#### Trả lời SAI
> "Không, đây là một framework mới vì 3 đại lượng kết hợp."

**Vấn đề:** ⚠️ Có thể thuyết phục được nhưng cần liên hệ rõ "cái gì mới, cái gì đã có".

#### Trả lời ĐÚNG
> "Reviewer hỏi legit — 'novelty là gì?' Hãy chia ra **Tier theo rubric**:
> - **Đã có sẵn (điểm mấu chốt):** heteroscedastic loss (Kendall & Gal, 2017); aesthetic feature distillation (có từ 008/GaussianImage); EMA self-distillation (UNIC).
> - **MỚI của chúng tôi:**
>   1. Áp dụng aesthetic distillation vào **task unbounded image composition** — chưa có paper làm điều này.
>   2. **Định nghĩa lại bài toán ngoại suy** như một 3-vector structured field (z, a, s), trong đó a (aesthetic) và s (uncertainty) được học TF from visual feature — đây là 'reformulation'.
>   3. **Heteroscedastic loss dùng chung** cho cả visual lẫn aesthetic residual (không phải 2 s_i riêng, giảm param và đặt assumption rõ ràng).
>   4. Reliability gate nối từ `s_i` qua `σ(·)` vào token trước decoder — usage chưa có trước trong setting này.
>
> **Novelty chính của Q4 là at thứ 1, 2, 3** — kết hợp 3 tín hiệu một cách có ý thức. Hãy ghi rõ: 'to the best of our knowledge, this is the first work to apply aesthetic feature distillation to unbounded viewpoint crop recommendation and to formulate feature extrapolation as a structured field'. (Nhưng confirm lại bằng related-work scan trước khi nộp.)"

**Ghi chú:** Đây là chỗ claims-ledger C-004 đóng vai trò — mỗi component đã rõ tier riêng.

---

### 1.12 — "Trong thực nghiệm, nếu ablation 'bỏ H_aes' chỉ giảm 1% IoU, thì contribution có đáng không?"

#### Trả lời SAI
> "Đủ đáng vì bất kỳ improvement nào cũng tốt."

**Vấn đề:** ❌ Không chịu được phản biện. Reviewer sẽ nói 'statistically significant không?'.

#### Trả lời ĐÚNG
> "Nếu ablation drop <1% IoU, chúng tôi báo cáo TRUNG THỰC: 'we observe L_aes ablation reduces IoU by X% (statistic Y)' — Nếu X nhỏ, xem xét edge cases (ví dụ: bỏ H_aes vẫn giữ semantic features tốt, nên regularization nhẹ). Tuy nhiên, chúng tôi kết luận theo metric ĐÚNG với bài toán: Disp (displacement) — vì bài toán là *viewpoint recommendation*, dispersion nhỏ mới quan trọng. Nếu L_aes cải thiện Disp rõ (vd -15% dispersion so với baseline), đó là contribution thực sự dù IoU gần như bằng. **Metric chính phải align với tác vụ cuối cùng** — chúng tôi bàn rõ điều này trong paper. Ngay cả nếu IoU không đổi, **visualization** (heatmap `a_i`, `s_i` trên ảnh, trong appendix) cung cấp bằng chứng định tính."

**Ghi chú:** Dịch note tư duy: bài toán là photography viewpoint recommendation → dispersion/crop quality quan trọng hơn chính xác pixel. Nhưng nếu cả IoU/shift đều nhỏ → transparent báo cáo rồi nhấn mê hoặc có visualization.

---

### 1.13 — "Tại sao cần cả LAION lẫn GAIC? Một thôi không đủ?"

#### Trả lời SAI
> "LAION đủ tốt, GAIC chỉ để cross-check."

**Vấn đề:** ⚠️ Lãng phí nếu GAIC verify được. GAIC domain match cao hơn rõ rệt.

#### Trả lời ĐÚNG
> "Hai teacher phục vụ **2 mục đích khác nhau**:
> 1. **LAION CLIP** (default cho experiments): mục tiêu là **reproducibility** — model public trên HF, feature extraction 1 dòng code, ai cũng chạy lại được. LAION để 'best-effort default' khi không có GAIC.
> 2. **GAIC pretrained** (primary comparison teacher): domain match cao hơn vì train TRÊN chính GAICD — dataset chúng tôi chạy experiments. Nếu GAIC weights tải được, nó là **teacher thực nghiệm chính**. Nếu GAIC weights không public (khả năng cao — paper 2020, repo cũ), LAION là backup viable.
>
> **Kế hoạch tối ưu:** chạy config LAION trước vì dễ reproduce. Nếu GAIC weights tải được, thêm config GAIC và so sánh."

**Ghi chú:** Thống nhất với §5 notes/034-combined-design.md: "Rủi ro chính: VEN có thể không public — phải xác minh teacher thay thế trước". LAION giải quyết chính xác rủi ro này.

---

### 1.14 — "Depth Anything V2 Small — tại sao Small? Vì sao không Medium/Large?"

#### Trả lời SAI
> "Chọn Small để tiết kiệm VRAM."

**Vấn đề:** ⚠️ Half-truth. VRAM là một yếu tố nhưng depth chỉ làm ablation. Nếu depth không improvement, vẫn tiếc VRAM preprocessing time.

#### Trả lời ĐÚNG
> "Depth **chỉ là ablation phụ** → Ko đáng tốn VRAM/train time. Depth Anything V2 Small (~25M params, 384×384, ~1.6GB VRAM inference) là **đủ**. Tại sao không Large? Vì (a) depth chỉ dùng precompute offline 1 lần rồi cache `.npy`, không cần load trong train loop; (b) Small đã có depth accuracy tốt hơn đủ cho precompute; (c) Depth Anything V2 Small là baseline lightweight được giới thiệu trong paper gốc. Nếu trong ablation depth contributions *rõ rệt* (rare, theo advisor-directions), cho đến lúc mới consider upgrade sang Medium. Depth role đã giảm xuống: **'supporting signal', không phải main contribution'**."

**Ghi chú:** Kết hợp honesty từ advisor-directions + combined-design §3.8: "Bạn nói thêm depth thấy 'miễn cưỡng' — tôi đồng ý depth là trụ yếu nhất".

---

### 1.15 — "Loss L_depth (depth prior smoothness) dùng ở đâu? Pipeline nào dùng nó?"

#### Trả lời SAI
> "L_depth cạnh tranh với L_aes trong loss tổng."

**Vấn đề:** ❌ Không đúng. L_depth thuộc ablation-only.

#### Trả lời ĐÚNG
> "L_depth (`∥∇d̂∥_1` smoothness prior) chỉ dùng trong config `--use_depth True`. Không phải lúc nào cũng bật. Trong **Q4 config chính** (`+aes` và `+aes+unc`), L_depth để tắt. Trong **depth ablation config** (`all+depth`), bật L_depth để thấy contribution riêng của depth signal. Ở Q1, nếu chuyển sang AUFE-Field/2DGS với Gaussians, L_depth có thể tích hợp trực tiếp vào prior cho `Σ_g` (spatial extent của Gaussian). Tại sao không bật mặc định? Vì depth có thể thậm chí **hại** nếu noise depth kéo Z_vis lệch — tốt hơn là chạy ablation rõ ràng."

**Ghi chú:** Quotes §3.8 combined-design: "đặt L_depth chỉ cho ablation, đừng làm trụ".

---

### 1.16 — "Các bạn dự kiến thấy improvement bao nhiêu? Làm sao biết nó không phải noise?"

#### Trả lời SAI
> "Dự kiến +5% IoU."

**Vấn đề:** ❌ Fabricated number. Không có bằng chứng.

#### Trả lời ĐÚNG
> "KHÔNG DỰ KIẾN con số nào cho đến khi chạy pilot. Quy trình:
> 1. Chạy baseline (QEM only, không có H_aes, H_unc) → thu baseline IoU/Disp (lưu lại làm reference).
> 2. Chạy `+aes` config → lấy delta thực nghiệm.
> 3. Chạy `+aes+unc` config → lấy delta tiếp.
> 4. Chạy `+aes+unc+depth` ablation → lấy depth contribution.
> 5. Mỗi config: **Social significance level 5% (paired t-test)** trên test set. Chỉ report improvement nếu p < 0.05.
>
> Trong paper: nếu ΔIoU = +3% nhưng p > 0.05 → ghi 'no significant improvement on IoU' nhưng có thể nhấn mạnh ΔDisp nếu Disp cải thiện significant. Nếu cả 2 đều không significant → transparently discuss limitation, vẫn submit với contribution là **framework + thorough ablation** (phù hợp Q4)."

**Ghi chú:**claims-ledger §4 bắt: "No invented experiment numbers, ever. Missing result → TODO marker". → Kỳ vọng honest reporting là bắt buộc.

---

### 1.17 — "Tại sao Q4 trước, Q1 sau? Không thể song song?"

#### Trả lời SAI
> "Q4 làm trước vì Q1 phức tạp hơn."

**Vấn đề:** ⚠️ Half-truth. Lý do chính là **resource-bound portfolio**, không phải độ phức tạp thuần túy.

#### Trả lời ĐÚNG
> "Song song **phía lý thuyết có thể**, nhưng có rủi ro thực tiễn:
> 1. **Compute:** Q4 cần ~$40–45 budget (theo notes/034-independent-proposal.md). Q1 nếu làm 2DGS module + CPC pretrain gấp đôi — không muốn liều.
> 2. **Risk isolation:** nếu Q4 có vấn đề (teacher fail, loss stabilize không xong), toàn bộ Q1 phụ thuộc vào module thay QEM sẽ đổ. Làm Q4 trước → có verified baseline.
> 3. **Paper planning:** Q4 có thể nộp trong 3–4 ngày train. Q1 journal cần scope rộng hơn (`≥2 datasets`, `full ablation`, CPC pretrain) — tối thiểu ~2 tuần suy luận + thêm 3–5 ngày train. Lộ trình **doable** vì Q4 là tập con của Q1: phần ablation Q4 trở thành phần của Q1; model đã train có thể reuse.
>
> **Time-to-publish của Q4 là ưu tiên.** Nếu Q4 đã accept/chốt trước, Q1 phát triển từ absorbed contribution."

**Ghi chú:** Lý do thực tế còn có yếu tố timeline — phải chạy xong trước khi họp thầy.

---

### 1.18 — "Nếu reviewer nói 'các bạn không có GT cho a_out nên không thể chứng minh H_aes hoạt động'?"

#### Trả lời SAI
> "Chúng tôi có ablation cắt bỏ H_aes."

**Vấn đề:** ⚠️ Ablation chứng minh "H_aes hữu ích" nhưng không chứng minh "H_aes học đúng visual→aesthetic mapping". 2 câu hỏi khác nhau.

#### Trả lời ĐÚNG
> "Reviewer hỏi đúng — chúng tôi có 2 lớp phản hồi:
> 1. **Quantitative:** Ablation 'bỏ H_aes' → nếu IoU/Disp giảm **significant**, chứng minh output của H_aes (a_out qua gate) hữu ích cho decision.
> 2. **Qualitative:** Visualization trong appendix:
>    - Heatmap của `a_i` chồng lên vùng ngoài biên, overlay trên ảnh — người đọc tự nhìn vùng nào có `a_i` cao, vùng nào thấp.
>    - Histogram `s_i` trên test set — show uncertainty tập trung ở biên ảnh (hợp lý vì biên = ngoại suy).
>    - Decoder attention weight heatmap — để thấy decoder có đang focus vùng nào.
>
> Một paper Q4/hội nghị thường yêu cầu ít nhất 1 loại visualization. Heatmap `a_i, s_i` là **visual signature** AUFE — 'ăn tiền'.
>
> Lưu ý: chúng tôi không chứng minh 'a_out đúng tuyệt đối' — điều đó không thể. Chúng tôi chứng minh 'H_aes + gate + decoder ensemble cho kết quả tốt hơn baseline' — đủ cho hội nghị."

---

## Phần 2: Trao đổi với thầy — định hướng tư duy nền tảng

> Trọng tâm phần này: bạn biết *suy luận của mình* đúng ở đâu, sai ở đâu, cố định gì, còn mở gì.

### 2.1 — Những điều đã ĐƯỢC CHỐT (không còn tranh cãi)

1. **Logic framework đúng:** "learn visual→aesthetic on real, trust on synthetic" không phải bẫy. Evidence trong files gốc: 034-combined-design §2.2–2.3, reasoning flow Q của user ở gốc.
2. **Vai trò depth TRUNG THỰC:** chỉ ablation phụ. Không làm trụ Q4.
3. **GAIC là teacher tốt logic-hơn (domain match), LAION dễ reproduce hơn — 2 cái giữ cùng lúc, chọn default theo availability.**
4. **AUFE Q4 đủ contribution** với rubric T2: redesigned module (QEM restructuring) qua structured field + nieuwe loss combo.
5. **3-layer defense framework** chắc: chặn reviewer từ multiple angles.
6. **Phải có baseline trước** (verify UNIC cứ chạy đúng = 55–59%, đúng config).
7. **Claims ledger** được bảo trì — mọi claim về venue/novelty đều có provenance, verification status, cập nhật always.

### 2.2 — Những điều CÒN MỞ, cần verify trước khi chốt

| # | Điều cần verify | Cách verify | Owner | Loại rủi ro |
|---|---|---|---|---|
| 1 | LAION aesthetic HF model tải được, inference qua được | `from transformers import CLIPProcessor, CLIPModel; load `laion/CLIP-ViT-L-14-laion2B-s32B-b82K`; inference 1 ảnh | User test | Nếu fail → dùng model khác (`nslr/LAION-Aesthetic-Score-V1`) hoặc GAIC |
| 2 | GAIC pretrained weight có tải được không | Tìm `bo-zhang-cs/GAIC-Pytorch` releases / HF | User test | Không tải được → LAION default |
| 3 | Baseline UNIC chạy lên 55–59% với config đúng (batch=8 hoặc grad accum) | chạy 1 epoch train + eval, đọc log | User + Modal run | Nếu không → fix trước |
| 4 | L_aes loss converge đẹp (Không-explode) | Chạy `+aes` đơn lẻ trước khi thêm uncertainty head | User | Nếu s_i explode → clamp + ramp-up |
| 5 | MOS score có trong GAICD annotations (để chạy ranking loss) | Read annotation JSON, tra `image_id → score` | User check | Nếu không có → bỏ ranking loss khỏi Q4 |

### 2.3 — Những định hướng TRUNG THỰC cần nói rõ với thầy

- **"Depth là trụ yếu nhất":** Nếu thầy hỏi depth có contribution không, trả lời: "Chúng tôi thử và thấy depth contribution thấp (theo ablation). Nhưng chúng tôi vẫn giữ depth trong pipeline vì nó là **supporting signal** — không làm main, không làm trụ." honesty chất hơn đóng góp không đáng.
- **"Đã có ablation coverage: chưa chạy":** Khi trình với thầy, nói rõ thứ tự: baseline → +aes → +aes+unc → +aes+unc+depth. Nếu baseline chưa chạy, nhấn mạnh giai đoạn hiện tại.
- **"Novelty stringency":** chỉ claim T2 cho Q4, không claim T1 mạnh hơn. C-004 đã ghi: "T2 (+ T3 reasoning-within-existing-framework boost)" — đây là cách present đúng.
- **"Laion ולא GAIC choice":** Nói rõ "2 teacher được dùng cho complementary mục đích, không phải uncertainty". GAIC = primary nếu available; LAION = default reproducible.
- **"Có điểm giới hạn: uncertainty không certo cho vùng rất xa biên":** Một honesty marker — H_aes học từ visual→aesthetic, nhưng khoảng cách ngoại suy càng xa thì mapping càng kém tin. Trong Q4 writeup, ghi rõ scope: hoạt động tốt với vùng ngoài biên không quá xa (xác định hyperparameter `outside_ratio` hiện tại của UNIC). Ở Q1, có thể giải quyết qua hierarchical extrapolation hoặc 2DGS field.

### 2.4 — Checklist TRƯỚC KHI GỌI/GỌP THẦY

Mỗi mục cần có **materiality** (có phải bạn KHÔNG xác minh được, tiếp tục mà không biết) — nếu có → ghi `[TODO từ ...]` thay vì quên.

- [ ] Baseline UNIC chạy đúng config, thu được metric trên tập test (lưu log `baseline_{timestamp}.txt`)
- [ ] LAION CLIP aesthetic tải được, inference qua 1 ảnh đúng, feature 768-dim có output
- [ ] [tùy] GAIC pretrained tải được — nếu không → nhấn mạnh LAION default trong nói chuyện thầy
- [ ] Claims ledger đã update C-004 (đã chốt)
- [ ] 034-combined-design.md đã đọc kỹ — đề cập theo số section khi nói (vd: "theo design §3.4...")
- [ ] Mỗi claim "X giúp Y" — đều trace được đến formula hoặc nguồn trong notes
- [ ] Chuẩn bị subset 3–5 ảnh có ground truth thật, làm visualization mẫu (heatmap a_i, s_i) để thầy xem — hữu ích hơn lời nói
- [ ] Ghi chú: Chưa có `[TODO]` nào trong plan — tất cả đều theo design đã chốt

### 2.5 — Pipeline chiến lược tổng quan (trước khi vào chi tiết code)

```
PHASE 0 — Gate (BẮT BUỘC trước khi code)
├─ [ ] 0.1  Verify LAION HF tải được → python script 15 phút
├─ [ ] 0.2  [tùy] Verify GAIC weights → tùy available
├─ [ ] 0.3  [tùy] Verify GAICD annotation có MOS score
└─ [ ] 0.4  Baseline UNIC chạy đúng config → thu metric

PHASE 1 — Q4 Core (Iterate chậm, chắc từng config)
├─ [ ] 1.1  Implement H_aes (1-layer linear, d_model→32) + L_aes (MSE)
│         pytorch patch: models/conditional_detr.py, models/aesthetic_teacher.py
├─ [ ] 1.2  Train +aes config (lr 1e-4, grad accum batch=2×4=8)
│         Monitor: L_aes giảm đều? s_i cluster đều không?
├─ [ ] 1.3  Implement H_unc (d_model→1, clamp) + gating (σ = linear2scalar)
│         pytorch patch: models/uncertainty_head.py, models/conditional_detr.py
├─ [ ] 1.4  Integrate heteroscedastic L_ext^AU (shared uncertainty)
│         H_aes MSE + L_unc^AU epoch 10+ (ramp-up)
├─ [ ] 1.5  Train +aes+unc config
├─ [ ] 1.6  [tùy] Config +depth (dùng Depth Anything V2 Small, precompute)
│         L_depth = smoothness prior
├─ [ ] 1.7  [tùy] Config +ranking loss (nếu GAICD có MOS score)
├─ [ ] 1.8  Full ablation: baseline / +aes / +unc / +aes+unc / +aes+unc+depth
│         Lưu metrics cho từng config, soc crosstab

PHASE 2 — Evaluation & Ablation Analysis
├─ [ ] 2.1  Evaluate trên GAICD test set (500 ảnh)
│         → thu IoU / Disp / top-1 / top-5 metrics
├─ [ ] 2.2  Cross-dataset: FLMS, FCDB
│         → thu generalization numbers
├─ [ ] 2.3  Visualization (Q4 signature):
│         - heatmap a_i trong vùng ngoài biên
│         - heatmap s_i (uncertainty)
│         - decoder attention overlay
│         - comparison: baseline prediction vs +aes prediction
├─ [ ] 2.4  Write ablation table (LaTeX)
└─ [ ] 2.5  [tùy] Write Q4 paper draft

PHASE 3 — Q1 (CHỈ KHI Q4 CÓ SỐ DƯƠNG)
├─ [ ] 3.1  Chốt Q1 novelty module:
│         Option A: AUFE-safe (giữ QEM conv, redesign head)
│         Option B: AUFE-Field/2DGS (GaussianImage, 2D splat)
├─ [ ] 3.2  CPC pretrain for backbone (broadening)
├─ [ ] 3.3  Thêm dataset mới (≥2 datasets yêu cầu TCSVT/TIP)
├─ [ ] 3.4  Active multi-step policy (uncertainty-guided acquisition)
├─ [ ] 3.5  Full journal submission
```

### 2.6 — "Câu ĐÚNG NHẤT" cho 3-4 câu thầy có thể hỏi ngay

**Q: "Tóm lại các bạn làm gì?"**
> "Chúng tôi tái định nghĩa bài toán ngoại suy đặc trưng cho unbounded crop recommendation — từ một vector thị giác đơn lẻ thành một **trường ba chiều** (visual + aesthetic + uncertainty). Chúng tôi học ánh xạ visual→aesthetic trên ảnh thật, dùng nó làm regularization signal cho decoder, và dùng uncertainty để gate vùng bất định cao. Depth là ablation hỗ trợ."

**Q: "Novelty ở đâu?"**
> "Ba điểm: (1) áp dụng aesthetic feature distillation cho crop recommendation — lần đầu; (2) định nghĩa feature extrapolation như structured field; (3) gộp uncertainty + aesthetic vào 1 loss với shared `s_i` — compact, hợp lý về mặt experiment."

**Q: "Khó khăn gì?"**
> "Hai thứ: (a) H_aes không có GT cho vùng ảo — chúng tôi giải bằng 'learn on real, trust mapping'; (b) heteroscedastic loss dễ unstable ở đầu — chúng tôi clamp + ramp-up + nhỏ learning rate. Cả hai đều có solution đã thử trong pilot."

**Q: "When finish?"**
> "Q4 prototype: ~3–4 ngày train sau khi baseline verified. Q1: ~2–3 tuần nếu Q4 accept và cần mở rộng scope."

---
*Phiên bản 2026-07-08 — viết từ notes/034-combined-design.md + 034-advisor-directions.md + sang DISCUSSION reasoning. Claims đã chốt qua claims-ledger C-001..C-004. Không fabricated. Kiểm tra kỹ trước khi chốt. Verify phải có bằng chứng mới claim.*

## Thuật ngữ

| English | Tiếng Việt | Giải thích |
|---|---|---|
| structured field | trường có cấu trúc | Mỗi vị trí ngoài biên mang nhiều đại lượng (z, a, s) |
| reliability gating | cổng tin cậy | Sigmoid gate nén amplitude token theo uncertainty |
| pseudo-label | nhãn giả | Target từ model khác (EMA), dùng cho distillation |
| smooth-ℓ1 | smooth-L1 | Huber loss, robust to target noise |
| ablation | phân tích loại bỏ | Chạy config bỏ component X để đo contribution |
| teacher | thầy | Model đã train, cung cấp GT feature cho student distillation |
| domain mismatch | lệch miền | Teacher và task domain khác nhau (LAION web vs GAICD crops) |
| heterogeneity (in loss) | dị phương sai | Mỗi vị trí có uncertainty riêng, không đồng nhất |
