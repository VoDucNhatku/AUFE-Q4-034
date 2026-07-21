# 034 — AUFE-Q4 · Khung sườn + pipeline viết bài (theo cách thầy dạy)

- Paper id: 034 · UNIC / AUFE-Q4 · Worker: gobal-orchestrator · Date: 2026-07-20
- Nguồn khung: 2 ảnh bảng của thầy (giải mã bên dưới) · Nguồn nội dung: [notes/034-q4-results.md](034-q4-results.md), [notes/034-q4-mechanism.md](034-q4-mechanism.md), [notes/034-q4-code-report.md](034-q4-code-report.md), code `UNIC_Q4/`
- Ràng buộc claim: ledger **C-005** — tier **T1 (recipe)**, band **Hội nghị Scopus / Q4**. KHÔNG viết vượt tier.

---

## A. Giải mã bảng của thầy (2 cột)

**Cột trái = CẤU TRÚC bài (thứ tự bài in ra):**
1. Title · 2. Abstract · 3. Introduction · 4. Related Work · 5. Main Contribution ·
6. Experiment Results · 7. Discussion (Optional) / Conclusion & Future work · 8/9. Conclusion · References

**Cột phải = THỨ TỰ VIẾT (viết cái nào trước — số khoanh tròn):**

| Viết thứ | Mục | Đầu mục con thầy ghi (task bên trong) |
|---|---|---|
| **①** | **Experiment Results** | Dataset → Implementation detail (cấu hình thực nghiệm) → **Bảng kết quả so sánh** + mô tả ngắn gọn |
| **②** | **Discussion** | Lý giải **tại sao** ra kết quả như vậy |
| **③** | **Main Contribution** | Methodology **chi tiết** (công thức, cơ chế) |
| **④** | **Conclusion (+ Future work)** | "Bài báo nhằm đề xuất ③ — đạt kết quả ④ — viễn cảnh ⑤ → đóng góp" |
| **⑤** | **Related Work** | Kiến thức liên quan → định vị Contribution |
| **⑥** | **Introduction** | Chủ đề (~10%) · Bối cảnh + existing method + vấn đề (~40%) · Giải pháp sơ bộ (~40%) · Thành tựu/điểm chú ý (~10%) |
| **⑦** | **Abstract** | Chủ đề (1–2 câu) · Bối cảnh+vấn đề (2–3 câu) · Giải pháp (3–5 câu) · Thành tựu (1–2 câu) ≈ 10 câu |
| **⑧** | **Title** | 1 câu cô đọng, viết sau cùng khi đã rõ "câu chuyện" |
| **⑨** | **References** | Chốt cuối |

**Triết lý thứ tự (results-first / viết từ trong ra):** viết cái mình CÓ THẬT trước (số liệu đã chạy) → giải thích nó → mới hình thức hoá đóng góp/method → rồi mới đóng khung (intro/abstract/title) khi đã biết toàn bộ mạch. Tránh việc "hứa" ở intro rồi results không đỡ nổi.

---

## B. Ánh xạ từng mục → nội dung THẬT của 034 (chỉ vật liệu đã có, không bịa)

### ① Experiment Results  *(viết đầu tiên)*
- **Dataset:** GAICD — tập con init_view **1939 train / 349 test** (nêu rõ là subset, đúng thiết kế UNIC upstream).
- **Implementation detail:** DETR-R50 init; batch 2 × grad_accum 4 = 8; 40 epochs/run; A10G; heteroscedastic ramp; identity-init (step-0 ≈ baseline). Nguồn: `modal_app.py` BASE_ARGS + `034-q4-code-report.md`.
- **Bảng kết quả (5 nhánh R0–R4):** class_error, ce_85/75/70, loss_bbox, loss_giou, loss_tokens — **số khớp nguyên văn** `034-q4-results.md`.
- Mô tả ngắn: box regression ↓ nhất quán cả 4 biến thể (R3 tốt nhất: bbox −12.7%, giou −12.3%); R1 class_error tốt nhất.

### ② Discussion  *(viết thứ 2 — lý giải TẠI SAO)*
- Vì sao loss tổng R2/R3/R4 âm → `exp(−s)·r + s` [Kendall & Gal 2017], âm là hợp lệ → chỉ so per-component.
- Vì sao uncertainty giúp bbox nhưng lệch class_error (trade-off định vị vs phân loại).
- Vì sao L_rank (R4 vs R3) kéo class_error về gần baseline hơn — đúng vai trò thiết kế.
- Giới hạn: chưa cross-dataset FLMS, chưa heatmap $s_i$ (điều kiện "đỉnh band" C-005 còn thiếu → ghi [TODO], không claim đã có).

### ③ Main Contribution / Methodology  *(viết thứ 3 — công thức chi tiết)*
- $L^{Q4} = L_{comp} + L_{ext}^{AU} + \lambda_r L_{rank}$.
- $L_{ext}^{AU}$: heteroscedastic wrap của residual extrapolation [cited Kendall & Gal 2017; áp dụng cho feature extrapolation = design].
- Gating $\tilde z = z\cdot\sigma(\alpha(-s)+\beta)$ [design]; aesthetic residual (LAION teacher distillation) [design].
- $L_{rank}$: pairwise hinge trên MOS, gán query theo GIoU argmax [cited GAIC / Zeng TPAMI 2020].
- Mỗi công thức mang đúng 1 nhãn provenance [cited]/[derived]/[design]. Nguồn: `034-q4-mechanism.md`.

### ④ Conclusion + Future work  *(viết thứ 4)*
- Theo mẫu thầy: đề xuất AUFE-Q4 → đạt (bbox/giou ↓ nhất quán) → viễn cảnh (FLMS, heatmap $s_i$, đo Acc_{K/N} kiểu GAIC) → đóng góp T1.

### ⑤ Related Work  *(viết thứ 5)*
- Image cropping / aesthetic assessment (GAIC), image outpainting/extrapolation, uncertainty in DL (Kendall & Gal), knowledge distillation (LAION-Aesthetic). Định vị: UNIC làm extrapolation "cứng", ta thêm nhánh AU + ranking.

### ⑥ Introduction  *(viết thứ 6 — tỉ lệ 10/40/40/10)*
### ⑦ Abstract  *(viết thứ 7 — ~10 câu theo 4 khối)*
### ⑧ Title · ⑨ References  *(cuối)*

---

## C. Pipeline viết (khớp thứ tự thầy + chuỗi skill integrity §6)

**Giai đoạn DRAFT** (`paper-submission`) — soạn nội dung THEO ĐÚNG thứ tự thầy ①→⑨, mỗi mục kéo số liệu/công thức từ notes đã có (reuse-before-read), hình vẽ → `latex-tikz-generator`:
```
① Results → ② Discussion → ③ Method → ④ Conclusion → ⑤ Related → ⑥ Intro → ⑦ Abstract → ⑧ Title → ⑨ Refs
```
**Giai đoạn KIỂM DUYỆT** (sau khi có bản nháp đủ mục — bám `~/.claude/rules/paper-writing-integrity.md`):
```
citation-guard   → zero-orphan, verify DOI online, synthesis scan (Related Work không liệt kê tuần tự)
style-humanizer  → chuẩn văn phong, GIỮ BẤT BIẾN (số liệu/toán/độ mạnh claim không đổi)
latex-fix        → công thức render 2 engine (KaTeX ∩ MathJax), compile sạch
ieee-q1-devil-advocate → phản biện đối kháng vs claims-ledger (chặn claim vượt T1)
self-evaluator   → cổng cuối trước khi báo "done"
```
Mỗi stage ghi report cạnh bản thảo (`paper/reports/<stage>.md`); FAIL → quay lại stage sinh ra lỗi.

**Ngôn ngữ:** nội dung bản thảo (paper) = **English** (machine-facing content); trao đổi/preview với bạn = tiếng Việt.

---

## D. 3 điểm cần bạn xác nhận trước khi tôi viết
1. **Ngôn ngữ bản thảo:** viết **tiếng Anh** (chuẩn nộp Scopus/Q4) — đúng không? Hay bạn muốn bản tiếng Việt trước?
2. **Định dạng:** LaTeX (IEEE conference template) hay Markdown? (khuyến nghị LaTeX để hợp chuỗi latex-fix/tikz).
3. **Phạm vi số liệu:** chỉ dùng bảng R0–R4 đã có; FLMS + heatmap $s_i$ + Acc_{K/N} đánh dấu **[TODO]** (chưa chạy) — chấp nhận bản nháp có TODO đúng chỗ, không bịa số.
