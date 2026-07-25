# 034 — Kiểm định SOURCE CODE ↔ PAPER (`paper/main.tex` / `main.pdf`)

- Paper id: 034 · AUFE-Q4 (claims-ledger C-005, tier T1, band Scopus/Q4)
- Worker: gobal-orchestrator · Date: 2026-07-25
- Phạm vi đọc: `paper/main.tex` (852 dòng, = nguồn của `main.pdf`) đối chiếu với
  `UNIC_Q4/{aufe_heads,losses_q4,transformer_q4,conditional_detr_q4,train_q4,precompute_teacher,make_heatmap,make_comparison}.py`,
  `UNIC_Q4/tests/test_sanity.py`, `modal_apps/034-q4/modal_app.py`,
  `notes/034-q4-results.md`, `notes/audit-log.md`, và upstream `UNIC/{models,util}`.
- Phương pháp: đọc trực tiếp nguồn (không suy từ tiêu đề/ghi chú). Mỗi phát hiện dưới đây
  đều kèm file:dòng để kiểm chứng lại.
- **Đã chạy kiểm chứng số tại chỗ (2026-07-25)**: cài `torch 2.13.0+cpu` + `numpy/scipy/
  torchvision/opencv-python-headless` vào Python 3.12 và chạy thật 3 phép kiểm:
  1. **B1 identity-init** — `R0: u==z True` · `R1: u==z True` · `R2: u==z **False**,
     u/z = 0.9820138` · `R3: u==z **False**, u/z = 0.9820138`, `max|u−z| = 0.078`.
     ⇒ overclaim "bit-for-bit" được xác nhận bằng số, đúng 1.8% co lại, chỉ ở run bật `unc`.
  2. **B2 dấu của `e^{−s}r+s`** — phản ví dụ chạy được: `s=−0.1, r=1 → +1.0052`;
     `s=−0.5, r=1 → +1.1487`; `s=−1.0, r=0.5 → +0.3591`. Chế độ thực tế
     `s=−2.2, r=0.056 → −1.6946` (âm ✔). ⇒ "âm bất cứ khi nào s<0" sai; kết luận thì đúng.
  3. **A.2 tương đương `L_extra`** (khẳng định TÍCH CỰC của paper) — chạy đối chiếu trực tiếp
     với upstream `SetCriterion.loss_tokens`: `upstream = 0.71460354`,
     `Q4 (λ_a=0, unc off) = 0.71460354`, `Q4 (λ_a=0, s=0) = 0.71460354`, khớp `atol=1e-6`.
     ⇒ câu "the two coincide exactly when the new signals are switched off" **đúng**.

---

## Kết luận tổng

**Khớp ở mức cao.** Toàn bộ kiến trúc, công thức, siêu tham số công bố, và **100% con số
định lượng** trong bản thảo đều tái tạo được từ code và từ `notes/034-q4-results.md`.
Không phát hiện số liệu bịa, không phát hiện công thức nào trong paper mà code không có,
cũng không phát hiện thành phần nào code có mà paper giấu.

Có **1 lỗi overclaim thực sự** (mục B1 — "bit-for-bit"), **1 lỗi phát biểu toán** (B2),
**2 chỗ mô tả cơ chế lệch với code** (C), **1 rủi ro reproducibility trong code** (E1),
và một số siêu tham số thiếu (D). Không có lỗi nào làm đổ kết quả hay đổi tier claim.

| Hạng mục | Số phát hiện | Ảnh hưởng |
|---|---|---|
| A. Khớp chính xác | 24 mục | — |
| B. Overclaim / sai phát biểu | 2 | **Phải sửa trước khi nộp** |
| C. Mô tả lệch cơ chế | 2 | Nên sửa (reviewer có thể hỏi) |
| D. Thiếu siêu tham số | 4 | Nên bổ sung bảng hyperparameter |
| E. Rủi ro trong code | 1 | Nên vá; không có bằng chứng đã gây sai số |

---

## ĐÃ SỬA (2026-07-25) — 8/8 mục, đã compile lại

| # | Mục | Vị trí | Trạng thái |
|---|---|---|---|
| 1 | Bỏ "bit-for-bit" ở Abstract | `main.tex` Abstract | ✅ → "reproduce the baseline forward pass up to a single fixed gate factor of 0.982" |
| 2 | Bỏ "step 0 *is* the baseline" ở Intro | Intro | ✅ → tách rõ nhánh aes (chính xác) vs nhánh unc (tới hệ số 0.982) |
| 3 | Viết lại §IV-B Safety | §IV-B | ✅ tách "on the objective" / "on the forward pass"; **thêm lập luận phòng thủ**: Aes-only không có gate mà vẫn cải thiện ⇒ 1.8% không phải nguồn của gain |
| 4 | Sửa điều kiện âm của loss | §III + §VI-C | ✅ → `r < −s·e^s`; tại điểm dừng `1 + log r < 0 ⟺ r < e⁻¹ ≈ 0.368`, kèm số quan sát `r ≈ 5×10⁻²` |
| 5 | Ramp mô tả đúng cơ chế | §IV-A + Alg.1 d.5 | ✅ → "ramps the log-variance itself, `s_i ← min(1,e/5)·s_i`; the gate consumes the raw `s_i`" |
| 6 | Clamp chỉ trong loss | §IV-A + Alg.1 d.5 | ✅ → "the loss clamps"; Alg.1 ghi "*inside the loss only*" |
| 7 | Thêm siêu tham số | §V Setup | ✅ AdamW 1e-4/1e-5, wd 1e-4, clip 0.1, StepLR@30, EMA 0.995 mỗi 10 batch hiệu dụng, **λ_a = 1**, seed 42 |
| 8 | Alg.1 dòng 1: `≡` → `≈` | Alg.1 | ✅ + ghi rõ `β→4` chứ không phải "gate bias → σ(4)" |
| — | Fig. 3 caption | §VI-C | ✅ → "the first six GAICD test images in dataset order --- no selection was applied" |
| — | Vá footgun eval | `modal_app.py` | ✅ `evaluate()` đọc switch từ `ckpt['args']` qua `_switches_from_checkpoint()`; `--preset` chỉ còn là override tường minh |

**Kiểm chứng sau khi sửa:**
- `pdflatex ×3 + bibtex`: exit 0, **0 error, 0 undefined citation/reference, 0 overfull hbox**, 9 trang (trước 8).
- **Bất biến bảo toàn nghĩa** (paper-writing-integrity §4) đã kiểm: Table I nguyên vẹn từng ô
  (18.91/47.85/25.79/59.60 · 18.34/54.15/26.65/67.34 · 19.77/51.86/27.22/65.04 ·
  21.49/56.45/29.51/71.92 · 20.92/50.14/28.08/62.46 + 2 cột loss); các claim
  −12.7%/−12.3%/0.57/0.0008/0.0081/1,939/349 nguyên vẹn; không citation key nào bị đổi;
  không claim nào bị nâng độ mạnh.
- Cụm từ "bit-for-bit" còn đúng **một** chỗ (d.474) và đó là cách dùng **đúng**: nhánh
  aesthetic thật sự giữ input decoder bit-for-bit — đã verify bằng số (`R1: u==z True`).

**Chưa đụng tới (cố ý):** `heatmap()` trong `modal_app.py` vẫn lấy switch từ `--preset`, nhưng
có `assert preset in {"R2","R3","R4"}` chặn nhầm lẫn nguy hiểm nhất, và default
`run_name="R3", preset="R3"` là khớp. Cùng họ footgun với E1 nhưng rủi ro thấp hơn nhiều.

**Không đổi:** claims-ledger C-005 tier **T1**, band **Scopus/Q4**. Không train lại. Không
số liệu nào thay đổi.

---

## A. NHỮNG GÌ KHỚP CHÍNH XÁC

### A.1 Kiến trúc & điểm chèn

| Paper nói | Code | Trạng thái |
|---|---|---|
| Chèn ngay sau neck sinh `z_i`, trước decoder; extractor/neck/decoder không đổi | `transformer_q4.py:102-120` — đúng một khối `== AUFE Q4 insertion ==` sau `pretext_neck` | ✔ |
| `a_i = H_aes(z_i) ∈ R^32`, head tuyến tính từ token 256-d | `aufe_heads.py:37` `nn.Linear(256, 32)` | ✔ |
| `s_i = H_unc(z_i) ∈ R` | `aufe_heads.py:38` `nn.Linear(256, 1)` | ✔ |
| Gate `z̃_i = z_i · σ(α(−s_i) + β)`, α, β là scalar học được | `aufe_heads.py:39-40, 76-77` | ✔ |
| `u_i = fuse([z̃_i ‖ a_i])` | `aufe_heads.py:41, 83` | ✔ |
| Decoder 90 anchor query | `train_q4.py:95` `--num_queries 90` | ✔ |
| Pad 20% mỗi cạnh | `transformer_q4.py:76-77` `round(h*0.2)` | ✔ |
| Extractor init từ checkpoint DETR-R50 công khai | `conditional_detr_q4.py:36, 76-105` (kèm kiểm tra số tensor khớp, raise nếu <50) | ✔ |
| Fig. 1: loss đọc **raw** `z_i`, KHÔNG đọc `u_i` đã gate | `transformer_q4.py:106-112` tách `memory_raw` (→`outputs['memory']`) vs `index_memory_outpaint` (→ decoder); `losses_q4.py:68` đọc `outputs['memory']` | ✔ **kiểm chứng được** |

### A.2 Hàm mất mát

| Paper nói | Code | Trạng thái |
|---|---|---|
| Eq.(4) `L_ext^AU = (1/N)Σ[e^{−s_i} r_i + s_i]` | `losses_q4.py:148` | ✔ |
| Eq.(5) `r_i = smooth-ℓ1(z_i, sg(z_out)) + λ_a·smooth-ℓ1(a_i, a_out)` | `losses_q4.py:123, 139-141`; `sg` = `.detach()` | ✔ |
| Thay thế (không cộng thêm) `L_extra` của UNIC | `SetCriterionQ4.loss_tokens` override key `'tokens'` | ✔ |
| "Hai cái trùng khớp chính xác khi tắt tín hiệu mới" | `tests/test_sanity.py:77-98` (T2) so **bằng số** với upstream `SetCriterion.loss_tokens`, `atol=1e-6` | ✔ **có test** |
| Điểm dừng `s* = log r` [derived] | `∂/∂s(e^{−s}r+s) = −e^{−s}r+1 = 0 ⇒ s = log r` — đạo hàm đúng | ✔ |
| Eq.(8) `P = {(j,k): m_j > m_k + δ}`, δ=0.5 | `losses_q4.py:180-181` `diff_m > rank_delta`, default 0.5 | ✔ |
| Eq.(9) hinge `max(0, τ − (p_j − p_k))`, τ=0.1 | `losses_q4.py:189`, default 0.1 | ✔ |
| Trung bình trên cặp, rồi trung bình trên **ảnh có ≥1 cặp** | `losses_q4.py:190-194` `hinge.mean()` → `/n_terms` | ✔ |
| `p_j` = sigmoid logit của query có GIoU lớn nhất với crop j | `losses_q4.py:174-178` | ✔ |
| Cap 512 cặp/ảnh, lấy mẫu đều | `losses_q4.py:185-187` `randperm(...)[:512]` | ✔ |
| Chỉ áp dụng ở decoder layer cuối | `losses_q4.py:159-162` (aux dict không có `'memory'` → trả 0) + `conditional_detr_q4.py:136-139` (thêm `loss_rank` **sau** khi expand aux) | ✔ |
| Eq.(10) `L^Q4 = L_comp + L_ext^AU + λ_r L_rank`; `L_comp` = labels+boxes+cardinality | `conditional_detr_q4.py:141` `losses = ['labels','boxes','cardinality']`; `token_loss_coef = 1.0` nên `L_ext^AU` đúng hệ số 1 như trong Eq. | ✔ |

### A.3 Teacher thẩm mỹ

| Paper nói | Code | Trạng thái |
|---|---|---|
| Teacher `sac+logos+ava1-l14-linearMSE`, MLP trên CLIP ViT-L/14 | `precompute_teacher.py:42-44, 51-60` | ✔ |
| Kích hoạt trung gian **64-d** | `precompute_teacher.py:90` `head[:5]` → Linear(768,1024)→Drop→Linear(1024,128)→Drop→Linear(128,64) | ✔ |
| PCA nén 64 → 32-d, lưới **16×16**/ảnh, lưu `.npy` | `precompute_teacher.py:95-100, 169-173`; grid = √256 = 16 | ✔ |
| Trích **một lần, offline**; "training chỉ đọc file, chi phí mỗi bước không đổi" | `train_q4.py:164-178` `TeacherDataset` chỉ `np.load` | ✔ |
| "Nhánh EMA không đóng vai trò gì trong target này" | `losses_q4.py:131-137` — teacher từ `.npy`, chỉ **resize** về lưới `(H,W)` của EMA để cắt cùng hình học; nội dung độc lập EMA | ✔ |
| Dùng teacher toàn-ảnh ở mức patch là off-distribution `[design]` | `precompute_teacher.py:14-16` ghi đúng nhãn `[design - can thuc nghiem]` | ✔ |

### A.4 Số liệu — kiểm từng con số

Mọi giá trị trong Table I, Table II, Fig. 2 và mọi % trong prose **khớp verbatim**
với `notes/034-q4-results.md`:

| Paper | Nguồn | ✔ |
|---|---|---|
| R0 `18.91/47.85/25.79/59.60`, `0.0848/0.0463` | results.md:56 (0.1891…, ×100) | ✔ |
| R1 `18.34/54.15/26.65/67.34`, `0.0755/0.0417` | results.md:57 | ✔ |
| R2 `19.77/51.86/27.22/65.04`, `0.0784/0.0434` | results.md:58 | ✔ |
| R3 `21.49/56.45/29.51/71.92`, `0.0740/0.0406` | results.md:59 | ✔ |
| R4 `20.92/50.14/28.08/62.46`, `0.0765/0.0428` | results.md:60 | ✔ |
| −12.7% bbox | (0.0848−0.0740)/0.0848 = 12.74% | ✔ |
| −12.3% GIoU | (0.0463−0.0406)/0.0463 = 12.31% | ✔ |
| Aes-only hụt 0.57 điểm | 18.91 − 18.34 = 0.57 | ✔ |
| Total loss ≈ −3.08 / −2.55 / −2.57 / 1.03 | results.md:56-60 (−3.0790/−2.5476/−2.5652/1.0262) | ✔ |
| Table II mean/median IoU 5 dòng | results.md:143-149 | ✔ |
| "5 cấu hình trải 0.0081", "AUFE hơn Baseline 0.0008" | 0.7992−0.7911 = 0.0081; 0.7980−0.7972 = 0.0008 | ✔ |
| Setup 1,939/349 ảnh | results.md:101-104 | ✔ |
| 40 epoch, A10G, batch hiệu dụng 8 (2×4) | `modal_app.py:103, 132, 174` + `train_q4.py:80,128` | ✔ |
| λ_r = 0.1 cho AUFE+Rank | `modal_app.py:93` preset R4 `rank_coef 0.1` | ✔ |
| AUFE params dùng 0.1× base LR | `train_q4.py:147, 303-305` | ✔ |
| Ánh xạ R0–R4 đúng thứ tự Baseline/Aes/Unc/AUFE/AUFE+Rank | `modal_app.py:88-94` | ✔ |
| Preemption xảy ra ở Aes-only, Unc-only, AUFE+Rank | audit-log dòng 6: "preemptions on R4 ep11 and R1/R2 mid-run" (R1=Aes, R2=Unc, R4=+Rank) | ✔ |

### A.5 Section III (sửa nhận dạng metric) — mục quan trọng nhất, verify 100%

Đây là phần bản thảo đặt cược nhiều nhất, và nó **đúng hoàn toàn** so với source upstream:

| Paper khẳng định | Bằng chứng |
|---|---|
| 4 field tên `class_error`, `class_error_{85,75,70}` trong `conditional_detr.py`, hàm `loss_labels` | `UNIC/models/conditional_detr.py:243-246` ✔ |
| Chính tác giả upstream đánh dấu "hacked in" | `UNIC/models/conditional_detr.py:241` — `# TODO this should probably be a separate loss, not hacked in this one here` ✔ **nguyên văn** |
| Chúng gọi `accuracy_best` / `accuracy_best_10` trong `util/misc.py` | `UNIC/util/misc.py:457, 496` ✔ |
| K=1 (khung tự tin nhất) | `misc.py:467` `torch.topk(prob.view(...), 1, dim=0)` ✔ |
| N=5 (resp. N=10) crop MOS cao nhất | `misc.py:472` `torch.topk(targets[i]['scores']..., 5, dim=0)` ✔ |
| Ghi "trúng" khi IoU tốt nhất vượt ngưỡng | `misc.py:482-484` `iou_max = max(iou,1)[0]; iou_max > iou_threshold` ✔ |
| Trung bình trên **349** ảnh test | `misc.py:81-82` `global_avg_true = self.total/349` ✔ |
| ⇒ đây đúng là `Acc_1/5` và `Acc_1/10`, **cao hơn = tốt hơn** | Suy luận hợp lệ từ 6 dòng trên ✔ |

`SetCriterionQ4` thừa kế `loss_labels` không override (`losses_q4.py:42`), nên bản sửa
áp dụng thống nhất cho cả 5 run — đúng như results.md:22-23 nói.

### A.6 Hình vẽ

| Paper nói | Code | ✔ |
|---|---|---|
| Fig. 3: **sáu** ảnh test trong montage | `make_heatmap.py:301` `k = min(len(panels), 6)` | ✔ |
| Fig. 3: "trong cả **tám** ảnh chúng tôi render, crop top-1 vượt ít nhất một biên, tối đa **5.4%** canvas" | `make_heatmap.py:79` default `num_images=8`; `:288-297` in ra margin thoát biên từng ảnh; audit-log dòng 13: "all 8 rendered images … max escape 0.054 of canvas width" | ✔ |
| Fig. 3: vành 20%/cạnh, tô theo `s_i`, tâm để nguyên | `make_heatmap.py:138-152` (`alpha_map` ép 0 ở hình chữ nhật trong) | ✔ |
| Fig. 3: "đăng ký ở độ phân giải lưới outpaint, không pixel-exact" | `make_heatmap.py:101-115` `_recover_inner` đảo `total = dim + 2·round(0.2·dim)` | ✔ |
| Fig. 4: xếp hạng **toàn bộ 349** ảnh theo bất đồng | `make_comparison.py:255, 289-304`; audit-log dòng 15 ghi figure sinh từ **"the 400-image scan"** → pool 400 > 349 nên quét hết test set | ✔ |
| Fig. 4: tiêu chí = IoU cặp nhỏ nhất giữa 5 run, mù với việc run nào đúng | `make_comparison.py:296-303` | ✔ |
| Fig. 4: cột chỉ gồm run của ta, không có method ngoài | `make_comparison.py:8-12` từ chối có chủ đích | ✔ |
| Table II là "thống kê của riêng ta, không phải metric GAIC" | `make_comparison.py:265-282` | ✔ |
| Alg.1 dòng 11: 1 epoch/subprocess + commit volume (model, EMA, optim, scheduler, epoch, RNG) | `modal_app.py:145-170` + `train_q4.py:369-386` (ghi atomic qua `.tmp` + sidecar sha256) | ✔ |

---

## B. LỖI PHẢI SỬA

### B1. "bit-for-bit" là OVERCLAIM — gate làm forward pass lệch 1.8% ở step 0

**Paper nói (4 chỗ):**
- Abstract, dòng 58-60: *"Every new parameter is identity-initialised, so training starts **bit-for-bit** at the unmodified baseline"*
- Intro, dòng 122-124: *"all new parameters are identity-initialised so that step 0 of every run **is** the unmodified baseline"*
- §IV-B (Safety), dòng 459-462: *"at step 0 every run, whatever its switches, computes **bit-for-bit** the original UNIC objective **and forward pass**"*
- Alg. 1, dòng 434-435: *"gate bias → σ(4) ≈ 0.982  ▷ step 0 ≡ UNIC baseline"*

**Code thực tế** (`aufe_heads.py:39-40, 74-83`): với `enable_unc=1` (tức R2/R3/R4), tại step 0
`s_i = 0` (H_unc zero-init ✔) nhưng gate = `σ(α·0 + β)` = `σ(4)` = **0.98201**, nên

```
u_i = fuse([z_i · 0.98201 ‖ a_i]) = 0.98201 · z_i     ≠  z_i
```

Decoder nhận token biên bị **co 1.8%**, không phải bit-for-bit.

**Bằng chứng mạnh nhất nằm trong chính repo:** `tests/test_sanity.py:56-63` assert

```python
gate = torch.sigmoid(torch.tensor(4.0))
assert torch.allclose(u, z * gate, atol=1e-5)   # KHÔNG phải u == z
```

và chỉ với `enable_aes=0, enable_unc=0` (R0) mới có `torch.equal(u, z)` (dòng 55).

**Sai lệch thứ hai, cùng câu:** dẫn xuất ở dòng 459 thay `λ_a = 0` — nhưng `λ_a` mặc định
là **1.0** (`train_q4.py:137`) và bật cho mọi run có `enable_aes=1`. Với R1/R3/R4, ngay ở
step 0 hàm mục tiêu đã có thêm số hạng `λ_a·smooth-ℓ1(a_i, a_out_i)`
(`losses_q4.py:126-141`), tức **không** phải "original UNIC objective". Chỉ R0 và R2
mới thoả `λ_a = 0`.

**Hệ quả thật:** step 0 KHÔNG đồng nhất giữa các run — {R0, R1} có `u = z`, {R2, R3, R4}
có `u = 0.982·z`. Lập luận ablation vẫn đứng (mọi run khởi tạo từ **cùng bộ trọng số**, mọi
tham số mới không phá cấu trúc), nhưng chữ "bit-for-bit / *is* the baseline" thì sai.

**Đề xuất sửa** (giữ nguyên ý, hạ đúng độ mạnh):
- Abstract: "identity-initialised so that training starts at the unmodified baseline **up to a
  fixed 1.8% gate scale on the extrapolated tokens**" — hoặc gọn hơn: "…starts **numerically
  at** the unmodified baseline".
- §IV-B: thay "computes bit-for-bit the original UNIC objective and forward pass" bằng
  "reproduces the original UNIC forward pass up to the constant gate factor σ(4)=0.982, and
  reproduces its objective exactly when λ_a = 0 (Baseline, Unc-only); for the
  aesthetic-bearing runs the objective additionally carries the λ_a residual from step 0."
- Alg. 1: bỏ "≡", đổi comment thành "▷ step 0 ≈ UNIC baseline (gate σ(4)=0.982)".
- **Hoặc** sửa code cho khớp lời: đổi `gate_beta_init` từ 4.0 → ~9.0 (σ(9)=0.99988) hoặc
  chuẩn hoá gate về `σ(...)/σ(β_init)`. Nhưng như vậy phải huấn luyện lại → không khuyến nghị
  ở thời điểm này; sửa câu chữ là đúng và rẻ.

### B2. "âm bất cứ khi nào s<0" — phát biểu toán sai

**Paper nói (2 chỗ):**
- §III, dòng 200-202: *"That term, e^{−s}r + s, is negative whenever s<0"*
- §VI-C, dòng 670-672: *"The heteroscedastic term e^{−s_i}r_i + s_i … is negative for any location where s_i < 0"*

**Phản ví dụ:** `s = −0.1`, `r = 1` → `e^{0.1}·1 + (−0.1) = 1.105 − 0.1 = +1.005 > 0`.

**Điều kiện đúng:** `e^{−s}r + s < 0  ⟺  r < −s·e^{s}`. Tại điểm dừng `s* = log r`, giá trị
số hạng là `1 + log r`, âm **⟺ r < 1/e ≈ 0.368**.

**Kết luận của paper thì đúng** (loss âm là hợp lệ, không phải phân kỳ) và chế độ quan sát
được cũng thoả: từ `loss_tokens` của R0 = 0.1125 (= tổng theo batch 2 ảnh ⇒ `r ≈ 0.056`/ảnh),
`r ≈ 0.056 < 1/e` ⇒ term âm ✔. Chỉ **lý do được viết ra** là sai. Sửa thành: *"is negative
wherever r_i < −s_i e^{s_i}; at the stationary point the term equals 1 + log r_i, negative
wherever r_i < e^{−1}, which is the regime our runs sit in (r ≈ 0.056)."*

---

## C. MÔ TẢ CƠ CHẾ LỆCH VỚI CODE

### C1. Ramp — paper nói ramp "trọng số của số hạng", code ramp **chính `s`**

- Paper §IV-A dòng 363-364: *"linearly ramp **the term's weight** over the first five epochs"*;
  Alg.1 dòng 5: *"weight ramped over first 5 epochs"*.
- Code `train_q4.py:189-192`: `criterion.unc_weight = min(1.0, epoch/5)`, rồi
  `losses_q4.py:147`: `s = clamp(s, −5, 5) * self.unc_weight`.

Tức loss thực tế là `e^{−w·s}·r + w·s`, **không phải** `w·(e^{−s}r + s)`. Hai hàm khác nhau
(cùng đúng ở w=0 và w=1, khác ở giữa). Ngoài ra **gate không hề bị ramp** — từ step 0 gate
đã dùng `s` thô đầy đủ (`aufe_heads.py:76`), nên trong epoch 0 (`w=0`) `H_unc` chỉ nhận
gradient qua đường gate chứ không qua loss. Paper không nói điều này.

→ Sửa câu thành: *"we ramp the predicted log-variance itself, s_i ← min(1, e/5)·s_i, inside
the loss over the first five epochs; the gate consumes the unramped s_i throughout."*

### C2. Clamp `s ∈ [−5,5]` chỉ áp trong loss, không áp ở gate và ở `unc_map`

- Paper §IV-A dòng 362-363 và Alg.1 dòng 5 đặt clamp ngay tại `s_i ← H_unc(z_i)`, hàm ý
  clamp là thuộc tính của head.
- Code: clamp **chỉ** ở `losses_q4.py:147`. `aufe_heads.py:75-77` đưa `s` **thô** vào gate,
  và `transformer_q4.py:119` export `s` thô ra `unc_map` — nghĩa là **Fig. 3 vẽ `s_i` chưa
  clamp**.

Thực tế vô hại (dải quan sát được là ≈ [−2.67, −1.79], results.md:120, nằm trong clamp), nhưng
mô tả không đúng code. → Sửa: "clamped to [−5,5] **inside the loss**".

---

## D. SIÊU THAM SỐ CÓ TRONG CODE MÀ PAPER KHÔNG NÊU

Không phải sai, nhưng là lỗ hổng tái lập — reviewer Q4 vẫn có thể hỏi:

| Tham số | Giá trị trong code | Paper |
|---|---|---|
| **`λ_a`** (trọng số residual thẩm mỹ) | **1.0** (`train_q4.py:137`) | ✗ chỉ xuất hiện là ký hiệu trong Eq.(5), **không có giá trị số ở đâu** — nghiêm trọng nhất trong nhóm này |
| `gate_alpha` init | 1.0 (`aufe_heads.py:39`) | ✗ (chỉ nêu β qua σ(4)) |
| EMA decay / cadence | `beta=0.995, update_every=10` (`train_q4.py:328`) | ✗ — EMA là trung tâm của phương pháp |
| lr / lr_backbone / scheduler / clip / seed | 1e-4 / 1e-5 / StepLR drop@30 / 0.1 / 42 | ✗ (chỉ nêu "0.1× base LR cho AUFE params") |
| `aes_dim`, PCA fit trên 200 ảnh | 32, `--pca_sample 200` | aes_dim ✔ (32-d); số ảnh fit PCA ✗ |
| `unc_ramp_epochs` = 5 | ✔ có nêu ("five epochs") | ✔ |

→ Khuyến nghị: thêm một bảng hyperparameter nhỏ vào §V, hoặc một đoạn "Implementation
details". Chi phí thấp, bịt gần hết nhóm D.

---

## E. RỦI RO TRONG CODE (không phải mismatch, nhưng có thể sinh số sai)

### E1. `modal_app.evaluate()` mặc định `preset="R4"` bất kể `run_name`

`modal_apps/034-q4/modal_app.py:180-189`:

```python
def evaluate(run_name: str, preset: str = "R4"):
    ...  *PRESETS[preset] ...  "--resume", f"{out_dir}/checkpoint.pth"
```

Nếu gọi `modal run ...::evaluate --run-name R0` mà **quên** `--preset R0`, model sẽ được
build với `enable_aes=1, enable_unc=1`. Checkpoint vẫn load sạch (`AUFEHeads` luôn được
khởi tạo trong `TransformerQ4.__init__` bất kể switch, nên key khớp, `strict=False` không
báo gì) — nhưng **forward path khác lúc train**: R0 huấn luyện với `u = z`, còn eval sẽ chạy
`u = 0.982·z` (theo đúng cơ chế B1). Số của baseline sẽ bị lệch một cách **âm thầm**.

**Không có bằng chứng việc này đã xảy ra.** Ngược lại có bằng chứng gián tiếp là số đúng:
`R0` total loss trong bảng = **1.0262**, trùng với "R0 loss~1.026" mà audit-log dòng 6 ghi từ
vòng `evaluate()` **bên trong** training loop (`train_q4.py:388`) — vòng đó luôn build đúng
theo args của chính run. Hai nguồn khớp nhau ⇒ nhiều khả năng preset đã được truyền đúng.

**Vá đề nghị** (rẻ, xoá hẳn lớp rủi ro): đọc switch từ chính checkpoint thay vì tham số CLI —
`train_q4.py:375` đã lưu `'args': vars(args)`, nên:

```python
ck = torch.load(f"{out_dir}/checkpoint.pth", map_location="cpu", weights_only=False)
a = ck["args"]
preset_args = ["--enable_aes", str(a["enable_aes"]),
               "--enable_unc", str(a["enable_unc"]),
               "--rank_coef", str(a["rank_coef"])]
```

Áp dụng tương tự cho `heatmap()` (hiện default `run_name="R3", preset="R3"` — khớp, nhưng
cùng dạng footgun).

### E2. Ghi chú nhỏ (không cần hành động)

- `loss_tokens`/total loss là **tổng theo batch**, không phải trung bình
  (`losses_q4.py:148` cộng dồn qua `range(len(token_pre))`) — kế thừa nguyên si upstream.
  Cả 5 run cùng batch size nên so sánh nội bộ không bị ảnh hưởng, và paper đã dặn không so
  total loss giữa các run. Chỉ cần biết khi diễn giải giá trị tuyệt đối.
- Fig. 3 lấy **8 ảnh test đầu tiên theo thứ tự tuần tự** (`SequentialSampler`,
  `make_heatmap.py:250-258`), montage hiện 6 ảnh đầu. Đây là điểm **tốt** (không cherry-pick)
  mà caption chưa nói — nên bổ sung một mệnh đề "the first six test images in dataset order".
- `build_q4` không truyền `rank_max_pairs`/`s_clamp` nên luôn dùng default 512/5.0 — đúng
  bằng giá trị paper công bố, nhưng không đổi được qua CLI.

---

## Việc cần làm, theo thứ tự ưu tiên

1. **Sửa B1** ở 4 vị trí (Abstract, Intro, §IV-B, Alg.1) — đây là overclaim duy nhất có thể
   bị reviewer bắt trực tiếp bằng cách đọc `tests/test_sanity.py`.
2. **Sửa B2** ở 2 vị trí — thay điều kiện âm bằng `r_i < −s_i e^{s_i}` / `1 + log r_i < 0`.
3. **Sửa C1, C2** — một câu mỗi chỗ.
4. **Thêm λ_a = 1.0** vào §V (bắt buộc; hiện tại Eq.(5) có ký hiệu không có giá trị) và
   cân nhắc bảng hyperparameter đầy đủ.
5. **Vá E1** trong `modal_app.py` trước khi repo public.
6. Bổ sung "first six test images in dataset order" vào caption Fig. 3.

Không có mục nào ở trên đụng tới `notes/claims-ledger.md` C-005: tier vẫn **T1**, band vẫn
**Scopus/Q4**. Đây là lỗi *phát biểu* và *độ chính xác mô tả*, không phải lỗi kết quả —
mọi con số đo được đều đứng vững.

## Thuật ngữ (Glossary)

| English | Tiếng Việt | Giải thích ngắn |
|---|---|---|
| identity initialisation | khởi tạo đồng nhất | Khởi tạo tham số mới sao cho module mới không đổi hành vi ở step 0 |
| overclaim | tuyên bố quá mức | Câu chữ mạnh hơn bằng chứng code/thực nghiệm cho phép |
| footgun | bẫy tự bắn chân | API có default hợp lệ nhưng dễ dẫn tới kết quả sai một cách âm thầm |
| stationary point | điểm dừng | Nơi đạo hàm bằng 0; ở đây `s* = log r` |
| batch-sum reduction | rút gọn tổng theo batch | Loss cộng dồn qua ảnh trong batch thay vì lấy trung bình |
