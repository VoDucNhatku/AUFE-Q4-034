# 034 — AUFE-Q4 Ablation Results (REAL, final — v2 corrected 2026-07-21)

- Paper id: 034 · UNIC — "Beyond Image Borders" (AUFE-Q4 extension, claims ledger C-005, tier T1, venue band Scopus/Q4)
- Worker: gobal-orchestrator · Date: 2026-07-20 (results) · 2026-07-21 (metric-identity correction)
- Source of numbers: Modal `evaluate()` runs (A10G, `--eval`, checkpoint epoch 39) — raw untruncated stats saved at
  `C:\Users\DELL\AppData\Local\Temp\claude\D--CPV-VIP\27890f02-64ca-4980-9eeb-695588d6563f\scratchpad\eval_stats_raw.txt`
  (session-scoped scratchpad from a prior run; not guaranteed to still exist — the numbers below are the
  durable copy).
- Training: 5 runs × 40 epochs, identical data/hyperparameters except the ablation flags; volume `unic-q4:/checkpoints/{R0..R4}`.

## SỬA LỖI ĐỌC NGƯỢC METRIC (2026-07-21) — đọc kỹ trước khi dùng bảng bên dưới

**Không có số nào trong bảng bị đổi.** Chỉ sửa TÊN CỘT và CHIỀU so sánh của 4 cột
`class_error*`. Nguồn gốc lỗi: code UNIC gốc (`UNIC/models/conditional_detr.py:243-246`,
hàm `loss_labels`) gán kết quả của `accuracy_best`/`accuracy_best_10`
(`UNIC/util/misc.py:457-530`) vào field tên `class_error*` — tên kế thừa từ quy ước DETR
gốc ("thấp hơn = tốt hơn"), nhưng nội dung thực tế của `accuracy_best`/`accuracy_best_10`
là: lấy khung dự đoán tự tin nhất của model (K=1), so IoU với top-5 (hoặc top-10) khung
được người chấm MOS cao nhất (N=5/10), tính tỉ lệ "trúng" trên 349 ảnh test
(`global_avg_true = self.total/349`, `util/misc.py:82`) — **đây chính là định nghĩa
Acc_K/N chuẩn của GAIC/GAICD, một accuracy (CAO HƠN = TỐT HƠN), không phải error.**
`SetCriterionQ4` (`UNIC_Q4/losses_q4.py`) kế thừa nguyên `loss_labels` từ
`SetCriterion` gốc, không override — nên lỗi đọc ngược này áp dụng cho cả 5 run
R0–R4 dưới đây. Bằng chứng chéo: paper UNIC gốc báo "Acc1/5 (ε=0.85) = 59.0%"
(`notes/034-overview.md`); R0 ở đây = 47.85% — cùng thang, thấp hơn hợp lý (tập
init_view con nhỏ hơn + chỉ 40 epoch). Đã sửa lại đúng trong `paper/main.tex` v3
(Section III + Table I + VI-B) và biên dịch lại sạch (0 lỗi, 0 undefined ref).

**Mapping đúng:**
| Tên cột cũ (sai) | Tên đúng | Chiều đúng |
|---|---|---|
| `class_error` | Acc₁/₅ @ IoU 0.90 | ↑ cao hơn = tốt hơn |
| `class_error_85` | Acc₁/₅ @ IoU 0.85 | ↑ cao hơn = tốt hơn |
| `class_error_75` | Acc₁/₁₀ @ IoU 0.90 | ↑ cao hơn = tốt hơn |
| `class_error_70` | Acc₁/₁₀ @ IoU 0.85 | ↑ cao hơn = tốt hơn |
| `loss_bbox`, `loss_giou` | (không đổi) | ↓ thấp hơn = tốt hơn (không bị ảnh hưởng) |

## Cấu hình ablation (ablation matrix)

| Run | enable_aes | enable_unc | rank_coef | Ý nghĩa |
|---|---|---|---|---|
| R0 | 0 | 0 | 0 | baseline UNIC (fixed) |
| R1 | 1 | 0 | 0 | + aesthetic residual |
| R2 | 0 | 1 | 0 | + heteroscedastic uncertainty |
| R3 | 1 | 1 | 0 | AUFE core (aes + unc) |
| R4 | 1 | 1 | 0.1 | full Q4 (+ L_rank) |

## Bảng kết quả test (349 ảnh, split `instances_test.json`)

Cột 2-5 (tên gốc `class_error*`) = **Acc_K/N, cao hơn = tốt hơn** (xem sửa lỗi ở trên).
Cột `loss_bbox`/`loss_giou` = thấp hơn = tốt hơn (không đổi). Cột `loss (total)`/`loss_tokens`
không so sánh được giữa run bật/tắt uncertainty (xem caveat bên dưới).

| Run | Acc₁/₅@.90 (cũ: class_error) | Acc₁/₅@.85 (cũ: _85) | Acc₁/₁₀@.90 (cũ: _75) | Acc₁/₁₀@.85 (cũ: _70) | loss (total) | loss_ce | loss_bbox | loss_giou | loss_tokens |
|---|---|---|---|---|---|---|---|---|---|
| R0 | 0.1891 | 0.4785 | 0.2579 | 0.5960 | 1.0262 | 0.0207 | **0.0848** | **0.0463** | 0.1125 |
| R1 | 0.1834 | 0.5415 | 0.2665 | 0.6734 | 0.9668 | 0.0220 | 0.0755 | 0.0417 | 0.1199 |
| R2 | 0.1977 | 0.5186 | 0.2722 | 0.6504 | −3.0790 | 0.0217 | 0.0784 | 0.0434 | −3.9460 |
| R3 | **0.2149** | **0.5645** | **0.2951** | **0.7192** | −2.5476 | 0.0230 | **0.0740** | **0.0406** | −3.3949 |
| R4 | 0.2092 | 0.5014 | 0.2808 | 0.6246 | −2.5652 | 0.0220 | 0.0765 | 0.0428 | −3.4282 |

(In đậm = tốt nhất cột đó, đúng chiều: 4 cột Acc là ↑, loss_bbox/loss_giou là ↓. R3 thắng cả 6/6.)

## Đánh giá trung thực (v2, đã sửa chiều đọc — bản v1 dưới đây bị SAI, xem lý do ở đầu file)

Ba kịch bản đã cam kết trước khi chạy: (a) R4 > R0 toàn diện · (b) cải thiện một phần · (c) R4 ≤ R0.
**Đọc đúng chiều (Acc cao hơn = tốt hơn), kết quả gần với (a) hơn nhiều so với kết luận (b) của bản v1:**

1. **Hồi quy hộp (box regression) cải thiện NHẤT QUÁN ở cả 4 biến thể** (không đổi so với v1).
   R3 tốt nhất: `loss_bbox` 0.0740 (−12.7% so với R0 0.0848), `loss_giou` 0.0406 (−12.3% so với 0.0463).
2. **Acc_K/N (ranking accuracy) cải thiện ở R2, R3, R4 trên CẢ 4 ngưỡng** — không phải "chỉ R1"
   như v1 từng ghi (đó là hệ quả của lỗi đọc ngược chiều). R3 thắng baseline mạnh nhất trên cả 4:
   0.2149>0.1891, 0.5645>0.4785, 0.2951>0.2579, 0.7192>0.5960.
3. **R3 thắng baseline R0 trên TOÀN BỘ 6/6 metric** (4 Acc + 2 loss) — cấu hình tốt nhất tổng thể.
4. **R1 (aesthetic-only) thắng baseline ở 3/4 cột Acc**, chỉ hụt đúng 1 cột — Acc₁/₅@0.90
   (0.1834 vs 0.1891, chênh 0.0057) — mức chênh này nằm trong phạm vi nhiễu do chỉ chạy 1 seed,
   KHÔNG kết luận là "kém hơn thật".
5. **Không còn bằng chứng cho "trade-off classification"** mà v1 từng báo cáo ở mục 3 cũ (xem bên
   dưới) — đó là hệ quả trực tiếp của lỗi đọc ngược chiều metric, không phải một phát hiện thật.

**Không có kết quả nào bị bịa; mọi số khớp nguyên văn `eval_stats_raw.txt` — chỉ tên cột và chiều
so sánh được sửa lại cho đúng, bản thân số liệu không đổi giữa v1 và v2.**

<details><summary>Bản v1 (SAI, giữ lại để đối chiếu lịch sử — không dùng để trích dẫn)</summary>

1. Hồi quy hộp (box regression) cải thiện NHẤT QUÁN ở cả 4 biến thể — mục này ĐÚNG, không đổi.
2. "Phân loại (class_error) chỉ R1 thắng baseline (0.1834 < 0.1891)... Ở ngưỡng cao (`class_error_85`,
   `class_error_70`) R0 vẫn tốt nhất." — SAI: đây là do đọc `class_error*` như error (thấp=tốt) trong
   khi bản chất là Acc_K/N (cao=tốt); đọc đúng chiều thì R0 tệ nhất ở cả 4 cột này, R3 tốt nhất.
3. "Trade-off rõ: thêm uncertainty (R2/R3/R4) giúp định vị hộp nhưng làm lệch phân loại" — SAI theo
   cùng lý do; không có trade-off, R2/R3/R4 thắng baseline ở cả localisation lẫn ranking accuracy.

</details>

## Hai caveat BẮT BUỘC ghi trong bài báo

- **Loss tổng âm ở R2/R3/R4 là đúng toán học, KHÔNG phải lỗi**: heteroscedastic NLL
  `exp(−s)·r + s` [cited Kendall & Gal 2017] có thể âm khi s < 0; vì vậy **không so sánh
  chất lượng bằng total loss / loss_tokens giữa các run bật/tắt uncertainty** — chỉ so bằng
  4 cột Acc_K/N (cao=tốt) + loss_bbox, loss_giou (thấp=tốt) (thang đo chung).
- **Quy mô dữ liệu**: loader dùng `instances_train.json` = **1939 ảnh train** /
  `instances_test.json` = **349 ảnh test** — tập con init_view của GAICD gốc 2636/500
  (thiết kế upstream UNIC: chỉ ảnh có init crop). Cả 5 run dùng chung JSON → ablation nội bộ
  nhất quán; bài báo phải khai đúng "1939/349 (init_view subset of GAICD)".

## Ý nghĩa cho bản thảo Q4 (giữ đúng tier T1 / C-005)

- Claim bảo vệ được (v2, đã sửa): "AUFE cải thiện nhất quán chất lượng hồi quy hộp (−12.7% bbox,
  −12.3% GIoU ở cấu hình R3) VÀ ranking accuracy chuẩn GAIC (Acc₁/₅, Acc₁/₁₀ tại IoU 0.90/0.85)
  trên GAICD init_view subset; cấu hình R3 (aesthetic+uncertainty) thắng baseline trên toàn bộ
  6/6 metric đo được." — đúng phạm vi T1 (loss/training trick, không đổi kiến trúc), KHÔNG nâng
  tier vì kết quả tốt hơn — vẫn chỉ là recipe-level, không đổi kiến trúc.
- KHÔNG claim: SOTA, "vượt trội mọi baseline khác trong ngành" (chưa so với GAIC/CACNet/số của
  chính UNIC gốc trên full GAICD — subset khác nhau), hay bất kỳ metric chưa đo (FLMS, seeds
  vẫn [TODO], xem `paper/main.tex` §Caveats).
- **Heatmap $s_i$: ĐÃ CÓ (2026-07-24)** — không còn [TODO]. Sinh bằng
  `modal run modal_apps/034-q4/modal_app.py::heatmap --run-name R3` (inference thuần trên
  checkpoint R3 epoch 39, `UNIC_Q4/make_heatmap.py`), hình lưu ở
  `paper/figures/heatmaps_R3/` và đã vào bản thảo là **Fig. 3**. Dải $s_i$ trên vành biên
  khoảng $[-2.67, -1.79]$, tái lập y hệt qua 2 lần chạy độc lập.
  Mức claim cho phép: **quan sát định tính**, KHÔNG phải phép đo — 6 ảnh, 1 seed, và đăng ký
  toạ độ ở độ phân giải outpaint grid chứ không pixel-exact. Việc còn lại là kiểm chứng
  **định lượng** tương quan $s_i$ ↔ độ giàu cấu trúc ở biên.
- Bảng trên + phân tích đã đủ vật liệu cho section Experiments + Ablation của một bài Scopus/Q4
  theo band đã chốt ở ledger C-005 — việc sửa chiều đọc metric KHÔNG đổi novelty tier (T1) hay
  venue band, chỉ đổi độ mạnh của evidence (từ "cải thiện một phần" sang "cải thiện gần như toàn diện").

## Bổ sung 2026-07-25 — IoU từng ảnh trên 20 ảnh test đầu (chọn panel cho Fig. 1)

Sinh bởi `UNIC_Q4/make_heatmap.py` (đã bổ sung tính IoU + vẽ khung GT xanh) qua
`modal run modal_apps/034-q4/modal_app.py::heatmap --run-name R3 --num-images 40 --clean-too
--save-name R3_pick`, checkpoint R3 epoch 39, `missing=0 unexpected=0`.
Quét được **20 ảnh đầu** của test split (theo `SequentialSampler`, không chọn lọc).

**Đây KHÔNG phải metric benchmark.** Nó là IoU(crop top-1, crop GT có MOS cao nhất) —
cùng thống kê với `notes/034-q4-results.md` §"Bổ sung 2026-07-24", chỉ khác là per-image.
Metric của benchmark vẫn là `Acc_K/N`. Mục đích duy nhất: **chọn một panel minh hoạ** cho
hình pipeline, và khai báo rõ việc chọn đó trong caption thay vì giấu.

| Hạng | image_id | IoU | | Hạng | image_id | IoU |
|---|---|---|---|---|---|---|
| 1 | **212000** | **0.9311** | | 11 | 219637 | 0.7944 |
| 2 | 211144 | 0.9068 | | 12 | 210333 | 0.7831 |
| 3 | 212005 | 0.8786 | | 13 | 215046 | 0.7775 |
| 4 | 213822 | 0.8559 | | 14 | 212601 | 0.7673 |
| 5 | 218904 | 0.8442 | | 15 | 219695 | 0.7533 |
| 6 | 215516 | 0.8429 | | 16 | 219853 | 0.7424 |
| 7 | 215736 | 0.8311 | | 17 | 213269 | 0.7139 |
| 8 | 213811 | 0.8294 | | 18 | 211117 | 0.6974 |
| 9 | 218744 | 0.8098 | | 19 | 216186 | 0.6883 |
| 10 | 218358 | 0.8027 | | 20 | 217386 | 0.6662 |

- **Trung vị = 0.7944** (hạng 11). Con số `0.93` và `0.79` trong caption Fig. 1 lấy từ đây.
- Ảnh chọn: **212000** — cao nhất, VÀ nằm sẵn trong 8 ảnh của Fig. 3 (là panel thứ 4),
  nên Fig. 1 và Fig. 3 dùng chung một ảnh, bạn đọc nối được hai hình.
- Biên vượt của crop top-1 ảnh 212000: `L/T/R/B = +0.037/−0.036/−0.090/−0.012`
  (dương = ra ngoài) → chỉ vượt **biên trái, 3.7% canvas**. Đây là nguồn của câu
  "crosses the left border by 3.7%" trong caption.
- **Fig. 3 KHÔNG đổi**: vẫn là 6 ảnh đầu theo thứ tự dataset, không chọn lọc, không vẽ
  khung GT. Lần chạy này ghi ra thư mục riêng `/vol/heatmaps/R3_pick` và
  `/vol/heatmaps/R3_input` nên artifact gốc `/vol/heatmaps/R3` không bị đè.

### SỬA MỘT CLAIM CŨ: tỉ lệ crop vượt biên (8 ảnh → 20 ảnh)

Caption Fig. 3 trước đây ghi *"In all eight images we rendered, the top-1 crop crosses at
least one border, by up to 5.4% of the canvas"*. Câu đó **đúng với 8 ảnh** của lần chạy
2026-07-24, nhưng mẫu 20 ảnh lần này cho thấy nó **không khái quát được**:

| | 8 ảnh (2026-07-24) | 20 ảnh (2026-07-25) |
|---|---|---|
| Vượt ít nhất 1 biên | 8/8 (100%) | **18/20 (90%)** |
| Không vượt biên nào | 0 | **2** — `215516`, `218904` |
| Vượt xa nhất | 5.4% canvas (`212601`) | **14.3% canvas** (`217386`) |

Biên vượt của 2 ảnh không vượt (dương = ra ngoài):
`215516: L/T/R/B = −0.026/−0.019/−0.004/−0.003` · `218904: −0.029/−0.026/−0.056/−0.081`.

Ghi chú: **14.3% chính là toàn bộ bề rộng vành ngoại suy** (0.2/1.4 = 0.1428), tức crop của
`217386` chạm đúng mép ngoài cùng mà model có thể đề xuất — không phải lỗi tràn.

→ Caption Fig. 3 đã sửa thành "18 trong 20 ảnh… tối đa 14.3%". Số cũ (8/8, 5.4%) không sai
tại thời điểm viết, nhưng mẫu lớn hơn cho kết luận đúng hơn nên phải dùng mẫu lớn hơn.

## Thuật ngữ (Glossary)

| English | Tiếng Việt | Giải thích ngắn |
|---|---|---|
| Acc_K/N | Độ chính xác K/N | Chuẩn GAIC: khung dự đoán top-K của model có trúng (IoU≥ngưỡng) một trong top-N khung người chấm cao nhất không; ở đây K=1, N=5 hoặc 10 |
| metric mislabelling | đặt sai tên metric | `class_error*` trong code UNIC gốc thực chất tính Acc_K/N (cao=tốt), không phải error (thấp=tốt) — lỗi kế thừa tên biến, đã sửa 2026-07-21 |
| heteroscedastic NLL | NLL phương sai thay đổi | exp(−s)·r + s; có thể âm hợp lệ |
| init_view subset | tập con init_view | Ảnh GAICD có sẵn init crop (1939/349) |

## Bổ sung 2026-07-24 — IoU trung bình với GT (đo mới, KHÔNG phải metric của GAIC)

Thống kê **của riêng ta**, không phải chuẩn benchmark: IoU giữa crop top-1 của model và
crop GT có MOS cao nhất, trung bình trên **toàn bộ 349 ảnh test**. Sinh bởi
`UNIC_Q4/make_comparison.py` (checkpoint epoch 39, cả 5 run load `missing=0 unexpected=0`).

| Run | mean IoU | median IoU |
|---|---|---|
| R0 Baseline | 0.7972 | 0.7966 |
| R1 Aes-only | **0.7992** | 0.7990 |
| R2 Unc-only | 0.7956 | 0.7963 |
| R3 AUFE | 0.7980 | **0.7995** |
| R4 AUFE+Rank | 0.7911 | 0.7975 |

**Đọc đúng:** cả 5 biến thể **hoà nhau** trên thước đo này — toàn dải chênh 0.008, R3 hơn R0
đúng 0.0008. Với 1 seed, đây là **nhiễu, không phải cải thiện**.

**KHÔNG mâu thuẫn bảng chính.** `Acc_K/N` hỏi "top-1 có trúng một trong top-N crop MOS cao
nhất tại ngưỡng IoU không" — đo có ngưỡng + có thứ hạng; còn cột này chỉ đo IoU trung bình
với **một** crop tốt nhất, bỏ qua ngưỡng lẫn thứ hạng. Hai lăng kính khác nhau, R3 thắng ở
lăng kính thứ nhất và hoà ở lăng kính thứ hai.

**Hệ quả cho hình định tính:** crop của 5 biến thể trông gần như y hệt nhau **vì chúng đúng
là như vậy**. Do đó KHÔNG được dựng hình kiểu "crop của ta đẹp hơn" — dữ liệu không đỡ.
Hình `paper/figures/comparison/comparison_disagreement.png` chọn ảnh theo **bất đồng lớn
nhất giữa các run** (tiêu chí trung lập, không thiên vị run nào); trên đúng tập con khó đó
thì **không run nào áp đảo** — Baseline còn thắng vài hàng, R4 tụt xuống IoU 0.30 ở một ảnh.
Nếu đưa hình này vào bài thì phải khai rõ tiêu chí chọn và kể như phân tích bất đồng/thất bại,
tuyệt đối không kể như bằng chứng ưu thế.
