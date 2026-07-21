# AUFE-Q4 — Aesthetic- and Uncertainty-Aware Feature Extrapolation

Mở rộng recipe-level (T1) cho [UNIC](https://github.com/liuxiaoyu1104/UNIC) (Liu et al., ICCV 2023,
*"Beyond Image Borders: Learning Feature Extrapolation for Unbounded Image Composition"*) — bài toán
**unbounded image cropping**: gợi ý khung ảnh vượt ra ngoài biên ảnh đã chụp bằng cách ngoại suy đặc
trưng (feature extrapolation) thay vì sinh pixel giả (out-painting).

Repo này tách riêng từ workspace nghiên cứu tổng (nhiều bài báo khác) để chỉ giữ lại phần liên quan
trực tiếp đến đóng góp AUFE-Q4: code mới, bản thảo, và nhật ký thực nghiệm.

## Đóng góp

UNIC ngoại suy đặc trưng cho vùng ngoài biên ảnh nhưng tin mọi vị trí tưởng tượng như nhau — một mảng
trời trơn (dễ đoán) và một vật thể phức tạp bị cắt cụt (khó đoán) được đối xử ngang nhau cả trong loss
lẫn trong bộ giải mã chấm điểm khung. AUFE chèn thêm đúng **1 điểm** vào pipeline (sau neck, trước
decoder), giữ nguyên kiến trúc extractor/decoder gốc:

- **Aesthetic head** (`H_aes`) — mô tả thẩm mỹ cho từng vùng, học từ LAION-aesthetic predictor (đóng băng).
- **Uncertainty head** (`H_unc`) + **gate** — ước lượng độ tin cậy của vùng ngoại suy (heteroscedastic
  NLL, Kendall & Gal 2017), giảm trọng số vùng không chắc trước khi decoder đọc.
- **Ranking loss** — supervise trực tiếp thứ tự khung theo MOS người chấm (GAIC-style pairwise hinge).

Toàn bộ tham số mới được **identity-initialised**: tại bước 0, mọi cấu hình tính ra đúng bit-for-bit
forward pass của UNIC gốc — nên khác biệt đo được về sau chỉ đến từ quá trình học, không phải khởi tạo.

## Kết quả (5-way ablation, GAICD init-view test split, 349 ảnh, checkpoint epoch 39)

| Run | aes | unc | rank | Acc₁/₅@.90 ↑ | Acc₁/₅@.85 ↑ | Acc₁/₁₀@.90 ↑ | Acc₁/₁₀@.85 ↑ | loss_bbox ↓ | loss_giou ↓ |
|---|---|---|---|---|---|---|---|---|---|
| R0 (baseline) | – | – | – | 0.1891 | 0.4785 | 0.2579 | 0.5960 | 0.0848 | 0.0463 |
| R1 (+aesthetic) | ✓ | – | – | 0.1834 | 0.5415 | 0.2665 | 0.6734 | 0.0755 | 0.0417 |
| R2 (+uncertainty) | – | ✓ | – | 0.1977 | 0.5186 | 0.2722 | 0.6504 | 0.0784 | 0.0434 |
| **R3 (AUFE core)** | ✓ | ✓ | – | **0.2149** | **0.5645** | **0.2951** | **0.7192** | **0.0740** | **0.0406** |
| R4 (full +rank) | ✓ | ✓ | ✓ | 0.2092 | 0.5014 | 0.2808 | 0.6246 | 0.0765 | 0.0428 |

**R3 (aesthetic+uncertainty) thắng baseline trên toàn bộ 6/6 metric.** Acc₁/₅, Acc₁/₁₀ là ranking-accuracy
chuẩn GAIC/GAICD (K=1 model prediction vs top-N MOS-ranked ground truth, cao hơn = tốt hơn) — bảng này đã
sửa một lỗi đọc-ngược-chiều-metric bị phát hiện trong code UNIC gốc; chi tiết đầy đủ + bằng chứng ở
[`notes/034-q4-results.md`](notes/034-q4-results.md). Bản thảo đầy đủ: [`paper/main.pdf`](paper/main.pdf) /
[`paper/main.tex`](paper/main.tex).

### Venue Claim Card
- Novelty tier: **T1** (recipe — 2 head nhỏ + gate + 1 loss term, không đổi kiến trúc extractor/decoder).
- Venue band: **Scopus / IEEE Q4 conference**, không claim Q1/Q4-journal (T1 không đủ điều kiện Q1 nếu
  đứng một mình — cần module-level (T2) hoặc reformulation (T3) mới đủ).
- Điều kiện còn thiếu trước khi nộp: xem mục Hạn chế bên dưới.

## Hạn chế đã biết (không che giấu — đánh dấu rõ trong bản thảo)

- Mới chạy **1 seed/cấu hình** — chưa có confidence interval; gap nhỏ nhất (R1 tại Acc₁/₅@0.90, 0.0057)
  nằm trong phạm vi có thể là nhiễu.
- Chưa test cross-dataset (FLMS) — mới có GAICD.
- Chưa có visualization heatmap cho $s_i$ (uncertainty head).
- Aesthetic teacher dùng ở mức patch trong khi model gốc train ở mức ảnh nguyên — off-distribution,
  hiệu quả thực nghiệm (R1) cho thấy vẫn hữu ích nhưng cơ chế chưa giải thích đầy đủ.

## Cấu trúc repo

```
UNIC_Q4/          Code mới (không sửa UNIC/ gốc): aufe_heads, transformer_q4, losses_q4,
                  conditional_detr_q4, precompute_teacher, train_q4, tests/
UNIC/             Git submodule → baseline gốc (liuxiaoyu1104/UNIC), KHÔNG sửa đổi
modal_apps/       Modal serverless GPU apps: 034-q4 (ablation), 034-reproduce (baseline train),
                  034-run-results (baseline eval)
paper/            Bản thảo IEEE (main.tex/main.pdf) + reports/ (citation-guard, self-evaluator...)
notes/            Nhật ký phân tích + audit-log.md (mọi quyết định + kết quả, append-only)
local_output/     Log train baseline UNIC cục bộ (50/50 epoch, không NaN)
assets/images/    Ảnh minh hoạ input/crop/predicted box
```

## Setup & tái lập

```bash
git clone --recurse-submodules <URL repo này>
cd AUFE-Q4-034
# UNIC_Q4/path_setup.py mong đợi UNIC/ là thư mục anh em (sibling), submodule đã đặt đúng chỗ.

# Chạy trên Modal (cần tài khoản Modal + `modal token new`):
modal_apps\setup_modal.bat
modal_apps\upload_034_data.bat        # upload GAICD lên Modal volume
modal_apps\run_034_full_auto.bat      # train + eval toàn bộ R0-R4 ablation
```

Chi tiết pipeline từng bước: [`notes/034-q4-code-report.md`](notes/034-q4-code-report.md),
[`notes/034-q4-mechanism.md`](notes/034-q4-mechanism.md).

## Ghi nhận (attribution)

`UNIC/` là submodule trỏ về [liuxiaoyu1104/UNIC](https://github.com/liuxiaoyu1104/UNIC) (Apache-2.0),
**không sao chép/sửa đổi** — mọi thay đổi nằm trong `UNIC_Q4/`, một package tách biệt import lại
`models`/`util`/`datasets` gốc qua `path_setup.py`.
