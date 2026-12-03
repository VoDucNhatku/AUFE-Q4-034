# AUFE-Q4 — Aesthetic and Uncertainty-Aware Feature Extrapolation

> **Research status — 2026-12-04:** The owner reports that the manuscript below was rejected at FISAT. Its single-seed tables are historical reports; original R0–R4 checkpoints and raw ablation logs have not been recovered. They do not establish the proposed revision. The current [assessed research plan](notes/plan-aufe-rescue.md) uses U/A/V/O controls and records explicit claim gates. **No new GPU result or improved model is claimed.**
>
> Start with the [research index](notes/INDEX.md), [independent assessment](notes/assess-aufe-rescue.md), [claims ledger](notes/claims-ledger.md), and [reproducible CPU audit](tools/audit_legacy_mechanisms.py). The implementation/manuscript below documents the previous AUFE design. A separate [spatial development pilot](notes/colab-pilot.md) is implemented and CPU-tested; real-data GPU execution remains unverified. The local Claude research suite's 54 skills and 122 supporting files were verified identical in Codex; [audit](notes/evidence/skills-audit.json).

[Open the A/O development pilot in Google Colab](https://colab.research.google.com/github/VoDucNhatku/AUFE-Q4-034/blob/main/notebooks/aufe-spatial-pilot-reproduce.ipynb) — seed101, five epochs per arm; one calibration epoch before continuing. No final-paper results are prefilled.

**Bản thảo:** [`paper/main_lncs.pdf`](paper/main_lncs.pdf) ([nguồn LaTeX](paper/main_lncs.tex), định
dạng Springer LNCS, 13 trang) — *"Aesthetic and Uncertainty-Aware Feature Extrapolation for Unbounded
Image Cropping."* Vo Duc Nhat, FPT University, Ho Chi Minh Campus, Vietnam.
[ORCID 0009-0008-9345-4074](https://orcid.org/0009-0008-9345-4074).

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
forward pass của UNIC gốc (tới một hệ số cổng cố định $0.982$ cho nhánh uncertainty) — nên khác biệt đo
được về sau chỉ đến từ quá trình học, không phải khởi tạo.

## Kết quả (5-way ablation, GAICD init-view test split, 349 ảnh, checkpoint epoch 39)

Ranking accuracy tính theo **phần trăm**, ở hai ngưỡng IoU $\epsilon$ — đúng ký hiệu và thang đo mà
UNIC (Table 1) và GAIC dùng.

| Cấu hình | (preset code) | aes | unc | rank | $\mathrm{Acc}_{1/5}$ ($\epsilon$=0.90) ↑ | $\mathrm{Acc}_{1/5}$ ($\epsilon$=0.85) ↑ | $\mathrm{Acc}_{1/10}$ ($\epsilon$=0.90) ↑ | $\mathrm{Acc}_{1/10}$ ($\epsilon$=0.85) ↑ | loss_bbox ↓ | loss_giou ↓ |
|---|---|---|---|---|---|---|---|---|---|---|
| **Baseline** — UNIC tái lập | `R0` | – | – | – | 18.91 | 47.85 | 25.79 | 59.60 | 0.0848 | 0.0463 |
| **Aes-only** — + đầu ra thẩm mỹ | `R1` | ✓ | – | – | 18.34 | 54.15 | 26.65 | 67.34 | 0.0755 | 0.0417 |
| **Unc-only** — + cổng bất định | `R2` | – | ✓ | – | 19.77 | 51.86 | 27.22 | 65.04 | 0.0784 | 0.0434 |
| **AUFE (ours)** — + cả hai | `R3` | ✓ | ✓ | – | **21.49** | **56.45** | **29.51** | **71.92** | **0.0740** | **0.0406** |
| **AUFE+Rank** — + loss xếp hạng | `R4` | ✓ | ✓ | ✓ | 20.92 | 50.14 | 28.08 | 62.46 | 0.0765 | 0.0428 |

> Tên `R0`–`R4` vẫn là preset CLI và tên thư mục checkpoint trong code; bản thảo dùng tên
> mô tả (Baseline / Aes-only / Unc-only / AUFE / AUFE+Rank) cho dễ đọc.

**AUFE thắng baseline trên toàn bộ 6/6 metric.** $\mathrm{Acc}_{K/N}$ ($\epsilon$) là ranking-accuracy
chuẩn GAIC/GAICD: lấy $K=1$ khung model tự tin nhất, so với top-$N$ khung có MOS cao nhất, tính là trúng
khi IoU vượt ngưỡng $\epsilon \in \{0.85, 0.90\}$, lấy tỉ lệ trên 349 ảnh test — **cao hơn = tốt hơn**.
Bảng này đã sửa một lỗi đọc-ngược-chiều-metric bị phát hiện trong code UNIC gốc (tên biến
`class_error*` thực chất chứa accuracy); chi tiết đầy đủ + bằng chứng ở
[`notes/034-q4-results.md`](notes/034-q4-results.md), giải thích cho người đọc lần đầu ở
[`notes/on-tap-van-dap-aufe-q4.md`](notes/on-tap-van-dap-aufe-q4.md) §5.

### Venue Claim Card
- Novelty tier: **T1** (recipe — 2 head nhỏ + gate + 1 loss term, không đổi kiến trúc extractor/decoder).
- Venue assessment: **not established**. Q1–Q4 are journal quartiles, not conference classifications;
  intervention type alone does not determine publication strength or acceptance.
- Điều kiện còn thiếu trước khi nộp: xem mục Hạn chế bên dưới.

## Hạn chế đã biết (không che giấu — đánh dấu rõ trong bản thảo)

- Mới chạy **1 seed/cấu hình** — chưa có confidence interval; gap nhỏ nhất (R1 tại
  $\mathrm{Acc}_{1/5}$ $\epsilon$=0.90, **0.57 điểm**) nằm trong phạm vi có thể là nhiễu.
- Baseline R0 (18.91/47.85/25.79/59.60) **không so trực tiếp được** với số công bố của UNIC
  (23.2/59.0/32.7/72.8): khác split (init-view subset vs full GAICD), khác ngân sách train (40 vs 50
  epoch), khác phần cứng. Mọi so sánh trong bản thảo là **nội bộ giữa R0–R4**.
- Chưa test cross-dataset (FLMS) — mới có GAICD.
- Aesthetic teacher dùng ở mức patch trong khi model gốc train ở mức ảnh nguyên — off-distribution,
  hiệu quả thực nghiệm (R1) cho thấy vẫn hữu ích nhưng cơ chế chưa giải thích đầy đủ.
- Tương quan giữa $s_i$ (uncertainty) và độ phức tạp cấu trúc vùng bị cắt mới dừng ở quan sát định
  tính trên heatmap (Fig. 2 trong bản thảo), chưa đo định lượng bằng thống kê edge-density.

## Cấu trúc repo

```
UNIC_Q4/          Code mới (không sửa UNIC/ gốc): aufe_heads, transformer_q4, losses_q4,
                  conditional_detr_q4, precompute_teacher, train_q4, tests/
UNIC/             Git submodule → baseline gốc (liuxiaoyu1104/UNIC), KHÔNG sửa đổi
modal_apps/       Modal serverless GPU apps: 034-q4 (ablation), 034-reproduce (baseline train),
                  034-run-results (baseline eval)
paper/
  main_lncs.tex/pdf   Bản thảo CHÍNH (Springer LNCS) — nguồn sự thật duy nhất
  figures/            Hình dùng trong bản thảo (pipeline, heatmap uncertainty, so sánh định tính)
  reports/            Nhật ký các bước biên soạn (citation-guard, self-evaluator, storytelling...)
  archive/            Bản thảo cũ không còn dùng (IEEE, bản tiếng Việt) — giữ tham khảo, không cập nhật
notes/            Nhật ký phân tích + audit-log.md (mọi quyết định + kết quả, append-only)
                  on-tap-van-dap-aufe-q4.md = bản tóm tắt cơ chế + kết quả + giải thích metric
                  cho người đọc lần đầu / buổi vấn đáp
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

## Trích dẫn

This manuscript is unpublished. The owner reports a rejected FISAT submission; rejection does not
constitute acceptance or publication. If referencing the historical draft, use:

```
Vo, D.N. "Aesthetic and Uncertainty-Aware Feature Extrapolation for Unbounded
Image Cropping." Unpublished manuscript, 2026.
https://github.com/VoDucNhatku/AUFE-Q4-034
```

## Ghi nhận (attribution)

`UNIC/` là submodule trỏ về [liuxiaoyu1104/UNIC](https://github.com/liuxiaoyu1104/UNIC) (Apache-2.0),
**không sao chép/sửa đổi** — mọi thay đổi nằm trong `UNIC_Q4/`, một package tách biệt import lại
`models`/`util`/`datasets` gốc qua `path_setup.py`.
