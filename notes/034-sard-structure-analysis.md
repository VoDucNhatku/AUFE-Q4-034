# 034 — Phân tích cấu trúc bài mẫu SARD (Springer) & chẩn đoán bản thảo AUFE-Q4

- Nguồn mẫu: `C:\Users\DELL\Downloads\SARD_Springer.pdf` — "Strategic-Robust Credit-Card
  Fraud Detection: Performative Vulnerability, Defense, and Conformal Certification",
  Thu Le, 12 trang, template Springer sn-jnl (single-column).
- Worker: gobal-orchestrator · Ngày: 2026-07-20
- Mục đích: đọc-hiểu cấu trúc + "ngữ cảnh" (cách kể chuyện) của bài mẫu, chẩn đoán vì sao
  `paper/main.tex` hiện tại đọc "dở", và lập kế hoạch viết lại.

---

## 1. Bản đồ cấu trúc bài mẫu SARD

| # | Mục | Độ dài | Chức năng thực sự (không phải tên mục) |
|---|-----|--------|----------------------------------------|
| — | Title | 1 câu, 3 vế "X: A, B, and C" | Nêu đủ 3 đóng góp ngay trên tiêu đề |
| — | Abstract | 1 đoạn đặc | Reframe vấn đề (static → performative) → phát hiện chính KÈM SỐ ("roughly halves recall", "nearly doubles") → câu trung thực chốt: *"Every number comes from executed code on public data."* |
| 1 | Introduction | ~3 đoạn | Mở bằng CẢNH CỤ THỂ (fraudster xé nhỏ giao dịch) → đặt tên framework → gap 1 câu → **"Three questions organise the paper"** (câu hỏi nghiên cứu tường minh) → đóng góp viết thành VĂN XUÔI liền mạch, mỗi đóng góp gắn ngay bằng chứng/con số của nó |
| 2 | Related Work | 3 đoạn chủ đề | Mỗi đoạn = 1 dòng văn liệu, KẾT đoạn bằng câu định vị "what is still missing / what separates our study" |
| 3 | Threat Model & Preliminaries | ~1 trang | Định nghĩa setting bằng văn xuôi trước, ký hiệu sau; metric tổng hợp (robustness summary A) được ĐỊNH NGHĨA tại đây để Results dùng lại |
| 4 | Method | 1 hình pipeline + 1 Algorithm | Fig 1 = workflow end-to-end (có "performative loop" dashed); **Algorithm 1 + walkthrough từng dòng** ("Algorithm 1 reads as follows… the decisive step is line 10"); ý cốt lõi được gọi tên: *"The crux is accumulation"* |
| 5 | Experimental Setup | ~0.5 trang | Gọn: dataset số liệu chính xác, split, seed, hyperparam, sweep; câu tái lập: code/model/figures released |
| 6 | **Results AND Discussion** (GỘP) | ~4 trang, 3 subsection | Mỗi subsection là MỘT PHÁT HIỆN, tiêu đề gần như là claim: 6.1 "Fragility, and the failure of naive retraining" · 6.2 "SARD: a robust and transferable defense" · 6.3 "A calibrated guarantee, and what governs robustness". Fig 2 "headline results" đặt NGAY ĐẦU. Kết quả ÂM (naive retraining có hại) được kể như một ĐÓNG GÓP, không giấu. Đoạn "Several caveats bound our claims" nằm trong chính Results |
| 7 | Conclusion | 1 đoạn | Câu reframe → những gì đã chứng minh → future work → nhắc tái lập |
| — | References | 36 mục | Đủ rộng: nền tảng + SOTA + tool |

Hình/bảng: **4 figure đa panel + 2 bảng + 1 algorithm** trên 10 trang nội dung. Bảng 2 có
mean ± std trên **8 seeds** + paired t-test + Wilcoxon + Wilson CI.

## 2. Tám đặc điểm "ngữ cảnh" làm bài mẫu mạnh (đây mới là cái cần học)

1. **Số nào cũng được kể trong câu văn có diễn giải nhân quả**, không bao giờ đứng trơ
   trong bảng: "a budget of ten (about one feature fully displaced) already lets 63% of
   frauds evade and cuts recall from 0.76 to 0.37". Bảng chỉ là chỗ tra cứu; câu chuyện
   nằm trong prose.
2. **Câu hỏi nghiên cứu tường minh** ở Introduction ("Three questions organise the
   paper") — mọi section sau trả lời đúng 3 câu đó, người đọc luôn biết mình đang ở đâu.
3. **Đóng góp = văn xuôi, mỗi đóng góp dính liền con số/bằng chứng của nó** — không phải
   bullet list "We propose X. We show Y." khô khốc.
4. **Results + Discussion GỘP thành một mạch**, chia subsection theo PHÁT HIỆN (tiêu đề
   mang nội dung claim), không chia theo "loại thí nghiệm".
5. **Kết quả âm được nâng thành đóng góp** ("naive retraining is actively harmful… a
   counter-intuitive result rarely reported") — trung thực trở thành điểm mạnh bán được.
6. **Có mục CƠ CHẾ / "what governs"** (6.3): không dừng ở "cái gì tốt hơn" mà trả lời
   "VÌ SAO", kèm controlled intervention để nói được chữ *causal*.
7. **Giới hạn nói thẳng trong Results** ("Several caveats bound our claims…"), không đợi
   đến Conclusion, và mỗi caveat kèm hướng khắc phục cụ thể.
8. **Hình minh hoạ gánh phần kể chuyện**: Fig 1 pipeline có vòng lặp; Fig 2 "headline"
   ngay đầu Results; algorithm có walkthrough. Người đọc lướt hình + caption là nắm bài.

## 3. Chẩn đoán `paper/main.tex` hiện tại — vì sao đọc "dở"

| # | Lỗi | Hiện trạng của mình | Chuẩn SARD |
|---|-----|---------------------|------------|
| 1 | **0 hình** | Chỉ 1 bảng ablation; không pipeline figure, không plot | 4 figure + 1 algorithm |
| 2 | **Không có Algorithm** | Phương pháp chỉ là chuỗi phương trình rời | Algorithm 1 + walkthrough từng dòng |
| 3 | **Không có câu hỏi nghiên cứu** | Intro theo tỷ lệ 10/40/40/10 nhưng không nêu N câu hỏi tổ chức bài | "Three questions organise the paper" |
| 4 | **Kết quả kể mỏng** | Bảng + mô tả ngắn; số ít được diễn giải nhân quả trong câu | Mỗi số nằm trong câu có nghĩa vận hành |
| 5 | **Experiments / Discussion tách rời** | 2 section, Discussion đứng riêng lặp lại bảng | Gộp "Results and Discussion", subsection = phát hiện |
| 6 | **3 subsection RỖNG chỉ chứa \TODO** | "GAICD accuracy metrics", "Cross-dataset", "Qualitative" là các mục trống toang | Caveat gói thành 1 đoạn văn trong Results; không có mục rỗng |
| 7 | **Kết quả âm bị kể như điểm trừ** | class_error xấu đi ở R2–R4 nêu như hạn chế | SARD kể negative result như phát hiện đáng đăng (trade-off localisation↔classification là một FINDING) |
| 8 | **Thiếu mục "vì sao"** | Discussion giải thích loss âm nhưng chưa thành mục cơ chế có cấu trúc | 6.3 "what governs robustness" |
| 9 | **Mỏng toàn cục** | 4 trang, đoạn ngắn | 10 trang nội dung, đoạn TEEL 120–200 từ |
| 10 | Template | IEEEtran 2 cột (user đã chọn) | Springer sn-jnl 1 cột — nếu venue đích là Springer thì phải đổi class |

Lỗi 1–2 và 4–8 là **lỗi viết** — sửa được ngay bằng dữ liệu thật đang có. Lỗi thống kê
(1 seed, chưa có Acc$_{K/N}$) là **lỗi thí nghiệm** — viết lại không tự khắc phục, vẫn
giữ [TODO] trung thực.

## 4. Kế hoạch viết lại (map cấu trúc SARD → nội dung AUFE-Q4 thật)

| Mục mới | Nội dung lấy từ đâu (chỉ dữ liệu thật) |
|---------|----------------------------------------|
| Title 3 vế | "…: Partial Gains, Localisation–Classification Trade-off, and …" (chốt sau khi thân bài xong — viết cuối cùng theo thứ tự thầy) |
| Abstract | Reframe (extrapolation coi mọi hướng như nhau → 3 tín hiệu rẻ) + số thật (−12.7%/−12.3% bbox/giou; class_error 0.1834 vs 0.1891) + câu trung thực "every number from executed runs" + nói thẳng partial |
| Intro | Cảnh cụ thể (khung ảnh bị cắt cụt ở biên) → **3 câu hỏi**: (1) aesthetic prior có giúp extrapolation? (2) uncertainty weighting có giúp? (3) ranking có kéo lại phần mất? → đóng góp văn xuôi gắn số |
| Related | Giữ (đã pass synthesis scan), thêm câu "what separates our study" cuối mỗi đoạn |
| Preliminaries | Giữ, định nghĩa metric so sánh tại đây (vì sao total loss KHÔNG so sánh được giữa run — chuyển từ Discussion lên) |
| Method | + **Fig 1 pipeline TikZ** (thiết kế MỚI, không mirror hình UNIC — luật đạo văn hình) + **Algorithm 1** (vòng train: teacher precompute → identity-init → gate → loss) + walkthrough; gọi tên crux: "identity initialisation makes step 0 the baseline" |
| Setup | Gọn lại kiểu SARD + câu tái lập (code/log paths) |
| **Results and Discussion (GỘP)** | 6.1 "Localisation improves under every variant" (bbox/giou kể chuyện + bảng) · 6.2 "The classification trade-off" (kết quả âm kể như finding: R2–R4 class_error xấu đi, L_rank kéo lại 0.2092<0.2149 nhưng không vượt R0) · 6.3 "Why the loss goes negative, and what the gate learns" (cơ chế) · đoạn caveats + [TODO] Acc/FLMS/heatmap gói vào cuối 6.x — xoá 3 subsection rỗng |
| Conclusion | 1 đoạn kiểu SARD |
| Figure thật có thể thêm NGAY không cần chạy mới | Vẽ **training/val curve per-epoch từ log.txt thật** trên volume Modal (loss_bbox/giou theo epoch, 5 run) — dữ liệu đã tồn tại, không bịa; heatmap s_i vẫn [TODO] vì cần inference run |

Điều KHÔNG đổi khi viết lại: mọi con số verbatim từ `034-q4-results.md`; tier T1/Q4
(C-005); tag provenance; [TODO] cho metric chưa đo; UNIC/ không đụng.

## 5. Một quyết định cần user chốt

- **Template**: giữ IEEEtran 2 cột (đã chọn trước đó) hay đổi sang **Springer sn-jnl
  1 cột như bài mẫu**? Nếu venue thầy nhắm là Springer (bài mẫu gợi ý vậy) thì nên đổi
  class ngay từ bản viết lại để khỏi format hai lần.

## Thuật ngữ (Glossary)

| English | Tiếng Việt | Giải thích ngắn |
|---|---|---|
| research questions | câu hỏi nghiên cứu | 2–3 câu hỏi tường minh ở Intro tổ chức toàn bài |
| headline figure | hình chủ đạo | Figure tổng kết phát hiện chính, đặt ngay đầu Results |
| negative result | kết quả âm | Phát hiện "không cải thiện / có hại" — kể như đóng góp, không giấu |
| finding-titled subsection | subsection mang tên phát hiện | Tiêu đề subsection là claim, không phải loại thí nghiệm |
| walkthrough | diễn giải từng dòng | Đoạn văn giải thích Algorithm theo số dòng |
