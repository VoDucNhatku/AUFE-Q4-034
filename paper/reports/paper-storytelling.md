# paper-storytelling — 034 AUFE-Q4 → Springer LNCS

- Paper id: 034 · Skill: `paper-storytelling` mode `rewrite` (lớp trình bày) · Ngày: 2026-08-03
- Nguồn: `paper/main.tex` (IEEEtran conference, v3) · Bài mẫu tham chiếu: SARD (Springer sn-jnl)
- Đầu ra: **`paper/main_lncs.tex` → `paper/main_lncs.pdf` (15 trang)**
- Claims ledger: **C-005, tier T1, band Scopus/Q4 — KHÔNG đổi**

---

## 1. Hai quyết định đã chốt với người dùng trước khi viết

| Quyết định | Chọn | Lý do |
|---|---|---|
| Lớp Springer | **`llncs`** (không phải `sn-jnl`) | `sn-jnl.cls` **không có trong máy và không có trong kho MiKTeX** (chỉ Springer Nature tự phát hành qua zip). `llncs` đã cài sẵn, biên dịch được ngay, và là kỷ yếu hội nghị Springer được Scopus index → khớp band đang ghi ở C-005 |
| Hình so sánh 5 ca bất đồng (Fig. 4 bản IEEE) | **Gỡ khỏi bản thảo** | Lời khai "năm biến thể hoà nhau" đã nằm ở Table 2 đo trên **cả 349 ảnh**, mạnh hơn hình 5 ảnh chọn tay. Phát hiện định tính được **giữ nguyên trong văn xuôi** §6.4, không mất nội dung |

> Câu hỏi template này đã treo từ 2026-07-20 (`notes/034-sard-structure-analysis.md` §5) và nay
> mới được trả lời.

## 2. Phần GIỮ NGUYÊN (không đụng)

**Cấu trúc kể chuyện SARD đã áp dụng từ 2026-07-20** — bản chuyển đổi này không viết lại cấu
trúc, vì nó đã đạt: research questions tường minh ("Three questions organise this paper"),
contributions viết thành văn xuôi gắn số, Results+Discussion gộp với subsection mang tên phát
hiện, Algorithm 1 + walkthrough gọi tên "the decisive step is line 1", caveats là một đoạn văn
trong Results (không có mục rỗng), Conclusion tách "breadth of evidence" khỏi "change in kind".

Giữ nguyên tuyệt đối: **mọi con số, mọi phương trình, mọi khoá trích dẫn, mọi độ mạnh claim và
mọi hedge**.

## 3. Phần ĐÃ ĐỔI (chỉ lớp trình bày)

| # | Thay đổi | Ghi chú |
|---|---|---|
| 1 | `IEEEtran` → `llncs[runningheads]`; author block → `\institute`/`\email`; `\keywords` LNCS; thêm `\titlerunning`/`\authorrunning` | canvas 516pt → **347pt (12.2cm)**, xác nhận hai nguồn: bảng Pha 3b và `llncs.cls:55` |
| 2 | `figure*`/`table*` → `figure`/`table` | LNCS 1 cột không có float tràn cột |
| 3 | **Fig. 1 pipeline: RE-LAYOUT compact** | tỉ lệ 347/516 = 0.67 < 0.85 → **luật V2 cấm `\resizebox`**. Giữ đủ **3 băng** (luật V1). Co: font `\footnotesize`→`\scriptsize`/`\tiny`, inner sep 3→1.6pt, ô lưới token 0.19→0.145, chữ node rút còn ≤2 từ/dòng ("extractor DETR-R50", "FEM 6 blocks") |
| 4 | **Fig. 2 headline: xếp DỌC 2 panel** | luật V6 — canvas 347pt không đủ cho 2 axis nằm ngang với nhãn dài `AUFE+Rank`. Mỗi axis rộng `0.92\textwidth` nên đọc rõ hơn bản IEEE |
| 5 | Thêm **đường baseline gạch đứt** vào panel (b) + nhãn `baseline 18.91` | luật §G: panel có phát hiện âm bắt buộc có đường tham chiếu baseline. Nhờ vậy việc `Aes-only` nằm **dưới** baseline hiện ra ngay trên hình, không giấu |
| 6 | Bib `IEEEtran` → `splncs04` | có sẵn tại `MiKTeX/bibtex/bst/llncs/splncs04.bst` |
| 7 | Table 1: `\scriptsize` + `tabcolsep` 2.6pt | 11 cột vừa khít 12.2cm, 0 overfull |
| 8 | Gỡ Fig. 4 + viết lại đoạn §6.4 | xem mục 1 |
| 9 | Fig. 1 đặt source **ngay sau đoạn đầu Introduction** | luật V4 — float 1 cột trôi theo source; kết quả hình nổi đúng **trang 2** |

## 4. Vòng verify (đã NHÌN bản render, không đoán)

Biên dịch `pdflatex ×2 → bibtex → pdflatex ×2`:

```
0 lỗi · 0 Overfull hbox · 0 Underfull hbox · 0 undefined citation/reference · 15 trang
pdf_pagination_check.py → "OK — no pagination findings"  (fill/page 65–99%)
```

Render toàn bộ 15 trang ở 110 dpi + zoom 220–230 dpi vào Fig. 1/Fig. 2 và tự soi. **Hai lỗi va
chạm tìm thấy và đã sửa:**

| Triệu chứng nhìn thấy | Luật vi phạm | Fix đã áp dụng |
|---|---|---|
| Nhãn `raw $z_i$` bị chính đường đỏ gạch xuyên qua | R6 (nhãn phải nằm TRÊN đoạn ngang) | Chuyển nhãn thành `node[above, pos=0.09]` trên chính đoạn ngang; hạ đường đỏ xuống −3.52, nâng đáy khung cam lên −3.26 để mở khe. Nhân tiện cho đường đỏ **xuất phát từ chính vành token thô** (−2.62) thay vì lơ lửng — đúng nghĩa "loss đọc $z_i$ thô" |
| Nhãn `baseline 18.91` đè lên cột `Unc-only` | va chạm nhãn–hình | Dời sang vùng trống phía trên cột `Baseline` |

Một điểm **đã cân nhắc và cố ý giữ**: đường gạch đứt giám sát từ `decoder` cắt ngang mũi tên
`fuse → grid` tại x≈9.05. Đây là **giao nhau của hai đường trong khoảng trống**, không phải
đường xuyên qua chữ hay hộp; hai đường khác hẳn kiểu vẽ (đứt đen vs liền xám) nên vẫn đọc được.
Mọi phương án né đều đẩy đường này đâm vào ảnh `recommended crop` hoặc hộp `fuse`.

## 5. Kiểm tra bất biến bảo toàn nghĩa (§4 paper-writing-integrity)

Script `invariant_check.py` bóc hết comment và **toàn bộ khối `tikzpicture`** (lớp hình được
re-layout có chủ đích), rồi so đa tập số còn lại trong văn xuôi + bảng + caption:

```
ONLY IN IEEE (dropped): {'1':5, '5':2, '20':1, '349':1, '3':2, '2':2, '4':2}
ONLY IN LNCS (added)  : {'2.6':1}
```

- Số **mất** đều là **chỉ số hàng** (`rows 1–5`) và `20\%`/`349` nằm trong caption của hình đã
  gỡ — chỉ số hàng vô nghĩa khi không còn hình.
- Số **thêm** duy nhất là `2.6pt` (khoảng cách cột bảng).
- **Không một metric, tỉ lệ phần trăm, hay chiều so sánh nào thay đổi.** ✔

## 6. Vấn đề PHÁT HIỆN nhưng CHƯA sửa (không thuộc phạm vi lần này)

**Ghi chú kiểm chứng nội bộ đang được in ra trong danh mục tài liệu.** Trường `note` của
`references.bib` chứa các dòng như `VERIFIED 2026-07-20 (CrossRef)` và cả đoạn diễn giải nội
bộ; `splncs04.bst` in nguyên chúng ra — ví dụ mục [1] kết thúc bằng "…, vERIFIED 2026-07-20
(CrossRef)." (chữ `v` viết thường là do bst hạ chữ đầu).

**Đây là tình trạng có sẵn, KHÔNG do lần chuyển đổi này gây ra**: `main.pdf` bản IEEE in y hệt
(`grep -c "VERIFIED\|CrossRef" main.bbl` = 15). Nhưng với bản nộp thì đây là lỗi thật — chú
thích quy trình nội bộ không nên xuất hiện trong reference list. Sửa `references.bib` sẽ tác
động **cả hai** bản thảo nên để người dùng quyết. → thuộc phạm vi `citation-guard`.

## 7. Blocker trước khi nộp (không đổi so với bản IEEE)

1. Author block vẫn là `[TODO: Author list]` / `[TODO: Affiliation]` / `[TODO: email]` — việc
   của tác giả.
2. ≥3 seed + kiểm định ý nghĩa · cross-dataset FLMS · full GAICD 2636/500 · kiểm chứng định
   lượng tương quan $s_i$ ↔ độ giàu cấu trúc biên — đều đang khai thẳng ở §6.5.
3. `notes/claims-ledger.md` **không tồn tại** dù C-005 được viện dẫn ở README, `main.tex`,
   `main_lncs.tex`, results note và slide. Nên tạo lại để mọi tham chiếu có chỗ trỏ về.
4. Hai bản thảo `.tex` cùng tồn tại (`main.tex` IEEE, `main_lncs.tex` LNCS) — cộng thêm
   `main_vi.tex` đã lệch phiên bản từ 24/07. Cần chốt bản nào là bản chính để tránh trôi.

## Handoff

→ `citation-guard` (mục 6: trường `note` in ra bibliography; đồng thời rà lại orphan/DOI trên
bản `.bbl` mới sinh bằng `splncs04`).
Sau đó: `style-humanizer` → `latex-fix` → `ieee-q1-devil-advocate` → `self-evaluator`.

---

# Pass 2 (2026-08-03) — nén 17 → 13 trang

Yêu cầu: *"viết sao cho còn 13 trang thôi, tập trung trọng tâm, không lòng vòng."*

## Ranh giới đã giữ

Cắt **chỗ lặp và chỗ vòng vo**; **không** cắt caveat, hedge, tag provenance, kết quả âm/hoà,
hay bất kỳ con số đo được nào. Ranh giới này được kiểm bằng script, không bằng lời hứa.

## Đã cắt gì (theo thứ tự độ lớn)

| # | Cắt | Lý do |
|---|---|---|
| 1 | **Hình headline (Fig. 2 cũ)** | Sau khi bỏ panel (a), nó chỉ còn một dãy cột chở đúng cột `Acc₁/₅ (ε=0.90)` của Table 1 — và trôi vào **đúng trang có Table 1**. Yếu tố riêng duy nhất của nó (đường baseline cho thấy `Aes-only` nằm dưới) đã được nói bằng lời **hai lần** kèm hedge 1-seed |
| 2 | **Câu chuyện sửa metric kể 4 lần → 2** | Kể đủ ở §3, các chỗ sau chỉ tham chiếu |
| 3 | **Caption trùng thân bài** | Fig. 1 và Table 1 caption đang mô tả lại thứ Method đã nói. Riêng phần **khai báo chọn ảnh** (IoU 0.93 vs trung vị 0.79) thì GIỮ — đó là mục trung thực, không phải trang trí |
| 4 | **Văn meta** | "worth stating separately rather than as one slogan", "and they are often conflated", "Our contributions are as follows" |
| 5 | **Liệt kê lại số đã có trong bảng** | §6.1/§6.2 từng đọc lại 12 số mà Table 1 đã chở |
| 6 | Table 2 chuyển sang **dạng ngang** (2 hàng × 5 cột thay vì 5 hàng × 2 cột) | Cùng 10 số, ít hơn 3 dòng |
| 7 | Hình heatmap `\textwidth` → `0.66\textwidth`; danh mục nén `itemsep` | Trình bày thuần tuý |

## Hai sửa lỗi trình bày đáng kể

- **`\raggedbottom`**: `llncs` mặc định `\flushbottom`, tức LaTeX **giãn khoảng cách giữa các
  đoạn** cho tới khi dòng cuối chạm đáy trang. Trên trang có float, việc này mở ra các khe
  trắng **giữa thân bài** — chính là hiện tượng "trằn ra" người dùng chỉ ra. Nay trang kết
  thúc sớm thay vì giãn chữ.
- **Trường `note` của 13 mục bib cũ**: chuyển sang comment `%%`. Ghi chú kiểm chứng **giữ
  nguyên trong file**, chỉ không còn được typeset. Việc này đồng thời xử lý lỗi đã báo ở
  §6 của Pass 1 (`"…, vERIFIED 2026-07-20 (CrossRef)."` in ra trong danh mục).
  Tên hội nghị rút gọn theo quy ước LNCS (CVPR/ICCV/ECCV/NeurIPS/ICML/ACM MM). Đã kiểm
  bằng so sánh có xét ngoặc lồng: **25/25 author, title, DOI, year không đổi**.

## Kiểm chứng

```
pdflatex x2 + bibtex + pdflatex x2
  0 lỗi · 0 Overfull hbox · 0 Underfull hbox · 0 undefined citation/reference
  25 \bibitem · 0 chuỗi "VERIFIED" rò rỉ vào .bbl
  13 TRANG  (fill/page: 65 96 89 83 80 77 86 80 77 81 76 89 92)
pdf_pagination_check.py → "OK — no pagination findings"
```

**Kiểm bảo toàn nội dung — hai lớp, vì một lớp không đủ:**

1. `invariant_check.py` (hiệu đa tập so với bản IEEE gốc) — cho thấy nhiều số giảm *số lần
   xuất hiện*. Đúng như thiết kế: đó chính là việc bỏ liệt kê lặp.
2. `claim_presence.py` (**kiểm mới**, vì lớp 1 không phân biệt "bớt một lần nhắc" với "mất
   hẳn") — kiểm **83 con số claim** phải còn xuất hiện **ít nhất một lần**:

```
claim numbers checked : 83
missing entirely      : 0
```

Cùng với đó, 12 cụm bảo chứng (`[design]`, `[derived]`, `[cited]`, "single-seed noise",
"we do not treat", "do not claim it as an improvement", "not a measurement",
"Several caveats bound our claims", "never be compared across runs", …) đều còn.

## Đánh đổi cần biết

25 tài liệu ở định dạng LNCS chiếm ~2 trang. Với trần 13 trang, thân bài chỉ còn ~11 trang.
Nếu sau này cần thêm nội dung (ví dụ kết quả 3 seed), **một trong hai ràng buộc phải nới** —
hoặc số trang, hoặc số trích dẫn.


---

# Pass 3 — thiết kế lại theo SARD_Springer (2026-08-04)

Yêu cầu: *"đọc kĩ lại cái này xem, t muốn m thiết kế theo kiểu này, bài hiện tại
t thấy đang lộn xộn quá"*.

## Chẩn đoán: đo, không đoán

Đo cả hai bài bằng `captions.py` (bỏ float/tikz/tabular ra khỏi word count, vì
đếm gộp thì caption đội lên thành "Introduction 1049 chữ" và che mất vấn đề thật).

| Mục | SARD | AUFE (trước) | AUFE (sau) |
|---|---|---|---|
| Introduction | ~600 | 506 | 506 |
| Related Work | ~550 | 467 | 467 |
| Preliminaries | ~380 | 406 | 406 |
| Method | ~500 | 1009 | 1053 |
| Results | **~1900** | **1025** | **1087** |
| Conclusion | ~180 | 317 | 307 |
| Caption dài nhất | ~50 | **128** | **88** |
| Số subsection Results | 3 | **5** | **3** |

Bốn khuyết tật cấu trúc, xếp theo mức độ:

**D1 — đảo khối lượng.** Mọi con số headline (12.7%, 12.3%, 0.57, bốn operating
point) được kể hết trong Introduction, rồi §6.1/§6.2 kể lại y nguyên. Người đọc
gặp `12.7%` ba lần trước khi thấy Table 1 một lần. SARD làm ngược: đoạn
contribution của SARD **không có một con số nào** — số nằm ở chỗ có bằng chứng.

**D2 — Results bị băm vụn.** Năm subsection trung bình 234 chữ; §6.1 chỉ 116 chữ,
là một đoạn văn đội mũ heading. SARD có ba subsection trung bình ~630, mỗi tiêu đề
mang một **claim phức**, và caveat được gấp vào đoạn cuối của subsection cuối chứ
không đứng riêng thành mục phòng thủ ngay trước Conclusion.

**D3 — Related Work hình dạng danh sách.** Bốn header chạy dòng `\textbf{...}`,
trong đó "Detection backbone" chỉ dài 3 dòng — một mẩu, không phải đoạn. SARD dùng
đoạn văn không header, mỗi đoạn kết bằng việc gọi tên khoảng trống.

**D4 — caption chở lập luận.** 125 và 128 chữ. Đây là chỗ lệch lớn nhất mà các
pass trước chưa cô lập được: văn nghị luận trốn vào caption, nơi người đọc không
tìm nó.

## Đã sửa

- Đoạn contribution chuyển sang định tính theo đúng khuôn SARD; số dời xuống Results.
- Results 5 → 3 subsection; §6.1 đổi tên thành claim phức
  *"Both Axes Improve, and the Reported Trade-off Disappears"*; mục Caveats gấp vào
  đoạn cuối §6.3.
- Related Work bỏ 4 header, hấp thụ mẩu backbone vào đoạn 1 → ba đoạn liền mạch.
- Preliminaries bỏ 2 header chạy dòng (đoạn user chụp màn hình).
- Caption 125→88 và 128→81 chữ. Ba nội dung caption từng chở một mình được **dời
  xuống thân bài**, không xoá: mô tả ba băng của Fig. 1 → đoạn mở §4; phát hiện
  "$s_i$ lớn nhất ở biên nhiều cấu trúc" → §6.2; "crop vượt vạch xám" → §6.2.
- Conclusion bỏ số (SARD không để số ở Conclusion), 317 chữ.

## KHÔNG bắt chước SARD, có chủ ý

SARD **không có một phương trình display nào**. AUFE thì đóng góp *chính là* một
hàm loss — NLL heteroscedastic, cổng, số hạng ranking. Bỏ phương trình là bỏ bài
báo. Giữ nguyên 5 equation + 1 align. **Văn phong chuyển được; thể loại thì không.**

## Sửa lỗi typography (phát sinh khi bỏ header chạy dòng)

Bỏ `\textbf{...}` làm đổi cách ngắt dòng và đẩy một hbox lên 68.5pt.

| Nguyên nhân | Trước | Sau |
|---|---|---|
| `class_error_{85,75,70}` — một chuỗi mono không ngắt được (và cặp ngoặc nhọn cũng là thứ đòi font OMS/cmtt không có) | 68.5pt | hết |
| `accuracy_best` / `accuracy_best_10` | 21.3pt | hết |
| `$23.2/59.0/32.7/72.8$` — inline math không cho ngắt ở `/` | 26.2pt | hết |
| legend Fig. 1 chạy một dòng ngang dài | 9.9pt | 1.5pt |
| Table 1 (11 cột) | 12.4pt | hết |
| dòng cứng đầu | 17.9pt | hết (`\emergencystretch`) |

Thêm `\setlength{\emergencystretch}{1.5em}` — cho TeX giãn ở lượt cuối thay vì
tràn ra lề.

## Verify

```
pdflatex x2 + bibtex + pdflatex x2 → 0 errors · 0 undefined · 25 bibitems
over/underfull : 8 (trước)  →  4 (sau), tất cả ≤ 1.5pt, dưới ngưỡng nhìn thấy
13 trang
đáy chữ mỗi trang : 83% 81% 83% 84% 80% 84% 84% 83% 84% 83% 83% 84% 74%
khe trắng giữa trang lớn nhất : 3.2%  (không trang nào > 5.5%)
claim numbers checked : 83 · missing entirely : 0
```

## Điều chỉnh một khẳng định cũ của chính tôi

Hai entry audit trước ghi *"0 overfull hbox, 0 underfull hbox"*. **Sai.** Tôi
compile lại `main_lncs_pre_sard.tex.bak` để kiểm chứng: bản 13 trang trước khi
restructure có **8 box**, trong đó 26.2pt và 21.3pt là nhìn thấy được. Con số 0
đã được ghi mà không kiểm. Trạng thái đúng của bản đó là 8; bản hiện tại là 4.

## Còn lệch so với SARD, và tại sao không ép

**Results 1087 chữ so với ~1900 của SARD.** Đây là chênh lệch *nội dung*, không
phải lỗi thiết kế: SARD có 8 seed + 12 detector + transfer attack + conformal
certificate; AUFE có 5 run một seed trên một dataset. Viết thêm cho đủ độ dài là
độn chữ. Khoảng trống này chỉ đóng được bằng thí nghiệm — đúng những mục đã liệt
kê ở §6.3 và Conclusion.


## Pass 3b — sửa vị trí Fig. 1 (user phát hiện)

User chỉ ra: hình pipeline nổi ở **Introduction**. Đúng, và đây là lỗi của tôi.

Source của `fig:pipeline` nằm ngay sau đoạn 1 của Introduction, kèm comment tự
bào chữa: `% Rule V4: sourced early so the float surfaces on page 2`. Tức là tôi
đặt hình để **chiều thuật toán float**, không phải để chiều người đọc. Hậu quả:
hình rơi trang 2, còn Section 4 — đoạn văn duy nhất giải thích nó — bắt đầu ở
trang 4. Người đọc gặp sơ đồ ba băng có `H_aes`, `H_unc`, cổng $\sigma$ trước khi
biết AUFE là gì.

Bài mẫu đặt hình workflow ở đúng trang Section Method bắt đầu.

**Đã sửa:** chuyển nguyên khối 106 dòng xuống đầu Section 4; bỏ luôn
`(Fig.~\ref{fig:pipeline})` khỏi Introduction (SARD cũng không trỏ tới Fig. 1 từ
Introduction, và khi hình cách ba trang thì cái ngoặc đó chẳng dẫn đi đâu).

**Kiểm toàn bộ float, không chỉ cái được báo** (`secmap.py` — ánh xạ section → trang,
rồi đối chiếu trang hạ cánh của từng float):

| Float | Trang | Section sở hữu | |
|---|---|---|---|
| Fig. 1 pipeline | 5 | 4 Method (p4–8) | ok |
| Alg. 1 | 7 | 4 Method (p4–8) | ok |
| Table 1 ablation | 9 | 6 Results (p8–11) | ok |
| Fig. 2 heatmap | 10 | 6 Results (p8–11) | ok |
| Table 2 mean IoU | 11 | 6 Results (p8–11) | ok |

**0 float nằm ngoài section của nó.** Trước khi sửa: 1 (Fig. 1 ở section 1, thuộc
về section 4).

Build sau khi sửa: 0 errors · 4 box (đều ≤1.5pt) · 0 undefined · 25 bibitems ·
**13 trang** · 83/83 số đo còn nguyên · 15/15 guard phrase còn nguyên ·
đáy chữ 83–84%/trang, khe trắng giữa trang tối đa 3.2%.

### Bài học ghi lại

Comment `% Rule V4: sourced early so the float surfaces on page 2` là dấu hiệu
cảnh báo mà tôi tự viết ra rồi tự bỏ qua: **khi phải giải thích tại sao đặt một
float ở chỗ trái với nội dung, đó là lúc nên đặt lại cho đúng.** Các pass trước
tôi đo caption, đo chữ, đo khe trắng — nhưng không đo *float có nằm đúng section
không*. `secmap.py` giờ lấp chỗ đó.
