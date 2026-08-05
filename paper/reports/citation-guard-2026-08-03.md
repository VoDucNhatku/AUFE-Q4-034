# citation-guard — 034 AUFE-Q4 (bản LNCS), đợt mở rộng 13 → 25 tài liệu

- Ngày: 2026-08-03 · Bản thảo: `paper/main_lncs.tex` · Bib: `paper/references.bib`
- Yêu cầu người dùng: "thêm nhiều trích dẫn quan trọng cho từng công thức sao cho đủ 25"
- Kết quả: **25 mục · 0 orphan · 0 undefined citation · mọi DOI mới verify qua CrossRef trong phiên**

---

## 1. Nguyên tắc đã áp dụng

Số lượng trích dẫn **không phải mục tiêu tự thân**. Mỗi mục thêm vào phải **gắn được vào một
công thức hoặc một claim cụ thể** trong bài; mục nào chỉ để đủ số thì không thêm. Theo
`~/.claude/rules/paper-writing-integrity.md` §1, **không mục nào được viết từ trí nhớ model** —
mỗi DOI phải resolve qua `api.crossref.org/works` ngay trong phiên và đối chiếu từng trường
(title / authors / venue / year / pages).

## 2. BA DOI NHỚ SAI ĐÃ BỊ VERIFY CHẶN LẠI

Đây là lý do luật §1 tồn tại. Ba DOI tôi nhớ ra ban đầu **resolve sang bài hoàn toàn khác**:

| DOI tôi định dùng | Tôi tưởng là | CrossRef trả về thực tế |
|---|---|---|
| `10.1109/ICCV.2019.01057` | Boundless (image outpainting) | **ClothFlow: A Flow-Based Model for Clothed Person Generation** |
| `10.1109/CVPR46437.2021.00214` | CACNet | **Robust Reference-based Super-Resolution via C²-Matching** |
| `10.1109/CVPR.2018.00585` | Good View Hunting | **Wrapped Gaussian Process Regression on Riemannian Manifolds** |

Nếu không verify, ba trích dẫn bịa đã vào bài. Đã bỏ cả ba, tra lại bằng **tìm theo tiêu đề**
(`query.bibliographic`) thay vì theo trí nhớ, và lấy được DOI đúng cho hai bài vẫn muốn dùng:

- CACNet → `10.1109/CVPR46437.2021.00698` ("Composing Photos Like a Photographer", CVPR 2021, 7053–7062)
- Good View Hunting → `10.1109/CVPR.2018.00570` — **tiêu đề thật kết thúc bằng "Dense View
  Pairs", không phải "Pairing"** như tôi nhớ.
- Boundless: không tra lại vì đã đủ 25 và bài không thực sự cần một trích dẫn outpainting.

## 3. Mười hai mục mới — gắn vào đâu

| # | Khoá | Gắn vào | Vai trò |
|---|---|---|---|
| 1 | `huber1964robust` | **Eq. (1), (4)** | Nguồn gốc thật của smooth-$\ell_1$: ước lượng bền vững bậc-hai-gần-0, tuyến-tính-ở-đuôi. Giải thích *vì sao* residual này chặn được vài vị trí ngoại suy tệ chi phối gradient |
| 2 | `nix1994variance` | **Eq. (3)** | **Nguồn gốc thật của dạng $e^{-s}r+s$** — Nix & Weigend 1994, trước Kendall & Gal 13 năm. Sửa lại provenance: trước đây bài chỉ ghi [cited] Kendall & Gal |
| 3 | `hu2018senet` | **Eq. (5)** | Tiền lệ của việc nhân feature map với cổng sigmoid. Nêu rõ **điểm khác**: SE lấy cổng từ pooled context và chỉ học qua task loss, còn cổng của ta do $s_i$ — một đại lượng **có giám sát riêng** — điều khiển |
| 4 | `burges2005ranknet` | **Eq. (7)** | Nền tảng learning-to-rank theo cặp (RankNet), tầng khái quát trên GAIC/pairwise-aesthetic |
| 5 | `lin2017focal` | **$\mathcal{L}_{comp}$, §3** | Thành phần phân loại của composition loss. **Đã đối chiếu mã nguồn**: `UNIC/models/conditional_detr.py:204` gọi `sigmoid_focal_loss(..., alpha=self.focal_alpha, gamma=2)` |
| 6 | `he2016resnet` | §2, §5 | Backbone ResNet-50 dưới DETR — trước đây dùng "DETR-R50" mà không trích backbone |
| 7 | `talebi2018nima` | **Eq. (2)**, §2 | Bộ chấm thẩm mỹ trả về **một số cho cả ảnh**; làm nổi lý do ta phải chưng cất **lớp trung gian** thay vì hồi quy đầu ra vô hướng |
| 8 | `deng2017aestheticsurvey` | §2 | Khảo sát định hình "hình dạng đầu ra" của cả lĩnh vực — dựng luận điểm cho đoạn Related Work |
| 9 | `chen2017vfn` | §2 | Nấc giám sát: ảnh chuyên nghiệp làm proxy crop đẹp |
| 10 | `wei2018goodview` | §2 | Nấc giám sát: cặp view dày xếp hạng lẫn nhau |
| 11 | `hong2021cacnet` | §2 | Nhánh song song: mô hình hoá quy tắc bố cục thay vì chấm cửa sổ |
| 12 | `fang2014flms` | §2, **Conclusion** | Nguồn của **FLMS** — dataset được nêu đích danh ở Conclusion nhưng **trước đó không có trích dẫn** (orphan mention). Nay đã vá |

## 4. Related Work viết lại theo lối TỔNG HỢP, không liệt kê

Luật §2 (`paper-writing-integrity`) cấm kiểu "A nói X [1]. B nói Y [2]." Hai đoạn được viết lại
thành **một lập luận có trục**:

- **Đoạn cropping**: trục là *nguồn giám sát đến từ đâu* — mô hình handcrafted + FLMS [12] →
  ảnh chuyên nghiệp làm proxy [9] → cặp view dày [10] → MOS dày trên lưới anchor (GAIC) →
  nhánh mô hình hoá bố cục [11] — rồi chốt bằng **giả định mà không nhánh nào chất vấn**:
  crop phải nằm *bên trong* ảnh. UNIC gỡ đúng giả định đó. Câu định vị giữ nguyên.
- **Đoạn thẩm mỹ**: trục là *hình dạng đầu ra* — vô hướng [8], phân phối điểm người chấm [7],
  hay đầu tuyến tính trên CLIP — tất cả trả về **một số cho một ảnh**, và đó là hình dạng sai
  cho bài toán chọn cửa sổ, vốn phải so sánh **các vị trí**.

## 5. Kiểm chứng cuối

```
pdflatex + bibtex + pdflatex x2 → 0 lỗi · 0 Overfull/Underfull hbox · 0 undefined citation
\bibitem trong .bbl                = 25
khoá trong references.bib          = 25   (khớp tuyệt đối, 0 orphan hai chiều)
số thứ tự in ra trong PDF          = 1..25 liên tục
pdf_pagination_check.py            → OK — no pagination findings
```

**Bất biến bảo toàn nghĩa (§4)** — chạy lại `invariant_check.py` sau khi thêm 12 trích dẫn và
rút gọn caption Fig. 3, kết quả **y hệt lần chuyển đổi trước**:

```
ONLY IN IEEE (dropped): {'1':5, '5':2, '20':1, '349':1, '3':2, '2':2, '4':2}
ONLY IN LNCS (added)  : {'2.6':1}
```

Nghĩa là 12 trích dẫn mới + việc rút caption làm đổi **0 con số claim**. Thống kê "18 trong 20
ảnh, tối đa 14.3% canvas" **không bị xoá** khi cắt caption mà được **chuyển vào văn xuôi §6.3**
nguyên văn.

## 6. Trường `note` in ra bibliography — trạng thái

13 mục **cũ** vẫn dùng trường `note` chứa ghi chú kiểm chứng nội bộ, nên vẫn in ra danh mục
(`"…, vERIFIED 2026-07-20 (CrossRef)."`). Tình trạng này có từ bản IEEE, chưa sửa vì đụng cả hai
bản thảo — chờ người dùng quyết.

12 mục **mới** đã làm khác: bản ghi kiểm chứng nằm trong **comment `%%`** mà BibTeX bỏ qua, nên
**không** in ra. Nếu người dùng đồng ý, chuyển 13 mục cũ sang cùng quy ước là việc sửa cơ học,
không đụng nội dung bài.

## Handoff

→ `style-humanizer` (hai đoạn Related Work vừa viết lại chưa qua hiệu chỉnh văn phong)
→ sau đó `latex-fix` → `ieee-q1-devil-advocate` → `self-evaluator`.
