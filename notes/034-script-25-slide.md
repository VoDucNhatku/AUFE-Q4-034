# 034 — Script nói, bám đúng bộ slide THUYETTRINH.pdf (25 trang)

- Ngày: 2026-07-25 · Nhóm 10
- **Thay thế** `notes/034-presentation-script.md` (bản cũ viết cho bố cục 19 slide tự đề xuất,
  số slide không khớp bộ này — đừng dùng lẫn).
- Ký hiệu: 【…】 động tác · ⏱ thời lượng · ⚠️ bẫy · ✂️ cắt được nếu thiếu giờ
- **Tổng ~21 phút.** Nếu bị giới hạn 15 phút, cắt các mục ✂️ → còn ~15:30.

> **Trọng tâm của bạn: nói được phần toán.** Bốn slide phải thuộc: **11** (z_i vs z_out),
> **13** (heteroscedastic NLL), **14** (ví dụ số), **15** (gate). Nếu chỉ có thời gian ôn 4
> slide thì ôn đúng 4 cái đó.

---

## Trang 1 — Bìa ⏱ 0:30

> "Em chào thầy và các bạn. Nhóm 10 xin trình bày đề tài **Aesthetic- and Uncertainty-Aware
> Feature Extrapolation for Unbounded Image Cropping**.
>
> Nói ngắn gọn: bọn em gắn **tín hiệu thẩm mỹ** và **độ bất định** vào bước ngoại suy đặc
> trưng của UNIC, và cải thiện được đồng thời cả localisation lẫn ranking accuracy.
>
> Em xin nói trước về mức đóng góp: đây là đóng góp ở **mức công thức huấn luyện**, bọn em
> **không đổi kiến trúc**. Nên trong suốt bài em sẽ không dùng chữ 'vượt trội' hay 'SOTA'."

## Trang 2 — Nội dung trình bày ⏱ 0:30

> "Bài gồm năm phần. **Một**, giới thiệu bối cảnh, vấn đề và đóng góp. **Hai**, related work.
> **Ba**, phần chính — AUFE gồm hai head, một gate và một ranking loss. **Bốn**, kết quả
> ablation năm cấu hình trên GAICD. **Năm**, kết luận và hướng tiếp theo.
>
> Phần ba là phần nhiều công thức nhất, em sẽ đi chậm ở đó."

## Trang 3 — Divider 01 ⏱ 0:05
> "Phần một, giới thiệu."

---

## Trang 4 — Từ cropping tới unbounded cropping ⏱ 1:15

> "【Cột 1】 **Cropping cổ điển.** Mô hình chỉ được cắt vào **bên trong** khung ảnh. Nghĩa là
> nếu chủ thể đã bị cắt cụt ngay lúc bấm máy rồi, thì **không có cửa sổ crop nào** cứu được.
> Ảnh đã hỏng từ lúc chụp.
>
> 【Cột 2】 **Unbounded cropping.** UNIC, ICCV 2023, cho phép đề xuất khung **vượt ra ngoài
> biên ảnh**. Nhưng như vậy thì mô hình phải làm được một việc khó: **tưởng tượng ra nội
> dung nó chưa từng nhìn thấy**, rồi mới chấm bố cục trên cái canvas mới, to hơn.
>
> 【Cột 3】 **Cách UNIC làm.** Encoder sinh ra token map. Rồi **FEM** — Feature Extrapolation
> Module — đệm thêm một vành **20% mỗi cạnh** và dự đoán đặc trưng cho vành đó.
>
> Còn nhãn để dạy nó thì lấy đâu ra? 【Nhấn】 Nhánh **EMA** mã hoá **ảnh chưa cắt** — tức là
> ảnh vẫn còn nguyên phần rìa — để **tự sinh nhãn**. Nên **không cần người gán nhãn** một
> tấm nào cả."

⚠️ Gọi **FEM**, đừng gọi "neck". Neck chỉ là tên biến trong code.

## Trang 5 — Mọi vùng ngoại suy đều được tin như nhau ⏱ 1:15

> "Đây là vấn đề bọn em nhắm vào.
>
> 【Bullet 1】 Extrapolation loss phạt **một mảng trời phẳng** và **một vật thể bị cắt cụt,
> giàu cấu trúc** với **cùng một trọng số**. Trong khi hai chỗ đó khó dễ khác nhau một trời
> một vực.
>
> 【Bullet 2】 Và decoder ở sau **cũng tin hai vùng tưởng tượng đó như nhau** khi chấm điểm
> các khung crop ứng viên.
>
> 【Bullet 3】 Người biên tập ảnh thì không làm vậy. Họ biết phần nào mình đoán chắc, phần
> nào đoán bừa, và họ cũng biết phần nào **quan trọng về mặt thẩm mỹ**.
>
> Từ đó bọn em đặt ba câu hỏi. 【Chỉ 3 hộp】
>
> **Một:** gắn một aesthetic prior **theo từng vị trí**, chưng cất từ một aesthetic predictor
> đóng lạnh — có cải thiện bố cục không?
>
> **Hai:** mô hình hoá **uncertainty của phép ngoại suy tại từng vị trí**, rồi dùng nó
> **gate** đầu vào decoder — có cho crop tốt hơn không?
>
> **Ba:** một **pairwise ranking loss** trên điểm MOS của người — có biến đặc trưng tốt hơn
> thành **thứ tự crop** tốt hơn không? Vì thứ tự mới đúng là cái benchmark đo."

## Trang 6 — Đóng góp chính của AUFE ⏱ 1:00

> "Năm ý.
>
> **Một.** Ba tín hiệu rẻ, chèn tại **một điểm duy nhất** sau FEM: aesthetic head, uncertainty
> head cộng gate, và một ranking loss. **Extractor và decoder giữ nguyên.**
>
> **Hai.** Localisation cải thiện ở **mọi** cấu hình. Tốt nhất giảm **12,7% box loss** và
> **12,3% GIoU loss**.
>
> **Ba.** Ranking accuracy của chính benchmark **cũng tăng**. AUFE tốt nhất trên **cả 6 chỉ
> số** đo được — nên **không có đánh đổi** giữa localisation và ranking.
>
> **Bốn.** So sánh công bằng theo thiết kế: mọi tham số mới đều **identity-initialised**, nên
> bước 0 tái tạo đúng forward pass của baseline — sai khác duy nhất là hệ số gate cố định
> **0,982**.
>
> **Năm.** Bọn em **chỉ ra và sửa một lỗi định danh metric** kế thừa từ code UNIC, đồng thời
> giải thích vì sao total loss âm là **đúng kỳ vọng toán học**, không phải phân kỳ."

⚠️ Ý bốn: đọc đúng như trên. **Đừng nói "trùng từng bit"** — vì 0,982 không phải 1.

## Trang 7 — Divider 02 ⏱ 0:05
> "Phần hai, related work."

---

## Trang 8 — Bốn nhánh nghiên cứu ⏱ 1:15

> "Bài dựa trên bốn nhánh, và em xin nói luôn **bọn em thừa kế gì, khác gì**.
>
> **Cropping và composition** — GAIC và UNIC. Bọn em kế thừa quan điểm **xếp hạng theo điểm
> MOS**, và UNIC là baseline xây trên. Điểm khác: bọn em **không đổi extractor lẫn decoder**.
>
> **Uncertainty** — Kendall và Gal. Bọn em **giữ nguyên dạng** heteroscedastic NLL, không sửa
> một ký hiệu nào. Nhưng áp nó lên **residual đặc trưng** — chỗ nó chưa từng được thiết kế
> cho. Nên bọn em coi đó là **một chuyển giao cần kiểm chứng**, không phải điều chắc thắng.
>
> **Aesthetic và distillation** — LAION-Aesthetics trên CLIP. Bọn em **không** dùng nó để chấm
> điểm crop đã cắt xong. Bọn em chưng cất **activation trung gian theo từng patch**, để thông
> tin thẩm mỹ có mặt **theo không gian**.
>
> **Backbone** — DETR và Conditional DETR, **kế thừa nguyên vẹn** từ UNIC, khởi tạo từ
> checkpoint DETR-R50 công khai."

✂️ Nếu thiếu giờ: gộp nhánh 1 và 4, chỉ nói kỹ nhánh 2 và 3.

## Trang 9 — Divider 03 ⏱ 0:05
> "Phần ba, đóng góp chính."

---

## Trang 10 — Pipeline AUFE ⏱ 2:00 ⭐

> "Đây là toàn bộ phương pháp. Em xin đọc theo ba tầng.
>
> **Tầng trên — cả luồng.** 【Rê trái sang phải】 Ảnh vào, extractor, FEM, **AUFE**, decoder,
> ra khung đề xuất. Thầy để ý màu: **mọi hộp xám là UNIC giữ nguyên. Chỉ có đúng một hộp
> cam** — đó là phần bọn em thêm.
>
> 【Chỉ hai ảnh hai đầu】 Hai ảnh này là ảnh thật của tập test. Trái là ảnh model nhận vào.
> Phải là khung mà chính run của bọn em đề xuất. 【Nhấn】 Thầy nhìn **khung đỏ thò hẳn ra
> ngoài biên trái**, vào vùng xám. Vùng xám đó **không có pixel nào** — nó đúng bằng phần
> model phải tự tưởng tượng. Đó chính là hành vi unbounded.
>
> **Tầng giữa — phóng to bên trong AUFE.** 【Chỉ lưới trái】 Đây là token map sau FEM. Ô
> **xám** ở giữa là token **nhìn thấy được**. Ô **cam** ở vành là phần **ngoại suy** — chính
> là `z_i`.
>
> Điểm quan trọng nhất: **chỉ token ở vành mới đi vào AUFE.** 【Rê theo mũi tên】 Chúng qua
> hai head thành `a` và `s`, qua gate, qua fuse, thành `u`, rồi **ghi đè trở lại đúng cái
> vành đó** 【chỉ lưới phải】.
>
> Còn **token nhìn thấy đi thẳng xuống decoder, không bị đụng vào** 【chỉ mũi tên bypass】.
> Và bản thân decoder cũng không sửa dòng nào.
>
> **Tầng dưới — chỉ có lúc train** 【chỉ nét đứt】. Nhánh EMA cho `z_out`. Teacher đóng lạnh
> cho `a_out`.
>
> 【Chỉ mũi tên đỏ】 Chỗ này em muốn nói kỹ: loss đọc **`z` thô**, **không** đọc `u` đã qua
> gate. Vì nếu loss đọc `u`, thì `fuse` có thể **co nhỏ đầu ra của chính nó** để hạ loss một
> cách giả tạo mà chẳng học được gì. Trong code bọn em giữ **hai tensor riêng biệt**."

⚠️ Slide dài nhất bài. Đừng vội. Hiểu slide này thì slide 11–16 nhẹ hẳn.

## Trang 11 — Nền tảng UNIC và loss ngoại suy ⏱ 2:00 ⭐⭐

> "Đây là công thức nền, và em xin định nghĩa rõ **từng ký hiệu**, vì cả bài xoay quanh nó.
>
> 【Chỉ `z_i`】 **`z_i` là đặc trưng mà FEM dự đoán cho một ô ở vành ngoại suy.**
> Em nhấn mạnh: 【chậm】 **đây KHÔNG phải đặc trưng của ảnh đầu vào.** Vì ô đó nằm **ngoài
> biên** ảnh đầu vào — ở đó **không có pixel nào cả**. `z_i` là thứ model **tự bịa ra**. Nó
> là một vector **256 chiều**.
>
> 【Chỉ `z_out`】 **`z_out_i` mới là đặc trưng thật.** Nó do **nhánh EMA** sinh ra, và nhánh
> EMA thì mã hoá **ảnh chưa bị cắt** — tức tấm ảnh gốc vẫn còn nguyên phần rìa. Lấy đúng ô
> lưới tương ứng, ta được đặc trưng **thật** của chính vùng mà student phải đoán.
>
> Nên hai vector này **cùng một không gian 256 chiều, cùng một vị trí trên lưới**. Một cái là
> **bài làm**, một cái là **đáp án**. Vì vậy mới trừ nhau được.
>
> 【Chỉ `sg`】 **`sg` là stop-gradient.** Gradient **không** chảy ngược vào nhánh EMA. Nghĩa
> là EMA chỉ đóng vai **người chấm**, nó không học từ loss này. Nó được cập nhật bằng **trung
> bình trượt** của chính student. Nếu không có stop-gradient thì hai nhánh sẽ cùng chạy về một
> nghiệm tầm thường — cả hai cùng xuất ra hằng số là loss bằng 0 ngay.
>
> 【Chỉ smooth-L1】 Hàm so sánh là **smooth-L1**, còn gọi là Huber, lấy từ Fast R-CNN. Lý do:
> L2 quá nhạy với outlier, còn L1 thì không mượt tại 0. Huber lấy phần tốt của cả hai — bậc
> hai khi sai nhỏ, tuyến tính khi sai lớn.
>
> **Ý nghĩa cả công thức:** đây chính là công thức **masked image modelling** của MAE, nhưng
> chuyển từ **pixel bị che giữa ảnh** sang **biên của feature map**.
>
> 【Chỉ dòng Hạn chế】 Và đây là điểm bài báo can thiệp: 【chậm】 trong công thức (1), **mọi vị
> trí biên có trọng số y hệt nhau** — đúng cái `1 trên N` đứng trước tổng. Chỗ dễ và chỗ khó
> bị phạt như nhau."

⚠️ Đây là slide user hỏi kỹ nhất. Nếu chỉ thuộc **một** slide thì thuộc slide này.
Câu chốt phải nói được: ***"z_i là bài làm, z_out là đáp án, sg để đáp án không tự sửa mình."***

## Trang 12 — Nhánh aesthetic ⏱ 1:15

> "Nhánh thứ nhất: thẩm mỹ.
>
> 【Chỉ công thức】 Rất đơn giản — **một lớp linear**, ép token 256 chiều xuống **32 chiều**.
> Gọi là `a_i`. Rồi bắt nó **bắt chước** một đích `a_out`.
>
> 【Chỉ dòng Nguồn】 `a_out` lấy từ đâu? Bọn em cho ảnh qua **CLIP ViT-L/14**, rồi qua head
> chấm thẩm mỹ của LAION, huấn luyện trên AVA. Nhưng 【nhấn】 bọn em **không lấy điểm số đầu
> ra**. Bọn em lấy **activation 32 chiều ở lớp trung gian**, vì đó là lớp sâu nhất mà vẫn còn
> là một **bản đồ theo không gian**. Lưu thành lưới **16×16** cho mỗi ảnh.
>
> Ý tưởng chưng cất lớp trung gian thay vì hồi quy điểm số là theo thiết kế của công trình về
> 3D aesthetic field.
>
> Hai điểm đáng nói: teacher **đóng lạnh và tính sẵn offline một lần**, lúc train chỉ **đọc
> file `.npy`** — nên **chi phí mỗi bước không đổi**. Và nhánh **EMA không tham gia** vào đích
> này; đây là nguồn giám sát độc lập.
>
> 【Chỉ dòng đỏ】 Và em xin **tự khai rủi ro trước**: bọn em đang dùng một predictor chấm
> **toàn ảnh** ở **mức patch nhỏ**. Đó là dùng **off-distribution**. Bọn em không giấu. Đó
> chính là lý do có riêng nhánh ablation **AES-ONLY**, để đo xem tín hiệu này có ích thật hay
> không."

## Trang 13 — Nhánh uncertainty: heteroscedastic NLL ⏱ 1:45 ⭐

> "Nhánh thứ hai: bất định. Đây là phần toán chính.
>
> 【Chỉ `r_i`】 **`r_i` là mức sai tại vị trí `i`.** Nó gồm hai phần cộng lại: sai về đặc trưng
> — chính là smooth-L1 giữa `z_i` và `z_out` ở slide trước — cộng **lambda_a** nhân sai về
> thẩm mỹ. Lambda_a bọn em đặt bằng **1**.
>
> 【Chỉ `s_i`】 **`s_i` là mức 'tôi không chắc'** mà **chính mô hình tự khai ra** cho vị trí
> đó. Nó là **log-phương sai**, nên nó được phép **âm**.
>
> 【Chỉ công thức (3)】 Hai cái đó ghép vào đây. Em đọc thành lời:
>
> **`e` mũ trừ `s`** là **trọng số phạt**. Model khai càng không chắc thì `s` càng lớn, trọng
> số càng nhỏ, nên **bị phạt nhẹ đi**.
>
> **Cộng `s`** là **tiền phạt cho việc khai không chắc**.
>
> 【Nhấn — đây là chỗ hay nhất】 Vì sao phải có số hạng cộng `s`? Vì nếu chỉ có `e` mũ trừ `s`
> nhân `r`, thì model có một mánh: cứ khai `s` bằng **vô cùng**, trọng số về 0, loss về 0, mà
> chẳng học gì. Số hạng **cộng `s`** chặn đúng mánh đó lại. **Không thể khai bừa không chắc,
> vì phải trả tiền cho lời khai.**
>
> 【Chỉ dòng cuối】 Và một điểm dễ nhầm em xin nói rõ: công thức (3) này **thay thế** công
> thức (1) ở slide trước, **không phải cộng thêm vào**. Trong code nó **override đúng một hàm
> và trả về cùng một key**. Nên trong tổng loss chỉ có **một** số hạng ngoại suy. Bật
> uncertainty thì nó là (3); tắt thì nó **rút gọn đúng về (1)** — bọn em có test tự động kiểm
> điều đó, sai khác dưới `1e-6`."

⚠️ Câu cuối là câu thầy hay hỏi: *"thế L_extra đâu?"* → **thay thế, không cộng thêm**.

## Trang 14 — Cơ chế hoạt động: ví dụ bằng số ⏱ 1:30 ⭐

> "Để thấy cơ chế chạy thế nào, em lấy ba trường hợp cụ thể.
>
> 【Dòng 1】 **Biên khó** — vật thể bị cắt cụt. Mức sai `r` bằng **9**, rất lớn. Lúc đầu model
> khai `s` bằng **0**, tức 'tôi chắc chắn'. Thay vào: `e` mũ 0 nhân 9, cộng 0, bằng **9**.
> **Quá lớn** — mô hình phải học lại.
>
> 【Dòng 2】 **Cùng biên đó, sau khi học.** Model khai `s` bằng **2,2**, mà 2,2 chính là
> **log 9**. Thay vào: `e` mũ trừ 2,2 nhân 9 là khoảng 1, cộng 2,2, bằng **3,2**. 【Nhấn】
> Thừa nhận là khó thì **bị phạt nhẹ hơn nhiều** — từ 9 xuống 3,2.
>
> 【Dòng 3】 **Biên dễ** — trời phẳng. Mức sai chỉ **0,05**. Model khai `s` bằng **âm 3**, mà
> âm 3 xấp xỉ log 0,05. Thay vào: `e` mũ 3 nhân 0,05 là khoảng 1, trừ 3, bằng **âm 2**.
> Đoán tốt **và** biết mình đoán tốt, thì loss **âm** — và đó là **bình thường**.
>
> 【Chỉ bullet đỏ】 Ba dòng này cho thấy: **mô hình không thể khai bừa.** Khai `s` lớn thì
> được giảm trọng số, nhưng phải trả đúng số `s` đó. Cân bằng rơi vào đâu?
>
> 【Viết ra bảng nếu được】 Lấy đạo hàm theo `s`, cho bằng 0: **trừ `e` mũ trừ `s` nhân `r`,
> cộng 1, bằng 0**. Giải ra: 【nhấn】 **`s` sao bằng log `r`**.
>
> Nghĩa là: **khi hội tụ, head bất định báo cáo đúng log của sai số thật.** Nó trở thành một
> **bộ ước lượng sai số ngoại suy mà không cần một nhãn nào cả** — chỉ dùng đúng hàm loss hệ
> thống vốn đã tính.
>
> 【Bullet cuối】 Về ổn định khi train: bọn em **clamp `s` vào đoạn trừ 5 đến 5**, và **ramp
> tuyến tính trong 5 epoch đầu**. Cả hai đều **chỉ tác động bên trong loss** — gate thì luôn
> đọc `s` thô."

⚠️ Slide này giải thích toàn bộ trực giác. Nếu thầy gật ở đây thì phần sau trôi.

## Trang 15 — Gate và fuse ⏱ 1:15

> "Có `s` rồi thì dùng vào đâu? Dùng để **gate**.
>
> 【Chỉ công thức】 Token `z` nhân với **sigmoid của alpha nhân trừ `s`, cộng beta**.
>
> Đọc trực giác: `s` càng lớn — tức càng không chắc — thì **trừ `s`** càng nhỏ, **sigmoid**
> càng nhỏ, nên **token bị nén lại**. 【Nhấn】 Decoder **tự động bớt tin** những vùng model
> tưởng tượng kém. Đó đúng là thứ bọn em muốn từ slide 5.
>
> `alpha` và `beta` là **hai scalar học được**, bọn em đánh dấu là **design choice**.
>
> 【Chỉ beta】 `beta` khởi tạo bằng **4**, nên lúc bắt đầu gate bằng **sigma của 4, xấp xỉ
> 0,982** — tức **mở gần hết**. Đây là phần identity-init: bước 0 gần như không đổi gì so với
> baseline.
>
> ⚠️ Em xin nói **chính xác**: 0,982 **không phải 1**. Token vành bị co **1,8%**. Và 1,8% đó
> là **bất lợi**, không phải lợi thế. Nên chênh lệch đo được về sau đến từ **quá trình học**,
> không phải từ khởi tạo.
>
> 【Chỉ `u_i`】 Cuối cùng, `fuse` **nối** token đã gate với mô tả thẩm mỹ — 256 cộng 32 là
> **288 chiều** — rồi chiếu về lại **256 chiều**, thành `u_i`. Đó mới là thứ decoder nhìn thấy.
>
> 【Chỉ chi tiết then chốt】 Và nhắc lại điều em nói ở slide pipeline: **loss so `z` thô, không
> bao giờ so `u` đã gate.** Nếu không, `fuse` có thể co nhỏ đầu ra để hạ loss giả tạo. Trong
> code, map thô và map đã fuse được **giữ ở hai tensor riêng**."

⚠️ **Nếu thầy vặn: "1,8% đó có phải nguyên nhân của cải thiện không?"**
> "Dạ không, và bọn em có phản chứng ngay trong bảng kết quả: **AES-ONLY không có gate**, bước
> 0 forward pass đúng bằng baseline — mà vẫn giảm box loss từ 0,0848 xuống 0,0755, tức **11%**.
> Nên 1,8% không phải nguồn của cải thiện."

## Trang 16 — Ranking loss ⏱ 1:00

> "Thành phần cuối: ranking loss.
>
> Lý do cần: metric của benchmark đo **thứ tự** các khung, chứ không đo giá trị điểm. Nên bọn
> em thêm một **pairwise hinge**.
>
> 【Chỉ (6)】 Tập cặp `P`: chỉ lấy những cặp mà điểm MOS của người **lệch nhau hơn delta**.
> Delta bằng **0,5**.
>
> 【Chỉ (7)】 Rồi hinge với **margin tau** bằng **0,1**.
>
> 【Nhấn — hai hằng số này khác vai trò】 **Delta quyết định cặp nào được giám sát.** Những cặp
> MOS gần bằng nhau — chỗ mà chính nhãn của người cũng không đáng tin — thì **không đóng góp
> gradient**. **Tau quyết định phải cách nhau bao xa.** Chỉ cần hơn đúng 0,1 là **hết phạt**.
> Nên loss này ràng buộc **thứ tự**, **không** ràng buộc giá trị tuyệt đối.
>
> 【Chỉ `p_j`】 Một điểm bọn em thấy gọn: `p_j` **không phải một output mới**. Nó là **sigmoid
> của logit phân loại vốn đã có sẵn**, của cái query có **GIoU lớn nhất** với crop `j`. Nên
> ranking loss này **không tốn thêm một tham số nào**. Và nó đúng bằng đại lượng mà metric
> Acc-K-trên-N dùng để xếp hạng lúc test — nên loss tối ưu **đúng cái thứ tự benchmark đo**.
>
> Bọn em giới hạn **512 cặp mỗi ảnh** để chặn chi phí bình phương, và chỉ áp ở **decoder layer
> cuối**."

## Trang 17 — Divider 04 ⏱ 0:05
> "Phần bốn, kết quả thực nghiệm."

---

## Trang 18 — Thiết lập thực nghiệm ⏱ 1:00

> "【Cột dữ liệu】 Bọn em dùng **tập init-view** của GAICD, theo đúng data loader của UNIC:
> **1.939 ảnh train, 349 ảnh test**. Em xin khai rõ: đây **không phải bọn em lọc**, đây là
> ràng buộc của loader gốc. Cả năm run **dùng chung một file JSON** nên ablation nhất quán.
>
> 【Cột huấn luyện】 DETR-R50 từ checkpoint công khai. **40 epoch**, một **GPU A10G**, batch
> hiệu dụng **8**. AdamW, lr `1e-4`, backbone `1e-5`, EMA decay 0,995, lambda_a bằng 1,
> **seed 42**.
>
> 【Cột năm cấu hình】 Năm cấu hình tương ứng preset R0 đến R4 trong code phát hành. Đánh giá
> ở **checkpoint epoch 39**.
>
> 【Bullet đỏ 1 — chủ động nói】 **Một so sánh bọn em xin loại trừ.** UNIC công bố
> 23,2 / 59,0 / 32,7 / 72,8, nhưng đó là **50 epoch trên toàn bộ GAICD**. Baseline của bọn em
> đạt 18,91 / 47,85 / 25,79 / 59,60 trên **tập con nhỏ hơn, 40 epoch, một GPU**. Khác dữ liệu,
> khác lịch huấn luyện, khác phần cứng — nên khoảng cách đó **không nói lên gì** về phương
> pháp. **Mọi so sánh trong bài đều là nội bộ giữa năm run.**
>
> 【Bullet đỏ 2】 Và bọn em phải **sửa một định danh metric**: bốn trường tên `class_error`
> kế thừa từ code UNIC **thực chất tính Acc-1-trên-5 và Acc-1-trên-10 của GAIC** — tức
> **càng cao càng tốt**, ngược hẳn với cái tên. Slide sau đọc theo chiều đã sửa."

⚠️ Bullet đỏ 2 là chi tiết ghi điểm — nó chứng minh bạn đọc code đến tận gốc. Nếu còn thời
gian thì nói thêm: *"Chính tác giả gốc để lại comment trong code rằng chỗ đó là 'hacked in'."*

## Trang 19 — Ablation năm cấu hình ⏱ 1:30 ⭐

> "Đây là bảng chính.
>
> 【Chỉ 4 cột trái】 Bốn cột này là ranking accuracy — **càng cao càng tốt**. 【Chỉ 2 cột phải】
> Hai cột này là loss hồi quy hộp — **càng thấp càng tốt**. Đỏ là giá trị tốt nhất mỗi cột.
>
> Ba phát hiện.
>
> **Một — localisation cải thiện ở mọi biến thể.** Không có cấu hình nào làm nó tệ đi. Tốt
> nhất là AUFE: box loss từ 0,0848 xuống **0,0740**, GIoU từ 0,0463 xuống **0,0406** — tức
> **12,7%** và **12,3%**.
>
> Và nó **cộng dồn**: AUFE tốt hơn **cả hai nhánh cha** của nó. Nghĩa là aesthetic và
> uncertainty đóng góp tín hiệu **một phần độc lập** với nhau, chứ không trùng lặp.
>
> **Hai — AUFE tốt nhất trên cả sáu trên sáu chỉ số.** Cả localisation lẫn ranking. **Không có
> đánh đổi.**
>
> **Ba — và em xin tự khai chỗ yếu.** AES-ONLY **thua baseline ở đúng một trong sáu cột**, cột
> Acc-1-trên-5 ngưỡng 0,90, chênh **0,57 điểm**. Bọn em **không** coi đó là kém thật, vì chỉ
> chạy **một seed** và mức chênh đó nằm trong nhiễu. Nhưng vẫn báo cáo đúng như đo được.
>
> 【Chỉ ghi chú dưới bảng】 Và một caveat bắt buộc: **total loss không so được** giữa các run
> bật và tắt uncertainty, vì hai bên khác thang đo — đúng như ví dụ số ở slide 14 đã cho thấy,
> loss âm là hợp lệ. Nên bọn em **chỉ so bằng sáu cột chung thang đo** này."

## Trang 20 — Localisation và ranking cùng cải thiện ⏱ 0:45

> "Hình này trực quan hoá đúng bảng vừa rồi.
>
> 【Chỉ (a)】 Hai cột loss hồi quy hộp. **Mọi biến thể đều thấp hơn baseline.** AUFE thấp nhất
> cả hai.
>
> 【Chỉ (b)】 Ranking accuracy ở ngưỡng 0,90. Mọi biến thể **có uncertainty** đều vượt baseline.
> AUFE cao nhất.
>
> 【Nhấn】 Điểm em muốn thầy chú ý: hiệu ứng ở panel (a) là **vô điều kiện** — không cấu hình
> nào làm localisation tệ đi. Còn AES-ONLY ở panel (b) thấp hơn baseline đúng 0,57 điểm, nằm
> trong nhiễu một seed, nên bọn em **không coi là hiệu ứng thật**."

✂️ Nếu thiếu giờ, slide này gộp vào slide 19 và bỏ qua nhanh.

## Trang 21 — Uncertainty học được nằm ở đâu ⏱ 0:50

> "Câu hỏi tiếp theo: `s` mà model học được, nó **nằm ở đâu**?
>
> 【Chỉ hình】 Đây là **sáu ảnh test đầu tiên theo thứ tự dataset** — em nhấn: **không chọn
> lọc**. Vành quanh ảnh là vùng 20% mà FEM ngoại suy, tô theo `s`, **càng sáng nghĩa là
> log-variance càng lớn**.
>
> Quan sát được: head gán `s` **lớn nhất** cho biên nối tiếp nội dung **giàu cấu trúc, tần số
> cao** — ví dụ **vệt nắng trên mặt nước** ở panel 3. Và `s` **nhỏ nhất** cho biên nối tiếp
> **trời hoặc nước phẳng**. Đúng như trực giác ban đầu ở slide 5.
>
> Một con số kiểm chứng được: trong **20 ảnh** render, khung top-1 **vượt ra ngoài biên gốc ở
> 18 ảnh**, xa nhất tới **14,3% canvas** — đúng bằng toàn bộ bề rộng vành.
>
> 【Tự khai】 Em xin nói rõ: đây là **quan sát định tính, không phải phép đo**. Sáu ảnh, một
> seed, và toạ độ đăng ký ở **độ phân giải lưới** chứ không pixel-exact. Kiểm chứng định lượng
> tương quan này là việc còn phải làm."

## Trang 22 — Năm ảnh các biến thể bất đồng nhất ⏱ 0:50

> "Và đây là hình em cố tình làm **ngược** với thói quen.
>
> Bọn em chọn năm ảnh theo tiêu chí **IoU cặp nhỏ nhất giữa năm run** trong 349 ảnh — tức là
> **năm ca khó nhất**, nơi các biến thể bất đồng nhau nhất. 【Nhấn】 Quy tắc chọn này **mù** với
> việc cấu hình nào đúng. Không phải chọn ảnh nào đẹp nhất.
>
> Và kết quả **không cấu hình nào thắng quá hai hàng**. AUFE+RANK tốt nhất ở hàng 3 và 4,
> nhưng **sụp ở hàng 1 và 2** — IoU chỉ **0,30** so với **0,78** của AUFE.
>
> 【Chỉ Table II trong caption】 Bọn em còn đo thêm một thống kê riêng: IoU trung bình với
> ground-truth MOS cao nhất, trên toàn bộ 349 ảnh. Kết quả: **năm cấu hình hoà nhau**, toàn
> dải chỉ chênh **0,0081**.
>
> 【Nhấn — đây là cách đọc đúng】 Nghĩa là: tín hiệu mới **đổi quyết định ở thiểu số ca**
> tranh cãi, và **để yên phần còn lại**. Đó **đúng là điều một thay đổi mức recipe nên làm**,
> và nó khớp với việc biên độ cải thiện là vài điểm chứ không phải vài chục điểm."

## Trang 23 — Divider 05 ⏱ 0:05
> "Phần cuối, kết luận."

---

## Trang 24 — Kết luận, hạn chế và hướng tiếp theo ⏱ 1:15

> "【Cột 1】 **Kết luận.** Hai head tuyến tính, một gate và một ranking term, chèn tại **một
> điểm**, identity-initialised — cải thiện **nhất quán** localisation, giảm 12,7% box và 12,3%
> GIoU, và cải thiện cả ranking accuracy. AUFE tốt nhất trên **cả sáu chỉ số**. **Không có
> đánh đổi** như bản đọc metric sai trước đây tưởng.
>
> 【Cột 2】 **Hạn chế — em xin nói trước.** Mỗi cấu hình chỉ **một run, một seed**, nên **không
> có khoảng tin cậy**. Chưa đánh giá trên **dataset thứ hai**. Tập init-view **kế thừa từ
> upstream**, chưa kiểm phân phối MOS so với GAICD đầy đủ. Teacher thẩm mỹ dùng
> **off-distribution** ở mức patch. Và tổng lại: 【nhấn】 **đây là một training recipe, không
> phải một bổ sung mới về kiến trúc.**
>
> 【Cột 3】 **Hướng tiếp theo**, và em xin tách làm **hai loại khác hẳn nhau**.
>
> **Bề rộng bằng chứng:** ít nhất **3 seed** kèm kiểm định, thêm **FLMS**, chạy **GAICD đầy
> đủ**, và kiểm định **định lượng** tương quan giữa `s` và mật độ biên. Nhóm này làm claim hiện
> tại **chắc hơn**, nhưng **không đổi bản chất**.
>
> **Thay đổi về chất:** điều kiện hoá **chính quá trình ngoại suy** bằng `s` — để `s` quyết
> định **cách** biên được tưởng tượng, chứ không chỉ **mức tin** sau khi đã tưởng tượng xong.
> Và thay teacher bằng loại **huấn luyện native theo patch**. Nhóm này mới là **câu hỏi kiến
> trúc**.
>
> Bài này dừng ở mức recipe, và bọn em khai đúng như vậy."

## Trang 25 — Cảm ơn ⏱ 0:20

> "Phần trình bày của nhóm em đến đây là hết. Em cảm ơn thầy cô và các bạn đã lắng nghe. Nhóm
> em rất mong nhận được câu hỏi và góp ý ạ."

---

# CÂU HỎI DỰ KIẾN — trả lời soạn sẵn

**Q. "`z_i` với `z_out` khác nhau chỗ nào?"** ← chắc chắn bị hỏi
> "Dạ `z_i` là **bài làm**: đặc trưng FEM đoán ra cho ô nằm **ngoài biên** ảnh đầu vào — chỗ
> đó không có pixel nào. `z_out` là **đáp án**: đặc trưng thật tại đúng ô đó, do nhánh EMA mã
> hoá **ảnh chưa cắt** mà có. Cùng 256 chiều, cùng vị trí lưới, nên trừ nhau được."

**Q. "Sao phải có stop-gradient?"**
> "Dạ để nhánh EMA chỉ làm **người chấm**, không học từ loss này. Nếu bỏ stop-gradient thì hai
> nhánh cùng chạy về nghiệm tầm thường — cả hai xuất ra hằng số là loss bằng 0 ngay mà không
> học được gì. EMA được cập nhật bằng **trung bình trượt của student**, không phải bằng gradient."

**Q. "Thế `L_extra` đâu, sao không thấy trong tổng loss?"**
> "Dạ nó **bị thay thế**, không phải cộng thêm. Công thức (3) **chiếm đúng chỗ** của (1). Trong
> code là một hàm **override** trả về **cùng một key**. Nên tổng loss luôn chỉ có **một** số
> hạng ngoại suy: bật uncertainty thì là (3), tắt thì rút gọn **đúng về** (1)."

**Q. "Vì sao loss âm mà bảo không sao?"**
> "Dạ vì tại điểm dừng, giá trị số hạng bằng **1 cộng log `r`**, mà cái đó **âm khi `r` nhỏ hơn
> 1 trên `e`**, tức khoảng 0,368. Run của bọn em có `r` cỡ **0,05**, nằm sâu trong vùng đó.
> Loss âm nghĩa là **phần lớn vị trí biên có sai số nhỏ và head đã học được để nói ra điều
> đó**. Đó là tính chất của hàm mục tiêu."

**Q. "AUFE tốt nhất rồi, thêm AUFE+RANK làm gì?"**
> "Dạ đúng là AUFE+RANK **không** thắng AUFE. Nhưng nó vẫn thắng baseline ở cả bốn cột accuracy.
> Bọn em giữ nó trong bảng vì đó là **kết quả âm tính có ích**: ranking loss ở dạng hiện tại
> **chưa cộng thêm được gì** lên trên hai nhánh kia. Bọn em báo cáo đúng như đo được, không bỏ
> nhánh thua ra khỏi bảng."

**Q. "Code các em nằm ở đâu, có sửa code gốc không?"**
> "Dạ code mới nằm trong thư mục `UNIC_Q4`, 9 file. Thư mục UNIC gốc bọn em **không sửa một
> dòng nào** — bọn em **subclass** ra chứ không sửa tại chỗ, để lúc nào cũng so được với
> baseline."

**Q. "Làm sao chứng minh không phá baseline?"**
> "Dạ bọn em có **test tự động**. Test đặt lambda_a bằng 0 và `s` bằng 0, rồi so loss của bọn em
> với loss gốc trên cùng input ngẫu nhiên — khớp trong sai số **1e-6**, cùng ra `0.71460354`."

---

## Checklist 10 phút trước khi vào

1. **`z_i` = bài làm (FEM đoán) · `z_out` = đáp án (EMA đọc ảnh chưa cắt) · `sg` = đáp án không tự sửa mình**
2. **`e` mũ trừ `s` = trọng số phạt · cộng `s` = tiền phạt cho lời khai · điểm dừng `s* = log r`**
3. Ba con số: **−12,7% · −12,3% · 6/6 chỉ số**
4. Câu về gate: *"co 1,8%, và đó là bất lợi"* — **đừng nói "trùng từng bit"**
5. Tên đúng: **FEM** (không phải neck) · **Acc-K-trên-N** (không phải class error)
6. Hạn chế thì **nói trước**. Không nói "SOTA", "vượt trội", "Q1".
