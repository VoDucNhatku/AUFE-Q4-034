# 034 — Script thuyết trình (đọc thành lời)

- Paper id: 034 · AUFE-Q4 · Ngày: 2026-07-25
- Dùng kèm `notes/034-slide-plan.md` (19 slide chính + 6 backup)
- Hỏi đáp sâu: `notes/on-tap-van-dap-aufe-q4.md`
- Ký hiệu trong file: 【…】 = động tác/chỉ vào · ⏱ = thời lượng · ⚠️ = bẫy, đọc kỹ
- **Tổng ~19 phút 30.** Số trong ngoặc là mốc cộng dồn.

> **Ba nguyên tắc khi nói**
> 1. Câu ngắn. Đọc to lên nghe được là được — đừng viết văn.
> 2. Đến chỗ hạn chế thì **nói trước**, đừng chờ thầy hỏi. Bị bắt một lỗi giấu đi đắt hơn nhiều.
> 3. Không dùng chữ "SOTA", "vượt trội", "Q1". Mức đã chốt: **T1 · Scopus/Q4**.

---

## SLIDE 1 — Bìa ⏱ 0:30 (0:30)

> "Em chào thầy. Hôm nay em xin báo cáo đề tài **cắt ảnh không giới hạn** — unbounded image
> cropping.
>
> Cụ thể là em mở rộng framework **UNIC**, bằng cách gắn thêm hai tín hiệu: **thẩm mỹ theo
> vị trí** và **độ bất định theo vị trí**.
>
> Em xin nói trước về mức đóng góp để thầy tiện theo dõi: đây là đóng góp ở **mức công thức
> huấn luyện**, em không đổi kiến trúc. Em tự chấm là **tier T1**, dải hội nghị hoặc
> Scopus-Q4. Em sẽ không nói quá lên trong suốt bài."

⚠️ Câu cuối rất quan trọng. Nói ngay từ slide 1 thì cả buổi thầy sẽ nghe với tâm thế khác.

---

# ① INTRODUCTION

## SLIDE 2 — Context ⏱ 1:00 (1:30)

> "Bài toán cắt ảnh là: cho một tấm ảnh, chọn ra khung có bố cục đẹp nhất.
>
> 【Chỉ ảnh bên trái】 Tất cả hệ thống hiện nay đều cắt **vào trong**. Khung kết quả luôn
> nằm gọn bên trong ảnh gốc.
>
> Nhưng như vậy là **mù** trước lỗi khung phổ biến nhất khi chụp: **chủ thể bị cắt cụt ngay
> ở biên**. Ảnh đã lỡ chụp thiếu rồi thì cắt kiểu gì cũng không cứu được.
>
> 【Chỉ ảnh bên phải】 Muốn sửa lỗi đó thì khung phải **nới ra ngoài** ảnh gốc. Đó là bài
> toán *unbounded cropping*.
>
> Nói một câu cho dễ nhớ: **ảnh không xấu vì người ta cắt sai, mà vì máy ảnh đã dừng quá
> sớm.**"

**Chuyển:** "Vậy làm sao một model đề xuất được khung nằm ở vùng nó chưa từng nhìn thấy?"

## SLIDE 3 — Background: UNIC làm được bằng cách nào ⏱ 1:15 (2:45)

> "UNIC giải bằng ý tưởng gọi là **ngoại suy đặc trưng** — feature extrapolation.
>
> 【Chỉ hàng trên của hình】 Luồng như sau. Ảnh vào đi qua **extractor**, thành một **bản đồ
> token**.
>
> Rồi đến **FEM** — Feature Extrapolation Module, gồm **6 transformer block**. Nó đệm thêm
> một **vành 20% mỗi cạnh** toàn ô rỗng, rồi *tưởng tượng* ra đặc trưng cho những ô đó.
> Em nhấn mạnh: nó **không sinh pixel**, nó sinh **vector đặc trưng**. Vì không gian đặc
> trưng vốn đã dành riêng cho việc chấm bố cục, còn sinh pixel thì dễ tạo ra vùng không thật.
>
> Để thầy hình dung quy mô: vành 20% mỗi cạnh làm diện tích canvas gấp 1,96 lần. Tức là
> **gần một nửa số ô trên bản đồ token là do FEM bịa ra**.
>
> Câu hỏi tiếp theo là lấy đâu ra nhãn để dạy nó. 【Chỉ nhánh dưới】 UNIC không cần người gán
> nhãn. Họ cho một **bản sao EMA** của mạng đọc **ảnh chưa cắt** — tức là ảnh vẫn còn nguyên
> phần rìa. Bản sao đó cho ra đáp án cho đúng vùng rìa. Rồi ép phần tưởng tượng khớp với đáp
> án đó. Đây chính là công thức masked image modelling, nhưng chuyển từ giữa ảnh ra **biên
> của bản đồ đặc trưng**."

⚠️ Gọi **FEM**. Không gọi "neck" — "neck" chỉ là tên biến trong code.

## SLIDE 4 — Problem ⏱ 1:00 (3:45)

> "Và đây là chỗ em thấy có vấn đề.
>
> 【Chỉ ô trái】 Giả sử biên là **bầu trời phẳng**. Tưởng tượng tiếp rất dễ, đoán gần như
> chắc chắn đúng.
>
> 【Chỉ ô phải】 Còn đây, biên là một **vật thể bị cắt cụt**, nhiều cấu trúc, nhiều chi tiết.
> Tưởng tượng tiếp cực khó, sai là chuyện bình thường.
>
> Vấn đề là: **UNIC đối xử với hai vùng này y hệt nhau.** Hàm loss phạt hai chỗ bằng đúng
> một trọng số. Và decoder, khi chấm điểm các khung, cũng **tin tưởng hai vùng như nhau**.
>
> Một người biên tập ảnh thì không làm vậy. Họ biết chỗ nào mình đoán chắc, chỗ nào mình đoán
> bừa, và họ trừ hao cho chỗ đoán bừa.
>
> Em gọi vấn đề này là **uniform in confidence** — mô hình thiếu hẳn khái niệm *độ tin cậy
> theo từng vị trí*."

**Chuyển:** "Đó là khoảng trống em nhắm vào."

## SLIDE 5 — Đóng góp (teaser) + 3 câu hỏi ⏱ 0:45 (4:30)

> "Em đặt ba câu hỏi nghiên cứu.
>
> **Một:** gắn một **tiên nghiệm thẩm mỹ theo vị trí**, chưng cất từ một mô hình chấm điểm
> thẩm mỹ đã đóng băng — có cải thiện bố cục trên canvas mở rộng không?
>
> **Hai:** mô hình hoá **độ bất định ngoại suy theo từng vị trí**, rồi dùng nó để **gate**
> đầu vào của decoder — có cho crop tốt hơn không?
>
> **Ba:** thêm một **ranking loss** trên điểm đánh giá của người — có biến đặc trưng tốt hơn
> thành **thứ tự crop** tốt hơn không? Vì thứ tự mới là cái benchmark thực sự đo.
>
> Câu trả lời của em là **AUFE**: hai head nhỏ, một gate, một số hạng loss, đặt tại **đúng
> một điểm chèn**.
>
> Điểm em muốn thầy giữ trong đầu cả bài: em **không đụng extractor, không đụng decoder**.
> Nhờ vậy mọi cải thiện đo được đều quy về **tín hiệu em thêm vào**, chứ không phải do mô
> hình to hơn."

---

# ② RELATED WORK

## SLIDE 6 — Bốn nhóm công trình ⏱ 1:15 (5:45)

> "Đề tài của em đứng trên bốn nhóm công trình.
>
> **Nhóm một — cắt ảnh và bố cục.** GAIC của Zeng, TPAMI 2020, đặt bài toán cắt ảnh thành
> **xếp hạng** các khung ứng viên theo điểm MOS của người chấm, và cho ra benchmark GAICD mà
> em dùng. Ranking loss của em thừa kế đúng cách nhìn theo cặp này. UNIC 2023 là **baseline
> em xây trên**.
>
> **Nhóm hai — bất định trong dự đoán dày đặc.** Kendall và Gal 2017 đưa ra dạng
> heteroscedastic negative log-likelihood. Em mượn **nguyên dạng công thức**, không sửa. Nhưng
> em áp nó lên một residual mà nó **chưa từng được thiết kế cho**: sai lệch giữa đặc trưng
> *ngoại suy* và đáp án EMA. Em coi việc chuyển đó là một **lựa chọn thiết kế cần kiểm chứng
> bằng thực nghiệm**, không phải một điều chắc thắng.
>
> **Nhóm ba — thẩm mỹ và chưng cất.** Các mô hình chấm thẩm mỹ dựa trên CLIP, ví dụ head của
> LAION, chấm điểm cho **cả tấm ảnh**. Em không dùng nó để chấm crop đã cắt xong. Em chưng cất
> **kích hoạt trung gian theo từng patch** vào một head nhỏ, để thông tin thẩm mỹ có mặt
> **theo không gian** trên bản đồ đã mở rộng.
>
> **Nhóm bốn — backbone phát hiện.** Decoder theo họ DETR, em **thừa kế nguyên vẹn** từ UNIC."

## SLIDE 7 — Ta đứng ở đâu ⏱ 0:45 (6:30)

> "Tổng lại thì khoảng trống là chỗ này: **chưa có ai gắn độ tin cậy theo vị trí vào chính
> bước ngoại suy đặc trưng.**
>
> Em xin nói thẳng luôn mức đóng góp, để thầy khỏi phải hỏi: đây là đóng góp ở **mức recipe**
> — thêm loss, thêm head, không đổi kiến trúc. Theo thang em dùng thì là **T1**. Em định vị
> ở dải **hội nghị hoặc Scopus-Q4**, và em **không** claim Q1."

---

# ③ MAIN CONTRIBUTION

## SLIDE 8 — Toàn cảnh pipeline ⏱ 2:00 (8:30) ⭐

> "Đây là toàn bộ phương pháp. Em xin đọc hình theo ba tầng.
>
> **Tầng trên — cả luồng.** 【Rê tay từ trái sang phải】 Ảnh vào, extractor, FEM, **AUFE**,
> decoder, ra khung đề xuất. Thầy để ý màu: **mọi hộp màu xám là UNIC gốc, em không sửa gì
> cả. Chỉ có đúng một hộp màu cam** — đó là phần của em.
>
> 【Chỉ hai ảnh hai đầu】 Hai ảnh này là ảnh thật từ tập test. Bên trái là ảnh model nhận
> vào. Bên phải là khung mà chính run của em đề xuất. Thầy để ý **khung đỏ thò hẳn ra ngoài
> biên trái**, vào vùng màu xám. Vùng xám đó không có pixel nào cả — nó đúng bằng phần model
> phải tự tưởng tượng. Đó chính là hành vi *unbounded* mà đề tài nhắm tới.
>
> **Tầng giữa — phóng to bên trong AUFE.** 【Chỉ lưới ô vuông bên trái】 Đây là bản đồ token
> sau khi FEM làm việc. Ô xám ở giữa là token **nhìn thấy được**, ô cam ở vành là phần
> **ngoại suy**, đúng 20% mỗi cạnh.
>
> Điểm quan trọng nhất: **chỉ có token ở vành mới đi vào AUFE.** 【Rê theo mũi tên】 Chúng đi
> qua hai head, ra `a` và `s`, rồi qua gate, rồi qua fuse, thành `u`, rồi được **ghi đè trở
> lại đúng cái vành đó** 【chỉ lưới bên phải】.
>
> Còn **token nhìn thấy thì đi thẳng xuống decoder, không bị đụng vào** 【chỉ mũi tên
> bypass】. Và bản thân decoder cũng không đổi một dòng nào.
>
> **Tầng dưới — chỉ có lúc train.** Nhánh EMA cho đáp án `z_out`. Teacher thẩm mỹ đóng băng
> cho đáp án `a_out`.
>
> Và 【chỉ mũi tên đỏ】 chỗ này em muốn nói kỹ: hàm loss đọc **`z` thô**, chứ **không** đọc
> `u` đã qua gate. Lý do: nếu loss đọc `u`, thì `fuse` hoàn toàn có thể **co đầu ra của nó
> nhỏ lại** để hạ loss một cách giả tạo, mà chẳng học được gì. Trong code em giữ hai tensor
> riêng biệt để chuyện đó không xảy ra được."

⚠️ Slide này 2 phút, dài nhất bài. Đừng vội. Nếu thầy hiểu slide này thì phần sau nhẹ hẳn.

## SLIDE 9 — Nhánh thẩm mỹ ⏱ 1:15 (9:45)

> "Nhánh thứ nhất: thẩm mỹ.
>
> Rất đơn giản — **một lớp linear**, chiếu token 256 chiều xuống một mô tả 32 chiều. Em gọi
> là `a`.
>
> Câu hỏi là dạy nó bằng gì. 【Chỉ chuỗi teacher】 Em lấy ảnh cho qua **CLIP ViT-L/14**, rồi
> qua head chấm thẩm mỹ của LAION. Nhưng em **không lấy điểm số đầu ra**. Em lấy **kích hoạt
> 64 chiều ở lớp trung gian**, vì đó là lớp sâu nhất mà vẫn còn là một *bản đồ* theo không
> gian. Rồi PCA từ 64 xuống 32, lưu thành lưới 16×16 cho mỗi ảnh.
>
> Hai điểm em muốn nhấn:
>
> Thứ nhất, teacher **đóng băng và tính sẵn offline một lần**. Lúc train chỉ đọc file `.npy`.
> Nên **chi phí mỗi bước huấn luyện không đổi** so với baseline.
>
> Thứ hai, nhánh EMA **không tham gia** vào cái đáp án này. Đây là hai nguồn giám sát độc lập.
>
> Và đây là chỗ em xin **tự khai rủi ro trước**: em đang dùng một mô hình chấm **cả tấm ảnh**
> ở mức **từng patch nhỏ**. Đó là dùng **sai phân phối** — off-distribution. Em không giấu
> chuyện này. Đó chính là lý do em có riêng một nhánh ablation tên **Aes-only**, để đo xem tín
> hiệu này có thật sự có ích hay không. Em đánh dấu công thức này là *design — cần thực
> nghiệm*."

## SLIDE 10 — Nhánh bất định + gate ⏱ 1:30 (11:15)

> "Nhánh thứ hai: bất định. Đây là phần có nhiều toán nhất, em xin đi chậm.
>
> Head thứ hai dự đoán một số thực `s` cho mỗi vị trí — em gọi là **log-phương sai**.
>
> 【Chỉ công thức loss】 Nó vào hàm loss theo dạng này: `e` mũ trừ `s`, nhân với residual `r`,
> cộng `s`. Đây là **heteroscedastic NLL** của Kendall và Gal, em mượn nguyên dạng — em đánh
> dấu *[cited]*.
>
> 【Chỉ công thức residual】 Còn `r` là sai lệch giữa đặc trưng ngoại suy và đáp án EMA, cộng
> thêm sai lệch thẩm mỹ.
>
> **Cơ chế tự cân bằng** — em xin giải thích trực giác. Nếu một vị trí khó, `r` lớn, thì head
> có thể **nâng `s` lên** để làm trọng số `e` mũ trừ `s` nhỏ lại — tức là tự giảm hình phạt
> cho chỗ nó biết là khó. Nhưng nó không thể nâng vô hạn, vì có số hạng **cộng `s`** kéo lại.
>
> 【Chỉ điểm dừng】 Và đây là chỗ đẹp nhất. Đạo hàm theo `s` cho bằng 0, ta được
> **`s` sao bằng log của `r`**. Nghĩa là: **khi hội tụ, head bất định báo cáo đúng log của sai
> số thật.** Nó trở thành một **bộ ước lượng sai số ngoại suy, mà không cần một nhãn nào cả**
> — chỉ dùng đúng hàm loss mà hệ thống vốn đã tính. Em đánh dấu *[derived]*.
>
> 【Chỉ công thức gate】 Rồi chính đại lượng đó điều khiển gate: token nào bất định cao thì bị
> nhân với một hệ số nhỏ hơn. Nên decoder **tự động bớt tin** những vùng nó tưởng tượng kém.
> Cái này em đánh dấu *[design]*, vì không có chứng minh, chỉ có thực nghiệm."

## SLIDE 11 — Ranking loss + tổng loss ⏱ 0:45 (12:00)

> "Thành phần thứ ba: ranking loss.
>
> Lý do cần nó: metric của benchmark đo **thứ tự** các khung, chứ không đo giá trị điểm tuyệt
> đối. Nên em thêm một hinge theo cặp.
>
> Có hai hằng số và em xin tách bạch, vì hai cái này hay bị lẫn.
>
> **Delta bằng 0,5** là ngưỡng **chọn cặp**. Chỉ những cặp mà điểm người chấm lệch nhau hơn
> 0,5 mới được coi là cặp tốt-xấu thật. Những cặp gần bằng nhau — chỗ mà chính nhãn của người
> cũng không đáng tin — thì **không sinh gradient** gì cả.
>
> **Tau bằng 0,1** là **biên**. Chỉ cần model cho khung tốt hơn khung kém đúng 0,1 là hết
> phạt. Nên loss này ràng buộc **thứ tự và khoảng cách**, chứ không ép giá trị tuyệt đối.
>
> Một điểm em thấy gọn: điểm `p` **không phải output mới**. Nó là sigmoid của logit phân loại
> vốn đã có sẵn. Nên ranking loss này **không tốn thêm một tham số nào**.
>
> 【Chỉ tổng loss】 Tổng lại: loss bố cục, cộng loss ngoại suy có bất định, cộng lambda_r nhân
> ranking loss."

## SLIDE 12 — Safety by construction ⏱ 0:45 (12:45) ⭐

> "Slide này là về **tính công bằng của ablation**.
>
> Em khởi tạo sao cho các nhánh mới gần như **vô hiệu** ở bước 0: head bất định khởi tạo bằng
> 0 nên `s` bằng 0 chính xác; `fuse` khởi tạo bằng ma trận đơn vị ghép khối 0; gate bias đặt
> bằng 4.
>
> Em xin phát biểu **chính xác**, vì chỗ này em từng viết sai và đã tự sửa.
>
> **Mọi run khởi tạo từ cùng một bộ trọng số.** Nhánh thẩm mỹ giữ đầu vào decoder **y hệt**
> baseline. Nhánh bất định thì làm token vành **co lại đúng một hằng số**: sigma của 4, bằng
> **0,982** — tức **1,8%**. Và 1,8% đó là **bất lợi**, không phải lợi thế.
>
> Nên chênh lệch đo được về sau **đến từ quá trình học**, không phải từ khởi tạo may rủi.
>
> Em xin nói thêm: bản thảo trước em viết là 'trùng từng bit'. Em tự chạy kiểm tra bằng số,
> phát hiện câu đó sai vì cái gate 0,982, và đã sửa lại trong paper."

⚠️ **Nếu thầy vặn: "vậy 1,8% đó có phải là nguyên nhân của cải thiện không?"**
> "Dạ không, và em có phản chứng ngay trong bảng kết quả. Nhánh **Aes-only không có gate**,
> bước 0 forward pass đúng bằng baseline — mà nó vẫn giảm `loss_bbox` từ 0,0848 xuống 0,0755,
> tức **11%**. Nên 1,8% không phải nguồn của cải thiện."

---

# ④ EXPERIMENT RESULTS

## SLIDE 13 — Setup + ma trận ablation ⏱ 0:45 (13:30)

> "Về thiết lập thí nghiệm.
>
> Dữ liệu là GAICD, nhưng em xin khai rõ: em dùng **tập con init-view, 1.939 ảnh train và 349
> ảnh test**. Đây **không phải em lọc** — đây là ràng buộc của data loader gốc, nó chỉ lấy
> những ảnh có sẵn khung khởi tạo. Cả 5 run dùng chung đúng một file JSON nên ablation nhất
> quán nội bộ.
>
> Extractor khởi tạo từ checkpoint DETR-R50 công khai. Mỗi run **40 epoch**, trên **một GPU
> A10G**, batch hiệu dụng **8**.
>
> 【Chỉ bảng】 Và đây là 5 cấu hình. Em xin nhấn: đây là **công tắc**, không phải 5 cài đặt
> khác nhau. Cùng một đường code, chỉ bật tắt cờ. R0 là baseline, R3 là cấu hình em đề xuất."

## SLIDE 14 — Sửa nhận dạng metric ⏱ 1:30 (15:00) ⭐

> "Trước khi vào bảng kết quả, em phải báo cáo một chuyện.
>
> Code UNIC gốc báo ra bốn trường tên là `class_error`. Nghe tên thì ai cũng hiểu là **lỗi
> phân loại — thấp hơn là tốt hơn**. Bản phân tích trước của em đọc đúng theo tên đó.
>
> Nhưng khi em đọc xuống mã nguồn thì phát hiện tên đó **sai**.
>
> 【Chỉ dòng code 1】 Ngay tại chỗ gán, chính tác giả gốc để lại comment: *'cái này đáng lẽ
> phải là một loss riêng, không nên nhét bừa vào đây'*.
>
> 【Chỉ dòng code 2】 Và đọc vào hàm thật thì nó làm thế này: lấy **một** khung model tự tin
> nhất, so với **năm** khung được người chấm cao nhất, tính IoU, vượt ngưỡng thì tính là
> trúng, rồi chia cho 349 ảnh.
>
> Đó **chính xác là định nghĩa Acc-1-trên-5** của GAIC. Tức là một **độ chính xác — CAO hơn
> là TỐT hơn**. Hoàn toàn ngược với cái tên.
>
> Hệ quả: bản trước em báo cáo là *'có đánh đổi giữa định vị và phân loại'*. **Đọc đúng chiều
> thì không có đánh đổi nào cả.**
>
> Em xin nhấn một câu: **không có con số nào bị thay đổi.** Chỉ có tên cột và chiều so sánh
> được sửa lại cho đúng."

⚠️ Slide này là slide ghi điểm mạnh nhất. Nó cho thấy đọc code đến tận gốc và **tự bắt lỗi
của chính mình**. Nói chậm, tự tin, đừng xin lỗi.

## SLIDE 15 — Kết quả chính ⏱ 1:30 (16:30) ⭐

> "Đây là bảng ablation đầy đủ, đọc đúng chiều.
>
> 【Chỉ 4 cột trái】 Bốn cột này là ranking accuracy, **cao hơn tốt hơn**. 【Chỉ 2 cột phải】
> Hai cột này là loss hồi quy hộp, **thấp hơn tốt hơn**.
>
> Em rút ra ba phát hiện.
>
> **Một — định vị hộp cải thiện ở mọi biến thể.** Không có cấu hình nào làm nó tệ đi. Tốt nhất
> là R3: giảm **12,7%** loss hộp và **12,3%** GIoU. Và nó **cộng dồn** — R3 tốt hơn cả hai
> nhánh cha của nó, nghĩa là thẩm mỹ và bất định đóng góp tín hiệu **một phần độc lập** với
> nhau, chứ không trùng lặp.
>
> **Hai — R3 thắng baseline ở cả sáu trên sáu metric.** Cả định vị lẫn xếp hạng. Không có
> đánh đổi.
>
> **Ba — em xin tự khai chỗ yếu.** Aes-only hụt baseline ở **đúng một trong sáu cột**, chênh
> **0,57 điểm**. Em **không** coi đó là kém thật, vì em chỉ chạy **một seed**, và mức chênh
> đó nằm trong nhiễu seed. Nhưng em vẫn báo cáo đúng như nó có.
>
> Và một caveat bắt buộc: **không được so total loss giữa các run bật và tắt bất định**, vì
> hai bên khác thang đo. Em sẽ giải thích ở slide sau."

## SLIDE 16 — Vì sao loss âm ⏱ 0:45 (17:15)

> "Thầy nhìn vào log sẽ thấy total loss của các run có bất định **xuống âm**, khoảng âm 3.
> Trong khi baseline là dương 1. Em xin giải thích, vì đây **không phải lỗi**.
>
> Số hạng `e` mũ trừ `s`, nhân `r`, cộng `s` — nó âm khi `r` nhỏ hơn trừ `s` nhân `e` mũ `s`.
>
> Cụ thể hơn: tại điểm dừng mà em nói ở slide 10, giá trị của số hạng bằng **1 cộng log `r`**.
> Cái đó **âm khi `r` nhỏ hơn 1 trên `e`**, tức khoảng **0,368**.
>
> Mà run của em có `r` cỡ **5 phần trăm**. Nằm sâu trong vùng đó.
>
> Nên **loss âm nghĩa là phần lớn vị trí biên có sai số nhỏ, và head đã học được để nói ra
> điều đó.** Đó là tính chất của hàm mục tiêu, không phải triệu chứng hỏng.
>
> Cách xử lý đúng là: so sánh giữa các run bằng **sáu metric chung thang đo**, đúng như em
> làm ở slide trước, và **tuyệt đối không so bằng total loss**."

## SLIDE 17 — Định tính + tự khai hạn chế ⏱ 1:00 (18:15)

> "Phần định tính. Em chia ba ý, và em xin nói thẳng cả chỗ không đẹp.
>
> **Một 【chỉ heatmap】** — đây là bản đồ `s` trên vành biên. Chỗ sáng là bất định cao. Quan
> sát được: head gán `s` lớn cho biên **nhiều cấu trúc**, và `s` nhỏ cho biên là **trời hoặc
> nước phẳng**. Đúng như trực giác ban đầu. Con số kiểm chứng được: trong 20 ảnh em render,
> **18 ảnh** có khung top-1 vượt ít nhất một biên, xa nhất là **14,3% canvas** — đúng bằng
> toàn bộ bề rộng vành.
> Em xin khai rõ: đây là **quan sát định tính, không phải phép đo**. Sáu ảnh, một seed, và
> đăng ký toạ độ ở độ phân giải lưới chứ không pixel-exact.
>
> **Hai 【chỉ bảng IoU】** — em tự đo thêm một thống kê ngoài benchmark: IoU trung bình giữa
> khung top-1 và khung tốt nhất của người. Kết quả: **năm biến thể hoà nhau**. Toàn dải chênh
> 0,008; R3 hơn baseline đúng 0,0008. Với một seed thì đó là **nhiễu, không phải cải thiện**.
> Em chủ động báo cáo chứ không giấu.
>
> **Ba 【chỉ hình so sánh】** — hình định tính này em chọn 5 ảnh mà **các run bất đồng nhau
> nhất** trong 349 ảnh. Tiêu chí chọn **mù với việc run nào đúng**. Và kết quả là **không run
> nào áp đảo** — baseline còn thắng một hàng, R4 tụt xuống IoU 0,30 ở một ảnh.
> Em cố tình chọn **hình khó nhất, không phải hình đẹp nhất**."

---

# ⑤ CONCLUSION

## SLIDE 18 — Kết luận + hạn chế ⏱ 0:45 (19:00)

> "Em xin tóm lại.
>
> **Làm được ba việc.** Một: hai head nhỏ, một gate, một ranking term tại một điểm chèn, cải
> thiện định vị **nhất quán** — 12,7% và 12,3%. Hai: em phát hiện và sửa lỗi đọc ngược metric,
> nên kết luận 'có đánh đổi' của bản trước **bị bác bỏ**. Ba: head bất định hội tụ về một ước
> lượng sai số ngoại suy **không cần nhãn**.
>
> **Và hạn chế, em xin nói trước.** Một: chỉ **một seed** cho mỗi cấu hình, không có khoảng
> tin cậy. Hai: chỉ **một dataset**, chưa có FLMS. Ba: dùng **tập con** init-view, em chưa
> kiểm phân phối MOS của nó so với GAICD đầy đủ. Bốn: teacher thẩm mỹ dùng **sai phân phối** ở
> mức patch."

## SLIDE 19 — Hướng tiếp theo ⏱ 0:45 (19:45)

> "Hướng tiếp theo em xin tách làm **hai loại khác hẳn nhau**, vì em nghĩ hai cái này hay bị
> gộp làm một.
>
> **Loại một — mở rộng bằng chứng.** Chạy ít nhất ba seed và kiểm định ý nghĩa. Đánh giá trên
> FLMS. Chạy GAICD đầy đủ để số đứng cạnh được số công bố. Và đo **định lượng** mối tương quan
> giữa `s` và độ giàu cấu trúc ở biên — hiện mới chỉ có quan sát bằng mắt.
> Nhóm này làm claim hiện tại **chắc hơn**, nhưng **không đổi bản chất đóng góp**.
>
> **Loại hai — đổi về chất.** Gate hiện tại chứng minh được rằng một ước lượng độ tin cậy
> theo vị trí là hữu ích **một khi đã có nó**. Nhưng nó vẫn đang tiêu thụ bản đồ đặc trưng do
> một bộ ngoại suy **đối xử mọi vị trí như nhau** sinh ra. Bước tiếp theo tự nhiên là làm
> **chính FEM biết bất định** — để `s` quyết định *cách* biên được tưởng tượng, chứ không chỉ
> *mức tin* sau khi đã tưởng tượng xong. Và thay teacher bằng loại huấn luyện **native theo
> patch**.
> Nhóm này mới là **câu hỏi kiến trúc**, và mới là thứ biện minh cho một claim mạnh hơn.
>
> Bài này dừng ở mức recipe, và em khai đúng như vậy.
>
> Em xin hết. Em cảm ơn thầy."

---

# PHỤ LỤC — câu trả lời cho slide backup

**B1. "Code em nằm ở đâu?"** (thầy hay hỏi ngay đầu)
> "Dạ toàn bộ code mới của em nằm trong thư mục `UNIC_Q4/`, 9 file. Thư mục `UNIC/` gốc em
> **không sửa một dòng nào** — em subclass ra chứ không sửa tại chỗ, để lúc nào cũng so được
> với baseline."

**B2. "Làm sao chứng minh em không phá baseline?"**
> "Dạ em có test tự động. Test T2 đặt lambda_a bằng 0 và `s` bằng 0, rồi so loss của em với
> loss upstream trên cùng input ngẫu nhiên — khớp trong sai số 1e-6. Em vừa chạy lại và nó ra
> đúng cùng một số: 0,71460354 cho cả hai."

**B3. "Sao số của em thấp hơn paper gốc?"** (UNIC gốc báo 23.2 / 59.0 / 32.7 / 72.8)
> "Dạ hai thiết lập **khác nhau nên không so được**: paper gốc dùng GAICD đầy đủ 2.636 trên
> 500 ảnh và train 50 epoch; em dùng tập con init-view 1.939 trên 349 và 40 epoch, một GPU.
> Vì vậy **mọi so sánh trong bài của em đều là nội bộ** giữa 5 run, dùng chung một split, một
> lịch train, một bộ đánh giá. Em **không** so với số công bố của UNIC ở bất kỳ đâu."

**B4. "Công thức này ở đâu ra?"** (thầy chỉ vào một công thức bất kỳ)
> Mỗi công thức trong bài đều có nhãn:
> - `[cited]` — heteroscedastic NLL (Kendall & Gal), smooth-L1 (Fast R-CNN), ranking theo cặp (GAIC)
> - `[derived]` — điểm dừng `s* = log r`; và việc lambda_a=0, s=0 rút về đúng loss gốc
> - `[design]` — gate, việc áp NLL lên residual ngoại suy, việc dùng lại logit làm điểm thẩm mỹ

**B5. "Chạy trên gì? Mất điện giữa chừng thì sao?"**
> "Dạ chạy trên Modal, GPU A10G. Em thiết kế **một epoch một subprocess**, xong mỗi epoch thì
> commit xuống volume bền, kèm checkpoint có cả model, EMA, optimizer, scheduler, epoch và
> trạng thái RNG, cộng file sha256 để kiểm tính toàn vẹn. Cơ chế này **đã bị thử thật** — có
> preempt GPU thật giữa chừng ở ba run, và cả một lần em phải đổi tài khoản. Không hỏng
> checkpoint nào."

**B6. "R3 tốt nhất rồi thì R4 thêm ranking loss để làm gì?"**
> "Dạ đúng là R4 **không** thắng R3. Nhưng R4 vẫn thắng baseline ở cả bốn cột accuracy. Em giữ
> nó trong bảng vì đó là **kết quả âm tính có ích**: nó cho thấy ranking loss ở dạng hiện tại
> **chưa cộng thêm được gì** lên trên hai nhánh kia, chứ không phải nó vô hại hay có hại
> chung chung. Em báo cáo đúng như đo được, không bỏ nhánh thua ra khỏi bảng."

---

## Checklist 10 phút trước khi vào

1. Thuộc **3 con số**: −12,7% · −12,3% · **6/6 metric**
2. Thuộc **1 câu về identity init**: *"cùng bộ trọng số; nhánh thẩm mỹ y hệt; nhánh bất định co 1,8%, và đó là bất lợi"* — **đừng nói "trùng từng bit"**
3. Thuộc **1 câu về loss âm**: *"1 + log r, âm khi r < 1/e ≈ 0,368; run của em r ≈ 0,05"*
4. Thuộc **tên đúng**: **FEM** (không phải neck) · **Acc-K-trên-N** (không phải class error)
5. Mở sẵn `notes/034-q4-results.md` ở màn hình khác — thầy hỏi số nào cũng chỉ được nguồn
6. Nhớ: hạn chế thì **nói trước**. Tier là **T1 / Scopus-Q4**, không nói Q1.
