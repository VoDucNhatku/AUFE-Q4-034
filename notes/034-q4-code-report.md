# 034 — Báo cáo code chi tiết: AUFE-Q4 (trích từng block + lý do, công dụng, mục tiêu)

- Paper id: 034 — UNIC "Beyond Image Borders" · Đề xuất: AUFE-Q4 (claims-ledger **C-005**, tier T1, band Scopus/Q4)
- Worker: gobal-orchestrator (code phase) · Ngày: 2026-07-17
- Nguyên tắc ràng buộc: **toàn bộ code mới nằm trong `UNIC_Q4/` + `modal_apps/034-q4/` — KHÔNG sửa bất kỳ file nào trong `UNIC/`**.
- File song song (thuật toán, cơ chế vận hành): `notes/034-q4-mechanism.md`.

## 0. Bản đồ file

| File mới | Vai trò | Sửa lỗi/bám kế hoạch nào |
|---|---|---|
| `UNIC_Q4/path_setup.py` | import upstream UNIC không cần sửa nó | ràng buộc "file riêng" |
| `UNIC_Q4/aufe_heads.py` | 3 nhánh mới H_aes / H_unc / gating+fuse | pipeline-new §2.4 |
| `UNIC_Q4/transformer_q4.py` | chèn AUFE vào giữa pretext_neck → decoder | pipeline-new §2.3–2.5 |
| `UNIC_Q4/conditional_detr_q4.py` | model wrapper + build + DETR-R50 init | FIX-1 (lỗi checkpoint) |
| `UNIC_Q4/losses_q4.py` | L_ext^AU + L_rank (criterion Q4) | pipeline-new §3 |
| `UNIC_Q4/precompute_teacher.py` | teacher thẩm mỹ LAION → `.npy` offline | plan checklist 1 & 3 |
| `UNIC_Q4/train_q4.py` | entry A-to-Z: train/eval/resume | FIX-1..4 + Q4-1..3 |
| `UNIC_Q4/tests/test_sanity.py` | 5 smoke test CPU, 0 đồng | mục "phải chạy được" |
| `modal_apps/034-q4/modal_app.py` | chạy cloud, bảo lưu train, đổi account | yêu cầu Modal của user |

Các lỗi baseline đã báo cáo trước đó và nơi fix:

| Lỗi đã báo cáo | Fix | Ở đâu |
|---|---|---|
| `--resume` default trỏ path không tồn tại, `strict=False` nuốt lỗi → model init ngẫu nhiên âm thầm | FIX-1: init DETR-R50 tường minh, ĐẾM số tensor khớp, <50 thì raise | `conditional_detr_q4.load_detr_r50_pretrain` |
| batch_size=2 (1 GPU) ≠ paper batch 8 → tụt Acc | FIX-2: gradient accumulation 2×4 = 8 hiệu dụng | `train_q4.train_one_epoch_q4` |
| `CUDA_VISIBLE_DEVICES="4"` hardcode → crash máy ≠ 5 GPU | FIX-3: auto-detect device | `train_q4.main` |
| Modal app cũ git-clone upstream → bỏ qua code local | app mới `add_local_dir` cả `UNIC/` lẫn `UNIC_Q4/` | `modal_apps/034-q4/modal_app.py` |
| Checkpoint không có RNG → resume không tái lập đúng stream dữ liệu | FIX-4: lưu/khôi phục RNG torch+cuda+numpy+random | `train_q4.rng_state_dict` |

---

## 1. `path_setup.py` — shim import upstream

```python
_DEFAULT = Path(__file__).resolve().parent.parent / "UNIC"
UNIC_ROOT = Path(os.environ.get("UNIC_ROOT", str(_DEFAULT))).resolve()
if not UNIC_ROOT.is_dir():
    raise RuntimeError(...)
if str(UNIC_ROOT) not in sys.path:
    sys.path.insert(0, str(UNIC_ROOT))
```

- **Lý do:** upstream code import kiểu phẳng (`import models`, `import util`) — chỉ chạy được khi cwd nằm trong `UNIC/`. Muốn code mới ở thư mục riêng mà vẫn subclass được upstream thì phải đưa `UNIC/` vào `sys.path` lúc runtime.
- **Công dụng:** mọi entry point của `UNIC_Q4` import file này ĐẦU TIÊN; sau đó `from models.transformer import Transformer` trỏ đúng vào code gốc chưa chỉnh.
- **Mục tiêu:** thỏa ràng buộc "code mới phải nằm ở file riêng, không trùng lên code hiện tại" ở mức cơ chế, không phải lời hứa. Biến `UNIC_ROOT` override được cho Modal (code nằm ở `/repo/UNIC`).

### Block 1.1 — shim API private torch 1.7 (phát hiện khi smoke test, 2026-07-17)

```python
if not hasattr(_linear_mod, "_LinearWithBias"):
    class _LinearWithBias(_linear_mod.Linear):        # torch 1.7: Linear bias=True
        ...
    _linear_mod._LinearWithBias = _LinearWithBias
if "torch._overrides" not in sys.modules:
    sys.modules["torch._overrides"] = torch.overrides  # đổi tên từ torch 1.8
```

- **Lý do:** upstream `models/attention.py` viết cho torch ~1.7, import 2 API private đã bị xóa/đổi tên từ torch 1.8: `_LinearWithBias` (thực chất là `nn.Linear(bias=True)`, dùng cho `out_proj` của MultiheadAttention) và module `torch._overrides` (nay là `torch.overrides`). Không có shim thì **mọi** phiên bản torch hiện đại — kể cả torch 2.3.1 trên Modal — chết ngay ở import.
- **Công dụng:** đăng ký lại 2 API dưới tên cũ TRƯỚC khi upstream được import; `UNIC/` vẫn nguyên vẹn. Kèm theo: thêm `timm` vào dependency (coco.py import), và `torch.load(..., weights_only=...)` tường minh ở 4 chỗ (torch ≥2.6 đổi mặc định — checkpoint của ta chứa RNG numpy nên cần `False`; riêng head LAION tải từ ngoài dùng `True` cho an toàn).
- **Mục tiêu:** đây chính là loại lỗi mà smoke test 0 đồng tồn tại để bắt — nếu để đến lúc chạy Modal mới lộ thì đã tốn tiền dựng image + GPU chỉ để nhận ImportError.

### Block 1.2 — hai lỗi runtime chỉ lộ khi chạy dataset thật trên Modal (2026-07-17)

```python
def _run(cmd, **kw):
    # cwd must be the UNIC root: datasets/coco.py hardcodes './init_view'
    subprocess.run(cmd, check=True, cwd="/repo/UNIC", **kw)

BASE_ARGS = ["--outpainting", "--outside_ratio", ...]
```

- **Lý do:** hai giả định ngầm của upstream mà test cục bộ (dữ liệu tổng hợp) không thể bắt được:
  1. `datasets/coco.py:54` hardcode `txt_path = './init_view'` — đường dẫn **tương đối theo cwd**. Subprocess trên Modal chạy từ `/repo` → `FileNotFoundError: ./init_view/idx_train.txt`. Fix: mọi subprocess đặt `cwd="/repo/UNIC"`.
  2. `--outpainting` và `--outside_ratio` là **cặp bắt buộc đi cùng nhau** (upstream `train.sh`/`test.sh` truyền cả hai): thiếu `--outside_ratio` thì `coco.py.__getitem__` không ghi `target["small_sign_in_all"]`, trong khi transform outpainting (`transforms.py:207`) luôn đọc key này → `KeyError` ở batch đầu tiên. Fix: thêm `--outside_ratio` vào `BASE_ARGS` (dùng chung train/evaluate/smoke).
- **Công dụng:** run smoke thất bại vẫn xác nhận được chuỗi phía trước: image build OK, model build OK (62 729 794 params), **DETR-R50 init khớp 419/767 tensors** (skip 39 từ ckpt), vào được training loop với `label_class=soft, unc_weight=0.00` (ramp-up epoch 0 đúng thiết kế).
- **Mục tiêu:** `UNIC/` vẫn không bị sửa — cả hai fix đều nằm ở lớp gọi (modal_app.py); đây là dạng lỗi "hợp đồng ngầm của mã gốc" phải ghi lại để người chạy local không lặp lại.

## 2. `aufe_heads.py` — ba nhánh mới trên token ngoại suy

### Block 2.1 — khởi tạo các lớp

```python
self.h_aes = nn.Linear(d_model, aes_dim)        # H_aes: z -> a ∈ R^32
self.h_unc = nn.Linear(d_model, 1)              # H_unc: z -> s ∈ R
self.gate_alpha = nn.Parameter(torch.tensor(1.0))
self.gate_beta  = nn.Parameter(torch.tensor(4.0))
self.fuse = nn.Linear(d_model + aes_dim, d_model)
```

- **Lý do:** đúng đặc tả pipeline-new §2.4 — mỗi head 1 lớp linear (đóng góp T1, không phình kiến trúc). `fuse` trong plan ghi Conv1×1; trên chuỗi token `[n,b,d]` Conv1×1 theo kênh ≡ Linear áp per-token (tương đương toán học — ghi rõ trong docstring để không ai tưởng code lệch plan).
- **Mục tiêu:** thêm đúng 2 linear + 1 linear fuse + 2 scalar — chi phí inference gần 0 (bảng Train-vs-Inference của plan).

### Block 2.2 — identity init (điểm mấu chốt để mọi run xuất phát từ baseline)

```python
nn.init.zeros_(self.h_unc.weight); nn.init.zeros_(self.h_unc.bias)   # s ≡ 0
with torch.no_grad():
    self.fuse.weight.zero_()
    self.fuse.weight[:, : self.d_model] = torch.eye(self.d_model)    # fuse = [I|0]
    self.fuse.bias.zero_()
```

- **Lý do:** sanity check của plan [derived] yêu cầu λ_a=0, s≡0 ⇒ rơi về đúng UNIC gốc. Zero-init H_unc cho s=0 **chính xác** (không phải xấp xỉ); fuse=[I|0] cho u = z̃; gate_beta=4 cho gate = σ(4) ≈ 0.982 ≈ 1.
- **Công dụng:** epoch 0 của R1–R4 hành xử như R0 → mọi khác biệt về sau là do HỌC được, không phải do nhiễu init. Đây cũng là điều kiện để so sánh ablation sạch.
- **Mục tiêu:** giảm rủi ro "s_i nổ/collapse" trong bảng rủi ro plan.

### Block 2.3 — forward với công tắc ablation

```python
if self.enable_unc:
    s = self.h_unc(z)
    gate = torch.sigmoid(self.gate_alpha * (-s) + self.gate_beta)
    z_tilde = z * gate
...
if self.enable_aes or self.enable_unc:
    u = self.fuse(torch.cat([z_tilde, a], dim=-1))
else:
    u = z          # R0: bypass hoàn toàn
```

- **Lý do:** `enable_aes/enable_unc` ánh xạ 1-1 vào ma trận ablation R0–R4; R0 trả `u = z` **exact** (không qua fuse) để baseline-fixed không dính bất kỳ phép nhân nào của nhánh mới.
- **Công dụng:** gating là công thức [design] của pipeline-new §2.4: token càng bất định (s lớn) → gate nhỏ → decoder tự bớt tin vùng "bịa".

## 3. `transformer_q4.py` — điểm chèn duy nhất vào kiến trúc

### Block 3.1 — subclass + delegate nhánh EMA

```python
class TransformerQ4(Transformer):
    def forward(self, src, mask, query_embed, pos_embed, part, label_class):
        if not part:
            return super().forward(...)   # nhánh EMA full-image: nguyên bản
```

- **Lý do:** nhánh EMA (part=False) là "GT ảo" của L_extra — plan giữ nguyên tuyệt đối; delegate về upstream đảm bảo byte-level không lệch.

### Block 3.2 — copy trung thực nhánh part=True + 1 điểm chèn

Toàn bộ hình học outpaint (pad 0.2, `mask_outpaint`, positional embedding, `pretext_neck` lấp `mask_token`) copy nguyên văn từ `UNIC/models/transformer.py:107-172`. Điểm chèn:

```python
latent_pred = self.pretext_neck(x_masked, ..., pos=pos_embed_unmasked)  # z_i (gốc)
# ===== AUFE Q4 =====
u_pred, a_pred, s_pred = self.aufe(latent_pred)
memory_raw = index_memory_outpaint.clone()
memory_raw[mask_outpaint[0]] = latent_pred      # (a) map z thô — cho loss
index_memory_outpaint[mask_outpaint[0]] = u_pred # (b) decoder ăn u_i
aes_map[mask_outpaint[0]] = a_pred               # (c) map a_i cùng lưới
unc_map[mask_outpaint[0]] = s_pred               #     map s_i cùng lưới
# ===================
hs, references = self.decoder(tgt, index_memory_outpaint, ...)
```

- **Lý do (a):** công thức L_ext^AU so `z_i` (đầu ra FEM thô) với `sg(z_i^out)` — KHÔNG so `u_i`. Nếu đưa u vào loss thì fuse có thể "gian lận" bằng cách hạ biên độ. Vì vậy giữ 2 map song song: `memory` (z thô, đúng ngữ nghĩa upstream — sanity check tự động đúng) và `memory_fused` (cái decoder thực sự dùng).
- **Lý do (c):** a_i, s_i được rải lên **cùng lưới outpaint** với memory → criterion cắt biên bằng đúng một bộ hình học với `loss_tokens` gốc, không cần viết lại phép align nào.
- **Mục tiêu:** đây là **điểm chèn duy nhất** vào kiến trúc — mọi thứ khác của UNIC giữ nguyên, đúng tinh thần T1 "recipe trên lõi frozen QEM".

## 4. `conditional_detr_q4.py` — wrapper model + build + FIX-1

### Block 4.1 — forward unpack 6-tuple

```python
(hs, reference, memory_fused, memory_raw, aes_map, unc_map) = self.transformer(...)
out = {'pred_logits': ..., 'pred_boxes': ...,
       'memory': memory_raw,        # ngữ nghĩa upstream giữ nguyên
       'memory_fused': memory_fused, 'aes_map': aes_map, 'unc_map': unc_map}
```

- **Lý do:** phần head (bbox_embed + class_embed + aux) copy nguyên văn upstream; chỉ khác cách unpack và 3 key output mới. `outputs['memory']` vẫn là map z → code nào của upstream đọc key này đều nhận đúng thứ nó mong đợi.

### Block 4.2 — FIX-1: init DETR-R50 kiểm chứng được

```python
loadable = {k: v for k, v in state.items()
            if k in model_state and model_state[k].shape == v.shape}
model.load_state_dict(loadable, strict=False)
print(f"[detr-r50 init] matched {len(loadable)}/{len(model_state)} tensors ...")
if len(loadable) < 50:
    raise RuntimeError("...refusing to train from a silently-random init.")
```

- **Lý do:** lỗi baseline nghiêm trọng nhất đã báo cáo: `--resume './output/train_init/detr-r50_1.pth'` không tồn tại + `strict=False` → model train từ init ngẫu nhiên mà KHÔNG có bất kỳ cảnh báo nào (một phần lý do 30.37% vs 59% paper).
- **Công dụng:** tải checkpoint chính thức `detr-r50-e632da11.pth` (đã verify HTTP 200, ~166MB), chỉ nạp tensor trùng tên + trùng shape (backbone + encoder/decoder khớp; head 1-class và QEM thì không — đúng kỳ vọng), in số lượng khớp, và **fail to** nếu gần như không khớp.
- **Mục tiêu:** không bao giờ lặp lại "silent failure" — mọi init đều để lại bằng chứng trong log.

### Block 4.3 — build_q4: weight_dict và chỗ đặt loss_rank

```python
if args.aux_loss:
    ... # aux expansion như upstream
# rank loss: FINAL layer only -> added AFTER aux expansion on purpose.
if enable_rank:
    weight_dict['loss_rank'] = args.rank_coef
```

- **Lý do:** upstream nhân bản weight_dict cho 5 lớp decoder phụ (deep supervision). Plan chỉ định nghĩa L_rank trên dự đoán CUỐI; thêm key sau vòng nhân bản ⇒ các bản `loss_rank_0..4` không tồn tại trong weight_dict ⇒ không vào tổng loss. Trong criterion còn một guard `'memory' not in outputs → 0` để khỏi tốn compute ở aux (xem 5.3).

## 5. `losses_q4.py` — L_ext^AU và L_rank

### Block 5.1 — hình học biên: copy nguyên văn từ `loss_tokens` gốc

```python
x_start, y_start, x_end, y_end = targets_all[i]['outpainting'][:]
dis_new_left = round(0.2 * width); ...
left_min = min(dis_new_left, x_start); ...
token_gt_item_part  = token_gt_item[:, :, start_y_ori:end_y_ori, start_x_ori:end_x_ori]
token_pre_item_part = token_pre_item[:, :, start_y_pre:end_y_pre, start_x_pre:end_x_pre]
mask[:, :, top_min:h_real-bottom_min, left_min:w_real-right_min] = False
```

- **Lý do:** vùng "ngoài biên" thật sự = giao giữa vành 0.2 dự đoán và phần ảnh full có thật (min với khoảng cách tới mép). Toàn bộ số học này lấy **nguyên văn** từ `conditional_detr.py:266-297,363-376` — tự viết lại là tự mời lệch off-by-one.
- **Mục tiêu:** đảm bảo mọi so sánh (z, a, s) cùng một tập vị trí N với L_extra gốc.

### Block 5.2 — residual kép + bọc bất định (công thức trung tâm)

```python
r = F.smooth_l1_loss(pre_flat, gt_flat.detach(), reduction='none').mean(dim=1)  # [N]
...
r_aes = F.smooth_l1_loss(a_pred_flat, a_gt_flat.detach(), reduction='none').mean(dim=1)
r = r + self.lambda_a * r_aes
...
s = torch.clamp(s, -self.s_clamp, self.s_clamp) * self.unc_weight
loss_au = loss_au + (torch.exp(-s) * r + s).mean()
```

- **Công thức:** $r_i = \mathrm{smooth}\text{-}\ell_1(z_i, \mathrm{sg}(z^{out}_i)) + \lambda_a\,\mathrm{smooth}\text{-}\ell_1(a_i, \mathrm{sg}(a^{out}_i))$; $\mathcal{L}_{ext}^{AU} = \frac{1}{N}\sum_i [e^{-s_i} r_i + s_i]$ — **[cited: Kendall & Gal 2017]** cho dạng NLL; áp vào feature extrapolation là **[design — cần thực nghiệm]**.
- **`.detach()` = sg(·):** GT (EMA + teacher) không nhận gradient — đúng ký hiệu stop-gradient của plan.
- **`reduction='none').mean(dim=1)`:** giữ residual **per-vị-trí** (upstream mean toàn cục) — bắt buộc, vì trọng số $e^{-s_i}$ là per-vị-trí. Mean theo kênh rồi mean theo vị trí + cộng dồn theo ảnh trong batch ⇒ **trùng reduction với upstream** khi λ_a=0, s=0 (kiểm chứng bằng test T2, sai số < 1e-6).
- **`clamp(±5) * unc_weight`:** hai lá chắn trong bảng rủi ro plan — chặn s nổ, và ramp-up tuyến tính (epoch/`unc_ramp_epochs`) để những epoch đầu loss gần như thuần residual, head bất định chỉ tham gia dần.
- **Guard `'aes_teacher' in targets_all[i]`:** thiếu teacher map (pilot subset, hoặc R0/R2) → tự bỏ residual thẩm mỹ thay vì crash — nhưng dataloader mặc định strict (xem 7.2).

### Block 5.3 — L_rank trên MOS per-crop của GAICD

```python
if 'memory' not in outputs:                      # aux layer -> skip
    return {'loss_rank': zeros}
giou = generalized_box_iou(box_cxcywh_to_xyxy(pred_boxes[i]),
                           box_cxcywh_to_xyxy(t['boxes']))     # [nq, n_crops]
best_q = giou.argmax(dim=0)                       # crop j -> query tốt nhất
p = pred_logits[i, best_q, 0].sigmoid()
pair_mask = (mos.unsqueeze(1) - mos.unsqueeze(0)) > self.rank_delta
hinge = torch.clamp(self.rank_tau - (p[jj] - p[kk]), min=0)
```

- **Công thức:** $\mathcal{L}_{rank} = \sum_{(j,k): m_j > m_k + \delta} \max(0, \tau - (p_j - p_k))$, δ=0.5, τ=0.1 — **[cited: GAIC, Zeng et al. TPAMI 2020]** (tiền lệ ranking trên MOS).
- **Phép gán crop→query là [design]:** mỗi crop GT j lấy query có GIoU lớn nhất làm "đại diện" p_j — cùng logic mà `label_smooth/get_score` upstream dùng để phát tán MOS lên anchor (mỗi anchor nhận score của GT gần nhất theo GIoU). Cap `rank_max_pairs=512` cặp/ảnh chặn chi phí O(n²).
- **Vì sao dùng được ngay:** kiểm tra ở bước đọc code — annotation GAICD đã mang `obj["score"]` per-crop (coco.py:184) và `target['scores']` có sẵn trong dataloader; KHÔNG cần thêm dữ liệu.

## 6. `precompute_teacher.py` — teacher thẩm mỹ offline

### Block 6.1 — head LAION dựng đúng cấu trúc + load strict

```python
nn.Sequential(nn.Linear(768,1024), nn.Dropout(0.2), nn.Linear(1024,128),
              nn.Dropout(0.2), nn.Linear(128,64), nn.Dropout(0.1),
              nn.Linear(64,16), nn.Linear(16,1))
head.load_state_dict(state, strict=True)
```

- **Lý do:** đúng layer stack của repo `improved-aesthetic-predictor` (đã verify URL sống, ~3.7MB). `strict=True` để nếu giả định cấu trúc sai thì **fail ngay lúc load**, không âm thầm sinh target rác — tuân thủ "tuyệt đối không bịa".

### Block 6.2 — đặc trưng per-patch + lớp trung gian 64-dim

```python
tokens = vision_out.last_hidden_state[:, 1:, :]      # bỏ CLS -> [B,256,1024]
tokens = clip_model.vision_model.post_layernorm(tokens)
tokens = clip_model.visual_projection(tokens)         # -> [B,256,768]
tokens = tokens / tokens.norm(dim=-1, keepdim=True)   # L2 như LAION yêu cầu
feat64 = head[:5](tokens)                             # layers 0..4 -> 64-dim
```

- **Lý do:** plan checklist 1 ghi rõ paper 008 dùng **lớp trung gian** của teacher (VEN layer 23, 14×14×512 → nén 32-dim) và "teacher thay thế phải TỰ chọn lớp tương đương". Lựa chọn của ta: chạy MLP LAION đến activation 64-dim (lớp sâu nhất còn là feature), per-patch ("dense CLIP") — **[design — cần thực nghiệm]**, vì head LAION vốn train trên embedding pooled; điểm off-distribution này phải ghi trong paper.
- **Grid:** CLIP ViT-L/14 @224 → 16×16 patch (256 token).

### Block 6.3 — PCA đông cứng 64→32 + xuất `.npy`

```python
mean, comps = fit_pca(np.concatenate(buf), args.aes_dim)   # SVD trên ~200 ảnh
np.savez(pca_file, mean=mean, components=comps)            # aes_pca.npz — frozen
...
np.save(out_dir / f"{im['id']}.npy", m.cpu().numpy().astype(np.float32))
```

- **Lý do:** cần nén 64→32 đúng như 008 nén →32; PCA fit MỘT LẦN rồi đông cứng vào file ⇒ **deterministic qua mọi account/run** (yêu cầu "không gây sai lệch cấu trúc dữ liệu" khi đổi account: teacher map sinh lại ở account mới vẫn y hệt nhờ `aes_pca.npz` đi kèm trên Volume).
- **Alignment (plan checklist 3):** map lưu ở lưới 16×16; lúc train `SetCriterionQ4` nội suy bilinear lên đúng lưới EMA (H,W) của từng ảnh rồi cắt biên bằng hình học Block 5.1 — quyết định alignment nằm ở MỘT chỗ trong criterion, không rải rác.
- **Idempotent:** ảnh đã có `.npy` thì bỏ qua → chạy lại/chạy tiếp không tốn lại tiền.

## 7. `train_q4.py` — entry point A-to-Z

### Block 7.1 — FIX-2: gradient accumulation

```python
(losses / grad_accum).backward()
step_in_accum += 1
if step_in_accum == grad_accum:
    clip_grad_norm_(...); optimizer.step(); optimizer.zero_grad()
    ema.update()          # 1 lần / batch hiệu dụng = nhịp upstream
```

- **Lý do:** báo cáo lỗi trước: batch 2 (1 GPU) ≠ batch 8 paper → gradient nhiễu, Acc tụt. Chia loss cho `grad_accum` rồi step mỗi 4 micro-batch ⇒ gradient kỳ vọng ≡ batch 8.
- **`ema.update()` sau optimizer.step:** upstream gọi mỗi batch (batch=8); ta gọi mỗi batch hiệu dụng (2×4) ⇒ cùng nhịp EMA trên trục "số mẫu đã thấy". Cuối epoch flush cửa sổ tích lũy dở.

### Block 7.2 — Q4-2: TeacherDataset wrapper (không đụng dataset gốc)

```python
img, img_teacher, target = self.base[idx]
f = self.teacher_dir / f"{int(target['image_id'][0])}.npy"
if f.exists():  target['aes_teacher'] = torch.from_numpy(np.load(str(f))).float()
elif not self.optional:  raise FileNotFoundError(...)
```

- **Lý do:** cần đưa teacher map vào batch mà không sửa `datasets/coco.py`. Wrapper bọc ngoài, thêm đúng 1 key tensor (engine sẽ `.to(device)` như mọi key khác). Mặc định **strict** (thiếu file = báo lỗi chỉ đích danh file) — chỉ nới bằng `--aes_teacher_optional` cho pilot subset.

### Block 7.3 — Q4-3: LR head thấp + ramp bất định

```python
{"params": [... if "aufe" in n ...], "lr": args.lr * args.aufe_lr_scale}  # 0.1x
criterion.unc_weight = min(1.0, epoch / float(unc_ramp_epochs))
```

- **Lý do:** đúng 2 lá chắn còn lại trong bảng rủi ro plan ("LR head thấp 10× + λ_unc ramp-up"). Param group thứ 3 tách theo tên `aufe`; ramp set mỗi epoch, tự về 1.0 sau `unc_ramp_epochs`.

### Block 7.4 — FIX-4: checkpoint đầy đủ + atomic + sidecar

```python
ckpt = {'model':..., 'ema':..., 'optimizer':..., 'lr_scheduler':...,
        'epoch': epoch, 'args': vars(args), 'rng': rng_state_dict()}
tmp = output_dir / 'checkpoint.tmp'; utils.save_on_master(ckpt, tmp)
tmp.replace(output_dir / 'checkpoint.pth')          # atomic rename
digest = hashlib.sha256((output_dir/'checkpoint.pth').read_bytes()).hexdigest()
(output_dir / 'checkpoint.sha256').write_text(digest + '\n')
```

- **Lý do (3 tầng bảo vệ cho yêu cầu "bảo lưu train"):**
  1. **Key layout = upstream + phần cộng thêm** (`rng`, `args` dạng dict) → checkpoint cũ của upstream vẫn resume được vào code mới, và ngược lại code cũ đọc được checkpoint mới (nó bỏ qua key lạ).
  2. **Atomic rename:** hết credit ĐÚNG LÚC đang ghi → `checkpoint.pth` cũ còn nguyên, chỉ mất file `.tmp`.
  3. **SHA-256 sidecar:** sau chu trình "tải về → đổi account → upload lại", so hash là biết file có hỏng không trước khi tin nó.
- **RNG states:** resume không có RNG thì thứ tự shuffle + augmentation lệch khỏi run liền mạch → kết quả không tái lập. `load_rng_state` khôi phục cả 4 stream, riêng CUDA cho phép khác số GPU (cảnh báo thay vì crash).

### Block 7.5 — resume vs init (thứ tự quyết định)

```python
if args.resume:      # nạp model+ema+optimizer+scheduler+epoch+rng
elif not args.no_detr_init and not args.eval:
    load_detr_r50_pretrain(...)
    ema = EMA(model_without_ddp, ...)   # re-sync EMA theo trọng số vừa nạp
```

- **Lý do:** run mới → DETR-R50 init rồi **tạo lại EMA** (nếu không, EMA giữ bản sao của init ngẫu nhiên cũ — chính là loại lỗi âm thầm mà FIX-1 diệt). Có resume → tôn trọng checkpoint tuyệt đối, không init đè.
- Eval dùng lại `engine.evaluate` **nguyên bản** của upstream (Acc1/5, Acc1/10 tại IoU 0.90/0.85) — không viết lại metric để khỏi tự chấm bài bằng thước riêng.

## 8. `modal_apps/034-q4/modal_app.py` — chạy cloud + bảo lưu + đổi account

### Block 8.1 — image từ code LOCAL

```python
.add_local_dir(str(LOCAL_ROOT / "UNIC"), "/repo/UNIC")
.add_local_dir(str(LOCAL_ROOT / "UNIC_Q4"), "/repo/UNIC_Q4")
.env({"UNIC_ROOT": "/repo/UNIC", "PYTHONPATH": "/repo"})
```

- **Lý do:** app reproduce cũ git-clone upstream nên mọi chỉnh sửa local bị bỏ qua (lỗi đã báo cáo). App mới đóng gói đúng cây code trên máy — cái được test là cái được chạy.

### Block 8.2 — train theo từng epoch + commit Volume

```python
for epoch_end in range(start + 1, epochs + 1):
    cmd = [... "--epochs", str(epoch_end)]           # chạy đúng 1 epoch
    if ckpt.exists(): cmd += ["--resume", str(ckpt)]
    _run(cmd)
    vol.commit()                                     # epoch vừa xong = bền vững
```

- **Lý do:** đây là trái tim của cơ chế "hết tiền mà chưa xong thì sao". Mỗi epoch là một subprocess: xong → `vol.commit()` → trạng thái trên Volume LUÔN dừng ở một epoch trọn vẹn. Credit đứt giữa epoch N ⇒ mất tối đa epoch N, epoch N−1 còn nguyên. Chi phí trả thêm: ~1–2 phút dựng lại model mỗi epoch — chấp nhận được so với rủi ro mất cả run.
- Resume tự động: subprocess nào cũng nhận `--resume checkpoint.pth` nếu file tồn tại → chạy lại `modal run ...::train` là tự nối tiếp, không cần cờ gì thêm.

### Block 8.3 — quy trình đổi account (ghi thẳng trong docstring app)

```text
modal volume get unic-q4 /checkpoints/R4 ./backup_R4     # acc cũ: tải về
# so SHA-256 của checkpoint.pth với checkpoint.sha256    # kiểm toàn vẹn
modal token new                                          # acc mới
modal volume create unic-q4
modal volume put unic-q4 ./GAIC2 /GAIC2
modal volume put unic-q4 ./backup_R4 /checkpoints/R4
modal run ...::train --run-name R4                       # tự resume đúng epoch
```

- **Vì sao không lệch cấu trúc dữ liệu:** (1) checkpoint là MỘT file `.pth` tự chứa (model+EMA+optimizer+scheduler+epoch+RNG) — không có state nằm ngoài nó; (2) sidecar SHA-256 phát hiện hỏng khi truyền; (3) teacher maps + `aes_pca.npz` nằm cùng Volume và deterministic (sinh lại vẫn y hệt); (4) dataset là bản copy nguyên gốc.

### Block 8.4 — presets ablation + entrypoint phụ trợ

```python
PRESETS = {"R0": [...enable 0/0, rank 0], ..., "R4": [...1/1, rank 0.1]}
```

- `download_pretrained` (một lần, CPU) · `precompute` (teacher maps, GPU, idempotent) · `train` · `evaluate` · `smoke` (~15 phút GPU, kiểm model dựng được + loss hữu hạn + checkpoint ghi được trên dữ liệu thật).
- **Lưu ý chi phí:** KHÔNG lệnh nào trong repo tự chạy — mọi `modal run` đều do user gõ, đúng cam kết "không chạy Modal mất tiền khi chưa xác nhận".

## 9. `tests/test_sanity.py` — những gì chứng minh được với 0 đồng

| Test | Chứng minh | Vì sao quan trọng |
|---|---|---|
| T1 | identity init: s=0 exact, u=σ(4)·z, mode off = passthrough exact | mọi run xuất phát từ baseline |
| T2 | λ_a=0, s=0 ⇒ L_ext^AU == L_extra (so trực tiếp với **criterion upstream**, atol 1e-6) | sanity check [derived] của plan thành test tự động |
| T3 | full model CPU forward (cả 2 nhánh) + criterion + backward, gradient về tới AUFE heads | pipeline nối đúng đầu-cuối |
| T4 | checkpoint round-trip: params + EMA + optimizer + RNG stream khôi phục đúng từng bit | chính là đường resume của quy trình đổi account |
| T5 | L_rank: thứ tự sai → phạt dương; đúng + đủ margin → 0 | loss mới hành xử đúng định nghĩa |

**Không kiểm được ở local (khai thật):** hội tụ thực tế, Acc1/5 ~59% baseline-fixed, hiệu ứng của AUFE lên metric — tất cả cần GPU + dataset thật trên Modal (mục 8), và cần user bấm nút.

## Thuật ngữ (Glossary)

| English | Tiếng Việt | Giải thích ngắn |
|---|---|---|
| identity initialization | khởi tạo đồng nhất | Init sao cho module mới là phép biến đổi ~đồng nhất tại bước 0 |
| gradient accumulation | tích lũy gradient | Gộp gradient nhiều micro-batch trước khi step — mô phỏng batch lớn |
| atomic write | ghi nguyên tử | Ghi file tạm rồi rename — không bao giờ tồn tại file dở dang |
| sidecar hash | hash đi kèm | File `.sha256` cạnh checkpoint để kiểm toàn vẹn sau truyền tải |
| dense CLIP trick | mẹo CLIP dày đặc | Áp head vốn train trên embedding pooled lên từng patch token |
| frozen PCA | PCA đông cứng | Phép chiếu fit một lần, lưu file, tái dùng — deterministic mọi run |
