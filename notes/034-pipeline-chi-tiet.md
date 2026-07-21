---
paper_id: "034"
title: "Pipeline chi tiết: UNIC baseline → Q4 UA-FEM → Q1 AUFE-Field — từng bước chạy code"
worker: "gobal-orchestrator"
date: "2026-07-08"
sources:
  - UNIC/models/QEM.py (code, đã đọc)
  - UNIC/models/conditional_detr.py (code, đã đọc)
  - UNIC/engine.py (code, đã đọc)
  - UNIC/main.py (code, đã đọc)
  - UNIC/models/QueryQTR/QEM.py (ghi chú: có 2 file QEM!)
  - notes/034-combined-design.md (AUFE design + formulas)
  - notes/034-independent-proposal.md (UA-FEM proposal)
---

# Pipeline: UNIC Base → Q4 → Q1 — Code location + override points

> Mỗi phần ghi rõ: FILE nào, DÒNG nào, THAY ĐỔI gì, và PHASE nào (Q4 hay Q1).
> Đây là blueprint đọc được để code — không lý thuyết suy diễn.

---

## PHẦN 0: BASELINE UNIC (reference — KHÔNG đổi Q4, KHÔNG đổi Q1 training)

### 0.1 Data flow tổng quan

```
                    ┌─ TRAIN ONLY ─┐
I_init [B,3,128,128]                 I_full [B,3,192,192]  (EMA teacher)
        │                                     │
        ▼                                     ▼
  CNN Backbone                           CNN Backbone (frozen EMA)
  (ResNet-50)                            (ResNet-50)
        │                                     │
        ▼                                     ▼
  h_init [B,2048,H_f,W_f]              Z_out [B,256,H_f,W_f]  (GT cho L_extra)
        │
        ▼
  input_proj: Conv2d(2048→256)  +  Positional Encoding
        │
        ▼
  Transformer Encoder ×6  ──►  Z_vis + Z_pad từ QEM
        │                           ↓
        │              QEM: noise_mlp + 8×ResBlock(DeformConv)
        │                           ↓
        │                    Z_pad [B,144,768]  (80 outer tokens)
        │
        ▼
  [Z_vis; Z_pad]  concat →  memory
        │
        ▼
  Transformer Decoder ×6  +  anchor queries (90 queries cho GAICD)
        │
        ▼
  H_box: MLP(256→256→4)    →  c_pred [B,90,4]  (cx,cy,w,h)
  H_conf: Linear(256→1)    →  p_pred [B,90,1]  (confidence)
```

### 0.2 File index — Baseline code đã verify

| File | Line quan trọng | Vai trò |
|---|---|---|
| `UNIC/models/QEM.py` | `class QueryExpansionModule` line 52–98 | FEM — ngoại suy 80 outer tokens |
| `UNIC/models/QEM.py` | `forward()` line 77–98 | Input: `[B,64,768]` → Output: `[B,144,768]` |
| `UNIC/models/QEM.py` | `get_index()` line 70–75 | Trả `inner_idx` (64) + `outer_idx` (80) |
| `UNIC/models/QEM.py` | `ResidualBlock` line 32–49 | Conv3×3 → DeformConv3×3 → residual |
| `UNIC/models/conditional_detr.py` | `ConditionalDETR.forward()` line 63–129 | Model forward, gọi QEM + transformer |
| `UNIC/models/conditional_detr.py` | `SetCriterion` line 168+ | Tất cả loss functions |
| `UNIC/models/conditional_detr.py` | `loss_tokens()` line 250–397 | L_extra baseline (crop spatial mask) |
| `UNIC/models/conditional_detr.py` | `loss_labels()` line 191–247 | L_comp: Focal + soft-label + SD |
| `UNIC/models/conditional_detr.py` | `loss_boxes()` line ~400 | L1 + GIoU |
| `UNIC/engine.py` | `train_one_epoch()` line 39–99 | Train loop: forward → loss → backward → EMA |
| `UNIC/main.py` | `get_args_parser()` line 49 | Hyperparams: lr, batch, epochs, hidden_dim=256, d_model trong code = 768 |
| `UNIC/models/__init__.py` | `build_model()` line 12–14 | Factory: gọi `conditional_detr.build(args)` |
| `init_view/val.py` | eval loop | Inference + multi-step adjustment |

### 0.3 QEM code thật (critical — đã đọc QEM.py)

```python
class QueryExpansionModule(nn.Module):
    def __init__(self, hidden_num=768, n_block=8,
                 input_size=128, outout_size=192, patch_size=16):
        """
        Note: code dùng hidden_num=768, KHÔNG phải 256!
        D_model = 768 trong QEM (riêng với hidden_dim=256 của CNN→transformer)
        """
        self.hidden_num = hidden_num                    # 768
        self.input_query_width = input_size // patch_size   # 128/16 = 8
        self.output_query_width = outout_size // patch_size # 192/16 = 12

        self.noise_mlp = nn.Sequential(
            nn.Linear(hidden_num//8, hidden_num//4),      # 96 → 384
            nn.LayerNorm(hidden_num//4), nn.ReLU(),
            nn.Linear(hidden_num//4, hidden_num//2),      # 384 → 192
            nn.LayerNorm(hidden_num//2), nn.ReLU(),
            nn.Linear(hidden_num//2, hidden_num),         # 192 → 768
        )
        self.res_blocks = nn.ModuleList([ResidualBlock(hidden_num) for _ in range(n_block)])
        # Mỗi ResidualBlock: Conv2d(768,768,3) + DeformConv2d(768,768,3) + InstanceNorm + LeakyReLU + residual

        self.norm = nn.LayerNorm(hidden_num)
        self.embed = nn.Linear(hidden_num, hidden_num)   # 768 → 768

    def get_index(self):
        mask = torch.ones([12, 12]).long()        # output grid: 12×12 = 144
        pad = (12 - 8) // 2                         # = 2
        mask[2:-2, 2:-2] = 0                       # center 8×8 = 64 known
        inner = mask.view(-1) == 0                 # 64 True
        outer = mask.view(-1) == 1                 # 80 True
        return inner, outer

    def forward(self, src_query):      # [B, 64, 768]
        b, n, c = src_query.size()
        ori = src_query

        noise = torch.randn(b, 144, c//8).to(src_query.device)  # [B, 144, 96]
        q = self.noise_mlp(noise)                     # [B, 144, 768]

        q[:, :64] = src_query                          # inject known tokens

        # Spatial refinement
        x = q.permute(0, 2, 1).reshape(b, 768, 12, 12)  # [B, 768, 12, 12]
        for layer in self.res_blocks:
            x = layer(x)

        x = x.flatten(2).transpose(1, 2)            # [B, 144, 768]
        x = self.norm(x)
        x[:, :64] = ori                              # restore known (bắt buộc!)

        return self.embed(x)                         # [B, 144, 768] = Z_pad
```

### 0.4 Training loop — Baseline (engine.py)

```python
def train_one_epoch(model, ema, criterion, data_loader, optimizer,
                    device, epoch, max_norm=0, label_class='soft', outpainting=False):
    model.train(); ema.eval(); criterion.train()
    for samples, samples_all, targets in data_loader:        # line 56
        samples = samples.to(device)           # I_init [B,3,128,128]
        samples_all = samples_all.to(device)   # I_full [B,3,192,192]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        outputs = model(samples, True, label_class)          # student, part=True
        with torch.no_grad():
            outputs_all = ema(samples_all, False, label_class)  # teacher EMA, part=False

        loss_dict = criterion(outputs, targets, outputs_all, label_class)
        losses = sum(loss_dict[k] * weight_dict[k] for k in loss_dict if k in weight_dict)
        losses.backward()
        if max_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        optimizer.step(); optimizer.zero_grad()
        ema.to(device); ema.update()                         # line 98-99
```

### 0.5 ConditionalDETR forward — Baseline code đã verify

```python
# conditional_detr.py line 63–129

def forward(self, samples, part, label_class):
    features, pos = self.backbone(samples)
    src, mask = features[-1].decompose()

    # Gọi transformer (encoder + decoder)
    hs, reference, memory = self.transformer(
        self.input_proj(src), mask, self.query_embed.weight, pos[-1], part, label_class
    )

    if part == False:
        # Training path: chỉ trả memory (intermediate features cho loss)
        for x in range(len(memory)): memory[x] = memory[x].detach()
        return {'memory': memory} if label_class == 'soft' else ...

    # Eval path: trả predictions
    reference_before_sigmoid = inverse_sigmoid(reference)
    for lvl in range(hs.shape[0]):
        tmp = self.bbox_embed(hs[lvl])
        tmp[..., :2] = tmp[..., :2] + reference_before_sigmoid
        outputs_coord = tmp.sigmoid()   # cx, cy, w, h normalized

    outputs_class = self.class_embed(hs)
    return {'pred_logits': outputs_class[-1], 'pred_boxes': outputs_coord[-1], 'memory': memory}
```

**Lưu ý quan trọng về `d_model`:**
- `hidden_dim = 256` (args từ main.py) — đây là input_proj output + encoder input dim
- `hidden_num = 768` (hardcoded trong QEM) — đây là internal dim của QEM
- Transformer `d_model` = 256 (ít hơn QEM internal 768 vì QEM là module độc lập bên ngoài transformer flow)

---

## PHẦN 1: Q4 — UA-FEM (Uncertainty-Aware Feature Extrapolation)

### Mục tiêu Q4
Kiên quyết tín hiến độ bất định (uncertainty) cho phần ngoại suy, dùng ở 2 nơi: (1) heteroscedastic loss weight, (2) reliability gate vào decoder. **Giữ nguyên kiến trúc QEM**, chỉ thêm head nhỏ.

### Q4 Files affected

```
MODIFY (4 files):
  1. UNIC/models/QEM.py              → + H_unc head, thay đổi return
  2. UNIC/models/conditional_detr.py → + reliability_gate(), replace loss_tokens, SetCriterion update
  3. UNIC/engine.py                  → + log L_ua
  4. UNIC/main.py                    → + argparse flags

NO CHANGE (Q4):
  UNIC/models/backbone.py, transformer.py, matcher.py
  datasets/, init_view/val.py
```

### Q4 Override point #1: QEM + H_unc head

**File: `UNIC/models/QEM.py`**

Sửa `__init__` (dưới line 67):
```python
# THÊM:
self.use_uncertainty = use_uncertainty
if use_uncertainty:
    self.H_unc = nn.Linear(hidden_num, 1)    # 768 → 1, dự đoán log-variance s_i
```

Sửa `forward()` (dòng ~96, trước `return`):
```python
# THAY:
# return self.embed(x)

# BẰNG:
z_pad = self.embed(x)                # [B, 144, 768]
s_log = None
if self.use_uncertainty and hasattr(self, 'H_unc'):
    s_log = self.H_unc(x)            # [B, 144, 1]
return z_pad, s_log                  # RETURN THAY ĐỔI: từ Tensor → (Tensor, Tensor|None)
```

### Q4 Override point #2: Reliability gate

**File: `UNIC/models/conditional_detr.py`**

Thêm vào `ConditionalDETR.__init__`:
```python
self.use_uncertainty = use_uncertainty
if use_uncertainty:
    self.rel_alpha = nn.Parameter(torch.tensor(1.0))   # learnable scaling
    self.rel_beta  = nn.Parameter(torch.tensor(0.0))   # learnable shift

def reliability_gate(self, z_pad, s_log):
    """Token càng bất định → gate càng nhỏ → decoder ít tin."""
    gate = torch.sigmoid(self.rel_alpha * (-s_log) + self.rel_beta)
    return z_pad * gate   # [B, N, D]
```

**Nơi gọi reliability gate** — trong `forward()` sau khi QEM trả về:
```python
# conditional_detr.py forward(), TRƯỚC khi memory được gửi vào decoder:
# Phải trace transformer.py để tìm chỗ QEM được gọi, rồi chèn ở đó.
# Gợi ý: trong transformer Encoder hoặc trong hàm tạo memory
z_pad, s_log = self.qem(z_vis)             # QEM forward
if self.use_uncertainty and s_log is not None:
    z_pad = self.reliability_gate(z_pad, s_log)  # Apply gate
outputs['uncertainty_log'] = s_log          # Lưu cho SetCriterion dùng
```

### Q4 Override point #3: UA-aware loss (replace loss_tokens)

**File: `UNIC/models/conditional_detr.py`** — replace hàm `loss_tokens()` (line 250–397)

Công thức:
$$ \mathcal{L}_{ua} = \frac{1}{N_{pad}} \sum_{i \in \text{pad}} \left[ e^{-s_i} \cdot \text{smooth-}L_1(z_i, \text{sg}(z_i^{gt})) + s_i \right] $$

Logic:
1. Crop vùng ngoài biên (giống logic baseline, dùng `targets['outpainting']` coords)
2. `residual = smooth_L1(z_pred_pad, z_gt_EMA_pad)` per-pixel
3. `s_flat = interpolate s_log từ [B,144,1] → [B,H_feat,W_feat]`
4. `L_ua = (exp(-s_flat) * residual + s_flat).mean()`

### Q4 Override point #4: SetCriterion update

**File: `UNIC/models/conditional_detr.py`**

Trong `SetCriterion.__init__()`, thêm:
```python
'loss_tokens_ua': 0.5    # vào weight_dict
'loss_tokens_ua'      # vào losses list
```

Trong `get_loss()`, dispatch đến `loss_tokens_ua()` thay vì `loss_tokens()`.

### Q4 Override point #5 + #6: Engine + Main

**engine.py** line 78+:
```python
if 'loss_tokens_ua' in loss_dict_reduced_scaled:
    metric_logger.update(loss_ua=loss_dict_reduced_scaled['loss_tokens_ua'])
```

**main.py** argparse:
```python
parser.add_argument('--use_uncertainty', action='store_true', default=False)
```

### Q4 Training flow (đầy đủ)

```
Batch:
  samples      [B,3,128,128] → I_init
  samples_all  [B,3,192,192] → I_full
  targets      {boxes, scores, outpainting, image_id, ...}

Forward (part=False):
  outputs      = model(I_init, part=False, label_class='soft'/'SD')
    → backbone → input_proj → encoder → QEM → [Z_vis; gate(Z_pad, s_log)] → Q1: decoder gets gated Z_pad
  outputs_all  = ema(I_full, part=False, label_class)
    → sinh Z_out_gt (cho L_ua GT) + A_out_gt (cho L_aes GT, Q1 only)

Loss (Q4):
  L_comp  = L1_bbox(1.0) + GIoU(0.4) + Focal_conf(0.06)
  L_ua    = exp(-s)·smoothL1(z_pred, z_gt_EMA) + s         [Q4 NEW]
  L_total = 1.0·L_comp + 0.5·L_ua   (+ 0.1·L_rank nếu bật)

Loss (Q4 = subset of Q1 total):
  SAME L_comp + L_ua, KHÔNG có L_aes, L_depth

EMA: mỗi step → ema.update() → teacher chậm cập nhật
Label schedule: epoch 0-19 soft → epoch 20+ SD
```

### Q4 Inference flow (GIỐNG BASELINE)

```
I_init → backbone → QEM (+ H_unc trả s_log)
  → [Z_vis; gate(Z_pad, s_log)] → decoder
  → c_pred, p_pred → argmax(p_pred) → final crop
Multi-step: confidence-max loop (GIỐNG BASELINE, không đổi Q4)
```

### Q4 Summary table (override tổng)

| Override # | File | Line | Thay đổi | Q phase |
|---|---|---|---|---|
| O-1 | `QEM.py` | `__init__` | + `self.H_unc = nn.Linear(768,1)` | Q4 |
| O-2 | `QEM.py` | `forward()` line 96 | return `(z_pad, s_log)` thay vì `z_pad` | Q4 |
| O-3 | `conditional_detr.py` | `__init__` | + `rel_alpha`, `rel_beta` (nn.Parameter) | Q4 |
| O-4 | `conditional_detr.py` | `forward()` sau QEM | `z_pad = reliability_gate(z_pad, s_log)` | Q4 |
| O-5 | `conditional_detr.py` | `loss_tokens()` line 250 | **REPLACE** toàn bộ hàm → `loss_tokens_ua()` | Q4 |
| O-6 | `conditional_detr.py` | `SetCriterion.__init__` | + `'loss_tokens_ua'` vào weight_dict + losses | Q4 |
| O-7 | `engine.py` | `train_one_epoch` line 74 | log `loss_ua` vào MetricLogger | Q4 |
| O-8 | `main.py` | `get_args_parser` | + `--use_uncertainty` flag | Q4 |

---

## PHẦN 2: Q1 — AUFE-Field (Aesthetic-Uncertainty Feature Field)

### Mục tiêu Q1
Thay QEM hoàn toàn = REPLACE module. Mỗi token ngoài biên trả **3 đại lượng**: `(z_i, a_i, s_i)`. Thêm aesthetic distillation + depth prior + active inference policy.

**QUAN TRỌNG:** Q4 code là **predicate** của Q1. Làm Q4 xong → kế thừa H_unc + reliability gate lên Q1. Không cần viết lại.

### Q1 Override #9: AUFE-Field Module (NEW FILE, thay QEM)

**NEW file: `UNIC/models/aufe_field.py`** — replaces `UNIC/models/QEM.py`

```python
import torch, torch.nn.functional as F

class AUFEVisualEncoder(nn.Module):
    """
    Copy architecture từ QEM (DeformConv + ResBlock), nhưng output z thay vì Z_pad.
    Output: z_pad [B, N_out, 768]
    """
    def __init__(self, hidden_dim=768, n_blocks=8, n_in=64, n_out=144):
        super().__init__()
        self.noise_mlp = nn.Sequential(
            nn.Linear(hidden_dim//8, hidden_dim//4), nn.LayerNorm(hidden_dim//4), nn.ReLU(),
            nn.Linear(hidden_dim//4, hidden_dim//2), nn.LayerNorm(hidden_dim//2), nn.ReLU(),
            nn.Linear(hidden_dim//2, hidden_dim),
        )
        self.res_blocks = nn.ModuleList([ResidualBlock(hidden_dim) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(hidden_dim)
        self.embed = nn.Linear(hidden_dim, hidden_dim)

        # Outer mask: chỉ 80 tokens = vùng ngoài biên (có a_i, s_i)
        om = torch.zeros(n_out, dtype=torch.bool)
        om[:n_in] = True    # first n_in = inner (grid-order)
        self.register_buffer('outer_mask', om)   # [144], False[:64]=inner, True[64:]=outer

    def forward(self, src_query):   # [B, 64, 768]
        B, N_in, D = src_query.shape
        noise = torch.randn(B, self.n_out, D//8, device=src_query.device)
        q = self.noise_mlp(noise)
        q[:, :N_in] = src_query
        gw = int(self.n_out ** 0.5)    # 12
        x = q.permute(0,2,1).reshape(B, D, gw, gw).contiguous()
        for blk in self.res_blocks: x = blk(x)
        x = x.flatten(2).transpose(1,2); x = self.norm(x)
        x[:, :N_in] = src_query
        return self.embed(x)           # [B, 144, 768]

class AestheticHead(nn.Module):
    """Q1 NEW: dự đoán embedding thẩm mỹ a_i ∈ R^32 từ z_i."""
    def __init__(self, hidden_dim=768, aes_dim=32):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim//2), nn.LayerNorm(hidden_dim//2), nn.ReLU(),
            nn.Linear(hidden_dim//2, aes_dim),
        )
    def forward(self, x):              # [B, N, 768] → [B, N, 32]
        return self.proj(x)

class UncertaintyHead(nn.Module):
    """Giữ từ Q4."""
    def __init__(self, hidden_dim=768):
        super().__init__()
        self.proj = nn.Linear(hidden_dim, 1)
    def forward(self, x):              # [B, N, 768] → [B, N, 1]
        return self.proj(x)

class AUFEFieldModule(nn.Module):
    """
    Module MỚI — thay QEM hoàn toàn.
    Output: z [B,144,768], a [B,144,32], s [B,144,1]
    """
    def __init__(self, hidden_dim=768, n_blocks=8, n_in=64, n_out=144,
                 aes_dim=32, use_uncertainty=True, use_depth=False):
        super().__init__()
        self.visual = AUFEVisualEncoder(hidden_dim, n_blocks, n_in, n_out)
        self.aes_head = AestheticHead(hidden_dim, aes_dim) if aes_dim > 0 else nn.Identity()
        self.unc_head = UncertaintyHead(hidden_dim) if use_uncertainty else nn.Identity()
        self.use_depth = use_depth
        self.outer_mask = self.visual.outer_mask

        if use_depth:
            # Depth-modulate noise init (Q1): depth → bias cho noise
            self.depth_gate = nn.Sequential(
                nn.Conv2d(1, hidden_dim//4, 3, 1, 1), nn.ReLU(),
                nn.Conv2d(hidden_dim//4, hidden_dim//8, 1),  # = z_dim = 96
            )

    def forward(self, src_query, depth_prior=None):
        """
        src_query:   [B, 64, 768]      ← Z_vis from encoder
        depth_prior: [B, 1, H_img, W_img] ← precomputed (Q1 only)
        Returns: z [B,144,768], a [B,144,32], s [B,144,1]
        """
        # NOTE: for depth integration, modify AUFEVisualEncoder.forward()
        # to accept depth_bias: add depth_gate output to `noise` before noise_mlp
        z = self.visual(src_query)                   # [B, 144, 768]
        a = self.aes_head(z)                          # [B, 144, 32]
        s = self.unc_head(z)                          # [B, 144, 1]

        # Mask: inner tokens (visible) → a=0, s=0 (only outer has meaning)
        om = self.outer_mask.unsqueeze(-1).float()
        a = a * om
        s = s * om
        return z, a, s
```

**Lưu ý:** Nếu Q4 đã chạy xong và muốn upgrade → Q1 không cần `UNIC/models/QEM.py` nữa. Copy nội dung QEM vào `AUFEVisualEncoder` class, thêm 2 head mới.

### Q1 Override #10: Depth + Aesthetic Precompute (NEW SCRIPT)

**NEW file: `precompute_priors.py`** — chạy 1 LẦN trước training

```python
"""
Chạy: python precompute_priors.py --dataset gaicd --out ./cache/

Yêu cầu:
  pip install depth-anything          (DepthAnything V2 Small)
  teacher thẩm mỹ: chốt NIMA hoặc LAION aesthetic

Output:
  cache/{image_id}_depth.npy  — [H_feat, W_feat] float32  (~20MB cho 10k ảnh)
  cache/{image_id}_aes.npy    — [H_feat, W_feat, 32] float32 (~3GB cho 10k ảnh)

Thời gian: ~20-30 phút trên T4 (DepthAnything: ~1.5s/ảnh, LAION: ~0.1s/ảnh)
"""
```

### Q1 Override #11: ConditionalDETR — field input path

**File: `UNIC/models/conditional_detr.py`**

Thêm vào `ConditionalDETR.__init__`:
```python
self.aes_fuse_proj = nn.Linear(32, hidden_dim)   # Q1: fuse a_i → z space
```

Trong `forward()` sau khi decode:
```python
# Q1 flow trong forward:
z, a, s = self.aufe_field(z_vis, depth_prior=depth_map)   # O-1Q (NEW module)
z = self.reliability_gate(z, s)                             # O-3Q (giữ Q4 gate)
z_fused = z + self.aes_fuse_proj(a)                         # O-5Q: add aesthetic
outputs['field_output'] = (z_fused, a, s)                   # for loss computation
```

### Q1 Override #12: SetCriterion — field losses

**File: `UNIC/models/conditional_detr.py`** — `SetCriterion`

Thêm vào `__init__`:
```python
'loss_aesthetic': 0.3    # weight mới
'loss_depth':     0.1    # weight mới
```

Hàm `loss_field()` — thay hosting `loss_tokens_ua()`:
```python
def loss_field(self, pred_z, pred_a, pred_s, gt_memory, targets,
               aes_cache, depth_cache):
    """
    Q1 full field loss = Q4 L_ua + Q1 L_aes + Q1 L_depth
    """
    # 1. L_ua (Q4 — giữ nguyên)
    residual = smooth_L1(pred_z_pad, gt_z_pad)
    L_ua = (exp(-pred_s) * residual + pred_s).mean()

    # 2. L_aes (Q1 NEW)
    if aes_cache:
        a_gt = load_aes_cache(targets['image_id'])
        L_aes = smooth_L1(pred_a[mask_outer], a_gt[mask_outer])
    else:
        L_aes = 0.0

    # 3. L_depth (Q1 NEW) — smoothness vùng ngoài biên
    if depth_cache:
        d = load_depth_cache(targets['image_id'])
        dx = (d[:,1:] - d[:,:-1]).abs().mean()
        dy = (d[1:,:] - d[:-1,:]).abs().mean()
        L_depth = dx + dy   # scaled by mask
    else:
        L_depth = 0.0

    return {
        'loss_tokens_ua':  L_ua * w_ua,
        'loss_aesthetic':  L_aes * w_aes,
        'loss_depth':      L_depth * w_depth,
    }
```

### Q1 Override #13: Active multi-step inference

**File: `init_view/val.py`**

```python
def active_step(model, img_init, depth_map, beta=0.3):
    """
    Acquisition function (vòng lặp inference Q1):
        A(v) = E[quality(v)] + beta * E[uncertainty_gain(v)]

    quality(v)     = max confidence từ decoder
    uncertainty(v) = mean(exp(s_log)) ở vùng mới lộ sau khi dịch camera
    """
    with torch.no_grad():
        out = model(img_init, part=True)    # pred_boxes, pred_logits, s_log

    quality = out['pred_logits'].sigmoid().max()
    info_gain = out.get('s_log', torch.tensor(0)).exp().mean()

    return (quality + beta * info_gain).item()
```

### Q1 Training flow (full)

```
Precompute (offline, 1 lần):
  GAICD ảnh → DepthAnythingV2-Small → depth_cache/{id}_depth.npy
  GAICD ảnh → LAION/NIMA → aes_cache/{id}_aes.npy

Training batch:
  I_init [B,3,128,128] → backbone → h_init
  [Q1 optional] h_fused = h_init + Conv1x1(depth_cache)
    → input_proj → PE → encoder → Z_vis [B,64,768]
    → AUFEField(src, depth_prior) → (z, a, s) mỗi [B,144,...]
    → reliability_gate(z, s) → z_gated
    → aes_fuse_proj(a) → z_fused = z_gated + proj(a)    [Q1 NEW: aesthetic vào decoder]
    → [Z_vis; z_fused] → decoder → c_pred, p_pred

Loss (Q1 full):
  L_total = 1.0·L_comp + 0.3·L_ua + 0.3·L_aes + 0.1·L_depth (+ 0.1·L_rank optional)

  L_comp  = L1_bbox + GIoU + Focal_conf     (giữ baseline)
  L_ua    = exp(-s)·smoothL1(z, z_gt) + s   (từ Q4)
  L_aes   = smoothL1(a_pred, a_teacher_gt)   (Q1 NEW: aesthetic distill)
  L_depth = Sobel(|∇d_pred|) trên biên        (Q1 NEW: depth smooth)
  L_rank  = pairwise ranking trên MOS          (optional)

EMA: EMA(CNN+Encoder) trên I_full → Z_out_gt + A_out_gt

Inference (Q1 — active loop):
  I_init → forward → (c_pred, p_pred, s_map)
  acquisition_score = max(p_pred) + beta * mean(exp(s_map[outer]))
  if score < threshold → suggest next camera position → I_new → repeat
```

### Q1 Summary table (override tổng)

| Override # | File | Thay đổi | Q phase |
|---|---|---|---|
| O-1 | `precompute_priors.py` (NEW) | + depth + aesthetic → .npy | Q1 |
| O-2 | `UNIC/models/aufe_field.py` (NEW) | Replace QEM hoàn toàn | Q1 (extends Q4) |
| O-3 | `conditional_detr.py` `forward()` | Nhận z,a,s từ AUFEField + fuse a | Q1 |
| O-4 | `conditional_detr.py` `SetCriterion` | + `loss_aesthetic`, `loss_depth` vào weight_dict | Q1 |
| O-5 | `conditional_detr.py` `loss_field()` | Replace `loss_tokens_ua()`, thêm 2 loss mới | Q1 |
| O-6 | `conditional_detr.py` `__init__` | + `aes_fuse_proj = Linear(32,768)` | Q1 |
| O-7 | `init_view/val.py` | + active inference policy | Q1 |
| O-8 | `main.py` | + `--use_aesthetic`, `--use_depth`, `--aes_cache`, `--depth_cache` | Q1 |

---

## PHẦN 3: Q4 vs Q1 So sánh nhanh

### 3.1 Code changes: Q4 MINIMUM, Q1 FULL

| Component | Q4 | Q1 |
|---|---|---|
| QEM→Module | Giữ QEM + thêm H_unc head (O-1,O-2) | **Thay toàn bộ** → AUFEField (O-9) |
| Uncertainty | H_unc, reliability gate (O-3,O-4) | **Giữ** (kế thừa Q4) |
| Aesthetic | ❌ Không có | ✅ H_aes head + L_aes + precompute + fuse (O-10,O-11,O-12) |
| Depth | ❌ Không có | ✅ Precompute + L_depth (O-10) |
| Loss | L_comp + L_ua (+ rank optional) | + L_aes + L_depth |
| Inference | Multi-step confidence max (giữ baseline) | **Active policy**: quality + β·uncertainty |
| Files modify | 4 files | 4 files modify + 2 NEW files |
| Phụ thuộc | Same as baseline | + DepthAnything + aesthetic teacher |
| Chi phí Modal | ~$25–35 (30 epochs T4×2) | + ~$35–45 (50 epochs L4×2) |

### 3.2 Dependency chain

```
Baseline (có sẵn, reproduce OK)
  │
  ├── Q4: UA-FEM
  │     ├── Thêm: H_unc (1 linear) + reliability_gate (2 scalars)
  │     ├── Thêm: L_ua (công thức Kendall-Gal)
  │     ├── Không cần thêm dependency
  │     └── Output: baseline + uncertainty map → đủ cho Q4 paper
  │
  └── Q1: AUFE-Field (điều kiện: Q4 có số dương)
        ├── Precompute: DepthAnything + aesthetic teacher (~30 min, 1 lần)
        ├── Thay QEM → AUFEField (file mới, kế thừa H_unc)
        ├── Thêm: H_aes + aes_fuse_proj
        ├── Thêm: L_aes + L_depth
        ├── Thêm: active inference loop
        └── Output: full system → triển khai auction
```

### 3.3 Code execute order

```
Phase 1: PRE-FLIGHT GATE (2-3h)
  ├─ pip install depth-anything
  ├─ verify LAION/NIMA import
  └─ verify baseline UNIC chạy được 1 epoch

Phase 2: PRECOMPUTE (30 min, offline)
  └─ python precompute_priors.py → cache/{id}_depth.npy + cache/{id}_aes.npy

Phase 3: Q4 CODE (~1 ngày implement)
  ├─ QEM.py: + H_unc (30 phút)
  ├─ conditional_detr.py: + reliability_gate + loss_tokens_ua + SetCriterion (4h)
  ├─ engine.py: + log (15 phút)
  └─ main.py: + argparse (15 phút)

Phase 4: Q4 TRAIN (30 epochs, ~8-10h)
  └─ python -m torch.distributed ... --use_uncertainty --epochs 30

Phase 5: Q1 CODE (~1-2 ngày implement)
  ├─ aufe_field.py (NEW, 3-4h)
  ├─ conditional_detr.py: + aes_fuse + loss_field + full update (4-6h)
  ├─ init_view/val.py: + active policy (2h)
  └─ precompute_priors.py (NEW, 1h)

Phase 6: Q1 TRAIN (50 epochs, ~15-20h)
  └─ resume từ Q4 best + --use_aesthetic --use_depth

Phase 7: EVAL + VIZ
  └─ GAICD + FLMS metrics + heatmap overlay
```

---

## PHẦN 4: Q4 Code Diff (exact lines)

### File 1: `UNIC/models/QEM.py`

```
@@ __init__ (dưới line 67 self.embed = nn.Linear(...)):
+        self.use_uncertainty = use_uncertainty
+        if use_uncertainty:
+            self.H_unc = nn.Linear(hidden_num, 1)

@@ forward() (trước return, line ~96):
-        return self.embed(x)
+        z_pad = self.embed(x)
+        s_log = None
+        if self.use_uncertainty and hasattr(self, 'H_unc'):
+            s_log = self.H_unc(x)
+        return z_pad, s_log
```

### File 2: `UNIC/models/conditional_detr.py`

```
@@ class ConditionalDETR.__init__:
+        self.use_uncertainty = use_uncertainty
+        if use_uncertainty:
+            self.rel_alpha = nn.Parameter(torch.tensor(1.0))
+            self.rel_beta  = nn.Parameter(torch.tensor(0.0))

+    def reliability_gate(self, z_pad, s_log):
+        gate = torch.sigmoid(self.rel_alpha * (-s_log) + self.rel_beta)
+        return z_pad * gate

@@ forward(): sau QEM call, chèn:
     z_pad, s_log = self.qem(z_vis)          # OLD: z_pad = self.qem(...)
     if self.use_uncertainty and s_log is not None:
         z_pad = self.reliability_gate(z_pad, s_log)
     outputs['uncertainty_log'] = s_log

@@ loss_tokens() line 250: replace toàn bộ hàm
- def loss_tokens(self, outputs, targets_all, outputs_ema, ...):
+ def loss_tokens_ua(self, outputs, targets_all, outputs_ema, ...):
     """UA-aware loss: exp(-s)·smoothL1 + s"""

@@ SetCriterion.__init__ / weight_dict:
+        'loss_tokens_ua': 0.5,
```

### File 3: `UNIC/engine.py`

```
@@ train_one_epoch, sau line 78:
+        if 'loss_tokens_ua' in loss_dict_reduced_scaled:
+            metric_logger.update(loss_ua=loss_dict_reduced_scaled['loss_tokens_ua'])
```

### File 4: `UNIC/main.py`

```
@@ get_args_parser():
+ parser.add_argument('--use_uncertainty', action='store_true', default=False,
+                     help='Enable UA-FEM uncertainty head and reliability gate')

@@ build_model() / ConditionalDETR instantiation:
- model = ConditionalDETR(backbone, transformer, num_classes, num_queries, aux_loss)
+ model = ConditionalDETR(backbone, transformer, num_classes, num_queries,
+                         aux_loss, use_uncertainty=args.use_uncertainty)
```

---

## PHẦN 5: Q1 Code Diff (exact lines, extends Q4)

### NEW File: `UNIC/models/aufe_field.py`

```
/* Toàn bộ file mới — copy từ spec section 2.2, implement đầy đủ. */

Chi tiết cần lưu ý khi implement:

1. AUFEVisualEncoder extends QEM code:
   - Copy nguyên QueryExpansionModule.__init__ (noise_mlp + res_blocks + norm + embed)
   - Copy nguyên ResidualBlock (Conv + DeformConv)
   - Thêm register_buffer('outer_mask') cho outer_idx

2. AestheticHead: Linear → LayerNorm → ReLU → Linear = 1-layer projector 768→32

3. AUFEFieldModule.forward():
   - Lưu ý depth integration: cần modify AUFEVisualEncoder để accept depth_bias
   - Hoặc: depth → depth_gate → add vào noise TRƯỚC noise_mlp
   - Cách đơn giản nhất: pass depth_prior như one-hot channel vào noise_mlp input
     (concatenate depth channel vào noise tensor trước linear)

4. Outer mask: đảm bảo a_i, s_i = 0 cho inner tokens (visible = không uncertainty)
```

### File: `UNIC/models/conditional_detr.py` (extend Q4 modify)

```
@@ ConditionalDETR.__init__ (thêm vào Q4 code):
+        self.aes_fuse_proj = nn.Linear(32, hidden_dim)   # 32→768

@@ forward(): Q1 branch:
+        if hasattr(self, 'aufe_field'):    # Q1: dụng AUFE-Field thay QEM
+            z, a, s = self.aufe_field(z_vis, depth_prior=depth_map)
+            z = self.reliability_gate(z, s)
+            z_fused = z + self.aes_fuse_proj(a)   # add aesthetic signal
+            memory = torch.cat([z_vis, z_fused], dim=1)
+        else:    # Q4: use QEM + uncertainty (fallback)
+            z_pad, s_log = self.qem(z_vis)
+            if self.use_uncertainty:
+                z_pad = self.reliability_gate(z_pad, s_log)
+            memory = torch.cat([z_vis, z_pad], dim=1)

@@ SetCriterion.get_loss() / get_loss dict:
+        'loss_aesthetic': self.loss_aesthetic(...),
+        'loss_depth':     self.loss_depth(...),
```

### NEW File: `precompute_priors.py`

```python
#!/usr/bin/env python
"""Precompute depth + aesthetic .npy cho Q1 — chạy 1 LẦN offline."""

import argparse, os, torch, numpy as np
from pathlib import Path

def precompute_depth(dataset_dir, out_dir, model_name='depth-anything/Depth-Anything-V2-Small-hf'):
    """DepthAnything V2 Small → depth map [H,W] per image."""
   from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModelForDepthEstimation.from_pretrained(model_name).eval().cuda()

    os.makedirs(out_dir, exist_ok=True)
    for img_path in sorted(Path(dataset_dir).glob('*.jpg')):
        from PIL import Image
        img = Image.open(img_path).convert('RGB')
        inputs = processor(images=img, return_tensors='pt').to('cuda')
        with torch.no_grad():
            pred = model(**inputs).predicted_depth   # [1, H, W]
        depth = pred.squeeze().cpu().numpy().astype(np.float32)
        np.save(os.path.join(out_dir, img_path.stem + '_depth.npy'), depth)
        print(f'depth: {img_path.name} → {depth.shape}')

def precompute_aesthetic(dataset_dir, out_dir, teacher='laion_clip'):
    """LAION CLIP → aesthetic feature [H_f, W_f, 32] per image."""
    # Implementation tùy teacher
    # Output: {image_id}_aes.npy với shape [H_feat, W_feat, 32]
    pass

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--task', choices=['depth', 'aesthetic', 'all'], default='all')
    args = parser.parse_args()
    if args.task in ('depth', 'all'):
        precompute_depth(args.dataset, os.path.join(args.out, 'depth'))
    if args.task in ('aesthetic', 'all'):
        precompute_aesthetic(args.dataset, os.path.join(args.out, 'aes'))
```

---

## PHẦN 6: Files Inventory

### Tất cả files liên quan (Q4 + Q1)

```
FILES GIỮ NGUYÊN (không sửa):
  UNIC/models/backbone.py              Backbone + PE
  UNIC/models/transformer.py           Encoder + Decoder (không đổi structure)
  UNIC/models/matcher.py               Hungarian matching
  UNIC/models/position_encoding.py     Positional encoding
  UNIC/models/attention.py             Multi-head attention
  UNIC/datasets/*                      GAICD dataloader
  init_view/val.py                     (Q4 giữ nguyên; Q1 thay multi-step loop)

FILES SỬA – Q4:
  UNIC/models/QEM.py                   + H_unc head, return (z, s)
  UNIC/models/conditional_detr.py      + reliability_gate, loss_tokens_ua, SetCriterion
  UNIC/engine.py                       + log L_ua
  UNIC/main.py                         + --use_uncertainty

FILES SỬA – Q1 (dựa trên Q4):
  UNIC/models/conditional_detr.py      + aes_fuse_proj, loss_field, forward branch
  UNIC/engine.py                       + log L_aes, L_depth
  UNIC/main.py                         + --use_aesthetic, --use_depth, --cache_dir
  init_view/val.py                     + active multi-step policy

FILES MỚI – Q1:
  UNIC/models/aufe_field.py            AUFEFieldModule (replace QEM)
  precompute_priors.py                  depth + aesthetic offline precompute
```

---

## PHẦN 7: Checklist verification

### Đã verify qua code (ngày 08/07/2026)

- [x] QEM input `[B,64,768]`, output `[B,144,768]` — `QEM.py:77-98`
- [x] QEM `get_index()` tạo 64 inner + 80 outer tokens — `QEM.py:70-75`
- [x] QEM `forward()` restore inner tokens sau res_blocks — `QEM.py:97`
- [x] `ConditionalDETR.forward()` flow — `conditional_detr.py:81-94`
- [x] `part=False` trả `{'memory': list}` — `conditional_detr.py:88-94`
- [x] `part=True` trả predictions — `conditional_detr.py:95-129`
- [x] `loss_tokens()` crop spatial mask cho vùng ngoài biên — `conditional_detr.py:250-397`
- [x] `engine.py` train loop: forward → criterion → backward → EMA — `engine.py:39-99`
- [x] `build_model()` → `conditional_detr.build(args)` — `models/__init__.py`
- [x] `main.py` args: epochs=40, hidden_dim=256 (nhưng QEM dùng 768 hardcoded)

### Chưa verify — cần trace trước khi code Q4

- [ ] `transformer.py` forward: QEM được gọi ở đâu? (Encoder? Decoder? Memory creation?)
- [ ] `outputs` dict anatomy khi `part=False`: criterion nhận outputs có gì?
- [ ] `outputs['memory']` shape chính xác: `[L, B, 256, H_feat, W_feat]`?
- [ ] H_feat, W_feat với I_init 128px và I_full 192px = bao nhiêu?

### Chưa verify — cần confirm trước Q1

- [ ] Depth Anything V2 Small: `pip install depth-anything` + HF model name + test
- [ ] Aesthetic teacher: NIMA pip install NIMA, LAION CLIP HF name — chốt 1 cái
- [ ] GAICD annotation: MOS per-crop có trong targets['scores'] không?
- [ ] FLMS: download link + format annotation có match?

---

## PHẦN 8: Chi phí + Timeline

### Modal cost estimate

| Phase | GPU | Epochs | Duration | Cost |
|---|---|---|---|---|
| Q4 UA-FEM | 2×T4 | 30 | ~8-10h | ~$25-35 |
| Q1 safe | 2×L4 | 50 | ~15-20h | ~$35-45 |
| Q1 eval FLMS | 1×T4 | eval | ~1h | ~$3-5 |
| **TỔNG** | | | **~25-35h** | **~$60-80** |

### Reversibility

```
Q4 UA-FEM: bài báo độc lập (T1)
  + thêm 1 head nhỏ + 2 scalar + thay 1 loss function
  + ~$25-35, ~1 ngày code

Q1 AUFE-Field: nâng từ Q4
  + thay toàn bộ module QEM → AUFE-Field (T2 novelty)
  + precompute pipeline + aesthetic distillation + active inference (T3)
  + ~$35-45 thêm, ~2 ngày code

Nếu Q1 GS module quá phức tạp → Q4 vẫn là paper đủ.
Q4 → Q1 là upgrade path, không phải 2 dự án rời.
```

## Thuật ngữ

| English | Tiếng Việt | Giải thích ngắn |
|---|---|---|
| reliability gate | cổng tin cậy | Nén biên độ token kém tin cậy trước khi decoder |
| heteroscedastic loss | loss dị phương sai | Mỗi vị trí có variance riêng, model dự đoán cả giá trị và độ bất định |
| stop-gradient (sg) | dừng gradient | Ngăn gradient lan ngược qua GT |
| feature extrapolation | ngoại suy đặc trưng | Sinh đặc trưng cho vùng ngoài biên (không có pixel) |
| DeformConv | DeformConv | Convolution học offset để "warp" receptive field linh hoạt |
| acquisition function | hàm thu nhận | Điểm số chọn hành động tiếp theo (khai thác + thăm dò) |
| aesthetic field | trường thẩm mỹ | Mỗi vị trí mang embedding thẩm mỹ, không chỉ đặc trưng thị giác |
| structured field | trường có cấu trúc | Mỗi token mang nhiều đại lượng (z, a, s) thay vì một |
| depth prior | prior hình học | Depth map precompute cung cấp cấu trúc không gian |
| soft-label | nhãn mềm | Label liên tục (MOS/IoU) thay vì 0/1 hard |
| self-distillation | tự chưng cất | Dùng EMA teacher logit làm target cho student |
