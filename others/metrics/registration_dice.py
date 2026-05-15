# registration_dice.py
import torch
from torchmetrics import Metric

# =========================
# 在线版（原实现，保留）
# =========================
class RegistrationDiceOnline(Metric):
    """
    二分类 Dice（支持 2D/3D）
    - __init__ 中构建 Unet/Unet3d，并可加载 opt.test_segmentation_model_weight_path
    - update(images, target) 前向得到 logits -> sigmoid -> 二值化 -> 逐样本 dice
    - 关键改动：新增状态 last_batch_scores（逐样本），scores（累计全局，供非 std 场景取均值）
    - 仅支持二分类，前景=1

    形状要求：
      * 2D: images [B, C, H, W],   target [B, H, W]
      * 3D: images [B, C, D, H, W], target [B, D, H, W]
    """
    full_state_update = False

    def __init__(self, opt, eps=1e-7, dist_sync_on_step=False):
        super().__init__(dist_sync_on_step=dist_sync_on_step)
        self.threshold = float(opt.metrics_threshold)
        self.eps = float(eps)
        self.is_3d = bool(getattr(opt, "is_3d", False))

        # --- 构建分割模型 ---
        from others.backbones.unet import Unet, Unet3d
        self.segmentation_model = Unet3d(
            input_nc=opt.input_nc,
            output_nc=1,
            output_mode='ONE_OUTPUT'
        ) if self.is_3d else Unet(
            input_nc=opt.input_nc,
            output_nc=1,
            output_mode='ONE_OUTPUT'
        )

        # 加载权重（可选）
        ckpt_path = getattr(opt, "test_segmentation_model_weight_path", None)
        if ckpt_path:
            ckpt = torch.load(ckpt_path, map_location="cpu")
            state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
            new_state = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
            missing, unexpected = self.segmentation_model.load_state_dict(new_state, strict=False)
            if missing:
                print(f"[metric.init] Missing keys: {len(missing)} -> {missing[:10]}{' ...' if len(missing) > 10 else ''}")
            if unexpected:
                print(f"[metric.init] Unexpected keys: {len(unexpected)} -> {unexpected[:10]}{' ...' if len(unexpected) > 10 else ''}")
            print(f"[metric.init] Loaded weights from: {ckpt_path}")
        else:
            print("[metric.init] WARNING: 未提供 opt.test_segmentation_model_weight_path，使用随机初始化权重。")

        # 放到 device（由外部 MyMetrics.to(device) 控制）
        self.segmentation_model.eval()

        # --- 累计态 ---
        self.add_state("dice_sum", default=torch.tensor(0.0, dtype=torch.float64), dist_reduce_fx="sum")
        self.add_state("n", default=torch.tensor(0, dtype=torch.long), dist_reduce_fx="sum")

        self.add_state("last_batch_scores", default=torch.tensor([], dtype=torch.float32), dist_reduce_fx=None)
        self.add_state("scores", default=torch.tensor([], dtype=torch.float32), dist_reduce_fx="cat")

    @torch.no_grad()
    def update(self, images, target):
        # 形状校验
        if self.is_3d:
            if not (images.dim() == 5 and target.dim() == 4):
                raise ValueError(f"3D 期望 images[B,C,D,H,W], target[B,D,H,W]，得到 {tuple(images.shape)} / {tuple(target.shape)}")
        else:
            if not (images.dim() == 4 and target.dim() == 3):
                raise ValueError(f"2D 期望 images[B,C,H,W], target[B,H,W]，得到 {tuple(images.shape)} / {tuple(target.shape)}")

        images = images.to(self.device, non_blocking=True)
        target = target.to(self.device).long()

        # 前向 -> logits [B,1,*]
        logits = self.segmentation_model(images)
        if logits.dim() != images.dim() or logits.shape[1] != 1:
            raise RuntimeError(f"模型输出形状异常，期望 [B,1,*]，得到 {tuple(logits.shape)}")

        # 概率与阈值化
        needs_sigmoid = (logits.min() < 0) or (logits.max() > 1)
        probs = torch.sigmoid(logits) if needs_sigmoid else logits
        pred = (probs > self.threshold).to(torch.uint8).squeeze(1).to(torch.bool)  # [B,*]
        target = target.to(torch.bool)

        # 逐样本 Dice
        B = pred.shape[0]
        batch_scores = pred.new_empty((B,), dtype=torch.float32)
        for i in range(B):
            pi = pred[i]
            ti = target[i]
            inter = (pi & ti).sum(dtype=torch.float64)
            denom = pi.sum(dtype=torch.float64) + ti.sum(dtype=torch.float64)
            score = torch.tensor(1.0, dtype=torch.float64, device=pred.device) if denom == 0 \
                else (2 * inter + self.eps) / (denom + self.eps)
            batch_scores[i] = score.to(torch.float32)

        # 保存“本批逐样本”与“全局累计”
        self.last_batch_scores = batch_scores.detach()
        self.scores = torch.cat([self.scores, batch_scores.detach()])

        # 同时维护 sum/n 以兼容非 std 场景的整体平均
        self.dice_sum += batch_scores.to(torch.float64).sum()
        self.n += torch.tensor(B, device=self.n.device, dtype=torch.long)

    def compute(self):
        if int(self.n.item()) == 0:
            return torch.tensor(0.0, dtype=torch.float32, device=self.device)
        return (self.dice_sum / self.n).to(torch.float32)


# =========================
# 离线版（新增）
# =========================
class RegistrationDiceOffline(Metric):
    """
    离线 Dice（支持 2D/3D，二分类，仅计算前景=1）
    - 不做模型推理；每次 update() 直接输入 moving_warped 的分割 与 fixed 的分割
    - 输入可为二值 {0,1}，也可为浮点概率（会按 threshold 二值化）；允许 [B,1,*] 或 [B,*]
    - 与在线版保持同样的累计/逐样本接口（last_batch_scores、scores、dice_sum、n）

    形状要求：
      * 2D: pred_masks [B, H, W] 或 [B, 1, H, W]； target_masks [B, H, W] 或 [B, 1, H, W]
      * 3D: pred_masks [B, D, H, W] 或 [B, 1, D, H, W]；target_masks 同上
    """
    full_state_update = False

    def __init__(self, opt, eps=1e-7, dist_sync_on_step=False):
        super().__init__(dist_sync_on_step=dist_sync_on_step)
        self.is_3d = bool(getattr(opt, "is_3d", False))
        self.threshold = float(getattr(opt, "metrics_threshold", 0.5))
        self.eps = float(eps)

        # 累计态（与在线版保持一致）
        self.add_state("dice_sum", default=torch.tensor(0.0, dtype=torch.float64), dist_reduce_fx="sum")
        self.add_state("n", default=torch.tensor(0, dtype=torch.long), dist_reduce_fx="sum")
        self.add_state("last_batch_scores", default=torch.tensor([], dtype=torch.float32), dist_reduce_fx=None)
        self.add_state("scores", default=torch.tensor([], dtype=torch.float32), dist_reduce_fx="cat")

    @torch.no_grad()
    def update(self, pred_masks, target_masks):
        """
        pred_masks: moving_warped 的分割结果（B,*）或（B,1,*）
        target_masks: fixed 的分割结果（B,*）或（B,1,*）
        """
        # 统一到 [B, *, *, *]
        if self.is_3d:
            # 接受 [B,1,D,H,W] 或 [B,D,H,W]
            if pred_masks.dim() == 5 and pred_masks.shape[1] == 1:
                pred_masks = pred_masks[:, 0]
            if target_masks.dim() == 5 and target_masks.shape[1] == 1:
                target_masks = target_masks[:, 0]
            if not (pred_masks.dim() == 4 and target_masks.dim() == 4):
                raise ValueError(f"3D 期望 pred/target 维度为 [B,D,H,W] (或 [B,1,D,H,W])，得到 {tuple(pred_masks.shape)} / {tuple(target_masks.shape)}")
        else:
            # 接受 [B,1,H,W] 或 [B,H,W]
            if pred_masks.dim() == 4 and pred_masks.shape[1] == 1:
                pred_masks = pred_masks[:, 0]
            if target_masks.dim() == 4 and target_masks.shape[1] == 1:
                target_masks = target_masks[:, 0]
            if not (pred_masks.dim() == 3 and target_masks.dim() == 3):
                raise ValueError(f"2D 期望 pred/target 维度为 [B,H,W] (或 [B,1,H,W])，得到 {tuple(pred_masks.shape)} / {tuple(target_masks.shape)}")

        if pred_masks.shape != target_masks.shape:
            raise ValueError(f"pred/target 形状不一致：{tuple(pred_masks.shape)} vs {tuple(target_masks.shape)}")

        pred_masks = pred_masks.to(self.device, non_blocking=True)
        target_masks = target_masks.to(self.device, non_blocking=True)

        # 支持概率输入：按阈值二值化。若已是整型/布尔型，会保留其值。
        if pred_masks.dtype.is_floating_point:
            pred = (pred_masks > self.threshold)
        else:
            pred = pred_masks.to(torch.bool)

        if target_masks.dtype.is_floating_point:
            target = (target_masks > self.threshold)
        else:
            target = target_masks.to(torch.bool)

        # 逐样本 Dice（仅前景=1）
        B = pred.shape[0]
        batch_scores = torch.empty((B,), dtype=torch.float32, device=self.device)

        # 展平到 [B, -1] 计算（等价逐体素掩码）
        pred_f = pred.view(B, -1)
        targ_f = target.view(B, -1)

        # 交并（注意：只看前景）
        inter = (pred_f & targ_f).sum(dim=1, dtype=torch.float64)  # [B]
        denom = pred_f.sum(dim=1, dtype=torch.float64) + targ_f.sum(dim=1, dtype=torch.float64)  # [B]

        # “空-空”样本（两者全 0）按 1.0 计分；其余按标准 Dice
        zero_mask = (denom == 0)
        dice_vals = torch.where(
            zero_mask,
            torch.ones_like(denom, dtype=torch.float64),
            (2.0 * inter + self.eps) / (denom + self.eps)
        ).to(torch.float32)

        batch_scores.copy_(dice_vals)

        # 保存“本批逐样本”与“全局累计”
        self.last_batch_scores = batch_scores.detach()
        self.scores = torch.cat([self.scores, batch_scores.detach()])

        self.dice_sum += dice_vals.to(torch.float64).sum()
        self.n += torch.tensor(B, device=self.n.device, dtype=torch.long)

    def compute(self):
        if int(self.n.item()) == 0:
            return torch.tensor(0.0, dtype=torch.float32, device=self.device)
        return (self.dice_sum / self.n).to(torch.float32)
