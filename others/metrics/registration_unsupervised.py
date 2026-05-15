# registration_njd.py
import torch
from torchmetrics import Metric


class PercentageNegativeJacobian(Metric):
    """
    Percentage of Negative Jacobian Determinants (NJD), in percent [%].
    仅接受位移场 u 作为输入；在每个 update() 调用中，逐样本计算负行列式占比，并做累计。
    支持 2D 和 3D：
      * 2D: disp [B, 2, H, W]  (通道顺序默认 [u_y, u_x])
      * 3D: disp [B, 3, D, H, W] (通道顺序默认 [u_z, u_y, u_x])

    约定：
      φ(x) = x + u(x)；J_φ = I + ∇u。
      负行列式阈值：det(J_φ) < 0 视为拓扑破裂体素。
    """

    full_state_update = False

    def __init__(self, opt, strict_negative: bool = True, dist_sync_on_step: bool = False):
        """
        Args:
            opt: 配置对象，需包含 is_3d 属性。
            strict_negative: True 统计 det < 0；False 则统计 det <= 0。
        """
        super().__init__(dist_sync_on_step=dist_sync_on_step)
        self.is_3d = opt.is_3d
        self.strict_negative = bool(strict_negative)

        # 累计态
        self.add_state("neg_voxels", default=torch.tensor(0, dtype=torch.long), dist_reduce_fx="sum")
        self.add_state("total_voxels", default=torch.tensor(0, dtype=torch.long), dist_reduce_fx="sum")

        # 逐批（逐样本）记录
        self.add_state("last_batch_scores", default=torch.tensor([], dtype=torch.float32), dist_reduce_fx=None)
        self.add_state("scores", default=torch.tensor([], dtype=torch.float32), dist_reduce_fx="cat")

    @torch.no_grad()
    def update(self, displacement: torch.Tensor):
        """
        disp:
          2D: [B, 2, H, W]  (u_y, u_x)
          3D: [B, 3, D, H, W] (u_z, u_y, u_x)
        """
        if self.is_3d:
            if not (displacement.dim() == 5 and displacement.shape[1] == 3):
                raise ValueError(f"3D NJD 期望位移 [B,3,D,H,W]，得到 {tuple(displacement.shape)}")
            batch_scores, neg_cnt, tot_cnt = self._njd_3d(displacement.to(self.device, non_blocking=True))
        else:
            if not (displacement.dim() == 4 and displacement.shape[1] == 2):
                raise ValueError(f"2D NJD 期望位移 [B,2,H,W]，得到 {tuple(displacement.shape)}")
            batch_scores, neg_cnt, tot_cnt = self._njd_2d(displacement.to(self.device, non_blocking=True))

        # 更新逐批记录与累计
        self.last_batch_scores = batch_scores.detach()
        self.scores = torch.cat([self.scores, batch_scores.detach()])
        self.neg_voxels += torch.as_tensor(int(neg_cnt), device=self.neg_voxels.device, dtype=torch.long)
        self.total_voxels += torch.as_tensor(int(tot_cnt), device=self.total_voxels.device, dtype=torch.long)

    def compute(self) -> torch.Tensor:
        if int(self.total_voxels.item()) == 0:
            return torch.tensor(0.0, dtype=torch.float32, device=self.device)
        pct = (self.neg_voxels.to(torch.float64) / self.total_voxels.to(torch.float64)) * 100.0
        return pct.to(torch.float32)

    # -----------------------
    # internals (no grad)
    # -----------------------
    def _diff_pad_last(self, t: torch.Tensor, dim: int) -> torch.Tensor:
        """
        一阶前向差分，末端用最后一层与倒数第二层的差，shape 保持不变。
        等价于：cat([t.diff(dim=dim), last_slice - prev_slice], dim)
        """
        # 取沿 dim 的切片
        sl_all = [slice(None)] * t.dim()
        sl_from = sl_all.copy()
        sl_to = sl_all.copy()

        sl_from[dim] = slice(1, None)
        sl_to[dim] = slice(0, -1)

        diff_main = t[tuple(sl_from)] - t[tuple(sl_to)]  # size -1 along dim

        # 末端补一层差分（last - prev）
        sl_last = sl_all.copy()
        sl_last[dim] = slice(-1, None)
        sl_prev = sl_all.copy()
        sl_prev[dim] = slice(-2, -1)
        last_diff = t[tuple(sl_last)] - t[tuple(sl_prev)]  # size 1 along dim

        return torch.cat([diff_main, last_diff], dim=dim)

    def _njd_2d(self, disp: torch.Tensor):
        # disp: [B, 2, H, W] -> channels: (u_y, u_x)
        uy, ux = disp[:, 0], disp[:, 1]  # [B,H,W]

        # ∇u ：对 (y, x) 方向做差分
        duy_dy = self._diff_pad_last(uy, dim=1)  # H
        duy_dx = self._diff_pad_last(uy, dim=2)  # W
        dux_dy = self._diff_pad_last(ux, dim=1)
        dux_dx = self._diff_pad_last(ux, dim=2)

        # J = I + ∇u
        a11 = 1.0 + duy_dy
        a12 = duy_dx
        a21 = dux_dy
        a22 = 1.0 + dux_dx

        detJ = a11 * a22 - a12 * a21  # [B,H,W]

        neg_mask = (detJ < 0.0) if self.strict_negative else (detJ <= 0.0)
        B = disp.shape[0]
        vox_per_sample = detJ[0].numel()

        # 逐样本百分比
        batch_scores = (neg_mask.view(B, -1).sum(dim=1).to(torch.float64) / float(vox_per_sample)) * 100.0
        return batch_scores.to(torch.float32), int(neg_mask.sum()), B * vox_per_sample

    def _njd_3d(self, disp: torch.Tensor):
        # disp: [B, 3, D, H, W] -> channels: (u_z, u_y, u_x)
        uz, uy, ux = disp[:, 0], disp[:, 1], disp[:, 2]  # [B,D,H,W]

        # ∇u ：对 (z, y, x) 方向做差分
        duz_dz = self._diff_pad_last(uz, dim=1)
        duz_dy = self._diff_pad_last(uz, dim=2)
        duz_dx = self._diff_pad_last(uz, dim=3)

        duy_dz = self._diff_pad_last(uy, dim=1)
        duy_dy = self._diff_pad_last(uy, dim=2)
        duy_dx = self._diff_pad_last(uy, dim=3)

        dux_dz = self._diff_pad_last(ux, dim=1)
        dux_dy = self._diff_pad_last(ux, dim=2)
        dux_dx = self._diff_pad_last(ux, dim=3)

        # J = I + ∇u
        a11 = 1.0 + duz_dz
        a12 = duz_dy
        a13 = duz_dx
        a21 = duy_dz
        a22 = 1.0 + duy_dy
        a23 = duy_dx
        a31 = dux_dz
        a32 = dux_dy
        a33 = 1.0 + dux_dx

        # det(J) for 3x3
        detJ = (
                a11 * (a22 * a33 - a23 * a32)
                - a12 * (a21 * a33 - a23 * a31)
                + a13 * (a21 * a32 - a22 * a31)
        )  # [B,D,H,W]

        neg_mask = (detJ < 0.0) if self.strict_negative else (detJ <= 0.0)
        B = disp.shape[0]
        vox_per_sample = detJ[0].numel()

        batch_scores = (neg_mask.view(B, -1).sum(dim=1).to(torch.float64) / float(vox_per_sample)) * 100.0
        return batch_scores.to(torch.float32), int(neg_mask.sum()), B * vox_per_sample


class StdLogJacobianDeterminant(Metric):
    """
    Standard Deviation of log-Jacobian determinant (per-batch mean)
    - 2D: disp [B,2,H,W]   channels = (u_y, u_x)
    - 3D: disp [B,3,D,H,W] channels = (u_z, u_y, u_x)
    计算流程：
      1) 用前向差分构造 J = I + ∇u，得到 detJ；
      2) 对 detJ 先 clamp 到 [1e-9, 1e9]，再取 log；
      3) 对每个样本在 (C, 空间维) 上取 std，得到 (B,)；
      4) 本 metric 聚合为该 batch 的均值（标量）。
    """
    full_state_update = False

    def __init__(self, opt, eps: float = 1e-9, dist_sync_on_step: bool = False):
        super().__init__(dist_sync_on_step=dist_sync_on_step)
        self.is_3d = opt.is_3d
        self.eps = float(eps)
        self.add_state("values", default=torch.tensor([], dtype=torch.float32), dist_reduce_fx="cat")

    @torch.no_grad()
    def update(self, displacement: torch.Tensor):
        displacement = displacement.float().to(self.device, non_blocking=True)
        if self.is_3d:
            if not (displacement.dim() == 5 and displacement.shape[1] == 3):
                raise ValueError(f"[StdLogJac] 3D 期望位移 [B,3,D,H,W]，得到 {tuple(displacement.shape)}")
            detJ = self._detJ_3d(displacement)  # [B,D,H,W]
        else:
            if not (displacement.dim() == 4 and displacement.shape[1] == 2):
                raise ValueError(f"[StdLogJac] 2D 期望位移 [B,2,H,W]，得到 {tuple(displacement.shape)}")
            detJ = self._detJ_2d(displacement)  # [B,H,W]

        # log clamp（数值稳定，与常见实现口径一致）
        detJ_clamped = detJ.clamp(min=self.eps, max=1e9).double()
        log_detJ = detJ_clamped.log()

        # 每样本 std：在空间维上归约
        red_dims = tuple(range(1, log_detJ.ndim))
        std_per_sample = log_detJ.std(dim=red_dims, unbiased=False).float()  # (B,)
        batch_mean = std_per_sample.mean()  # 标量
        self.values = torch.cat([self.values, batch_mean.detach().reshape(1)])

    def compute(self) -> torch.Tensor:
        if self.values.numel() == 0:
            return torch.tensor(0.0, dtype=torch.float32, device=self.device)
        return self.values.mean()

    # ---------- internals ----------
    def _diff_pad_last(self, t: torch.Tensor, dim: int) -> torch.Tensor:
        sl_all = [slice(None)] * t.dim()
        sl_from = sl_all.copy()
        sl_from[dim] = slice(1, None)
        sl_to = sl_all.copy()
        sl_to[dim] = slice(0, -1)
        diff_main = t[tuple(sl_from)] - t[tuple(sl_to)]
        sl_last = sl_all.copy()
        sl_last[dim] = slice(-1, None)
        sl_prev = sl_all.copy()
        sl_prev[dim] = slice(-2, -1)
        last_diff = t[tuple(sl_last)] - t[tuple(sl_prev)]
        return torch.cat([diff_main, last_diff], dim=dim)

    def _detJ_2d(self, disp: torch.Tensor) -> torch.Tensor:
        uy, ux = disp[:, 0], disp[:, 1]  # [B,H,W]
        duy_dy = self._diff_pad_last(uy, dim=1)
        duy_dx = self._diff_pad_last(uy, dim=2)
        dux_dy = self._diff_pad_last(ux, dim=1)
        dux_dx = self._diff_pad_last(ux, dim=2)
        a11 = 1.0 + duy_dy
        a12 = duy_dx
        a21 = dux_dy
        a22 = 1.0 + dux_dx
        detJ = a11 * a22 - a12 * a21
        return detJ

    def _detJ_3d(self, disp: torch.Tensor) -> torch.Tensor:
        uz, uy, ux = disp[:, 0], disp[:, 1], disp[:, 2]  # [B,D,H,W]
        duz_dz = self._diff_pad_last(uz, dim=1)
        duz_dy = self._diff_pad_last(uz, dim=2)
        duz_dx = self._diff_pad_last(uz, dim=3)
        duy_dz = self._diff_pad_last(uy, dim=1)
        duy_dy = self._diff_pad_last(uy, dim=2)
        duy_dx = self._diff_pad_last(uy, dim=3)
        dux_dz = self._diff_pad_last(ux, dim=1)
        dux_dy = self._diff_pad_last(ux, dim=2)
        dux_dx = self._diff_pad_last(ux, dim=3)
        a11 = 1.0 + duz_dz
        a12 = duz_dy
        a13 = duz_dx
        a21 = duy_dz
        a22 = 1.0 + duy_dy
        a23 = duy_dx
        a31 = dux_dz
        a32 = dux_dy
        a33 = 1.0 + dux_dx
        detJ = (
                a11 * (a22 * a33 - a23 * a32)
                - a12 * (a21 * a33 - a23 * a31)
                + a13 * (a21 * a32 - a22 * a31)
        )
        return detJ


class MagnitudeGradJacobianDeterminant(Metric):
    """
    Mean magnitude of the spatial gradient of the Jacobian determinant (per-batch mean).
    - 2D: disp [B,2,H,W]
    - 3D: disp [B,3,D,H,W]
    计算流程：
      1) detJ 同上；
      2) 对 detJ 在各空间维用前向差分求梯度分量；
      3) 取 L2 幅值，再在空间维上取均值，得到每样本一个标量；
      4) 本 metric 聚合为该 batch 的均值（标量）。
    """
    full_state_update = False

    def __init__(self, opt, dist_sync_on_step: bool = False):
        super().__init__(dist_sync_on_step=dist_sync_on_step)
        self.is_3d = opt.is_3d
        self.add_state("values", default=torch.tensor([], dtype=torch.float32), dist_reduce_fx="cat")

    @torch.no_grad()
    def update(self, displacement: torch.Tensor):
        displacement = displacement.float().to(self.device, non_blocking=True)
        if self.is_3d:
            if not (displacement.dim() == 5 and displacement.shape[1] == 3):
                raise ValueError(f"[MagGradJac] 3D 期望位移 [B,3,D,H,W]，得到 {tuple(displacement.shape)}")
            detJ = self._detJ_3d(displacement)  # [B,D,H,W]
            # 梯度分量：z,y,x
            gz = self._diff_pad_last(detJ, dim=1)
            gy = self._diff_pad_last(detJ, dim=2)
            gx = self._diff_pad_last(detJ, dim=3)
            grad_mag = torch.sqrt(gz.double().pow(2) + gy.double().pow(2) + gx.double().pow(2)).float()
        else:
            if not (displacement.dim() == 4 and displacement.shape[1] == 2):
                raise ValueError(f"[MagGradJac] 2D 期望位移 [B,2,H,W]，得到 {tuple(displacement.shape)}")
            detJ = self._detJ_2d(displacement)  # [B,H,W]
            gy = self._diff_pad_last(detJ, dim=1)
            gx = self._diff_pad_last(detJ, dim=2)
            grad_mag = torch.sqrt(gy.double().pow(2) + gx.double().pow(2)).float()

        # 每样本在空间维上平均 -> (B,)
        red_dims = tuple(range(1, grad_mag.ndim))
        per_sample = grad_mag.mean(dim=red_dims)  # (B,)
        batch_mean = per_sample.mean()  # 标量
        self.values = torch.cat([self.values, batch_mean.detach().reshape(1)])

    def compute(self) -> torch.Tensor:
        if self.values.numel() == 0:
            return torch.tensor(0.0, dtype=torch.float32, device=self.device)
        return self.values.mean()

    # ---------- internals ----------
    def _diff_pad_last(self, t: torch.Tensor, dim: int) -> torch.Tensor:
        sl_all = [slice(None)] * t.dim()
        sl_from = sl_all.copy()
        sl_from[dim] = slice(1, None)
        sl_to = sl_all.copy()
        sl_to[dim] = slice(0, -1)
        diff_main = t[tuple(sl_from)] - t[tuple(sl_to)]
        sl_last = sl_all.copy()
        sl_last[dim] = slice(-1, None)
        sl_prev = sl_all.copy()
        sl_prev[dim] = slice(-2, -1)
        last_diff = t[tuple(sl_last)] - t[tuple(sl_prev)]
        return torch.cat([diff_main, last_diff], dim=dim)

    def _detJ_2d(self, disp: torch.Tensor) -> torch.Tensor:
        uy, ux = disp[:, 0], disp[:, 1]
        duy_dy = self._diff_pad_last(uy, dim=1)
        duy_dx = self._diff_pad_last(uy, dim=2)
        dux_dy = self._diff_pad_last(ux, dim=1)
        dux_dx = self._diff_pad_last(ux, dim=2)
        a11 = 1.0 + duy_dy
        a12 = duy_dx
        a21 = dux_dy
        a22 = 1.0 + dux_dx
        detJ = a11 * a22 - a12 * a21
        return detJ

    def _detJ_3d(self, disp: torch.Tensor) -> torch.Tensor:
        uz, uy, ux = disp[:, 0], disp[:, 1], disp[:, 2]
        duz_dz = self._diff_pad_last(uz, dim=1)
        duz_dy = self._diff_pad_last(uz, dim=2)
        duz_dx = self._diff_pad_last(uz, dim=3)
        duy_dz = self._diff_pad_last(uy, dim=1)
        duy_dy = self._diff_pad_last(uy, dim=2)
        duy_dx = self._diff_pad_last(uy, dim=3)
        dux_dz = self._diff_pad_last(ux, dim=1)
        dux_dy = self._diff_pad_last(ux, dim=2)
        dux_dx = self._diff_pad_last(ux, dim=3)
        a11 = 1.0 + duz_dz
        a12 = duz_dy
        a13 = duz_dx
        a21 = duy_dz
        a22 = 1.0 + duy_dy
        a23 = duy_dx
        a31 = dux_dz
        a32 = dux_dy
        a33 = 1.0 + dux_dx
        detJ = (
                a11 * (a22 * a33 - a23 * a32)
                - a12 * (a21 * a33 - a23 * a31)
                + a13 * (a21 * a32 - a22 * a31)
        )
        return detJ
