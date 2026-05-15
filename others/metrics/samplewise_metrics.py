# others/metrics/samplewise_metrics.py
from typing import Tuple
import torch
import torch.nn.functional as F
from torchmetrics import Metric


def _nonbatch_reduce_dims(x: torch.Tensor) -> Tuple[int, ...]:
    # 在除 batch(维0) 外的所有维度上归约；兼容 2D (N,C,H,W) 与 3D (N,C,D,H,W)
    return tuple(range(1, x.ndim))


def _require_2d3d(x: torch.Tensor, is_3d: bool, name: str):
    """根据 opt.is_3d 做最小化的维度检查，不改变计算路径。"""
    need = 3 if is_3d else 2  # 空间维数
    min_ndim = 1 + 1 + need  # N + C + spatial
    if x.ndim < min_ndim:
        raise ValueError(
            f"[{name}] expects {'3D' if is_3d else '2D'} tensors with at least {min_ndim} dims, "
            f"got shape={tuple(x.shape)}"
        )


class MSE(Metric):
    """
    每样本先在非 batch 维上归约得到 MSE_i (N,)，内部累计；
    compute() 返回“批平均标量”，与外层 .item() 完全兼容。
    """
    full_state_update: bool = False

    def __init__(self, opt=None, squared: bool = True, eps: float = 0.0, **kwargs):
        super().__init__(**kwargs)
        self.is_3d = bool(getattr(opt, "is_3d", False)) if opt is not None else False
        self.squared = squared
        self.eps = eps
        self.add_state("values", default=torch.tensor([], dtype=torch.float32), dist_reduce_fx="cat")

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        preds = preds.float()
        target = target.float()

        if preds.shape != target.shape:
            raise ValueError(f"[MSE] preds/target shape mismatch: {preds.shape} vs {target.shape}")
        _require_2d3d(preds, self.is_3d, "MSE")
        diff2 = (preds - target) ** 2
        mse_vec = diff2.mean(dim=_nonbatch_reduce_dims(diff2))  # (N,)
        if not self.squared:
            mse_vec = torch.sqrt(mse_vec + self.eps)
        self.values = torch.cat([self.values.to(mse_vec.device, mse_vec.dtype), mse_vec.detach()])

    def compute(self) -> torch.Tensor:
        if self.values.numel() == 0:
            return torch.tensor(0.0)
        return self.values.mean()


class MAE(Metric):
    full_state_update: bool = False

    def __init__(self, opt=None, **kwargs):
        super().__init__(**kwargs)
        self.is_3d = bool(getattr(opt, "is_3d", False)) if opt is not None else False
        self.add_state("values", default=torch.tensor([], dtype=torch.float32), dist_reduce_fx="cat")

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        preds = preds.float()
        target = target.float()

        if preds.shape != target.shape:
            raise ValueError(f"[MAE] preds/target shape mismatch: {preds.shape} vs {target.shape}")
        _require_2d3d(preds, self.is_3d, "MAE")
        mae_vec = (preds - target).abs().mean(dim=_nonbatch_reduce_dims(preds))  # (N,)
        self.values = torch.cat([self.values.to(mae_vec.device, mae_vec.dtype), mae_vec.detach()])

    def compute(self) -> torch.Tensor:
        if self.values.numel() == 0:
            return torch.tensor(0.0)
        return self.values.mean()


class RSE(Metric):
    """
    Relative Squared Error（每样本）:
        RSE_i = sum((y - yhat)^2) / sum((y - mean(y))^2)
    compute() 返回批平均标量
    """
    full_state_update: bool = False

    def __init__(self, opt=None, eps: float = 1e-12, **kwargs):
        super().__init__(**kwargs)
        self.is_3d = bool(getattr(opt, "is_3d", False)) if opt is not None else False
        self.eps = eps
        self.add_state("values", default=torch.tensor([], dtype=torch.float32), dist_reduce_fx="cat")

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        preds = preds.float()
        target = target.float()

        if preds.shape != target.shape:
            raise ValueError(f"[RSE] preds/target shape mismatch: {preds.shape} vs {target.shape}")
        _require_2d3d(preds, self.is_3d, "RSE")
        red = _nonbatch_reduce_dims(preds)
        y_mean = target.mean(dim=red, keepdim=True)
        sse = ((preds - target) ** 2).sum(dim=red)  # (N,)
        sst = ((target - y_mean) ** 2).sum(dim=red)  # (N,)
        rse_vec = sse / (sst + self.eps)
        self.values = torch.cat([self.values.to(rse_vec.device, rse_vec.dtype), rse_vec.detach()])

    def compute(self) -> torch.Tensor:
        if self.values.numel() == 0:
            return torch.tensor(0.0)
        return self.values.mean()


class NMSE(Metric):
    """
    Normalized MSE（每样本）:
        NMSE_i = mean((y - yhat)^2) / mean(y^2)
    compute() 返回批平均标量
    """
    full_state_update: bool = False

    def __init__(self, opt=None, eps: float = 1e-8, **kwargs):
        super().__init__(**kwargs)
        self.is_3d = bool(getattr(opt, "is_3d", False)) if opt is not None else False
        self.eps = eps
        self.add_state("values", default=torch.tensor([], dtype=torch.float32), dist_reduce_fx="cat")

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        preds = preds.float()
        target = target.float()
        if preds.shape != target.shape:
            raise ValueError(f"[NMSE] preds/target shape mismatch: {preds.shape} vs {target.shape}")

        need = 3 if self.is_3d else 2
        min_ndim = 1 + 1 + need
        if preds.ndim < min_ndim:
            raise ValueError(
                f"[NMSE] expects {'3D' if self.is_3d else '2D'} tensors with at least {min_ndim} dims, got {tuple(preds.shape)}"
            )

        red = tuple(range(1, preds.ndim))
        diff2_mean = (preds.double().sub(target.double()).pow(2).mean(dim=red)).float()  # (N,)
        y2_mean = (target.double().pow(2).mean(dim=red)).float()  # (N,)

        nmse_vec = diff2_mean / y2_mean.clamp_min(self.eps)  # (N,)
        self.values = torch.cat([self.values.to(nmse_vec.device, nmse_vec.dtype), nmse_vec.detach()])

    def compute(self) -> torch.Tensor:
        if self.values.numel() == 0:
            return torch.tensor(0.0)
        return self.values.mean()


class NMI(Metric):
    """
    基于强度直方图的 NMI（每样本）
    """
    full_state_update: bool = False

    def __init__(self, opt=None, bins: int = 64, eps: float = 1e-12, **kwargs):
        super().__init__(**kwargs)
        self.is_3d = bool(getattr(opt, "is_3d", False)) if opt is not None else False
        self.bins = int(bins)
        self.eps = eps
        self.add_state("values", default=torch.tensor([], dtype=torch.float32), dist_reduce_fx="cat")

    @torch.no_grad()
    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        preds = preds.float()
        target = target.float()

        if preds.shape != target.shape:
            raise ValueError(f"[NMI] preds/target shape mismatch: {preds.shape} vs {target.shape}")
        _require_2d3d(preds, self.is_3d, "NMI")

        N = preds.size(0)
        x = preds.reshape(N, -1)
        y = target.reshape(N, -1)

        out_vals = []
        for i in range(N):
            xi = x[i]
            yi = y[i]

            lo = torch.min(torch.min(xi), torch.min(yi))
            hi = torch.max(torch.max(xi), torch.max(yi))
            if not torch.isfinite(lo) or not torch.isfinite(hi) or (hi - lo) < self.eps:
                out_vals.append(torch.tensor(0.0, device=xi.device, dtype=xi.dtype))
                continue

            scale = (self.bins - 1) / (hi - lo + self.eps)
            xi_q = torch.clamp(((xi - lo) * scale).floor().long(), 0, self.bins - 1)
            yi_q = torch.clamp(((yi - lo) * scale).floor().long(), 0, self.bins - 1)

            idx = xi_q * self.bins + yi_q
            joint = torch.bincount(idx, minlength=self.bins * self.bins).float()
            joint = joint.view(self.bins, self.bins)
            joint_prob = joint / (joint.sum() + self.eps)

            px = joint_prob.sum(dim=1)
            py = joint_prob.sum(dim=0)

            Hx = -(px * (px + self.eps).log()).sum()
            Hy = -(py * (py + self.eps).log()).sum()
            Hxy = -(joint_prob * (joint_prob + self.eps).log()).sum()

            I = Hx + Hy - Hxy
            nmi = (2.0 * I) / (Hx + Hy + self.eps)
            out_vals.append(nmi)

        vals = torch.stack(out_vals)  # (N,)
        self.values = torch.cat([self.values.to(vals.device, vals.dtype), vals.detach()])

    def compute(self) -> torch.Tensor:
        if self.values.numel() == 0:
            return torch.tensor(0.0)
        return self.values.mean()


class SSIM(Metric):
    """
    Structural Similarity (SSIM)
    """
    full_state_update: bool = False

    def __init__(
        self,
        opt=None,
        data_range: float = 1.0,
        kernel_size: int = 11,
        sigma: float = None,
        k1: float = 0.01,
        k2: float = 0.03,
        padding_mode: str = "reflect",
        eps: float = 1e-12,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.is_3d = bool(getattr(opt, "is_3d", False)) if opt is not None else False
        self.data_range = float(data_range)
        self.kernel_size = int(kernel_size)
        assert self.kernel_size % 2 == 1 and self.kernel_size >= 3, "kernel_size must be odd and >=3"
        self.sigma = float(sigma) if sigma is not None else self.kernel_size / 5.0
        self.k1 = float(k1)
        self.k2 = float(k2)
        self.C1 = (self.k1 * self.data_range) ** 2
        self.C2 = (self.k2 * self.data_range) ** 2
        self.padding_mode = padding_mode
        self.eps = float(eps)

        self.add_state("values", default=torch.tensor([], dtype=torch.float32), dist_reduce_fx="cat")

        self._cached = {"C": None, "nd": None, "device": None, "dtype": None, "kernel": None, "pad": None}

    def _gaussian_1d(self, k: int, sigma: float, device, dtype):
        half = (k - 1) / 2.0
        x = torch.arange(-half, half + 1, device=device, dtype=dtype)
        g = torch.exp(-(x ** 2) / (2 * sigma * sigma))
        g = g / (g.sum() + self.eps)
        return g

    def _make_kernel(self, C: int, nd: int, device, dtype):
        g1d = self._gaussian_1d(self.kernel_size, self.sigma, device, dtype)
        if nd == 2:
            kernel2d = torch.outer(g1d, g1d)
            kernel2d = kernel2d / (kernel2d.sum() + self.eps)
            kernel = kernel2d[None, None, :, :].repeat(C, 1, 1, 1)
            pad = (self.kernel_size // 2, self.kernel_size // 2, self.kernel_size // 2, self.kernel_size // 2)
        elif nd == 3:
            k = self.kernel_size
            gz = g1d.view(k, 1, 1)
            gy = g1d.view(1, k, 1)
            gx = g1d.view(1, 1, k)
            kernel3d = gz * gy * gx
            kernel3d = kernel3d / (kernel3d.sum() + self.eps)
            kernel = kernel3d[None, None, :, :, :].repeat(C, 1, 1, 1, 1)
            pad = (
                self.kernel_size // 2,
                self.kernel_size // 2,
                self.kernel_size // 2,
                self.kernel_size // 2,
                self.kernel_size // 2,
                self.kernel_size // 2,
            )
        else:
            raise ValueError("SSIM only supports 2D or 3D inputs.")
        return kernel, pad

    def _prepare_kernel(self, x: torch.Tensor):
        nd = 3 if self.is_3d else 2
        C = x.shape[1]
        dev, dt = x.device, x.dtype
        need_rebuild = (
            self._cached["kernel"] is None
            or self._cached["C"] != C
            or self._cached["nd"] != nd
            or self._cached["device"] != dev
            or self._cached["dtype"] != dt
        )
        if need_rebuild:
            kernel, pad = self._make_kernel(C, nd, dev, dt)
            self._cached.update({"C": C, "nd": nd, "device": dev, "dtype": dt, "kernel": kernel, "pad": pad})

    def _pad(self, x: torch.Tensor):
        return F.pad(x, self._cached["pad"], mode=self.padding_mode)

    def _conv(self, x: torch.Tensor):
        nd = self._cached["nd"]
        kernel = self._cached["kernel"]
        groups = x.shape[1]
        if nd == 2:
            return F.conv2d(x, kernel, stride=1, padding=0, groups=groups)
        else:
            return F.conv3d(x, kernel, stride=1, padding=0, groups=groups)

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        x = preds.float()
        y = target.float()
        if x.shape != y.shape:
            raise ValueError(f"[SSIM] preds/target shape mismatch: {x.shape} vs {y.shape}")

        if self.is_3d:
            if x.ndim != 5:
                raise ValueError(f"[SSIM] expects 3D tensors [N,C,D,H,W], got {tuple(x.shape)}")
        else:
            if x.ndim != 4:
                raise ValueError(f"[SSIM] expects 2D tensors [N,C,H,W], got {tuple(x.shape)}")

        self._prepare_kernel(x)

        x_pad = self._pad(x)
        y_pad = self._pad(y)

        mu_x = self._conv(x_pad)
        mu_y = self._conv(y_pad)

        x2 = x_pad * x_pad
        y2 = y_pad * y_pad
        xy = x_pad * y_pad

        mu_x2 = mu_x * mu_x
        mu_y2 = mu_y * mu_y
        mu_xy = mu_x * mu_y

        sigma_x = self._conv(x2) - mu_x2
        sigma_y = self._conv(y2) - mu_y2
        sigma_xy = self._conv(xy) - mu_xy

        num = (2 * mu_xy + self.C1) * (2 * sigma_xy + self.C2)
        den = (mu_x2 + mu_y2 + self.C1) * (sigma_x + sigma_y + self.C2)
        ssim_map = num / (den + self.eps)

        red_dims = tuple(range(1, ssim_map.ndim))
        ssim_per_sample = ssim_map.mean(dim=red_dims)  # (N,)
        ssim_batch = ssim_per_sample.mean()

        self.values = torch.cat([self.values.to(ssim_batch.device, ssim_batch.dtype), ssim_batch.detach().reshape(1)])

    def compute(self) -> torch.Tensor:
        if self.values.numel() == 0:
            return torch.tensor(0.0)
        return self.values.mean()


class PSNR(Metric):
    """
    Peak Signal-to-Noise Ratio (PSNR)
    """
    full_state_update: bool = False

    def __init__(self, opt=None, data_range: float = 1.0, eps: float = 1e-12, **kwargs):
        super().__init__(**kwargs)
        self.is_3d = bool(getattr(opt, "is_3d", False)) if opt is not None else False
        self.data_range = float(data_range)
        self.eps = float(eps)
        self.add_state("values", default=torch.tensor([], dtype=torch.float32), dist_reduce_fx="cat")

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        preds = preds.float()
        target = target.float()

        if preds.shape != target.shape:
            raise ValueError(f"[PSNR] preds/target shape mismatch: {preds.shape} vs {target.shape}")

        need = 3 if self.is_3d else 2
        min_ndim = 1 + 1 + need
        if preds.ndim < min_ndim:
            raise ValueError(
                f"[PSNR] expects {'3D' if self.is_3d else '2D'} tensors with at least {min_ndim} dims, got {tuple(preds.shape)}"
            )

        reduce_dims = tuple(range(1, preds.ndim))
        mse_per_sample = (preds.double().sub(target.double()).pow(2).mean(dim=reduce_dims)).clamp_min(self.eps)  # (N,)

        numerator = (self.data_range ** 2)
        psnr_per_sample = 10.0 * torch.log10(
            torch.tensor(numerator, dtype=mse_per_sample.dtype, device=mse_per_sample.device) / mse_per_sample
        )
        psnr_batch = psnr_per_sample.float().mean()

        self.values = torch.cat([self.values.to(psnr_batch.device, psnr_batch.dtype), psnr_batch.detach().reshape(1)])

    def compute(self) -> torch.Tensor:
        if self.values.numel() == 0:
            return torch.tensor(0.0)
        return self.values.mean()


# ============================================================
# NCC / LNCC（只新增 opt.ncc_window_size；其余不新增 opt 字段）
# ============================================================
class NCC(Metric):
    """
    Sample-wise NCC / LNCC metric (larger is better).

    Supports:
      - global NCC            : ncc_window_size = None
      - isotropic LNCC        : ncc_window_size = int or (k,)
      - anisotropic LNCC      : ncc_window_size = (kH, kW) or (kD, kH, kW)
      - optional squaring     : opt.ncc_do_square
    """

    full_state_update = False

    def __init__(self, opt, eps=1e-4):
        super().__init__()

        self.window_size = getattr(opt, "ncc_window_size", None)
        self.do_square = getattr(opt, "ncc_do_square", False)
        self.eps = eps

        self.add_state("sum_ncc", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("num_samples", default=torch.tensor(0), dist_reduce_fx="sum")

    # --------------------------------------------------------------

    @torch.no_grad()
    def update(self, preds: torch.Tensor, target: torch.Tensor):
        """
        preds, target: (N, C, *spatial)
        """
        assert preds.shape == target.shape, "preds and target must have same shape"

        if self.window_size is None:
            ncc_vec = self._global_ncc(preds, target)
        else:
            ncc_vec = self._local_ncc(preds, target)

        # optional square (evaluation semantics)
        if self.do_square:
            ncc_vec = ncc_vec * ncc_vec

        self.sum_ncc += ncc_vec.sum()
        self.num_samples += ncc_vec.numel()

    def compute(self):
        return self.sum_ncc / (self.num_samples + 1e-8)

    # ==============================================================
    # internal implementations
    # ==============================================================

    def _global_ncc(self, x: torch.Tensor, y: torch.Tensor):
        """
        Standard global NCC (per sample).
        """
        dims = tuple(range(2, x.ndim))  # spatial dims

        mean_x = x.mean(dim=dims, keepdim=True)
        mean_y = y.mean(dim=dims, keepdim=True)

        vx = x - mean_x
        vy = y - mean_y

        num = torch.sum(vx * vy, dim=dims)
        den = torch.sqrt(
            torch.sum(vx * vx, dim=dims) *
            torch.sum(vy * vy, dim=dims) + self.eps
        )

        ncc = num / den
        # reduce channel dim if C > 1
        return ncc.mean(dim=1)

    # --------------------------------------------------------------

    def _parse_window(self, spatial_dims: int):
        """
        Parse ncc_window_size to a list of window sizes per spatial dim.
        """
        ws = self.window_size

        # int -> isotropic
        if isinstance(ws, int):
            win = [ws] * spatial_dims

        # list / tuple
        elif isinstance(ws, (list, tuple)):
            if len(ws) == 1:
                win = [ws[0]] * spatial_dims
            elif len(ws) == spatial_dims:
                win = list(ws)
            else:
                raise ValueError(
                    f"ncc_window_size has length {len(ws)}, "
                    f"but spatial dims = {spatial_dims}"
                )
        else:
            raise TypeError("ncc_window_size must be int, tuple, list, or None")

        # validate window
        for w in win:
            if not isinstance(w, int) or w <= 1 or w % 2 == 0:
                raise ValueError(
                    "Each window size must be an odd integer > 1"
                )

        return win

    # --------------------------------------------------------------

    def _local_ncc(self, x: torch.Tensor, y: torch.Tensor):
        """
        Local normalized cross-correlation (LNCC), per sample.
        """
        N, C = x.shape[:2]
        spatial_dims = x.ndim - 2

        win = self._parse_window(spatial_dims)

        pad = [w // 2 for w in win]
        pad = pad[::-1] * 2  # torch padding order

        conv_fn = {1: F.conv1d, 2: F.conv2d, 3: F.conv3d}[spatial_dims]

        kernel = torch.ones(
            (C, 1, *win),
            device=x.device,
            dtype=x.dtype
        )

        x2 = x * x
        y2 = y * y
        xy = x * y

        sum_x  = conv_fn(F.pad(x,  pad), kernel, groups=C)
        sum_y  = conv_fn(F.pad(y,  pad), kernel, groups=C)
        sum_x2 = conv_fn(F.pad(x2, pad), kernel, groups=C)
        sum_y2 = conv_fn(F.pad(y2, pad), kernel, groups=C)
        sum_xy = conv_fn(F.pad(xy, pad), kernel, groups=C)

        win_size = float(torch.prod(torch.tensor(win, device=x.device)))

        mean_x = sum_x / win_size
        mean_y = sum_y / win_size

        var_x = sum_x2 / win_size - mean_x * mean_x
        var_y = sum_y2 / win_size - mean_y * mean_y
        cov_xy = sum_xy / win_size - mean_x * mean_y

        var_x = torch.clamp(var_x, min=0.0)
        var_y = torch.clamp(var_y, min=0.0)

        lncc_map = cov_xy / torch.sqrt(var_x * var_y + self.eps)

        # mean over spatial + channel dims → per-sample
        dims = tuple(range(1, lncc_map.ndim))
        return lncc_map.mean(dim=dims)


# ============================================================
# LPIPS —— 不新增任何 opt 参数（只用 opt.is_3d），3D 按三轴切片平均
# ============================================================
class LPIPS(Metric):
    """
    LPIPS（每样本）：
      - 2D 输入: [N,C,H,W]，直接算
      - 3D 输入: [N,C,D,H,W]，沿 D/H/W 三轴切片算 LPIPS 并平均（x,y,z axes）

    通道与范围（固定口径，不读取 opt）：
      - 若 C=1 -> 复制到 3 通道；若 C>3 -> 取前 3 通道；C=2 等 -> 重复/截断到 3
      - 假设输入在 [0,1]，内部映射到 [-1,1]（LPIPS 常用输入）
    """
    full_state_update: bool = False

    def __init__(self, opt=None, **kwargs):
        super().__init__(**kwargs)
        self.is_3d = bool(getattr(opt, "is_3d", False)) if opt is not None else False
        self.add_state("values", default=torch.tensor([], dtype=torch.float32), dist_reduce_fx="cat")
        self._lpips_model = None
        self._model_device = None

    def _get_model(self, device: torch.device):
        if self._lpips_model is None:
            try:
                import lpips  # pip install lpips
            except Exception as e:
                raise ImportError("[LPIPS] failed to import 'lpips'. Please install it via: pip install lpips") from e

            m = lpips.LPIPS(net="alex")
            m.eval()
            m.requires_grad_(False)
            self._lpips_model = m

        if self._model_device != device:
            self._lpips_model = self._lpips_model.to(device)
            self._model_device = device
        return self._lpips_model

    def _to_lpips_input_2d(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,C,H,W]
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        elif x.shape[1] > 3:
            x = x[:, :3, ...]
        elif x.shape[1] != 3:
            x = x.repeat(1, 3 // x.shape[1] + 1, 1, 1)[:, :3, ...]

        # 固定：认为输入是 [0,1]，映射到 [-1,1]
        x = x * 2.0 - 1.0
        return x

    @torch.no_grad()
    def _forward_2d(self, model, x2d: torch.Tensor, y2d: torch.Tensor) -> torch.Tensor:
        # x2d,y2d: [B,C,H,W] -> return [B]
        x2d = self._to_lpips_input_2d(x2d.float())
        y2d = self._to_lpips_input_2d(y2d.float())
        d = model.forward(x2d, y2d)              # typically [B,1,1,1]
        d = d.reshape(d.shape[0], -1).mean(dim=1)  # [B]
        return d

    @torch.no_grad()
    def _axis_slice_mean_lpips(self, model, x3d: torch.Tensor, y3d: torch.Tensor, axis: int) -> torch.Tensor:
        """
        对指定轴切片计算 LPIPS 并对该轴所有切片平均，返回每样本 [N]。
        x3d,y3d: [N,C,D,H,W]
        axis: 2(D) / 3(H) / 4(W)
        """
        N, C, D, H, W = x3d.shape

        if axis == 2:
            # D 张 [N,C,H,W] -> [N*D,C,H,W]
            x2d = x3d.permute(0, 2, 1, 3, 4).contiguous().view(N * D, C, H, W)
            y2d = y3d.permute(0, 2, 1, 3, 4).contiguous().view(N * D, C, H, W)
            S = D
        elif axis == 3:
            # H 张 [N,C,D,W] -> [N*H,C,D,W]
            x2d = x3d.permute(0, 3, 1, 2, 4).contiguous().view(N * H, C, D, W)
            y2d = y3d.permute(0, 3, 1, 2, 4).contiguous().view(N * H, C, D, W)
            S = H
        elif axis == 4:
            # W 张 [N,C,D,H] -> [N*W,C,D,H]
            x2d = x3d.permute(0, 4, 1, 2, 3).contiguous().view(N * W, C, D, H)
            y2d = y3d.permute(0, 4, 1, 2, 3).contiguous().view(N * W, C, D, H)
            S = W
        else:
            raise ValueError(f"[LPIPS] invalid axis={axis}, expected 2/3/4 for D/H/W.")

        d = self._forward_2d(model, x2d, y2d)  # [N*S]
        d = d.view(N, S).mean(dim=1)           # [N]
        return d

    @torch.no_grad()
    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        preds = preds.float()
        target = target.float()

        if preds.shape != target.shape:
            raise ValueError(f"[LPIPS] preds/target shape mismatch: {preds.shape} vs {target.shape}")

        model = self._get_model(preds.device)

        if not self.is_3d:
            # 2D: [N,C,H,W]
            if preds.ndim != 4:
                raise ValueError(f"[LPIPS] expects 2D tensors [N,C,H,W] when opt.is_3d=False, got {tuple(preds.shape)}")
            d = self._forward_2d(model, preds, target)  # [N]
            self.values = torch.cat([self.values.to(d.device, d.dtype), d.detach()])
            return

        # 3D: [N,C,D,H,W] -> average across slices along x/y/z axes
        if preds.ndim != 5:
            raise ValueError(f"[LPIPS] expects 3D tensors [N,C,D,H,W] when opt.is_3d=True, got {tuple(preds.shape)}")

        d_D = self._axis_slice_mean_lpips(model, preds, target, axis=2)  # [N]
        d_H = self._axis_slice_mean_lpips(model, preds, target, axis=3)  # [N]
        d_W = self._axis_slice_mean_lpips(model, preds, target, axis=4)  # [N]
        d = (d_D + d_H + d_W) / 3.0                                     # [N]

        self.values = torch.cat([self.values.to(d.device, d.dtype), d.detach()])

    def compute(self) -> torch.Tensor:
        if self.values.numel() == 0:
            return torch.tensor(0.0)
        return self.values.mean()


# ============================================================
# FID / FVD
#   - 不新增 opt 字段：仅从 opt 读取 is_3d（不影响 FID/FVD 的输入检查）
#   - 与现有 MyMetrics 的“逐 batch 采样、计算 std”逻辑兼容：
#       MyMetrics(require_std=True) 会在每次 update 后取一次 compute() 的标量并 reset()
#       因此这里实现为“可流式累计”的 TM 指标包装器即可。
# ============================================================

def _to_3ch_2d(x: torch.Tensor) -> torch.Tensor:
    """将 2D 图像张量变成 [N,3,H,W]（不引入新 opt 约束）。
    - 若 C=1 -> 复制到 3
    - 若 C>3 -> 截断到前 3
    - 若 C=2 等 -> repeat 再截断到 3
    """
    if x.ndim != 4:
        raise ValueError(f"[_to_3ch_2d] expects [N,C,H,W], got {tuple(x.shape)}")
    if x.shape[1] == 3:
        return x
    if x.shape[1] == 1:
        return x.repeat(1, 3, 1, 1)
    if x.shape[1] > 3:
        return x[:, :3, ...]
    # C=2 or others
    return x.repeat(1, 3 // x.shape[1] + 1, 1, 1)[:, :3, ...]


def _to_3ch_video(x: torch.Tensor) -> torch.Tensor:
    """将视频张量变成 [N,T,3,H,W]。
    支持输入：
      - [N,T,C,H,W]
      - [N,C,T,H,W] （自动探测并转置）
    """
    if x.ndim != 5:
        raise ValueError(f"[_to_3ch_video] expects 5D video tensor, got {tuple(x.shape)}")

    # 尝试判断通道维：优先认为 C 在 dim=2（[N,T,C,H,W]）
    if x.shape[2] in (1, 2, 3) or x.shape[2] > 3:
        # [N,T,C,H,W]
        x_ntchw = x
    elif x.shape[1] in (1, 2, 3) or x.shape[1] > 3:
        # [N,C,T,H,W] -> [N,T,C,H,W]
        x_ntchw = x.permute(0, 2, 1, 3, 4).contiguous()
    else:
        # 兜底：按 [N,T,C,H,W] 处理
        x_ntchw = x

    N, T, C, H, W = x_ntchw.shape
    x2d = x_ntchw.view(N * T, C, H, W)
    x2d = _to_3ch_2d(x2d)
    x_ntchw = x2d.view(N, T, 3, H, W)
    return x_ntchw


class FID(Metric):
    """Fréchet Inception Distance (FID)

    设计目标：
      - 与当前 MyMetrics(require_std=True) 的统计方式兼容（每 batch compute + reset）。
      - 不在本文件引入新的 opt 字段；仅保持与其它指标一致的 opt 入口。

    输入约定（最小假设）：
      - preds/target: [N,C,H,W]
      - 值域：支持 float（自动 clamp 到 [0,1]）或 uint8（0~255）
      - 若 C != 3，会按 _to_3ch_2d 规则处理。

    依赖：
      - torchmetrics.image.fid.FrechetInceptionDistance
    """
    full_state_update: bool = False

    def __init__(self, opt=None, feature: int = 2048, normalize: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.is_3d = bool(getattr(opt, "is_3d", False)) if opt is not None else False  # 不用于检查，仅保持口径一致

        try:
            from torchmetrics.image.fid import FrechetInceptionDistance
        except Exception as e:
            raise ImportError(
                "[FID] torchmetrics.image.fid.FrechetInceptionDistance is required. "
                "Please install/upgrade torchmetrics (and torchvision)."
            ) from e

        # normalize=True -> 允许 float [0,1] 输入；否则需要 uint8
        self._fid = FrechetInceptionDistance(feature=feature, normalize=normalize)

    @torch.no_grad()
    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        x = preds
        y = target
        if x.shape != y.shape:
            raise ValueError(f"[FID] preds/target shape mismatch: {x.shape} vs {y.shape}")
        if x.ndim != 4:
            raise ValueError(f"[FID] expects 2D image tensors [N,C,H,W], got {tuple(x.shape)}")

        x = _to_3ch_2d(x)
        y = _to_3ch_2d(y)

        # torchmetrics FID: normalize=True 时，float 需要在 [0,1]
        if x.dtype.is_floating_point:
            x = x.float().clamp(0.0, 1.0)
        if y.dtype.is_floating_point:
            y = y.float().clamp(0.0, 1.0)

        # 兼容不同 torchmetrics 版本的 update 签名
        try:
            self._fid.update(x, real=False)
            self._fid.update(y, real=True)
        except TypeError:
            self._fid.update(x, False)
            self._fid.update(y, True)

    def compute(self) -> torch.Tensor:
        return self._fid.compute()

    def reset(self) -> None:
        super().reset()
        self._fid.reset()


class FVD(Metric):
    """Fréchet Video Distance (FVD)

    输入约定（最小假设）：
      - preds/target:
          * [N,T,C,H,W] 或 [N,C,T,H,W]
      - 值域：支持 float（自动 clamp 到 [0,1]）或 uint8（0~255）
      - 若 C != 3，会按 _to_3ch_video 规则处理成 [N,T,3,H,W]

    依赖：
      - torchmetrics.video.fvd.FrechetVideoDistance（不同 torchmetrics 版本模块路径可能不同）
    """
    full_state_update: bool = False

    def __init__(self, opt=None, feature: int = 2048, normalize: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.is_3d = bool(getattr(opt, "is_3d", False)) if opt is not None else False  # 不用于检查，仅保持口径一致

        FrechetVideoDistance = None
        last_err = None

        # torchmetrics 不同版本可能在 torchmetrics.video 或 torchmetrics.video.fvd 下
        for mod_path in (
            "torchmetrics.video.fvd",
            "torchmetrics.video",
        ):
            try:
                m = __import__(mod_path, fromlist=["FrechetVideoDistance"])
                FrechetVideoDistance = getattr(m, "FrechetVideoDistance", None)
                if FrechetVideoDistance is not None:
                    break
            except Exception as e:
                last_err = e

        if FrechetVideoDistance is None:
            raise ImportError(
                "[FVD] torchmetrics FrechetVideoDistance is required but was not found. "
                "Please install/upgrade torchmetrics (and torchvision) to a version that provides FVD."
            ) from last_err

        # normalize=True -> 允许 float [0,1] 输入；否则需要 uint8
        self._fvd = FrechetVideoDistance(feature=feature, normalize=normalize)

    @torch.no_grad()
    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        x = preds
        y = target
        if x.shape != y.shape:
            raise ValueError(f"[FVD] preds/target shape mismatch: {x.shape} vs {y.shape}")
        if x.ndim != 5:
            raise ValueError(f"[FVD] expects video tensors [N,T,C,H,W] or [N,C,T,H,W], got {tuple(x.shape)}")

        x = _to_3ch_video(x)
        y = _to_3ch_video(y)

        if x.dtype.is_floating_point:
            x = x.float().clamp(0.0, 1.0)
        if y.dtype.is_floating_point:
            y = y.float().clamp(0.0, 1.0)

        try:
            self._fvd.update(x, real=False)
            self._fvd.update(y, real=True)
        except TypeError:
            self._fvd.update(x, False)
            self._fvd.update(y, True)

    def compute(self) -> torch.Tensor:
        return self._fvd.compute()

    def reset(self) -> None:
        super().reset()
        self._fvd.reset()
