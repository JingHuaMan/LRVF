import torch
import torch.nn.functional as F

from others.losses import CustomLoss


# ---------------- 公用工具 ----------------
def _maybe_swap(x: torch.Tensor, y: torch.Tensor, swap_xy: bool):
    return (y, x) if swap_xy else (x, y)


def _normalize_window_size(ksize, is_3d: bool):
    """
    Normalize window size to a tuple:
      - 3D: (kD, kH, kW)
      - 2D: (kH, kW)

    Accept:
      - int
      - list/tuple of length 3 (3D) or 2 (2D)
    """
    if ksize is None:
        return None

    if isinstance(ksize, int):
        if is_3d:
            k = (ksize, ksize, ksize)
        else:
            k = (ksize, ksize)
    elif isinstance(ksize, (list, tuple)):
        k = tuple(int(x) for x in ksize)
        if is_3d:
            if len(k) != 3:
                raise ValueError(f"3D window_size must be int or (kD,kH,kW), got {ksize}")
        else:
            if len(k) != 2:
                raise ValueError(f"2D window_size must be int or (kH,kW), got {ksize}")
    else:
        raise TypeError(f"window_size must be int or list/tuple, got {type(ksize)}")

    # Validate each dimension: odd and > 1
    for ki in k:
        if ki <= 1 or (ki % 2) == 0:
            raise ValueError(f"Each window dimension must be odd and > 1, got {k}")

    return k


def _local_sums(x, ksize, is_3d):
    # x is expected to be:
    #   - 2D: (N, C, H, W)
    #   - 3D: (N, C, D, H, W)
    if is_3d:
        assert x.dim() == 5, f"3D NCC expects NCDHW (5D), got {tuple(x.shape)}"
    else:
        assert x.dim() == 4, f"2D NCC expects NCHW (4D), got {tuple(x.shape)}"

    # Normalize ksize (int or seq) -> tuple
    k = _normalize_window_size(ksize, is_3d=is_3d)
    assert k is not None, "Internal error: ksize should not be None in _local_sums"

    # Channel dimension is always dim=1 for channels-first tensors.
    C = x.size(1)

    # padding per dim
    pad = tuple(ki // 2 for ki in k)

    # grouped conv is safest with contiguous memory (esp. after slicing/permute upstream)
    x = x.contiguous()

    if is_3d:
        kD, kH, kW = k
        kernel = torch.ones((C, 1, kD, kH, kW), device=x.device, dtype=x.dtype)
        sum_x = F.conv3d(x, kernel, stride=1, padding=pad, groups=C)
        sum_x2 = F.conv3d(x * x, kernel, stride=1, padding=pad, groups=C)
        num = float(kD * kH * kW)
    else:
        kH, kW = k
        kernel = torch.ones((C, 1, kH, kW), device=x.device, dtype=x.dtype)
        sum_x = F.conv2d(x, kernel, stride=1, padding=pad, groups=C)
        sum_x2 = F.conv2d(x * x, kernel, stride=1, padding=pad, groups=C)
        num = float(kH * kW)

    return sum_x, sum_x2, num


# ---------------- 基础损失 ----------------
class MSELoss:
    """
    均方误差损失 (Mean Squared Error).
    """
    def __init__(self, reduction: str = 'mean', swap_xy: bool = False):
        self.reduction = reduction
        self.swap_xy = swap_xy

    def __call__(self,
                 moving_warped: torch.Tensor,
                 fixed: torch.Tensor,
                 reduction: str = None,
                 swap_xy: bool = None):
        x, y = _maybe_swap(moving_warped, fixed, self.swap_xy if swap_xy is None else swap_xy)
        assert x.shape == y.shape, f"shape mismatch: {x.shape} vs {y.shape}"

        red = self.reduction if reduction is None else reduction
        loss = (x - y) ** 2
        if red == 'mean':
            return loss.mean()
        elif red == 'sum':
            return loss.sum()
        elif red == 'none':
            # return per-sample loss (N,)
            return loss.view(loss.size(0), -1).mean(dim=1)
        else:
            raise ValueError(f"Unknown reduction: {red}")


class NCCLoss:
    """
    Normalized Cross Correlation (NCC) loss.
    取负号作为 loss，最大化 NCC 等价于最小化 loss。
    """

    def __init__(self,
                 is_3d: bool,
                 window_size: int = 9,
                 eps: float = 1e-4,
                 reduction: str = 'mean',
                 swap_xy: bool = False):
        self.is_3d = is_3d
        self.window_size = window_size  # now can be int or (kD,kH,kW)/(kH,kW)
        self.eps = eps
        self.reduction = reduction
        self.swap_xy = swap_xy

    def __call__(self,
                 moving_warped: torch.Tensor,
                 fixed: torch.Tensor,
                 window_size: int = None,   # keep API name; now accepts int or list/tuple too
                 eps: float = None,
                 reduction: str = None,
                 swap_xy: bool = None):
        x, y = _maybe_swap(moving_warped, fixed, self.swap_xy if swap_xy is None else swap_xy)
        assert x.shape == y.shape, f"shape mismatch: {x.shape} vs {y.shape}"

        k_raw = self.window_size if window_size is None else window_size
        eps = self.eps if eps is None else eps
        red = self.reduction if reduction is None else reduction

        # global NCC
        if k_raw is None:
            x_flat = x.view(x.size(0), -1)
            y_flat = y.view(y.size(0), -1)

            x_mean = x_flat.mean(dim=1, keepdim=True)
            y_mean = y_flat.mean(dim=1, keepdim=True)

            x0 = x_flat - x_mean
            y0 = y_flat - y_mean

            cxy = (x0 * y0).mean(dim=1)
            vx = (x0 ** 2).mean(dim=1)
            vy = (y0 ** 2).mean(dim=1)
            ncc = cxy / (torch.sqrt(vx * vy + eps))
            loss = -ncc  # (N,)
        else:
            # local NCC (supports anisotropic window)
            k = _normalize_window_size(k_raw, is_3d=self.is_3d)

            sx, sx2, num = _local_sums(x, k, self.is_3d)
            sy, sy2, _ = _local_sums(y, k, self.is_3d)
            sxy, _, _ = _local_sums(x * y, k, self.is_3d)

            ux = sx / num
            uy = sy / num

            cxy = sxy - uy * sx - ux * sy + ux * uy * num
            vx = sx2 - 2 * ux * sx + ux ** 2 * num
            vy = sy2 - 2 * uy * sy + uy ** 2 * num

            vx = torch.clamp_min(vx, 0.)
            vy = torch.clamp_min(vy, 0.)

            ncc = cxy / (torch.sqrt(vx * vy + eps))
            loss = -ncc  # (N,C, ...)

            # per-sample loss
            loss = loss.view(loss.size(0), -1).mean(dim=1)  # (N,)

        if red == 'mean':
            return loss.mean()
        elif red == 'sum':
            return loss.sum()
        elif red == 'none':
            return loss
        else:
            raise ValueError(f"Unknown reduction: {red}")


class NMILoss:
    """
    Normalized Mutual Information (NMI) loss.
    """

    def __init__(self,
                 nbins: int = 64,
                 sigma: float = 0.1,
                 eps: float = 1e-8,
                 reduction: str = 'mean',
                 swap_xy: bool = False):
        self.nbins = nbins
        self.sigma = sigma
        self.eps = eps
        self.reduction = reduction
        self.swap_xy = swap_xy

    def __call__(self,
                 moving_warped: torch.Tensor,
                 fixed: torch.Tensor,
                 nbins: int = None,
                 sigma: float = None,
                 eps: float = None,
                 reduction: str = None,
                 swap_xy: bool = None):
        x, y = _maybe_swap(moving_warped, fixed, self.swap_xy if swap_xy is None else swap_xy)
        assert x.shape == y.shape, f"shape mismatch: {x.shape} vs {y.shape}"

        nbins = self.nbins if nbins is None else nbins
        sigma = self.sigma if sigma is None else sigma
        eps = self.eps if eps is None else eps
        red = self.reduction if reduction is None else reduction

        x_flat = x.view(x.size(0), -1)
        y_flat = y.view(y.size(0), -1)

        x_min, x_max = x_flat.min(dim=1, keepdim=True)[0], x_flat.max(dim=1, keepdim=True)[0]
        y_min, y_max = y_flat.min(dim=1, keepdim=True)[0], y_flat.max(dim=1, keepdim=True)[0]

        # normalize to [0, 1]
        x_n = (x_flat - x_min) / (x_max - x_min + eps)
        y_n = (y_flat - y_min) / (y_max - y_min + eps)

        # bin centers
        bins = torch.linspace(0., 1., nbins, device=x.device, dtype=x.dtype).view(1, 1, nbins)

        # soft assignment
        x_n = x_n.unsqueeze(-1)  # (N, M, 1)
        y_n = y_n.unsqueeze(-1)  # (N, M, 1)

        px = torch.exp(-0.5 * ((x_n - bins) / sigma) ** 2)
        py = torch.exp(-0.5 * ((y_n - bins) / sigma) ** 2)

        px = px / (px.sum(dim=2, keepdim=True) + eps)
        py = py / (py.sum(dim=2, keepdim=True) + eps)

        # joint histogram
        pxy = torch.bmm(px.transpose(1, 2), py)  # (N, nbins, nbins)
        pxy = pxy / (pxy.sum(dim=(1, 2), keepdim=True) + eps)

        px_m = pxy.sum(dim=2)
        py_m = pxy.sum(dim=1)

        # entropies
        Hx = -(px_m * torch.log(px_m + eps)).sum(dim=1)
        Hy = -(py_m * torch.log(py_m + eps)).sum(dim=1)
        Hxy = -(pxy * torch.log(pxy + eps)).sum(dim=(1, 2))

        nmi = (Hx + Hy) / (Hxy + eps)
        loss = -nmi

        if red == 'mean':
            return loss.mean()
        elif red == 'sum':
            return loss.sum()
        elif red == 'none':
            return loss
        else:
            raise ValueError(f"Unknown reduction: {red}")


# ---------------- 监督损失（按你的需求改这里） ----------------
class GradientLoss(CustomLoss):
    """
    支持两种调用方式（不破坏旧 API）：
      1) forward(flow): 旧行为（flow 平滑正则），用于兼容历史代码
      2) forward(moving_warped, fixed): 新行为（监督梯度距离），按你的预期
    """
    def __init__(self, is_3d: bool, reduction: str = 'mean'):
        super().__init__()
        self.is_3d = is_3d
        self.reduction = reduction

    def _reduce(self, x: torch.Tensor):
        if self.reduction == 'mean':
            return x.mean()
        elif self.reduction == 'sum':
            return x.sum()
        elif self.reduction == 'none':
            return x.view(x.size(0), -1).mean(dim=1)
        else:
            raise ValueError(f"Unknown reduction: {self.reduction}")

    def _image_grads(self, img: torch.Tensor):
        if self.is_3d:
            assert img.dim() == 5, f"GradientLoss(is_3d=True) expects NCDHW, got {tuple(img.shape)}"
            gd = img[:, :, 1:, :, :] - img[:, :, :-1, :, :]
            gh = img[:, :, :, 1:, :] - img[:, :, :, :-1, :]
            gw = img[:, :, :, :, 1:] - img[:, :, :, :, :-1]
            return [gd, gh, gw]
        else:
            assert img.dim() == 4, f"GradientLoss(is_3d=False) expects NCHW, got {tuple(img.shape)}"
            gh = img[:, :, 1:, :] - img[:, :, :-1, :]
            gw = img[:, :, :, 1:] - img[:, :, :, :-1]
            return [gh, gw]

    def forward(self, *args, **kwargs):
        # new supervised usage: forward(moving_warped, fixed)
        if len(args) == 2 and isinstance(args[0], torch.Tensor) and isinstance(args[1], torch.Tensor):
            moving_warped, fixed = args
            assert moving_warped.shape == fixed.shape, f"shape mismatch: {moving_warped.shape} vs {fixed.shape}"

            gx = self._image_grads(moving_warped.contiguous())
            gy = self._image_grads(fixed.contiguous())

            diffs = []
            for a, b in zip(gx, gy):
                diffs.append((a - b).abs().mean(dim=tuple(range(2, a.dim()))))  # (N,C)
            diff = sum(diffs) / float(len(diffs))  # (N,C)

            per_sample = diff.mean(dim=1)  # (N,)
            return self._reduce(per_sample)

        # old flow regularizer usage: forward(flow)
        if len(args) == 1 and isinstance(args[0], torch.Tensor):
            flow = args[0]
            if self.is_3d:
                assert flow.dim() == 5, f"GradientLoss(is_3d=True) expects NCDHW, got {tuple(flow.shape)}"
                dx = torch.abs(flow[:, :, :, 1:, :] - flow[:, :, :, :-1, :])
                dy = torch.abs(flow[:, :, :, :, 1:] - flow[:, :, :, :, :-1])
                dz = torch.abs(flow[:, :, 1:, :, :] - flow[:, :, :-1, :, :])
                val = dx.mean() + dy.mean() + dz.mean()
                return val if self.reduction != 'none' else flow.new_zeros((flow.size(0),))
            else:
                assert flow.dim() == 4, f"GradientLoss(is_3d=False) expects NCHW, got {tuple(flow.shape)}"
                dx = torch.abs(flow[:, :, 1:, :] - flow[:, :, :-1, :])
                dy = torch.abs(flow[:, :, :, 1:] - flow[:, :, :, :-1])
                val = dx.mean() + dy.mean()
                return val if self.reduction != 'none' else flow.new_zeros((flow.size(0),))

        raise TypeError("GradientLoss.forward expects either (flow) or (moving_warped, fixed).")


class LaplacianLoss(CustomLoss):
    def __init__(self, is_3d: bool, reduction: str = 'mean', swap_xy: bool = False):
        super().__init__()
        self.is_3d = is_3d
        self.reduction = reduction
        self.swap_xy = swap_xy

    def _reduce(self, x: torch.Tensor):
        if self.reduction == 'mean':
            return x.mean()
        elif self.reduction == 'sum':
            return x.sum()
        elif self.reduction == 'none':
            return x.view(x.size(0), -1).mean(dim=1)
        else:
            raise ValueError(f"Unknown reduction: {self.reduction}")

    def _laplacian_2d(self, img: torch.Tensor):
        kernel = torch.tensor([[0, 1, 0],
                               [1, -4, 1],
                               [0, 1, 0]], device=img.device, dtype=img.dtype).view(1, 1, 3, 3)
        kernel = kernel.repeat(img.size(1), 1, 1, 1)
        return F.conv2d(img, kernel, padding=1, groups=img.size(1))

    def _laplacian_3d(self, img: torch.Tensor):
        kernel = torch.zeros((3, 3, 3), device=img.device, dtype=img.dtype)
        kernel[1, 1, 1] = -6
        kernel[0, 1, 1] = 1
        kernel[2, 1, 1] = 1
        kernel[1, 0, 1] = 1
        kernel[1, 2, 1] = 1
        kernel[1, 1, 0] = 1
        kernel[1, 1, 2] = 1
        kernel = kernel.view(1, 1, 3, 3, 3).repeat(img.size(1), 1, 1, 1, 1)
        return F.conv3d(img, kernel, padding=1, groups=img.size(1))

    def forward(self, moving_warped: torch.Tensor, fixed: torch.Tensor, swap_xy: bool = None):
        x, y = _maybe_swap(moving_warped, fixed, self.swap_xy if swap_xy is None else swap_xy)
        assert x.shape == y.shape, f"shape mismatch: {x.shape} vs {y.shape}"

        x = x.contiguous()
        y = y.contiguous()

        if self.is_3d:
            assert x.dim() == 5, f"LaplacianLoss(is_3d=True) expects NCDHW, got {tuple(x.shape)}"
            lap_x = self._laplacian_3d(x)
            lap_y = self._laplacian_3d(y)
        else:
            assert x.dim() == 4, f"LaplacianLoss(is_3d=False) expects NCHW, got {tuple(x.shape)}"
            lap_x = self._laplacian_2d(x)
            lap_y = self._laplacian_2d(y)

        diff = (lap_x - lap_y).abs()
        per_sample = diff.view(diff.size(0), -1).mean(dim=1)  # (N,)
        return self._reduce(per_sample)


SHORT_TO_LOSS_CLASS = {
    'mse': MSELoss,
    'ncc': NCCLoss,
    'nmi': NMILoss,
    'gradient': GradientLoss,
    'laplacian': LaplacianLoss,
}
