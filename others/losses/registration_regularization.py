import torch
import torch.nn.functional as F

from others.losses import CustomLoss

# ------------------------------------------------------------
# Utilities: discrete differential operators (voxel coordinates)
# Works for x: last-1 dim, y: last-2 dim, and z: last-3 dim (if 3D)
# Central differences with replicate padding; Laplacian: second diff sum
# ------------------------------------------------------------
def _is_3d(x: torch.Tensor) -> bool:
    # x: [B, C, H, W] or [B, C, D, H, W]
    return x.dim() == 5 and x.size(2) > 1


def _spatial_dims(x: torch.Tensor):
    # returns tuple of spatial dims indices (z?, y, x)
    if _is_3d(x):
        return (2, 3, 4)
    else:
        return (2, 3)


def _pad_replicate_1(x: torch.Tensor, dim: int):
    # F.pad expects pads in reverse order: [w0,w1,h0,h1,(d0,d1)]
    sdims = _spatial_dims(x)
    pads = []
    # build from last to first spatial dim
    for d in reversed(sdims):
        if d == dim:
            pads.extend([1, 1])
        else:
            pads.extend([0, 0])
    return F.pad(x, pads, mode='replicate')


def _central_diff(x: torch.Tensor, dim: int):
    # central difference: (f(x+1) - f(x-1)) / 2 with replicate at borders
    xpad = _pad_replicate_1(x, dim)
    # build slice indices
    slicer_plus = [slice(None)] * xpad.dim()
    slicer_minus = [slice(None)] * xpad.dim()
    slicer_plus[dim] = slice(2, None)
    slicer_minus[dim] = slice(None, -2)
    return 0.5 * (xpad[tuple(slicer_plus)] - xpad[tuple(slicer_minus)])


def _second_diff(x: torch.Tensor, dim: int):
    # second difference: f(x+1) - 2 f(x) + f(x-1) with replicate at borders
    xpad = _pad_replicate_1(x, dim)
    s_plus = [slice(None)] * xpad.dim()
    s_mid = [slice(None)] * xpad.dim()
    s_minus = [slice(None)] * xpad.dim()
    s_plus[dim] = slice(2, None)
    s_mid[dim] = slice(1, -1)
    s_minus[dim] = slice(None, -2)
    return xpad[tuple(s_plus)] - 2.0 * xpad[tuple(s_mid)] + xpad[tuple(s_minus)]


def _grad_components(v: torch.Tensor):
    """
    Returns tuple of first derivatives of each component along each axis.
    For 2D: (dx_vx, dy_vx, dx_vy, dy_vy)
    For 3D: (dx_vx, dy_vx, dz_vx, dx_vy, dy_vy, dz_vy, dx_vz, dy_vz, dz_vz)
    """
    assert v.dim() in (4, 5), "v must be [B,2,H,W] or [B,3,D,H,W]"
    B, C = v.shape[:2]
    sdims = _spatial_dims(v)
    if _is_3d(v):
        zdim, ydim, xdim = sdims
        vx, vy, vz = v[:, 0:1], v[:, 1:2], v[:, 2:3]
        dx_vx = _central_diff(vx, xdim)
        dy_vx = _central_diff(vx, ydim)
        dz_vx = _central_diff(vx, zdim)
        dx_vy = _central_diff(vy, xdim)
        dy_vy = _central_diff(vy, ydim)
        dz_vy = _central_diff(vy, zdim)
        dx_vz = _central_diff(vz, xdim)
        dy_vz = _central_diff(vz, ydim)
        dz_vz = _central_diff(vz, zdim)
        return dx_vx, dy_vx, dz_vx, dx_vy, dy_vy, dz_vy, dx_vz, dy_vz, dz_vz
    else:
        ydim, xdim = sdims
        vx, vy = v[:, 0:1], v[:, 1:2]
        dx_vx = _central_diff(vx, xdim)
        dy_vx = _central_diff(vx, ydim)
        dx_vy = _central_diff(vy, xdim)
        dy_vy = _central_diff(vy, ydim)
        return dx_vx, dy_vx, dx_vy, dy_vy


def _laplacian(v: torch.Tensor):
    # component-wise Laplacian with replicate padding
    sdims = _spatial_dims(v)
    lap = 0
    for d in sdims:
        lap = lap + _second_diff(v, d)
    return lap


def _divergence(v: torch.Tensor):
    # sum of D_i v_i
    if _is_3d(v):
        dx_vx, dy_vx, dz_vx, dx_vy, dy_vy, dz_vy, dx_vz, dy_vz, dz_vz = _grad_components(v)
        return dx_vx + dy_vy + dz_vz  # [B,1,D,H,W]
    else:
        dx_vx, dy_vx, dx_vy, dy_vy = _grad_components(v)
        return dx_vx + dy_vy  # [B,1,H,W]


def _curl(v: torch.Tensor):
    # 3D: (curl_x, curl_y, curl_z); 2D: scalar "z-component"
    if _is_3d(v):
        dx_vx, dy_vx, dz_vx, dx_vy, dy_vy, dz_vy, dx_vz, dy_vz, dz_vz = _grad_components(v)
        curl_x = dy_vz - dz_vy
        curl_y = dz_vx - dx_vz
        curl_z = dx_vy - dy_vx
        return torch.cat([curl_x, curl_y, curl_z], dim=1)  # [B,3,D,H,W]
    else:
        dx_vx, dy_vx, dx_vy, dy_vy = _grad_components(v)
        curl_z = dx_vy - dy_vx  # scalar out-of-plane
        return curl_z  # [B,1,H,W]


def _sym_grad(v: torch.Tensor):
    # symmetric part of grad(v): (∇v + (∇v)^T)/2
    if _is_3d(v):
        dx_vx, dy_vx, dz_vx, dx_vy, dy_vy, dz_vy, dx_vz, dy_vz, dz_vz = _grad_components(v)
        # diagonal
        exx = dx_vx
        eyy = dy_vy
        ezz = dz_vz
        # off-diagonal (averaged)
        exy = 0.5 * (dy_vx + dx_vy)
        eyz = 0.5 * (dz_vy + dy_vz)
        ezx = 0.5 * (dx_vz + dz_vx)
        return exx, eyy, ezz, exy, eyz, ezx  # 6 fields, each [B,1,D,H,W]
    else:
        dx_vx, dy_vx, dx_vy, dy_vy = _grad_components(v)
        exx = dx_vx
        eyy = dy_vy
        exy = 0.5 * (dy_vx + dx_vy)
        return exx, eyy, exy  # 3 fields, each [B,1,H,W]


# ------------------------------------------------------------
# 1) V-norm penalties (MSE/L2 and MAE/L1 on v)
# ------------------------------------------------------------
class VNormL2(CustomLoss):
    """ MSE on velocity magnitude: mean(||v||^2) """

    def forward(self, v: torch.Tensor):
        return (v ** 2).sum(dim=1, keepdim=True).mean()


class VNormL1(CustomLoss):
    """ MAE on velocity magnitude: mean(||v||_1) """

    def forward(self, v: torch.Tensor):
        return v.abs().sum(dim=1, keepdim=True).mean()


# ------------------------------------------------------------
# 2) H1 smoothing: sum of squared first derivatives of v
# ------------------------------------------------------------
class H1SmoothV(CustomLoss):
    """ H1 semi-norm on v: mean(||∇v||_F^2) """

    def forward(self, v: torch.Tensor):
        if _is_3d(v):
            dx_vx, dy_vx, dz_vx, dx_vy, dy_vy, dz_vy, dx_vz, dy_vz, dz_vz = _grad_components(v)
            s = (dx_vx ** 2 + dy_vx ** 2 + dz_vx ** 2 +
                 dx_vy ** 2 + dy_vy ** 2 + dz_vy ** 2 +
                 dx_vz ** 2 + dy_vz ** 2 + dz_vz ** 2)
        else:
            dx_vx, dy_vx, dx_vy, dy_vy = _grad_components(v)
            s = (dx_vx ** 2 + dy_vx ** 2 + dx_vy ** 2 + dy_vy ** 2)
        return s.mean()


# ------------------------------------------------------------
# 3) H2 / Bending energy: squared Laplacian (component-wise)
# ------------------------------------------------------------
class H2BendingV(CustomLoss):
    """ H2 (bending) on v: mean(||Δv||_2^2) """

    def forward(self, v: torch.Tensor):
        lap = _laplacian(v)  # same shape as v
        return (lap ** 2).sum(dim=1, keepdim=True).mean()


# ------------------------------------------------------------
# 4) Linear elastic "rate" energy on v: lambda*div^2 + 2*mu*||sym∇v||^2
# ------------------------------------------------------------
class LinearElasticV(CustomLoss):
    def __init__(self, lam: float = 1.0, mu: float = 1.0):
        super().__init__()
        self.lam = lam
        self.mu = mu

    def forward(self, v: torch.Tensor):
        div = _divergence(v)
        if _is_3d(v):
            exx, eyy, ezz, exy, eyz, ezx = _sym_grad(v)
            shear_sq = 2.0 * (exy ** 2 + eyz ** 2 + ezx ** 2)  # each off-diagonal counted twice in ||.||_F^2
            diag_sq = (exx ** 2 + eyy ** 2 + ezz ** 2)
            sym_sq = diag_sq + shear_sq
        else:
            exx, eyy, exy = _sym_grad(v)
            sym_sq = exx ** 2 + eyy ** 2 + 2.0 * (exy ** 2)
        energy = self.lam * (div ** 2) + 2.0 * self.mu * sym_sq
        return energy.mean()


# ------------------------------------------------------------
# 5) Divergence-only penalty (near-incompressibility for v)
# ------------------------------------------------------------
class DivergencePenaltyV(CustomLoss):
    def forward(self, v: torch.Tensor):
        div = _divergence(v)
        return (div ** 2).mean()


# ------------------------------------------------------------
# 6) Curl penalty (reduce local rotation in v)
# ------------------------------------------------------------
class CurlPenaltyV(CustomLoss):
    def forward(self, v: torch.Tensor):
        c = _curl(v)
        # c: [B,1,...] in 2D, [B,3,...] in 3D
        return (c ** 2).sum(dim=1, keepdim=True).mean()


# ------------------------------------------------------------
# 7) TV-L1 on velocity gradient (edge-preserving smoothing)
# ------------------------------------------------------------
class TVOnV(CustomLoss):
    """ Total variation on v: mean L1 of first derivatives """

    def forward(self, v: torch.Tensor):
        if _is_3d(v):
            dx_vx, dy_vx, dz_vx, dx_vy, dy_vy, dz_vy, dx_vz, dy_vz, dz_vz = _grad_components(v)
            tv = (dx_vx.abs() + dy_vx.abs() + dz_vx.abs() +
                  dx_vy.abs() + dy_vy.abs() + dz_vy.abs() +
                  dx_vz.abs() + dy_vz.abs() + dz_vz.abs())
        else:
            dx_vx, dy_vx, dx_vy, dy_vy = _grad_components(v)
            tv = (dx_vx.abs() + dy_vx.abs() + dx_vy.abs() + dy_vy.abs())
        return tv.mean()


# ------------------------------------------------------------
# 8) Sobolev/RKHS (H1) energy: alpha * ||v||^2 + beta * ||∇v||^2
#    A practical discretization of <Lv, v> with L = alpha I - beta Δ (after parts)
# ------------------------------------------------------------
class RKHS_H1_EnergyV(CustomLoss):
    def __init__(self, alpha: float = 1.0, beta: float = 1.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta

    def forward(self, v: torch.Tensor):
        l2 = (v ** 2).sum(dim=1, keepdim=True).mean()
        if _is_3d(v):
            dx_vx, dy_vx, dz_vx, dx_vy, dy_vy, dz_vy, dx_vz, dy_vz, dz_vz = _grad_components(v)
            h1 = (dx_vx ** 2 + dy_vx ** 2 + dz_vx ** 2 +
                  dx_vy ** 2 + dy_vy ** 2 + dz_vy ** 2 +
                  dx_vz ** 2 + dy_vz ** 2 + dz_vz ** 2).mean()
        else:
            dx_vx, dy_vx, dx_vy, dy_vy = _grad_components(v)
            h1 = (dx_vx ** 2 + dy_vx ** 2 + dx_vy ** 2 + dy_vy ** 2).mean()
        return self.alpha * l2 + self.beta * h1


SHORT_TO_LOSS_CLASS = {
    "l2": VNormL2,
    "l1": VNormL1,
    "h1": H1SmoothV,
    "h2": H2BendingV,
    "elas": LinearElasticV,
    "div": DivergencePenaltyV,
    "curl": CurlPenaltyV,
    "tv": TVOnV,
    "rkhs_h1": RKHS_H1_EnergyV,
}
