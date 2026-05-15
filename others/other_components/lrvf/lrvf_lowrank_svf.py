# others/other_components/lrvf/lrvf_lowrank_svf.py
import math
import torch
from torch import nn
import torch.nn.functional as F


def _dct_lowfreq_matrix(n, k, device, dtype):
    i = torch.arange(n, device=device, dtype=dtype).view(n, 1)
    u = torch.arange(k, device=device, dtype=dtype).view(1, k)
    mat = torch.cos(math.pi * (i + 0.5) * u / float(n))
    mat[:, 0] *= 1.0 / math.sqrt(n)
    if k > 1:
        mat[:, 1:] *= math.sqrt(2.0 / n)
    return mat


class LowFreqBases3D(nn.Module):
    """
    Separable low-freq bases with learnable rotations R_*.
    Parameter names contain 'R' -> can be excluded from weight decay by name.
    """
    def __init__(self, k):
        super().__init__()
        self.k = int(k)
        self.R_d = nn.Parameter(torch.eye(self.k))
        self.R_h = nn.Parameter(torch.eye(self.k))
        self.R_w = nn.Parameter(torch.eye(self.k))
        self._cache = {}

    def _get_dct(self, n, axis, device, dtype):
        key = (int(n), str(axis), device.type, str(dtype))
        if key not in self._cache:
            self._cache[key] = _dct_lowfreq_matrix(int(n), self.k, device=device, dtype=dtype)
        return self._cache[key]

    def forward(self, D, H, W, device, dtype):
        Ad = self._get_dct(D, 'd', device, dtype) @ self.R_d
        Ah = self._get_dct(H, 'h', device, dtype) @ self.R_h
        Aw = self._get_dct(W, 'w', device, dtype) @ self.R_w
        return Ad, Ah, Aw


class LowRankReconstructor3D(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, core, Ad, Ah, Aw):
        return torch.einsum('bnrst,dr,hs,wt->bndhw', core, Ad, Ah, Aw)


class _Norm(nn.Module):
    def __init__(self, norm, ch):
        super().__init__()
        norm = (norm or 'instance').lower()
        if norm == 'none':
            self.n = nn.Identity()
        elif norm == 'batch':
            self.n = nn.BatchNorm3d(ch)
        elif norm == 'instance':
            self.n = nn.InstanceNorm3d(ch, affine=True)
        elif norm == 'group':
            g = 8
            if ch < g:
                g = 1
            self.n = nn.GroupNorm(g, ch)
        else:
            raise ValueError("Unknown norm: %s" % norm)

    def forward(self, x):
        return self.n(x)


class ConvAct3D(nn.Module):
    def __init__(self, in_ch, out_ch, norm='instance', k=3, s=1, p=1):
        super().__init__()
        self.c = nn.Conv3d(in_ch, out_ch, kernel_size=k, stride=s, padding=p)
        self.n = _Norm(norm, out_ch)
        self.a = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        return self.a(self.n(self.c(x)))


class ResBlock3D(nn.Module):
    def __init__(self, ch, norm='instance'):
        super().__init__()
        self.c1 = nn.Conv3d(ch, ch, kernel_size=3, padding=1)
        self.n1 = _Norm(norm, ch)
        self.a1 = nn.LeakyReLU(0.2, inplace=True)
        self.c2 = nn.Conv3d(ch, ch, kernel_size=3, padding=1)
        self.n2 = _Norm(norm, ch)

    def forward(self, x):
        y = self.a1(self.n1(self.c1(x)))
        y = self.n2(self.c2(y))
        return F.leaky_relu(x + y, negative_slope=0.2, inplace=True)


class CorePredictor3D(nn.Module):
    def __init__(self, in_ch, hidden_ch, rank, norm='instance', num_res_blocks=4):
        super().__init__()
        self.rank = (int(rank[0]), int(rank[1]), int(rank[2]))
        h = int(hidden_ch)
        nrb = int(num_res_blocks)
        if nrb < 1:
            nrb = 1

        self.stem = nn.Sequential(
            ConvAct3D(int(in_ch), h, norm, k=3, s=1, p=1),
            ConvAct3D(h, h, norm, k=3, s=1, p=1),
        )

        blocks = []
        for _ in range(nrb):
            blocks.append(ResBlock3D(h, norm))
        self.blocks = nn.Sequential(*blocks)

        self.bottleneck = nn.Sequential(
            ConvAct3D(h, h, norm, k=3, s=1, p=1),
            ConvAct3D(h, h, norm, k=1, s=1, p=0),
        )

        self.head = nn.Sequential(
            ConvAct3D(h, h, norm, k=3, s=1, p=1),
            ConvAct3D(h, h, norm, k=3, s=1, p=1),
            nn.Conv3d(h, 3, kernel_size=1, stride=1, padding=0),
        )

    def forward(self, x):
        y = self.stem(x)
        y = self.blocks(y)
        y = self.bottleneck(y)
        y = F.adaptive_avg_pool3d(y, output_size=self.rank)
        y = self.head(y)
        return y


class SVFIntegrator(nn.Module):
    def __init__(self, method, ss_init_max_disp, cache_base_grid: bool = False):
        super().__init__()
        self.method = str(method)
        self.ss_init_max_disp = float(ss_init_max_disp)

        self.cache_base_grid = bool(cache_base_grid)
        self._base_grid_cache = {}

    def _base_grid(self, B, D, H, W, device, dtype):
        # Cache a (1,D,H,W,3) base grid and expand to batch size.
        key = (device.type, getattr(device, 'index', None), str(dtype), int(D), int(H), int(W))
        if self.cache_base_grid and key in self._base_grid_cache:
            base = self._base_grid_cache[key]
        else:
            zs = torch.arange(D, device=device, dtype=dtype)
            ys = torch.arange(H, device=device, dtype=dtype)
            xs = torch.arange(W, device=device, dtype=dtype)
            zz, yy, xx = torch.meshgrid(zs, ys, xs, indexing='ij')
            base = torch.stack([xx, yy, zz], dim=-1).unsqueeze(0)  # (1,D,H,W,3)
            if self.cache_base_grid:
                self._base_grid_cache[key] = base
        return base.expand(B, D, H, W, 3)

    @staticmethod
    def _to_normalized(coords_xyz, D, H, W):
        x = coords_xyz[..., 0]
        y = coords_xyz[..., 1]
        z = coords_xyz[..., 2]
        x_n = 2.0 * (x + 0.5) / float(W) - 1.0
        y_n = 2.0 * (y + 0.5) / float(H) - 1.0
        z_n = 2.0 * (z + 0.5) / float(D) - 1.0
        return torch.stack([x_n, y_n, z_n], dim=-1)

    def warp_field(self, u, v):
        # u,v: (B,3,D,H,W)
        B, C, D, H, W = u.shape
        assert C == 3
        # NOTE: keep SVF warping in FP32 even under outer autocast (AMP)
        u_dtype = u.dtype
        with torch.cuda.amp.autocast(enabled=False):
            u_f = u.float()
            v_f = v.float()
            base = self._base_grid(B, D, H, W, device=u_f.device, dtype=u_f.dtype)  # (B,D,H,W,3)
            coords = base + v_f.permute(0, 2, 3, 4, 1)
            grid = self._to_normalized(coords, D, H, W)
            u_w = F.grid_sample(u_f, grid, mode='bilinear', padding_mode='border', align_corners=False)
        return u_w.to(u_dtype)

    def integrate_ss(self, v):
        """Scaling and squaring integration of a stationary velocity field.
        Runs in FP32 even when outer autocast (AMP) is enabled, for numerical stability.
        """
        v_dtype = v.dtype
        with torch.cuda.amp.autocast(enabled=False):
            v = v.float()
            B, C, D, H, W = v.shape
            assert C == 3
            vmax = float(v.abs().max().item()) if v.numel() > 0 else 0.0
            if vmax < 1e-8:
                u = v
            else:
                mmax = max(0, int(math.ceil(math.log2(vmax / self.ss_init_max_disp))))
                u = v / (2 ** mmax)
                for _ in range(mmax):
                    u = u + self.warp_field(u, u)
        return u.to(v_dtype)

    def forward(self, v):

        if self.method in ['ss', 'scaling_and_squaring', 's']:
            return self.integrate_ss(v)
        raise ValueError(f'Unknown SVF integrator method: {self.method}')

    # Compatibility shim: older code expects integrator.integrate(v, dt)
    # We treat dt as 1.0 (stationary velocity field); kept for API stability.
    def integrate(self, v, dt: float = 1.0):
        return self.forward(v)



class LowRankSVFScaleBlock3D(nn.Module):
    def __init__(self, in_ch, rank, bases_k, svf_integrator, svf_ss_init_max_disp,
                 hidden_ch=128, core_num_res_blocks=4, core_norm='instance', cache_base_grid: bool = False):
        super().__init__()
        self.rank = (int(rank[0]), int(rank[1]), int(rank[2]))
        self.bases_k = int(bases_k)

        self.bases = LowFreqBases3D(self.bases_k)
        self.core_pred = CorePredictor3D(
            int(in_ch),
            int(hidden_ch),
            self.rank,
            norm=core_norm,
            num_res_blocks=int(core_num_res_blocks),
        )
        self.recon = LowRankReconstructor3D()
        self.integrator = SVFIntegrator(svf_integrator, svf_ss_init_max_disp, cache_base_grid=cache_base_grid)

    def predict_velocity(self, x):
        core = self.core_pred(x)
        B, C, D, H, W = x.shape
        rD, rH, rW = self.rank
        if self.bases_k < max(rD, rH, rW):
            raise ValueError("bases_k=%d must be >= max(rank)=%d" % (self.bases_k, max(rD, rH, rW)))

        Ad, Ah, Aw = self.bases(D, H, W, device=x.device, dtype=x.dtype)
        Ad = Ad[:, :rD]
        Ah = Ah[:, :rH]
        Aw = Aw[:, :rW]

        vel = self.recon(core, Ad, Ah, Aw)
        return vel

    def integrate(self, vel):
        # keep signature consistent with lrvf usage
        return self.integrator.integrate(vel, 1.0)
