# others/other_components/lrvf/lrvf_utils.py
import torch.nn.functional as F


def downsample_like(x, factor):
    # x: (B,C,D,H,W)
    factor = int(factor)
    if factor == 1:
        return x
    D, H, W = x.shape[-3:]
    newD = max(1, D // factor)
    newH = max(1, H // factor)
    newW = max(1, W // factor)
    return F.interpolate(x, size=(newD, newH, newW), mode='trilinear', align_corners=False)


def upsample_displacement_like(disp, ref):
    # disp/ref: (B,3,D,H,W); displacement is in pixel units (x,y,z)
    if disp.shape[-3:] == ref.shape[-3:]:
        return disp

    d0, h0, w0 = disp.shape[-3:]
    d1, h1, w1 = ref.shape[-3:]

    disp_up = F.interpolate(disp, size=(d1, h1, w1), mode='trilinear', align_corners=False)

    # scale pixel units: channels are (x,y,z) -> (W,H,D)
    sx = float(w1) / float(w0)
    sy = float(h1) / float(h0)
    sz = float(d1) / float(d0)

    disp_up = disp_up.clone()
    disp_up[:, 0, ...] *= sx
    disp_up[:, 1, ...] *= sy
    disp_up[:, 2, ...] *= sz
    return disp_up


def compose_displacements(disp_a, disp_b, transformer):
    """
    Compose: phi = (id + disp_a) o (id + disp_b)
    Using: disp_comp = disp_a + warp(disp_b, disp_a)
    """
    disp_b_warp = transformer(
        disp_b,
        mode='displacement',
        disp=disp_a,
        return_disp=False,
        image_interp='bilinear',
    )
    return disp_a + disp_b_warp
