import torch

def _effective_rank_from_svals(s: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """
    s: singular values, shape [B, k] or [k]
    returns: effective rank, shape [B] or scalar
    """
    s = torch.clamp(s, min=0)
    if s.ndim == 1:
        total = s.sum()
        if total <= eps:
            return s.new_tensor(0.0)
        p = s / (total + eps)
        H = -(p * torch.log(p + eps)).sum()
        return torch.exp(H)

    # batched
    total = s.sum(dim=-1, keepdim=True)
    p = s / (total + eps)
    H = -(p * torch.log(p + eps)).sum(dim=-1)
    # if a whole batch item is all-zero -> total≈0 => p≈0 => H≈0 -> exp(0)=1
    # fix that to 0
    er = torch.exp(H)
    er = torch.where(total.squeeze(-1) <= eps, er.new_zeros(()).expand_as(er), er)
    return er


@torch.no_grad()
def effective_rank_velocity_field(
    vel: torch.Tensor,
    k: int = 64,
    n_iter: int = 2,
    modes=(1, 2, 3),
    aggregate: str = "mean",
    eps: float = 1e-12,
) -> torch.Tensor:
    """
    Effective rank (entropy-based) for 3D velocity field.

    Args:
        vel: (B, 3, D, H, W)  -- directly feed your predicted velocity.
        k:   randomized SVD rank (64/128 typical).
        n_iter: power iterations for better approximation (1~2 typical).
        modes: which unfoldings to use:
               1 -> unfold along D:  A: (B, D, 3*H*W)
               2 -> unfold along H:  A: (B, H, 3*D*W)
               3 -> unfold along W:  A: (B, W, 3*D*H)
        aggregate: "mean" | "max" | "min" across selected modes.
    Returns:
        er: (B,) effective rank per sample
    """
    assert vel.ndim == 5, f"expect vel (B,3,D,H,W), got {tuple(vel.shape)}"
    B, C, D, H, W = vel.shape
    assert C == 3, "velocity channel should be 3"

    # helper: randomized svdvals for batched matrices A: (B, m, n)
    def _svdvals_randomized(A: torch.Tensor, k: int, n_iter: int) -> torch.Tensor:
        Bb, m, n = A.shape
        kk = int(min(k, m, n))
        if kk <= 0:
            return A.new_zeros((Bb, 1))

        # Omega: (B, n, k)
        Omega = torch.randn((Bb, n, kk), device=A.device, dtype=A.dtype)
        Y = A @ Omega  # (B, m, k)

        # power iteration: Y <- (A A^T)^q A Omega  (implemented stably)
        for _ in range(max(int(n_iter), 0)):
            Y = A @ (A.transpose(-2, -1) @ Y)

        # QR to get orthonormal basis Q: (B, m, k)
        Q, _ = torch.linalg.qr(Y, mode="reduced")

        # small matrix Bm = Q^T A: (B, k, n)
        Bm = Q.transpose(-2, -1) @ A

        # svdvals on (B, k, n) is cheap since k is small
        s = torch.linalg.svdvals(Bm)  # (B, k)
        return s

    ers = []
    for mode in modes:
        if mode == 1:
            # (B,3,D,H,W) -> (B,D,3*H*W)
            A = vel.permute(0, 2, 1, 3, 4).reshape(B, D, 3 * H * W)
        elif mode == 2:
            # -> (B,H,3*D*W)
            A = vel.permute(0, 3, 1, 2, 4).reshape(B, H, 3 * D * W)
        elif mode == 3:
            # -> (B,W,3*D*H)
            A = vel.permute(0, 4, 1, 2, 3).reshape(B, W, 3 * D * H)
        else:
            raise ValueError("mode must be in {1,2,3}")

        s = _svdvals_randomized(A, k=k, n_iter=n_iter)  # (B, k)
        er = _effective_rank_from_svals(s, eps=eps)     # (B,)
        ers.append(er)

    ers = torch.stack(ers, dim=0)  # (num_modes, B)

    if aggregate == "mean":
        return ers.mean(dim=0)
    if aggregate == "max":
        return ers.max(dim=0).values
    if aggregate == "min":
        return ers.min(dim=0).values
    raise ValueError("aggregate must be mean|max|min")
