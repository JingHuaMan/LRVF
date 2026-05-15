import torch

from others.losses import CustomLoss

import torch.nn.functional as F


class CosineSimilarityLoss(CustomLoss):
    def __init__(self, negative=True):
        super(CosineSimilarityLoss, self).__init__()
        self.negative = negative

    def forward(self, x, y):
        cosine_similarity = F.cosine_similarity(x.flatten(start_dim=1), y.flatten(start_dim=1), dim=1).mean()
        return 1 - cosine_similarity if self.negative else cosine_similarity


class MSELoss(CustomLoss):
    def __init__(self, reduction: str = "mean"):
        """
        reduction: 'mean' | 'sum' | 'none'
            - 'mean': 返回 batch 的平均 MSE（默认）
            - 'sum' : 返回 batch 的 MSE 之和
            - 'none': 返回每个样本的 MSE，形状为 (N,)
        """
        super().__init__()
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(f"Invalid reduction: {reduction}")
        self.reduction = reduction

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # 逐样本展开后求特征维度上的 MSE，然后再按 reduction 聚合
        diff = (x - y).flatten(start_dim=1)
        per_sample = (diff ** 2).mean(dim=1)  # (N,)
        if self.reduction == "mean":
            return per_sample.mean()
        elif self.reduction == "sum":
            return per_sample.sum()
        else:  # 'none'
            return per_sample


class MAELoss(CustomLoss):
    def __init__(self, reduction: str = "mean"):
        """
        reduction: 'mean' | 'sum' | 'none'
            - 'mean': 返回 batch 的平均 MAE（默认）
            - 'sum' : 返回 batch 的 MAE 之和
            - 'none': 返回每个样本的 MAE，形状为 (N,)
        """
        super().__init__()
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(f"Invalid reduction: {reduction}")
        self.reduction = reduction

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # 逐样本展开后求特征维度上的 L1，再按 reduction 聚合
        diff = (x - y).flatten(start_dim=1)
        per_sample = diff.abs().mean(dim=1)  # (N,)
        if self.reduction == "mean":
            return per_sample.mean()
        elif self.reduction == "sum":
            return per_sample.sum()
        else:  # 'none'
            return per_sample


class CharbonnierLoss(CustomLoss):
    def __init__(self, epsilon: float = 1e-6, reduction: str = "mean"):
        """
        Charbonnier Loss，也称为平滑 L1 损失。

        参数：
            epsilon (float): 数值稳定项，防止梯度爆炸。
            reduction (str): 'mean' | 'sum' | 'none'
                - 'mean': 返回 batch 的平均 Charbonnier Loss（默认）
                - 'sum' : 返回 batch 的 Charbonnier Loss 之和
                - 'none': 返回每个样本的 Charbonnier Loss，形状为 (N,)
        """
        super().__init__()
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(f"Invalid reduction: {reduction}")
        self.epsilon = epsilon
        self.reduction = reduction

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        diff = x - y
        per_sample = torch.sqrt(diff.pow(2).flatten(start_dim=1).mean(dim=1) + self.epsilon ** 2)  # (N,)
        if self.reduction == "mean":
            return per_sample.mean()
        elif self.reduction == "sum":
            return per_sample.sum()
        else:  # 'none'
            return per_sample

SHORT_TO_LOSS_CLASS = {
    "mse": MSELoss,
    "mae": MAELoss,
    "cosine": CosineSimilarityLoss,
    "charbonnier": CharbonnierLoss
}