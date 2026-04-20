import torch
import torch.nn as nn


class QNetwork(nn.Module):
    """
    Q 网络：用于估计每个候选环的 Q 值
    """
    
    def __init__(self, embed_dim: int = 64):
        """
        初始化 Q 网络
        
        Args:
            embed_dim: 输入嵌入维度
        """
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
    
    def forward(self, cycle_embeddings: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            cycle_embeddings: 候选环嵌入，shape=(num_candidates, embed_dim)
        
        Returns:
            q_values: 每个候选环的 Q 值，shape=(num_candidates,)
        """
        q_values = self.mlp(cycle_embeddings)
        q_values = q_values.squeeze(dim=1)  # shape=(num_candidates,)
        return q_values


class TargetQNetwork(QNetwork):
    """
    目标 Q 网络：用于计算 TD 目标
    """
    pass


def masked_q_values(q_vals: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """
    将非法动作的 Q 值设为 -inf
    
    Args:
        q_vals: Q 值，shape=(num_candidates,)
        valid_mask: 合法动作掩码，shape=(num_candidates,), 1=合法，0=非法
    
    Returns:
        masked_q_vals: 屏蔽后的 Q 值
    """
    # 将非法动作的 Q 值设为 -inf
    masked_q_vals = q_vals.clone()
    masked_q_vals[valid_mask == 0] = -float('inf')
    return masked_q_vals
