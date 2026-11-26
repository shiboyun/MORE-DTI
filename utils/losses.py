"""
对比学习损失函数
用于对齐蛋白质序列编码和3D结构编码
直接使用S2drug项目中的InfoNCE对比损失实现
借鉴SimCLR的投影头设计
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def contrastive_loss(
    seq_embeddings: torch.Tensor,
    structure_embeddings: torch.Tensor,
    temperature: float = 0.1,
    reduction: str = 'mean'
) -> torch.Tensor:
    """
    对称对比损失函数（InfoNCE），直接来自S2drug项目
    
    计算序列嵌入和结构嵌入之间的双向对比损失，使相同样本的序列和结构嵌入对齐。
    
    Args:
        seq_embeddings: 序列编码嵌入 [batch_size, embed_dim]
        structure_embeddings: 3D结构编码嵌入 [batch_size, embed_dim]
        temperature: 温度参数，用于缩放相似度
        reduction: 归约方式 ('mean', 'sum', 'none')
        
    Returns:
        对比损失值
    """
    batch_size = seq_embeddings.size(0)
    device = seq_embeddings.device
    
    seq_embeddings = F.normalize(seq_embeddings, dim=-1)
    structure_embeddings = F.normalize(structure_embeddings, dim=-1)
    
    similarity_matrix = torch.matmul(seq_embeddings, structure_embeddings.T) / temperature
    
    labels = torch.arange(batch_size, device=device)
    
    loss_seq2struct = F.cross_entropy(similarity_matrix, labels, reduction='none')
    
    loss_struct2seq = F.cross_entropy(similarity_matrix.T, labels, reduction='none')
    
    total_loss = (loss_seq2struct + loss_struct2seq) / 2
    
    if reduction == 'mean':
        return total_loss.mean()
    elif reduction == 'sum':
        return total_loss.sum()
    else:
        return total_loss


class ContrastiveLoss(torch.nn.Module):
    """对比损失模块（直接来自S2drug项目）"""
    
    def __init__(self, temperature: float = 0.1, learnable_temperature: bool = False):
        """
        初始化对比损失
        
        Args:
            temperature: 温度参数
            learnable_temperature: 温度参数是否可学习
        """
        super().__init__()
        
        if learnable_temperature:
            self.temperature = torch.nn.Parameter(torch.ones([]) * temperature)
        else:
            self.register_buffer('temperature', torch.tensor(temperature))
    
    def forward(
        self,
        seq_embeddings: torch.Tensor,
        structure_embeddings: torch.Tensor
    ) -> torch.Tensor:
        """前向传播"""
        return contrastive_loss(
            seq_embeddings,
            structure_embeddings,
            self.temperature
        )

import torch
import torch.nn.functional as F

def custom_weighted_contrastive_loss(
    seq_embeddings: torch.Tensor,
    structure_embeddings: torch.Tensor,
    ref_embeddings: torch.Tensor,
    temperature: float = 0.1,
    reduction: str = 'mean'
) -> torch.Tensor:
    batch_size = seq_embeddings.size(0)
    device = seq_embeddings.device
    
    seq = F.normalize(seq_embeddings, dim=-1)
    struct = F.normalize(structure_embeddings, dim=-1)
    ref = F.normalize(ref_embeddings.detach(), dim=-1)
    
    logits = torch.matmul(seq, struct.T) / temperature
    exp_logits = torch.exp(logits)
    
    a = torch.matmul(ref, ref.T)
    weights = 1.0 - a
    weights = torch.clamp(weights, min=0.0, max=1.0)
    
    mask = ~torch.eye(batch_size, device=device).bool()
    
    weighted_neg_exp = (exp_logits * weights) * mask
    denominator = weighted_neg_exp.sum(dim=1)
    
    pos_exp = exp_logits.diag()
    
    loss_seq2struct = -torch.log(pos_exp / (denominator + 1e-8))
    
    exp_logits_T = torch.exp(logits.T)
    weighted_neg_exp_T = (exp_logits_T * weights.T) * mask
    denominator_T = weighted_neg_exp_T.sum(dim=1)
    pos_exp_T = exp_logits_T.diag()
    loss_struct2seq = -torch.log(pos_exp_T / (denominator_T + 1e-8))
    
    total_loss = (loss_seq2struct + loss_struct2seq) / 2
    
    if reduction == 'mean':
        return total_loss.mean()
    elif reduction == 'sum':
        return total_loss.sum()
    return total_loss
WeightedContrastiveLoss = ContrastiveLoss



class ProjectionHead(nn.Module):
    """
    SimCLR风格的投影头
    用于对比学习前的特征投影
    
    结构：Linear(128) -> BN -> ReLU -> Linear(256) -> BN -> ReLU -> Linear(128) -> BN
    最后一层不使用ReLU（类似SimCLR）
    
    使用方式：先对每个位置的特征投影，然后进行平均值池化
    """
    
    def __init__(self, input_dim=128, hidden_dim=256, output_dim=128, dropout=0.0):
        """
        Args:
            input_dim: 输入特征维度，默认128
            hidden_dim: 隐藏层维度，默认256
            output_dim: 输出特征维度，默认128
            dropout: Dropout比率，默认0.0
        """
        super().__init__()
        
        self.layer1 = nn.Sequential(
            nn.Linear(input_dim, hidden_dim, bias=False),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True)
        )
        
        self.layer2 = nn.Sequential(
            nn.Linear(hidden_dim, output_dim, bias=False),
            nn.LayerNorm(output_dim)
        )
        
        if dropout > 0:
            self.dropout = nn.Dropout(dropout)
        else:
            self.dropout = None
    
    def forward(self, x):
        """
        对特征进行投影
        
        Args:
            x: [batch_size, input_dim] 或 [batch_size, seq_len, input_dim]
        
        Returns:
            [batch_size, output_dim] 或 [batch_size, seq_len, output_dim]
        """
        x = self.layer1(x)
        if self.dropout is not None:
            x = self.dropout(x)
        x = self.layer2(x)
        
        return x

