"""
GVP 药物编码器
基于KDBNet-main的DrugGVPModel，但不进行池化，返回原子级别的特征
"""

import torch
import torch.nn as nn
from models.GVPEncoder import GVP, GVPConvLayer, LayerNorm


class DrugGVPEncoder(nn.Module):
    """
    GVP药物编码器，返回原子级别的特征（不池化）
    
    Parameters
    ----------
    node_in_dim : list of int
        输入节点特征维度 (si, vi)
        标量特征形状: (N, si)
        向量特征形状: (N, vi, 3)
    node_h_dim : list of int
        隐藏层节点特征维度 (so, vo)
        标量特征形状: (N, so)
        向量特征形状: (N, vo, 3)
    edge_in_dim : list of int
        输入边特征维度 (si, vi)
        标量特征形状: (E, si)
        向量特征形状: (E, vi, 3)
    edge_h_dim : list of int
        隐藏层边特征维度 (so, vo)
        标量特征形状: (E, so)
        向量特征形状: (E, vo, 3)
    num_layers : int
        GVP卷积层数量
    drop_rate : float
        Dropout率
    """
    def __init__(self, 
        node_in_dim=[66, 1], 
        node_h_dim=[128, 64],
        edge_in_dim=[16, 1], 
        edge_h_dim=[32, 1],
        num_layers=3, 
        drop_rate=0.1
    ):
        super(DrugGVPEncoder, self).__init__()
        
        self.W_v = nn.Sequential(
            LayerNorm(node_in_dim),
            GVP(node_in_dim, node_h_dim, activations=(None, None))
        )
        
        self.W_e = nn.Sequential(
            LayerNorm(edge_in_dim),
            GVP(edge_in_dim, edge_h_dim, activations=(None, None))
        )

        self.layers = nn.ModuleList([
            GVPConvLayer(node_h_dim, edge_h_dim, drop_rate=drop_rate)
            for _ in range(num_layers)
        ])

        ns, _ = node_h_dim
        self.W_out = nn.Sequential(
            LayerNorm(node_h_dim),
            GVP(node_h_dim, (ns, 0))
        )

    def forward(self, drug_graph, batch=None):
        """
        前向传播
        
        Args:
            drug_graph: torch_geometric.data.Data对象，包含：
                - node_s: 节点标量特征 [n_atoms, 66]
                - node_v: 节点向量特征 [n_atoms, 1, 3]
                - edge_s: 边标量特征 [n_edges, 16]
                - edge_v: 边向量特征 [n_edges, 1, 3]
                - edge_index: 边索引 [2, n_edges]
                - batch: 批次信息 [n_atoms]（可选）
        
        Returns:
            atom_features: 原子级别特征 [n_atoms, ns] 或 [batch_size, max_atoms, ns]
            mask: 掩码 [n_atoms] 或 [batch_size, max_atoms]（如果提供了batch）
        """
        h_V = (drug_graph.node_s, drug_graph.node_v)
        h_E = (drug_graph.edge_s, drug_graph.edge_v)
        edge_index = drug_graph.edge_index
        
        if batch is None:
            batch = getattr(drug_graph, 'batch', None)

        h_V = self.W_v(h_V)
        h_E = self.W_e(h_E)
        
        for layer in self.layers:
            h_V = layer(h_V, edge_index, h_E)
        
        out = self.W_out(h_V)
        
        if batch is None:
            return out, None
        
        batch_size = batch.max().item() + 1
        atom_counts = torch.bincount(batch, minlength=batch_size)
        max_atoms = atom_counts.max().item() if batch_size > 0 else 0
        
        ns = out.size(-1)
        features = torch.zeros(batch_size, max_atoms, ns, device=out.device, dtype=out.dtype)
        mask = torch.zeros(batch_size, max_atoms, device=out.device, dtype=torch.bool)
        
        for i in range(batch_size):
            atom_indices = (batch == i).nonzero().squeeze()
            num_atoms = atom_indices.numel()
            
            if num_atoms > 0:
                features[i, :num_atoms] = out[atom_indices]
                mask[i, :num_atoms] = 1
        
        return features, mask

