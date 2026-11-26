import torch
import torch.nn as nn
import dgl.function as fn
import numpy as np
import torch.nn.functional as F
from dgl.nn.functional import edge_softmax
class TripletEmbedding(nn.Module):
    """
    三元组嵌入模块，用于将头节点、边和尾节点的特征组合成三元组特征
    完全借鉴KSGNN的TripletEmbedding实现
    """
    def __init__(self, d_hidden, act=nn.ReLU()):
        super(TripletEmbedding, self).__init__()
        self.d_hidden = d_hidden
        self.edge_proj_128 = nn.Linear(d_hidden, d_hidden)
        self.in_proj = nn.Sequential(nn.Linear(d_hidden*3, d_hidden), act)
    
    def forward(self, head_h, edge_h, end_h):
        """
        将头节点、边和尾节点的特征组合成三元组特征
        
        参数:
            head_h: 头节点特征 [num_edges, hidden_dim]
            edge_h: 边特征 [num_edges, hidden_dim]
            end_h: 尾节点特征 [num_edges, hidden_dim]
        
        返回:
            triplet_h: 三元组特征 [num_edges, hidden_dim]
        """
        edge_h_proj = self.edge_proj_128(edge_h)
        
        triplet_h = torch.cat([head_h, edge_h_proj, end_h], dim=-1)
        triplet_h = self.in_proj(triplet_h)
        return triplet_h


class GNNBlock(nn.Module):
    """
    GNN块，完全借鉴KSGNN的GNNBlock实现
    包含A2A图和BAB图的信息传递
    """
    def __init__(self, hidden_dim, num_heads=8, dropout=0.1):
        super(GNNBlock, self).__init__()
        self.a2a_gnn = KSGNN_GNNLayer(hidden_dim, hidden_dim, num_heads=num_heads, dropout=dropout)
        
        self.bab_gnn = KSGNN_GNNLayer(hidden_dim, hidden_dim, num_heads=num_heads, dropout=dropout)
        
        self.triplet_emb = TripletEmbedding(hidden_dim, act=nn.ReLU())

        self.trans_dim = nn.Linear(hidden_dim, hidden_dim // 4)
        
        self.fusion = GraphFusionLayer(hidden_dim, fusion_type='attn')
    
    def forward(self, a2a_graph, bab_graph, node_feat, edge_feat_a2a, edge_feat_bab):
        """
        前向传播
        
        参数:
            a2a_graph: A2A图
            bab_graph: BAB图
            node_feat: 节点特征 [num_nodes, hidden_dim]
            edge_feat_a2a: A2A图的边特征 [num_edges, hidden_dim]
            edge_feat_bab: BAB图的边特征 [num_super_edges, hidden_dim]
            
        返回:
            node_feat: 更新后的节点特征 [num_nodes, hidden_dim]
            edge_feat: 更新后的边特征 [num_edges, hidden_dim]
        """
        node_feat = F.relu(self.a2a_gnn(a2a_graph, node_feat, edge_feat_a2a))
        
        src, dst = a2a_graph.edges()
        head_h, end_h = node_feat[src], node_feat[dst]
        edge_feat = self.triplet_emb(head_h, edge_feat_a2a, end_h)
        
        edge_feat = F.relu(self.bab_gnn(bab_graph, edge_feat, edge_feat_bab))
        
        a2a_graph_local = a2a_graph.local_var()
        a2a_graph_local.edata['edge_feat'] = edge_feat
        a2a_graph_local.update_all(fn.copy_e('edge_feat', 'm'), fn.mean('m', 'h_neigh'))
        node_feat_from_edge = a2a_graph_local.ndata['h_neigh']
        
        node_feat = self.fusion(node_feat, node_feat_from_edge)
        
        return node_feat, edge_feat


class KSGNNProteinEncoder(nn.Module):
    """
    蛋白质3D图编码器，完全借鉴KSGNN的信息传递机制
    实现真正的双层图交互：A2A图（原子-距离-原子）和BAB图（键角-键）的深度融合
    """
    
    def __init__(self, args, atom_feat_dim=29, hidden_dim=128, num_layers=3, dropout=0.1):
        super(KSGNNProteinEncoder, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout

        self.atom_feat_proj = nn.Linear(atom_feat_dim, hidden_dim)
        
        self.bond_length_encoder = BondFloatRBFEncoder(
            centers=np.arange(0, 10.0, 0.1),
            gamma=10.0,
            embed_dim=hidden_dim
        )
        
        self.bond_angle_encoder = BondFloatRBFEncoder(
            centers=np.arange(0, 3.14, 0.1),
            gamma=5.0,
            embed_dim=hidden_dim
        )
        
        self.gnn_blocks = nn.ModuleList([
            GNNBlock(hidden_dim, num_heads=8, dropout=dropout)
            for _ in range(num_layers)
        ])
        
        self.residue_pooling = ResidueAttentionPooling(hidden_dim)
        
        self.readout_mode = 'mean'
        
        if self.readout_mode == 'concat':
            self.readout_proj = nn.Linear(hidden_dim * num_layers, hidden_dim)
        
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(self, protein_graph):
        """
        前向传播，接收ProteinBatchGraph对象
        """
        atom_feat, bond_len, residue_idx, coords, bond_angle, a2a_edges, bab_edges, a_scope, b_scope = protein_graph.get_components()
        
        if atom_feat.size(0) == 0:
            return self._handle_empty_graph(), None
        
        node_feat = self.atom_feat_proj(atom_feat)
        edge_feat_a2a = self.bond_length_encoder(bond_len)
        edge_feat_bab = self.bond_angle_encoder(bond_angle) if protein_graph.bab_graph.num_nodes() > 0 else None
        

        node_features = []
        edge_features = []
        if protein_graph.bab_graph.num_nodes() > 0:
            current_edge_feat = edge_feat_a2a
            for i in range(self.num_layers):
                node_feat, edge_feat = self.gnn_blocks[i](
                    protein_graph.a2a_graph,
                    protein_graph.bab_graph,
                    node_feat,
                    current_edge_feat,
                    edge_feat_bab
                )
                current_edge_feat = edge_feat
                
                node_features.append(node_feat)
                edge_features.append(edge_feat)
        else:
            for i in range(self.num_layers):
                node_feat = F.relu(self.gnn_blocks[i].a2a_gnn(protein_graph.a2a_graph, node_feat, edge_feat_a2a))
                node_features.append(node_feat)
        
        if self.readout_mode == 'mean':
            node_readout = torch.stack(node_features).mean(dim=0)
        elif self.readout_mode == 'sum':
            node_readout = torch.stack(node_features).sum(dim=0)
        elif self.readout_mode == 'max':
            node_readout = torch.stack(node_features).max(dim=0)[0]
        elif self.readout_mode == 'concat':
            node_readout = self.readout_proj(torch.cat(node_features, dim=-1))
        elif self.readout_mode == 'last':
            node_readout = node_features[-1]
        
        x = node_readout

        



        device = x.device
        lengths = [a_size for (_, a_size) in a_scope]
        if len(lengths) == 0:
            return self._handle_empty_graph(), None

        lengths_tensor = torch.tensor(lengths, dtype=torch.long, device=device)
        node_to_protein = torch.repeat_interleave(torch.arange(len(lengths), device=device), lengths_tensor)

        total_nodes = residue_idx.size(0)
        assert total_nodes == node_to_protein.size(0), "node count mismatch with a_scope lengths"

        residue_idx = residue_idx.long().to(device)

        prot_max = torch.zeros(len(lengths), dtype=torch.long, device=device) - 1
        try:
            prot_max = torch.scatter_reduce(prot_max, 0, node_to_protein, residue_idx, reduce='amax', include_self=True)
        except Exception:
            for pid in range(len(lengths)):
                mask = (node_to_protein == pid)
                if mask.any():
                    prot_max[pid] = residue_idx[mask].max()

        num_residues_per_prot = (prot_max.clamp_min(0) + 1).tolist()

        offsets = np.cumsum([0] + num_residues_per_prot[:-1]).astype(np.int64)
        offsets = torch.tensor(offsets, dtype=torch.long, device=device)

        global_residue_idx = offsets[node_to_protein] + residue_idx

        total_residues = int(offsets[-1].item() + num_residues_per_prot[-1]) if len(num_residues_per_prot) > 0 else 0
        if total_residues == 0:
            padded_embeddings = torch.zeros((len(lengths), 1, self.hidden_dim), device=device)
            residue_masks = torch.zeros((len(lengths), 1), device=device)
            return self.output_proj(padded_embeddings), residue_masks

        try:
            from torch_scatter import scatter_mean, scatter_add, scatter_max
            mean_feats = scatter_mean(x, global_residue_idx, dim=0, dim_size=total_residues)
            max_feats, _ = scatter_max(x, global_residue_idx, dim=0, dim_size=total_residues)
            res_feats = (mean_feats + max_feats) / 2
            counts = scatter_add(torch.ones_like(global_residue_idx, dtype=torch.float, device=device),
                                 global_residue_idx, dim=0, dim_size=total_residues)
        except Exception:
            res_feats = torch.zeros((total_residues, x.size(-1)), device=device)
            counts = torch.zeros((total_residues,), device=device)
            res_feats = res_feats.index_add(0, global_residue_idx, x)
            counts = counts.index_add(0, global_residue_idx, torch.ones_like(global_residue_idx, dtype=torch.float, device=device))
            counts = counts.clamp_min(1.0)
            res_feats = res_feats / counts.unsqueeze(1)



        res_mask = (counts > 0).float()

        split_sizes = [int(n) if int(n) > 0 else 0 for n in num_residues_per_prot]
        per_prot_res = list(torch.split(res_feats, split_sizes, dim=0))
        per_prot_mask = list(torch.split(res_mask, split_sizes, dim=0))

        for i in range(len(per_prot_res)):
            if per_prot_res[i].numel() == 0:
                per_prot_res[i] = torch.zeros((1, x.size(-1)), device=device)
                per_prot_mask[i] = torch.zeros((1,), device=device)

        padded_embeddings = torch.nn.utils.rnn.pad_sequence(per_prot_res, batch_first=True, padding_value=0.0)
        residue_masks = torch.nn.utils.rnn.pad_sequence(per_prot_mask, batch_first=True, padding_value=0.0)

        batch_size, num_residues, _ = padded_embeddings.size()
        attended_embeddings = []
        
        for i in range(batch_size):
            protein_residues = padded_embeddings[i].unsqueeze(0)
            mask = residue_masks[i].unsqueeze(0).unsqueeze(2)
            attended, _ = self.residue_pooling.attention(protein_residues, protein_residues, protein_residues)
            attended = attended * mask
            attended_embeddings.append(attended)
        
        output = torch.cat(attended_embeddings, dim=0)
        
        output = self.output_proj(output)


        return output, residue_masks
    
    def _handle_empty_graph(self):
        """处理空图的情况"""
        device = next(self.parameters()).device
        return torch.zeros(1, 1, self.hidden_dim, device=device)


class KSGNN_GNNLayer(nn.Module):
    def __init__(self, in_feats, out_feats, num_heads=8, dropout=0.1):
        super(KSGNN_GNNLayer, self).__init__()
        self.num_heads = num_heads
        self.out_feats = out_feats
        self.att_dim = out_feats // num_heads
        self.edge_dim = in_feats
        
        self.norm_node = nn.LayerNorm(in_feats)
        self.norm_edge = nn.LayerNorm(self.edge_dim)
        
        self.fc_head = nn.Linear(in_feats, out_feats, bias=False)
        self.fc_tail = nn.Linear(in_feats, out_feats, bias=False)
        self.fc_edge = nn.Linear(self.edge_dim, out_feats, bias=False)
        
        self.attn_h = nn.Parameter(torch.FloatTensor(size=(1, num_heads, self.att_dim)))
        self.attn_t = nn.Parameter(torch.FloatTensor(size=(1, num_heads, self.att_dim)))
        self.attn_e = nn.Parameter(torch.FloatTensor(size=(1, num_heads, self.att_dim)))
        
        self.feat_drop = nn.Dropout(dropout)
        self.attn_drop = nn.Dropout(dropout)
        
        self.leaky_relu = nn.LeakyReLU(0.2)
        
        self.norm1 = nn.LayerNorm(out_feats)
        self.norm2 = nn.LayerNorm(out_feats)
        
        self.ffn = nn.Sequential(
            nn.Linear(out_feats, out_feats * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(out_feats * 4, out_feats)
        )
        
        self._init_params()
    
    def _init_params(self):
        """初始化模型参数"""
        gain = 1.414
        nn.init.xavier_normal_(self.fc_head.weight, gain=gain)
        nn.init.xavier_normal_(self.fc_tail.weight, gain=gain)
        nn.init.xavier_normal_(self.fc_edge.weight, gain=gain)
        nn.init.xavier_normal_(self.attn_h, gain=gain)
        nn.init.xavier_normal_(self.attn_t, gain=gain)
        nn.init.xavier_normal_(self.attn_e, gain=gain)
    
    def forward(self, graph, node_feat, edge_feat=None):
        """
        前向传播
        
        参数:
            graph: DGL图
            node_feat: 节点特征 [num_nodes, in_feats]
            edge_feat: 边特征 [num_edges, in_feats//4]
            
        返回:
            updated_node_feat: 更新后的节点特征 [num_nodes, out_feats]
        """

        if torch.isnan(node_feat).any():
            node_feat = torch.nan_to_num(node_feat, nan=0.0)
        
        if edge_feat is not None and torch.isnan(edge_feat).any():
            edge_feat = torch.nan_to_num(edge_feat, nan=0.0)
        
        graph = graph.local_var()
        
        h = self.norm_node(node_feat)
        
        head_feat = torch.tanh(self.fc_head(h)).view(-1, self.num_heads, self.att_dim)
        tail_feat = torch.tanh(self.fc_tail(h)).view(-1, self.num_heads, self.att_dim)
        
        eh = (head_feat * self.attn_h).sum(dim=-1).unsqueeze(-1)
        et = (tail_feat * self.attn_t).sum(dim=-1).unsqueeze(-1)
        
        graph.ndata.update({'eh': eh, 'et': et})
        
        if edge_feat is not None:
            if edge_feat.shape[-1] != self.edge_dim:
                print(f"Warning: Edge feature dimension {edge_feat.shape[-1]} doesn't match expected {self.edge_dim}")
                temp_proj = nn.Linear(edge_feat.shape[-1], self.out_feats, bias=False).to(edge_feat.device)
                edge_feat_proj = torch.tanh(temp_proj(edge_feat)).view(-1, self.num_heads, self.att_dim)
            else:
                e = self.norm_edge(edge_feat)
                edge_feat_proj = torch.tanh(self.fc_edge(e)).view(-1, self.num_heads, self.att_dim)
            
                if torch.isnan(edge_feat_proj).any():
                    edge_feat_proj = torch.nan_to_num(edge_feat_proj, nan=0.0)
            
            ee = (edge_feat_proj * self.attn_e).sum(dim=-1).unsqueeze(-1)
            
            graph.edata.update({'ee': ee})
            
            def edge_attention(edges):
                return {'a': self.leaky_relu(edges.src['eh'] + edges.dst['et'] + edges.data['ee'])}
            
            graph.apply_edges(edge_attention)
        else:
            def edge_attention_no_edge(edges):
                return {'a': self.leaky_relu(edges.src['eh'] + edges.dst['et'])}
            
            graph.apply_edges(edge_attention_no_edge)
        
        attn_scores = graph.edata['a']
        
        if torch.isnan(attn_scores).any() or torch.isinf(attn_scores).any():
            attn_scores = torch.nan_to_num(attn_scores, nan=0.0, posinf=1.0, neginf=-1.0)
            attn_scores = torch.clamp(attn_scores, min=-10.0, max=10.0)
            graph.edata['a'] = attn_scores
        
        graph.edata['a'] = edge_softmax(graph, graph.edata['a'])
        graph.edata['a'] = self.attn_drop(graph.edata['a'])
        
        node_feat_proj = self.feat_drop(torch.tanh(self.fc_head(node_feat))).view(-1, self.num_heads, self.att_dim)
        graph.ndata['h'] = node_feat_proj
        
        graph.update_all(
            message_func=fn.u_mul_e('h', 'a', 'm'),
            reduce_func=fn.sum('m', 'h_new')
        )
        
        h_new = graph.ndata['h_new'].view(-1, self.out_feats)
        
        if torch.isnan(h_new).any():
            h_new = torch.nan_to_num(h_new, nan=0.0)
        
        h_res = h_new + node_feat
        h_norm = self.norm1(h_res)
        
        h_ffn = self.ffn(h_norm)
        if torch.isnan(h_ffn).any():
            h_ffn = torch.nan_to_num(h_ffn, nan=0.0)
        
        h_out = h_norm + self.feat_drop(h_ffn)
        h_final = self.norm2(h_out)
        
        if torch.isnan(h_final).any():
            h_final = torch.nan_to_num(h_final, nan=0.0)
        return h_final


class BondFloatRBFEncoder(nn.Module):
    def __init__(self, centers, gamma, embed_dim):
        super(BondFloatRBFEncoder, self).__init__()
        self.centers = torch.tensor(centers, dtype=torch.float32)
        self.gamma = gamma
        self.linear = nn.Linear(len(centers), embed_dim)
        
    def forward(self, x):
        x_expanded = x.unsqueeze(-1)
        centers = self.centers.to(x.device).unsqueeze(0)
        
        distances = torch.exp(-self.gamma * (x_expanded - centers) ** 2)
        
        return self.linear(distances)

class GraphFusionLayer(nn.Module):
    def __init__(self, hidden_dim, fusion_type='attn'):
        super(GraphFusionLayer, self).__init__()
        self.fusion_type = fusion_type
        
        if fusion_type == 'attn':
            self.attention = nn.MultiheadAttention(hidden_dim, 8, dropout=0.1, batch_first=True)
            self.fusion_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        else:
            self.fusion_proj = nn.Linear(hidden_dim * 2, hidden_dim)
    
    def forward(self, a2a_feat, bab_feat):
        if a2a_feat.size(0) != bab_feat.size(0):
            fused_feat = torch.cat([a2a_feat.mean(dim=0, keepdim=True), 
                                   bab_feat.mean(dim=0, keepdim=True)], dim=-1)
        else:
            fused_feat = torch.cat([a2a_feat, bab_feat], dim=-1)
        
        return self.fusion_proj(fused_feat)

class ResidueAttentionPooling(nn.Module):
    def __init__(self, hidden_dim):
        super(ResidueAttentionPooling, self).__init__()
        self.attention = nn.MultiheadAttention(hidden_dim, 8, dropout=0.1, batch_first=True)
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
    
    def forward(self, residue_embeddings):
        residue_embeddings = residue_embeddings.unsqueeze(0)
        
        attended, _ = self.attention(residue_embeddings, residue_embeddings, residue_embeddings)

        output = self.output_proj(attended)
        return output