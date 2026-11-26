"""
GVP 数据预处理工具
从 PDB 文件提取主链原子坐标，计算 GVP 所需特征，构建距离阈值图
"""

import torch
import numpy as np
import torch.nn.functional as F
from Bio.PDB import PDBParser
from torch_geometric.data import Data
import warnings
warnings.filterwarnings('ignore')

_esm_model = None
_esm_tokenizer = None
_esm_device = None


def extract_backbone_atoms(pdb_path, chain_id=None, start_idx=1, end_idx=None):
    """
    提取主链原子坐标（N, CA, C, O），过滤重复坐标
    
    Args:
        pdb_path: PDB 文件路径
        chain_id: 链ID，None表示使用第一条链
        start_idx: 起始残基索引
        end_idx: 结束残基索引，None表示到文件末尾
        
    Returns:
        coords_dict: dict，键为原子类型，值为坐标列表
        sequence: str，氨基酸序列
        residue_indices: list，残基索引
    """
    parser = PDBParser(QUIET=True)
    try:
        structure = parser.get_structure('protein', pdb_path)
    except Exception as e:
        print(f"[extract_backbone_atoms] Error parsing {pdb_path}: {e}")
        return None, "", []
    
    aa_codes = {
        'ALA': 'A', 'CYS': 'C', 'ASP': 'D', 'GLU': 'E',
        'PHE': 'F', 'GLY': 'G', 'HIS': 'H', 'LYS': 'K',
        'ILE': 'I', 'LEU': 'L', 'MET': 'M', 'ASN': 'N',
        'PRO': 'P', 'GLN': 'Q', 'ARG': 'R', 'SER': 'S',
        'THR': 'T', 'VAL': 'V', 'TYR': 'Y', 'TRP': 'W'
    }
    
    coords_dict = {'N': [], 'CA': [], 'C': [], 'O': []}
    sequence = []
    residue_indices = []
    res_idx = 0
    
    for model in structure:
        for chain in model:
            if chain_id is not None and chain.id != chain_id:
                continue
                
            for residue in chain:
                res_idx += 1
                current_idx = res_idx if start_idx > 0 else res_idx - 1
                
                if current_idx < start_idx:
                    continue
                if end_idx is not None and current_idx >= end_idx:
                    break
                    
                res_name = residue.get_resname()
                aa_char = aa_codes.get(res_name, "X")
                
                atom_coords = {}
                for atom in residue:
                    atom_name = atom.get_name()
                    if atom_name in ['N', 'CA', 'C', 'O']:
                        coord = atom.get_coord()
                        if not np.isnan(coord).any():
                            if atom_name not in atom_coords:
                                atom_coords[atom_name] = coord
                
                if all(atom in atom_coords for atom in ['N', 'CA', 'C', 'O']):
                    for atom_name in ['N', 'CA', 'C', 'O']:
                        coords_dict[atom_name].append(atom_coords[atom_name])
                    sequence.append(aa_char)
                    residue_indices.append(current_idx - start_idx if start_idx > 0 else current_idx)
    
    for atom_name in coords_dict:
        coords_dict[atom_name] = np.array(coords_dict[atom_name], dtype=np.float32)
    
    sequence = ''.join(sequence)
    
    return coords_dict, sequence, residue_indices


def _normalize(tensor, dim=-1):
    """
    归一化张量，避免 NaN
    """
    return torch.nan_to_num(
        torch.div(tensor, torch.norm(tensor, dim=dim, keepdim=True)))


def _rbf(D, D_min=0., D_max=20., D_count=16, device='cpu'):
    """
    RBF 编码距离特征
    从 GVP 项目复制
    """
    D_mu = torch.linspace(D_min, D_max, D_count, device=device)
    D_mu = D_mu.view([1, -1])
    D_sigma = (D_max - D_min) / D_count
    D_expand = torch.unsqueeze(D, -1)

    RBF = torch.exp(-((D_expand - D_mu) / D_sigma) ** 2)
    return RBF


def _dihedrals(X, eps=1e-7):
    """
    计算二面角特征
    从 GVP 项目复制
    """
    X = torch.reshape(X[:, :3], [3*X.shape[0], 3])
    dX = X[1:] - X[:-1]
    U = _normalize(dX, dim=-1)
    u_2 = U[:-2]
    u_1 = U[1:-1]
    u_0 = U[2:]

    n_2 = _normalize(torch.cross(u_2, u_1), dim=-1)
    n_1 = _normalize(torch.cross(u_1, u_0), dim=-1)

    cosD = torch.sum(n_2 * n_1, -1)
    cosD = torch.clamp(cosD, -1 + eps, 1 - eps)
    D = torch.sign(torch.sum(u_2 * n_1, -1)) * torch.acos(cosD)

    D = F.pad(D, [1, 2]) 
    D = torch.reshape(D, [-1, 3])
    D_features = torch.cat([torch.cos(D), torch.sin(D)], 1)
    return D_features


def _positional_embeddings(edge_index, num_embeddings=16, device='cpu'):
    """
    计算位置编码
    从 GVP 项目复制
    """
    d = edge_index[0] - edge_index[1]
    
    frequency = torch.exp(
        torch.arange(0, num_embeddings, 2, dtype=torch.float32, device=device)
        * -(np.log(10000.0) / num_embeddings)
    )
    angles = d.unsqueeze(-1) * frequency
    E = torch.cat((torch.cos(angles), torch.sin(angles)), -1)
    return E


def _orientations(X):
    """
    计算方向向量
    从 GVP 项目复制
    """
    forward = _normalize(X[1:] - X[:-1])
    backward = _normalize(X[:-1] - X[1:])
    forward = F.pad(forward, [0, 0, 0, 1])
    backward = F.pad(backward, [0, 0, 1, 0])
    return torch.cat([forward.unsqueeze(-2), backward.unsqueeze(-2)], -2)


def _sidechains(X):
    """
    计算侧链向量
    从 GVP 项目复制
    """
    import math
    n, origin, c = X[:, 0], X[:, 1], X[:, 2]
    c, n = _normalize(c - origin), _normalize(n - origin)
    bisector = _normalize(c + n)
    perp = _normalize(torch.cross(c, n))
    vec = -bisector * math.sqrt(1 / 3) - perp * math.sqrt(2 / 3)
    return vec


def _load_esm_model(model_path="./PretrainedModels/esm2_t30_150M_UR50D", device='cpu'):
    """
    加载ESM模型和tokenizer（单例模式）
    
    Args:
        model_path: ESM模型路径
        device: 计算设备
        
    Returns:
        model: ESM模型
        tokenizer: ESM tokenizer
    """
    global _esm_model, _esm_tokenizer, _esm_device
    
    if _esm_model is not None and _esm_device == device:
        return _esm_model, _esm_tokenizer
    
    try:
        from transformers import EsmModel, EsmTokenizer
        
        tokenizer = EsmTokenizer.from_pretrained(model_path)
        model = EsmModel.from_pretrained(model_path)
        model.eval()
        model = model.to(device)
        
        _esm_model = model
        _esm_tokenizer = tokenizer
        _esm_device = device
        
        print(f"ESM模型已加载到设备: {device}")
        return model, tokenizer
        
    except ImportError:
        raise ImportError("需要安装transformers库: pip install transformers")
    except Exception as e:
        raise RuntimeError(f"加载ESM模型失败: {e}")


def _get_esm_features(sequence, model_path="./PretrainedModels/esm2_t30_150M_UR50D", device='cpu'):
    """
    使用ESM模型提取蛋白质序列的残基特征
    
    Args:
        sequence: 氨基酸序列字符串
        model_path: ESM模型路径
        device: 计算设备
        
    Returns:
        residue_features: torch.Tensor [n_residues, esm_dim]，每个残基的ESM特征向量
    """
    if not sequence:
        return torch.empty(0, 640, device=device, dtype=torch.float32)
    
    model, tokenizer = _load_esm_model(model_path, device)
    
    with torch.no_grad():
        tokenized = tokenizer(sequence, return_tensors="pt", padding=False, add_special_tokens=True)
        input_ids = tokenized["input_ids"].to(device)
        
        outputs = model(input_ids)
        
        embeddings = outputs.last_hidden_state[0]
        
        
        try:
            encoding = tokenizer(sequence, return_offsets_mapping=True, add_special_tokens=True)
            offsets = encoding['offset_mapping']
            
            residue_embeddings = []
            for i, (start, end) in enumerate(offsets):
                if start == end == 0:
                    continue
                if i >= len(embeddings):
                    break
                if start < end:
                    residue_embeddings.append(embeddings[i])
            
            if len(residue_embeddings) != len(sequence):
                if embeddings.shape[0] >= len(sequence) + 2:
                    residue_embeddings = embeddings[1:1+len(sequence)]
                elif embeddings.shape[0] >= len(sequence) + 1:
                    residue_embeddings = embeddings[1:1+len(sequence)]
                else:
                    residue_embeddings = embeddings[1:min(embeddings.shape[0], len(sequence)+1)]
        except Exception:
            if embeddings.shape[0] >= len(sequence) + 1:
                residue_embeddings = embeddings[1:1+len(sequence)]
            else:
                residue_embeddings = embeddings[1:min(embeddings.shape[0], len(sequence)+1)]
        
        if isinstance(residue_embeddings, list):
            if len(residue_embeddings) == 0:
                hidden_dim = embeddings.shape[1]
                residue_embeddings = torch.zeros(len(sequence), hidden_dim, device=device, dtype=torch.float32)
            else:
                residue_embeddings = torch.stack(residue_embeddings).to(device)
        
        if residue_embeddings.shape[0] != len(sequence):
            if residue_embeddings.shape[0] > len(sequence):
                residue_embeddings = residue_embeddings[:len(sequence)]
            else:
                hidden_dim = residue_embeddings.shape[1]
                padding = torch.zeros(
                    len(sequence) - residue_embeddings.shape[0],
                    hidden_dim,
                    device=device, dtype=torch.float32
                )
                residue_embeddings = torch.cat([residue_embeddings, padding], dim=0)
        
        return residue_embeddings.float()


def featurize_protein_gvp(coords_dict, sequence, device='cpu', use_esm=True, esm_model_path="./PretrainedModels/esm2_t30_150M_UR50D", contact_cutoff=8.0):
    """
    计算 GVP 所需的节点和边特征
    
    Args:
        coords_dict: 主链原子坐标字典
        sequence: 氨基酸序列
        device: 计算设备
        use_esm: 是否使用ESM特征（True）或onehot编码（False）
        esm_model_path: ESM模型路径
        contact_cutoff: 距离阈值（Å），用于构建接触图，默认8.0
        
    Returns:
        node_s: 节点标量特征 [n_nodes, dim]，使用ESM时为[6 + esm_dim]，使用onehot时为[6 + 26]
        node_v: 节点向量特征 [n_nodes, 3, 3]
        edge_s: 边标量特征 [n_edges, 32]
        edge_v: 边向量特征 [n_edges, 1, 3]
        edge_index: 边索引 [2, n_edges]
        mask: 节点掩码 [n_nodes]
    """
    N_coords = torch.tensor(coords_dict['N'], device=device, dtype=torch.float32)
    CA_coords = torch.tensor(coords_dict['CA'], device=device, dtype=torch.float32)
    C_coords = torch.tensor(coords_dict['C'], device=device, dtype=torch.float32)
    O_coords = torch.tensor(coords_dict['O'], device=device, dtype=torch.float32)
    
    coords = torch.stack([N_coords, CA_coords, C_coords, O_coords], dim=1)
    
    mask = torch.isfinite(coords.sum(dim=(1, 2)))
    coords[~mask] = float('inf')
    
    X_ca = CA_coords
    ca_mask = torch.isfinite(X_ca.sum(dim=(1)))
    ca_mask = ca_mask.float()
    ca_mask_2D = torch.unsqueeze(ca_mask, 0) * torch.unsqueeze(ca_mask, 1)
    dX_ca = torch.unsqueeze(X_ca, 0) - torch.unsqueeze(X_ca, 1)
    D_ca = ca_mask_2D * torch.sqrt(torch.sum(dX_ca**2, 2) + 1e-6)
    edge_index = torch.nonzero((D_ca < contact_cutoff) & (ca_mask_2D == 1))
    edge_index = edge_index.t().contiguous()
    
    dihedrals = _dihedrals(coords)
    orientations = _orientations(X_ca)
    sidechains = _sidechains(coords)
    
    if use_esm:
        residue_features = _get_esm_features(sequence, esm_model_path, device)
        
        
        node_s = torch.cat([dihedrals, residue_features], dim=-1)
    
    else:
        from utils.dataset import CHARPROTSET
        
        residue_indices = [CHARPROTSET.get(a, 0) for a in sequence]
        residue_onehot = F.one_hot(torch.tensor(residue_indices, device=device), num_classes=len(CHARPROTSET) + 1).float()
        
        node_s = torch.cat([dihedrals, residue_onehot], dim=-1)
    
    node_v = torch.cat([orientations, sidechains.unsqueeze(-2)], dim=-2)
    
    E_vectors = X_ca[edge_index[0]] - X_ca[edge_index[1]]
    rbf = _rbf(E_vectors.norm(dim=-1), D_count=16, device=device)
    pos_embeddings = _positional_embeddings(edge_index, device=device)
    
    edge_s = torch.cat([rbf, pos_embeddings], dim=-1)
    edge_v = _normalize(E_vectors).unsqueeze(-2)
    
    node_s, node_v, edge_s, edge_v = map(
        torch.nan_to_num, (node_s, node_v, edge_s, edge_v)
    )
    
    return node_s, node_v, edge_s, edge_v, edge_index, mask


def protein_to_gvp_graph(
    pdb_path, sequence, chain_id=None,
    start_idx=1, end_idx=None, contact_cutoff=8.0, device='cpu',
    use_esm=True, esm_model_path="./PretrainedModels/esm2_t30_150M_UR50D"
):
    """
    完整流程: PDB -> GVP Data对象
    
    Args:
        pdb_path: PDB 文件路径
        sequence: 目标序列
        chain_id: 链ID
        start_idx: 起始残基索引
        end_idx: 结束残基索引
        contact_cutoff: 距离阈值（Å），用于构建接触图，默认8.0
        device: 计算设备
        use_esm: 是否使用ESM特征（True）或onehot编码（False）
        esm_model_path: ESM模型路径
        
    Returns:
        data: torch_geometric.data.Data 对象
    """
    if sequence and len(sequence) > 0:
        max_end_idx = start_idx + len(sequence)
        if end_idx is None or end_idx > max_end_idx:
            end_idx = max_end_idx
    coords_dict, extracted_seq, residue_indices = extract_backbone_atoms(
        pdb_path, chain_id, start_idx, end_idx
    )
    if coords_dict is None or len(coords_dict['CA']) == 0:
        node_s_dim = 646 if use_esm else 32
        return Data(
            x=torch.empty(0, 3, device=device),
            node_s=torch.empty(0, node_s_dim, device=device),
            node_v=torch.empty(0, 3, 3, device=device),
            edge_s=torch.empty(0, 32, device=device),
            edge_v=torch.empty(0, 1, 3, device=device),
            edge_index=torch.empty(2, 0, dtype=torch.long, device=device),
            mask=torch.empty(0, dtype=torch.bool, device=device),
            seq=torch.empty(0, dtype=torch.long, device=device),
            name="empty"
        )
    
    node_s, node_v, edge_s, edge_v, edge_index, mask = featurize_protein_gvp(
        coords_dict, extracted_seq, device, use_esm=use_esm, esm_model_path=esm_model_path, contact_cutoff=contact_cutoff
    )
    
    letter_to_num = {'C': 4, 'D': 3, 'S': 15, 'Q': 5, 'K': 11, 'I': 9,
                     'P': 14, 'T': 16, 'F': 13, 'A': 0, 'G': 7, 'H': 8,
                     'E': 6, 'L': 10, 'R': 1, 'W': 17, 'V': 19, 
                     'N': 2, 'Y': 18, 'M': 12}
    
    seq = torch.tensor([letter_to_num.get(a, 0) for a in extracted_seq],
                       device=device, dtype=torch.long)
    
    data = Data(
        x=torch.tensor(coords_dict['CA'], device=device),
        node_s=node_s,
        node_v=node_v,
        edge_s=edge_s,
        edge_v=edge_v,
        edge_index=edge_index,
        mask=mask,
        seq=seq,
        name=f"{pdb_path}_{chain_id or 'default'}"
    )
    
    return data


def batch_gvp_graphs(gvp_data_list):
    """
    批处理 GVP 图数据
    
    Args:
        gvp_data_list: list of torch_geometric.data.Data
        
    Returns:
        batch: torch_geometric.data.Batch
    """
    from torch_geometric.data import Batch
    return Batch.from_data_list(gvp_data_list)
