"""
药物3D图构建工具
基于KDBNet-main的mol_graph.py，但使用Uni-Mol的构象生成方法
"""

import torch
import numpy as np
import pandas as pd
import torch_geometric
import torch_cluster
from rdkit import Chem
from rdkit.Chem import AllChem
from transformers import AutoModel, AutoTokenizer

ATOM_VOCAB = [
    'C', 'N', 'O', 'S', 'F', 'Si', 'P', 'Cl', 'Br', 'Mg', 'Na', 'Ca',
    'Fe', 'As', 'Al', 'I', 'B', 'V', 'K', 'Tl', 'Yb', 'Sb', 'Sn', 'Ag',
    'Pd', 'Co', 'Se', 'Ti', 'Zn', 'H', 'Li', 'Ge', 'Cu', 'Au', 'Ni',
    'Cd', 'In', 'Mn', 'Zr', 'Cr', 'Pt', 'Hg', 'Pb', 'unk'
]


def onehot_encoder(a=None, alphabet=None, default=None, drop_first=False):
    """
    类别变量转换为one-hot编码
    来自KDBNet-main
    """
    alphabet_set = set(alphabet)
    a = [x if x in alphabet_set else default for x in a]

    a = pd.Categorical(a, categories=alphabet)

    onehot = pd.get_dummies(pd.Series(a), columns=alphabet, drop_first=drop_first)
    return onehot.values


def _build_atom_feature(mol):
    """
    构建原子特征（66维）
    来自KDBNet-main
    """
    feature_alphabet = {
        'GetSymbol': (ATOM_VOCAB, 'unk'),
        'GetDegree': ([0, 1, 2, 3, 4, 5, 6], 6),
        'GetTotalNumHs': ([0, 1, 2, 3, 4, 5, 6], 6),
        'GetImplicitValence': ([0, 1, 2, 3, 4, 5, 6], 6),
        'GetIsAromatic': ([0, 1], 1)
    }

    atom_feature = None
    for attr in ['GetSymbol', 'GetDegree', 'GetTotalNumHs',
                'GetImplicitValence', 'GetIsAromatic']:
        feature = [getattr(atom, attr)() for atom in mol.GetAtoms()]
        feature = onehot_encoder(feature,
                    alphabet=feature_alphabet[attr][0],
                    default=feature_alphabet[attr][1],
                    drop_first=(attr in ['GetIsAromatic'])
                )
        atom_feature = feature if atom_feature is None else np.concatenate((atom_feature, feature), axis=1)
    atom_feature = atom_feature.astype(np.float32)
    return atom_feature


def _get_token_to_atom_mapping(smiles, mol_no_h, tokenizer, reverse_vocab):
    """
    将token映射到移除氢原子后的原子
    参考DrugLAMP的方法，通过SMILES字符位置映射
    
    Args:
        smiles: SMILES字符串
        mol_no_h: 移除氢原子后的RDKit分子对象
        tokenizer: ChemBERTa tokenizer
        reverse_vocab: tokenizer的reverse vocabulary
        
    Returns:
        atom_to_token_map: dict, {atom_idx_no_h: list of token_indices}
    """
    token_ids = tokenizer.encode(smiles, truncation=True, max_length=512)
    
    atoms_no_h = [atom.GetSymbol() for atom in mol_no_h.GetAtoms()]
    
    index_map = []
    start = 0
    
    for i, token_id in enumerate(token_ids):
        token = reverse_vocab.get(token_id, '')
        
        if token.isalpha():
            smiles_i0 = smiles[start:].find(token)
            if smiles_i0 >= 0:
                smiles_i0 += start
                smiles_i1 = smiles_i0 + len(token)
                start = smiles_i1
                
                index_map.append({
                    'token_idx': i,
                    'token': token,
                    'smiles_i0': smiles_i0,
                    'smiles_i1': smiles_i1 - 1,
                    'is_atom': True
                })
            else:
                index_map.append({
                    'token_idx': i,
                    'token': token,
                    'smiles_i0': -1,
                    'smiles_i1': -1,
                    'is_atom': False
                })
        else:
            index_map.append({
                'token_idx': i,
                'token': token,
                'smiles_i0': -1,
                'smiles_i1': -1,
                'is_atom': False
            })
    
    mol_with_h = Chem.MolFromSmiles(smiles)
    if mol_with_h is None:
        return {}
    
    atom_to_token_map = {}
    
    for atom_idx_no_h, atom_symbol in enumerate(atoms_no_h):
        matching_tokens = []
        for token_info in index_map:
            if not token_info['is_atom']:
                continue
            token = token_info['token']
            if token == atom_symbol:
                matching_tokens.append(token_info['token_idx'])
            elif len(atom_symbol) > 1 and token in atom_symbol:
                smiles_pos = token_info['smiles_i0']
                if smiles_pos >= 0:
                    if smiles_pos < len(smiles) and smiles_pos + len(atom_symbol) <= len(smiles):
                        if smiles[smiles_pos:smiles_pos + len(atom_symbol)] == atom_symbol:
                            matching_tokens.append(token_info['token_idx'])
        
        if matching_tokens:
            atom_to_token_map[atom_idx_no_h] = matching_tokens
    
    return atom_to_token_map


def _get_pretrained_features(smiles, mol_no_h, tokenizer, model, device='cpu'):
    """
    获取预训练模型的特征并映射到原子
    
    Args:
        smiles: SMILES字符串
        mol_no_h: 移除氢原子后的RDKit分子对象
        tokenizer: ChemBERTa tokenizer
        model: ChemBERTa模型
        device: 设备
        
    Returns:
        atom_features: torch.Tensor, [n_atoms_no_h, hidden_size] 或 None
    """
    try:
        tokens = torch.tensor(tokenizer.encode(smiles, truncation=True, max_length=512))
        tokens = tokens.reshape(1, -1).to(device)
        
        with torch.no_grad():
            outputs = model(tokens)
            last_hidden_state = outputs.last_hidden_state
            last_hidden_state = last_hidden_state.squeeze(0)
        
        reverse_vocab = {v: k for k, v in tokenizer.vocab.items()}
        
        atom_to_token_map = _get_token_to_atom_mapping(smiles, mol_no_h, tokenizer, reverse_vocab)
        
        n_atoms_no_h = len(mol_no_h.GetAtoms())
        hidden_size = last_hidden_state.shape[-1]
        
        atom_features = torch.zeros(n_atoms_no_h, hidden_size, dtype=torch.float32, device=device)
        
        for atom_idx, token_indices in atom_to_token_map.items():
            if token_indices:
                token_features = last_hidden_state[token_indices]
                atom_features[atom_idx] = token_features.mean(dim=0)
        
        return atom_features.cpu()
        
    except Exception as e:
        print(f"获取预训练特征失败: {smiles}, 错误: {e}")
        return None


def _normalize(tensor, dim=-1):
    """
    L2归一化
    """
    return torch.nan_to_num(
        torch.div(tensor, torch.norm(tensor, dim=dim, keepdim=True)))


def _rbf(D, D_min=0., D_max=20., D_count=16, device='cpu'):
    """
    RBF编码距离特征
    """
    D_mu = torch.linspace(D_min, D_max, D_count, device=device)
    D_mu = D_mu.view([1, -1])
    D_sigma = (D_max - D_min) / D_count
    D_expand = torch.unsqueeze(D, -1)

    RBF = torch.exp(-((D_expand - D_mu) / D_sigma) ** 2)
    return RBF


def _build_edge_feature(coords, edge_index, D_max=4.5, num_rbf=16):
    """
    构建边特征
    返回边的RBF编码和单位向量
    """
    E_vectors = coords[edge_index[0]] - coords[edge_index[1]]
    rbf = _rbf(E_vectors.norm(dim=-1), D_max=D_max, D_count=num_rbf)

    edge_s = rbf
    edge_v = _normalize(E_vectors).unsqueeze(-2)

    edge_s, edge_v = map(torch.nan_to_num, (edge_s, edge_v))

    return edge_s, edge_v


def generate_conformer_from_smiles(smiles, seed=42, mode='fast'):
    """
    从SMILES生成3D构象（使用Uni-Mol的方法）
    生成构象后移除氢原子
    
    Args:
        smiles: SMILES字符串
        seed: 随机种子
        mode: 'fast' 或 'heavy'
        
    Returns:
        mol: RDKit分子对象（移除氢原子后）
        coords: numpy数组 [n_atoms, 3]，3D坐标（移除氢原子后）
        atoms: 原子符号列表（移除氢原子后）
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"无法解析SMILES: {smiles}")
    
    mol = AllChem.AddHs(mol)
    
    assert len(mol.GetAtoms()) > 0, f'分子中没有原子: {smiles}'
    
    try:
        res = AllChem.EmbedMolecule(mol, randomSeed=seed)
        if res == 0:
            try:
                AllChem.MMFFOptimizeMolecule(mol)
            except Exception:
                pass
        elif res == -1 and mode == 'heavy':
            AllChem.EmbedMolecule(mol, maxAttempts=5000, randomSeed=seed)
            try:
                AllChem.MMFFOptimizeMolecule(mol)
            except Exception:
                AllChem.Compute2DCoords(mol)
        else:
            AllChem.Compute2DCoords(mol)
    except Exception as e:
        print(f"生成构象失败，使用零坐标: {smiles}, 错误: {e}")
        AllChem.Compute2DCoords(mol)
    
    mol = Chem.RemoveHs(mol)
    
    atoms = [atom.GetSymbol() for atom in mol.GetAtoms()]
    coordinates = mol.GetConformer().GetPositions().astype(np.float32)
    
    assert len(atoms) == len(coordinates), f"原子数量与坐标数量不匹配: {smiles}"
    
    return mol, coordinates, atoms


_drug_tokenizer = None
_drug_model = None
_drug_model_device = None


def _load_pretrained_model(model_path='./PretrainedModels/ChemBERTa-77M-MLM', device='cpu'):
    """
    加载预训练模型（延迟加载，只加载一次）
    
    Args:
        model_path: 预训练模型路径
        device: 设备
    """
    global _drug_tokenizer, _drug_model, _drug_model_device
    
    if _drug_tokenizer is None or _drug_model is None or _drug_model_device != device:
        try:
            _drug_tokenizer = AutoTokenizer.from_pretrained(model_path)
            _drug_model = AutoModel.from_pretrained(model_path)
            _drug_model.to(device)
            _drug_model.eval()
            _drug_model_device = device
            print(f"预训练模型已加载: {model_path}, device: {device}")
        except Exception as e:
            print(f"加载预训练模型失败: {e}")
            _drug_tokenizer = None
            _drug_model = None
            _drug_model_device = None
    
    return _drug_tokenizer, _drug_model


def featurize_drug_from_smiles(smiles, name=None, edge_cutoff=4.5, num_rbf=16, seed=42, mode='fast',
                                use_pretrained=True,
                                pretrained_model_path='./PretrainedModels/ChemBERTa-77M-MLM',
                                device='cpu'):
    """
    从SMILES构建药物3D图
    
    Args:
        smiles: SMILES字符串
        name: 分子名称（可选）
        edge_cutoff: 边构建的距离阈值（Å）
        num_rbf: RBF编码的维度
        seed: 构象生成的随机种子
        mode: 'fast' 或 'heavy'
        use_pretrained: 是否使用预训练模型特征
        pretrained_model_path: 预训练模型路径
        device: 设备（用于预训练模型）
        
    Returns:
        data: torch_geometric.data.Data对象（移除氢原子后）
    """
    mol, coords, atoms = generate_conformer_from_smiles(smiles, seed=seed, mode=mode)
    
    with torch.no_grad():
        coords = torch.as_tensor(coords, dtype=torch.float32)
        atom_feature = _build_atom_feature(mol)
        atom_feature = torch.as_tensor(atom_feature, dtype=torch.float32)
        
        if use_pretrained:
            tokenizer, model = _load_pretrained_model(pretrained_model_path, device)
            if tokenizer is not None and model is not None:
                pretrained_features = _get_pretrained_features(smiles, mol, tokenizer, model, device)
                if pretrained_features is not None:
                    atom_feature = torch.cat([atom_feature, pretrained_features], dim=1)
        
        edge_index = torch_cluster.radius_graph(coords, r=edge_cutoff)
        
        node_s = atom_feature
        node_v = (coords-coords.mean()).unsqueeze(1)
        
        edge_s, edge_v = _build_edge_feature(
            coords, edge_index, D_max=edge_cutoff, num_rbf=num_rbf)
        
        data = torch_geometric.data.Data(
            x=coords,
            edge_index=edge_index,
            name=name,
            node_v=node_v,
            node_s=node_s,
            edge_v=edge_v,
            edge_s=edge_s
        )
        
    return data

