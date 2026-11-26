import torch
import numpy as np
import pandas as pd
import os
import hashlib
from torch.utils.data import Dataset
from chemprop.features import mol2graph
from rdkit import RDLogger
from transformers import AutoModel, AutoTokenizer
RDLogger.DisableLog('rdApp.*')

CHARPROTSET = {"A": 1, "C": 2, "B": 3, "E": 4, "D": 5, "G": 6,
               "F": 7, "I": 8, "H": 9, "K": 10, "M": 11, "L": 12,
               "O": 13, "N": 14, "Q": 15, "P": 16, "S": 17, "R": 18,
               "U": 19, "T": 20, "W": 21, "V": 22, "Y": 23, "X": 24, "Z": 25}

CHARISOSMISET = {
     "#": 29, "%": 30, ")": 31, "(": 1, "+": 32, "-": 33, "/": 34, ".": 2,
     "1": 35, "0": 3, "3": 36, "2": 4, "5": 37, "4": 5, "7": 38, "6": 6,
     "9": 39, "8": 7, "=": 40, "A": 41, "@": 8, "C": 42, "B": 9, "E": 43,
     "D": 10, "G": 44, "F": 11, "I": 45, "H": 12, "K": 46, "M": 47, "L": 13,
     "O": 48, "N": 14, "P": 15, "S": 49, "R": 16, "U": 50, "T": 17, "W": 51,
     "V": 18, "Y": 52, "[": 53, "Z": 19, "]": 54, "\\": 20, "a": 55, "c": 56,
     "b": 21, "e": 57, "d": 22, "g": 58, "f": 23, "i": 59, "h": 24, "m": 60,
     "l": 25, "o": 61, "n": 26, "s": 62, "r": 27, "u": 63, "t": 28, "y": 64
}

class CustomDataSet(Dataset):
    def __init__(self, args, data):
        self.data = data
        self.protein_max_length = args.protein_max_length
        self.cutoff = 5.0
        
        BASE_DIR = '.'
        self.cache_dir = os.path.join(BASE_DIR, "cache", args.dataset)
        os.makedirs(self.cache_dir, exist_ok=True)
        self.memory_cache = {}
        self.cache_stats = {"hits": 0, "misses": 0, "creates": 0}
        
        print(f"初始化数据集，启用动态缓存: {self.cache_dir}")

    def _get_cache_key(self, file_path, sequence, chain_id, start_idx, end_idx):
        """生成唯一的缓存键（蛋白质）"""
        key_str = f"{file_path}_{sequence}_{chain_id}_{start_idx}_{end_idx}"
        return hashlib.md5(key_str.encode()).hexdigest()

    def _get_drug_cache_key(self, smiles, seed=42):
        """生成唯一的缓存键（药物）"""
        key_str = f"{smiles}_{seed}"
        return hashlib.md5(key_str.encode()).hexdigest()

    def _load_from_cache(self, cache_key, prefix=""):
        """从缓存加载数据"""
        cache_filename = f"{prefix}{cache_key}.pt" if prefix else f"{cache_key}.pt"
        cache_path = os.path.join(self.cache_dir, cache_filename)
        
        full_key = f"{prefix}{cache_key}" if prefix else cache_key
        if full_key in self.memory_cache:
            self.cache_stats["hits"] += 1
            return self.memory_cache[full_key]
        
        if os.path.exists(cache_path):
            try:
                data = torch.load(cache_path, map_location="cpu")
                self.memory_cache[full_key] = data
                self.cache_stats["hits"] += 1
                return data
            except Exception as e:
                print(f"缓存加载失败 {cache_path}: {e}")
                return None
                
        return None

    def _save_to_cache(self, cache_key, data, prefix=""):
        """保存数据到缓存"""
        cache_filename = f"{prefix}{cache_key}.pt" if prefix else f"{cache_key}.pt"
        cache_path = os.path.join(self.cache_dir, cache_filename)
        
        try:
            torch.save(data, cache_path)
            full_key = f"{prefix}{cache_key}" if prefix else cache_key
            self.memory_cache[full_key] = data
            self.cache_stats["creates"] += 1
            return True
        except Exception as e:
            print(f"缓存保存失败 {cache_path}: {e}")
            return False

    def __getitem__(self, idx):
        item = self.data[idx]
        smiles, protein, sequence, protein_mask, label, file_path, source, start_id, end_id, chain_id = self.encode(item)
        
        cache_key = self._get_cache_key(file_path, sequence, chain_id, start_id, end_id)
        
        gvp_data = self._load_from_cache(cache_key)
        
        if gvp_data is None:
            self.cache_stats["misses"] += 1
            from utils.gvp_data_utils import protein_to_gvp_graph
            
            file_path_str = str(file_path) if file_path is not None and not pd.isna(file_path) else ""
            if file_path_str and os.path.exists(file_path_str):
                gvp_data = protein_to_gvp_graph(
                    pdb_path=file_path_str,
                    sequence=sequence,
                    chain_id=chain_id,
                    start_idx=start_id,
                    end_idx=end_id,
                    contact_cutoff=8.0,
                    device='cpu'
                )
            else:
                from torch_geometric.data import Data
                gvp_data = Data(
                    x=torch.empty(0, 3),
                    node_s=torch.empty(0, 646),
                    node_v=torch.empty(0, 3, 3),
                    edge_s=torch.empty(0, 32),
                    edge_v=torch.empty(0, 1, 3),
                    edge_index=torch.empty(2, 0, dtype=torch.long),
                    mask=torch.empty(0, dtype=torch.bool),
                    seq=torch.empty(0, dtype=torch.long),
                    name="empty"
                )
            
            self._save_to_cache(cache_key, gvp_data)
        
        drug_cache_key = self._get_drug_cache_key(smiles, seed=42)
        
        drug_graph = self._load_from_cache(drug_cache_key, prefix="drug_")
        
        if drug_graph is None:
            from utils.drug_3d_graph import featurize_drug_from_smiles
            
            try:
                drug_graph = featurize_drug_from_smiles(
                    smiles=smiles,
                    edge_cutoff=4.5,
                    num_rbf=16,
                    seed=42,
                    mode='fast',
                    use_pretrained=True
                )
            except Exception as e:
                print(f"生成药物3D图失败: {smiles}, 错误: {e}")
                from torch_geometric.data import Data
                drug_node_feature_dim = 450
                drug_graph = Data(
                    x=torch.empty(0, 3),
                    node_s=torch.empty(0, drug_node_feature_dim),
                    node_v=torch.empty(0, 1, 3),
                    edge_s=torch.empty(0, 16),
                    edge_v=torch.empty(0, 1, 3),
                    edge_index=torch.empty(2, 0, dtype=torch.long),
                    name="empty"
                )
            
            self._save_to_cache(drug_cache_key, drug_graph, prefix="drug_")
        
        return smiles, protein, sequence, protein_mask, label, file_path, source, start_id, end_id, chain_id, gvp_data, drug_graph

    def encode(self, item):
        smiles, protein, sequence, label, file_path, source, start_idx, end_idx, chain_id = item
        protein = protein[: self.protein_max_length]
        sequence = sequence[: self.protein_max_length]
        protein_mask = [1] * len(protein)
        label = int(float(label))
        file_path = str(file_path) if file_path is not None and not pd.isna(file_path) else ""
        return smiles, protein, sequence, protein_mask, label, file_path, source, start_idx, end_idx, chain_id

    def __len__(self):
        return len(self.data)

    @classmethod
    def collate_fn_ngram(cls, batch):
        batch_smiles, batch_smiles_ids = [], []
        batch_protein, batch_protein_mask = [], []
        batch_labels, batch_file_paths, batch_sources = [], [], []
        batch_gvp_graphs = []
        batch_drug_graphs = []

        for smiles, protein, sequence, protein_mask, label, file_path, source, start_id, end_id, chain_id, gvp_data, drug_graph in batch:
            batch_smiles.append(smiles)
            batch_smiles_ids.append([CHARISOSMISET[x] for x in smiles])
            batch_protein.append(protein)
            batch_protein_mask.append(protein_mask)
            batch_labels.append(label)
            batch_file_paths.append(file_path)
            batch_sources.append(source)
            batch_gvp_graphs.append(gvp_data)
            batch_drug_graphs.append(drug_graph)

        batch_mol_graph = mol2graph(batch_smiles)
        batch_smiles_mask = [[1] * len(s) for s in batch_smiles_ids]
        batch_smiles_ids = torch.tensor(sequence_padding(batch_smiles_ids), dtype=torch.long)
        batch_smiles_mask = torch.tensor(sequence_padding(batch_smiles_mask), dtype=torch.long)

        batch_protein_str = torch.tensor(sequence_padding(batch_protein), dtype=torch.long)
        batch_protein_mask = torch.tensor(sequence_padding(batch_protein_mask), dtype=torch.long)

        batch_label = torch.tensor(batch_labels, dtype=torch.long)

        from utils.gvp_data_utils import batch_gvp_graphs as batch_gvp_func
        protein_batch_graph = batch_gvp_func(batch_gvp_graphs)

        from torch_geometric.data import Batch
        drug_batch_graph = Batch.from_data_list(batch_drug_graphs)

        return {
            "mol_graph": batch_mol_graph,
            "smiles": batch_smiles_ids,
            "smiles_mask": batch_smiles_mask,
            "protein": batch_protein_str,
            "protein_mask": batch_protein_mask,
            "protein_graph": protein_batch_graph,
            "drug_graph": drug_batch_graph,
            "label": batch_label,
            "file_paths": batch_file_paths,
            "sources": batch_sources
        }

def sequence_padding(inputs, length=None, padding=0):
    """序列padding函数"""
    if length is None:
        length = max([len(x) for x in inputs])
    
    pad_width = [(0, 0) for _ in np.shape(inputs[0])]
    outputs = []
    for x in inputs:
        x = x[:length]
        pad_width[0] = (0, length - len(x))
        x = np.pad(x, pad_width, 'constant', constant_values=padding)
        outputs.append(x)
    
    return np.array(outputs, dtype='int64')

