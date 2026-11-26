import torch
import numpy as np
import dgl
from Bio.PDB import PDBParser
from scipy.spatial import distance_matrix
import warnings
warnings.filterwarnings('ignore')


CHARPROTSET = {"A": 1, "C": 2, "B": 3, "E": 4, "D": 5, "G": 6,
               "F": 7, "I": 8, "H": 9, "K": 10, "M": 11, "L": 12,
               "O": 13, "N": 14, "Q": 15, "P": 16, "S": 17, "R": 18,
               "U": 19, "T": 20, "W": 21, "V": 22, "Y": 23, "X": 24, "Z": 25}

class ProteinResidueFeaturizer:
    """
    蛋白质残基特征提取器，在氨基酸层面构建图
    每个节点代表一个氨基酸残基
    """
    
    def __init__(self, save_molecule_codes=True):
        self.save_molecule_codes = save_molecule_codes
        
        self.AMINO_ACID_CODES = CHARPROTSET
        self.NUM_AA_CLASSES = len(self.AMINO_ACID_CODES)
        
        self.FEATURE_NAMES = ['amino_acid', 'hyb', 'heavydegree', 'heterodegree', 'partialcharge']
        
        self.NAMED_PROPS = ['hyb', 'heavyvalence', 'heterovalence', 'partialcharge']
    
    def encode_amino_acid(self, aa_char):
        """编码氨基酸类型"""
        encoding = np.zeros(self.NUM_AA_CLASSES)
        if aa_char in self.AMINO_ACID_CODES:
            encoding[self.AMINO_ACID_CODES[aa_char] - 1] = 1.0
        return encoding
    
    def get_residue_features(self, residue_coords, sequence, molcode=None):
        """
        获取残基特征，每个残基作为一个节点
        """
        if molcode is None and self.save_molecule_codes:
            raise ValueError('save_molecule_codes is set to True, you must specify code for the molecule')
        
        features = []
        feature_dict = {'amino_acid': []}
        props = {prop: [] for prop in self.NAMED_PROPS}
        feature_dict.update(props)
        
        for i, (residue_coord, aa_char) in enumerate(zip(residue_coords, sequence)):
            aa_feat = self.encode_amino_acid(aa_char)
            
            if aa_char in ['A', 'V', 'L', 'I', 'M', 'F', 'W', 'Y']:
                hyb = 3.0
                heavyvalence = 4.0
                heterovalence = 0.0
                partialcharge = 0.0
            elif aa_char in ['S', 'T', 'N', 'Q', 'C']:
                hyb = 3.0
                heavyvalence = 3.0
                heterovalence = 1.0
                partialcharge = 0.0
            elif aa_char in ['D', 'E']:
                hyb = 3.0
                heavyvalence = 3.0
                heterovalence = 1.0
                partialcharge = -1.0
            elif aa_char in ['K', 'R']:
                hyb = 3.0
                heavyvalence = 3.0
                heterovalence = 1.0
                partialcharge = 1.0
            elif aa_char in ['H']:
                hyb = 3.0
                heavyvalence = 3.0
                heterovalence = 1.0
                partialcharge = 0.5
            else:
                hyb = 3.0
                heavyvalence = 3.0
                heterovalence = 0.0
                partialcharge = 0.0
            
            atom_props = [hyb, heavyvalence, heterovalence, partialcharge]
            
            combined_feat = np.concatenate([aa_feat, atom_props])
            features.append(combined_feat)
            
            feature_dict['amino_acid'].append(self.AMINO_ACID_CODES[aa_char] - 1)
            for j, prop in enumerate(self.NAMED_PROPS):
                feature_dict[prop].append(atom_props[j])
        
        features = np.array(features, dtype=np.float32)
        
        if self.save_molecule_codes:
            features = np.hstack((features, molcode * np.ones((len(features), 1))))
        
        if np.isnan(features).any():
            raise RuntimeError('Got NaN when calculating features')
        
        feature_dict['amino_acid'] = np.array(feature_dict['amino_acid'], dtype=np.int64)
        for name in self.NAMED_PROPS:
            feature_dict[name] = np.array(feature_dict[name], dtype=np.float32)
        
        return features, feature_dict

class Compound3DKit:
    """3D几何信息处理工具类，完全借鉴KSGNN"""
    
    @staticmethod
    def get_bond_lengths(edges, atom_poses):
        """计算键长"""
        bond_lengths = []
        for src_node_i, tar_node_j in edges:
            bond_lengths.append(np.linalg.norm(atom_poses[tar_node_j] - atom_poses[src_node_i]))
        return np.array(bond_lengths, dtype=np.float32)
    
    @staticmethod
    def get_superedge_angles(edges, atom_poses, dir_type='HT'):
        """计算键角，构建键角-键图"""
        def _get_vec(atom_poses, edge):
            return atom_poses[edge[1]] - atom_poses[edge[0]]
        
        def _get_angle(vec1, vec2):
            norm1 = np.linalg.norm(vec1)
            norm2 = np.linalg.norm(vec2)
            if norm1 == 0 or norm2 == 0:
                return 0
            vec1 = vec1 / (norm1 + 1e-5)
            vec2 = vec2 / (norm2 + 1e-5)
            angle = np.arccos(np.clip(np.dot(vec1, vec2), -1.0, 1.0))
            return angle

        E = len(edges)
        edge_indices = np.arange(E)
        super_edges = []
        bond_angles = []
        bond_angle_dirs = []
        
        for tar_edge_i in range(E):
            tar_edge = edges[tar_edge_i]
            if dir_type == 'HT':
                src_edge_indices = edge_indices[edges[:, 1] == tar_edge[0]]
            elif dir_type == 'HH':
                src_edge_indices = edge_indices[edges[:, 1] == tar_edge[1]]
            else:
                raise ValueError(dir_type)
            
            for src_edge_i in src_edge_indices:
                if src_edge_i == tar_edge_i:
                    continue
                src_edge = edges[src_edge_i]
                src_vec = _get_vec(atom_poses, src_edge)
                tar_vec = _get_vec(atom_poses, tar_edge)
                super_edges.append([src_edge_i, tar_edge_i])
                angle = _get_angle(src_vec, tar_vec)
                bond_angles.append(angle)
                bond_angle_dirs.append(src_edge[1] == tar_edge[0])

        for i in range(E):
            super_edges.append([i, i])
            bond_angles.append(0.)
            bond_angle_dirs.append(i == i)

        return np.array(super_edges, dtype=np.int64), np.array(bond_angles, dtype=np.float32), bond_angle_dirs

def cons_protein_residue_graph_with_spatial_context(coords, features, sequence, theta=5.0):
    """
    构建蛋白质残基空间图，在氨基酸层面构建
    每个节点代表一个氨基酸残基
    """
    dist_matrix = distance_matrix(coords, coords)
    
    edges = [[i, i] for i in range(len(coords))]
    for i in range(len(coords)):
        for j in range(i + 1, len(coords)):
            dist = dist_matrix[i, j]
            if dist <= theta:
                edges.append([i, j])
                edges.append([j, i])

    edges = np.array(edges)
    
    bond_lengths = Compound3DKit.get_bond_lengths(edges, coords)
    
    feats_dict = {}
    feats_dict['amino_acid'] = np.array([CHARPROTSET.get(aa, 0) - 1 for aa in sequence])
    feats_dict['hyb'] = np.array([3.0] * len(coords))
    feats_dict['heavydegree'] = np.array([3.0] * len(coords))
    feats_dict['heterodegree'] = np.array([1.0] * len(coords))
    feats_dict['partialcharge'] = np.array([0.0] * len(coords))
    
    return len(coords), coords, features, feats_dict, edges, bond_lengths, sequence

def bond_node_prepare(mol, cut_dist):
    """
    准备键节点，借鉴KSGNN的bond_node_prepare
    """
    num_atoms, coords, features, features_dict, edges, bond_lengths, residue_chars = mol
    dist_mat = distance_matrix(coords, coords)
    np.fill_diagonal(dist_mat, np.inf)
    num_atoms = len(coords)

    indices = []
    dist = []
    
    for i in range(num_atoms):
        for j in range(num_atoms):
            a = dist_mat[i, j]
            if a < cut_dist:
                indices.append([i, j])
                dist.append(a)

    indices = np.array(indices, dtype=np.int64)
    dist = np.array(dist, dtype=np.float32)

    return indices, dist

aa_codes = {
    'ALA': 'A', 'CYS': 'C', 'ASP': 'D', 'GLU': 'E',
    'PHE': 'F', 'GLY': 'G', 'HIS': 'H', 'LYS': 'K',
    'ILE': 'I', 'LEU': 'L', 'MET': 'M', 'ASN': 'N',
    'PRO': 'P', 'GLN': 'Q', 'ARG': 'R', 'SER': 'S',
    'THR': 'T', 'VAL': 'V', 'TYR': 'Y', 'TRP': 'W'}

    
    
    
                
                
    
    
        
        
    
    
    
    
    
    
    
    


def _empty_graph_pair():
    """返回一对空的 a2a/bab DGL 图，字段格式与非空图一致（保证 batch 不崩溃）"""
    empty_a2a = dgl.graph(([], []), num_nodes=0)
    empty_a2a.ndata['feat'] = torch.empty(0, 29)
    empty_a2a.ndata['coord'] = torch.empty(0, 3)
    empty_a2a.ndata['residue_idx'] = torch.empty(0, dtype=torch.long)
    empty_a2a.edata['bond_len'] = torch.empty(0, dtype=torch.float32)

    empty_bab = dgl.graph(([], []), num_nodes=0)
    empty_bab.edata['bond_angle'] = torch.empty(0, dtype=torch.float32)

    return empty_a2a, empty_bab
def protein2graph(pdb_path, cutoff=5.0, target_sequence=None, start_idx=1, end_idx=None, chain_id=None):
    """
    将 PDB -> (a2a_graph, bab_graph)
    - 保留 PDB 解析（使用残基中心）
    - 支持 start_idx 和 end_idx 截断（用于PDB中只有序列的一部分）
    - 支持指定链ID（用于多链PDB文件）
    - 返回图包含稳定字段：feat, coord, residue_idx, bond_len, bond_angle
    """
    featurizer = ProteinResidueFeaturizer(save_molecule_codes=False)

    parser = PDBParser(QUIET=True)
    try:
        structure = parser.get_structure('protein', pdb_path)
    except Exception as e:
        print(f"[protein2graph] Error parsing {pdb_path}: {e}")
        return _empty_graph_pair()

    coords = []
    residue_chars = []
    residue_indices = []
    res_idx = 0

    for model in structure:
        for chain in model:
            if chain_id is not None and chain.id != chain_id:
                continue
                
            for residue in chain:
                res_idx += 1
                if start_idx == 0:
                    current_idx = res_idx - 1
                else:
                    current_idx = res_idx
                    
                if current_idx < start_idx:
                    continue
                if end_idx is not None and current_idx > end_idx:
                    break
                if target_sequence is not None and current_idx > start_idx + len(target_sequence) - 1:
                    break

                res_name = residue.get_resname()
                aa_char = aa_codes.get(res_name, "X")

                atom_coords = []
                for atom in residue:
                    coord = atom.get_coord()
                    if not np.isnan(coord).any():
                        atom_coords.append(coord)
                if len(atom_coords) == 0:
                    continue
                residue_center = np.mean(atom_coords, axis=0)
                coords.append(residue_center)
                residue_chars.append(aa_char)
                if start_idx == 0:
                    residue_indices.append(current_idx)
                else:
                    residue_indices.append(current_idx - start_idx)

    coords = np.array(coords, dtype=np.float32)
    if len(coords) == 0:
        return _empty_graph_pair()

    seq_for_feat = "".join(residue_chars)
    features, features_dict = featurizer.get_residue_features(coords, seq_for_feat, molcode=1)

    mol = cons_protein_residue_graph_with_spatial_context(coords, features, seq_for_feat, theta=cutoff)
    num_atoms, coords_out, features_out, feats_dict, edges, bond_lengths, seq_out = mol

    bond_nodes, bond_len = bond_node_prepare(mol, cutoff)

    if num_atoms <= 0:
        return _empty_graph_pair()

    bond_nodes = np.asarray(bond_nodes, dtype=np.int64)
    bond_len = np.asarray(bond_len, dtype=np.float32)

    a2a_g = dgl.graph((bond_nodes[:, 0], bond_nodes[:, 1]), num_nodes=num_atoms)
    a2a_g.ndata['feat'] = torch.FloatTensor(features_out)
    a2a_g.ndata['coord'] = torch.FloatTensor(coords_out)
    a2a_g.ndata['residue_idx'] = torch.arange(num_atoms, dtype=torch.long)
    a2a_g.edata['bond_len'] = torch.FloatTensor(bond_len)

    BondAngleGraph_edges, bond_angles, bond_angle_dirs = Compound3DKit.get_superedge_angles(bond_nodes, coords_out, dir_type='HT')
    BondAngleGraph_edges = np.asarray(BondAngleGraph_edges, dtype=np.int64)
    bond_angles = np.asarray(bond_angles, dtype=np.float32)

    num_bonds = bond_nodes.shape[0] if bond_nodes is not None else 0
    if num_bonds == 0:
        bab_g = dgl.graph(([], []), num_nodes=0)
        bab_g.edata['bond_angle'] = torch.empty(0, dtype=torch.float32)
    else:
        bab_g = dgl.graph((BondAngleGraph_edges[:, 0], BondAngleGraph_edges[:, 1]), num_nodes=num_bonds)
        bab_g.edata['bond_angle'] = torch.FloatTensor(bond_angles)

    return a2a_g, bab_g

protein_featurizer = ProteinResidueFeaturizer()

def batch_protein_3d_graphs(protein_graphs):
    """
    批量处理蛋白质图，将多个蛋白质图合并为一个批次
    """
    if not protein_graphs:
        empty_a2a = dgl.graph(([], []), num_nodes=0)
        empty_a2a.ndata['feat'] = torch.empty(0, 29)
        empty_a2a.ndata['coord'] = torch.empty(0, 3)
        empty_a2a.ndata['residue_idx'] = torch.empty(0, dtype=torch.long)
        empty_a2a.edata['bond_len'] = torch.empty(0, dtype=torch.float32)
        
        empty_bab = dgl.graph(([], []), num_nodes=0)
        empty_bab.edata['bond_angle'] = torch.empty(0, dtype=torch.float32)
        
        return empty_a2a, empty_bab
    
    a2a_graphs = [g[0] for g in protein_graphs]
    bab_graphs = [g[1] for g in protein_graphs]
    
    batch_a2a = dgl.batch(a2a_graphs)
    
    batch_bab = dgl.batch(bab_graphs)
    
    return batch_a2a, batch_bab 