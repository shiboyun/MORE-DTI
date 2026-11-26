"""Entity-wise activation subspaces for modality-specific expert gradient projection.

The routed inputs are pooled per entity and modality in each expert. Both expert
linear layers use rank-revealing QR bases and aggregate only projected modality components.
"""
import torch
import numpy as np
from scipy.linalg import qr
from models.DTIModel import Model as BaseModel, MoE, OWMExpertMLP, SparseDispatcher
from utils.dataset import CustomDataSet


def collate_entity_batch(batch):
    result = CustomDataSet.collate_fn_ngram(batch)
    for field, position in [('drug_entity_ids', 0), ('protein_entity_ids', 2)]:
        identities = {}
        ids = []
        for row in batch:
            key = row[position]  # raw SMILES or raw sequence, not label/pair ID
            if key not in identities:
                identities[key] = len(identities)
            ids.append(identities[key])
        result[field] = torch.tensor(ids, dtype=torch.long)
    return result


def entity_means(values, entity_ids):
    """One unweighted token mean per distinct entity present in this bucket."""
    _, inverse, counts = torch.unique(entity_ids, sorted=True, return_inverse=True, return_counts=True)
    sums = values.new_zeros((counts.numel(), values.shape[-1]))
    sums.index_add_(0, inverse, values)
    return sums / counts.to(values.dtype).unsqueeze(1)


def row_basis(rows):
    """Orthonormal row-space basis from reduced QR with column pivoting.

    Normalize nonzero rows, factor their transpose, and retain the leading
    numerical-rank columns of Q. SciPy/LAPACK performs the pivoted QR on CPU;
    the basis is returned on the original device and in the original dtype.
    No SVD is used, including for rank estimation or fallback.
    """
    dim = rows.shape[-1]
    if rows.shape[0] == 0:
        return rows.new_empty((dim, 0))
    norm = rows.norm(dim=1)
    rows = rows[norm > 1e-8]
    if rows.shape[0] == 0:
        return rows.new_empty((dim, 0))
    rows = rows / rows.norm(dim=1, keepdim=True)
    work = rows.detach().to(device='cpu', dtype=torch.float64 if rows.dtype == torch.float64 else torch.float32)
    q, r, _ = qr(work.numpy().T, mode='economic', pivoting=True, check_finite=True)
    diagonal = np.abs(np.diag(r))
    tol = max(rows.shape) * torch.finfo(work.dtype).eps * diagonal[0]
    rank = int(np.count_nonzero(diagonal > tol))
    return torch.from_numpy(q[:, :rank].copy()).to(device=rows.device, dtype=rows.dtype).contiguous()


class EntityMeanExpert(OWMExpertMLP):
    def forward(self, x, modal_id=0, entity_ids=None):
        if entity_ids is None or entity_ids.numel() != x.shape[0]:
            raise ValueError('Entity IDs must follow the exact dispatched token rows')
        self._current_modal_id = modal_id
        h = self.dropout(self.activation(self.fc1(x)))
        if x.shape[0] > 0:
            with torch.no_grad():
                self._modal_x[modal_id] = entity_means(x.detach(), entity_ids)
                self._modal_h[modal_id] = entity_means(h.detach(), entity_ids)
        return self.fc2(h)

    @torch.no_grad()
    def apply_owm_update(self, alpha=None):
        for layer, cache in [(self.fc1, self._modal_x), (self.fc2, self._modal_h)]:
            grad = layer.weight.grad
            if grad is None or not cache:
                continue
            total = grad.clone()
            bases = {m: row_basis(rows) for m, rows in cache.items()}
            projected = torch.zeros_like(total)
            ranks = {}
            for modality, basis in bases.items():
                proxy = (total @ basis) @ basis.t()
                other = [v for m, v in cache.items() if m != modality]
                protected = row_basis(torch.cat(other, dim=0)) if other else total.new_empty((total.shape[1], 0))
                projected.add_(proxy - (proxy @ protected) @ protected.t())
                ranks[modality] = (cache[modality].shape[0], basis.shape[1], protected.shape[1])
            grad.copy_(projected)
            self.last_entity_ranks = ranks
        self._modal_x.clear()
        self._modal_h.clear()


class EntityMeanMoE(MoE):
    def forward(self, x, train=True, loss_coef=1e-2, modalities=None, valid_mask=None):
        if self.router_type != 'permod' or not isinstance(x, list):
            raise ValueError('This trial supports the existing permod configuration only')
        total_tokens = x[0].shape[0]
        entity_ids = self.entity_ids
        if entity_ids.numel() != total_tokens:
            raise ValueError('Entity IDs must cover flattened batch positions')
        valid_indices = None
        if valid_mask is not None:
            mask = valid_mask.reshape(-1).to(x[0].device, dtype=torch.bool)
            valid_indices = mask.nonzero(as_tuple=True)[0]
            if valid_indices.numel() == 0:
                for expert in self.experts:
                    expert._modal_x.clear(); expert._modal_h.clear()
                return x[0].new_zeros((total_tokens, self.output_size)), x[0].sum() * 0.0
            x = [v.index_select(0, valid_indices) for v in x]
            entity_ids = entity_ids.index_select(0, valid_indices)
        gates, loads = self.noisy_top_k_gating(x, train, modalities=modalities)
        loss = sum(self.cv_squared(g.sum(0)) + self.cv_squared(l) for g, l in zip(gates, loads)) * loss_coef
        output = None
        for m, gate in enumerate(gates):
            dispatcher = SparseDispatcher(self.num_experts, gate, self.router_type)
            tokens = dispatcher.dispatch(x[m])
            identities = dispatcher.dispatch(entity_ids.unsqueeze(-1))
            expert_outputs = [expert(v, modal_id=m, entity_ids=ids.reshape(-1))
                              for expert, v, ids in zip(self.experts, tokens, identities)]
            combined = dispatcher.combine(expert_outputs)
            output = combined if output is None else output + combined
        if valid_indices is not None:
            output = output.new_zeros((total_tokens, output.shape[-1])).index_copy(0, valid_indices, output)
        return output, loss


class Model(BaseModel):
    def __init__(self, args, vocab_size=None):
        super().__init__(args, vocab_size)
        # No parameter construction or extra RNG consumption; checkpoint keys
        # and parameter registration order remain identical to the baseline.
        for moe in (self.drug_moe, self.protein_moe):
            moe.__class__ = EntityMeanMoE
            for expert in moe.experts:
                expert.__class__ = EntityMeanExpert

    def forward(self, mol_graph, smiles, smiles_mask, protein, protein_mask,
                protein_graph=None, drug_graph=None, return_contrastive_embeddings=False,
                drug_entity_ids=None, protein_entity_ids=None):
        for moe, ids, graph in [(self.drug_moe, drug_entity_ids, drug_graph),
                                (self.protein_moe, protein_entity_ids, protein_graph)]:
            if ids is None:
                raise ValueError('Use collate_entity_batch to supply raw entity identity')
            length = int(torch.bincount(graph.batch).max())
            moe.entity_ids = ids.to(graph.batch.device).repeat_interleave(length)
        return super().forward(mol_graph, smiles, smiles_mask, protein, protein_mask,
                               protein_graph=protein_graph, drug_graph=drug_graph,
                               return_contrastive_embeddings=return_contrastive_embeddings)
