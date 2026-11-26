import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.distributions.normal import Normal
from packaging import version
import math

from models.MPNN import MPN
from models.ProteinEncoder import AttentionPooling, Encoder
from models.SmilesCNN import SmilesEncoder
from models.MHA import MultiHeadAttention
from models.GVPEncoder import UnifiedGVPEncoder
from utils.losses import ProjectionHead


class GELUActivation(nn.Module):
    def __init__(self, use_gelu_python: bool = False):
        super().__init__()
        if version.parse(version.parse(torch.__version__).base_version) < version.parse("1.4") or use_gelu_python:
            self.act = self._gelu_python
        else:
            self.act = nn.functional.gelu

    def _gelu_python(self, input):
        return input * 0.5 * (1.0 + torch.erf(input / math.sqrt(2.0)))

    def forward(self, input):
        return self.act(input)

ACT2FN = {
    "gelu": nn.GELU(),
    "relu": nn.ReLU(),
    "sigmoid": nn.Sigmoid(),
    "tanh": nn.Tanh(),
}

class MoEConfig:
    def __init__(
        self, 
        num_experts, 
        moe_input_size,
        moe_hidden_size,
        moe_output_size,
        router_type,
        gating='softmax',
        num_modalities=1,
        top_k=4,
        disjoint_top_k=2,
        noisy_gating=True,
        dropout=0.1,
        hidden_act="gelu",
    ):
        self.num_experts = num_experts
        self.top_k = top_k
        self.disjoint_top_k = disjoint_top_k
        self.noisy_gating = noisy_gating
        self.moe_input_size = moe_input_size
        self.moe_hidden_size = moe_hidden_size
        self.moe_output_size = moe_output_size
        self.router_type = router_type
        self.num_modalities = num_modalities
        self.gating = gating
        self.dropout = dropout
        self.hidden_act = hidden_act
        self.use_owm = True
        self.owm_alpha = 1.0

class SparseDispatcher(object):
    def __init__(self, num_experts, gates, router_type):
        self._gates = gates
        self._num_experts = num_experts
        self._router_type = router_type
        sorted_experts, index_sorted_experts = torch.nonzero(gates).sort(0)
        _, self._expert_index = sorted_experts.split(1, dim=1)
        self._batch_index = torch.nonzero(gates)[index_sorted_experts[:, 1], 0]
        self._part_sizes = (gates > 0).sum(0).tolist()
        gates_exp = gates[self._batch_index.flatten()]
        self._nonzero_gates = torch.gather(gates_exp, 1, self._expert_index)

    def dispatch(self, inp):
        if isinstance(inp, list) and self._router_type == 'joint':
            inp = torch.concat(inp, dim=1)
        inp_exp = inp[self._batch_index].squeeze(1)
        return torch.split(inp_exp, self._part_sizes, dim=0)

    def combine(self, expert_out, multiply_by_gates=True):
        stitched = torch.cat(expert_out, 0)
        if multiply_by_gates:
            stitched = stitched.mul(self._nonzero_gates)
        zeros = torch.zeros(self._gates.size(0), expert_out[-1].size(1), requires_grad=True, device=stitched.device)
        combined = zeros.index_add(0, self._batch_index, stitched.float())
        return combined

class ExpertMLP(nn.Module):
    def __init__(self, config: MoEConfig, input_size: int, output_size: int, hidden_size: int):
        super(ExpertMLP, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.dropout = nn.Dropout(config.dropout)
        self.activation = ACT2FN[config.hidden_act]
        self.log_soft = nn.LogSoftmax(1)

    def forward(self, x):
        out = self.fc1(x)
        out = self.activation(out)
        out = self.dropout(out)
        out = self.fc2(out)
        return out


class OWMExpertMLP(nn.Module):
    """
    支持多模态跨模态正交梯度投影的专家 MLP。

    用法：
      forward(x, modal_id)  — 传入模态索引，分别缓存每个模态的激活
      apply_owm_update()    — backward 之后调用，执行跨模态正交投影

    参数
    ----
    config        : MoEConfig
    input_size    : int    — fc1 输入维度
    output_size   : int    — fc2 输出维度
    hidden_size   : int    — fc1 输出 / fc2 输入维度
    num_modalities: int    — 模态总数（drug=3, protein=2）
    alpha         : float  — 正则化阻尼系数，防止数值不稳定
    """

    def __init__(
        self,
        config: MoEConfig,
        input_size: int,
        output_size: int,
        hidden_size: int,
        num_modalities: int = 1,
        alpha: float = 1.0,
    ):
        super(OWMExpertMLP, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size, bias=False)
        self.fc2 = nn.Linear(hidden_size, output_size, bias=False)
        self.dropout = nn.Dropout(config.dropout)
        self.activation = ACT2FN[config.hidden_act]
        self.log_soft = nn.LogSoftmax(dim=1)
        self.alpha = alpha
        self.num_modalities = num_modalities

        self._modal_x: dict = {}
        self._modal_h: dict = {}
        self._current_modal_id: int = -1

    @staticmethod
    @torch.no_grad()
    def _build_orth_proj(R: torch.Tensor, D: int, alpha: float) -> torch.Tensor:
        """
        参数
        ----
        R     : [K, D]  其他模态均值激活组成的矩阵（K 个行向量）
        D     : int     特征维度
        alpha : float   数值稳定正则项

        返回
        ----
        P_orth : [D, D]  正交补投影矩阵，满足 P_orth = I - Q @ Q^T
        """
        device = R.device
        dtype  = R.dtype
        I = torch.eye(D, device=device, dtype=dtype)

        if R.shape[0] == 0:
            return I

        try:
            Q, _ = torch.linalg.qr(R.t(), mode='reduced')
        except Exception:
            U, S, _ = torch.linalg.svd(R.t(), full_matrices=False)
            mask = S > (alpha ** 0.5)
            Q = U[:, mask]

        P_orth = I - Q @ Q.t()
        return P_orth

    def forward(self, x: torch.Tensor, modal_id: int = 0) -> torch.Tensor:
        """
        参数
        ----
        x        : [N, input_size]  本次分发到该专家的 token
        modal_id : int              模态索引（0=smiles,1=mol,2=drug_3d 等）
        """
        self._current_modal_id = modal_id
        if x.shape[0] > 0:
            self._modal_x[modal_id] = x.detach()
        h = self.fc1(x)
        h = self.activation(h)
        h = self.dropout(h)
        if x.shape[0] > 0:
            self._modal_h[modal_id] = h.detach()
        out = self.fc2(h)
        return out

    @torch.no_grad()
    def apply_owm_update(self, alpha: float = None):
        """
        对 fc1, fc2 执行跨模态 OWM 正交梯度投影。

        要求：每个模态都已通过 forward(x, modal_id) 缓存了激活，
              且 loss.backward() 已执行（grad 已填充）。
        """
        a = alpha if alpha is not None else self.alpha
        modal_ids = list(self._modal_x.keys())
        if len(modal_ids) == 0:
            return

        device = self.fc1.weight.device
        dtype  = self.fc1.weight.dtype
        D_in   = self.fc1.weight.shape[1]
        D_hid  = self.fc2.weight.shape[1]

        if self.fc1.weight.grad is not None:
            g1_total = self.fc1.weight.grad.clone()

            g1_new = torch.zeros_like(g1_total)
            for m in modal_ids:
                x_m = self._modal_x[m]
                if x_m.shape[0] == 0:
                    continue
                r_m = x_m.mean(dim=0, keepdim=True)

                others = [self._modal_x[j].mean(dim=0)
                          for j in modal_ids if j != m
                          and self._modal_x[j].shape[0] > 0]
                if len(others) > 0:
                    R_others = torch.stack(others, dim=0)
                    P_m = self._build_orth_proj(R_others, D_in, a)
                else:
                    P_m = torch.eye(D_in, device=device, dtype=dtype)

                r_m_norm = r_m / (r_m.norm() + 1e-8)
                proj_coeff = (g1_total @ r_m_norm.t())
                g1_m_proxy = proj_coeff @ r_m_norm

                g1_m_orth = g1_m_proxy @ P_m.t()
                g1_new += g1_m_orth

            total_proxy = torch.zeros_like(g1_total)
            for m in modal_ids:
                x_m = self._modal_x[m]
                if x_m.shape[0] == 0:
                    continue
                r_m = x_m.mean(dim=0, keepdim=True)
                r_m_norm = r_m / (r_m.norm() + 1e-8)
                proj_coeff = (g1_total @ r_m_norm.t())
                total_proxy += proj_coeff @ r_m_norm
            residual = g1_total - total_proxy
            self.fc1.weight.grad.copy_(g1_new + residual)

        if self.fc2.weight.grad is not None:
            g2_total = self.fc2.weight.grad.clone()
            g2_new = torch.zeros_like(g2_total)
            for m in modal_ids:
                h_m = self._modal_h.get(m, None)
                if h_m is None or h_m.shape[0] == 0:
                    continue
                r_m = h_m.mean(dim=0, keepdim=True)

                others = [self._modal_h[j].mean(dim=0)
                          for j in modal_ids if j != m
                          and j in self._modal_h
                          and self._modal_h[j].shape[0] > 0]
                if len(others) > 0:
                    R_others = torch.stack(others, dim=0)
                    P_m = self._build_orth_proj(R_others, D_hid, a)
                else:
                    P_m = torch.eye(D_hid, device=device, dtype=dtype)

                r_m_norm = r_m / (r_m.norm() + 1e-8)
                proj_coeff = (g2_total @ r_m_norm.t())
                g2_m_proxy = proj_coeff @ r_m_norm
                g2_m_orth  = g2_m_proxy @ P_m.t()
                g2_new += g2_m_orth

            total_proxy2 = torch.zeros_like(g2_total)
            for m in modal_ids:
                h_m = self._modal_h.get(m, None)
                if h_m is None or h_m.shape[0] == 0:
                    continue
                r_m = h_m.mean(dim=0, keepdim=True)
                r_m_norm = r_m / (r_m.norm() + 1e-8)
                proj_coeff = (g2_total @ r_m_norm.t())
                total_proxy2 += proj_coeff @ r_m_norm
            residual2 = g2_total - total_proxy2
            self.fc2.weight.grad.copy_(g2_new + residual2)

        self._modal_x.clear()
        self._modal_h.clear()


    

        
        
            


            
        
            








            
            


        
            
            
            
            
            
            
            
            

            
            
            
                                          
            
            
                         
            
            


        
        



        
        




import torch
import torch.nn as nn
import numpy as np
from torch.distributions import Normal

class MoE(nn.Module):
    def __init__(self, config: MoEConfig):
        super(MoE, self).__init__()
        self.noisy_gating = config.noisy_gating
        self.num_experts = config.num_experts
        self.output_size = config.moe_output_size
        self.input_size = config.moe_input_size
        self.hidden_size = config.moe_hidden_size
        self.k = config.top_k
        self.disjoint_k = config.disjoint_top_k
        self.router_type = config.router_type
        self.num_modalities = config.num_modalities
        self.gating = config.gating

        if self.router_type == 'disjoint':
            p_w_gate = [
                nn.Parameter(torch.empty(self.input_size,
                                         self.num_experts // self.num_modalities))
                for _ in range(self.num_modalities)
            ]
            p_w_noise = [
                nn.Parameter(torch.empty(self.input_size,
                                         self.num_experts // self.num_modalities))
                for _ in range(self.num_modalities)
            ]
            self.w_gate = nn.ParameterList(p_w_gate)
            self.w_noise = nn.ParameterList(p_w_noise)
        elif self.router_type == 'permod':
            p_w_gate = [nn.Parameter(torch.empty(self.input_size, self.num_experts))
                        for _ in range(self.num_modalities)]
            p_w_noise = [nn.Parameter(torch.empty(self.input_size, self.num_experts))
                         for _ in range(self.num_modalities)]
            self.w_gate = nn.ParameterList(p_w_gate)
            self.w_noise = nn.ParameterList(p_w_noise)
        else:
            self.w_gate = nn.Parameter(torch.empty(self.input_size, self.num_experts))
            self.w_noise = nn.Parameter(torch.empty(self.input_size, self.num_experts))

        _use_owm = getattr(config, 'use_owm', True)
        _owm_alpha = getattr(config, 'owm_alpha', 0.5)
        self.use_owm = _use_owm

        def _make_expert(in_dim):
            if _use_owm:
                return OWMExpertMLP(
                    config, in_dim, self.output_size, self.hidden_size,
                    num_modalities=self.num_modalities,
                    alpha=_owm_alpha,
                )
            else:
                return ExpertMLP(config, in_dim, self.output_size, self.hidden_size)

        if self.router_type == 'disjoint':
            sub_in = self.input_size
            sub_exp = self.num_experts // self.num_modalities
            self.experts = nn.ModuleList(
                nn.ModuleList([_make_expert(sub_in) for _ in range(sub_exp)])
                for _ in range(self.num_modalities)
            )
        else:
            self.experts = nn.ModuleList(
                [_make_expert(self.input_size) for _ in range(self.num_experts)]
            )

        def _init_param(p):
            with torch.no_grad():
                if p.ndim >= 2:
                    nn.init.normal_(p, mean=0.0, std=1e-2)
                else:
                    nn.init.constant_(p, 0.0)

        if self.router_type in ('disjoint', 'permod'):
            for p in self.w_gate:
                _init_param(p)
            for p in self.w_noise:
                _init_param(p)
        else:
            _init_param(self.w_gate)
            _init_param(self.w_noise)

        self.softplus = nn.Softplus()
        self.softmax = nn.Softmax(dim=1)
        self.register_buffer("mean", torch.tensor([0.0]))
        self.register_buffer("std", torch.tensor([1.0]))

        assert (self.k <= self.num_experts)

        self.last_gate_stats = None
        self.last_cross_fused = None

    def apply_owm_updates(self, alpha: float = None):
        """
        对所有 OWMExpertMLP 专家执行 OWM 梯度正交投影。
        仅当 use_owm=True 时有效；普通 ExpertMLP 专家调用为空操作。
        """
        if not self.use_owm:
            return
        for module in self.modules():
            if isinstance(module, OWMExpertMLP):
                module.apply_owm_update(alpha=alpha)

    def cv_squared(self, x):
        eps = 1e-10
        x = x.float()
        if x.numel() <= 1:
            return torch.tensor(0.0, device=x.device)
        var = x.var(unbiased=False)
        mean = x.mean()
        return var / (mean * mean + eps)

    def _gates_to_load(self, gates):
        return (gates > 0).sum(0).float()

    def _prob_in_top_k(self, clean_values, noisy_values, noise_stddev, noisy_top_values, k):
        B, E = clean_values.shape
        device = clean_values.device

        if torch.all(noise_stddev.abs() < 1e-8):
            if noisy_top_values.size(1) >= k:
                kth = noisy_top_values[:, k - 1:k]
                return (noisy_values > kth).float()
            else:
                return (noisy_values >= noisy_values.max(dim=1, keepdim=True)[0]).float()

        if noisy_top_values.size(1) >= k:
            kth_threshold = noisy_top_values[:, k - 1:k]
        else:
            kth_threshold = noisy_top_values[:, -1:].clone()

        threshold = kth_threshold.expand(-1, E)
        noise_stddev_safe = torch.clamp(noise_stddev, min=1e-6, max=1e3)

        normal = Normal(self.mean.to(device), self.std.to(device))
        z = (clean_values - threshold) / noise_stddev_safe
        prob = normal.cdf(z)
        prob = torch.where(torch.isnan(prob), (noisy_values > threshold).float(), prob)
        return prob

    def _get_logits(self, x, train, noise_epsilon, idx=None):
        if idx is not None:
            w_gate = self.w_gate[idx].to(x.device)
            w_noise = self.w_noise[idx].to(x.device)
        else:
            w_gate = self.w_gate
            w_noise = self.w_noise

        if x.size(-1) != w_gate.size(0):
            raise RuntimeError(f"_get_logits dim mismatch: x.last={x.size(-1)}, w_gate.dim0={w_gate.size(0)}")

        if self.gating == 'softmax':
            clean_logits = x @ w_gate
        elif self.gating == 'laplace':
            clean_logits = -torch.cdist(x, torch.t(w_gate))
        elif self.gating == 'gaussian':
            clean_logits = -torch.pow(torch.cdist(x, torch.t(w_gate)), 2)
        else:
            raise ValueError(f"Unknown gating: {self.gating}")

        if self.noisy_gating:
            raw_noise = x @ w_noise
            noise_stddev = self.softplus(raw_noise) + noise_epsilon
            noise_stddev = torch.clamp(noise_stddev, min=1e-6, max=1e3)
            noisy_logits = clean_logits + torch.randn_like(clean_logits) * noise_stddev
            logits = noisy_logits
        else:
            logits = clean_logits
            noisy_logits = clean_logits
            noise_stddev = torch.zeros_like(clean_logits, device=clean_logits.device)

        return logits, clean_logits, noisy_logits, noise_stddev

    def _top_k_gating(self, logits, clean_logits, noisy_logits, noise_stddev, k):
        m = min(k + 1, logits.size(1))
        top_logits, top_indices = logits.topk(m, dim=1)
        top_k_logits = top_logits[:, :k]
        top_k_indices = top_indices[:, :k]

        if self.gating == 'softmax':
            top_k_gates = self.softmax(top_k_logits)
        else:
            top_k_gates = torch.exp(top_k_logits - torch.logsumexp(top_k_logits, dim=1, keepdim=True))

        zeros = torch.zeros_like(logits)
        gates = zeros.scatter(1, top_k_indices, top_k_gates)

        if self.noisy_gating and k < self.num_experts and torch.any(noise_stddev > 1e-8):
            try:
                prob_mat = self._prob_in_top_k(clean_logits, noisy_logits, noise_stddev, top_logits, k)
                load = prob_mat.sum(0)
                if torch.any(torch.isnan(load)):
                    load = self._gates_to_load(gates)
            except Exception:
                load = self._gates_to_load(gates)
        else:
            load = self._gates_to_load(gates)

        return gates, load

    def noisy_top_k_gating(self, x, train, noise_epsilon=1e-2, modalities=None):
        if self.router_type == 'joint':
            if isinstance(x, list):
                embeddings = torch.concat(x, dim=1)
            else:
                embeddings = x
            logits, clean_logits, noisy_logits, noise_stddev = self._get_logits(embeddings, train, noise_epsilon)
            gates, load = self._top_k_gating(logits, clean_logits, noisy_logits, noise_stddev, self.k)
            self.last_gate_stats = {'gates': gates.detach().cpu(), 'load': load.detach().cpu()}
            return gates, load
        else:
            all_gates, all_loads = [], []
            for i in range(self.num_modalities):
                xi = x[i]
                logits, clean_logits, noisy_logits, noise_stddev = self._get_logits(xi, train, noise_epsilon, idx=i)
                if self.router_type == 'permod':
                    gates, load = self._top_k_gating(logits, clean_logits, noisy_logits, noise_stddev, self.k)
                else:
                    gates, load = self._top_k_gating(logits, clean_logits, noisy_logits, noise_stddev, self.disjoint_k)
                all_gates.append(gates)
                all_loads.append(load)
            self.last_gate_stats = {'gates': [g.detach().cpu() for g in all_gates],
                                    'load': [l.detach().cpu() for l in all_loads]}
            return all_gates, all_loads

    def forward(self, x, train=True, loss_coef=1e-2, modalities=None):
        """
        x: joint -> tensor or list (will concat)
           permod/disjoint -> list of modality tensors (len == num_modalities)
        Returns: y (fused output, same shape as single expert combine output), aux_loss (scalar)
        """
        gates, load = self.noisy_top_k_gating(x, train, modalities=modalities)

        device = next(self.parameters()).device
        total_loss = torch.tensor(0.0, device=device)

        if isinstance(gates, list):
            total_loss_val = 0.0
            sub_experts = self.num_experts // self.num_modalities if self.router_type == 'disjoint' else self.num_experts
            for g, l in zip(gates, load):
                total_loss_val = total_loss_val + self.cv_squared(g.sum(0)) + self.cv_squared(l)
            total_loss = total_loss_val * loss_coef

            y_accum = None
            for j, g in enumerate(gates):
                disp_num_experts = sub_experts if self.router_type == 'disjoint' else self.num_experts
                dispatcher = SparseDispatcher(disp_num_experts, g, self.router_type)
                expert_inputs = dispatcher.dispatch(x[j])

                expert_outputs = []
                def _call_expert(expert, inp, modal_id):
                    if isinstance(expert, OWMExpertMLP):
                        return expert(inp, modal_id=modal_id)
                    return expert(inp)

                if isinstance(expert_inputs, (list, tuple)) and len(expert_inputs) == (disp_num_experts if self.router_type != 'disjoint' else (self.num_experts // self.num_modalities)):
                    for idx_e, inp in enumerate(expert_inputs):
                        if self.router_type == 'disjoint':
                            expert_outputs.append(_call_expert(self.experts[j][idx_e], inp, j))
                        else:
                            expert_outputs.append(_call_expert(self.experts[idx_e], inp, j))
                else:
                    for idx_e, inp in enumerate(expert_inputs):
                        if self.router_type == 'disjoint':
                            module_idx = idx_e % (self.num_experts // self.num_modalities)
                            expert_outputs.append(_call_expert(self.experts[j][module_idx], inp, j))
                        else:
                            module_idx = idx_e % self.num_experts
                            expert_outputs.append(_call_expert(self.experts[module_idx], inp, j))

                combined = dispatcher.combine(expert_outputs)
                if y_accum is None:
                    y_accum = combined
                else:
                    y_accum = y_accum + combined

            y = y_accum
        else:
            total_loss = (self.cv_squared(gates.sum(0)) + self.cv_squared(load)) * loss_coef
            dispatcher = SparseDispatcher(self.num_experts, gates, self.router_type)
            expert_inputs = dispatcher.dispatch(x)
            expert_outputs = []
            if isinstance(expert_inputs, (list, tuple)) and len(expert_inputs) == self.num_experts:
                for i in range(self.num_experts):
                    expert_outputs.append(self.experts[i](expert_inputs[i]))
            else:
                for idx_e, inp in enumerate(expert_inputs):
                    module_idx = idx_e % self.num_experts
                    expert_outputs.append(self.experts[module_idx](inp))

            y = dispatcher.combine(expert_outputs)

        try:
            self.last_cross_fused = y.detach().cpu()
        except Exception:
            self.last_cross_fused = None

        return y, total_loss


class CrossSeNetAttention(nn.Module):
    def __init__(self, input_dim, reduction_ratio=16):
        super().__init__()
        self.squeeze = nn.Linear(input_dim, input_dim // reduction_ratio)
        self.excitation = nn.Linear(input_dim // reduction_ratio, input_dim)
        self.attention_polling = AttentionPooling(input_dim)

    def forward(self, src, tgt, tgt_mask):
        squeeze_output = self.attention_polling(tgt, tgt_mask)
        squeeze_output = F.relu(self.squeeze(squeeze_output))
        excitation_output = torch.sigmoid(self.excitation(squeeze_output)).unsqueeze(1)
        return src * excitation_output


class LocalAttention(nn.Module):
    def __init__(self, input_dim, window_size=5):
        super(LocalAttention, self).__init__()
        self.input_dim = input_dim
        self.window_size = window_size

        self.query_projection = nn.Linear(input_dim, input_dim)
        self.key_projection = nn.Linear(input_dim, input_dim)

    def forward(self, x, mask=None):
        seq_len = x.size(1)
        attention_scores = torch.zeros(seq_len, seq_len).to(x.device)

        for t in range(seq_len):
            start = max(0, t - self.window_size)
            end = min(seq_len, t + self.window_size)

            query = self.query_projection(x[:, t, :]).unsqueeze(1)
            keys = self.key_projection(x[:, start:end, :])

            scores = torch.matmul(query, keys.permute(0, 2, 1))
            attention_scores[t, start:end] = scores.squeeze(1)

        if mask is not None:
            attention_scores.masked_fill_(mask == 0, float('-inf'))

        attention_weights = F.softmax(attention_scores, dim=1)
        output = torch.matmul(attention_weights.unsqueeze(1), x).squeeze(1)

        return output


def swiglu(x, dim):
    x = torch.chunk(x, 2, dim=dim)
    return F.silu(x[0]) * x[1]







        






            



        
        
        

                
                
        

        
        
            
            
            
            

        
        





class Model(nn.Module):
    def __init__(self, args, vocab_size=None):
        super().__init__()
        """ protein """
        self.protein_encoder = Encoder(
            args=args, vocab_size=vocab_size, hid_dim=args.protein_hidden_size, n_layers=3, kernel_size=7, dropout=0.1
        )

        """ protein 3D graph encoder - 使用统一的 GVP 编码器 """
        self.protein_3d_encoder = UnifiedGVPEncoder(
            node_in_dim=(646, 3),
            node_h_dim=(args.protein_hidden_size, 32),
            edge_in_dim=(32, 1),
            edge_h_dim=(32, 1),
            num_layers=3,
            drop_rate=0.1
        )

        """ drug """
        self.drug_encoder = MPN(args)
        self.smiles_encoder = SmilesEncoder(args, 70, hid_dim=args.hidden_size, n_layers=3, kernel_size=5, dropout=0.1)

        self.atom_mlp = nn.Linear(args.hidden_size * 2, args.hidden_size)
        self.bond_mlp = nn.Linear(args.hidden_size * 2, args.hidden_size)
        self.mol_mlp = nn.Linear(args.hidden_size * 2, args.hidden_size)
        self.smile_cross_seq_mlp = nn.Linear(args.hidden_size * 2, args.hidden_size)
        self.smile_cross_pro3d_mlp = nn.Linear(args.hidden_size * 2, args.hidden_size)
        self.mol_cross_seq_mlp = nn.Linear(args.hidden_size * 2, args.hidden_size)
        self.mol_cross_pro3d_mlp = nn.Linear(args.hidden_size * 2, args.hidden_size)
        self.drug3d_cross_seq_mlp = nn.Linear(args.hidden_size * 2, args.hidden_size)
        self.drug3d_cross_pro3d_mlp = nn.Linear(args.hidden_size * 2, args.hidden_size)

        """ drug 3D graph encoder - 使用统一的 GVP 编码器 """
        drug_node_in_dim = getattr(args, 'drug_node_feature_dim', 450)
        self.drug_3d_encoder = UnifiedGVPEncoder(
            node_in_dim=[drug_node_in_dim, 1],
            node_h_dim=[args.hidden_size, 32],
            edge_in_dim=[16, 1],
            edge_h_dim=[32, 1],
            num_layers=3,
            drop_rate=0.1
        )

        self.protein_fusion = nn.Linear(args.protein_hidden_size * 2, args.protein_hidden_size)

        """ 对比学习投影头（SimCLR风格） - 现在为 5 个模态各自建立投影头 """
        self.seq_projection_head = ProjectionHead(
            input_dim=args.protein_hidden_size, hidden_dim=256, output_dim=args.protein_hidden_size, dropout=0.1
        )
        self.struct_projection_head = ProjectionHead(
            input_dim=args.protein_hidden_size, hidden_dim=256, output_dim=args.protein_hidden_size, dropout=0.1
        )
        self.mol_projection_head = ProjectionHead(
            input_dim=args.hidden_size, hidden_dim=256, output_dim=args.hidden_size, dropout=0.1
        )
        self.smiles_projection_head = ProjectionHead(
            input_dim=args.hidden_size, hidden_dim=256, output_dim=args.hidden_size, dropout=0.1
        )
        self.drug_3d_projection_head = ProjectionHead(
            input_dim=args.hidden_size, hidden_dim=256, output_dim=args.hidden_size, dropout=0.1
        )

        self.drug_3d_layerNorm = nn.LayerNorm(args.hidden_size)
        self.bond_layerNorm = nn.LayerNorm(args.hidden_size)
        self.smiles_layerNorm = nn.LayerNorm(args.hidden_size)
        self.mol_layerNorm = nn.LayerNorm(args.hidden_size)
        self.drug_layerNorm = nn.LayerNorm(args.hidden_size)

        self.protein_layerNorm = nn.LayerNorm(args.hidden_size)
        self.protein_layerNorm_2 = nn.LayerNorm(args.hidden_size)
        self.seq_layerNorm = nn.LayerNorm(args.hidden_size)

        self.drug_3d_attention_pooling = AttentionPooling(args.hidden_size)
        self.bond_attention_pooling = AttentionPooling(args.hidden_size)
        self.smiles_attention_pooling = AttentionPooling(args.hidden_size)
        self.drug_attention_pooling = AttentionPooling(args.hidden_size)
        self.protein_attention_pooling = AttentionPooling(args.hidden_size)
        self.protein_struct_attention_pooling = AttentionPooling(args.hidden_size)

        self.smile_cross_seq_attention_pooling = AttentionPooling(args.hidden_size)
        self.smile_cross_pro3d_attention_pooling = AttentionPooling(args.hidden_size)
        self.mol_cross_seq_attention_pooling = AttentionPooling(args.hidden_size)
        self.mol_cross_pro3d_attention_pooling = AttentionPooling(args.hidden_size)
        self.drug3d_cross_seq_attention_pooling = AttentionPooling(args.hidden_size)
        self.drug3d_cross_pro3d_attention_pooling = AttentionPooling(args.hidden_size)

        self.protein_attention_pooling = AttentionPooling(args.hidden_size)
        self.mol_attention_pooling = AttentionPooling(args.hidden_size)


        use_noisy_gating = getattr(args, 'use_noisy_gating', False)
        
        drug_moe_config = MoEConfig(
            num_experts=6,
            moe_input_size=args.hidden_size,
            moe_hidden_size=args.hidden_size * 2,
            moe_output_size=args.hidden_size,
            router_type='permod',
            num_modalities=3,
            top_k=3,
            noisy_gating=False,
            dropout=0.1,
            hidden_act='gelu',
            gating='softmax',
        )
        self.drug_moe = MoE(drug_moe_config)
        
        protein_moe_config = MoEConfig(
            num_experts=4,
            moe_input_size=args.protein_hidden_size,
            moe_hidden_size=args.protein_hidden_size * 2,
            moe_output_size=args.protein_hidden_size,
            router_type='permod',
            num_modalities=2,
            top_k=2,
            noisy_gating=False,
            dropout=0.1,
            hidden_act='gelu',
            gating='gaussian'
        )
        self.protein_moe = MoE(protein_moe_config)
        self.atom_smiles_attention = MultiHeadAttention(embed_dim=args.hidden_size, num_heads=8, dropout=0.1, bias=True)
        self.bond_smiles_attention = MultiHeadAttention(embed_dim=args.hidden_size, num_heads=8, dropout=0.1, bias=True)
        self.mol_cross_seq_attention = MultiHeadAttention(embed_dim=args.hidden_size, num_heads=8, dropout=0.1, bias=True)
        self.mol_cross_pro3d_attention = MultiHeadAttention(embed_dim=args.hidden_size, num_heads=8, dropout=0.1, bias=True)
        self.drug3d_cross_seq_attention = MultiHeadAttention(embed_dim=args.hidden_size, num_heads=8, dropout=0.1, bias=True)
        self.drug3d_cross_pro3d_attention = MultiHeadAttention(embed_dim=args.hidden_size, num_heads=8, dropout=0.1, bias=True)
        self.smiles_mol_attention = MultiHeadAttention(embed_dim=args.hidden_size, num_heads=8, dropout=0.1, bias=True)
        self.smiles_drug3d_attention = MultiHeadAttention(embed_dim=args.hidden_size, num_heads=8, dropout=0.1, bias=True)
        self.seq_protein3d_attention = MultiHeadAttention(embed_dim=args.hidden_size, num_heads=8, dropout=0.1, bias=True)
        self.protein_3d_attention = MultiHeadAttention(embed_dim=args.hidden_size, num_heads=8, dropout=0.1, bias=True)
        self.drug_protein_attention = MultiHeadAttention(embed_dim=args.hidden_size, num_heads=8, dropout=0.1, bias=True)
        self.protein_drug_attention = MultiHeadAttention(embed_dim=args.hidden_size, num_heads=8, dropout=0.1, bias=True)

        self.interaction_layer = nn.Sequential(
            nn.Linear(args.hidden_size * 2, args.hidden_size * 4),
            nn.LeakyReLU(),
            nn.Dropout(0.1),
            nn.Linear(args.hidden_size * 4, args.hidden_size * 2),
            nn.LeakyReLU(),
            nn.Dropout(0.1),
            nn.Linear(args.hidden_size * 2, args.hidden_size),
            nn.LeakyReLU(),
            nn.Dropout(0.1),
            nn.Linear(args.hidden_size, 2)
        )

        self.max_grad_norm = getattr(args, 'max_grad_norm', 1.0)
        
        self.moe_gate_weight = getattr(args, 'moe_gate_weight', 0.1)


    def forward(self, mol_graph, smiles, smiles_mask, protein, protein_mask, protein_graph=None, drug_graph=None, return_contrastive_embeddings=False):
        self.gate_loss = 0.0

        """ drug modalities """
        atom_embed, atom_mask, bond_embed, bond_mask = self.drug_encoder(mol_graph)
        smiles_embed = self.smiles_encoder(smiles)

        mol_embed = atom_embed + bond_embed
        drug_3d_embed = None
        drug_3d_mask = None
        if drug_graph is not None:
            drug_3d_embed, drug_3d_mask = self.drug_3d_encoder(drug_graph, batch=drug_graph.batch)
        else:
            drug_3d_embed = mol_embed
            drug_3d_mask = atom_mask
            print("药物构象缺失标识")

        def mean_pooling(features, mask):
            """
            Args:
                features: [batch, seq_len, hidden]
                mask: [batch, seq_len] (1 for valid, 0 for padding)
            Returns:
                pooled: [batch, hidden]
            """
            mask_expanded = mask.unsqueeze(-1).float()
            sum_features = (features * mask_expanded).sum(dim=1)
            valid_length = mask_expanded.sum(dim=1)
            pooled = sum_features / (valid_length + 1e-8)
            return pooled

        protein_seq_embed = self.protein_encoder(protein, protein_mask)
        protein_3d_embed, protein_3d_mask = self.protein_3d_encoder(protein_graph, batch=protein_graph.batch)

        smiles_embed = self.smiles_layerNorm(smiles_embed)
        mol_embed = self.mol_layerNorm(mol_embed)
        if drug_3d_embed is not None:
            drug_3d_embed = self.drug_3d_layerNorm(drug_3d_embed)
        protein_seq_embed = self.seq_layerNorm(protein_seq_embed)
        protein_3d_embed = self.protein_layerNorm_2(protein_3d_embed)

        drug_3d_proj = mean_pooling(self.drug_3d_projection_head(drug_3d_embed), drug_3d_mask)
        smiles_proj = mean_pooling(self.smiles_projection_head(smiles_embed), smiles_mask)
        mol_proj = mean_pooling(self.mol_projection_head(mol_embed), atom_mask)
        seq_proj = mean_pooling(self.seq_projection_head(protein_seq_embed), protein_mask)
        struct_proj = mean_pooling(self.struct_projection_head(protein_3d_embed), protein_3d_mask)

        smiles_embed = self.smiles_mol_attention(
            drug_3d_embed, smiles_embed, smiles_embed, key_padding_mask=(smiles_mask == 0), need_weights=False
        )[0]
        mol_embed = self.smiles_drug3d_attention(
            drug_3d_embed, mol_embed, mol_embed, key_padding_mask=(atom_mask == 0), need_weights=False
        )[0]
        protein_seq_embed = self.seq_protein3d_attention(
            protein_3d_embed, protein_seq_embed, protein_seq_embed, key_padding_mask=(protein_mask == 0), need_weights=False
        )[0]


        smiles_pooled = mean_pooling(smiles_embed, drug_3d_mask)
        mol_pooled = mean_pooling(mol_embed, drug_3d_mask)

        if drug_3d_embed is not None and drug_3d_mask is not None:
            drug_3d_pooled = mean_pooling(drug_3d_embed, drug_3d_mask)
        else:
            drug_3d_pooled = mol_pooled
        seq_pooled = mean_pooling(protein_seq_embed, protein_3d_mask)
        struct_pooled = mean_pooling(protein_3d_embed, protein_3d_mask)

        total_diff = None
        B, L_smiles, H = mol_embed.shape
        B, L_seq, H = protein_seq_embed.shape

        smiles_flat = smiles_embed.reshape(B * L_smiles, H)
        mol_flat = mol_embed.reshape(B * L_smiles, H)
        drug3d_flat = drug_3d_embed.reshape(B * L_smiles, H)
        seq_flat = protein_seq_embed.reshape(B * L_seq, H)
        pro3d_flat = protein_3d_embed.reshape(B * L_seq, H)

        drug_modalities = [
            smiles_flat,
            mol_flat,
            drug3d_flat
        ]

        drug_fused_flat, drug_gate_loss = self.drug_moe(
            drug_modalities,
            train=self.training,
            loss_coef=1e-2,
            valid_mask=drug_3d_mask.reshape(-1)
        )

        protein_modalities = [
            seq_flat,
            pro3d_flat
        ]

        protein_fused_flat, protein_gate_loss = self.protein_moe(
            protein_modalities,
            train=self.training,
            loss_coef=1e-2,
            valid_mask=protein_3d_mask.reshape(-1)
        )

        drug_fused_batch = drug_fused_flat.reshape(B, L_smiles, H)
        drug_fused_batch = self.drug_layerNorm(drug_fused_batch)
        protein_fused_batch = protein_fused_flat.reshape(B, L_seq, H)
        protein_fused_batch = self.protein_layerNorm(protein_fused_batch)

        self.gate_loss = drug_gate_loss + protein_gate_loss
        drug_cross_embed = self.drug_protein_attention(
            drug_fused_batch, protein_fused_batch, protein_fused_batch, key_padding_mask=(protein_3d_mask == 0), need_weights=False
        )[0]
        protein_cross_embed = self.protein_drug_attention(
            protein_fused_batch, drug_fused_batch, drug_fused_batch, key_padding_mask=(drug_3d_mask == 0), need_weights=False
        )[0]

        drug_embed = self.drug_attention_pooling(drug_cross_embed, drug_3d_mask)
        protein_embed = self.protein_attention_pooling(protein_cross_embed, protein_3d_mask)
        pair_embed = torch.cat([drug_embed, protein_embed], dim=-1)
        output = self.interaction_layer(pair_embed)

        if return_contrastive_embeddings:
            return output, seq_proj, struct_proj, smiles_proj, mol_proj, drug_3d_proj
        else:
            return output














        
        


        























