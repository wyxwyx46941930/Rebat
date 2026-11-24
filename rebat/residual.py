from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import torch
from torch import Tensor, nn
from .graph_ops import discrete_projection, full_mask, relax_adjacency, symmetrize, zero_diagonal
from .models import DenseEquivariantEncoder


class ZeroOutputMLP(nn.Module):

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.hidden1 = nn.Linear(input_dim, hidden_dim)
        self.hidden2 = nn.Linear(hidden_dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, output_dim)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x: Tensor) -> Tensor:
        x = torch.relu(self.hidden1(x))
        x = torch.relu(self.hidden2(x))
        return self.output(x)


@dataclass
class RefinedBasisBatch:
    adjacency_logits: Tensor
    adj_rel: Tensor
    feature_parameters: Tensor
    x: Tensor
    mask: Tensor
    labels: Tensor
    resolutions: Tensor
    edge_budgets: Tensor
    adj_hard: Optional[Tensor] = None

    def project(self) -> Tensor:
        if self.adj_hard is None:
            self.adj_hard = discrete_projection(self.adjacency_logits, self.edge_budgets)
        return self.adj_hard

    def detached(self) -> 'RefinedBasisBatch':
        return RefinedBasisBatch(**{key: (value.detach() if isinstance(value, Tensor) else value) for key, value in self.__dict__.items()})


def _features(feature_type: str, parameters: Tensor) -> Tensor:
    return parameters if feature_type == 'continuous' else torch.softmax(parameters, dim=-1)


class _RefinerBase(nn.Module):

    def __init__(self, *, feature_type: str, rho_a: float, rho_x: float, relaxation: str, relaxation_temperature: float) -> None:
        super().__init__()
        if feature_type not in {'continuous', 'categorical'}:
            raise ValueError('feature_type must be continuous or categorical (mixed schemas need an explicit channel split)')
        self.feature_type = feature_type
        self.rho_a = float(rho_a)
        self.rho_x = float(rho_x)
        self.relaxation = relaxation
        self.relaxation_temperature = float(relaxation_temperature)

    def _finish(self, *, delta_h: Tensor, delta_feature: Tensor, source_adjacency_logits: Tensor, source_feature_parameters: Tensor, labels: Tensor, resolutions: Tensor, edge_budgets: Tensor, mask: Tensor, project: bool) -> RefinedBasisBatch:
        refined_logits = source_adjacency_logits + delta_h
        parameters = source_feature_parameters + delta_feature
        hard = discrete_projection(refined_logits, edge_budgets) if (project or self.relaxation == 'straight_through') else None
        rel = relax_adjacency(refined_logits, edge_budgets, mode=self.relaxation, temperature=self.relaxation_temperature, hard=hard)
        return RefinedBasisBatch(adjacency_logits=refined_logits, adj_rel=rel, feature_parameters=parameters, x=_features(self.feature_type, parameters), mask=mask, labels=labels, resolutions=resolutions, edge_budgets=edge_budgets, adj_hard=hard)

    @staticmethod
    def _check_source(feature_type: str, source_feature_parameters: Tensor, source_x: Tensor | None) -> Tensor:
        reconstructed = _features(feature_type, source_feature_parameters)
        if source_x is not None and not torch.equal(source_x, reconstructed):
            raise ValueError('Released source features disagree with source feature parameters')
        return reconstructed


class SharedEquivariantResidual(_RefinerBase):

    def __init__(self, *, input_dim: int, num_resolutions: int, feature_type: str, hidden_dim: int, num_layers: int, resolution_embedding_dim: int, rho_a: float, rho_x: float, relaxation: str='budgeted_sigmoid', relaxation_temperature: float=1.0, update_topology: bool=True, update_features: bool=True) -> None:
        super().__init__(feature_type=feature_type, rho_a=rho_a, rho_x=rho_x, relaxation=relaxation, relaxation_temperature=relaxation_temperature)
        self.update_topology = bool(update_topology)
        self.update_features = bool(update_features)
        self.input_dim = input_dim
        self.resolution_embedding = nn.Embedding(num_resolutions, resolution_embedding_dim)
        self.encoder = DenseEquivariantEncoder(input_dim=input_dim, resolution_dim=resolution_embedding_dim, hidden_dim=hidden_dim, num_layers=num_layers)
        self.adjacency_head = ZeroOutputMLP(3 * hidden_dim + resolution_embedding_dim, hidden_dim, 1)
        self.feature_head = ZeroOutputMLP(hidden_dim + resolution_embedding_dim, hidden_dim, input_dim)

    def raw_heads(self, *, source_adj_hard: Tensor, source_x: Tensor, mask: Tensor, resolutions: Tensor) -> tuple[Tensor, Tensor]:
        n = source_adj_hard.shape[-1]
        embedding = self.resolution_embedding(resolutions)
        z = self.encoder(source_adj_hard, source_x, mask, embedding)
        z_i = z.unsqueeze(2).expand(-1, -1, n, -1)
        z_j = z.unsqueeze(1).expand(-1, n, -1, -1)
        e_pair = embedding[:, None, None, :].expand(-1, n, n, -1)
        pair_features = torch.cat([z_i + z_j, (z_i - z_j).abs(), z_i * z_j, e_pair], dim=-1)
        node_features = torch.cat([z, embedding.unsqueeze(1).expand(-1, n, -1)], dim=-1)
        return self.adjacency_head(pair_features).squeeze(-1), self.feature_head(node_features)

    def forward(self, *, source_adj_hard: Tensor, source_adjacency_logits: Tensor, source_feature_parameters: Tensor, source_x: Tensor | None=None, labels: Tensor, resolutions: Tensor, edge_budgets: Tensor, mask: Tensor | None=None, project: bool=False, return_raw_heads: bool=False):
        batch_size, n, _ = source_adj_hard.shape
        mask = full_mask(batch_size, n, source_adj_hard.device) if mask is None else mask
        source_x = self._check_source(self.feature_type, source_feature_parameters, source_x) if not return_raw_heads else (source_x if source_x is not None else _features(self.feature_type, source_feature_parameters))
        if return_raw_heads:
            return self.raw_heads(source_adj_hard=source_adj_hard, source_x=source_x, mask=mask, resolutions=resolutions)
        if not (self.update_topology or self.update_features):
            raise ValueError('At least one refiner channel must be updated')
        embedding = self.resolution_embedding(resolutions)
        z = self.encoder(source_adj_hard, source_x, mask, embedding)
        z_i = z.unsqueeze(2).expand(-1, -1, n, -1)
        z_j = z.unsqueeze(1).expand(-1, n, -1, -1)
        e_pair = embedding[:, None, None, :].expand(-1, n, n, -1)
        pair_features = torch.cat([z_i + z_j, (z_i - z_j).abs(), z_i * z_j, e_pair], dim=-1)
        if self.update_topology:
            delta_h = zero_diagonal(symmetrize(self.rho_a * torch.tanh(self.adjacency_head(pair_features).squeeze(-1))))
        else:
            delta_h = torch.zeros_like(source_adjacency_logits)
        if self.update_features:
            node_features = torch.cat([z, embedding.unsqueeze(1).expand(-1, n, -1)], dim=-1)
            delta_feature = self.rho_x * torch.tanh(self.feature_head(node_features))
        else:
            delta_feature = torch.zeros_like(source_feature_parameters)
        return self._finish(delta_h=delta_h, delta_feature=delta_feature, source_adjacency_logits=source_adjacency_logits, source_feature_parameters=source_feature_parameters, labels=labels, resolutions=resolutions, edge_budgets=edge_budgets, mask=mask, project=project)


class DirectBasisResidual(_RefinerBase):

    def __init__(self, *, count: int, num_nodes: int, input_dim: int, feature_type: str, rho_a: float, rho_x: float, relaxation: str='budgeted_sigmoid', relaxation_temperature: float=1.0) -> None:
        super().__init__(feature_type=feature_type, rho_a=rho_a, rho_x=rho_x, relaxation=relaxation, relaxation_temperature=relaxation_temperature)
        rows, cols = torch.triu_indices(num_nodes, num_nodes, 1)
        self.register_buffer('rows', rows)
        self.register_buffer('cols', cols)
        self.edge_residual = nn.Parameter(torch.zeros(count, rows.numel()))
        self.feature_residual = nn.Parameter(torch.zeros(count, num_nodes, input_dim))

    def forward(self, *, source_adj_hard: Tensor, source_adjacency_logits: Tensor, source_feature_parameters: Tensor, source_x: Tensor | None=None, labels: Tensor, resolutions: Tensor, edge_budgets: Tensor, mask: Tensor | None=None, project: bool=False) -> RefinedBasisBatch:
        batch_size, n, _ = source_adj_hard.shape
        mask = full_mask(batch_size, n, source_adj_hard.device) if mask is None else mask
        self._check_source(self.feature_type, source_feature_parameters, source_x)
        upper = self.rho_a * torch.tanh(self.edge_residual)
        delta_h = source_adjacency_logits.new_zeros(source_adjacency_logits.shape)
        delta_h = delta_h.index_put((torch.arange(batch_size, device=upper.device).unsqueeze(-1).expand_as(upper), self.rows.expand_as(upper), self.cols.expand_as(upper)), upper)
        delta_h = delta_h + delta_h.transpose(-1, -2)
        delta_feature = self.rho_x * torch.tanh(self.feature_residual)
        return self._finish(delta_h=delta_h, delta_feature=delta_feature, source_adjacency_logits=source_adjacency_logits, source_feature_parameters=source_feature_parameters, labels=labels, resolutions=resolutions, edge_budgets=edge_budgets, mask=mask, project=project)
