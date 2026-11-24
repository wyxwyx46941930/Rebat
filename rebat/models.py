from __future__ import annotations
from typing import Protocol
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from .config import ModelSpec
from .graph_ops import normalized_adjacency
from .utils import masked_mean

class GraphClassifier(nn.Module):
    embedding_dim: int

    def encode(self, adj: Tensor, x: Tensor, mask: Tensor) -> Tensor:
        raise NotImplementedError

    def forward(self, adj: Tensor, x: Tensor, mask: Tensor) -> Tensor:
        return self.classifier(self.encode(adj, x, mask))

class DenseGCN(GraphClassifier):

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        spec.validate()
        self.spec = spec
        self.embedding_dim = spec.hidden_dim
        dims = [spec.in_dim] + [spec.hidden_dim] * spec.num_layers
        self.layers = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(spec.num_layers)])
        self.classifier = nn.Linear(spec.hidden_dim, spec.num_classes)
        self.dropout = spec.dropout

    def encode(self, adj: Tensor, x: Tensor, mask: Tensor) -> Tensor:
        norm_adj = normalized_adjacency(adj, mask)
        h = x
        mask_f = mask.unsqueeze(-1).to(x.dtype)
        for layer in self.layers:
            h = torch.bmm(norm_adj, h)
            h = F.relu(layer(h))
            h = F.dropout(h, p=self.dropout, training=self.training)
            h = h * mask_f
        return masked_mean(h, mask, dim=1)

class GINMLP(nn.Module):

    def __init__(self, in_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.linear1 = nn.Linear(in_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.linear2(F.relu(self.linear1(x)))

class DenseGIN(GraphClassifier):

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        spec.validate()
        self.spec = spec
        self.embedding_dim = spec.hidden_dim
        dims = [spec.in_dim] + [spec.hidden_dim] * (spec.num_layers - 1)
        self.mlps = nn.ModuleList([GINMLP(dims[i], spec.hidden_dim) for i in range(spec.num_layers)])
        self.eps = nn.Parameter(torch.zeros(spec.num_layers))
        self.classifier = nn.Linear(spec.hidden_dim, spec.num_classes)
        self.dropout = spec.dropout

    def encode(self, adj: Tensor, x: Tensor, mask: Tensor) -> Tensor:
        pair = (mask.unsqueeze(-1) & mask.unsqueeze(-2)).to(adj.dtype)
        adjacency = adj * pair
        h = x
        mask_f = mask.unsqueeze(-1).to(x.dtype)
        for layer_idx, mlp in enumerate(self.mlps):
            aggregate = torch.bmm(adjacency, h)
            h = mlp((1.0 + self.eps[layer_idx]) * h + aggregate)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
            h = h * mask_f
        return masked_mean(h, mask, dim=1)

class DenseGraphSAGE(GraphClassifier):

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        spec.validate()
        self.spec = spec
        self.embedding_dim = spec.hidden_dim
        dims = [spec.in_dim] + [spec.hidden_dim] * spec.num_layers
        self.layers = nn.ModuleList([nn.Linear(2 * dims[i], dims[i + 1]) for i in range(spec.num_layers)])
        self.classifier = nn.Linear(spec.hidden_dim, spec.num_classes)
        self.dropout = spec.dropout

    def encode(self, adj: Tensor, x: Tensor, mask: Tensor) -> Tensor:
        pair = (mask.unsqueeze(-1) & mask.unsqueeze(-2)).to(adj.dtype)
        adjacency = adj * pair
        h = x
        mask_f = mask.unsqueeze(-1).to(x.dtype)
        degree = adjacency.sum(dim=-1, keepdim=True).clamp_min(1.0)
        for layer in self.layers:
            neighbours = torch.bmm(adjacency, h) / degree
            h = F.relu(layer(torch.cat((h, neighbours), dim=-1)))
            h = F.dropout(h, p=self.dropout, training=self.training)
            h = h * mask_f
        return masked_mean(h, mask, dim=1)


MODEL_KINDS = ('gcn', 'gin', 'sage')


def build_model(spec: ModelSpec) -> GraphClassifier:
    if spec.kind == 'gcn':
        return DenseGCN(spec)
    if spec.kind == 'gin':
        return DenseGIN(spec)
    if spec.kind == 'sage':
        return DenseGraphSAGE(spec)
    raise ValueError(f'Unsupported model kind: {spec.kind}')

class DenseEquivariantEncoder(nn.Module):

    def __init__(self, input_dim: int, resolution_dim: int, hidden_dim: int, num_layers: int) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError('num_layers must be positive')
        dims = [input_dim + resolution_dim] + [hidden_dim] * num_layers
        self.layers = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(num_layers)])
        self.output_dim = hidden_dim

    def forward(self, adj: Tensor, x: Tensor, mask: Tensor, resolution_embedding: Tensor) -> Tensor:
        if resolution_embedding.ndim != 2 or resolution_embedding.shape[0] != x.shape[0]:
            raise ValueError('resolution_embedding must be [B, E]')
        e = resolution_embedding.unsqueeze(1).expand(-1, x.shape[1], -1)
        h = torch.cat([x, e], dim=-1)
        norm_adj = normalized_adjacency(adj, mask)
        mask_f = mask.unsqueeze(-1).to(x.dtype)
        for layer in self.layers:
            h = F.relu(layer(torch.bmm(norm_adj, h)))
            h = h * mask_f
        return h
