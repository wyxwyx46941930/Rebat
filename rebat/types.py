from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence
import torch
from torch import Tensor

@dataclass
class DenseGraph:
    adj: Tensor
    x: Tensor
    y: Optional[int] = None
    graph_id: Optional[str] = None

    def __post_init__(self) -> None:
        self.adj = torch.as_tensor(self.adj, dtype=torch.float32)
        self.x = torch.as_tensor(self.x, dtype=torch.float32)
        if self.adj.ndim != 2 or self.adj.shape[0] != self.adj.shape[1]:
            raise ValueError('adj must be a square [N, N] tensor')
        if self.x.ndim != 2 or self.x.shape[0] != self.adj.shape[0]:
            raise ValueError('x must be [N, F] and match adjacency node count')
        if self.adj.shape[0] < 1:
            raise ValueError('graphs must contain at least one node')
        if not torch.isfinite(self.adj).all() or not torch.isfinite(self.x).all():
            raise ValueError('graph tensors must be finite')
        if (self.adj < 0).any():
            raise ValueError('adjacency weights must be non-negative')
        self.adj = 0.5 * (self.adj + self.adj.transpose(0, 1))
        self.adj.fill_diagonal_(0.0)
        if self.y is not None:
            self.y = int(self.y)

    @property
    def num_nodes(self) -> int:
        return int(self.adj.shape[0])

    @property
    def num_features(self) -> int:
        return int(self.x.shape[1])

    def to(self, device: torch.device | str) -> 'DenseGraph':
        return DenseGraph(adj=self.adj.to(device), x=self.x.to(device), y=self.y, graph_id=self.graph_id)

    def to_state(self) -> dict:
        return {'adj': self.adj.detach().cpu(), 'x': self.x.detach().cpu(), 'y': self.y, 'graph_id': self.graph_id}

    @classmethod
    def from_state(cls, state: dict) -> 'DenseGraph':
        return cls(adj=state['adj'], x=state['x'], y=state.get('y'), graph_id=state.get('graph_id'))

@dataclass
class DenseGraphBatch:
    adj: Tensor
    x: Tensor
    mask: Tensor
    y: Optional[Tensor] = None

    def __post_init__(self) -> None:
        if self.adj.ndim != 3 or self.adj.shape[-1] != self.adj.shape[-2]:
            raise ValueError('adj must be [B, N, N]')
        if self.x.ndim != 3 or self.x.shape[:2] != self.adj.shape[:2]:
            raise ValueError('x must be [B, N, F]')
        if self.mask.shape != self.adj.shape[:2]:
            raise ValueError('mask must be [B, N]')
        if self.y is not None and self.y.shape != (self.adj.shape[0],):
            raise ValueError('y must be [B]')

    @property
    def batch_size(self) -> int:
        return int(self.adj.shape[0])

    @property
    def max_nodes(self) -> int:
        return int(self.adj.shape[1])

    def to(self, device: torch.device | str) -> 'DenseGraphBatch':
        return DenseGraphBatch(adj=self.adj.to(device), x=self.x.to(device), mask=self.mask.to(device), y=None if self.y is None else self.y.to(device))
GraphSequence = Sequence[DenseGraph]

def validate_graph_collection(graphs: Sequence[DenseGraph], *, input_dim: Optional[int]=None, require_labels: bool=False, num_classes: Optional[int]=None) -> None:
    if not graphs:
        raise ValueError('graph collection cannot be empty')
    inferred_dim = graphs[0].num_features
    if input_dim is not None and inferred_dim != input_dim:
        raise ValueError(f'Expected input_dim={input_dim}, found {inferred_dim}')
    for idx, graph in enumerate(graphs):
        if graph.num_features != inferred_dim:
            raise ValueError(f'Feature dimension mismatch at graph {idx}')
        if require_labels and graph.y is None:
            raise ValueError(f'Graph {idx} is missing a label')
        if graph.y is not None and num_classes is not None:
            if graph.y < 0 or graph.y >= num_classes:
                raise ValueError(f'Graph {idx} label {graph.y} is outside [0, {num_classes})')

def collate_dense_graphs(graphs: Sequence[DenseGraph], *, device: Optional[torch.device | str]=None, require_labels: bool=False) -> DenseGraphBatch:
    if not graphs:
        raise ValueError('Cannot collate an empty graph list')
    feature_dim = graphs[0].num_features
    if any((g.num_features != feature_dim for g in graphs)):
        raise ValueError('All graphs in a batch must share feature dimension')
    max_nodes = max((g.num_nodes for g in graphs))
    batch_size = len(graphs)
    adj = torch.zeros(batch_size, max_nodes, max_nodes, dtype=torch.float32)
    x = torch.zeros(batch_size, max_nodes, feature_dim, dtype=torch.float32)
    mask = torch.zeros(batch_size, max_nodes, dtype=torch.bool)
    labels: list[int] = []
    all_labeled = True
    for row, graph in enumerate(graphs):
        n = graph.num_nodes
        adj[row, :n, :n] = graph.adj
        x[row, :n] = graph.x
        mask[row, :n] = True
        if graph.y is None:
            all_labeled = False
        else:
            labels.append(graph.y)
    if require_labels and (not all_labeled):
        raise ValueError('A labeled batch was requested, but a graph has no label')
    y = torch.tensor(labels, dtype=torch.long) if all_labeled else None
    batch = DenseGraphBatch(adj=adj, x=x, mask=mask, y=y)
    return batch if device is None else batch.to(device)

def graphs_from_state(items: Iterable[dict]) -> list[DenseGraph]:
    return [DenseGraph.from_state(item) for item in items]
