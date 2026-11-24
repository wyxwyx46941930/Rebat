from __future__ import annotations
from pathlib import Path
from typing import Any, Mapping, Sequence
import torch
from torch import Tensor
from .types import DenseGraph

def _scalar_edge_weights(value: Any, *, name: str, num_edges: int, allow_feature_fallback: bool) -> Tensor | None:
    weights = torch.as_tensor(value).detach().cpu()
    if weights.ndim == 0:
        raise ValueError(f'PyG {name} must have shape [E] or [E, 1], found a scalar')
    if weights.shape[0] != num_edges:
        raise ValueError(f'PyG {name} has {weights.shape[0]} entries, but edge_index has {num_edges} edges')
    if weights.ndim == 1:
        return weights.float()
    if weights.ndim == 2 and weights.shape[1] == 1:
        return weights[:, 0].float()
    if allow_feature_fallback:
        return None
    raise ValueError(f'PyG {name} must have shape [E] or [E, 1], found {tuple(weights.shape)}')

def _pyg_to_dense(data: Any) -> DenseGraph:
    try:
        from torch_geometric.data import Data
    except ImportError as exc:
        raise ImportError("A torch_geometric Data object was supplied, but torch-geometric is not installed. Install the optional 'pyg' dependency.") from exc
    if not isinstance(data, Data):
        raise TypeError('Object is not a torch_geometric.data.Data instance')
    if data.x is None:
        raise ValueError('PyG graphs must contain node features in data.x')
    num_nodes = int(data.num_nodes)
    adjacency = torch.zeros(num_nodes, num_nodes, dtype=torch.float32)
    raw_edge_index = getattr(data, 'edge_index', None)
    if raw_edge_index is None:
        edge_index = torch.empty(2, 0, dtype=torch.long)
    else:
        edge_index = torch.as_tensor(raw_edge_index).detach().cpu().long()
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError(f'PyG edge_index must have shape [2, E], found {tuple(edge_index.shape)}')
    num_edges = int(edge_index.shape[1])
    edge_weight = getattr(data, 'edge_weight', None)
    edge_attr = getattr(data, 'edge_attr', None)
    if edge_weight is not None:
        weights = _scalar_edge_weights(edge_weight, name='edge_weight', num_edges=num_edges, allow_feature_fallback=False)
    elif edge_attr is not None:
        weights = _scalar_edge_weights(edge_attr, name='edge_attr', num_edges=num_edges, allow_feature_fallback=True)
        if weights is None:
            weights = torch.ones(num_edges, dtype=torch.float32)
    else:
        weights = torch.ones(edge_index.shape[1], dtype=torch.float32)
    adjacency.index_put_((edge_index[0], edge_index[1]), weights, accumulate=True)
    adjacency = torch.maximum(adjacency, adjacency.transpose(0, 1))
    label = None
    if getattr(data, 'y', None) is not None and data.y.numel() > 0:
        label = int(data.y.reshape(-1)[0].item())
    graph_id = str(getattr(data, 'graph_id', '')) or None
    return DenseGraph(adjacency, data.x.detach().cpu().float(), label, graph_id)

def object_to_dense_graph(obj: Any) -> DenseGraph:
    if isinstance(obj, DenseGraph):
        return obj
    if isinstance(obj, Mapping):
        if 'adj' not in obj or 'x' not in obj:
            raise ValueError("Graph dictionaries require 'adj' and 'x' keys")
        return DenseGraph(adj=obj['adj'], x=obj['x'], y=obj.get('y'), graph_id=obj.get('graph_id'))
    module = obj.__class__.__module__
    if module.startswith('torch_geometric'):
        return _pyg_to_dense(obj)
    raise TypeError(f'Unsupported graph object type: {type(obj)!r}')

def _convert_sequence(items: Sequence[Any]) -> list[DenseGraph]:
    return [object_to_dense_graph(item) for item in items]

def load_torch_graph_file(path: str | Path) -> Any:
    return torch.load(path, map_location='cpu', weights_only=False)

def load_source_splits(path: str | Path) -> tuple[list[DenseGraph], list[DenseGraph], list[DenseGraph]]:
    raw = load_torch_graph_file(path)
    if not isinstance(raw, Mapping):
        raise ValueError('Source data file must be a mapping with train, selection, calibration')
    train = raw.get('train')
    selection = raw.get('selection', raw.get('sel'))
    calibration = raw.get('calibration', raw.get('cal'))
    if train is None or selection is None or calibration is None:
        raise ValueError('Missing source split: train / selection / calibration')
    return (_convert_sequence(train), _convert_sequence(selection), _convert_sequence(calibration))

def load_target_graphs(path: str | Path) -> list[DenseGraph]:
    raw = load_torch_graph_file(path)
    if isinstance(raw, Mapping):
        raw = raw.get('target', raw.get('graphs'))
    if raw is None or not isinstance(raw, Sequence):
        raise ValueError("Target file must contain a graph sequence or {'target': ...}")
    return _convert_sequence(raw)


def graph_collection_digest(graphs: Sequence[DenseGraph]) -> str:
    import hashlib
    digest = hashlib.sha256()
    for graph in graphs:
        digest.update(str(graph.graph_id).encode() + b'\x00' + str(graph.y).encode() + b'\x00')
        for tensor in (graph.adj, graph.x):
            value = tensor.detach().cpu().contiguous()
            digest.update(str(tuple(value.shape)).encode() + str(value.dtype).encode())
            digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def split_digests(train: Sequence[DenseGraph], selection: Sequence[DenseGraph], calibration: Sequence[DenseGraph]) -> dict:
    return {'train': graph_collection_digest(train), 'selection': graph_collection_digest(selection), 'calibration': graph_collection_digest(calibration), 'sizes': [len(train), len(selection), len(calibration)]}


def deterministic_source_split(graphs: Sequence[DenseGraph], *, seed: int, fractions: tuple[float, float, float]=(0.8, 0.1, 0.1)) -> tuple[list[DenseGraph], list[DenseGraph], list[DenseGraph]]:
    if abs(sum(fractions) - 1.0) > 1e-9 or any(f <= 0 for f in fractions):
        raise ValueError('fractions must be positive and sum to 1')
    if any(g.graph_id is None for g in graphs) or len({g.graph_id for g in graphs}) != len(graphs):
        raise ValueError('deterministic splits need unique graph IDs')
    generator = torch.Generator().manual_seed(int(seed))
    by_class: dict = {}
    for graph in sorted(graphs, key=lambda g: str(g.graph_id)):
        by_class.setdefault(graph.y, []).append(graph)
    parts: tuple[list, list, list] = ([], [], [])
    for label in sorted(by_class, key=str):
        members = by_class[label]
        order = torch.randperm(len(members), generator=generator).tolist()
        n_sel = max(1, round(fractions[1] * len(members)))
        n_cal = max(1, round(fractions[2] * len(members)))
        n_train = len(members) - n_sel - n_cal
        if n_train < 1:
            raise ValueError(f'class {label!r} is too small to split')
        chosen = [members[i] for i in order]
        parts[0].extend(chosen[:n_train])
        parts[1].extend(chosen[n_train:n_train + n_sel])
        parts[2].extend(chosen[n_train + n_sel:])
    return parts
