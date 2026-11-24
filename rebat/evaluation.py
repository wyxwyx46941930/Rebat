from __future__ import annotations
from typing import Mapping, Sequence
import torch
from torch import Tensor


def metric_for_dataset(dataset: str) -> str:
    return 'ROC-AUC' if dataset.lower().replace('_', '-') in ('ogbg-molhiv', 'molhiv') else 'Accuracy'


def roc_auc(labels: Tensor, scores: Tensor) -> float | None:
    labels = labels.long().reshape(-1)
    scores = scores.double().reshape(-1)
    positives = int((labels == 1).sum())
    negatives = int((labels == 0).sum())
    if positives == 0 or negatives == 0:
        return None
    order = torch.argsort(scores)
    sorted_scores = scores[order]
    ranks = torch.empty_like(scores)
    i = 0
    n = scores.numel()
    values = sorted_scores.tolist()
    while i < n:
        j = i
        while j + 1 < n and values[j + 1] == values[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    rank_sum = float(ranks[labels == 1].sum())
    return (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def compute_metric(labels: Tensor, values: Tensor, metric: str) -> float | None:
    labels = torch.as_tensor(labels).long().reshape(-1)
    values = torch.as_tensor(values)
    if metric == 'Accuracy':
        prediction = values.argmax(dim=-1) if values.ndim == 2 else values.long()
        return 100.0 * float((prediction == labels).double().mean())
    if metric == 'ROC-AUC':
        scores = (values[:, 1] - values[:, 0]) if values.ndim == 2 else values
        auc = roc_auc(labels, scores)
        return None if auc is None else 100.0 * auc
    raise ValueError(f'Unknown metric {metric!r}')


def load_labels(path, graph_ids: Sequence[str]) -> Tensor:
    payload = torch.load(path, map_location='cpu', weights_only=False)
    if isinstance(payload, Mapping) and 'labels' in payload:
        ids, labels = list(payload['graph_ids']), torch.as_tensor(payload['labels']).long()
    else:
        rows = payload.get('target', payload.get('graphs')) if isinstance(payload, Mapping) else payload
        from .data import object_to_dense_graph
        graphs = [object_to_dense_graph(r) for r in rows]
        ids, labels = [g.graph_id for g in graphs], torch.tensor([int(g.y) for g in graphs])
    index = {gid: i for i, gid in enumerate(ids)}
    try:
        return labels[[index[str(g).split('#')[0]] for g in graph_ids]]
    except KeyError as error:
        raise ValueError(f'Label file misses graph {error}') from None
