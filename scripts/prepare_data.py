from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

TU_DATASETS = {'Mutagenicity': False, 'NCI1': False, 'DD': False, 'FRANKENSTEIN': True,
               'PROTEINS': False, 'BZR': False, 'BZR_MD': False, 'COX2': False, 'COX2_MD': False}
SUPERPIXEL = ('MNIST', 'CIFAR10')


def _clean_edges(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    if edge_index.numel() == 0:
        return edge_index.new_zeros(2, 0)
    row, col = edge_index
    keep = row != col
    row, col = row[keep], col[keep]
    lo, hi = torch.minimum(row, col), torch.maximum(row, col)
    key = torch.unique(lo * num_nodes + hi)
    lo, hi = key // num_nodes, key % num_nodes
    return torch.stack([torch.cat([lo, hi]), torch.cat([hi, lo])])


def _record(data, x: torch.Tensor, name: str, index: int) -> dict:
    n = int(data.num_nodes)
    return {'edge_index': _clean_edges(data.edge_index.long(), n), 'x': x.float(), 'y': int(data.y.reshape(-1)[0]),
            'graph_id': f'{name}-{index}', 'num_nodes': n}


def load_tu(name: str, root: Path, use_attr: bool) -> list[dict]:
    from torch_geometric.datasets import TUDataset
    dataset = TUDataset(str(root / 'raw'), name=name, use_node_attr=use_attr)
    return [_record(data, data.x, name, i) for i, data in enumerate(dataset)]


def load_molhiv(root: Path) -> list[dict]:
    from ogb.graphproppred import PygGraphPropPredDataset
    from ogb.utils.features import get_atom_feature_dims
    dataset = PygGraphPropPredDataset(name='ogbg-molhiv', root=str(root / 'raw'))
    dims = get_atom_feature_dims()
    offsets = torch.tensor([0] + list(np.cumsum(dims)[:-1]), dtype=torch.long)
    width = int(sum(dims))
    records = []
    for i, data in enumerate(dataset):
        x = torch.zeros(data.num_nodes, width)
        x.scatter_(1, data.x.long() + offsets, 1.0)
        records.append(_record(data, x, 'ogbg-molhiv', i))
    return records


def load_superpixel(name: str, root: Path) -> list[dict]:
    from torch_geometric.datasets import GNNBenchmarkDataset
    records = []
    for split in ('train', 'val', 'test'):
        dataset = GNNBenchmarkDataset(str(root / 'raw'), name=name, split=split)
        for data in dataset:
            x = torch.cat([data.x.float(), data.pos.float()], dim=-1)
            records.append(_record(data, x, name, len(records)))
    return records


def node_statistic(record: dict, kind: str) -> float:
    if kind == 'num_nodes':
        return float(record['num_nodes'])
    raise ValueError(kind)


def edge_statistic(record: dict, kind: str) -> float:
    n = record['num_nodes']
    m = record['edge_index'].shape[1] / 2.0
    if kind == 'graph_density':
        return 0.0 if n < 2 else 2.0 * m / (n * (n - 1))
    if kind == 'average_degree':
        return 0.0 if n == 0 else 2.0 * m / n
    raise ValueError(kind)


def split_by_statistic(records: list[dict], values: list[float], num_domains: int) -> list[list[dict]]:
    order = sorted(range(len(records)), key=lambda i: (values[i], i))
    return [[records[i] for i in chunk] for chunk in np.array_split(np.asarray(order), num_domains)]


def save_domains(domains: list[list[dict]], out_dir: Path, meta: dict, values: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for k, graphs in enumerate(domains):
        stats = [values[g['graph_id']] for g in graphs]
        labels = [g['y'] for g in graphs]
        row = {'domain': k, 'graphs': len(graphs), 'stat_min': min(stats), 'stat_max': max(stats),
               'label_counts': {str(c): labels.count(c) for c in sorted(set(labels))}}
        summary.append(row)
        torch.save({'graphs': graphs, 'meta': {**meta, **row}}, out_dir / f'domain{k}.pt')
    (out_dir / 'domains.json').write_text(json.dumps({**meta, 'domains': summary}, indent=2))
    print(json.dumps(summary, indent=1))


def build_structural(name: str, root: Path, node_stat: str, edge_stat: str) -> None:
    if name in SUPERPIXEL:
        records, shifts, k = load_superpixel(name, root), ('edge',), 3
    elif name == 'ogbg-molhiv':
        records, shifts, k = load_molhiv(root), ('node', 'edge'), 4
    else:
        records, shifts, k = load_tu(name, root, TU_DATASETS[name]), ('node', 'edge'), 4
    for shift in shifts:
        stat = node_stat if shift == 'node' else edge_stat
        fn = node_statistic if shift == 'node' else edge_statistic
        values = {r['graph_id']: fn(r, stat) for r in records}
        domains = split_by_statistic(records, [values[r['graph_id']] for r in records], k)
        save_domains(domains, root / name / shift, {'dataset': name, 'shift': shift, 'statistic': stat, 'num_domains': k,
                                                    'input_dim': int(records[0]['x'].shape[1])}, values)


def build_pair(first: str, second: str, root: Path) -> None:
    loaded = {name: load_tu(name, root, False) for name in (first, second)}
    width = max(int(r[0]['x'].shape[1]) for r in loaded.values())
    out_dir = root / 'feature'
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, records in loaded.items():
        for r in records:
            pad = width - r['x'].shape[1]
            if pad:
                r['x'] = torch.cat([r['x'], r['x'].new_zeros(r['x'].shape[0], pad)], dim=1)
        torch.save({'graphs': records, 'meta': {'dataset': name, 'pair': [first, second], 'input_dim': width}}, out_dir / f'{name}.pt')
        print(name, len(records), 'graphs, input_dim', width)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='data')
    parser.add_argument('--dataset', choices=['Mutagenicity', 'NCI1', 'FRANKENSTEIN', 'DD', 'ogbg-molhiv', 'MNIST', 'CIFAR10'])
    parser.add_argument('--pair', nargs=2, metavar=('FIRST', 'SECOND'))
    parser.add_argument('--node-stat', default='num_nodes', choices=['num_nodes'])
    parser.add_argument('--edge-stat', default='graph_density', choices=['graph_density', 'average_degree'])
    args = parser.parse_args()
    root = Path(args.root)
    if bool(args.dataset) == bool(args.pair):
        parser.error('give exactly one of --dataset or --pair')
    if args.dataset:
        build_structural(args.dataset, root, args.node_stat, args.edge_stat)
    else:
        build_pair(args.pair[0], args.pair[1], root)


if __name__ == '__main__':
    main()
