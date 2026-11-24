from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rebat.config import ExperimentConfig
from rebat.data import deterministic_source_split
from rebat.evaluation import compute_metric, metric_for_dataset
from rebat.source import SourceInterfaceBuilder
from rebat.target import TargetAdapter, get_variant
from rebat.types import DenseGraph


def to_dense(record: dict) -> DenseGraph:
    n = int(record['num_nodes'])
    adj = torch.zeros(n, n)
    ei = record['edge_index']
    if ei.numel():
        adj[ei[0], ei[1]] = 1.0
    return DenseGraph(adj=adj, x=record['x'].float(), y=int(record['y']), graph_id=str(record['graph_id']))


def load_domain(path: Path) -> list[DenseGraph]:
    payload = torch.load(path, map_location='cpu', weights_only=False)
    return [to_dense(r) for r in payload['graphs']]


def unlabeled(graphs: list[DenseGraph]) -> list[DenseGraph]:
    return [DenseGraph(adj=g.adj, x=g.x, y=None, graph_id=g.graph_id) for g in graphs]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--root', default='data')
    parser.add_argument('--dataset')
    parser.add_argument('--shift', choices=['node', 'edge'])
    parser.add_argument('--source', type=int)
    parser.add_argument('--target', type=int)
    parser.add_argument('--pair', nargs=2, metavar=('SOURCE', 'TARGET'), help='feature-shift pair, e.g. COX2 COX2_MD')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    parser.add_argument('--variants', nargs='+', default=['B0', 'Full'],
                        help='B0, Full (ReBaT), woRD, woRW, woRF, woSC, TO, AO, lambda_sem=<x>')
    parser.add_argument('--device', default=None)
    parser.add_argument('--output', default='runs')
    parser.add_argument('--save-interfaces', action='store_true')
    args = parser.parse_args()

    root = Path(args.root)
    if args.pair:
        src_path, tgt_path = root / 'feature' / f'{args.pair[0]}.pt', root / 'feature' / f'{args.pair[1]}.pt'
        task = f'feature/{args.pair[0]}->{args.pair[1]}'
        dataset = args.pair[0]
    else:
        if None in (args.dataset, args.shift, args.source, args.target):
            parser.error('structural tasks need --dataset, --shift, --source and --target')
        src_path = root / args.dataset / args.shift / f'domain{args.source}.pt'
        tgt_path = root / args.dataset / args.shift / f'domain{args.target}.pt'
        task = f'{args.dataset}/{args.shift}/{args.source}->{args.target}'
        dataset = args.dataset
    metric = metric_for_dataset(dataset)
    source_graphs, target_graphs = load_domain(src_path), load_domain(tgt_path)
    target_labels = torch.tensor([g.y for g in target_graphs])
    target_inputs = unlabeled(target_graphs)

    base = ExperimentConfig.load_yaml(args.config)
    input_dim = int(source_graphs[0].x.shape[1])
    num_classes = int(max(max(g.y for g in source_graphs), int(target_labels.max())) + 1)
    if (input_dim, num_classes) != (base.input_dim, base.num_classes):
        print(f'note: using input_dim={input_dim}, num_classes={num_classes} from the data')
        from dataclasses import replace
        base = replace(base, input_dim=input_dim, num_classes=max(num_classes, 2))
    if args.device:
        from dataclasses import replace
        base = replace(base, device=args.device)
    base.validate()

    refined = [get_variant(v).name for v in args.variants if v != 'B0']
    if 'Full' not in refined:
        refined.insert(0, 'Full')
    out_dir = Path(args.output) / task.replace('->', '_to_').replace('/', '_')
    out_dir.mkdir(parents=True, exist_ok=True)
    scores: dict[str, list[float]] = {v: [] for v in (['B0'] if 'B0' in args.variants else []) + refined}
    per_seed = []
    for seed in args.seeds:
        started = time.perf_counter()
        config = base.with_source(seed=seed).with_target(seed=seed)
        train, selection, calibration = deterministic_source_split(source_graphs, seed=seed)
        interface = SourceInterfaceBuilder(config).build(train, selection, calibration)
        if args.save_interfaces:
            interface.save(out_dir / f'interface_seed{seed}.pt')
        source_seconds = time.perf_counter() - started
        adapter = TargetAdapter(interface, device=config.device)
        run = adapter.run_variants(target_inputs, variants=refined, include_b0='B0' in args.variants)
        names = list(scores)
        logits = adapter.predict([run['outputs'][n]['readout'] for n in names], target_inputs)
        row = {'seed': seed, 'source_seconds': source_seconds, 'total_seconds': time.perf_counter() - started}
        for name, value in zip(names, logits):
            score = compute_metric(target_labels, value.cpu(), metric)
            scores[name].append(score)
            row[name] = score
        per_seed.append(row)
        print(json.dumps(row), flush=True)

    summary = {name: {'mean': statistics.mean(v), 'std': statistics.pstdev(v), 'runs': v} for name, v in scores.items()}
    report = {'task': task, 'metric': metric, 'seeds': args.seeds, 'summary': summary, 'per_seed': per_seed,
              'config': base.to_dict()}
    (out_dir / 'result.json').write_text(json.dumps(report, indent=2))
    print(f'{task} ({metric})')
    for name, s in summary.items():
        print(f'  {name:>10s}: {s["mean"]:.2f} +- {s["std"]:.2f}')


if __name__ == '__main__':
    main()
