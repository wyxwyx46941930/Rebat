from __future__ import annotations
import argparse
from pathlib import Path
import platform
import torch
from .config import ExperimentConfig
from .data import load_source_splits, load_target_graphs
from .interface import SourceInterface
from .source import SourceInterfaceBuilder, SourceStepMetrics
from .target import RefinementMetrics, TargetAdapter
from .utils import write_json
from .version import ALGORITHM_VERSION, IMPLEMENTATION_VERSION

def _environment_state() -> dict:
    return {'python': platform.python_version(), 'torch': str(torch.__version__), 'cuda_runtime': torch.version.cuda, 'cuda_available': torch.cuda.is_available(), 'cuda_device_count': torch.cuda.device_count()}

def _source_command(args: argparse.Namespace) -> None:
    config = ExperimentConfig.load_yaml(args.config)
    train, selection, calibration = load_source_splits(args.data)

    def report(metric: SourceStepMetrics) -> None:
        interval = max(config.source.source_outer_steps // 20, 1)
        if metric.step == 1 or metric.step % interval == 0:
            print(f'[source {metric.step:05d}] total={metric.total:.6f} meta={metric.meta:.6f} spec={metric.spectral:.6f} div={metric.diversity:.6f}', flush=True)
    interface = SourceInterfaceBuilder(config, progress_callback=report).build(train, selection, calibration)
    interface.save(args.output)
    output_bytes = Path(args.output).stat().st_size
    print(f'Saved source interface: {args.output} ({output_bytes} bytes)')
    print(f'Source runtime: {interface.construction_diagnostics}')
    if args.audit_log:
        write_json({'algorithm_version': ALGORITHM_VERSION, 'implementation_version': IMPLEMENTATION_VERSION, 'schema_version': interface.schema_version, 'command': 'source', 'environment': _environment_state(), 'config_path': str(Path(args.config).resolve()), 'data_path': str(Path(args.data).resolve()), 'output_path': str(Path(args.output).resolve()), 'output_bytes': output_bytes, 'split_counts': {'train': len(train), 'selection': len(selection), 'calibration': len(calibration)}, 'source_seed': config.source.seed, 'target_seed_committed_before_target_access': config.target.seed, 'config': config.to_dict(), 'runtime': interface.construction_diagnostics, 'topk_diagnostics': interface.source_topk_diagnostics}, args.audit_log)

def _target_overrides(path: str | None, interface: SourceInterface):
    if path is None:
        return None
    import yaml
    from dataclasses import replace
    with Path(path).open('r', encoding='utf-8') as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError('Target override file must be a mapping of TargetConfig fields')
    config = replace(interface.config.target, **raw)
    config.validate()
    return config

def _target_command(args: argparse.Namespace) -> None:
    device = args.device or 'cpu'
    interface = SourceInterface.load(args.interface, device=device)
    target_graphs = load_target_graphs(args.data)
    target_config = _target_overrides(args.target_overrides, interface)

    def report(metric: RefinementMetrics) -> None:
        steps = interface.config.target.refinement_steps
        interval = max(steps // 20, 1)
        if metric.step == 1 or metric.step % interval == 0:
            print(f'[refine {metric.step:05d}] total={metric.total:.6f} transport={metric.transport:.6f} semantic={metric.semantic:.6f}', flush=True)
    result = TargetAdapter(interface, device=device, progress_callback=report, target_config=target_config).run(target_graphs, variant=args.variant)
    result.save(args.output)
    output_bytes = Path(args.output).stat().st_size
    print(f'Saved target result: {args.output} ({output_bytes} bytes)')
    print(f'Target runtime: {result.runtime_diagnostics}')
    if args.audit_log:
        write_json({'algorithm_version': result.algorithm_version, 'implementation_version': result.implementation_version, 'schema_version': result.schema_version, 'command': 'target', 'environment': _environment_state(), 'interface_path': str(Path(args.interface).resolve()), 'data_path': str(Path(args.data).resolve()), 'output_path': str(Path(args.output).resolve()), 'output_bytes': output_bytes, 'target_graph_count': len(target_graphs), 'target_records_with_labels_in_input': sum((graph.y is not None for graph in target_graphs)), 'target_labels_used': False, 'config_committed_in_source_interface': interface.config.to_dict(), 'variant': args.variant, 'target_config_override': None if target_config is None else __import__('dataclasses').asdict(target_config), 'runtime': result.runtime_diagnostics, 'topk_diagnostics': result.topk_diagnostics}, args.audit_log)

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog='rebat')
    subparsers = parser.add_subparsers(dest='command', required=True)
    source = subparsers.add_parser('source', help='Construct source interface I_S')
    source.add_argument('--config', required=True)
    source.add_argument('--data', required=True)
    source.add_argument('--output', required=True)
    source.add_argument('--audit-log', default=None)
    source.set_defaults(handler=_source_command)
    target = subparsers.add_parser('target', help='Refine bases and predict target')
    target.add_argument('--interface', required=True)
    target.add_argument('--data', required=True)
    target.add_argument('--output', required=True)
    target.add_argument('--device', default=None)
    target.add_argument('--audit-log', default=None)
    target.add_argument('--variant', default='Full', help='Target variant: Full (ReBaT), woRD, woRW, woRF, woSC, TO, AO, or lambda_sem=<x>')
    target.add_argument('--target-overrides', default=None, help='YAML mapping of TargetConfig fields applied without editing the interface')
    target.set_defaults(handler=_target_command)
    return parser

def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.handler(args)
if __name__ == '__main__':
    main()
