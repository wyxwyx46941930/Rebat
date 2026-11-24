from __future__ import annotations
from dataclasses import asdict
import time
from typing import Mapping, Sequence
import torch
from torch import Tensor
import torch.nn.functional as F
from torch.func import functional_call, vmap
from .config import ModelSpec, TargetConfig
from .models import build_model
from .types import DenseGraph, collate_dense_graphs
from .utils import chunked, tensor_state_hash


def _sync(device: torch.device) -> None:
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def train_readouts_stacked(*, spec: ModelSpec, initial_state: Mapping[str, Tensor], jobs: Sequence[Mapping[str, Tensor]], config: TargetConfig, seed: int, steps: int | None = None, check_every: int = 100) -> list[dict]:
    steps = config.fresh_steps if steps is None else steps
    if steps < 1 or not jobs:
        raise ValueError('Invalid stacked readout request')
    device = jobs[0]['adjacency'].device
    shapes = {(tuple(j['adjacency'].shape), tuple(j['x'].shape)) for j in jobs}
    if len(shapes) != 1:
        raise ValueError('Stacked readouts need identical basis shapes')
    labels = jobs[0]['labels']
    if any(not torch.equal(j['labels'], labels) for j in jobs):
        raise ValueError('Stacked readouts need identical basis labels')
    for job in jobs:
        if not torch.isfinite(job['weights']).all() or bool((job['weights'] < 0).any()):
            raise ValueError('Invalid readout weights')
    count = len(jobs)
    _sync(device)
    started = time.perf_counter()
    devices = [] if device.type != 'cuda' else [device.index or 0]
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        if devices:
            torch.cuda.manual_seed_all(seed)
        model = build_model(spec).to(device)
        model.load_state_dict(initial_state, strict=True)
        initial_hash = tensor_state_hash(model.state_dict())
        if initial_hash != tensor_state_hash(initial_state):
            raise AssertionError('Readout initial tensors changed during load')
        model.train()
        names = [name for name, _ in model.named_parameters()]
        buffers = {name: value for name, value in model.named_buffers()}
        params = {name: value.detach().unsqueeze(0).repeat(count, *([1] * value.ndim)).clone().requires_grad_(True) for name, value in model.named_parameters()}
        adjacency = torch.stack([j['adjacency'].detach() for j in jobs])
        x = torch.stack([j['x'].detach() for j in jobs])
        weights = torch.stack([j['weights'].detach() for j in jobs])
        mask = torch.ones(adjacency.shape[1:3], dtype=torch.bool, device=device)

        def loss_fn(p, adj, feats, w):
            logits = functional_call(model, (p, buffers), (adj, feats, mask), strict=True)
            return (w * F.cross_entropy(logits, labels, reduction='none')).sum()
        batched = vmap(loss_fn, randomness='different')
        optimizer = torch.optim.Adam(list(params.values()), lr=config.fresh_lr, betas=(config.fresh_adam_beta1, config.fresh_adam_beta2), eps=config.fresh_adam_epsilon, weight_decay=config.fresh_weight_decay, amsgrad=config.fresh_adam_amsgrad)
        bad = torch.zeros((), dtype=torch.bool, device=device)
        for step in range(steps):
            optimizer.zero_grad(set_to_none=True)
            losses = batched(params, adjacency, x, weights)
            losses.sum().backward()
            bad = bad | ~torch.isfinite(losses).all()
            optimizer.step()
            if (step + 1) % check_every == 0 and bool(bad):
                raise FloatingPointError('Non-finite stacked fresh target GNN objective')
        if bool(bad):
            raise FloatingPointError('Non-finite stacked fresh target GNN objective')
    _sync(device)
    elapsed = time.perf_counter() - started
    final_losses = losses.detach().cpu()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    initial_copy = {k: v.detach().cpu().clone() for k, v in initial_state.items()}
    outputs = []
    for k, job in enumerate(jobs):
        state = {}
        for key, value in model.state_dict().items():
            state[key] = params[key][k].detach().cpu().clone() if key in params else value.detach().cpu().clone()
        outputs.append({'spec': asdict(spec), 'initial_hash': initial_hash, 'initial_state': initial_copy, 'final_state': state, 'final_loss': float(final_losses[k]), 'steps': steps, 'seed': seed, 'elapsed_seconds': elapsed / count, 'stacked_elapsed_seconds': elapsed, 'stacked_count': count, 'batching': 'stacked_vmap', 'trainable_parameters': trainable, 'basis_hash': tensor_state_hash({'adj': job['adjacency'], 'x': job['x'], 'labels': job['labels'], 'weights': job['weights']})})
    del names
    return outputs


@torch.no_grad()
def predict_logits_many(models: Sequence[tuple[ModelSpec, Mapping[str, Tensor]]], graphs: Sequence[DenseGraph], *, device, batch_size: int = 512) -> list[Tensor]:
    device = torch.device(device)
    batches = [collate_dense_graphs(part, device=device) for part in chunked(graphs, batch_size)]
    outputs = []
    for spec, state in models:
        model = build_model(spec).to(device)
        model.load_state_dict(state, strict=True)
        model.eval()
        outputs.append(torch.cat([model(b.adj, b.x, b.mask).cpu() for b in batches], dim=0))
    return outputs
