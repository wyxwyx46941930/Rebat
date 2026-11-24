from __future__ import annotations
import copy
from dataclasses import dataclass
import json
import math
import resource
import random
import sys
import time
from pathlib import Path
from typing import Iterator, Sequence, TypeVar
import numpy as np
import torch
from torch import Tensor, nn
T = TypeVar('T')

@dataclass(frozen=True)
class RuntimeAudit:
    started_at: float
    device: torch.device

def _process_peak_rss_bytes() -> int:
    peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return peak if sys.platform == 'darwin' else peak * 1024

def begin_runtime_audit(device: torch.device | str) -> RuntimeAudit:
    resolved = torch.device(device)
    if resolved.type == 'cuda':
        torch.cuda.synchronize(resolved)
        torch.cuda.reset_peak_memory_stats(resolved)
    return RuntimeAudit(started_at=time.perf_counter(), device=resolved)

def finish_runtime_audit(audit: RuntimeAudit) -> dict[str, object]:
    device = audit.device
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
        cuda_allocated = int(torch.cuda.max_memory_allocated(device))
        cuda_reserved = int(torch.cuda.max_memory_reserved(device))
        gpu_name: str | None = torch.cuda.get_device_name(device)
    else:
        cuda_allocated = 0
        cuda_reserved = 0
        gpu_name = None
    elapsed = time.perf_counter() - audit.started_at
    if not math.isfinite(elapsed) or elapsed < 0.0:
        raise RuntimeError('Runtime audit produced an invalid elapsed time')
    return {'elapsed_seconds': float(elapsed), 'process_peak_rss_bytes': _process_peak_rss_bytes(), 'cuda_peak_allocated_bytes': cuda_allocated, 'cuda_peak_reserved_bytes': cuda_reserved, 'device': str(device), 'gpu_name': gpu_name, 'torch_version': str(torch.__version__)}

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def freeze_module(module: nn.Module) -> nn.Module:
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    return module

def clone_state_dict_cpu(module: nn.Module) -> dict[str, Tensor]:
    return {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}

def sample_indices(length: int, count: int, *, generator: torch.Generator) -> Tensor:
    if length <= 0 or count <= 0:
        raise ValueError('length and count must be positive')
    return torch.randint(length, (count,), generator=generator)

def minibatch_slices(length: int, batch_size: int) -> Iterator[slice]:
    if batch_size <= 0:
        raise ValueError('batch_size must be positive')
    for start in range(0, length, batch_size):
        yield slice(start, min(start + batch_size, length))

def chunked(sequence: Sequence[T], batch_size: int) -> Iterator[Sequence[T]]:
    for slc in minibatch_slices(len(sequence), batch_size):
        yield sequence[slc]

def masked_mean(x: Tensor, mask: Tensor, dim: int) -> Tensor:
    weights = mask.to(x.dtype)
    while weights.ndim < x.ndim:
        weights = weights.unsqueeze(-1)
    numerator = (x * weights).sum(dim=dim)
    denominator = weights.sum(dim=dim).clamp_min(1.0)
    return numerator / denominator

def safe_logit(probability: Tensor, eps: float=1e-05) -> Tensor:
    p = probability.clamp(eps, 1.0 - eps)
    return torch.log(p) - torch.log1p(-p)

def ensure_parent(path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    return output

def atomic_torch_save(obj: object, path: str | Path) -> None:
    output = ensure_parent(path)
    temporary = output.with_suffix(output.suffix + '.tmp')
    torch.save(obj, temporary)
    temporary.replace(output)

def write_json(data: dict, path: str | Path) -> None:
    output = ensure_parent(path)
    with output.open('w', encoding='utf-8') as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)

def deep_copy_state(state: dict) -> dict:
    return copy.deepcopy(state)

def finite_or_raise(name: str, value: Tensor) -> None:
    if not torch.isfinite(value).all():
        raise FloatingPointError(f'Non-finite tensor encountered in {name}')

def tensor_state_hash(state) -> str:
    import hashlib
    digest = hashlib.sha256()
    for key, value in sorted(state.items()):
        value = value.detach().cpu().contiguous()
        digest.update(str(key).encode() + b'\x00')
        digest.update(str(value.dtype).encode() + b'\x00')
        digest.update(str(tuple(value.shape)).encode() + b'\x00')
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()

def nested_tensor_hash(value) -> str:
    from dataclasses import asdict, is_dataclass
    flattened = {}

    def visit(item, name):
        if isinstance(item, Tensor):
            flattened[name] = item
        elif is_dataclass(item) and not isinstance(item, type):
            visit(asdict(item), name)
        elif isinstance(item, dict):
            for key, child in item.items():
                visit(child, name + '/' + str(key))
        elif isinstance(item, (list, tuple)):
            for index, child in enumerate(item):
                visit(child, name + '/' + str(index))
    visit(value, 'root')
    return tensor_state_hash(flattened)

def to_cpu(value):
    from dataclasses import asdict, is_dataclass
    if isinstance(value, Tensor):
        return value.detach().cpu().clone()
    if is_dataclass(value) and not isinstance(value, type):
        return to_cpu(asdict(value))
    if isinstance(value, dict):
        return {key: to_cpu(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_cpu(item) for item in value]
    return value

def scalar(value: Tensor | float) -> float:
    return float(value.detach().cpu()) if isinstance(value, Tensor) else float(value)
