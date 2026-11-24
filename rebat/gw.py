from __future__ import annotations
import math
from numbers import Integral, Real
import torch
from torch import Tensor

def _require_positive_real(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f'{name} must be a finite positive real number')
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f'{name} must be a finite positive real number')
    return result

def _require_positive_integer(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < 1:
        raise ValueError(f'{name} must be a positive integer')
    return int(value)

def _validate_structure(name: str, structure: Tensor) -> None:
    if not isinstance(structure, Tensor):
        raise TypeError(f'{name} must be a torch.Tensor')
    if structure.ndim != 2:
        raise ValueError(f'{name} must be a rank-2 square matrix')
    if structure.shape[0] != structure.shape[1]:
        raise ValueError(f'{name} must be square')
    if structure.shape[0] < 1:
        raise ValueError(f'{name} must contain at least one node')
    if not structure.is_floating_point():
        raise ValueError(f'{name} must have a floating-point dtype')
    if not bool(torch.isfinite(structure).all()):
        raise ValueError(f'{name} must contain only finite values')

def _normalized_structural_profile_cost(adjacency: Tensor, *, numerical_epsilon: float) -> Tensor:
    row_differences = adjacency.unsqueeze(1) - adjacency.unsqueeze(0)
    row_distances = torch.linalg.vector_norm(row_differences, ord=2, dim=-1)
    denominator = torch.linalg.matrix_norm(adjacency, ord='fro') + numerical_epsilon
    cost = row_distances / denominator
    if not bool(torch.isfinite(cost).all()):
        raise FloatingPointError('Normalized structural-profile cost became non-finite')
    return cost

def _log_sinkhorn(cost: Tensor, p: Tensor, q: Tensor, *, epsilon: float, iterations: int) -> Tensor:
    epsilon = _require_positive_real('epsilon', epsilon)
    iterations = _require_positive_integer('iterations', iterations)
    if cost.ndim != 2 or p.ndim != 1 or q.ndim != 1:
        raise ValueError('Sinkhorn cost must be [N, M] and marginals must be vectors')
    if cost.shape != (p.numel(), q.numel()):
        raise ValueError('Sinkhorn cost shape must match its marginal sizes')
    if not bool(torch.isfinite(cost).all()):
        raise ValueError('Sinkhorn cost must be finite')
    if not bool(torch.isfinite(p).all()) or not bool(torch.isfinite(q).all()):
        raise ValueError('Sinkhorn marginals must be finite')
    if bool((p <= 0).any()) or bool((q <= 0).any()):
        raise ValueError('Sinkhorn marginals must be strictly positive')
    log_kernel = -cost / epsilon
    log_p = torch.log(p)
    log_q = torch.log(q)
    log_u = torch.zeros_like(p)
    log_v = torch.zeros_like(q)
    for _ in range(iterations):
        log_u = log_p - torch.logsumexp(log_kernel + log_v.unsqueeze(0), dim=1)
        log_v = log_q - torch.logsumexp(log_kernel.transpose(0, 1) + log_u.unsqueeze(0), dim=1)
    coupling = torch.exp(log_u.unsqueeze(1) + log_kernel + log_v.unsqueeze(0))
    if not bool(torch.isfinite(coupling).all()):
        raise FloatingPointError('Sinkhorn coupling became non-finite')
    return coupling

def _squared_gw_linearized_cost(structure_a: Tensor, structure_b: Tensor, coupling: Tensor) -> Tensor:
    row_mass = coupling.sum(dim=1)
    column_mass = coupling.sum(dim=0)
    const_a = structure_a.square() @ row_mass
    const_b = structure_b.square() @ column_mass
    interaction = structure_a @ coupling @ structure_b.transpose(0, 1)
    return const_a.unsqueeze(1) + const_b.unsqueeze(0) - 2.0 * interaction

def structure_relation(adjacency: Tensor, *, relation: str='adjacency', numerical_epsilon: float=1e-08) -> Tensor:
    if relation == 'adjacency':
        return adjacency
    if relation == 'structural_profile':
        return _normalized_structural_profile_cost(adjacency, numerical_epsilon=numerical_epsilon)
    raise ValueError(f'Unknown GW relation {relation!r}')

def entropic_gromov_wasserstein_distance(structure_a: Tensor, structure_b: Tensor, *, epsilon: float=0.05, outer_iterations: int=5, sinkhorn_iterations: int=30, numerical_epsilon: float=1e-08, relation: str='adjacency', return_components: bool=False):
    _validate_structure('structure_a', structure_a)
    _validate_structure('structure_b', structure_b)
    if structure_a.device != structure_b.device:
        raise ValueError('GW structures must be on the same device')
    if structure_a.dtype != structure_b.dtype:
        raise ValueError('GW structures must have the same dtype')
    epsilon = _require_positive_real('epsilon', epsilon)
    numerical_epsilon = _require_positive_real('numerical_epsilon', numerical_epsilon)
    outer_iterations = _require_positive_integer('outer_iterations', outer_iterations)
    sinkhorn_iterations = _require_positive_integer('sinkhorn_iterations', sinkhorn_iterations)
    relation_a = structure_relation(structure_a, relation=relation, numerical_epsilon=numerical_epsilon)
    relation_b = structure_relation(structure_b, relation=relation, numerical_epsilon=numerical_epsilon)
    n, m = (relation_a.shape[0], relation_b.shape[0])
    p = torch.full((n,), 1.0 / n, device=structure_a.device, dtype=structure_a.dtype)
    q = torch.full((m,), 1.0 / m, device=structure_b.device, dtype=structure_b.dtype)
    coupling = p.unsqueeze(1) * q.unsqueeze(0)
    for _ in range(outer_iterations):
        linear_cost = 2.0 * _squared_gw_linearized_cost(relation_a, relation_b, coupling)
        coupling = _log_sinkhorn(linear_cost, p, q, epsilon=epsilon, iterations=sinkhorn_iterations)
    final_cost = _squared_gw_linearized_cost(relation_a, relation_b, coupling)
    squared_distortion = (final_cost * coupling).sum()
    entropy = (coupling * (torch.log(coupling + numerical_epsilon) - 1.0)).sum()
    objective = squared_distortion + epsilon * entropy
    if not bool(torch.isfinite(objective)):
        raise FloatingPointError('Entropic GW objective became non-finite')
    if return_components:
        return {'objective': objective, 'squared_distortion': squared_distortion, 'entropy': entropy, 'coupling': coupling}
    return objective
