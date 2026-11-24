from __future__ import annotations
from typing import Tuple
import torch
from torch import Tensor
TOPK_TIE_RULE = 'preimage_then_intrinsic_row_context_reject_context_cutoff_tie'
_TOPK_DIAGNOSTICS = {'graphs_checked': 0, 'cutoff_ties': 0, 'resolved_cutoff_ties': 0}
_TOPK_CONTEXT_DIAGNOSTICS = {'context_resolved_graphs': 0, 'context_unresolved_graphs': 0}

class TopKCutoffTieError(ValueError):

    def __init__(self, tied_graphs: list[int]) -> None:
        self.tied_graphs = tuple(tied_graphs)
        super().__init__(f'TopKSym is undefined at a cutoff tie; {len(tied_graphs)} graph(s) tied in this call at flattened indices {tied_graphs[:8]}. No unique cutoff exists after the declared preimage and intrinsic row-context rules; indistinguishable content is rejected. Node indices and random perturbations are not used.')

def reset_topk_diagnostics() -> None:
    _TOPK_DIAGNOSTICS['graphs_checked'] = 0
    _TOPK_DIAGNOSTICS['cutoff_ties'] = 0
    _TOPK_DIAGNOSTICS['resolved_cutoff_ties'] = 0
    for key in _TOPK_CONTEXT_DIAGNOSTICS:
        _TOPK_CONTEXT_DIAGNOSTICS[key] = 0

def topk_diagnostics() -> dict[str, int | str]:
    return {'graphs_checked': int(_TOPK_DIAGNOSTICS['graphs_checked']), 'cutoff_ties': int(_TOPK_DIAGNOSTICS['cutoff_ties']), 'resolved_cutoff_ties': int(_TOPK_DIAGNOSTICS['resolved_cutoff_ties']), 'tie_rule': TOPK_TIE_RULE}

def topk_context_diagnostics() -> dict[str, int | str]:
    return {**_TOPK_CONTEXT_DIAGNOSTICS, 'tie_rule': TOPK_TIE_RULE}

def intrinsic_edge_priorities(matrix: Tensor, rows: Tensor, cols: Tensor) -> Tensor:
    n = matrix.shape[-1]
    if matrix.ndim != 2 or matrix.shape != (n, n):
        raise ValueError('Context matrix must be square')
    if not torch.isfinite(matrix).all() or not torch.equal(matrix, matrix.T):
        raise ValueError('Context matrix must be finite and exactly symmetric')
    values = matrix.detach().cpu().tolist()
    signatures = [tuple(sorted((value for j, value in enumerate(row) if j != i), reverse=True)) for i, row in enumerate(values)]
    distinct = []
    for signature in sorted(signatures, reverse=True):
        if not distinct or signature != distinct[-1]:
            distinct.append(signature)
    node_ranks = [distinct.index(signature) for signature in signatures]
    pairs = zip(rows.detach().cpu().tolist(), cols.detach().cpu().tolist())
    result = []
    for i, j in pairs:
        a, b = sorted((node_ranks[i], node_ranks[j]))
        result.append(a * n + b)
    return torch.tensor(result, dtype=torch.long, device=matrix.device)

def symmetrize(matrix: Tensor) -> Tensor:
    return 0.5 * (matrix + matrix.transpose(-1, -2))

def zero_diagonal(matrix: Tensor) -> Tensor:
    n = matrix.shape[-1]
    eye = torch.eye(n, device=matrix.device, dtype=matrix.dtype)
    return matrix * (1.0 - eye)

def adjacency_from_logits(logits: Tensor) -> Tensor:
    return zero_diagonal(symmetrize(torch.sigmoid(symmetrize(logits))))

def topk_symmetric(scores: Tensor, q: Tensor | int, *, tie_break_scores: Tensor | None=None, vectorized: bool=True) -> Tensor:
    if scores.ndim < 2 or scores.shape[-1] != scores.shape[-2]:
        raise ValueError('TopK scores must be square')
    if not torch.isfinite(scores).all():
        raise ValueError('TopK scores must be finite')
    if not torch.equal(scores, scores.transpose(-1, -2)):
        raise ValueError('TopK scores must be exactly symmetric')
    if tie_break_scores is not None:
        if tie_break_scores.shape != scores.shape or tie_break_scores.device != scores.device:
            raise ValueError('TopK secondary scores must match score shape and device')
        if not torch.isfinite(tie_break_scores).all():
            raise ValueError('TopK secondary scores must be finite')
        if not torch.equal(tie_break_scores, tie_break_scores.transpose(-1, -2)):
            raise ValueError('TopK secondary scores must be exactly symmetric')
    n = scores.shape[-1]
    lead_shape = scores.shape[:-2]
    flat = scores.reshape(-1, n, n)
    if isinstance(q, bool):
        raise ValueError('q must be an integer edge count, not bool')
    if isinstance(q, int):
        q_flat = torch.full((flat.shape[0],), q, dtype=torch.long, device=scores.device)
    else:
        q_raw = torch.as_tensor(q, device=scores.device)
        if q_raw.dtype == torch.bool:
            raise ValueError('q must contain integer edge counts, not bool')
        if q_raw.is_floating_point() and (not bool((q_raw == q_raw.round()).all())):
            raise ValueError('q must contain integer edge counts')
        q_tensor = q_raw.to(dtype=torch.long)
        if q_tensor.numel() == 1:
            q_flat = q_tensor.expand(flat.shape[0])
        else:
            q_flat = q_tensor.broadcast_to(lead_shape).reshape(-1)
    max_edges = n * (n - 1) // 2
    if ((q_flat < 0) | (q_flat > max_edges)).any():
        raise ValueError(f'q must lie in [0, {max_edges}]')
    rows, cols = torch.triu_indices(n, n, offset=1, device=scores.device)
    hard = torch.zeros_like(flat)
    values = flat[:, rows, cols]
    secondary = None if tie_break_scores is None else tie_break_scores.reshape(-1, n, n)[:, rows, cols]
    _TOPK_DIAGNOSTICS['graphs_checked'] += int(flat.shape[0])
    if vectorized and flat.shape[0] > 0 and max_edges > 0:
        ordered_all = torch.sort(values, dim=-1, descending=True).values
        interior = (q_flat > 0) & (q_flat < max_edges)
        k_index = (q_flat - 1).clamp(0, max_edges - 1)
        next_index = q_flat.clamp(0, max_edges - 1)
        cutoff_values = ordered_all.gather(1, k_index.unsqueeze(1)).squeeze(1)
        next_values = ordered_all.gather(1, next_index.unsqueeze(1)).squeeze(1)
        any_tie = bool((interior & (cutoff_values == next_values)).any())
        if not any_tie:
            selected = (values >= cutoff_values.unsqueeze(1)) & (q_flat > 0).unsqueeze(1)
            upper = torch.zeros_like(flat)
            upper[:, rows, cols] = selected.to(flat.dtype)
            return (upper + upper.transpose(-1, -2)).reshape(*lead_shape, n, n)
    tied_graphs: list[int] = []
    resolved_selections: dict[int, Tensor] = {}
    for graph_idx in range(flat.shape[0]):
        k = int(q_flat[graph_idx].item())
        if 0 < k < max_edges:
            ordered = torch.sort(values[graph_idx], descending=True).values
            if bool(ordered[k - 1] == ordered[k]):
                _TOPK_DIAGNOSTICS['cutoff_ties'] += 1
                if secondary is None:
                    tied_graphs.append(graph_idx)
                    continue
                cutoff = ordered[k - 1]
                above = torch.where(values[graph_idx] > cutoff)[0]
                group = torch.where(values[graph_idx] == cutoff)[0]
                needed = k - above.numel()
                group_values = secondary[graph_idx, group]
                secondary_ordered = torch.sort(group_values, descending=True).values
                if bool(secondary_ordered[needed - 1] == secondary_ordered[needed]):
                    cutoff_secondary = secondary_ordered[needed - 1]
                    secondary_above = group[group_values > cutoff_secondary]
                    content_group = group[group_values == cutoff_secondary]
                    content_needed = needed - secondary_above.numel()
                    priorities = intrinsic_edge_priorities(tie_break_scores.reshape(-1, n, n)[graph_idx], rows[content_group], cols[content_group])
                    priority_ordered = priorities.sort().values
                    if bool(priority_ordered[content_needed - 1] == priority_ordered[content_needed]):
                        _TOPK_CONTEXT_DIAGNOSTICS['context_unresolved_graphs'] += 1
                        tied_graphs.append(graph_idx)
                        continue
                    selected_content = torch.topk(priorities, k=content_needed, largest=False, sorted=False).indices
                    resolved_selections[graph_idx] = torch.cat((above, secondary_above, content_group[selected_content]))
                    _TOPK_CONTEXT_DIAGNOSTICS['context_resolved_graphs'] += 1
                else:
                    selected_group = torch.topk(group_values, k=needed, sorted=False).indices
                    resolved_selections[graph_idx] = torch.cat((above, group[selected_group]))
                _TOPK_DIAGNOSTICS['resolved_cutoff_ties'] += 1
    if tied_graphs:
        raise TopKCutoffTieError(tied_graphs)
    for graph_idx in range(flat.shape[0]):
        k = int(q_flat[graph_idx].item())
        if k == 0:
            continue
        selected = resolved_selections.get(graph_idx)
        if selected is None:
            selected = torch.topk(values[graph_idx], k=k, largest=True, sorted=False).indices
        edge_rows = rows[selected]
        edge_cols = cols[selected]
        hard[graph_idx, edge_rows, edge_cols] = 1.0
        hard[graph_idx, edge_cols, edge_rows] = 1.0
    return hard.reshape(*lead_shape, n, n)

def straight_through_adjacency(hard: Tensor, soft: Tensor) -> Tensor:
    if hard.shape != soft.shape:
        raise ValueError('hard and soft adjacency shapes must match')
    return (hard - soft).detach() + soft

def logits_to_st_adjacency(logits: Tensor, q: Tensor | int) -> Tuple[Tensor, Tensor, Tensor]:
    soft = adjacency_from_logits(logits)
    hard = topk_symmetric(soft, q, tie_break_scores=symmetrize(logits).detach())
    st = straight_through_adjacency(hard, soft)
    return (soft, hard, st)


RELAXATION_MODES = ('budgeted_sigmoid', 'unbudgeted_sigmoid', 'straight_through')
_BISECTION_STEPS = 80


def _as_budget_vector(q, count: int, device: torch.device) -> Tensor:
    if isinstance(q, bool):
        raise ValueError('q must be an integer edge count, not bool')
    if isinstance(q, int):
        return torch.full((count,), q, dtype=torch.long, device=device)
    q_tensor = torch.as_tensor(q, device=device)
    if q_tensor.dtype == torch.bool:
        raise ValueError('q must contain integer edge counts, not bool')
    if q_tensor.is_floating_point() and not bool((q_tensor == q_tensor.round()).all()):
        raise ValueError('q must contain integer edge counts')
    q_tensor = q_tensor.to(dtype=torch.long).reshape(-1)
    if q_tensor.numel() == 1:
        return q_tensor.expand(count).clone()
    if q_tensor.numel() != count:
        raise ValueError('q must be a scalar or provide one budget per graph')
    return q_tensor


def budgeted_relaxation(logits: Tensor, q, *, temperature: float = 1.0) -> Tensor:
    if logits.ndim < 2 or logits.shape[-1] != logits.shape[-2]:
        raise ValueError('Edge scores must be square')
    if not (isinstance(temperature, (int, float)) and not isinstance(temperature, bool) and temperature > 0.0):
        raise ValueError('relaxation temperature must be positive')
    n = logits.shape[-1]
    lead = logits.shape[:-2]
    scores = symmetrize(logits).reshape(-1, n, n)
    count = scores.shape[0]
    rows, cols = torch.triu_indices(n, n, offset=1, device=logits.device)
    upper = scores[:, rows, cols]
    max_edges = upper.shape[-1]
    budgets = _as_budget_vector(q, count, logits.device)
    if bool(((budgets < 0) | (budgets > max_edges)).any()):
        raise ValueError(f'q must lie in [0, {max_edges}]')
    tau = float(temperature)
    full = (budgets == max_edges).unsqueeze(-1)
    values = torch.where(full, torch.ones_like(upper), torch.zeros_like(upper))
    interior = (budgets > 0) & (budgets < max_edges)
    if bool(interior.any()):
        s = upper[interior]
        target = budgets[interior].to(torch.float64)
        with torch.no_grad():
            s64 = s.detach().to(torch.float64)
            lo = s64.min(dim=-1).values - 60.0 * tau
            hi = s64.max(dim=-1).values + 60.0 * tau
            for _ in range(_BISECTION_STEPS):
                mid = 0.5 * (lo + hi)
                mass = torch.sigmoid((s64 - mid.unsqueeze(-1)) / tau).sum(dim=-1)
                too_much = mass > target
                lo = torch.where(too_much, mid, lo)
                hi = torch.where(too_much, hi, mid)
            threshold64 = 0.5 * (lo + hi)
            a64 = torch.sigmoid((s64 - threshold64.unsqueeze(-1)) / tau)
            slope = (a64 * (1.0 - a64)).sum(dim=-1).clamp_min(1e-12)
        threshold = threshold64.to(s.dtype)
        if s.requires_grad:
            mass_live = torch.sigmoid((s - threshold.unsqueeze(-1)) / tau).sum(dim=-1)
            threshold = threshold + tau * (mass_live - mass_live.detach()) / slope.to(s.dtype)
        relaxed_interior = torch.sigmoid((s - threshold.unsqueeze(-1)) / tau)
        index = torch.nonzero(interior, as_tuple=True)[0]
        values = values.index_put((index,), relaxed_interior)
    dense = scores.new_zeros(count, n, n)
    graph_index = torch.arange(count, device=logits.device).unsqueeze(-1).expand(-1, max_edges)
    dense = dense.index_put((graph_index, rows.expand(count, -1), cols.expand(count, -1)), values)
    dense = dense + dense.transpose(-1, -2)
    return dense.reshape(*lead, n, n)


def discrete_projection(logits: Tensor, q) -> Tensor:
    with torch.no_grad():
        detached = logits.detach()
        return topk_symmetric(adjacency_from_logits(detached), q, tie_break_scores=symmetrize(detached))


def relax_adjacency(logits: Tensor, q, *, mode: str = 'budgeted_sigmoid', temperature: float = 1.0, hard: Tensor | None = None) -> Tensor:
    if mode == 'budgeted_sigmoid':
        return budgeted_relaxation(logits, q, temperature=temperature)
    if mode == 'unbudgeted_sigmoid':
        return adjacency_from_logits(logits)
    if mode == 'straight_through':
        soft = adjacency_from_logits(logits)
        projected = discrete_projection(logits, q) if hard is None else hard
        return straight_through_adjacency(projected, soft)
    raise ValueError(f'Unknown adjacency relaxation mode: {mode!r}; expected one of {RELAXATION_MODES}')

def pair_mask(mask: Tensor, dtype: torch.dtype) -> Tensor:
    return (mask.unsqueeze(-1) & mask.unsqueeze(-2)).to(dtype)

def apply_graph_mask(adj: Tensor, x: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    pair = pair_mask(mask, adj.dtype)
    return (adj * pair, x * mask.unsqueeze(-1).to(x.dtype))

def normalized_adjacency(adj: Tensor, mask: Tensor, eps: float=1e-08) -> Tensor:
    adj, _ = apply_graph_mask(adj, torch.zeros_like(mask, dtype=adj.dtype).unsqueeze(-1), mask)
    n = adj.shape[-1]
    identity = torch.eye(n, dtype=adj.dtype, device=adj.device).unsqueeze(0)
    identity = identity * mask.unsqueeze(-1).to(adj.dtype)
    hat_adj = adj + identity
    degree = hat_adj.sum(dim=-1)
    inv_sqrt = torch.where(mask, degree.clamp_min(eps).rsqrt(), torch.zeros_like(degree))
    return inv_sqrt.unsqueeze(-1) * hat_adj * inv_sqrt.unsqueeze(-2)

def normalized_dirichlet_energy(adj: Tensor, x: Tensor, mask: Tensor, eps: float=1e-08) -> Tensor:
    adj, x = apply_graph_mask(adj, x, mask)
    norm_adj = normalized_adjacency(adj, mask, eps=eps)
    laplacian_x = x - torch.bmm(norm_adj, x)
    numerator = (x * laplacian_x).sum(dim=(-1, -2))
    denominator = x.square().sum(dim=(-1, -2)) + eps
    return numerator / denominator

def edge_density(adj: Tensor, mask: Tensor, eps: float=1e-08) -> Tensor:
    adj, _ = apply_graph_mask(adj, torch.zeros_like(mask, dtype=adj.dtype).unsqueeze(-1), mask)
    n = mask.sum(dim=-1).to(adj.dtype)
    denominator = n * (n - 1.0) + eps
    return adj.sum(dim=(-1, -2)) / denominator

def structural_statistics(adj: Tensor, x: Tensor, mask: Tensor, eps: float=1e-08) -> Tensor:
    adj, x = apply_graph_mask(adj, x, mask)
    mask_f = mask.to(x.dtype)
    n = mask_f.sum(dim=-1)
    degree = adj.sum(dim=-1)
    normalized_degree = degree / (n.unsqueeze(-1) - 1.0 + eps)
    degree_mean = (normalized_degree * mask_f).sum(dim=-1) / n.clamp_min(1.0)
    degree_var = ((normalized_degree - degree_mean.unsqueeze(-1)).square() * mask_f).sum(dim=-1) / n.clamp_min(1.0)
    a3 = torch.bmm(torch.bmm(adj, adj), adj)
    triangle_trace = a3.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    triangle_denominator = n * (n - 1.0) * (n - 2.0) + eps
    triangle = triangle_trace / triangle_denominator
    node_norm = torch.linalg.vector_norm(x, dim=-1)
    mean_norm = (node_norm * mask_f).sum(dim=-1) / n.clamp_min(1.0)
    var_norm = ((node_norm - mean_norm.unsqueeze(-1)).square() * mask_f).sum(dim=-1) / n.clamp_min(1.0)
    return torch.stack([degree_var, triangle, mean_norm, var_norm], dim=-1)

def spectral_membership(energy: Tensor, anchors: Tensor, delta_mu: Tensor | float, eps: float=1e-08) -> Tensor:
    delta = torch.as_tensor(delta_mu, device=energy.device, dtype=energy.dtype)
    delta = delta.clamp_min(eps)
    squared = (energy.unsqueeze(-1) - anchors.unsqueeze(0)).square()
    logits = -squared / (2.0 * delta.square())
    return torch.softmax(logits, dim=-1)

def full_mask(batch_size: int, num_nodes: int, device: torch.device | str) -> Tensor:
    return torch.ones(batch_size, num_nodes, dtype=torch.bool, device=device)
