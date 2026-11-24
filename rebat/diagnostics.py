from __future__ import annotations
import math
from typing import Optional
import torch
from torch import Tensor
import torch.nn.functional as F

EPS_DIAG = 1e-8


def _none_if_small(numerator: Tensor, denominator: Tensor) -> Optional[float]:
    if float(denominator) <= EPS_DIAG:
        return None
    return float(numerator / denominator)


def kl_probability(p: Tensor, q: Tensor, epsilon: float) -> Tensor:
    return (p * (torch.log(p + epsilon) - torch.log(q + epsilon))).sum(dim=-1)


def js_probability(p: Tensor, q: Tensor, epsilon: float) -> Tensor:
    midpoint = 0.5 * (p + q)
    return 0.5 * kl_probability(p, midpoint, epsilon) + 0.5 * kl_probability(q, midpoint, epsilon)


def class_margin(probabilities: Tensor, labels: Tensor) -> Tensor:
    num_classes = probabilities.shape[-1]
    shape = probabilities.shape[:-1]
    expanded = labels.expand(shape)
    correct = probabilities.gather(-1, expanded.unsqueeze(-1)).squeeze(-1)
    other = probabilities.masked_fill(F.one_hot(expanded, num_classes).bool(), float('-inf')).amax(dim=-1)
    return correct - other


@torch.no_grad()
def semantic_diagnostics(source: Tensor, refined: Tensor, labels: Tensor, weights: Tensor, temperatures: Tensor, epsilon: float) -> dict:
    if source.shape != refined.shape or source.ndim != 3 or source.shape[0] != 2:
        raise ValueError('Teacher probabilities must be [2, CM, C]')
    if labels.shape != (source.shape[1],):
        raise ValueError('Need one basis label per basis')
    margins = class_margin(source, labels)
    valid = margins > 0
    flips = (refined.argmax(dim=-1) != labels.unsqueeze(0)) & valid
    raw = kl_probability(source, refined, epsilon)
    scaled = raw * temperatures.view(2, 1).square()
    source_js = js_probability(source[0], source[1], epsilon)
    refined_js = js_probability(refined[0], refined[1], epsilon)
    increment = torch.relu(refined_js - source_js)
    positive = int(valid.sum())
    flipped = int(flips.sum())
    total = int(valid.numel())
    per_teacher_positive = valid.sum(dim=1).tolist()
    per_teacher_flips = flips.sum(dim=1).tolist()
    label_mismatch = refined.argmax(dim=-1) != labels.unsqueeze(0)
    source_error = source.argmax(dim=-1) != labels.unsqueeze(0)
    return {
        'valid_source_pairs': valid.cpu(), 'source_margins': margins.cpu(), 'conditional_flips': flips.cpu(),
        'positive_margin_count': positive, 'flip_count': flipped, 'all_pair_count': total,
        'positive_margin_count_per_teacher': [int(v) for v in per_teacher_positive], 'flip_count_per_teacher': [int(v) for v in per_teacher_flips],
        'positive_margin_coverage_percent': 100.0 * positive / total,
        'conditional_discrete_flip_percent': None if positive == 0 else 100.0 * flipped / positive,
        'conditional_flip_undefined_reason': None if positive > 0 else 'empty source positive-margin set',
        'unconditional_label_mismatch_percent': float(100.0 * label_mismatch.float().mean()),
        'source_label_error_percent': float(100.0 * source_error.float().mean()),
        'kl_raw_per_teacher_basis': raw.cpu(), 'kl_scaled_per_teacher_basis': scaled.cpu(),
        'weighted_raw_kl_per_teacher': (raw * weights.unsqueeze(0)).sum(dim=-1).cpu(),
        'weighted_scaled_kl_per_teacher': (scaled * weights.unsqueeze(0)).sum(dim=-1).cpu(),
        'weighted_raw_kl_average': float((raw * weights.unsqueeze(0)).sum(dim=-1).mean()),
        'source_js': source_js.cpu(), 'refined_js': refined_js.cpu(), 'js_positive_increment_per_basis': increment.cpu(),
        'weighted_positive_js_increment': float((weights * increment).sum()),
        'weighted_squared_js_increment': float((weights * increment.square()).sum()),
    }


@torch.no_grad()
def transport_diagnostics(plan, relaxed_v: Tensor, discrete_v: Tensor) -> dict:
    b = plan.basis_descriptor
    if relaxed_v.shape != b.shape or discrete_v.shape != b.shape:
        raise ValueError('Expected descriptor shape [C, M, D]')
    c_count, m_count, _ = b.shape
    omega = plan.resolution_mass
    w = (omega / c_count).unsqueeze(0).expand(c_count, -1)
    r = plan.source_center
    center = plan.target_barycenter
    anchors = plan.target_anchors
    d = anchors - b
    d_m = d.mean(dim=0)
    s = center - r
    g_pre = (omega * s.norm(dim=-1)).sum()
    g_anchor = (omega * (center - anchors.mean(dim=0)).norm(dim=-1)).sum()
    g_rel = (omega * (center - relaxed_v.mean(dim=0)).norm(dim=-1)).sum()
    g_disc = (omega * (center - discrete_v.mean(dim=0)).norm(dim=-1)).sum()
    e_anchor_rel = (w * (relaxed_v - anchors).norm(dim=-1)).sum()
    e_anchor_disc = (w * (discrete_v - anchors).norm(dim=-1)).sum()
    e_proj = (w * (discrete_v - relaxed_v).norm(dim=-1)).sum()
    kappa_mass = (omega * plan.kappa).sum()
    kappa_gap = _none_if_small((omega * plan.kappa * s.norm(dim=-1)).sum(), g_pre)
    if c_count > 1:
        pairs = [(i, j) for i in range(c_count) for j in range(i + 1, c_count)]
        scale = 2.0 / (c_count * (c_count - 1))
        offset_abs = scale * sum((omega * ((discrete_v[i] - discrete_v[j]) - (b[i] - b[j])).norm(dim=-1)).sum() for i, j in pairs)
        offset_source = scale * sum((omega * (b[i] - b[j]).norm(dim=-1)).sum() for i, j in pairs)
        offset_rel = _none_if_small(offset_abs, offset_source)
    else:
        offset_abs = offset_source = torch.zeros(())
        offset_rel = None
    planned = d_m.norm(dim=-1)
    actual_vec = discrete_v.mean(dim=0) - r
    actual = actual_vec.norm(dim=-1)
    movement_error = (actual_vec - d_m).norm(dim=-1)
    q = plan.responsibilities
    entropy = 0.0 if m_count == 1 else float((-torch.special.xlogy(q, q).sum(dim=-1) / math.log(m_count)).mean())
    reduction = _none_if_small(100.0 * (g_pre - g_disc), g_pre)
    per_resolution_anchor = (discrete_v - anchors).norm(dim=-1).mean(dim=0)
    per_resolution_projection = (discrete_v - relaxed_v).norm(dim=-1).mean(dim=0)
    return {
        'gap_pre': float(g_pre), 'gap_anchor': float(g_anchor), 'gap_rel': float(g_rel), 'gap_disc': float(g_disc),
        'gap_post': float(g_disc), 'gap_absolute_reduction': float(g_pre - g_disc),
        'gap_reduction_percent': reduction, 'gap_reduction_undefined_reason': None if reduction is not None else 'G_pre <= 1e-8',
        'normalized_entropy': entropy, 'mass_weighted_kappa': float(kappa_mass), 'gap_weighted_kappa': kappa_gap,
        'anchor_error_rel': float(e_anchor_rel), 'anchor_error_disc': float(e_anchor_disc), 'anchor_error': float(e_anchor_disc),
        'projection_gap': float(e_proj),
        'offset_abs': float(offset_abs), 'offset_source_scale': float(offset_source), 'offset_relative': offset_rel, 'offset_distortion': offset_rel,
        'planned_displacement_per_resolution': planned.cpu().tolist(), 'actual_displacement_per_resolution': actual.cpu().tolist(),
        'movement_error_per_resolution': movement_error.cpu().tolist(), 'anchor_error_per_resolution': per_resolution_anchor.cpu().tolist(),
        'projection_gap_per_resolution': per_resolution_projection.cpu().tolist(), 'resolution_mass': omega.cpu().tolist(), 'kappa': plan.kappa.cpu().tolist(),
    }


@torch.no_grad()
def edit_diagnostics(*, source_hard: Tensor, final_hard: Tensor, source_x: Tensor, final_x: Tensor, feature_type: str, weights: Tensor, budgets: Tensor) -> dict:
    n = source_hard.shape[-1]
    upper = torch.triu(torch.ones(n, n, dtype=torch.bool, device=source_hard.device), 1)
    a = (source_hard > 0) & upper
    bb = (final_hard > 0) & upper
    intersection = (a & bb).sum(dim=(-1, -2)).double()
    union = (a | bb).sum(dim=(-1, -2)).double()
    jaccard = torch.where(union > 0, intersection / union.clamp_min(1.0), torch.ones_like(union))
    added = (~a & bb & upper).sum(dim=(-1, -2))
    deleted = (a & ~bb).sum(dim=(-1, -2))
    replace_valid = budgets > 0
    edge_replace = torch.where(replace_valid, deleted.double() / budgets.clamp_min(1).double(), torch.full_like(intersection, float('nan')))
    w = weights.double()

    def weighted(values: Tensor, valid: Tensor) -> dict:
        mass = float(w[valid].sum())
        return {'weighted_mean': None if mass <= EPS_DIAG else float((w[valid] * values[valid]).sum() / mass), 'valid_bases': int(valid.sum()), 'valid_weight_mass': mass}
    output = {'jaccard_per_basis': jaccard.float().cpu(), 'added_edges_per_basis': added.cpu(), 'deleted_edges_per_basis': deleted.cpu(), 'edge_replace_per_basis': edge_replace.float().cpu(),
              'jaccard': weighted(jaccard, torch.ones_like(replace_valid)), 'edge_replace': weighted(edge_replace, replace_valid), 'feature_change_type': feature_type}
    delta = (final_x - source_x).double()
    if feature_type == 'continuous':
        numerator = delta.flatten(1).norm(dim=-1)
        source_norm = source_x.double().flatten(1).norm(dim=-1)
        relative_valid = source_norm > EPS_DIAG
        relative = torch.where(relative_valid, numerator / source_norm.clamp_min(EPS_DIAG), torch.full_like(numerator, float('nan')))
        rms = numerator / math.sqrt(source_x.shape[-2] * source_x.shape[-1])
        output.update({'feature_relative_frobenius_per_basis': relative.float().cpu(), 'feature_rms_per_basis': rms.float().cpu(), 'feature_relative_frobenius': weighted(relative, relative_valid), 'feature_rms': weighted(rms, torch.ones_like(relative_valid))})
    else:
        tv = 0.5 * delta.abs().sum(dim=-1).mean(dim=-1)
        output.update({'categorical_probability_tv_per_basis': tv.float().cpu(), 'categorical_probability_tv': weighted(tv, torch.ones_like(replace_valid))})
    return output
