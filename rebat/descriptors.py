from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Mapping, Sequence
import torch
from torch import Tensor, nn
from .basis import BasisBatch
from .graph_ops import normalized_dirichlet_energy, spectral_membership, structural_statistics
from .models import GraphClassifier
from .types import DenseGraph, collate_dense_graphs
from .utils import chunked
RawBlocks = Dict[str, Tensor]

@dataclass(frozen=True)
class BlockMoments:
    mean: Tensor
    std: Tensor

    def to_state(self) -> dict:
        return {'mean': self.mean.detach().cpu(), 'std': self.std.detach().cpu()}

    @classmethod
    def from_state(cls, state: dict, device: torch.device | str='cpu') -> 'BlockMoments':
        return cls(mean=state['mean'].to(device), std=state['std'].to(device))

@dataclass(frozen=True)
class SupportCertificate:
    source_moments: Dict[str, BlockMoments]
    prototypes: Tensor
    radii: Tensor

    def to_state(self) -> dict:
        return {'source_moments': {key: value.to_state() for key, value in self.source_moments.items()}, 'prototypes': self.prototypes.detach().cpu(), 'radii': self.radii.detach().cpu()}

    @classmethod
    def from_state(cls, state: dict, device: torch.device | str='cpu') -> 'SupportCertificate':
        return cls(source_moments={key: BlockMoments.from_state(value, device) for key, value in state['source_moments'].items()}, prototypes=state['prototypes'].to(device), radii=state['radii'].to(device))

class DescriptorSystem(nn.Module):

    def __init__(self, descriptor_teacher: GraphClassifier, teacher_probe: Tensor, anchors: Tensor, delta_mu: Tensor | float, *, epsilon: float, teacher_center: Tensor | None=None) -> None:
        super().__init__()
        self.teacher = descriptor_teacher
        self.register_buffer('teacher_probe', teacher_probe.detach().clone())
        center = torch.zeros(teacher_probe.shape[0], dtype=teacher_probe.dtype, device=teacher_probe.device) if teacher_center is None else teacher_center.detach().clone()
        self.register_buffer('teacher_center', center)
        self.register_buffer('anchors', anchors.detach().clone())
        self.register_buffer('delta_mu', torch.as_tensor(delta_mu, dtype=anchors.dtype).detach().clone())
        self.epsilon = epsilon

    @property
    def has_teacher_probe(self) -> bool:
        return self.teacher_probe.ndim == 2 and self.teacher_probe.shape[1] > 0

    def raw_blocks(self, adj: Tensor, x: Tensor, mask: Tensor) -> RawBlocks:
        return self.raw_blocks_and_embedding(adj, x, mask, need_embedding=False)[0]

    def raw_blocks_and_embedding(self, adj: Tensor, x: Tensor, mask: Tensor, *, need_embedding: bool=True) -> tuple[RawBlocks, Tensor | None]:
        energy = normalized_dirichlet_energy(adj, x, mask, eps=self.epsilon)
        spectral = spectral_membership(energy, self.anchors, self.delta_mu, eps=self.epsilon)
        structural = structural_statistics(adj, x, mask, eps=self.epsilon)
        output: RawBlocks = {'mu': spectral, 'chi': structural}
        embedding = None
        if self.has_teacher_probe or need_embedding:
            embedding = self.teacher.encode(adj, x, mask)
        if self.has_teacher_probe:
            output['h'] = (embedding - self.teacher_center) @ self.teacher_probe
        return output, embedding

@torch.no_grad()
def collect_raw_blocks(descriptor: DescriptorSystem, graphs: Sequence[DenseGraph], *, batch_size: int, device: torch.device | str) -> RawBlocks:
    collected: dict[str, list[Tensor]] = {}
    descriptor.eval()
    for part in chunked(graphs, batch_size):
        batch = collate_dense_graphs(part, device=device)
        raw = descriptor.raw_blocks(batch.adj, batch.x, batch.mask)
        for key, value in raw.items():
            collected.setdefault(key, []).append(value.detach())
    return {key: torch.cat(values, dim=0) for key, values in collected.items()}

@torch.no_grad()
def basis_raw_blocks(descriptor: DescriptorSystem, basis: BasisBatch, *, relaxed: bool=False) -> RawBlocks:
    descriptor.eval()
    adjacency = basis.adj_rel if relaxed else basis.adj_hard
    return {key: value.detach() for key, value in descriptor.raw_blocks(adjacency, basis.x, basis.mask).items()}

def block_moments(raw: Mapping[str, Tensor], epsilon: float) -> Dict[str, BlockMoments]:
    return {key: BlockMoments(mean=value.mean(dim=0), std=value.var(dim=0, unbiased=False).clamp_min(0.0).sqrt()) for key, value in raw.items()}

def domain_balanced_moments(basis_raw: Mapping[str, Tensor], target_raw: Mapping[str, Tensor], *, epsilon: float) -> Dict[str, BlockMoments]:
    if basis_raw.keys() != target_raw.keys():
        raise ValueError('Basis and target raw blocks must have identical keys')
    output: Dict[str, BlockMoments] = {}
    for key in basis_raw:
        b = basis_raw[key]
        t = target_raw[key]
        mean_b = b.mean(dim=0)
        mean_t = t.mean(dim=0)
        var_b = b.var(dim=0, unbiased=False)
        var_t = t.var(dim=0, unbiased=False)
        output[key] = BlockMoments(mean=0.5 * mean_b + 0.5 * mean_t, std=(0.5 * var_b + 0.5 * var_t + epsilon).sqrt())
    return output

def _normalized_blocks(raw: Mapping[str, Tensor], moments: Mapping[str, BlockMoments], *, source_support: bool, epsilon: float) -> Dict[str, Tensor]:
    normalized: Dict[str, Tensor] = {}
    for key, value in raw.items():
        stats = moments[key]
        denominator = stats.std + epsilon if source_support else stats.std
        normalized[key] = (value - stats.mean) / denominator
    return normalized

def concatenate_descriptor(raw: Mapping[str, Tensor], moments: Mapping[str, BlockMoments], *, alpha_mu: float, alpha_chi: float, source_support: bool, epsilon: float) -> Tensor:
    z = _normalized_blocks(raw, moments, source_support=source_support, epsilon=epsilon)
    blocks = ([z['h']] if 'h' in z else []) + [alpha_mu * z['mu'], alpha_chi * z['chi']]
    return torch.cat(blocks, dim=-1)

@torch.no_grad()
def build_support_certificate(*, basis_raw: Mapping[str, Tensor], calibration_raw: Mapping[str, Tensor], num_classes: int, num_resolutions: int, alpha_mu: float, alpha_chi: float, quantile: float, epsilon: float) -> SupportCertificate:
    if quantile != 0.95:
        raise ValueError('ReBaT fixes the source-support radius quantile at 0.95')
    source_moments = block_moments(basis_raw, epsilon)
    basis_v = concatenate_descriptor(basis_raw, source_moments, alpha_mu=alpha_mu, alpha_chi=alpha_chi, source_support=True, epsilon=epsilon)
    calibration_v = concatenate_descriptor(calibration_raw, source_moments, alpha_mu=alpha_mu, alpha_chi=alpha_chi, source_support=True, epsilon=epsilon)
    descriptor_dim = basis_v.shape[-1]
    basis_grid = basis_v.reshape(num_classes, num_resolutions, descriptor_dim)
    prototypes = basis_grid.mean(dim=0)
    distances = (calibration_v.unsqueeze(1) - prototypes.unsqueeze(0)).square().sum(dim=-1)
    assignment = distances.argmin(dim=-1)
    nearest_distances = distances.gather(1, assignment.unsqueeze(1)).squeeze(1)
    pooled_radius = torch.quantile(nearest_distances, quantile)
    radii = torch.empty(num_resolutions, device=basis_v.device, dtype=basis_v.dtype)
    for m in range(num_resolutions):
        selected = distances[assignment == m, m]
        if selected.numel() >= 2:
            radii[m] = torch.quantile(selected, quantile)
        else:
            radii[m] = pooled_radius
    return SupportCertificate(source_moments=source_moments, prototypes=prototypes, radii=radii)
