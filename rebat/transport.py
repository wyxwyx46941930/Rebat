from __future__ import annotations
from dataclasses import asdict, dataclass, field, replace
import math
from typing import Dict, Mapping, Optional
import torch
from torch import Tensor
from .descriptors import BlockMoments, SupportCertificate, concatenate_descriptor, domain_balanced_moments

RELIABILITY_MODES = ('full', 'assignment', 'certainty', 'support')
SHRINK_MODES = ('evidence', 'none')
DISPLACEMENT_MODES = ('resolution', 'shared')


@dataclass(frozen=True)
class TransportVariant:
    reliability: str = 'full'
    shrink: str = 'evidence'
    displacement: str = 'resolution'

    def validate(self) -> None:
        if self.reliability not in RELIABILITY_MODES:
            raise ValueError(f'reliability must be one of {RELIABILITY_MODES}')
        if self.shrink not in SHRINK_MODES:
            raise ValueError(f'shrink must be one of {SHRINK_MODES}')
        if self.displacement not in DISPLACEMENT_MODES:
            raise ValueError(f'displacement must be one of {DISPLACEMENT_MODES}')

    @property
    def is_full(self) -> bool:
        return self == TransportVariant()


@dataclass(frozen=True)
class TransportPlan:
    transport_moments: Dict[str, BlockMoments]
    basis_descriptor: Tensor
    target_descriptor: Tensor
    target_support_descriptor: Tensor
    distances: Tensor
    assignment_temperature: Tensor
    responsibilities: Tensor
    entropy_reliability: Tensor
    support_proximity: Tensor
    evidence_weights: Tensor
    resolution_mass: Tensor
    supported_mass: Tensor
    kappa: Tensor
    zero_evidence: Tensor
    target_barycenter: Tensor
    source_center: Tensor
    target_anchors: Tensor
    support_scores: Tensor
    shift: Optional[Tensor] = None
    displacement: Optional[Tensor] = None
    shared_base_shift: Optional[Tensor] = None
    full_entropy_reliability: Optional[Tensor] = None
    full_support_proximity: Optional[Tensor] = None
    support_distances: Optional[Tensor] = None
    support_relative_excess: Optional[Tensor] = None
    support_radii: Optional[Tensor] = None
    variant: dict = field(default_factory=lambda: asdict(TransportVariant()))

    @property
    def sample_entropy_reliability(self) -> Tensor:
        return self.entropy_reliability

    @property
    def eta(self) -> Tensor:
        return self.evidence_weights

    @property
    def reliability(self) -> Tensor:
        return self.kappa

    @property
    def zeta(self) -> Tensor:
        return self.support_scores

    def diagnostics_state(self) -> dict:
        keys = ('distances', 'assignment_temperature', 'responsibilities', 'entropy_reliability', 'support_proximity', 'evidence_weights', 'resolution_mass', 'supported_mass', 'kappa', 'zero_evidence', 'target_barycenter', 'source_center', 'target_anchors', 'support_scores', 'shift', 'displacement', 'shared_base_shift', 'support_distances', 'support_relative_excess', 'support_radii')
        state = {key: getattr(self, key).detach().cpu() for key in keys if getattr(self, key) is not None}
        state['reliability'] = self.kappa.detach().cpu()
        state['variant'] = dict(self.variant)
        return state


def _entropy_certainty(q: Tensor, num_resolutions: int) -> Tensor:
    if num_resolutions == 1:
        return torch.ones(q.shape[0], device=q.device, dtype=q.dtype)
    entropy = -torch.special.xlogy(q, q).sum(dim=-1)
    return (1.0 - entropy / math.log(num_resolutions)).clamp(0.0, 1.0)


def _evidence_statistics(*, q: Tensor, eta: Tensor, target_v: Tensor, source_center: Tensor, epsilon: float, shrink: str) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    supported_mass = eta.sum(dim=0)
    zero_evidence = supported_mass <= epsilon
    barycenter = eta.transpose(0, 1) @ target_v / (supported_mass.unsqueeze(-1) + epsilon)
    barycenter = torch.where(zero_evidence.unsqueeze(-1), source_center, barycenter)
    if shrink == 'evidence':
        kappa = supported_mass / (q.sum(dim=0) + epsilon)
    else:
        kappa = torch.ones_like(supported_mass)
    kappa = torch.where(zero_evidence, torch.zeros_like(kappa), kappa)
    return supported_mass, zero_evidence, barycenter, kappa


@torch.no_grad()
def estimate_transport(*, basis_raw: Mapping[str, Tensor], target_raw: Mapping[str, Tensor], support_certificate: SupportCertificate, num_classes: int, num_resolutions: int, alpha_mu: float, alpha_chi: float, epsilon: float, epsilon_tau: float, variant: TransportVariant | None=None) -> TransportPlan:
    moments = domain_balanced_moments(basis_raw, target_raw, epsilon=epsilon)
    basis_v_flat = concatenate_descriptor(basis_raw, moments, alpha_mu=alpha_mu, alpha_chi=alpha_chi, source_support=False, epsilon=epsilon)
    target_v = concatenate_descriptor(target_raw, moments, alpha_mu=alpha_mu, alpha_chi=alpha_chi, source_support=False, epsilon=epsilon)
    target_v_sup = concatenate_descriptor(target_raw, support_certificate.source_moments, alpha_mu=alpha_mu, alpha_chi=alpha_chi, source_support=True, epsilon=epsilon)
    descriptor_dim = basis_v_flat.shape[-1]
    basis_v = basis_v_flat.reshape(num_classes, num_resolutions, descriptor_dim)
    source_center = basis_v.mean(dim=0)
    distances = (target_v.unsqueeze(1) - source_center.unsqueeze(0)).square().sum(dim=-1)
    tau = torch.maximum(torch.quantile(distances.reshape(-1), 0.5), torch.tensor(epsilon_tau, device=distances.device, dtype=distances.dtype))
    q = torch.softmax(-distances / tau, dim=-1)
    xi_ent = _entropy_certainty(q, num_resolutions)
    support_distances = (target_v_sup.unsqueeze(1) - support_certificate.prototypes.unsqueeze(0)).square().sum(dim=-1)
    relative_excess = support_distances / (support_certificate.radii.unsqueeze(0) + epsilon) - 1.0
    xi_sup = torch.exp(-torch.relu(relative_excess))
    eta = q * xi_ent.unsqueeze(1) * xi_sup
    omega = q.mean(dim=0)
    supported_mass, zero_evidence, barycenter, kappa = _evidence_statistics(q=q, eta=eta, target_v=target_v, source_center=source_center, epsilon=epsilon, shrink='evidence')
    shift = barycenter - source_center
    displacement = kappa.unsqueeze(-1) * shift
    anchors = basis_v + displacement.unsqueeze(0)
    zeta = (xi_ent * (q * xi_sup).sum(dim=-1)).clamp(0.0, 1.0)
    plan = TransportPlan(transport_moments={key: BlockMoments(value.mean.detach(), value.std.detach()) for key, value in moments.items()}, basis_descriptor=basis_v.detach(), target_descriptor=target_v.detach(), target_support_descriptor=target_v_sup.detach(), distances=distances.detach(), assignment_temperature=tau.detach(), responsibilities=q.detach(), entropy_reliability=xi_ent.detach(), support_proximity=xi_sup.detach(), evidence_weights=eta.detach(), resolution_mass=omega.detach(), supported_mass=supported_mass.detach(), kappa=kappa.detach(), zero_evidence=zero_evidence.detach(), target_barycenter=barycenter.detach(), source_center=source_center.detach(), target_anchors=anchors.detach(), support_scores=zeta.detach(), shift=shift.detach(), displacement=displacement.detach(), full_entropy_reliability=xi_ent.detach(), full_support_proximity=xi_sup.detach(), support_distances=support_distances.detach(), support_relative_excess=relative_excess.detach(), support_radii=support_certificate.radii.detach().clone())
    if variant is None or variant.is_full:
        return plan
    return derive_plan(plan, variant, epsilon=epsilon)


@torch.no_grad()
def derive_plan(full: TransportPlan, variant: TransportVariant, *, epsilon: float) -> TransportPlan:
    variant.validate()
    if not (math.isfinite(epsilon) and epsilon > 0):
        raise ValueError('epsilon must be positive and finite')
    q = full.responsibilities
    xi_ent_full = full.full_entropy_reliability if full.full_entropy_reliability is not None else full.entropy_reliability
    xi_sup_full = full.full_support_proximity if full.full_support_proximity is not None else full.support_proximity
    ones_j = torch.ones_like(xi_ent_full)
    ones_jm = torch.ones_like(xi_sup_full)
    xi_ent, xi_sup = {'full': (xi_ent_full, xi_sup_full), 'assignment': (ones_j, ones_jm), 'certainty': (xi_ent_full, ones_jm), 'support': (ones_j, xi_sup_full)}[variant.reliability]
    eta = q * xi_ent.unsqueeze(1) * xi_sup
    supported_mass, zero_evidence, barycenter, kappa = _evidence_statistics(q=q, eta=eta, target_v=full.target_descriptor, source_center=full.source_center, epsilon=epsilon, shrink=variant.shrink)
    shift = barycenter - full.source_center
    shared = None
    if variant.displacement == 'shared':
        weight = full.resolution_mass * kappa
        total = weight.sum()
        shared = (weight.unsqueeze(-1) * shift).sum(dim=0) / total if bool(total > 0) else torch.zeros_like(shift[0])
        displacement = kappa.unsqueeze(-1) * shared.unsqueeze(0)
    else:
        displacement = kappa.unsqueeze(-1) * shift
    anchors = full.basis_descriptor + displacement.unsqueeze(0)
    zeta = (xi_ent * (q * xi_sup).sum(dim=-1)).clamp(0.0, 1.0)
    return replace(full, entropy_reliability=xi_ent.detach().clone(), support_proximity=xi_sup.detach().clone(), evidence_weights=eta.detach(), supported_mass=supported_mass.detach(), zero_evidence=zero_evidence.detach(), kappa=kappa.detach(), target_barycenter=barycenter.detach(), target_anchors=anchors.detach(), support_scores=zeta.detach(), shift=shift.detach(), displacement=displacement.detach(), shared_base_shift=None if shared is None else shared.detach(), full_entropy_reliability=xi_ent_full.detach(), full_support_proximity=xi_sup_full.detach(), variant=asdict(variant))
