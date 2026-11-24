from __future__ import annotations
from dataclasses import dataclass, field
import math
from numbers import Integral, Real
from pathlib import Path
from typing import Any
import torch
from torch import Tensor
from .basis import BasisBatch, ResolutionDefinition
from .config import ExperimentConfig
from .descriptors import SupportCertificate
from .graph_ops import TOPK_TIE_RULE, adjacency_from_logits, full_mask, relax_adjacency, symmetrize, topk_symmetric
from .teachers import TeacherBundle
from .utils import atomic_torch_save
from .version import ALGORITHM_VERSION, IMPLEMENTATION_VERSION, INTERFACE_SCHEMA_VERSION

REQUIRED_RUNTIME_KEYS = frozenset({'elapsed_seconds', 'process_peak_rss_bytes', 'cuda_peak_allocated_bytes', 'cuda_peak_reserved_bytes', 'device', 'gpu_name', 'torch_version'})
OPTIONAL_RUNTIME_KEYS = frozenset()


@dataclass
class SourceInterface:
    config: ExperimentConfig
    resolution: ResolutionDefinition
    basis_state: dict[str, Any]
    teachers: TeacherBundle
    support_certificate: SupportCertificate
    source_topk_diagnostics: dict[str, Any] = field(default_factory=dict)
    construction_diagnostics: dict[str, Any] = field(default_factory=dict)
    source_diagnostics: dict[str, Any] = field(default_factory=dict)
    algorithm_version: str = ALGORITHM_VERSION
    implementation_version: str = IMPLEMENTATION_VERSION
    schema_version: int = INTERFACE_SCHEMA_VERSION
    @property
    def is_current_schema(self) -> bool:
        return (self.algorithm_version, self.implementation_version, self.schema_version) == (ALGORITHM_VERSION, IMPLEMENTATION_VERSION, INTERFACE_SCHEMA_VERSION)

    @property
    def probe_mode(self) -> str:
        return self.teachers.probe_mode

    def validate_metadata(self) -> None:
        if not self.is_current_schema:
            raise ValueError(f'Unsupported interface version: {(self.algorithm_version, self.implementation_version, self.schema_version)}')
        if not isinstance(self.teachers, TeacherBundle):
            raise ValueError('Released interface must contain a TeacherBundle')
        if self.config.source.probe_mode != self.teachers.probe_mode:
            raise ValueError('config.source.probe_mode and teachers.probe_mode disagree')
        if not isinstance(self.config, ExperimentConfig):
            raise ValueError('A released interface must contain ExperimentConfig')
        self.config.validate()
        c = self.config.num_classes
        requested_m = self.config.source.num_resolutions
        state = self.basis_state
        required_basis_keys = {'num_classes', 'num_resolutions', 'basis_nodes', 'input_dim', 'feature_type', 'adjacency_logits', 'feature_parameters', 'adjacency_hard', 'features', 'anchors', 'edge_budgets'}
        missing_basis = required_basis_keys - set(state)
        if missing_basis:
            raise ValueError(f'Released basis state is missing keys: {sorted(missing_basis)}')
        m = int(state['num_resolutions'])
        if int(state['num_classes']) != c or not 1 <= m <= requested_m:
            raise ValueError('Released class/resolution counts are inconsistent')
        if self.resolution.anchors.shape != (m,):
            raise ValueError('Released spectral anchors must have shape [M]')
        if self.resolution.delta_mu.shape != (m,):
            raise ValueError('Released local spectral bandwidths must have shape [M]')
        if self.resolution.edge_budgets.shape != (m,):
            raise ValueError('Released edge budgets must have shape [M]')
        for name, value in {'anchors': self.resolution.anchors, 'delta_mu': self.resolution.delta_mu}.items():
            if not isinstance(value, Tensor) or not bool(torch.isfinite(value).all()):
                raise ValueError(f'Released {name} must be a finite tensor')
        if not bool((self.resolution.delta_mu > 0).all()):
            raise ValueError('Released local spectral bandwidths must be positive')
        resolution_budgets = self.resolution.edge_budgets
        if not isinstance(resolution_budgets, Tensor) or not bool(torch.isfinite(resolution_budgets).all()):
            raise ValueError('Released edge budgets must be finite')
        integer_budgets = resolution_budgets.to(dtype=torch.long)
        if resolution_budgets.is_floating_point() and (not bool((resolution_budgets == integer_budgets).all())):
            raise ValueError('Released edge budgets must be integer-valued')
        max_edges = self.config.source.basis_nodes * (self.config.source.basis_nodes - 1) // 2
        if bool(((integer_budgets < 0) | (integer_budgets > max_edges)).any()):
            raise ValueError('Released edge budgets are outside the valid range')
        basis_budgets = state['edge_budgets']
        if not isinstance(basis_budgets, Tensor) or basis_budgets.shape != (m,):
            raise ValueError('Released basis-state edge budgets must have shape [M]')
        basis_integer_budgets = basis_budgets.to(dtype=torch.long)
        if basis_budgets.is_floating_point() and (not bool((basis_budgets == basis_integer_budgets).all())):
            raise ValueError('Released basis-state edge budgets must be integer-valued')
        if not torch.equal(integer_budgets.cpu(), basis_integer_budgets.cpu()):
            raise ValueError('Resolution and basis-state edge budgets disagree')
        teachers = self.teachers
        if not isinstance(teachers, TeacherBundle):
            raise ValueError('Released interface must contain a TeacherBundle')
        for name, spec in {'descriptor': teachers.descriptor_spec, 'audit': teachers.audit_spec}.items():
            spec.validate()
            if spec.in_dim != self.config.input_dim or spec.num_classes != c:
                raise ValueError(f'Released {name} teacher spec is inconsistent')
        if teachers.descriptor_spec.kind == teachers.audit_spec.kind:
            raise ValueError('Released teachers must be structurally different')
        for name, temperature in {'descriptor': teachers.descriptor_temperature, 'audit': teachers.audit_temperature}.items():
            if isinstance(temperature, bool) or not isinstance(temperature, Real) or (not math.isfinite(float(temperature))) or (float(temperature) <= 0.0):
                raise ValueError(f'Released {name} temperature must be finite and positive')
        expected_anchor_shape = (c, m, c)
        for name, anchors in {'descriptor': teachers.descriptor_anchors, 'audit': teachers.audit_anchors}.items():
            if anchors.shape != expected_anchor_shape or not bool(torch.isfinite(anchors).all()):
                raise ValueError(f'Released {name} semantic anchors must be finite {expected_anchor_shape}')
            if bool((anchors < 0).any()) or not torch.allclose(anchors.sum(dim=-1), torch.ones_like(anchors[..., 0]), atol=1e-05, rtol=1e-05):
                raise ValueError(f'Released {name} semantic anchors must be probability distributions')
        probe = teachers.teacher_probe
        if probe.ndim != 2 or probe.shape[0] != teachers.descriptor_spec.hidden_dim:
            raise ValueError('Released teacher-probe matrix has an invalid shape')
        probe_rank = int(probe.shape[1])
        if probe_rank > min(self.config.source.r_max, max(m - 1, 0)):
            raise ValueError('Released teacher-probe rank exceeds min(M - 1, r_max)')
        if not bool(torch.isfinite(probe).all()):
            raise ValueError('Released teacher-probe matrix must be finite')
        for name, teacher_state in {'descriptor': teachers.descriptor_state, 'audit': teachers.audit_state}.items():
            if not isinstance(teacher_state, dict) or not teacher_state:
                raise ValueError(f'Released {name} teacher state must be non-empty')
            if any((not isinstance(value, Tensor) or not bool(torch.isfinite(value).all()) for value in teacher_state.values())):
                raise ValueError(f'Released {name} teacher state must be finite tensors')
        support = self.support_certificate
        if not isinstance(support, SupportCertificate):
            raise ValueError('Released interface must contain a support certificate')
        expected_moment_dims = {'mu': m, 'chi': 4}
        if probe_rank > 0:
            expected_moment_dims['h'] = probe_rank
        if set(support.source_moments) != set(expected_moment_dims):
            raise ValueError('Released support-certificate block keys are inconsistent')
        for block, width in expected_moment_dims.items():
            moments = support.source_moments[block]
            if moments.mean.shape != (width,) or moments.std.shape != (width,):
                raise ValueError(f'Released support moments for {block} have invalid shape')
            if not bool(torch.isfinite(moments.mean).all()) or not bool(torch.isfinite(moments.std).all()):
                raise ValueError(f'Released support moments for {block} must be finite')
            if bool((moments.std < 0).any()):
                raise ValueError(f'Released support std for {block} must be non-negative')
        descriptor_dim = sum(expected_moment_dims.values())
        if support.prototypes.shape != (m, descriptor_dim):
            raise ValueError('Released support prototypes have an invalid shape')
        if support.radii.shape != (m,):
            raise ValueError('Released support radii must have shape [M]')
        if not bool(torch.isfinite(support.prototypes).all()) or not bool(torch.isfinite(support.radii).all()):
            raise ValueError('Released support certificate must be finite')
        if bool((support.radii < 0).any()):
            raise ValueError('Released support radii must be non-negative')
        diagnostics = self.source_topk_diagnostics
        if set(diagnostics) != {'graphs_checked', 'cutoff_ties', 'resolved_cutoff_ties', 'tie_rule'}:
            raise ValueError('Released source TopK diagnostics are incomplete')
        for key in ('graphs_checked', 'cutoff_ties', 'resolved_cutoff_ties'):
            value = diagnostics[key]
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise ValueError(f'Released TopK diagnostic {key} must be non-negative')
        if diagnostics['cutoff_ties'] > diagnostics['graphs_checked']:
            raise ValueError('Released TopK cutoff-tie count is inconsistent')
        if diagnostics['resolved_cutoff_ties'] != diagnostics['cutoff_ties']:
            raise ValueError('A released interface must not contain unresolved cutoff ties')
        if diagnostics['tie_rule'] != TOPK_TIE_RULE:
            raise ValueError('Released TopK tie rule is not the declared rule')
        runtime = self.construction_diagnostics
        if not REQUIRED_RUNTIME_KEYS <= set(runtime) <= REQUIRED_RUNTIME_KEYS | OPTIONAL_RUNTIME_KEYS:
            raise ValueError('Released source construction diagnostics are incomplete')
        for key in ('elapsed_seconds', 'process_peak_rss_bytes', 'cuda_peak_allocated_bytes', 'cuda_peak_reserved_bytes'):
            value = runtime[key]
            if isinstance(value, bool) or not isinstance(value, Real) or (not math.isfinite(float(value))) or (float(value) < 0.0):
                raise ValueError(f'Released runtime diagnostic {key} is invalid')
        if not isinstance(runtime['device'], str) or not runtime['device']:
            raise ValueError('Released runtime device is invalid')
        if runtime['gpu_name'] is not None and (not isinstance(runtime['gpu_name'], str)):
            raise ValueError('Released runtime GPU name is invalid')
        if not isinstance(runtime['torch_version'], str) or not runtime['torch_version']:
            raise ValueError('Released runtime torch version is invalid')

    def to_state(self) -> dict:
        return {'algorithm_version': self.algorithm_version, 'implementation_version': self.implementation_version, 'schema_version': self.schema_version, 'config': self.config.to_dict(), 'resolution': self.resolution.to_released_state(), 'basis_state': {key: value.detach().cpu() if isinstance(value, Tensor) else value for key, value in self.basis_state.items()}, 'teachers': self.teachers.to_state(), 'support_certificate': self.support_certificate.to_state(), 'source_topk_diagnostics': dict(self.source_topk_diagnostics), 'construction_diagnostics': dict(self.construction_diagnostics), 'source_diagnostics': dict(self.source_diagnostics)}

    @classmethod
    def from_state(cls, state: dict, device: torch.device | str='cpu') -> 'SourceInterface':
        version = state.get('algorithm_version')
        if version != ALGORITHM_VERSION:
            raise ValueError(f'Unsupported interface version: {version}')
        config = ExperimentConfig.from_dict(state['config'])
        basis_state = {key: value.to(device) if isinstance(value, Tensor) else value for key, value in state['basis_state'].items()}
        interface = cls(config=config, resolution=ResolutionDefinition.from_state(state['resolution'], device), basis_state=basis_state, teachers=TeacherBundle.from_state(state['teachers'], device), support_certificate=SupportCertificate.from_state(state['support_certificate'], device), source_topk_diagnostics=dict(state['source_topk_diagnostics']), construction_diagnostics=dict(state['construction_diagnostics']), source_diagnostics=dict(state.get('source_diagnostics', {})), algorithm_version=version, implementation_version=state.get('implementation_version'), schema_version=state.get('schema_version'))
        interface.validate_metadata()
        return interface

    def save(self, path: str | Path) -> None:
        self.validate_metadata()
        atomic_torch_save(self.to_state(), path)

    @classmethod
    def load(cls, path: str | Path, *, device: torch.device | str='cpu') -> 'SourceInterface':
        state = torch.load(path, map_location=device, weights_only=True)
        return cls.from_state(state, device=device)

    def basis_batch(self, device: torch.device | str, *, relaxation: str | None=None, temperature: float | None=None) -> BasisBatch:
        state = self.basis_state
        c = int(state['num_classes'])
        m = int(state['num_resolutions'])
        n = int(state['basis_nodes'])
        f = int(state['input_dim'])
        if c < 1 or m < 1 or n < 2 or (f < 1):
            raise ValueError('Released basis dimensions are invalid')
        if self.config is not None:
            if c != self.config.num_classes:
                raise ValueError('Released basis class count disagrees with interface config')
            if m > self.config.source.num_resolutions:
                raise ValueError('Released effective resolution count cannot exceed the requested count')
            if n != self.config.source.basis_nodes or f != self.config.input_dim:
                raise ValueError('Released basis dimensions disagree with interface config')
        if self.resolution.anchors.shape != (m,):
            raise ValueError('Released spectral anchors must have shape [M]')
        if self.resolution.delta_mu.shape != (m,):
            raise ValueError('Released local spectral bandwidths must have shape [M]')
        if not torch.isfinite(self.resolution.anchors).all() or not torch.isfinite(self.resolution.delta_mu).all():
            raise ValueError('Released spectral geometry must be finite')
        if not bool((self.resolution.delta_mu > 0).all()):
            raise ValueError('Released local spectral bandwidths must be positive')
        if not torch.equal(state['anchors'].to(device), self.resolution.anchors.to(device)):
            raise ValueError('Basis-state and resolution-definition anchors disagree')
        feature_type = state['feature_type']
        if feature_type not in {'continuous', 'categorical'}:
            raise ValueError('Released feature_type must be continuous or categorical')
        logits_grid = state['adjacency_logits'].to(device)
        feature_parameters = state['feature_parameters'].to(device)
        expected_logits_shape = (c, m, n, n)
        expected_x_shape = (c, m, n, f)
        if logits_grid.shape != expected_logits_shape:
            raise ValueError(f'Released adjacency logits must have shape {expected_logits_shape}')
        if feature_parameters.shape != expected_x_shape:
            raise ValueError(f'Released feature parameters must have shape {expected_x_shape}')
        if not torch.isfinite(logits_grid).all() or not torch.isfinite(feature_parameters).all():
            raise ValueError('Released basis parameters must be finite')
        logits = logits_grid.reshape(c * m, n, n)
        q_raw = state['edge_budgets'].to(device)
        q_m = q_raw.long()
        if q_raw.is_floating_point() and (not bool((q_raw == q_m).all())):
            raise ValueError('Released source edge budgets must be integer-valued')
        if q_m.shape != (m,):
            raise ValueError('Released source edge budgets must have shape [M]')
        released_q = self.resolution.edge_budgets.to(device).long()
        if not torch.equal(q_m, released_q):
            raise ValueError('Basis-state and resolution-definition edge budgets disagree')
        q = q_m.unsqueeze(0).expand(c, m).reshape(-1)
        soft = adjacency_from_logits(logits)
        expected_hard_shape = (c, m, n, n)
        if 'adjacency_hard' not in state:
            raise ValueError('Released source interface is missing adjacency_hard')
        hard_grid = state['adjacency_hard'].to(device)
        if hard_grid.shape != expected_hard_shape:
            raise ValueError(f'Released hard adjacency must have shape {expected_hard_shape}')
        hard = hard_grid.reshape(c * m, n, n)
        if not torch.isfinite(hard).all():
            raise ValueError('Released hard adjacency must be finite')
        if not bool(((hard == 0) | (hard == 1)).all()):
            raise ValueError('Released hard adjacency must be binary')
        if not torch.equal(hard, hard.transpose(-1, -2)):
            raise ValueError('Released hard adjacency must be symmetric')
        if not bool((hard.diagonal(dim1=-2, dim2=-1) == 0).all()):
            raise ValueError('Released hard adjacency must be diagonal-free')
        edge_counts = (hard.sum(dim=(-1, -2)) / 2.0).long()
        if not torch.equal(edge_counts, q):
            raise ValueError('Released hard adjacency violates source edge budgets')
        expected_hard = topk_symmetric(soft.detach(), q, tie_break_scores=symmetrize(logits).detach())
        if not torch.equal(hard, expected_hard):
            raise ValueError('Released hard adjacency disagrees with the unique TopK of released adjacency logits')
        mode, tau = self.config.target_relaxation()
        mode = mode if relaxation is None else relaxation
        tau = tau if temperature is None else temperature
        with torch.no_grad():
            rel = relax_adjacency(logits, q, mode=mode, temperature=tau, hard=hard)
        if 'features' not in state:
            raise ValueError('Released source interface is missing basis features')
        x_grid = state['features'].to(device)
        if x_grid.shape != expected_x_shape:
            raise ValueError(f'Released basis features must have shape {expected_x_shape}')
        reconstructed_x = feature_parameters if feature_type == 'continuous' else torch.softmax(feature_parameters, dim=-1)
        if not torch.allclose(x_grid, reconstructed_x, atol=1e-07, rtol=1e-06):
            raise ValueError('Released basis features disagree with released feature parameters')
        x = reconstructed_x.reshape(c * m, n, f)
        labels = torch.arange(c, device=device).unsqueeze(1).expand(c, m).reshape(-1)
        resolutions = torch.arange(m, device=device).unsqueeze(0).expand(c, m).reshape(-1)
        return BasisBatch(adjacency_logits=logits, adj_rel=rel, adj_hard=hard, x=x, mask=full_mask(c * m, n, device), labels=labels, resolutions=resolutions, edge_budgets=q)
