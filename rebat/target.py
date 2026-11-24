from __future__ import annotations
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
import time
from typing import Callable, Mapping, Optional, Sequence
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from .basis import BasisBatch
from .config import ExperimentConfig, ModelSpec, TargetConfig
from .descriptors import DescriptorSystem, SupportCertificate, basis_raw_blocks, collect_raw_blocks, concatenate_descriptor
from .diagnostics import edit_diagnostics, js_probability, kl_probability, semantic_diagnostics, transport_diagnostics
from .graph_ops import discrete_projection, reset_topk_diagnostics, topk_diagnostics
from .interface import SourceInterface
from .models import GraphClassifier, build_model
from .residual import DirectBasisResidual, RefinedBasisBatch, SharedEquivariantResidual
from .transport import TransportPlan, TransportVariant, derive_plan, estimate_transport
from .types import DenseGraph, collate_dense_graphs, validate_graph_collection
from .runtime import RuntimeOptions
from .stacked import predict_logits_many, train_readouts_stacked
from .utils import atomic_torch_save, begin_runtime_audit, chunked, clone_state_dict_cpu, finite_or_raise, finish_runtime_audit, nested_tensor_hash, seed_everything, tensor_state_hash, to_cpu
from .version import ALGORITHM_VERSION, IMPLEMENTATION_VERSION, INTERFACE_SCHEMA_VERSION, RESULT_SCHEMA_VERSION

SEMANTIC_MODES = ('rsc', 'dual_kl', 'single_kl')
REFINER_MODES = ('shared', 'direct')


@dataclass(frozen=True)
class TargetVariant:
    name: str = 'Full'
    transport: TransportVariant = field(default_factory=TransportVariant)
    refiner: str = 'shared'
    semantic: str = 'rsc'
    target_overrides: tuple = ()
    update_topology: bool = True
    update_features: bool = True

    def validate(self) -> None:
        self.transport.validate()
        if self.refiner not in REFINER_MODES:
            raise ValueError(f'refiner must be one of {REFINER_MODES}')
        if self.semantic not in SEMANTIC_MODES:
            raise ValueError(f'semantic must be one of {SEMANTIC_MODES}')
        if not (self.update_topology or self.update_features):
            raise ValueError('A variant must update at least one channel')
        if self.refiner == 'direct' and not (self.update_topology and self.update_features):
            raise ValueError('Channel switches are defined for the shared refiner')
        for item in self.target_overrides:
            if not (isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str)):
                raise ValueError('target_overrides must be ((name, value), ...)')

    def target_config(self, base: TargetConfig) -> TargetConfig:
        config = replace(base, **dict(self.target_overrides)) if self.target_overrides else base
        config.validate()
        return config

    def describe(self) -> dict:
        return {'name': self.name, 'transport': asdict(self.transport), 'refiner': self.refiner, 'semantic': self.semantic, 'target_overrides': {k: v for k, v in self.target_overrides}, 'update_topology': self.update_topology, 'update_features': self.update_features}


def _variant(name: str, **kwargs) -> TargetVariant:
    return TargetVariant(name=name, **kwargs)


VARIANTS: dict[str, TargetVariant] = {
    'Full': _variant('Full'),
    'A1': _variant('A1', transport=TransportVariant(displacement='shared')),
    'A2': _variant('A2', transport=TransportVariant(reliability='assignment')),
    'A3': _variant('A3', refiner='direct'),
    'A4': _variant('A4', target_overrides=(('lambda_sem', 0.0),)),
    'TopologyOnly': _variant('TopologyOnly', target_overrides=(('rho_x', 0.0),)),
    'FeatureOnly': _variant('FeatureOnly', target_overrides=(('rho_a', 0.0),)),
    'R-Assign': _variant('R-Assign', transport=TransportVariant(reliability='assignment')),
    'R-Cert': _variant('R-Cert', transport=TransportVariant(reliability='certainty')),
    'R-Support': _variant('R-Support', transport=TransportVariant(reliability='support')),
    'R-NoShrink': _variant('R-NoShrink', transport=TransportVariant(shrink='none')),
    'SingleKL': _variant('SingleKL', semantic='single_kl'),
    'DualKL': _variant('DualKL', semantic='dual_kl'),
    'TO': _variant('TO', update_features=False),
    'AO': _variant('AO', update_topology=False),
}
PAPER_NAMES = {'woRD': 'A1', 'woRW': 'A2', 'woRF': 'A3', 'woSC': 'A4'}
for _alias, _key in PAPER_NAMES.items():
    VARIANTS[_alias] = replace(VARIANTS[_key], name=_alias)
ABLATION_VARIANTS = ('Full', 'A1', 'A2', 'A3', 'A4')
READOUT_VARIANTS = {'Full-mask': ('Full', 'mask_noncovered')}
PAPER_ABLATION_VARIANTS = ('Full', 'woRD', 'woRW', 'woRF', 'woSC')


def lambda_sem_variant(value: float) -> TargetVariant:
    return _variant(f'lambda_sem={value:g}', target_overrides=(('lambda_sem', float(value)),))


def get_variant(name_or_variant) -> TargetVariant:
    if isinstance(name_or_variant, TargetVariant):
        name_or_variant.validate()
        return name_or_variant
    if isinstance(name_or_variant, str) and name_or_variant.startswith('lambda_sem='):
        return lambda_sem_variant(float(name_or_variant.split('=', 1)[1]))
    if name_or_variant not in VARIANTS:
        raise ValueError(f'Unknown variant {name_or_variant!r}; known: {sorted(VARIANTS)}')
    return VARIANTS[name_or_variant]


def _basis_weights(resolution_mass: Tensor, resolutions: Tensor, num_classes: int, basis_mask: Tensor | None=None) -> Tensor:
    if basis_mask is None:
        return resolution_mass[resolutions] / float(num_classes)
    keep = basis_mask.to(device=resolutions.device, dtype=torch.bool)
    if keep.shape != resolutions.shape:
        raise ValueError('basis_mask must have one entry per basis')
    m_count = resolution_mass.numel()
    kept = torch.zeros(m_count, device=resolutions.device, dtype=resolution_mass.dtype).index_add_(0, resolutions, keep.to(resolution_mass.dtype))
    share = torch.where(kept > 0, resolution_mass / kept.clamp_min(1.0), torch.zeros_like(resolution_mass))
    return torch.where(keep, share[resolutions], torch.zeros_like(share[resolutions]))


def noncovered_basis_mask(source_probabilities: Tensor, labels: Tensor) -> Tensor:
    from .diagnostics import class_margin
    return (class_margin(source_probabilities, labels) > 0).any(dim=0)


def _weighted_transport_loss(refined_descriptor: Tensor, target_anchors: Tensor, weights: Tensor) -> Tensor:
    return (weights * (refined_descriptor - target_anchors).square().sum(dim=-1)).sum()


def _weighted_rsc_loss(*, anchor_d: Tensor, anchor_a: Tensor, refined_d: Tensor, refined_a: Tensor, source_js: Tensor, weights: Tensor, tau_d: float, tau_a: float, epsilon: float, mode: str='rsc') -> Tensor:
    kl_d = tau_d ** 2 * kl_probability(anchor_d.detach(), refined_d, epsilon)
    if mode == 'single_kl':
        per_basis = kl_d
    else:
        kl_a = tau_a ** 2 * kl_probability(anchor_a.detach(), refined_a, epsilon)
        per_basis = 0.5 * (kl_d + kl_a)
        if mode == 'rsc':
            refined_js = js_probability(refined_d, refined_a, epsilon)
            per_basis = per_basis + torch.relu(refined_js - source_js.detach()).square()
        elif mode != 'dual_kl':
            raise ValueError(f'Unknown semantic mode {mode!r}')
    return (weights * per_basis).sum()


def _weighted_fresh_supervised_loss(logits: Tensor, labels: Tensor, weights: Tensor) -> Tensor:
    return (weights * F.cross_entropy(logits, labels, reduction='none')).sum()


def train_readout(*, spec: ModelSpec, initial_state: Mapping[str, Tensor], adjacency: Tensor, x: Tensor, mask: Tensor, labels: Tensor, weights: Tensor, config: TargetConfig, seed: int, steps: int | None=None) -> dict:
    steps = config.fresh_steps if steps is None else steps
    if steps < 1 or not torch.isfinite(weights).all() or bool((weights < 0).any()):
        raise ValueError('Invalid readout budget or weights')
    device = adjacency.device
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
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
        optimizer = torch.optim.Adam(model.parameters(), lr=config.fresh_lr, betas=(config.fresh_adam_beta1, config.fresh_adam_beta2), eps=config.fresh_adam_epsilon, weight_decay=config.fresh_weight_decay, amsgrad=config.fresh_adam_amsgrad)
        model.train()
        adjacency, x = adjacency.detach(), x.detach()
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            loss = _weighted_fresh_supervised_loss(model(adjacency, x, mask), labels, weights)
            finite_or_raise('fresh target GNN objective', loss)
            loss.backward()
            optimizer.step()
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    return {'spec': asdict(spec), 'initial_hash': initial_hash, 'initial_state': {k: v.detach().cpu().clone() for k, v in initial_state.items()}, 'final_state': clone_state_dict_cpu(model), 'final_loss': float(loss.detach()), 'steps': steps, 'seed': seed, 'elapsed_seconds': time.perf_counter() - started, 'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad), 'basis_hash': tensor_state_hash({'adj': adjacency, 'x': x, 'labels': labels, 'weights': weights})}


@torch.no_grad()
def predict_logits(*, spec: ModelSpec, state: Mapping[str, Tensor], graphs: Sequence[DenseGraph], device, batch_size: int) -> Tensor:
    model = build_model(spec).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    chunks = []
    for part in chunked(graphs, batch_size):
        batch = collate_dense_graphs(part, device=device)
        chunks.append(model(batch.adj, batch.x, batch.mask).cpu())
    return torch.cat(chunks, dim=0)


@dataclass
class RefinementMetrics:
    step: int
    total: float
    transport: float
    semantic: float


@dataclass
class TargetContext:
    plan: TransportPlan
    basis: BasisBatch
    descriptor: DescriptorSystem
    teacher_d: GraphClassifier
    teacher_a: GraphClassifier
    raw_basis: dict
    raw_target: dict
    target_ids: list
    descriptor_seconds: float
    evidence_seconds: float
    hashes: dict
    embeddings: dict = field(default_factory=dict)


@dataclass
class RefinementOutput:
    variant: TargetVariant
    plan: TransportPlan
    final: RefinedBasisBatch
    record: dict


@dataclass
class TargetResult:
    predictions: Tensor
    logits: Tensor
    support_scores: Tensor
    refined_basis: dict
    transport_diagnostics: dict
    semantic_diagnostics: dict
    topk_diagnostics: dict
    fresh_model_spec: dict
    fresh_model_state: dict[str, Tensor]
    runtime_diagnostics: dict
    gap_diagnostics: dict = field(default_factory=dict)
    edit_diagnostics: dict = field(default_factory=dict)
    refinement_history: list = field(default_factory=list)
    algorithm_version: str = ALGORITHM_VERSION
    implementation_version: str = IMPLEMENTATION_VERSION
    schema_version: int = RESULT_SCHEMA_VERSION

    def to_state(self) -> dict:
        return to_cpu({key: value for key, value in self.__dict__.items()})

    def save(self, path: str | Path) -> None:
        atomic_torch_save(self.to_state(), path)


def _strip_target_labels(graphs: Sequence[DenseGraph]) -> list[DenseGraph]:
    return [DenseGraph(adj=graph.adj, x=graph.x, y=None, graph_id=graph.graph_id) for graph in graphs]


_STACK_KEYS = ('refinement_steps', 'residual_lr', 'residual_adam_beta1', 'residual_adam_beta2', 'residual_adam_epsilon', 'residual_adam_amsgrad', 'residual_weight_decay', 'residual_hidden_dim', 'residual_num_layers', 'resolution_embedding_dim', 'epsilon')


def _grads_nonfinite(parameters) -> Tensor:
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return torch.zeros((), dtype=torch.bool)
    norms = torch._foreach_norm(grads)
    return ~torch.isfinite(torch.stack(norms)).all()


class TargetAdapter:

    def __init__(self, source_interface: SourceInterface, *, device: torch.device | str | None=None, progress_callback: Optional[Callable] = None, target_config: TargetConfig | None=None, audit_steps: bool=True, runtime: RuntimeOptions | None=None) -> None:
        self.interface = source_interface
        self.interface.validate_metadata()
        base = source_interface.config
        self._config = base if target_config is None else replace(base, target=target_config)
        self._config.validate()
        self.device = torch.device(device or self._config.device)
        self.progress_callback = progress_callback
        self.runtime = runtime or RuntimeOptions()
        self.runtime.validate()
        self.audit_steps = audit_steps and self.runtime.audit_every > 0
        self._models = None

    @property
    def config(self) -> ExperimentConfig:
        return self._config

    def _descriptor_and_teachers(self) -> tuple[DescriptorSystem, GraphClassifier, GraphClassifier]:
        if self._models is None:
            descriptor_teacher, audit_teacher = self.interface.teachers.build_models(self.device)
            descriptor = DescriptorSystem(descriptor_teacher, self.interface.teachers.teacher_probe.to(self.device), self.interface.resolution.anchors.to(self.device), self.interface.resolution.delta_mu.to(self.device), epsilon=self.config.source.epsilon).to(self.device)
            descriptor.eval()
            self._models = (descriptor, descriptor_teacher, audit_teacher)
        return self._models

    def _support_on_device(self, support: SupportCertificate) -> SupportCertificate:
        return type(support)(source_moments={key: type(value)(mean=value.mean.to(self.device), std=value.std.to(self.device)) for key, value in support.source_moments.items()}, prototypes=support.prototypes.to(self.device), radii=support.radii.to(self.device))

    def _sync(self) -> None:
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def _target_blocks(self, descriptor: DescriptorSystem, graphs: Sequence[DenseGraph]) -> tuple[dict, Tensor | None]:
        batch_size = self.runtime.descriptor_batch_size or self.config.target.target_descriptor_batch_size
        blocks: dict[str, list[Tensor]] = {}
        embeddings: list[Tensor] = []
        keep = self.runtime.store_embeddings
        for part in chunked(graphs, batch_size):
            batch = collate_dense_graphs(part, device=self.device)
            raw, embedding = descriptor.raw_blocks_and_embedding(batch.adj, batch.x, batch.mask, need_embedding=keep)
            for key, value in raw.items():
                blocks.setdefault(key, []).append(value.detach())
            if keep:
                embeddings.append(embedding.detach())
        return {key: torch.cat(values, dim=0) for key, values in blocks.items()}, (torch.cat(embeddings, dim=0) if keep else None)

    def prepare(self, target_graphs: Sequence[DenseGraph], *, descriptor: DescriptorSystem | None=None, support_certificate: SupportCertificate | None=None) -> TargetContext:
        if any(graph.y is not None for graph in target_graphs):
            target_graphs = _strip_target_labels(target_graphs)
        validate_graph_collection(target_graphs, input_dim=self.config.input_dim, require_labels=False, num_classes=self.config.num_classes)
        default_descriptor, teacher_d, teacher_a = self._descriptor_and_teachers()
        descriptor = default_descriptor if descriptor is None else descriptor
        support = self._support_on_device(self.interface.support_certificate if support_certificate is None else support_certificate)
        basis = self.interface.basis_batch(self.device, **dict(zip(('relaxation', 'temperature'), self.config.target_relaxation())))
        self._sync()
        started = time.perf_counter()
        raw_basis = basis_raw_blocks(descriptor, basis)
        raw_target, target_embedding = self._target_blocks(descriptor, target_graphs)
        self._sync()
        descriptor_seconds = time.perf_counter() - started
        started = time.perf_counter()
        plan = estimate_transport(basis_raw=raw_basis, target_raw=raw_target, support_certificate=support, num_classes=self.config.num_classes, num_resolutions=int(self.interface.resolution.anchors.numel()), alpha_mu=self.config.source.alpha_mu, alpha_chi=self.config.source.alpha_chi, epsilon=self.config.target.epsilon, epsilon_tau=self.config.target.epsilon_tau)
        self._sync()
        evidence_seconds = time.perf_counter() - started
        embeddings = {}
        if target_embedding is not None:
            with torch.no_grad():
                embeddings = {'basis': descriptor.teacher.encode(basis.adj_hard, basis.x, basis.mask).detach().cpu(), 'target': target_embedding.cpu()}
        hashes = {'plan': nested_tensor_hash(plan), 'source_basis': nested_tensor_hash(self.interface.basis_state), 'support_certificate': nested_tensor_hash(self.interface.support_certificate.to_state()), 'source_geometry': nested_tensor_hash(self.interface.resolution.to_released_state()), 'teachers': [tensor_state_hash(teacher_d.state_dict()), tensor_state_hash(teacher_a.state_dict())]}
        return TargetContext(plan=plan, basis=basis, descriptor=descriptor, teacher_d=teacher_d, teacher_a=teacher_a, raw_basis=raw_basis, raw_target=raw_target, target_ids=[graph.graph_id for graph in target_graphs], descriptor_seconds=descriptor_seconds, evidence_seconds=evidence_seconds, hashes=hashes, embeddings=embeddings)

    def estimate_plan(self, target_graphs: Sequence[DenseGraph], descriptor: DescriptorSystem | None=None):
        context = self.prepare(target_graphs, descriptor=descriptor)
        return (context.plan, context.basis, context.raw_basis, context.raw_target)

    def make_refiner(self, variant: TargetVariant, *, num_resolutions: int, count: int, num_nodes: int, target_config: TargetConfig | None=None) -> nn.Module:
        cfg = target_config or self.config.target
        mode, tau = self.config.target_relaxation()
        if variant.refiner == 'direct':
            return DirectBasisResidual(count=count, num_nodes=num_nodes, input_dim=self.config.input_dim, feature_type=self.config.source.feature_type, rho_a=cfg.rho_a, rho_x=cfg.rho_x, relaxation=mode, relaxation_temperature=tau).to(self.device)
        return SharedEquivariantResidual(input_dim=self.config.input_dim, num_resolutions=num_resolutions, feature_type=self.config.source.feature_type, hidden_dim=cfg.residual_hidden_dim, num_layers=cfg.residual_num_layers, resolution_embedding_dim=cfg.resolution_embedding_dim, rho_a=cfg.rho_a, rho_x=cfg.rho_x, relaxation=mode, relaxation_temperature=tau, update_topology=variant.update_topology, update_features=variant.update_features).to(self.device)

    def initial_refiner_state(self, num_resolutions: int) -> dict[str, Tensor]:
        with torch.random.fork_rng(devices=[] if self.device.type != 'cuda' else [self.device.index or 0]):
            torch.manual_seed(self.config.target.seed)
            model = self.make_refiner(VARIANTS['Full'], num_resolutions=num_resolutions, count=1, num_nodes=2)
            return clone_state_dict_cpu(model)

    def initial_readout_state(self, spec: ModelSpec | None=None) -> dict[str, Tensor]:
        spec = self.config.fresh_model_spec() if spec is None else spec
        with torch.random.fork_rng(devices=[] if self.device.type != 'cuda' else [self.device.index or 0]):
            torch.manual_seed(self.config.target.seed + 101)
            return clone_state_dict_cpu(build_model(spec))

    def _source_feature_parameters_flat(self) -> Tensor:
        feature_parameters = self.interface.basis_state['feature_parameters'].to(self.device)
        if feature_parameters.ndim != 4:
            raise ValueError('Released feature parameters must have shape [C, M, N_b, F]')
        return feature_parameters.reshape(-1, feature_parameters.shape[-2], feature_parameters.shape[-1])

    def source_kwargs(self, basis: BasisBatch) -> dict:
        return dict(source_adj_hard=basis.adj_hard.detach(), source_adjacency_logits=basis.adjacency_logits.detach(), source_feature_parameters=self._source_feature_parameters_flat().detach(), source_x=basis.x.detach(), labels=basis.labels.detach(), resolutions=basis.resolutions.detach(), edge_budgets=basis.edge_budgets.detach(), mask=basis.mask.detach())

    def _teacher_probabilities(self, context: TargetContext, adjacency: Tensor, x: Tensor, mask: Tensor) -> Tensor:
        taus = (self.interface.teachers.descriptor_temperature, self.interface.teachers.audit_temperature)
        return torch.stack((torch.softmax(context.teacher_d(adjacency, x, mask) / taus[0], dim=-1), torch.softmax(context.teacher_a(adjacency, x, mask) / taus[1], dim=-1)))

    def _descriptor(self, context: TargetContext, plan: TransportPlan, adjacency: Tensor, x: Tensor, mask: Tensor) -> Tensor:
        return concatenate_descriptor(context.descriptor.raw_blocks(adjacency, x, mask), plan.transport_moments, alpha_mu=self.config.source.alpha_mu, alpha_chi=self.config.source.alpha_chi, source_support=False, epsilon=self.config.target.epsilon)

    def _refine_setup(self, context: TargetContext, variant, plan: TransportPlan | None=None) -> dict:
        variant = get_variant(variant)
        cfg = variant.target_config(self.config.target)
        c_count, m_count, _ = context.plan.basis_descriptor.shape
        plan = (context.plan if variant.transport.is_full else derive_plan(context.plan, variant.transport, epsilon=cfg.epsilon)) if plan is None else plan
        weights = _basis_weights(plan.resolution_mass, context.basis.resolutions, c_count)
        anchors = plan.target_anchors.reshape(c_count * m_count, -1)
        return {'variant': variant, 'cfg': cfg, 'plan': plan, 'weights': weights, 'anchors': anchors, 'c': c_count, 'm': m_count}

    def _semantic_reference(self, c_count: int, m_count: int, epsilon: float) -> tuple[Tensor, Tensor, Tensor]:
        teachers = self.interface.teachers
        source_p = torch.stack((teachers.descriptor_anchors.to(self.device).reshape(c_count * m_count, c_count), teachers.audit_anchors.to(self.device).reshape(c_count * m_count, c_count))).detach()
        taus = torch.tensor([teachers.descriptor_temperature, teachers.audit_temperature], device=self.device)
        return source_p, taus, js_probability(source_p[0], source_p[1], epsilon).detach()

    def _identity_check(self, refiner: nn.Module, kwargs: dict, basis: BasisBatch) -> dict:
        mode, _ = self.config.target_relaxation()
        with torch.no_grad():
            zero = refiner(**kwargs, project=True)
            identity = {'logits': torch.equal(zero.adjacency_logits, kwargs['source_adjacency_logits']), 'features': torch.equal(zero.x, basis.x), 'discrete': torch.equal(zero.adj_hard, basis.adj_hard), 'relaxed': torch.equal(zero.adj_rel, basis.adj_rel) if mode != 'straight_through' else True}
        if not all(identity.values()):
            raise AssertionError(f'Exact zero-output identity failed: {identity}')
        return identity

    def _audit_now(self, step: int, steps: int) -> bool:
        return self.audit_steps and (step % self.runtime.audit_every == 0 or step + 1 == steps)

    def refine(self, context: TargetContext, variant='Full', refiner_init: Mapping[str, Tensor] | None=None, *, plan: TransportPlan | None=None) -> RefinementOutput:
        setup = self._refine_setup(context, variant, plan)
        variant, cfg, plan, weights, anchors = (setup[k] for k in ('variant', 'cfg', 'plan', 'weights', 'anchors'))
        c_count, m_count = setup['c'], setup['m']
        self._sync()
        started = time.perf_counter()
        basis = context.basis
        kwargs = self.source_kwargs(basis)
        refiner = self.make_refiner(variant, num_resolutions=m_count, count=c_count * m_count, num_nodes=basis.x.shape[1], target_config=cfg)
        if variant.refiner == 'shared':
            init = self.initial_refiner_state(m_count) if refiner_init is None else refiner_init
            refiner.load_state_dict(init, strict=True)
            if tensor_state_hash(refiner.state_dict()) != tensor_state_hash(init):
                raise AssertionError('Refiner init tensor hash mismatch')
        initial_state = clone_state_dict_cpu(refiner)
        identity = self._identity_check(refiner, kwargs, basis)
        optimizer = torch.optim.Adam(refiner.parameters(), lr=cfg.residual_lr, betas=(cfg.residual_adam_beta1, cfg.residual_adam_beta2), eps=cfg.residual_adam_epsilon, weight_decay=cfg.residual_weight_decay, amsgrad=cfg.residual_adam_amsgrad)
        source_p, taus, source_js = self._semantic_reference(c_count, m_count, cfg.epsilon)
        use_semantic = cfg.lambda_sem > 0.0
        steps = cfg.refinement_steps
        history = torch.zeros(steps, 3, device=self.device)
        bad = torch.zeros((), dtype=torch.bool, device=self.device)
        violations = torch.zeros((), dtype=torch.long, device=self.device)
        checks = 0
        topk_before = topk_diagnostics()
        parameters = [p for p in refiner.parameters()]
        for step in range(steps):
            optimizer.zero_grad(set_to_none=True)
            refined = refiner(**kwargs)
            loss_transport = _weighted_transport_loss(self._descriptor(context, plan, refined.adj_rel, refined.x, refined.mask), anchors, weights)
            if use_semantic:
                probabilities = self._teacher_probabilities(context, refined.adj_rel, refined.x, refined.mask)
                loss_semantic = _weighted_rsc_loss(anchor_d=source_p[0], anchor_a=source_p[1], refined_d=probabilities[0], refined_a=probabilities[1], source_js=source_js, weights=weights, tau_d=float(taus[0]), tau_a=float(taus[1]), epsilon=cfg.epsilon, mode=variant.semantic)
            else:
                loss_semantic = torch.zeros((), device=self.device)
            total = loss_transport + cfg.lambda_sem * loss_semantic
            total.backward()
            bad = bad | ~torch.isfinite(total) | _grads_nonfinite(parameters).to(self.device)
            optimizer.step()
            if self._audit_now(step, steps):
                with torch.no_grad():
                    hard = discrete_projection(refined.adjacency_logits, refined.edge_budgets)
                    counts = torch.triu(hard, 1).sum(dim=(-1, -2)).long()
                    checks += int(counts.numel())
                    violations += (counts != refined.edge_budgets).sum()
            history[step] = torch.stack((total.detach(), loss_transport.detach(), loss_semantic.detach()))
            if self.progress_callback is not None:
                self.progress_callback(RefinementMetrics(step=step + 1, total=float(total.detach()), transport=float(loss_transport.detach()), semantic=float(loss_semantic.detach())))
            if (step + 1) % self.runtime.check_every == 0 and bool(bad):
                raise FloatingPointError('Non-finite target refinement objective or residual gradient')
        if bool(bad):
            raise FloatingPointError('Non-finite target refinement objective or residual gradient')
        budget = {'steps': steps, 'basis_checks': checks, 'violations': int(violations)}
        return self._finalize(context, setup, refiner, kwargs, initial_state, identity, history, budget, topk_before, started)

    def _finalize(self, context: TargetContext, setup: dict, refiner: nn.Module, kwargs: dict, initial_state: dict, identity: dict, history: Tensor, budget: dict, topk_before: dict, started: float, *, batching: str='sequential') -> RefinementOutput:
        variant, cfg, plan, weights = (setup[k] for k in ('variant', 'cfg', 'plan', 'weights'))
        c_count, m_count = setup['c'], setup['m']
        basis = context.basis
        mode, tau_relax = self.config.target_relaxation()
        if budget['violations']:
            raise AssertionError('Per-step hard edge budget violation')
        source_p, taus, _ = self._semantic_reference(c_count, m_count, cfg.epsilon)
        refiner.eval()
        with torch.no_grad():
            final = refiner(**kwargs, project=True).detached()
            edges = torch.triu(final.adj_hard, 1).sum(dim=(-1, -2)).long()
            if not torch.equal(edges, final.edge_budgets):
                raise AssertionError('Final hard edge budget violation')
            relaxed_v = self._descriptor(context, plan, final.adj_rel, final.x, final.mask).reshape(c_count, m_count, -1)
            discrete_v = self._descriptor(context, plan, final.adj_hard, final.x, final.mask).reshape(c_count, m_count, -1)
            relaxed_p = self._teacher_probabilities(context, final.adj_rel, final.x, final.mask)
            discrete_p = self._teacher_probabilities(context, final.adj_hard, final.x, final.mask)
            sem_rel = semantic_diagnostics(source_p, relaxed_p, final.labels, weights, taus, cfg.epsilon)
            sem_disc = semantic_diagnostics(source_p, discrete_p, final.labels, weights, taus, cfg.epsilon)
            gap = transport_diagnostics(plan, relaxed_v, discrete_v)
            edits = edit_diagnostics(source_hard=basis.adj_hard, final_hard=final.adj_hard, source_x=basis.x, final_x=final.x, feature_type=self.config.source.feature_type, weights=weights, budgets=final.edge_budgets)
        self._verify_frozen(context)
        topk_after = topk_diagnostics()
        self._sync()
        rows = history.cpu().tolist()
        history_rows = [{'step': i + 1, 'total': r[0], 'transport': r[1], 'semantic': r[2]} for i, r in enumerate(rows)]
        record = {'variant': variant.describe(), 'effective_target_config': asdict(cfg), 'relaxation': {'mode': mode, 'temperature': tau_relax}, 'plan': to_cpu(plan), 'refiner_initial_state': initial_state, 'refiner_initial_hash': tensor_state_hash(initial_state), 'refiner_final_state': clone_state_dict_cpu(refiner), 'refiner_parameter_count': sum(p.numel() for p in refiner.parameters()), 'identity_check': identity,
                  'source_basis': to_cpu(kwargs), 'final_relaxed_basis': to_cpu({'adjacency_logits': final.adjacency_logits, 'adj_rel': final.adj_rel, 'feature_parameters': final.feature_parameters, 'x': final.x, 'mask': final.mask, 'labels': final.labels, 'resolutions': final.resolutions, 'edge_budgets': final.edge_budgets}), 'final_discrete_adjacency': final.adj_hard.cpu(),
                  'relaxed_descriptor': relaxed_v.cpu(), 'discrete_descriptor': discrete_v.cpu(), 'source_teacher_probabilities': source_p.cpu(), 'teacher_temperatures': taus.cpu(), 'relaxed_teacher_probabilities': relaxed_p.cpu(), 'discrete_teacher_probabilities': discrete_p.cpu(),
                  'semantic_relaxed': sem_rel, 'semantic_discrete': sem_disc, 'gap': gap, 'edits': edits, 'offset_distortion': gap['offset_relative'], 'weighted_positive_js_increment': sem_disc['weighted_positive_js_increment'],
                  'history': history_rows, 'step_budget_audit': {**budget, 'violation_rate': 0.0 if budget['basis_checks'] else None, 'audited': self.audit_steps, 'audit_every': self.runtime.audit_every, 'topk': {key: topk_after[key] - topk_before[key] for key in ('graphs_checked', 'cutoff_ties', 'resolved_cutoff_ties')}, 'tie_rule': topk_after['tie_rule'], 'hard_adjacency_used_in_loss': mode == 'straight_through'},
                  'batching': batching, 'target_ids': list(context.target_ids), 'teacher_hashes': context.hashes['teachers'], 'target_logits_produced': False, 'target_metrics_read': False, 'refinement_elapsed_seconds': time.perf_counter() - started}
        return RefinementOutput(variant=variant, plan=plan, final=final, record=record)

    def refine_stacked(self, context: TargetContext, variants: Sequence, refiner_init: Mapping[str, Tensor] | None=None) -> list[RefinementOutput]:
        setups = [self._refine_setup(context, v) for v in variants]
        if any(s['variant'].refiner != 'shared' for s in setups):
            raise ValueError('Only shared-refiner variants can be stacked')
        reference = setups[0]['cfg']
        for s in setups[1:]:
            if any(getattr(s['cfg'], key) != getattr(reference, key) for key in _STACK_KEYS):
                raise ValueError('Stacked variants must share the refiner optimizer settings')
            if s['plan'].transport_moments is not setups[0]['plan'].transport_moments and nested_tensor_hash(s['plan'].transport_moments) != nested_tensor_hash(setups[0]['plan'].transport_moments):
                raise ValueError('Stacked variants must share the transport moments')
        count = len(setups)
        c_count, m_count = setups[0]['c'], setups[0]['m']
        self._sync()
        started = time.perf_counter()
        basis = context.basis
        kwargs = self.source_kwargs(basis)
        base = self.make_refiner(VARIANTS['Full'], num_resolutions=m_count, count=c_count * m_count, num_nodes=basis.x.shape[1], target_config=reference)
        init = self.initial_refiner_state(m_count) if refiner_init is None else refiner_init
        base.load_state_dict(init, strict=True)
        if tensor_state_hash(base.state_dict()) != tensor_state_hash(init):
            raise AssertionError('Refiner init tensor hash mismatch')
        if dict(base.named_buffers()):
            raise AssertionError('Stacked refinement assumes a buffer-free refiner')
        initial_state = clone_state_dict_cpu(base)
        identity = self._identity_check(base, kwargs, basis)
        params = {name: value.detach().unsqueeze(0).repeat(count, *([1] * value.ndim)).clone().requires_grad_(True) for name, value in base.named_parameters()}
        optimizer = torch.optim.Adam(list(params.values()), lr=reference.residual_lr, betas=(reference.residual_adam_beta1, reference.residual_adam_beta2), eps=reference.residual_adam_epsilon, weight_decay=reference.residual_weight_decay, amsgrad=reference.residual_adam_amsgrad)
        head_kwargs = {key: kwargs[key] for key in ('source_adj_hard', 'source_adjacency_logits', 'source_feature_parameters', 'source_x', 'labels', 'resolutions', 'edge_budgets', 'mask')}

        def heads(p):
            return torch.func.functional_call(base, p, (), {**head_kwargs, 'return_raw_heads': True}, strict=True)
        batched_heads = torch.func.vmap(heads)
        shape4 = (count, 1, 1, 1)
        rho_a = torch.tensor([s['cfg'].rho_a * float(s['variant'].update_topology) for s in setups], device=self.device).view(shape4)
        rho_x = torch.tensor([s['cfg'].rho_x * float(s['variant'].update_features) for s in setups], device=self.device).view(shape4)
        weights = torch.stack([s['weights'] for s in setups])
        anchors = torch.stack([s['anchors'] for s in setups])
        lambdas = [float(s['cfg'].lambda_sem) for s in setups]
        modes = [s['variant'].semantic for s in setups]
        source_p, taus, source_js = self._semantic_reference(c_count, m_count, reference.epsilon)
        use_semantic = any(value > 0 for value in lambdas)
        mode, tau_relax = self.config.target_relaxation()
        b_count, n = basis.adj_hard.shape[0], basis.adj_hard.shape[-1]
        budgets = basis.edge_budgets.repeat(count)
        mask = basis.mask.repeat(count, 1)
        source_logits = kwargs['source_adjacency_logits'].unsqueeze(0)
        source_parameters = kwargs['source_feature_parameters'].unsqueeze(0)
        feature_type = self.config.source.feature_type
        steps = reference.refinement_steps
        history = torch.zeros(steps, count, 3, device=self.device)
        bad = torch.zeros((), dtype=torch.bool, device=self.device)
        violations = torch.zeros((), dtype=torch.long, device=self.device)
        checks = 0
        topk_before = topk_diagnostics()
        from .graph_ops import relax_adjacency, symmetrize, zero_diagonal
        for step in range(steps):
            optimizer.zero_grad(set_to_none=True)
            raw_h, raw_f = batched_heads(params)
            delta_h = zero_diagonal(symmetrize(rho_a * torch.tanh(raw_h)))
            delta_f = rho_x * torch.tanh(raw_f)
            logits = (source_logits + delta_h).reshape(count * b_count, n, n)
            feature_parameters = (source_parameters + delta_f).reshape(count * b_count, n, -1)
            hard = discrete_projection(logits, budgets) if mode == 'straight_through' else None
            rel = relax_adjacency(logits, budgets, mode=mode, temperature=tau_relax, hard=hard)
            x = feature_parameters if feature_type == 'continuous' else torch.softmax(feature_parameters, dim=-1)
            v = self._descriptor(context, setups[0]['plan'], rel, x, mask).reshape(count, b_count, -1)
            loss_transport = (weights * (v - anchors).square().sum(dim=-1)).sum(dim=-1)
            if use_semantic:
                probabilities = self._teacher_probabilities(context, rel, x, mask).reshape(2, count, b_count, -1)
                loss_semantic = torch.stack([_weighted_rsc_loss(anchor_d=source_p[0], anchor_a=source_p[1], refined_d=probabilities[0, k], refined_a=probabilities[1, k], source_js=source_js, weights=weights[k], tau_d=float(taus[0]), tau_a=float(taus[1]), epsilon=reference.epsilon, mode=modes[k]) if lambdas[k] > 0 else torch.zeros((), device=self.device) for k in range(count)])
            else:
                loss_semantic = torch.zeros(count, device=self.device)
            lam = torch.tensor(lambdas, device=self.device)
            totals = loss_transport + lam * loss_semantic
            totals.sum().backward()
            bad = bad | ~torch.isfinite(totals).all() | _grads_nonfinite(params.values()).to(self.device)
            optimizer.step()
            if self._audit_now(step, steps):
                with torch.no_grad():
                    projected = discrete_projection(logits.detach(), budgets)
                    counts = torch.triu(projected, 1).sum(dim=(-1, -2)).long()
                    checks += int(counts.numel())
                    violations += (counts != budgets).sum()
            history[step] = torch.stack((totals.detach(), loss_transport.detach(), loss_semantic.detach()), dim=-1)
            if (step + 1) % self.runtime.check_every == 0 and bool(bad):
                raise FloatingPointError('Non-finite stacked refinement objective or gradient')
        if bool(bad):
            raise FloatingPointError('Non-finite stacked refinement objective or gradient')
        outputs = []
        total_checks, total_violations = checks, int(violations)
        for k, setup in enumerate(setups):
            refiner = self.make_refiner(setup['variant'], num_resolutions=m_count, count=c_count * m_count, num_nodes=n, target_config=setup['cfg'])
            refiner.load_state_dict({name: value[k].detach().clone() for name, value in params.items()}, strict=True)
            budget = {'steps': steps, 'basis_checks': total_checks // count, 'violations': total_violations}
            outputs.append(self._finalize(context, setup, refiner, kwargs, initial_state, identity, history[:, k], budget, topk_before, started, batching=f'stacked_vmap[{count}]'))
        return outputs

    def refine_many(self, context: TargetContext, variants: Sequence, refiner_init: Mapping[str, Tensor] | None=None) -> dict[str, RefinementOutput]:
        resolved = [get_variant(v) for v in variants]
        outputs: dict[str, RefinementOutput] = {}
        if self.runtime.stack_refinement:
            groups: dict[tuple, list[TargetVariant]] = {}
            for v in resolved:
                if v.refiner != 'shared':
                    continue
                cfg = v.target_config(self.config.target)
                groups.setdefault(tuple(getattr(cfg, key) for key in _STACK_KEYS), []).append(v)
            for group in groups.values():
                if len(group) == 1:
                    outputs[group[0].name] = self.refine(context, group[0], refiner_init)
                    continue
                for output in self.refine_stacked(context, group, refiner_init):
                    outputs[output.variant.name] = output
        for v in resolved:
            if v.name not in outputs:
                outputs[v.name] = self.refine(context, v, refiner_init)
        return {v.name: outputs[v.name] for v in resolved}

    def _verify_frozen(self, context: TargetContext) -> None:
        if context.hashes['teachers'] != [tensor_state_hash(context.teacher_d.state_dict()), tensor_state_hash(context.teacher_a.state_dict())]:
            raise AssertionError('Frozen teacher parameters/buffers changed')
        if any(p.grad is not None or p.requires_grad for teacher in (context.teacher_d, context.teacher_a) for p in teacher.parameters()):
            raise AssertionError('Teacher parameters received gradients')
        if context.hashes['plan'] != nested_tensor_hash(context.plan):
            raise AssertionError('Full transport plan changed')
        if context.hashes['source_basis'] != nested_tensor_hash(self.interface.basis_state):
            raise AssertionError('Source bases changed')
        if context.hashes['support_certificate'] != nested_tensor_hash(self.interface.support_certificate.to_state()):
            raise AssertionError('Support certificate changed')
        if context.hashes['source_geometry'] != nested_tensor_hash(self.interface.resolution.to_released_state()):
            raise AssertionError('Frozen source resolution geometry changed')

    def readout(self, *, adjacency: Tensor, x: Tensor, labels: Tensor, resolutions: Tensor, resolution_mass: Tensor, initial_state: Mapping[str, Tensor], spec: ModelSpec | None=None, uniform: bool=False, target_config: TargetConfig | None=None, basis_mask: Tensor | None=None) -> dict:
        cfg = target_config or self.config.target
        spec = self.config.fresh_model_spec() if spec is None else spec
        weights = self._readout_weights(resolution_mass, resolutions, uniform=uniform, basis_mask=basis_mask)
        mask = torch.ones(adjacency.shape[:2], dtype=torch.bool, device=adjacency.device)
        result = train_readout(spec=spec, initial_state=initial_state, adjacency=adjacency, x=x, mask=mask, labels=labels, weights=weights, config=cfg, seed=cfg.seed + 101)
        result['weighting'] = self._weighting_name(uniform, basis_mask)
        return result

    def _readout_weights(self, resolution_mass: Tensor, resolutions: Tensor, *, uniform: bool=False, basis_mask: Tensor | None=None) -> Tensor:
        weights = _basis_weights(resolution_mass.to(self.device), resolutions.to(self.device), self.config.num_classes, basis_mask=basis_mask)
        if uniform:
            weights = torch.full_like(weights, 1.0 / weights.numel())
        return weights

    @staticmethod
    def _weighting_name(uniform: bool, basis_mask: Tensor | None) -> str:
        return 'uniform_1/(CM)' if uniform else ('omega_m/|kept_m| (masked)' if basis_mask is not None else 'omega_m/C')

    def b0_readout(self, context: TargetContext, initial_state, *, spec: ModelSpec | None=None, resolution_mass: Tensor | None=None, uniform: bool=False) -> dict:
        basis = context.basis
        mass = context.plan.resolution_mass if resolution_mass is None else resolution_mass
        return self.readout(adjacency=basis.adj_hard, x=basis.x, labels=basis.labels, resolutions=basis.resolutions, resolution_mass=mass, initial_state=initial_state, spec=spec, uniform=uniform)

    def variant_readout(self, output: RefinementOutput, initial_state, *, spec: ModelSpec | None=None, resolution_mass: Tensor | None=None, basis_mask: Tensor | None=None) -> dict:
        final = output.final
        mass = output.plan.resolution_mass if resolution_mass is None else resolution_mass
        return self.readout(adjacency=final.adj_hard.to(self.device), x=final.x.to(self.device), labels=final.labels.to(self.device), resolutions=final.resolutions.to(self.device), resolution_mass=mass, initial_state=initial_state, spec=spec, target_config=output.variant.target_config(self.config.target), basis_mask=basis_mask)

    def readouts_many(self, requests: Sequence[dict], initial_state: Mapping[str, Tensor], *, spec: ModelSpec | None=None) -> list[dict]:
        spec = self.config.fresh_model_spec() if spec is None else spec
        configs = [r.get('target_config') or self.config.target for r in requests]
        fresh_keys = ('fresh_steps', 'fresh_lr', 'fresh_adam_beta1', 'fresh_adam_beta2', 'fresh_adam_epsilon', 'fresh_adam_amsgrad', 'fresh_weight_decay', 'seed')
        stackable = self.runtime.stack_readouts and len(requests) > 1 and len({tuple(getattr(c, k) for k in fresh_keys) for c in configs}) == 1
        if not stackable:
            return [self.readout(adjacency=r['adjacency'], x=r['x'], labels=r['labels'], resolutions=r['resolutions'], resolution_mass=r['resolution_mass'], initial_state=initial_state, spec=spec, uniform=r.get('uniform', False), target_config=r.get('target_config'), basis_mask=r.get('basis_mask')) for r in requests]
        jobs = []
        for r in requests:
            jobs.append({'adjacency': r['adjacency'].to(self.device), 'x': r['x'].to(self.device), 'labels': r['labels'].to(self.device), 'weights': self._readout_weights(r['resolution_mass'], r['resolutions'], uniform=r.get('uniform', False), basis_mask=r.get('basis_mask'))})
        cfg = configs[0]
        results = train_readouts_stacked(spec=spec, initial_state=initial_state, jobs=jobs, config=cfg, seed=cfg.seed + 101)
        for r, result in zip(requests, results):
            result['weighting'] = self._weighting_name(r.get('uniform', False), r.get('basis_mask'))
        return results

    def predict(self, readouts: Sequence[dict], graphs: Sequence[DenseGraph]) -> list[Tensor]:
        models = [(ModelSpec(**r['spec']), r['final_state']) for r in readouts]
        return predict_logits_many(models, _strip_target_labels(graphs), device=self.device, batch_size=self.runtime.prediction_batch_size or self.config.target.target_prediction_batch_size)

    def run_variants(self, target_graphs: Sequence[DenseGraph], variants: Sequence = ABLATION_VARIANTS, *, refiner_initial_state=None, readout_initial_state=None, include_b0: bool=True, readout_variants: Sequence[str]=(), context: TargetContext | None=None) -> dict:
        started = time.perf_counter()
        if self.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(self.device)
        prepared_at = time.perf_counter()
        context = self.prepare(target_graphs) if context is None else context
        preparation_seconds = time.perf_counter() - prepared_at
        c, m, _ = context.plan.basis_descriptor.shape
        refiner_init = self.initial_refiner_state(m) if refiner_initial_state is None else refiner_initial_state
        readout_init = self.initial_readout_state() if readout_initial_state is None else readout_initial_state
        for name in readout_variants:
            if name not in READOUT_VARIANTS:
                raise ValueError(f'Unknown readout variant {name!r}')
            if READOUT_VARIANTS[name][0] not in [get_variant(v).name for v in variants]:
                raise ValueError(f'{name} needs variant {READOUT_VARIANTS[name][0]}')
        refined = self.refine_many(context, variants, refiner_init)
        outputs: dict[str, dict] = {}
        requests, owners = [], []
        if include_b0:
            outputs['B0'] = {'source_basis': to_cpu(self.source_kwargs(context.basis)), 'final_discrete_adjacency': context.basis.adj_hard.cpu(), 'plan': to_cpu(context.plan)}
            basis = context.basis
            requests.append({'adjacency': basis.adj_hard, 'x': basis.x, 'labels': basis.labels, 'resolutions': basis.resolutions, 'resolution_mass': context.plan.resolution_mass})
            owners.append('B0')
        for name, output in refined.items():
            outputs[name] = output.record
            final = output.final
            requests.append({'adjacency': final.adj_hard, 'x': final.x, 'labels': final.labels, 'resolutions': final.resolutions, 'resolution_mass': output.plan.resolution_mass, 'target_config': output.variant.target_config(self.config.target)})
            owners.append(name)
        for name in readout_variants:
            source_name, rule = READOUT_VARIANTS[name]
            output = refined[source_name]
            keep = noncovered_basis_mask(output.record['source_teacher_probabilities'].to(self.device), output.final.labels.to(self.device))
            final = output.final
            mass = output.plan.resolution_mass
            kept_mass = float(mass[torch.unique(final.resolutions[keep])].sum()) if bool(keep.any()) else 0.0
            outputs[name] = {'source_variant': source_name, 'rule': rule, 'basis_mask': keep.cpu(), 'masked_bases': int((~keep).sum()), 'kept_resolution_mass': kept_mass, 'plan_resolution_mass': mass.cpu()}
            requests.append({'adjacency': final.adj_hard, 'x': final.x, 'labels': final.labels, 'resolutions': final.resolutions, 'resolution_mass': mass, 'basis_mask': keep, 'target_config': output.variant.target_config(self.config.target)})
            owners.append(name)
        readouts = self.readouts_many(requests, readout_init)
        for name, readout in zip(owners, readouts):
            outputs[name]['readout'] = readout
        if len({row['readout']['initial_hash'] for row in outputs.values()}) != 1:
            raise AssertionError('Paired readouts did not share initial tensors')
        with torch.no_grad():
            source_teacher_logits = torch.stack([teacher(context.basis.adj_hard, context.basis.x, context.basis.mask) for teacher in (context.teacher_d, context.teacher_a)]).cpu()
        return {'version': IMPLEMENTATION_VERSION, 'target_ids': list(context.target_ids), 'outputs': outputs, 'raw_source_descriptor': to_cpu(context.raw_basis), 'raw_target_descriptor': to_cpu(context.raw_target), 'teacher_embeddings': context.embeddings, 'readout_spec': asdict(self.config.fresh_model_spec()), 'elapsed_seconds': time.perf_counter() - started, 'descriptor_evidence_seconds': preparation_seconds, 'descriptor_seconds': context.descriptor_seconds, 'evidence_seconds': context.evidence_seconds, 'source_teacher_logits': source_teacher_logits, 'peak_gpu_bytes': torch.cuda.max_memory_allocated(self.device) if self.device.type == 'cuda' else 0, 'relaxation': dict(zip(('mode', 'temperature'), self.config.target_relaxation())), 'runtime': self.runtime.describe(), 'probe_mode': self.interface.probe_mode, 'interface_versions': [self.interface.algorithm_version, self.interface.implementation_version, int(self.interface.schema_version)], 'target_logits_produced': False, 'target_labels_opened': False}

    def run(self, target_graphs: Sequence[DenseGraph], variant='Full') -> TargetResult:
        runtime_audit = begin_runtime_audit(self.device)
        seed_everything(self.config.target.seed)
        reset_topk_diagnostics()
        unlabeled = _strip_target_labels(target_graphs)
        context = self.prepare(unlabeled)
        m = int(context.plan.basis_descriptor.shape[1])
        output = self.refine(context, variant, self.initial_refiner_state(m))
        readout = self.variant_readout(output, self.initial_readout_state())
        spec = self.config.fresh_model_spec()
        logits = predict_logits(spec=spec, state=readout['final_state'], graphs=unlabeled, device=self.device, batch_size=self.config.target.target_prediction_batch_size)
        c = int(context.plan.basis_descriptor.shape[0])
        final = output.final
        n, f = final.x.shape[-2], final.x.shape[-1]
        refined_state = {'adjacency_logits': final.adjacency_logits.reshape(c, m, n, n), 'adjacency_relaxed': final.adj_rel.reshape(c, m, n, n), 'adjacency_hard': final.adj_hard.reshape(c, m, n, n), 'feature_parameters': final.feature_parameters.reshape(c, m, n, f), 'features': final.x.reshape(c, m, n, f), 'labels': final.labels.reshape(c, m), 'edge_budgets': self.interface.basis_state['edge_budgets'], 'feature_type': self.config.source.feature_type}
        record = output.record
        semantic = {**{f'discrete/{k}': v for k, v in record['semantic_discrete'].items()}, **{f'relaxed/{k}': v for k, v in record['semantic_relaxed'].items()}}
        return TargetResult(predictions=logits.argmax(dim=-1), logits=logits, support_scores=output.plan.support_scores.cpu(), refined_basis=to_cpu(refined_state), transport_diagnostics=output.plan.diagnostics_state(), semantic_diagnostics=semantic, topk_diagnostics=topk_diagnostics(), fresh_model_spec=asdict(spec), fresh_model_state=readout['final_state'], runtime_diagnostics=finish_runtime_audit(runtime_audit), gap_diagnostics=record['gap'], edit_diagnostics=record['edits'], refinement_history=record['history'])
