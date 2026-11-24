from __future__ import annotations
from collections import OrderedDict
from dataclasses import dataclass
import random
from typing import Callable, Optional, Sequence
import torch
from torch import Tensor
from torch.func import functional_call
import torch.nn.functional as F
from .basis import BasisBatch, SourceBasisBank, compute_resolution_definition
from .config import ExperimentConfig
from .descriptors import DescriptorSystem, basis_raw_blocks, build_support_certificate, collect_raw_blocks
from .gw import entropic_gromov_wasserstein_distance
from .interface import SourceInterface
from .models import build_model
from pathlib import Path
from .data import graph_collection_digest, split_digests
from .teachers import build_teacher_bundle, reset_teacher_probe_diagnostics, teacher_probe_diagnostics, teacher_probe_subspace
from .types import DenseGraph, collate_dense_graphs, validate_graph_collection
from .utils import begin_runtime_audit, finite_or_raise, finish_runtime_audit, seed_everything
from .graph_ops import normalized_dirichlet_energy, reset_topk_diagnostics, topk_diagnostics

@dataclass
class SourceStepMetrics:
    step: int
    total: float
    meta: float
    spectral: float
    diversity: float

def _check_selection_calibration_disjoint(selection_graphs: Sequence[DenseGraph], calibration_graphs: Sequence[DenseGraph]) -> None:

    def validated_ids(graphs: Sequence[DenseGraph], split_name: str) -> set[str]:
        identifiers: set[str] = set()
        for index, graph in enumerate(graphs):
            if not isinstance(graph.graph_id, str) or not graph.graph_id.strip():
                raise ValueError(f'Every {split_name} graph must have a non-empty graph_id; graph {index} is invalid')
            identifier = graph.graph_id.strip()
            if identifier in identifiers:
                raise ValueError(f'{split_name} graph_id values must be unique; duplicate: {identifier!r}')
            identifiers.add(identifier)
        return identifiers
    selection_ids = validated_ids(selection_graphs, 'selection')
    calibration_ids = validated_ids(calibration_graphs, 'calibration')
    overlap = selection_ids & calibration_ids
    if overlap:
        raise ValueError(f'Selection and calibration sets must be disjoint; overlapping graph IDs: {sorted(overlap)[:5]}')

class SourceInterfaceBuilder:

    def __init__(self, config: ExperimentConfig, *, progress_callback: Optional[Callable[[SourceStepMetrics], None]]=None) -> None:
        config.validate()
        self._config = config
        self.device = torch.device(config.device)
        self.progress_callback = progress_callback
        self._python_rng = random.Random(config.source.seed)
        self._sample_generator = torch.Generator(device='cpu')
        self._sample_generator.manual_seed(config.source.seed + 404)

    @property
    def config(self) -> ExperimentConfig:
        return self._config

    def _sample_source_meta_batch(self, graphs: Sequence[DenseGraph]):
        if self.config.source.source_meta_sampling == 'uniform':
            count = min(self.config.source.source_meta_batch_size, len(graphs))
            order = torch.randperm(len(graphs), generator=self._sample_generator)[:count]
            return collate_dense_graphs([graphs[int(index)] for index in order], device=self.device, require_labels=True)
        return self._sample_class_stratified_meta_batch(graphs)

    def _sample_class_stratified_meta_batch(self, graphs: Sequence[DenseGraph]):
        count = self.config.source.source_meta_batch_size
        num_classes = self.config.num_classes
        indices_by_class: list[Tensor] = []
        for class_index in range(num_classes):
            class_members = [index for index, graph in enumerate(graphs) if graph.y == class_index]
            if not class_members:
                raise ValueError(f'Source training set has no graph for class {class_index}')
            indices_by_class.append(torch.tensor(class_members, dtype=torch.long))
        base_count, remainder = divmod(count, num_classes)
        class_counts = torch.full((num_classes,), base_count, dtype=torch.long)
        if remainder:
            random_class_order = torch.randperm(num_classes, generator=self._sample_generator)
            class_counts[random_class_order[:remainder]] += 1
        sampled_indices: list[int] = []
        for class_index, members in enumerate(indices_by_class):
            class_count = int(class_counts[class_index].item())
            if class_count == 0:
                continue
            member_positions = torch.randint(members.numel(), (class_count,), generator=self._sample_generator)
            sampled_indices.extend((int(index) for index in members[member_positions]))
        order = torch.randperm(len(sampled_indices), generator=self._sample_generator)
        sampled = [sampled_indices[int(index)] for index in order]
        sampled = [graphs[index] for index in sampled]
        return collate_dense_graphs(sampled, device=self.device, require_labels=True)

    def _sample_proxy(self):
        spec = self._python_rng.choice(self.config.proxy_candidate_pool())
        return build_model(spec).to(self.device)

    def _differentiable_inner_adaptation(self, proxy, basis: BasisBatch) -> OrderedDict[str, Tensor]:
        parameters = OrderedDict(((name, value) for name, value in proxy.named_parameters()))
        for _ in range(self.config.source.inner_steps):
            logits = functional_call(proxy, parameters, (basis.adj_rel, basis.x, basis.mask), strict=True)
            inner_loss = F.cross_entropy(logits, basis.labels)
            gradients = torch.autograd.grad(inner_loss, tuple(parameters.values()), create_graph=True, retain_graph=True)
            parameters = OrderedDict(((name, value - self.config.source.inner_lr * gradient) for (name, value), gradient in zip(parameters.items(), gradients)))
        return parameters

    def _spectral_loss(self, basis: BasisBatch, anchors: Tensor, delta_mu: Tensor, *, discrete: bool=False) -> Tensor:
        adjacency = basis.adj_hard if discrete else basis.adj_rel
        energy = normalized_dirichlet_energy(adjacency, basis.x, basis.mask, eps=self.config.source.epsilon)
        target = anchors[basis.resolutions]
        local_bandwidth = delta_mu[basis.resolutions]
        return ((energy - target).square() / (local_bandwidth.square() + self.config.source.epsilon)).mean()

    def _gw_pairs(self, adjacency: Tensor, *, component: str='objective') -> Tensor:
        c_count = self.config.num_classes
        if adjacency.shape[0] % c_count != 0:
            raise ValueError('Basis batch size must be divisible by num_classes')
        m_count = adjacency.shape[0] // c_count
        n = self.config.source.basis_nodes
        grid = adjacency.reshape(c_count, m_count, n, n)
        terms: list[Tensor] = []
        for c in range(c_count):
            for m in range(m_count):
                for r in range(m + 1, m_count):
                    result = entropic_gromov_wasserstein_distance(grid[c, m], grid[c, r], epsilon=self.config.source.gw_epsilon, outer_iterations=self.config.source.gw_outer_iters, sinkhorn_iterations=self.config.source.gw_sinkhorn_iters, relation=self.config.source.gw_relation, return_components=component != 'objective')
                    terms.append(result if component == 'objective' else result[component])
        return torch.stack(terms)

    def _diversity_loss(self, basis: BasisBatch) -> Tensor:
        m_count = basis.adj_rel.shape[0] // self.config.num_classes
        if m_count == 1:
            return basis.adj_rel.sum() * 0.0
        return -self._gw_pairs(basis.adj_rel).mean()

    def _distill_bases(self, bank: SourceBasisBank, source_graphs: Sequence[DenseGraph], resolution_bandwidths: Tensor) -> None:
        optimizer = torch.optim.Adam(bank.parameters(), lr=self.config.source.basis_lr, betas=(self.config.source.basis_adam_beta1, self.config.source.basis_adam_beta2), eps=self.config.source.basis_adam_epsilon, weight_decay=self.config.source.basis_weight_decay, amsgrad=self.config.source.basis_adam_amsgrad)
        relaxation = self.config.source.adjacency_relaxation
        self.history: list[dict] = []
        for step in range(self.config.source.source_outer_steps):
            optimizer.zero_grad(set_to_none=True)
            basis = bank.batch(relaxation=relaxation, temperature=self.config.source_relaxation_temperature(step), project=False)
            proxy = self._sample_proxy()
            proxy.train()
            adapted_parameters = self._differentiable_inner_adaptation(proxy, basis)
            meta_batch = self._sample_source_meta_batch(source_graphs)
            meta_logits = functional_call(proxy, adapted_parameters, (meta_batch.adj, meta_batch.x, meta_batch.mask), strict=True)
            meta_loss = F.cross_entropy(meta_logits, meta_batch.y)
            spectral_loss = self._spectral_loss(basis, bank.anchors, resolution_bandwidths)
            diversity_loss = self._diversity_loss(basis)
            total = meta_loss + self.config.source.lambda_spec * spectral_loss + self.config.source.lambda_div * diversity_loss
            finite_or_raise('source objective', total)
            total.backward()
            optimizer.step()
            metrics = SourceStepMetrics(step=step + 1, total=float(total.detach().cpu()), meta=float(meta_loss.detach().cpu()), spectral=float(spectral_loss.detach().cpu()), diversity=float(diversity_loss.detach().cpu()))
            self.history.append(dict(metrics.__dict__))
            if self.progress_callback is not None:
                self.progress_callback(metrics)

    @torch.no_grad()
    def _source_diagnostics(self, bank: SourceBasisBank, resolution) -> dict:
        basis = bank.batch(relaxation=self.config.source.adjacency_relaxation, temperature=self.config.source_relaxation_temperature())
        anchors, delta = (bank.anchors, resolution.delta_mu)
        off_diagonal = ~torch.eye(basis.adj_rel.shape[-1], dtype=torch.bool, device=basis.adj_rel.device)
        relaxed_values = basis.adj_rel[:, off_diagonal]
        m_count = int(anchors.numel())
        output = {'effective_resolutions': m_count, 'requested_resolutions': self.config.source.num_resolutions, 'basis_count': int(basis.labels.numel()), 'basis_nodes': self.config.source.basis_nodes, 'edge_budgets': [int(v) for v in bank.edge_budgets.cpu().tolist()], 'realized_edge_density': [float(2.0 * v / (self.config.source.basis_nodes * (self.config.source.basis_nodes - 1))) for v in bank.edge_budgets.cpu().tolist()], 'spectral_error_relaxed': float(self._spectral_loss(basis, anchors, delta)), 'spectral_error_discrete': float(self._spectral_loss(basis, anchors, delta, discrete=True)), 'relaxed_fractional_edge_share': float(((relaxed_values > 0.1) & (relaxed_values < 0.9)).float().mean()), 'relaxed_discrete_frobenius_mean': float((basis.adj_rel - basis.adj_hard).flatten(1).norm(dim=-1).mean()), 'relaxation_temperature_final': self.config.source_relaxation_temperature(), 'gw_relation': self.config.source.gw_relation, 'adjacency_relaxation': self.config.source.adjacency_relaxation, 'source_meta_sampling': self.config.source.source_meta_sampling}
        if m_count > 1:
            output['gw_objective_discrete_mean'] = float(self._gw_pairs(basis.adj_hard).mean())
            output['gw_squared_distortion_discrete_mean'] = float(self._gw_pairs(basis.adj_hard, component='squared_distortion').mean())
            output['gw_objective_relaxed_mean'] = float(self._gw_pairs(basis.adj_rel).mean())
        else:
            output['gw_objective_discrete_mean'] = None
            output['gw_squared_distortion_discrete_mean'] = None
            output['gw_objective_relaxed_mean'] = None
        last = self.history[-1] if self.history else {}
        output['final_step'] = last
        return output

    def build(self, source_train: Sequence[DenseGraph], source_selection: Sequence[DenseGraph], source_calibration: Sequence[DenseGraph]) -> SourceInterface:
        runtime_audit = begin_runtime_audit(self.device)
        seed_everything(self.config.source.seed)
        reset_topk_diagnostics()
        reset_teacher_probe_diagnostics()
        validate_graph_collection(source_train, input_dim=self.config.input_dim, require_labels=True, num_classes=self.config.num_classes)
        validate_graph_collection(source_selection, input_dim=self.config.input_dim, require_labels=True, num_classes=self.config.num_classes)
        validate_graph_collection(source_calibration, input_dim=self.config.input_dim, require_labels=True, num_classes=self.config.num_classes)
        _check_selection_calibration_disjoint(source_selection, source_calibration)
        resolution = compute_resolution_definition(source_train, num_resolutions=self.config.source.num_resolutions, basis_nodes=self.config.source.basis_nodes, epsilon=self.config.source.epsilon, epsilon_energy=self.config.source.epsilon_energy, device=self.device, anchor_mode=self.config.source.anchor_mode)
        bank = SourceBasisBank.initialize_from_source(source_train, num_classes=self.config.num_classes, resolution=resolution, basis_nodes=self.config.source.basis_nodes, input_dim=self.config.input_dim, feature_type=self.config.source.feature_type, seed=self.config.source.seed, device=self.device, categorical_uniform_mass=self.config.source.categorical_init_uniform_mass)
        self._distill_bases(bank, source_train, resolution.delta_mu)
        basis = bank.batch(relaxation=self.config.source.adjacency_relaxation, temperature=self.config.source_relaxation_temperature()).discrete()
        effective_resolutions = int(resolution.anchors.numel())
        teachers = build_teacher_bundle(train_graphs=source_train, selection_graphs=source_selection, calibration_graphs=source_calibration, basis=basis, num_classes=self.config.num_classes, num_resolutions=effective_resolutions, input_dim=self.config.input_dim, config=self.config.source, device=self.device)
        descriptor_teacher, _ = teachers.build_models(self.device)
        descriptor = DescriptorSystem(descriptor_teacher, teachers.teacher_probe.to(self.device), resolution.anchors.to(self.device), resolution.delta_mu.to(self.device), epsilon=self.config.source.epsilon).to(self.device)
        raw_basis = basis_raw_blocks(descriptor, basis)
        raw_calibration = collect_raw_blocks(descriptor, source_calibration, batch_size=self.config.source.teacher_batch_size, device=self.device)
        support = build_support_certificate(basis_raw=raw_basis, calibration_raw=raw_calibration, num_classes=self.config.num_classes, num_resolutions=effective_resolutions, alpha_mu=self.config.source.alpha_mu, alpha_chi=self.config.source.alpha_chi, quantile=self.config.source.support_quantile, epsilon=self.config.source.epsilon)
        released_resolution = type(resolution)(anchors=resolution.anchors.detach(), delta_mu=resolution.delta_mu.detach(), edge_densities=torch.empty(0, device=resolution.anchors.device, dtype=resolution.anchors.dtype), edge_budgets=resolution.edge_budgets.detach(), source_energies=torch.empty(0, device=resolution.anchors.device, dtype=resolution.anchors.dtype))
        basis_state = bank.released_state()
        source_topk_state = topk_diagnostics()
        source_diagnostics = self._source_diagnostics(bank, resolution)
        probe_rows = teacher_probe_diagnostics()
        source_diagnostics['teacher_probe'] = probe_rows[-1] if probe_rows else None
        source_diagnostics['split_digests'] = split_digests(source_train, source_selection, source_calibration)
        source_diagnostics['anchor_mode'] = self.config.source.anchor_mode
        construction_diagnostics = finish_runtime_audit(runtime_audit)
        return SourceInterface(config=self.config, resolution=released_resolution, basis_state=basis_state, teachers=teachers, support_certificate=support, source_topk_diagnostics=source_topk_state, construction_diagnostics=construction_diagnostics, source_diagnostics=source_diagnostics)
