from __future__ import annotations
from dataclasses import asdict, dataclass
import math
from typing import Sequence
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from .basis import BasisBatch
from .config import ModelSpec, SourceConfig
from .models import GraphClassifier, build_model
from .types import DenseGraph, collate_dense_graphs
from .utils import chunked, clone_state_dict_cpu, freeze_module, seed_everything

@dataclass
class TeacherBundle:
    descriptor_spec: ModelSpec
    audit_spec: ModelSpec
    descriptor_state: dict[str, Tensor]
    audit_state: dict[str, Tensor]
    descriptor_temperature: float
    audit_temperature: float
    descriptor_anchors: Tensor
    audit_anchors: Tensor
    teacher_probe: Tensor
    probe_mode: str = 'cls_res'

    def to_state(self) -> dict:
        return {'probe_mode': self.probe_mode, 'descriptor_spec': asdict(self.descriptor_spec), 'audit_spec': asdict(self.audit_spec), 'descriptor_state': self.descriptor_state, 'audit_state': self.audit_state, 'descriptor_temperature': self.descriptor_temperature, 'audit_temperature': self.audit_temperature, 'descriptor_anchors': self.descriptor_anchors.detach().cpu(), 'audit_anchors': self.audit_anchors.detach().cpu(), 'teacher_probe': self.teacher_probe.detach().cpu()}

    @classmethod
    def from_state(cls, state: dict, device: torch.device | str='cpu') -> 'TeacherBundle':
        return cls(descriptor_spec=ModelSpec(**state['descriptor_spec']), audit_spec=ModelSpec(**state['audit_spec']), descriptor_state={k: v.to(device) for k, v in state['descriptor_state'].items()}, audit_state={k: v.to(device) for k, v in state['audit_state'].items()}, descriptor_temperature=float(state['descriptor_temperature']), audit_temperature=float(state['audit_temperature']), descriptor_anchors=state['descriptor_anchors'].to(device), audit_anchors=state['audit_anchors'].to(device), teacher_probe=state['teacher_probe'].to(device), probe_mode=str(state.get('probe_mode', 'cls_res')))

    def build_models(self, device: torch.device | str) -> tuple[GraphClassifier, GraphClassifier]:
        descriptor = build_model(self.descriptor_spec).to(device)
        audit = build_model(self.audit_spec).to(device)
        descriptor.load_state_dict(self.descriptor_state, strict=True)
        audit.load_state_dict(self.audit_state, strict=True)
        return (freeze_module(descriptor), freeze_module(audit))

def _sample_real_batch(graphs: Sequence[DenseGraph], batch_size: int, *, generator: torch.Generator, device: torch.device | str):
    indices = torch.randint(len(graphs), (batch_size,), generator=generator)
    sampled = [graphs[int(index)] for index in indices]
    return collate_dense_graphs(sampled, device=device, require_labels=True)

def _selection_accuracy(model: GraphClassifier, graphs: Sequence[DenseGraph], *, batch_size: int, device: torch.device | str) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for part in chunked(graphs, batch_size):
            batch = collate_dense_graphs(part, device=device, require_labels=True)
            pred = model(batch.adj, batch.x, batch.mask).argmax(dim=-1)
            correct += int((pred == batch.y).sum().item())
            total += batch.batch_size
    return correct / max(total, 1)

def _teacher_mixed_loss(real_logits: Tensor, real_labels: Tensor, basis_logits: Tensor, basis_labels: Tensor) -> Tensor:
    return 0.5 * F.cross_entropy(real_logits, real_labels) + 0.5 * F.cross_entropy(basis_logits, basis_labels)

def train_teacher(*, spec: ModelSpec, train_graphs: Sequence[DenseGraph], selection_graphs: Sequence[DenseGraph], basis: BasisBatch, config: SourceConfig, device: torch.device | str, seed: int) -> GraphClassifier:
    seed_everything(seed)
    model = build_model(spec).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.teacher_lr, betas=(config.teacher_adam_beta1, config.teacher_adam_beta2), eps=config.teacher_adam_epsilon, weight_decay=config.teacher_weight_decay, amsgrad=config.teacher_adam_amsgrad)
    generator = torch.Generator(device='cpu')
    generator.manual_seed(seed + 1009)
    basis_adj = basis.adj_hard.detach()
    basis_x = basis.x.detach()
    basis_mask = basis.mask.detach()
    basis_labels = basis.labels.detach()
    best_accuracy = float('-inf')
    best_state = clone_state_dict_cpu(model)
    model.train()
    for step in range(config.teacher_steps):
        real = _sample_real_batch(train_graphs, config.teacher_batch_size, generator=generator, device=device)
        basis_indices_cpu = torch.randint(basis_labels.numel(), (config.teacher_batch_size,), generator=generator)
        basis_indices = basis_indices_cpu.to(device)
        optimizer.zero_grad(set_to_none=True)
        real_logits = model(real.adj, real.x, real.mask)
        basis_logits = model(basis_adj[basis_indices], basis_x[basis_indices], basis_mask[basis_indices])
        loss = _teacher_mixed_loss(real_logits, real.y, basis_logits, basis_labels[basis_indices])
        loss.backward()
        optimizer.step()
        should_evaluate = (step + 1) % config.teacher_eval_every == 0 or step + 1 == config.teacher_steps
        if should_evaluate:
            accuracy = _selection_accuracy(model, selection_graphs, batch_size=config.teacher_batch_size, device=device)
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_state = clone_state_dict_cpu(model)
            model.train()
    model.load_state_dict(best_state, strict=True)
    return model

def _collect_logits_and_labels(model: GraphClassifier, graphs: Sequence[DenseGraph], *, batch_size: int, device: torch.device | str) -> tuple[Tensor, Tensor]:
    logits: list[Tensor] = []
    labels: list[Tensor] = []
    model.eval()
    with torch.no_grad():
        for part in chunked(graphs, batch_size):
            batch = collate_dense_graphs(part, device=device, require_labels=True)
            logits.append(model(batch.adj, batch.x, batch.mask))
            labels.append(batch.y)
    return (torch.cat(logits, dim=0), torch.cat(labels, dim=0))

def calibrate_temperature(model: GraphClassifier, calibration_graphs: Sequence[DenseGraph], *, batch_size: int, max_iter: int, device: torch.device | str) -> float:
    logits, labels = _collect_logits_and_labels(model, calibration_graphs, batch_size=batch_size, device=device)
    raw = nn.Parameter(torch.zeros((), device=device))
    optimizer = torch.optim.LBFGS([raw], lr=0.25, max_iter=max_iter, line_search_fn='strong_wolfe')

    def closure() -> Tensor:
        optimizer.zero_grad(set_to_none=True)
        temperature = F.softplus(raw) + 0.0001
        loss = F.cross_entropy(logits / temperature, labels)
        loss.backward()
        return loss
    optimizer.step(closure)
    return float((F.softplus(raw.detach()) + 0.0001).cpu())

@torch.no_grad()
def semantic_anchors(model: GraphClassifier, basis: BasisBatch, *, temperature: float, num_classes: int, num_resolutions: int) -> Tensor:
    model.eval()
    probabilities = torch.softmax(model(basis.adj_hard, basis.x, basis.mask) / temperature, dim=-1)
    return probabilities.reshape(num_classes, num_resolutions, num_classes)
_PROBE_DIAGNOSTICS: list[dict] = []
_PROBE_SNAPSHOT_CALLBACK = None

def set_teacher_probe_snapshot_callback(callback) -> None:
    global _PROBE_SNAPSHOT_CALLBACK
    _PROBE_SNAPSHOT_CALLBACK = callback
    _PROBE_DIAGNOSTICS.clear()

def reset_teacher_probe_diagnostics() -> None:
    _PROBE_DIAGNOSTICS.clear()

def teacher_probe_diagnostics() -> list[dict]:
    return [dict(row) for row in _PROBE_DIAGNOSTICS]

PROBE_MODES = ('cls', 'cls_res')


def scatter_decomposition(embeddings: Tensor, *, num_classes: int, num_resolutions: int) -> dict[str, Tensor]:
    hidden_dim = embeddings.shape[-1]
    h = embeddings.to(dtype=torch.float64).reshape(num_classes, num_resolutions, hidden_dim)
    h_c = h.mean(dim=1)
    h_m = h.mean(dim=0)
    h_bar = h.mean(dim=(0, 1))
    cls_centered = h_c - h_bar
    res_centered = h_m - h_bar
    interaction = (h - h_c.unsqueeze(1) - h_m.unsqueeze(0) + h_bar).reshape(num_classes * num_resolutions, hidden_dim)
    within = (h - h_m.unsqueeze(0)).reshape(num_classes * num_resolutions, hidden_dim)
    count = float(num_classes * num_resolutions)
    return {'cls': cls_centered.transpose(0, 1) @ cls_centered / float(num_classes), 'res': res_centered.transpose(0, 1) @ res_centered / float(num_resolutions), 'int': interaction.transpose(0, 1) @ interaction / count, 'cls_res': within.transpose(0, 1) @ within / count}


def scatter_traces(scatter: dict[str, Tensor], probe: Tensor | None=None) -> dict[str, float]:
    output = {}
    for key, sigma in scatter.items():
        if probe is None:
            output[key] = float(torch.trace(sigma))
        elif probe.shape[1] == 0:
            output[key] = 0.0
        else:
            t = probe.to(dtype=sigma.dtype, device=sigma.device)
            output[key] = float(torch.trace(t.transpose(0, 1) @ sigma @ t))
    return output


def _ratio(numerator: float, denominator: float) -> float | None:
    return None if denominator <= 1e-300 else numerator / denominator


@torch.no_grad()
def ridge_probe_from_embeddings(embeddings: Tensor, *, num_classes: int, num_resolutions: int, r_max: int, epsilon_w: float, epsilon_lambda: float, probe_mode: str='cls_res', previous_probe: Tensor | None=None) -> Tensor:
    if probe_mode not in PROBE_MODES:
        raise ValueError(f'probe_mode must be one of {PROBE_MODES}')
    if not embeddings.is_floating_point() or embeddings.ndim != 2 or num_classes < 1 or (num_resolutions < 1) or (r_max < 0) or (embeddings.shape[0] != num_classes * num_resolutions) or (embeddings.shape[1] < 1):
        raise ValueError('Invalid teacher probe embedding shape or rank')
    if not math.isfinite(epsilon_w) or epsilon_w <= 0 or (not math.isfinite(epsilon_lambda)) or (epsilon_lambda < 0):
        raise ValueError('Teacher probe requires finite positive fixed ridge and nonnegative eigen threshold')
    if not bool(torch.isfinite(embeddings).all()):
        raise ValueError('Teacher probe embeddings must be finite')
    hidden_dim = embeddings.shape[-1]
    h = embeddings.to(dtype=torch.float64).reshape(num_classes, num_resolutions, hidden_dim)
    h_c = h.mean(dim=1)
    h_m = h.mean(dim=0)
    h_bar = h.mean(dim=(0, 1))
    cls_centered = h_c - h_bar
    res_centered = h_m - h_bar
    if probe_mode == 'cls':
        sigma_denominator = cls_centered.transpose(0, 1) @ cls_centered / float(num_classes)
        solver = 'fixed_ridge_float64_gram_triangular_solve'
    else:
        within_centered = (h - h_m.unsqueeze(0)).reshape(num_classes * num_resolutions, hidden_dim)
        sigma_denominator = within_centered.transpose(0, 1) @ within_centered / float(num_classes * num_resolutions)
        solver = 'fixed_ridge_float64_within_resolution'
    identity = torch.eye(hidden_dim, device=h.device, dtype=h.dtype)
    b_w = 0.5 * (sigma_denominator + sigma_denominator.transpose(0, 1)) + epsilon_w * identity
    if not bool(torch.isfinite(b_w).all()) or not bool((b_w.diag() > sigma_denominator.diag()).all()):
        raise ValueError('Fixed teacher-probe ridge is not representable in float64; no fallback')
    chol = torch.linalg.cholesky(b_w)
    res_factor = res_centered.transpose(0, 1) / math.sqrt(float(num_resolutions))
    whitened_factor = torch.linalg.solve_triangular(chol, res_factor, upper=False)
    c_res = whitened_factor @ whitened_factor.transpose(0, 1)
    c_res = 0.5 * (c_res + c_res.transpose(0, 1))
    eigenvalues, eigenvectors = torch.linalg.eigh(c_res)
    order = torch.argsort(eigenvalues, descending=True)
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    positive_count = int((eigenvalues > epsilon_lambda).sum().item())
    rank = min(r_max, max(num_resolutions - 1, 0), positive_count)
    if rank <= 0:
        probe64 = torch.empty(hidden_dim, 0, device=h.device, dtype=torch.float64)
    else:
        probe64 = torch.linalg.solve_triangular(chol.transpose(0, 1), eigenvectors[:, :rank], upper=True)
    scatter = scatter_decomposition(embeddings, num_classes=num_classes, num_resolutions=num_resolutions)
    full_traces = scatter_traces(scatter)
    projected = scatter_traces(scatter, probe64)
    lemma_residual = float((scatter['cls_res'] - scatter['cls'] - scatter['int']).abs().max())
    row = {'solver': solver, 'probe_mode': probe_mode, 'embedding_dtype': str(embeddings.dtype), 'solver_dtype': str(h.dtype), 'epsilon_w': epsilon_w, 'epsilon_lambda': epsilon_lambda, 'ridge_changed': False, 'adaptive_jitter_used': False, 'pinv_used': False, 'hidden_dim': hidden_dim, 'rank': rank, 'positive_eigenvalue_count': positive_count, 'rank_bound_resolutions': max(num_resolutions - 1, 0), 'rank_bound_r_max': r_max, 'eigenvalues_descending': [float(v) for v in eigenvalues[:max(num_resolutions, 1)].tolist()], 'embedding_abs_max': float(embeddings.abs().max()), 'class_covariance_abs_max': float(sigma_denominator.abs().max()), 'denominator_scatter': 'Sigma_cls' if probe_mode == 'cls' else 'Sigma_cls|res', 'cholesky_diagonal_min': float(chol.diag().min()), 'whitened_eigenvalue_max': float(eigenvalues.max()),
           'trace_full': full_traces, 'trace_projected': projected, 'interaction_share_full': _ratio(full_traces['int'], full_traces['cls_res']),
           'projected_ratio_to_res': {key: _ratio(projected[key], projected['res']) for key in ('cls', 'int', 'cls_res')}, 'lemma1_max_abs_residual': lemma_residual}
    if previous_probe is not None:
        previous_projected = scatter_traces(scatter, previous_probe.to(dtype=torch.float64, device=h.device))
        row['previous_trace_projected'] = previous_projected
        row['previous_projected_ratio_to_res'] = {key: _ratio(previous_projected[key], previous_projected['res']) for key in ('cls', 'int', 'cls_res')}
    _PROBE_DIAGNOSTICS.append(row)
    if rank <= 0:
        return torch.empty(hidden_dim, 0, device=h.device, dtype=embeddings.dtype)
    result = probe64.to(dtype=embeddings.dtype)
    if not bool(torch.isfinite(result).all()):
        raise ValueError('Teacher probe cannot be represented in embedding dtype')
    return result

@torch.no_grad()
def teacher_probe_subspace(descriptor_teacher: GraphClassifier, basis: BasisBatch, *, num_classes: int, num_resolutions: int, r_max: int, epsilon_w: float, epsilon_lambda: float, probe_mode: str='cls_res', previous_probe: Tensor | None=None) -> Tensor:
    descriptor_teacher.eval()
    embeddings = descriptor_teacher.encode(basis.adj_hard, basis.x, basis.mask)
    kwargs = dict(num_classes=num_classes, num_resolutions=num_resolutions, r_max=r_max, epsilon_w=epsilon_w, epsilon_lambda=epsilon_lambda, probe_mode=probe_mode, previous_probe=previous_probe)
    if _PROBE_SNAPSHOT_CALLBACK is not None:
        _PROBE_SNAPSHOT_CALLBACK({'embeddings': embeddings.detach().cpu(), 'kwargs': kwargs})
    return ridge_probe_from_embeddings(embeddings, **kwargs)

def build_teacher_bundle(*, train_graphs: Sequence[DenseGraph], selection_graphs: Sequence[DenseGraph], calibration_graphs: Sequence[DenseGraph], basis: BasisBatch, num_classes: int, num_resolutions: int, input_dim: int, config: SourceConfig, device: torch.device | str) -> TeacherBundle:
    config.validate()
    descriptor_spec = ModelSpec(kind=config.descriptor_teacher_kind, in_dim=input_dim, hidden_dim=config.teacher_hidden_dim, num_layers=config.teacher_num_layers, num_classes=num_classes, dropout=config.teacher_dropout)
    audit_spec = ModelSpec(kind=config.audit_teacher_kind, in_dim=input_dim, hidden_dim=config.teacher_hidden_dim, num_layers=config.teacher_num_layers, num_classes=num_classes, dropout=config.teacher_dropout)
    descriptor = train_teacher(spec=descriptor_spec, train_graphs=train_graphs, selection_graphs=selection_graphs, basis=basis, config=config, device=device, seed=config.seed + 17)
    audit = train_teacher(spec=audit_spec, train_graphs=train_graphs, selection_graphs=selection_graphs, basis=basis, config=config, device=device, seed=config.seed + 29)
    tau_d = calibrate_temperature(descriptor, calibration_graphs, batch_size=config.teacher_batch_size, max_iter=config.temperature_max_iter, device=device)
    tau_a = calibrate_temperature(audit, calibration_graphs, batch_size=config.teacher_batch_size, max_iter=config.temperature_max_iter, device=device)
    anchors_d = semantic_anchors(descriptor, basis, temperature=tau_d, num_classes=num_classes, num_resolutions=num_resolutions)
    anchors_a = semantic_anchors(audit, basis, temperature=tau_a, num_classes=num_classes, num_resolutions=num_resolutions)
    probe = teacher_probe_subspace(descriptor, basis, num_classes=num_classes, num_resolutions=num_resolutions, r_max=config.r_max, epsilon_w=config.epsilon_w, epsilon_lambda=config.epsilon_lambda, probe_mode=config.probe_mode)
    return TeacherBundle(descriptor_spec=descriptor_spec, audit_spec=audit_spec, descriptor_state=clone_state_dict_cpu(descriptor), audit_state=clone_state_dict_cpu(audit), descriptor_temperature=tau_d, audit_temperature=tau_a, descriptor_anchors=anchors_d.detach().cpu(), audit_anchors=anchors_a.detach().cpu(), teacher_probe=probe.detach().cpu(), probe_mode=config.probe_mode)
