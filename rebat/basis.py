from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence
import torch
from torch import Tensor, nn
from .graph_ops import adjacency_from_logits, discrete_projection, edge_density, full_mask, normalized_dirichlet_energy, relax_adjacency
from .types import DenseGraph, collate_dense_graphs
from .utils import safe_logit

@dataclass(frozen=True)
class ResolutionDefinition:
    anchors: Tensor
    delta_mu: Tensor
    edge_densities: Tensor
    edge_budgets: Tensor
    source_energies: Tensor

    def to_state(self) -> dict:
        return {'anchors': self.anchors.detach().cpu(), 'delta_mu': self.delta_mu.detach().cpu(), 'edge_densities': self.edge_densities.detach().cpu(), 'edge_budgets': self.edge_budgets.detach().cpu(), 'source_energies': self.source_energies.detach().cpu()}

    def to_released_state(self) -> dict:
        return {'anchors': self.anchors.detach().cpu(), 'delta_mu': self.delta_mu.detach().cpu(), 'edge_budgets': self.edge_budgets.detach().cpu()}

    @classmethod
    def from_state(cls, state: dict, device: torch.device | str='cpu') -> 'ResolutionDefinition':
        anchors = state['anchors'].to(device)
        edge_budgets = state['edge_budgets'].to(device)
        edge_densities = state.get('edge_densities')
        source_energies = state.get('source_energies')
        return cls(anchors=anchors, delta_mu=state['delta_mu'].to(device), edge_densities=edge_densities.to(device) if edge_densities is not None else torch.empty(0, dtype=anchors.dtype, device=device), edge_budgets=edge_budgets, source_energies=source_energies.to(device) if source_energies is not None else torch.empty(0, dtype=anchors.dtype, device=device))

@dataclass
class BasisBatch:
    adjacency_logits: Tensor
    adj_rel: Tensor
    adj_hard: Tensor
    x: Tensor
    mask: Tensor
    labels: Tensor
    resolutions: Tensor
    edge_budgets: Tensor

    @property
    def adj_soft(self) -> Tensor:
        return adjacency_from_logits(self.adjacency_logits)

    def discrete(self) -> 'BasisBatch':
        return BasisBatch(adjacency_logits=self.adjacency_logits, adj_rel=self.adj_hard, adj_hard=self.adj_hard, x=self.x, mask=self.mask, labels=self.labels, resolutions=self.resolutions, edge_budgets=self.edge_budgets)

def _merge_adjacent_quantile_anchors(anchors: Tensor, *, epsilon_energy: float) -> Tensor:
    if anchors.ndim != 1 or anchors.numel() < 1:
        raise ValueError('anchors must be a non-empty rank-1 tensor')
    if epsilon_energy <= 0.0:
        raise ValueError('epsilon_energy must be positive')
    clusters: list[list[Tensor]] = [[anchors[0]]]
    previous = anchors[0]
    for anchor in anchors[1:]:
        if bool((anchor - previous).abs() <= epsilon_energy):
            clusters[-1].append(anchor)
        else:
            clusters.append([anchor])
        previous = anchor
    return torch.stack([torch.stack(cluster).mean() for cluster in clusters])

def _quantile_resolution_geometry(energies: Tensor, *, num_resolutions: int, epsilon_energy: float) -> tuple[Tensor, Tensor]:
    if energies.ndim != 1 or energies.numel() < 1:
        raise ValueError('energies must be a non-empty rank-1 tensor')
    if num_resolutions < 1:
        raise ValueError('num_resolutions must be positive')
    if epsilon_energy <= 0.0:
        raise ValueError('epsilon_energy must be positive')
    levels = (torch.arange(num_resolutions, device=energies.device, dtype=energies.dtype) + 0.5) / float(num_resolutions)
    raw_anchors = torch.quantile(energies, levels)
    anchors = _merge_adjacent_quantile_anchors(raw_anchors, epsilon_energy=epsilon_energy)
    if anchors.numel() == 1:
        median = torch.quantile(energies, 0.5)
        mad = torch.quantile((energies - median).abs(), 0.5)
        bandwidths = mad.clamp_min(epsilon_energy).reshape(1)
    else:
        pairwise = (anchors.unsqueeze(1) - anchors.unsqueeze(0)).abs()
        pairwise.fill_diagonal_(torch.inf)
        bandwidths = pairwise.min(dim=1).values.clamp_min(epsilon_energy)
    return (anchors, bandwidths)

def _uniform_resolution_geometry(energies: Tensor, *, num_resolutions: int, epsilon_energy: float) -> tuple[Tensor, Tensor]:
    if energies.ndim != 1 or energies.numel() < 1:
        raise ValueError('energies must be a non-empty rank-1 tensor')
    if num_resolutions < 1:
        raise ValueError('num_resolutions must be positive')
    e_max = energies.max().clamp_min(epsilon_energy)
    levels = (torch.arange(num_resolutions, device=energies.device, dtype=energies.dtype) + 0.5) / float(num_resolutions)
    anchors = _merge_adjacent_quantile_anchors(levels * e_max, epsilon_energy=epsilon_energy)
    if anchors.numel() == 1:
        median = torch.quantile(energies, 0.5)
        mad = torch.quantile((energies - median).abs(), 0.5)
        bandwidths = mad.clamp_min(epsilon_energy).reshape(1)
    else:
        pairwise = (anchors.unsqueeze(1) - anchors.unsqueeze(0)).abs()
        pairwise.fill_diagonal_(torch.inf)
        bandwidths = pairwise.min(dim=1).values.clamp_min(epsilon_energy)
    return (anchors, bandwidths)


ANCHOR_GEOMETRIES = {'quantile': _quantile_resolution_geometry, 'uniform': _uniform_resolution_geometry}


@torch.no_grad()
def compute_resolution_definition(source_graphs: Sequence[DenseGraph], *, num_resolutions: int, basis_nodes: int, epsilon: float=1e-08, epsilon_energy: float=1e-06, device: torch.device | str='cpu', anchor_mode: str='quantile') -> ResolutionDefinition:
    if not source_graphs:
        raise ValueError('source_graphs cannot be empty')
    if num_resolutions < 1:
        raise ValueError('num_resolutions must be positive')
    if basis_nodes < 2:
        raise ValueError('basis_nodes must be at least 2')
    energies: list[Tensor] = []
    densities: list[Tensor] = []
    for graph in source_graphs:
        batch = collate_dense_graphs([graph], device=device)
        energies.append(normalized_dirichlet_energy(batch.adj, batch.x, batch.mask, eps=epsilon)[0])
        densities.append(edge_density(batch.adj, batch.mask, eps=epsilon)[0])
    energy_tensor = torch.stack(energies)
    density_tensor = torch.stack(densities)
    if anchor_mode not in ANCHOR_GEOMETRIES:
        raise ValueError(f'anchor_mode must be one of {tuple(ANCHOR_GEOMETRIES)}')
    anchors, delta_mu = ANCHOR_GEOMETRIES[anchor_mode](energy_tensor, num_resolutions=num_resolutions, epsilon_energy=epsilon_energy)
    effective_resolutions = int(anchors.numel())
    nearest = (energy_tensor.unsqueeze(-1) - anchors.unsqueeze(0)).abs().argmin(dim=-1)
    bin_densities = torch.empty(effective_resolutions, device=energy_tensor.device)
    non_empty: list[int] = []
    for m in range(effective_resolutions):
        selected = density_tensor[nearest == m]
        if selected.numel() > 0:
            bin_densities[m] = torch.quantile(selected, 0.5)
            non_empty.append(m)
    global_median = torch.quantile(density_tensor, 0.5)
    for m in range(effective_resolutions):
        if m in non_empty:
            continue
        if non_empty:
            closest = min(non_empty, key=lambda index: (float((anchors[index] - anchors[m]).abs().item()), index))
            bin_densities[m] = bin_densities[closest]
        else:
            bin_densities[m] = global_median
    max_edges = basis_nodes * (basis_nodes - 1) // 2
    edge_budgets = torch.round(bin_densities * (basis_nodes * (basis_nodes - 1) / 2.0)).long()
    edge_budgets = edge_budgets.clamp(0, max_edges)
    return ResolutionDefinition(anchors=anchors, delta_mu=delta_mu, edge_densities=bin_densities, edge_budgets=edge_budgets, source_energies=energy_tensor)

def _resize_features(graph: DenseGraph, num_nodes: int, *, generator: torch.Generator) -> Tensor:
    n = graph.num_nodes
    if n >= num_nodes:
        indices = torch.randperm(n, generator=generator)[:num_nodes]
    else:
        extra = torch.randint(n, (num_nodes - n,), generator=generator)
        indices = torch.cat([torch.arange(n), extra], dim=0)
    return graph.x[indices].clone()

class SourceBasisBank(nn.Module):

    def __init__(self, *, num_classes: int, num_resolutions: int, basis_nodes: int, input_dim: int, feature_type: str, anchors: Tensor, edge_budgets: Tensor, adjacency_init: Tensor, feature_init: Tensor) -> None:
        super().__init__()
        if feature_type not in {'continuous', 'categorical'}:
            raise ValueError('feature_type must be continuous or categorical')
        expected_adj = (num_classes, num_resolutions, basis_nodes, basis_nodes)
        expected_x = (num_classes, num_resolutions, basis_nodes, input_dim)
        if adjacency_init.shape != expected_adj or feature_init.shape != expected_x:
            raise ValueError('Basis initialization shapes are inconsistent')
        self.num_classes = num_classes
        self.num_resolutions = num_resolutions
        self.basis_nodes = basis_nodes
        self.input_dim = input_dim
        self.feature_type = feature_type
        self.adjacency_logits = nn.Parameter(adjacency_init)
        self.feature_parameters = nn.Parameter(feature_init)
        self.register_buffer('anchors', anchors.detach().clone())
        self.register_buffer('edge_budgets', edge_budgets.detach().long().clone())

    @classmethod
    def initialize_from_source(cls, source_graphs: Sequence[DenseGraph], *, num_classes: int, resolution: ResolutionDefinition, basis_nodes: int, input_dim: int, feature_type: str, seed: int, device: torch.device | str, categorical_uniform_mass: float=0.0) -> 'SourceBasisBank':
        generator = torch.Generator(device='cpu')
        generator.manual_seed(seed)
        c_count = num_classes
        m_count = int(resolution.anchors.numel())
        adjacency_init = torch.empty(c_count, m_count, basis_nodes, basis_nodes)
        feature_init = torch.empty(c_count, m_count, basis_nodes, input_dim)
        energies = resolution.source_energies.cpu()
        labels = torch.tensor([int(graph.y) for graph in source_graphs], dtype=torch.long)
        max_edges = basis_nodes * (basis_nodes - 1) // 2
        for c in range(c_count):
            class_indices = torch.where(labels == c)[0]
            if class_indices.numel() == 0:
                raise ValueError(f'Source training set has no graph for class {c}')
            for m in range(m_count):
                anchor = resolution.anchors[m].cpu()
                local = torch.argmin((energies[class_indices] - anchor).abs())
                graph = source_graphs[int(class_indices[local])]
                x0 = _resize_features(graph, basis_nodes, generator=generator)
                if feature_type == 'continuous':
                    noise_scale = x0.std(unbiased=False).clamp_min(0.001) * 0.01
                    x_param = x0 + torch.randn(x0.shape, generator=generator, dtype=x0.dtype) * noise_scale
                else:
                    if (x0 < 0).any():
                        raise ValueError('Categorical features must be non-negative')
                    probs = x0 / x0.sum(dim=-1, keepdim=True).clamp_min(1e-08)
                    probs = (1.0 - categorical_uniform_mass) * probs + categorical_uniform_mass / probs.shape[-1]
                    probs = probs.clamp_min(1e-06)
                    probs = probs / probs.sum(dim=-1, keepdim=True)
                    x_param = probs.log()
                feature_init[c, m] = x_param
                q = int(resolution.edge_budgets[m].item())
                p = (q + 0.5) / (max_edges + 1.0)
                base = safe_logit(torch.tensor(p, dtype=torch.float32))
                noise = torch.randn(basis_nodes, basis_nodes, generator=generator) * 0.05
                logits = base + 0.5 * (noise + noise.transpose(0, 1))
                logits.fill_diagonal_(-12.0)
                adjacency_init[c, m] = logits
        return cls(num_classes=num_classes, num_resolutions=m_count, basis_nodes=basis_nodes, input_dim=input_dim, feature_type=feature_type, anchors=resolution.anchors.to(device), edge_budgets=resolution.edge_budgets.to(device), adjacency_init=adjacency_init.to(device), feature_init=feature_init.to(device))

    def features(self) -> Tensor:
        if self.feature_type == 'continuous':
            return self.feature_parameters
        return torch.softmax(self.feature_parameters, dim=-1)

    def batch(self, *, relaxation: str = 'budgeted_sigmoid', temperature: float = 1.0, project: bool = True) -> BasisBatch:
        c, m, n, _ = self.adjacency_logits.shape
        logits = self.adjacency_logits.reshape(c * m, n, n)
        q = self.edge_budgets.unsqueeze(0).expand(c, m).reshape(-1)
        hard = discrete_projection(logits, q) if (project or relaxation == 'straight_through') else None
        rel = relax_adjacency(logits, q, mode=relaxation, temperature=temperature, hard=hard)
        x = self.features().reshape(c * m, n, self.input_dim)
        labels = torch.arange(c, device=logits.device).unsqueeze(1).expand(c, m).reshape(-1)
        resolutions = torch.arange(m, device=logits.device).unsqueeze(0).expand(c, m).reshape(-1)
        mask = full_mask(c * m, n, logits.device)
        return BasisBatch(adjacency_logits=logits, adj_rel=rel, adj_hard=hard, x=x, mask=mask, labels=labels, resolutions=resolutions, edge_budgets=q)

    @torch.no_grad()
    def released_state(self) -> dict:
        batch = self.batch()
        return {'num_classes': self.num_classes, 'num_resolutions': self.num_resolutions, 'basis_nodes': self.basis_nodes, 'input_dim': self.input_dim, 'feature_type': self.feature_type, 'adjacency_logits': self.adjacency_logits.detach().cpu(), 'feature_parameters': self.feature_parameters.detach().cpu(), 'adjacency_hard': batch.adj_hard.reshape(self.num_classes, self.num_resolutions, self.basis_nodes, self.basis_nodes).cpu(), 'features': batch.x.reshape(self.num_classes, self.num_resolutions, self.basis_nodes, self.input_dim).cpu(), 'anchors': self.anchors.detach().cpu(), 'edge_budgets': self.edge_budgets.detach().cpu()}
