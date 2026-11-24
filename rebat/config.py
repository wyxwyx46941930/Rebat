from __future__ import annotations
from dataclasses import asdict, dataclass, field
import math
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Dict, Tuple
import yaml

MODEL_KINDS = ('gcn', 'gin', 'sage')
RELAXATION_MODES = ('budgeted_sigmoid', 'unbudgeted_sigmoid', 'straight_through')
META_SAMPLING_MODES = ('uniform', 'class_stratified')
GW_RELATIONS = ('adjacency', 'structural_profile')
PROBE_MODES = ('cls', 'cls_res')
ANCHOR_MODES = ('quantile', 'uniform')

def _require_positive_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < 1:
        raise ValueError(f'{name} must be a positive integer')

def _require_nonnegative_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < 0:
        raise ValueError(f'{name} must be a non-negative integer')

def _require_fixed_int(name: str, value: object, expected: int) -> None:
    _require_positive_int(name, value)
    if int(value) != expected:
        raise ValueError(f'{name} is a cross-dataset fixed constant and must equal {expected}')

def _finite_real(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f'{name} must be a finite real number')
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f'{name} must be a finite real number')
    return result

def _require_positive_real(name: str, value: object) -> None:
    if _finite_real(name, value) <= 0.0:
        raise ValueError(f'{name} must be positive')

def _require_nonnegative_real(name: str, value: object) -> None:
    if _finite_real(name, value) < 0.0:
        raise ValueError(f'{name} must be non-negative')

def _require_dropout(name: str, value: object) -> None:
    dropout = _finite_real(name, value)
    if not 0.0 <= dropout < 1.0:
        raise ValueError(f'{name} must lie in [0, 1)')

def _require_bool(name: str, value: object) -> None:
    if not isinstance(value, bool):
        raise ValueError(f'{name} must be a boolean')

def _validate_adam_protocol(prefix: str, *, optimizer: object, beta1: object, beta2: object, epsilon: object, amsgrad: object) -> None:
    if optimizer != 'adam':
        raise ValueError(f"{prefix}_optimizer must be 'adam'")
    for suffix, value in (('beta1', beta1), ('beta2', beta2)):
        beta = _finite_real(f'{prefix}_adam_{suffix}', value)
        if not 0.0 <= beta < 1.0:
            raise ValueError(f'{prefix}_adam_{suffix} must lie in [0, 1)')
    _require_positive_real(f'{prefix}_adam_epsilon', epsilon)
    _require_bool(f'{prefix}_adam_amsgrad', amsgrad)

def _require_zero_weight_decay(name: str, value: object) -> None:
    decay = _finite_real(name, value)
    if decay != 0.0:
        raise ValueError(f'{name} must be exactly 0.0: ReBaT boxed objectives do not include parameter-decay terms')

def _require_fixed_real(name: str, value: object, expected: float) -> None:
    actual = _finite_real(name, value)
    if actual != expected:
        raise ValueError(f'{name} is a cross-dataset fixed constant and must equal {expected}')

@dataclass(frozen=True)
class ModelSpec:
    kind: str
    in_dim: int
    hidden_dim: int
    num_layers: int
    num_classes: int
    dropout: float = 0.0

    def validate(self) -> None:
        if self.kind not in MODEL_KINDS:
            raise ValueError(f'Unsupported model kind: {self.kind}')
        _require_positive_int('in_dim', self.in_dim)
        _require_positive_int('hidden_dim', self.hidden_dim)
        _require_positive_int('num_layers', self.num_layers)
        _require_positive_int('num_classes', self.num_classes)
        if self.num_classes < 2:
            raise ValueError('num_classes must be at least 2')
        _require_dropout('dropout', self.dropout)

@dataclass(frozen=True)
class SourceConfig:
    num_resolutions: int = 3
    basis_nodes: int = 10
    source_outer_steps: int = 1000
    inner_steps: int = 3
    lambda_spec: float = 1.0
    lambda_div: float = 0.05
    r_max: int = 8
    feature_type: str = 'continuous'
    source_meta_batch_size: int = 32
    inner_lr: float = 0.1
    basis_lr: float = 0.01
    basis_weight_decay: float = 0.0
    basis_optimizer: str = 'adam'
    basis_adam_beta1: float = 0.9
    basis_adam_beta2: float = 0.999
    basis_adam_epsilon: float = 1e-08
    basis_adam_amsgrad: bool = False
    proxy_hidden_dim: int = 64
    proxy_num_layers: int = 3
    proxy_dropout: float = 0.0
    proxy_pool: Tuple[str, ...] = field(default_factory=lambda: ('gcn', 'gin'))
    proxy_sampling: str = 'uniform'
    proxy_initialization: str = 'pytorch_default'
    teacher_steps: int = 1500
    teacher_batch_size: int = 32
    teacher_lr: float = 0.001
    teacher_weight_decay: float = 0.0
    teacher_optimizer: str = 'adam'
    teacher_adam_beta1: float = 0.9
    teacher_adam_beta2: float = 0.999
    teacher_adam_epsilon: float = 1e-08
    teacher_adam_amsgrad: bool = False
    teacher_eval_every: int = 25
    descriptor_teacher_kind: str = 'gcn'
    audit_teacher_kind: str = 'gin'
    teacher_hidden_dim: int = 96
    teacher_num_layers: int = 4
    teacher_dropout: float = 0.1
    temperature_max_iter: int = 100
    gw_epsilon: float = 0.05
    gw_outer_iters: int = 5
    gw_sinkhorn_iters: int = 30
    epsilon: float = 1e-08
    epsilon_energy: float = 1e-06
    epsilon_w: float = 0.0001
    epsilon_lambda: float = 1e-07
    support_quantile: float = 0.95
    alpha_mu: float = 1.0
    alpha_chi: float = 1.0
    seed: int = 7
    adjacency_relaxation: str = 'budgeted_sigmoid'
    relaxation_temperature: float = 1.0
    relaxation_temperature_final: float | None = 0.1
    categorical_init_uniform_mass: float = 0.0
    source_meta_sampling: str = 'uniform'
    gw_relation: str = 'adjacency'
    probe_mode: str = 'cls_res'
    anchor_mode: str = 'quantile'

    def __post_init__(self) -> None:
        if isinstance(self.proxy_pool, (list, tuple)):
            object.__setattr__(self, 'proxy_pool', tuple(self.proxy_pool))

    def validate(self) -> None:
        _require_positive_int('num_resolutions', self.num_resolutions)
        _require_positive_int('basis_nodes', self.basis_nodes)
        if self.basis_nodes < 2:
            raise ValueError('basis_nodes must be >= 2')
        _require_positive_int('source_outer_steps', self.source_outer_steps)
        _require_positive_int('inner_steps', self.inner_steps)
        _require_nonnegative_real('lambda_spec', self.lambda_spec)
        _require_nonnegative_real('lambda_div', self.lambda_div)
        _require_nonnegative_int('r_max', self.r_max)
        if self.feature_type not in {'continuous', 'categorical'}:
            raise ValueError('feature_type must be continuous or categorical')
        _require_positive_int('source_meta_batch_size', self.source_meta_batch_size)
        _require_positive_real('inner_lr', self.inner_lr)
        _require_positive_real('basis_lr', self.basis_lr)
        _require_zero_weight_decay('basis_weight_decay', self.basis_weight_decay)
        _validate_adam_protocol('basis', optimizer=self.basis_optimizer, beta1=self.basis_adam_beta1, beta2=self.basis_adam_beta2, epsilon=self.basis_adam_epsilon, amsgrad=self.basis_adam_amsgrad)
        _require_positive_int('proxy_hidden_dim', self.proxy_hidden_dim)
        _require_positive_int('proxy_num_layers', self.proxy_num_layers)
        _require_dropout('proxy_dropout', self.proxy_dropout)
        if not isinstance(self.proxy_pool, (list, tuple)) or not self.proxy_pool:
            raise ValueError('proxy_pool cannot be empty')
        if any((not isinstance(kind, str) for kind in self.proxy_pool)):
            raise ValueError('proxy_pool entries must be model-kind strings')
        invalid = set(self.proxy_pool) - set(MODEL_KINDS)
        if invalid:
            raise ValueError(f'Unsupported proxy kinds: {sorted(invalid)}')
        if len(set(self.proxy_pool)) != len(self.proxy_pool):
            raise ValueError('proxy_pool cannot contain duplicate candidates')
        if self.proxy_sampling != 'uniform':
            raise ValueError('ReBaT fixes proxy sampling to uniform')
        if self.proxy_initialization != 'pytorch_default':
            raise ValueError('ReBaT currently supports the declared pytorch_default proxy initialization distribution only')
        _require_positive_int('teacher_steps', self.teacher_steps)
        _require_positive_int('teacher_batch_size', self.teacher_batch_size)
        _require_positive_real('teacher_lr', self.teacher_lr)
        _require_zero_weight_decay('teacher_weight_decay', self.teacher_weight_decay)
        _validate_adam_protocol('teacher', optimizer=self.teacher_optimizer, beta1=self.teacher_adam_beta1, beta2=self.teacher_adam_beta2, epsilon=self.teacher_adam_epsilon, amsgrad=self.teacher_adam_amsgrad)
        _require_positive_int('teacher_eval_every', self.teacher_eval_every)
        if self.descriptor_teacher_kind not in MODEL_KINDS:
            raise ValueError(f'descriptor_teacher_kind must be one of {MODEL_KINDS}')
        if self.audit_teacher_kind not in MODEL_KINDS:
            raise ValueError(f'audit_teacher_kind must be one of {MODEL_KINDS}')
        if self.descriptor_teacher_kind == self.audit_teacher_kind:
            raise ValueError('The two teachers must be structurally different')
        _require_positive_int('teacher_hidden_dim', self.teacher_hidden_dim)
        _require_positive_int('teacher_num_layers', self.teacher_num_layers)
        _require_dropout('teacher_dropout', self.teacher_dropout)
        _require_positive_int('temperature_max_iter', self.temperature_max_iter)
        _require_positive_real('gw_epsilon', self.gw_epsilon)
        _require_fixed_real('gw_epsilon', self.gw_epsilon, 0.05)
        _require_positive_int('gw_outer_iters', self.gw_outer_iters)
        _require_fixed_int('gw_sinkhorn_iters', self.gw_sinkhorn_iters, 30)
        _require_positive_real('epsilon', self.epsilon)
        _require_fixed_real('epsilon', self.epsilon, 1e-08)
        _require_positive_real('epsilon_energy', self.epsilon_energy)
        _require_fixed_real('epsilon_energy', self.epsilon_energy, 1e-06)
        _require_positive_real('epsilon_w', self.epsilon_w)
        _require_positive_real('epsilon_lambda', self.epsilon_lambda)
        _require_fixed_real('epsilon_w', self.epsilon_w, 0.0001)
        _require_fixed_real('epsilon_lambda', self.epsilon_lambda, 1e-07)
        _finite_real('support_quantile', self.support_quantile)
        if self.support_quantile != 0.95:
            raise ValueError('ReBaT fixes the source-support radius quantile at 0.95')
        _require_nonnegative_real('alpha_mu', self.alpha_mu)
        _require_nonnegative_real('alpha_chi', self.alpha_chi)
        _require_fixed_real('alpha_mu', self.alpha_mu, 1.0)
        _require_fixed_real('alpha_chi', self.alpha_chi, 1.0)
        _require_nonnegative_int('seed', self.seed)
        if self.adjacency_relaxation not in RELAXATION_MODES:
            raise ValueError(f'adjacency_relaxation must be one of {RELAXATION_MODES}')
        _require_positive_real('relaxation_temperature', self.relaxation_temperature)
        if self.relaxation_temperature_final is not None:
            _require_positive_real('relaxation_temperature_final', self.relaxation_temperature_final)
        if self.source_meta_sampling not in META_SAMPLING_MODES:
            raise ValueError(f'source_meta_sampling must be one of {META_SAMPLING_MODES}')
        mass = _finite_real('categorical_init_uniform_mass', self.categorical_init_uniform_mass)
        if not 0.0 <= mass <= 1.0:
            raise ValueError('categorical_init_uniform_mass must lie in [0, 1]')
        if self.feature_type != 'categorical' and mass != 0.0:
            raise ValueError('categorical_init_uniform_mass requires categorical features')
        if self.gw_relation not in GW_RELATIONS:
            raise ValueError(f'gw_relation must be one of {GW_RELATIONS}')
        if self.probe_mode not in PROBE_MODES:
            raise ValueError(f'probe_mode must be one of {PROBE_MODES}')
        if self.anchor_mode not in ANCHOR_MODES:
            raise ValueError(f'anchor_mode must be one of {ANCHOR_MODES}')

    def proxy_candidate_specs(self, *, input_dim: int, num_classes: int) -> tuple[ModelSpec, ...]:
        candidates = tuple((ModelSpec(kind=kind, in_dim=input_dim, hidden_dim=self.proxy_hidden_dim, num_layers=self.proxy_num_layers, num_classes=num_classes, dropout=self.proxy_dropout) for kind in self.proxy_pool))
        for candidate in candidates:
            candidate.validate()
        return candidates

@dataclass(frozen=True)
class TargetConfig:
    refinement_steps: int = 500
    lambda_sem: float = 1.0
    rho_a: float = 1.0
    rho_x: float = 0.25
    fresh_steps: int = 1000
    residual_hidden_dim: int = 96
    residual_num_layers: int = 3
    resolution_embedding_dim: int = 16
    residual_lr: float = 0.001
    residual_weight_decay: float = 0.0
    residual_optimizer: str = 'adam'
    residual_adam_beta1: float = 0.9
    residual_adam_beta2: float = 0.999
    residual_adam_epsilon: float = 1e-08
    residual_adam_amsgrad: bool = False
    fresh_kind: str = 'gin'
    fresh_hidden_dim: int = 64
    fresh_num_layers: int = 3
    fresh_dropout: float = 0.0
    fresh_initialization: str = 'pytorch_default'
    fresh_lr: float = 0.001
    fresh_weight_decay: float = 0.0
    fresh_optimizer: str = 'adam'
    fresh_adam_beta1: float = 0.9
    fresh_adam_beta2: float = 0.999
    fresh_adam_epsilon: float = 1e-08
    fresh_adam_amsgrad: bool = False
    target_descriptor_batch_size: int = 64
    target_prediction_batch_size: int = 64
    epsilon: float = 1e-08
    epsilon_tau: float = 1e-08
    seed: int = 11
    adjacency_relaxation: str = 'inherit'
    relaxation_temperature: float | None = None

    def validate(self) -> None:
        _require_positive_int('refinement_steps', self.refinement_steps)
        _require_nonnegative_real('lambda_sem', self.lambda_sem)
        _require_nonnegative_real('rho_a', self.rho_a)
        _require_nonnegative_real('rho_x', self.rho_x)
        _require_positive_int('fresh_steps', self.fresh_steps)
        _require_positive_int('residual_hidden_dim', self.residual_hidden_dim)
        _require_positive_int('residual_num_layers', self.residual_num_layers)
        _require_positive_int('resolution_embedding_dim', self.resolution_embedding_dim)
        _require_positive_real('residual_lr', self.residual_lr)
        _require_zero_weight_decay('residual_weight_decay', self.residual_weight_decay)
        _validate_adam_protocol('residual', optimizer=self.residual_optimizer, beta1=self.residual_adam_beta1, beta2=self.residual_adam_beta2, epsilon=self.residual_adam_epsilon, amsgrad=self.residual_adam_amsgrad)
        if self.fresh_kind not in MODEL_KINDS:
            raise ValueError(f'fresh_kind must be one of {MODEL_KINDS}')
        _require_positive_int('fresh_hidden_dim', self.fresh_hidden_dim)
        _require_positive_int('fresh_num_layers', self.fresh_num_layers)
        _require_dropout('fresh_dropout', self.fresh_dropout)
        if self.fresh_initialization != 'pytorch_default':
            raise ValueError('ReBaT currently supports the declared pytorch_default fresh-model initialization distribution only')
        _require_positive_real('fresh_lr', self.fresh_lr)
        _require_zero_weight_decay('fresh_weight_decay', self.fresh_weight_decay)
        _validate_adam_protocol('fresh', optimizer=self.fresh_optimizer, beta1=self.fresh_adam_beta1, beta2=self.fresh_adam_beta2, epsilon=self.fresh_adam_epsilon, amsgrad=self.fresh_adam_amsgrad)
        _require_positive_int('target_descriptor_batch_size', self.target_descriptor_batch_size)
        _require_positive_int('target_prediction_batch_size', self.target_prediction_batch_size)
        _require_positive_real('epsilon', self.epsilon)
        _require_positive_real('epsilon_tau', self.epsilon_tau)
        _require_fixed_real('epsilon_tau', self.epsilon_tau, 1e-08)
        _require_nonnegative_int('seed', self.seed)
        if self.adjacency_relaxation != 'inherit' and self.adjacency_relaxation not in RELAXATION_MODES:
            raise ValueError(f"target.adjacency_relaxation must be 'inherit' or one of {RELAXATION_MODES}")
        if self.relaxation_temperature is not None:
            _require_positive_real('target.relaxation_temperature', self.relaxation_temperature)

    def fresh_model_spec(self, *, input_dim: int, num_classes: int) -> ModelSpec:
        spec = ModelSpec(kind=self.fresh_kind, in_dim=input_dim, hidden_dim=self.fresh_hidden_dim, num_layers=self.fresh_num_layers, num_classes=num_classes, dropout=self.fresh_dropout)
        spec.validate()
        return spec

@dataclass(frozen=True)
class ExperimentConfig:
    num_classes: int
    input_dim: int
    source: SourceConfig = field(default_factory=SourceConfig)
    target: TargetConfig = field(default_factory=TargetConfig)
    device: str = 'cpu'

    def validate(self) -> None:
        _require_positive_int('num_classes', self.num_classes)
        if self.num_classes < 2:
            raise ValueError('num_classes must be at least 2')
        _require_positive_int('input_dim', self.input_dim)
        if not isinstance(self.device, str) or not self.device.strip():
            raise ValueError('device must be a non-empty string')
        self.source.validate()
        self.target.validate()
        if self.source.source_meta_sampling == 'class_stratified' and self.source.source_meta_batch_size < self.num_classes:
            raise ValueError('source_meta_batch_size must be at least num_classes for class-stratified meta batches')
        fresh_spec = self.fresh_model_spec()
        proxy_candidates = self.proxy_candidate_pool()
        if fresh_spec not in proxy_candidates:
            raise ValueError(f'The complete fresh target ModelSpec (kind, hidden_dim, num_layers, dropout) must be an exact member of the source proxy sampling support; fresh={fresh_spec}, proxy_candidates={proxy_candidates}')
        if self.target.epsilon != self.source.epsilon:
            raise ValueError('source.epsilon and target.epsilon must be the same fixed constant')

    def source_relaxation_temperature(self, step: int | None=None) -> float:
        start = float(self.source.relaxation_temperature)
        final = start if self.source.relaxation_temperature_final is None else float(self.source.relaxation_temperature_final)
        if step is None:
            return final
        steps = self.source.source_outer_steps
        if steps <= 1 or final == start:
            return start
        fraction = min(max(int(step), 0), steps - 1) / (steps - 1)
        return start * (final / start) ** fraction

    def target_relaxation(self) -> tuple[str, float]:
        mode = self.source.adjacency_relaxation if self.target.adjacency_relaxation == 'inherit' else self.target.adjacency_relaxation
        temperature = self.source_relaxation_temperature() if self.target.relaxation_temperature is None else float(self.target.relaxation_temperature)
        return (mode, temperature)

    def with_target(self, **overrides: Any) -> 'ExperimentConfig':
        from dataclasses import replace
        config = replace(self, target=replace(self.target, **overrides))
        config.validate()
        return config

    def with_source(self, **overrides: Any) -> 'ExperimentConfig':
        from dataclasses import replace
        config = replace(self, source=replace(self.source, **overrides))
        config.validate()
        return config

    def proxy_candidate_pool(self) -> tuple[ModelSpec, ...]:
        return self.source.proxy_candidate_specs(input_dim=self.input_dim, num_classes=self.num_classes)

    def fresh_model_spec(self) -> ModelSpec:
        return self.target.fresh_model_spec(input_dim=self.input_dim, num_classes=self.num_classes)

    def to_dict(self) -> Dict[str, Any]:
        state = asdict(self)
        state['source']['proxy_pool'] = list(self.source.proxy_pool)
        return state

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> 'ExperimentConfig':
        cfg = cls(num_classes=raw['num_classes'], input_dim=raw['input_dim'], source=SourceConfig(**raw.get('source', {})), target=TargetConfig(**raw.get('target', {})), device=raw.get('device', 'cpu'))
        cfg.validate()
        return cfg

    @classmethod
    def load_yaml(cls, path: str | Path) -> 'ExperimentConfig':
        with Path(path).open('r', encoding='utf-8') as handle:
            raw = yaml.safe_load(handle)
        if not isinstance(raw, dict):
            raise ValueError('Configuration root must be a mapping')
        return cls.from_dict(raw)

    def save_yaml(self, path: str | Path) -> None:
        with Path(path).open('w', encoding='utf-8') as handle:
            yaml.safe_dump(self.to_dict(), handle, sort_keys=False)
