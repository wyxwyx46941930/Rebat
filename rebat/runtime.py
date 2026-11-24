from __future__ import annotations
from dataclasses import asdict, dataclass
import os
import torch


@dataclass(frozen=True)
class RuntimeOptions:
    stack_refinement: bool = True
    stack_readouts: bool = True
    audit_every: int = 1
    check_every: int = 50
    descriptor_batch_size: int | None = None
    prediction_batch_size: int | None = None
    store_embeddings: bool = True
    tf32: bool = False

    def validate(self) -> None:
        if self.audit_every < 0 or self.check_every < 1 or any(v is not None and v < 1 for v in (self.descriptor_batch_size, self.prediction_batch_size)):
            raise ValueError('invalid runtime options')

    def describe(self) -> dict:
        return asdict(self)

    @classmethod
    def sequential(cls) -> 'RuntimeOptions':
        return cls(stack_refinement=False, stack_readouts=False, store_embeddings=False)


def configure_process(*, threads: int | None = None, tf32: bool = False, device: str | None = None) -> None:
    threads = threads or int(os.environ.get('REBAT_THREADS', '1'))
    torch.set_num_threads(max(1, threads))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.backends.cuda.matmul.allow_tf32 = bool(tf32)
    torch.backends.cudnn.allow_tf32 = bool(tf32)
    torch.backends.cudnn.benchmark = False
    if device is not None and device.startswith('cuda') and torch.cuda.is_available():
        torch.cuda.set_device(torch.device(device))
