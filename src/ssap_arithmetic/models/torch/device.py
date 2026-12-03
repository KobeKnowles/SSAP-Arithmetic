"""Devices, precision and saved state.

A PyTorch model takes a `device` setting (`auto`, `cpu`, `cuda`, `cuda:N`); `auto` is the first GPU
when there is one, and the CPU otherwise, so nothing ever assumes a GPU. A model's exported state
is put on the CPU, so a checkpoint made on a GPU restores on a machine without one.

**Precision** is one of:
- `fp32`: plain fp32, with TF32 off, so results are exact enough to compare;
- `tf32`: fp32, with matrix products and convolutions in TF32 (GPUs of capability 8.0 and up);
- `bf16`: autocast to bf16 (GPUs that support it: an RTX 4090, an A100);
- `fp16`: autocast to fp16, with loss scaling (GPUs with tensor cores: capability 7.0 and up);
- `auto`: bf16 where supported, else fp16 on tensor cores, else fp32; fp32 on the CPU.

Parameters and optimiser state stay fp32 in every precision.
"""

import contextlib
from collections.abc import Iterator, Mapping
from typing import Any

import torch

__all__ = ["choose_precision", "computing", "cpu_state", "resolve_device", "resolve_precision"]

PRECISIONS = ("fp32", "tf32", "bf16", "fp16")
_AUTOCAST = {"bf16": torch.bfloat16, "fp16": torch.float16}


def resolve_device(name: str) -> torch.device:
    """The device `name` stands for.

    Raises:
        ValueError: `name` is a GPU this machine doesn't have, or isn't a device.
    """
    if name == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    try:
        device = torch.device(name)
    except RuntimeError:
        raise ValueError(f"{name!r} isn't a device: give auto, cpu, cuda or cuda:N") from None
    if device.type == "cuda":
        index = 0 if device.index is None else device.index
        if index >= torch.cuda.device_count():
            raise ValueError(
                f"{name!r} isn't on this machine: it has {torch.cuda.device_count()} GPU(s)"
            )
        return torch.device("cuda", index)
    return device


def cpu_state(state: Any) -> Any:
    """A copy of `state` with every tensor in it, however deeply nested in dicts, lists and tuples,
    on the CPU; everything else as it was. Tensors are always copied, even from the CPU, so the
    state is a snapshot that later training can't change."""
    if isinstance(state, torch.Tensor):
        return state.detach().to("cpu", copy=True)
    if isinstance(state, Mapping):
        return {key: cpu_state(value) for key, value in state.items()}
    if isinstance(state, list | tuple):
        return type(state)(cpu_state(value) for value in state)
    return state


def choose_precision(*, bf16: bool, capability: tuple[int, int] | None) -> str:
    """What `auto` picks for a device: bf16 where `bf16` is supported, fp16 on a GPU of
    `capability` 7.0 and up (tensor cores), and fp32 otherwise (`capability` is None on the
    CPU)."""
    if capability is None:
        return "fp32"
    if bf16:
        return "bf16"
    return "fp16" if capability >= (7, 0) else "fp32"


def resolve_precision(name: str, device: torch.device) -> str:
    """The precision `name` stands for on `device`.

    Raises:
        ValueError: `name` isn't a precision, or `device` can't run it; the error names both.
    """
    if device.type != "cuda":
        if name in ("auto", "fp32"):
            return "fp32"
        raise ValueError(f"precision {name!r} needs a GPU; the device is {device}, so use fp32")
    capability = torch.cuda.get_device_capability(device)
    bf16 = torch.cuda.is_bf16_supported()
    if name == "auto":
        return choose_precision(bf16=bf16, capability=capability)
    if name not in PRECISIONS:
        raise ValueError(f"precision is one of auto, {', '.join(PRECISIONS)}; got {name!r}")
    if (name == "bf16" and not bf16) or (name == "tf32" and capability < (8, 0)):
        raise ValueError(
            f"precision {name!r} isn't supported by {device} (capability {capability})"
        )
    return name


@contextlib.contextmanager
def computing(precision: str, device: torch.device) -> Iterator[None]:
    """Compute in `precision` on `device` within the block: autocast for bf16 and fp16, and TF32
    allowed only for tf32 (it is set back afterwards)."""
    if device.type != "cuda":
        yield
        return
    matmul, cudnn = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    allowed = precision == "tf32"
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = allowed
    try:
        if precision in _AUTOCAST:
            with torch.autocast("cuda", dtype=_AUTOCAST[precision]):
                yield
        else:
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = matmul, cudnn
