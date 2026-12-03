"""The tensor codec, registered with SSAPling as `torch` by `register_components`.

SSAPling's checkpoints are documents in a run's store, written by the store's codec. Its `json`
codec takes plain values only, so a PyTorch model's state can't be checkpointed without this. A
store made with `RecordStore(run, codec="torch")` can hold one:

    {"__tensor__": "AACAPwAAAEA=", "dtype": "float32", "shape": [2]}     # tensor([1.0, 2.0])

A tensor is written from a contiguous CPU copy as its raw bytes in base64 (little-endian, as on
every machine this runs on), its dtype's name and its shape, and read back as a CPU tensor of that
dtype and shape: exact for every dtype, bfloat16 included, which NumPy has no type for, so the
bytes are moved as uint8. A mapping whose keys aren't all text, such as an optimiser's state,
keyed by parameter number, which `json` refuses, is written as its pairs:

    {"__mapping__": [[0, {"step": ...}], [1, ...]]}

Every other value goes to SSAPling's `json` codec as it is, so a value without tensors or such
mappings encodes exactly as `json` encodes it, and its tags (tuples, bytes) survive.
"""

import base64
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from ssapling.data import JsonCodec

__all__ = ["TorchCodec"]

_TAG = "__tensor__"
_KEYS = {_TAG, "dtype", "shape"}
_PAIRS = "__mapping__"


class TorchCodec:
    """Tensors as their dtype, shape and raw bytes; everything else as SSAPling's `json` codec."""

    def __init__(self) -> None:
        self._json = JsonCodec()

    def encode(self, value: Any) -> Any:
        """`value` as JSON-ready values, its tensors tagged.

        Raises:
            TypeError: A value the `json` codec can't encode, or a mapping that looks like one of
                this codec's tags (its keys exactly `__tensor__`, `dtype` and `shape`, or only
                `__mapping__`), which would be read back as a tensor or as pairs.
        """
        return self._json.encode(_tagged(value, ""))

    def decode(self, value: Any) -> Any:
        """The value `encode` was given, its tensors on the CPU."""
        return _untagged(self._json.decode(value))


def _tagged(value: Any, path: str) -> Any:
    """`value` with each tensor in it replaced by its tag, and each mapping with keys other than
    text by its pairs; the other containers as they were."""
    if isinstance(value, torch.Tensor):
        return _tag(value)
    if isinstance(value, list):
        return [_tagged(item, f"{path}[{i}]") for i, item in enumerate(value)]
    if isinstance(value, tuple):
        return tuple(_tagged(item, f"{path}[{i}]") for i, item in enumerate(value))
    if isinstance(value, Mapping):
        if set(value) in (_KEYS, {_PAIRS}):
            raise TypeError(
                f"{path or 'the value'}: a mapping with exactly the keys {sorted(value)} looks "
                "like the torch codec's own tag, so it can't be encoded"
            )
        if not all(isinstance(key, str) for key in value):
            pairs = [
                [_tagged(key, f"{path}<key>"), _tagged(item, f"{path}[{key!r}]")]
                for key, item in value.items()
            ]
            return {_PAIRS: pairs}
        return {key: _tagged(item, f"{path}.{key}") for key, item in value.items()}
    return value


def _tag(tensor: torch.Tensor) -> dict[str, Any]:
    plain = tensor.detach().to("cpu").contiguous()
    raw = plain.reshape(-1).view(torch.uint8).numpy().tobytes()
    return {
        _TAG: base64.b64encode(raw).decode("ascii"),
        "dtype": str(plain.dtype).removeprefix("torch."),
        "shape": list(plain.shape),
    }


def _untagged(value: Any) -> Any:
    """`value` with each tensor's tag replaced by the tensor."""
    if isinstance(value, list):
        return [_untagged(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_untagged(item) for item in value)
    if isinstance(value, Mapping):
        if set(value) == _KEYS:
            return _tensor(value)
        if set(value) == {_PAIRS}:
            return {_untagged(key): _untagged(item) for key, item in value[_PAIRS]}
        return {key: _untagged(item) for key, item in value.items()}
    return value


def _tensor(tag: Mapping[str, Any]) -> torch.Tensor:
    dtype = getattr(torch, tag["dtype"])
    raw = np.frombuffer(base64.b64decode(tag[_TAG]), dtype=np.uint8).copy()
    if not raw.size:  # no bytes to view: an empty tensor of its shape
        return torch.empty(tag["shape"], dtype=dtype)
    return torch.from_numpy(raw).view(dtype).reshape(tag["shape"])
