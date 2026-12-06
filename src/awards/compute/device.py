from __future__ import annotations

import logging
import os
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence, TypeVar

import numpy as np
import yaml

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])
UNSET = object()


def resolve_device(device: str | Any = "auto") -> Any:
    """Resolve ``'auto' | 'cpu' | 'cuda' | 'cuda:N' | 'mps'`` or a ``torch.device``."""
    import torch

    if isinstance(device, torch.device):
        dev = device
    else:
        spec = str(device).strip().lower()
        if spec == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            if torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        dev = torch.device(spec)

    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"Requested device {device!r}, but CUDA is not available on this host.")
        if dev.index is not None and not (0 <= dev.index < torch.cuda.device_count()):
            raise RuntimeError(
                f"Requested CUDA device index {dev.index}, but host has {torch.cuda.device_count()} GPU(s)."
            )
    elif dev.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError(f"Requested device {device!r}, but Apple MPS is not available on this host.")

    return dev


def float_dtype_for_device(device: Any) -> Any:
    """Return ``torch.float32`` on Apple MPS (no float64 support) and ``torch.float64`` elsewhere."""
    import torch

    dev = resolve_device(device)
    return torch.float32 if dev.type == "mps" else torch.float64


def as_device_tensor(
    data: Any,
    *,
    device: str | Any | None = None,
    dtype: Any | None = None,
) -> Any:
    """Convert NumPy array or PyTorch tensor safely to ``device``/``dtype``.

    Handles negative-stride NumPy arrays, ``np.uint16``, and avoids sending
    ``float64`` buffers to Apple MPS before downcasting to ``float32``.
    """
    import torch

    dev = resolve_device(device) if device is not None else None

    if isinstance(data, torch.Tensor):
        t = data
        target_dt = dtype
        eff_dev = dev if dev is not None else t.device
        if eff_dev.type == "mps":
            if target_dt == torch.float64:
                target_dt = torch.float32
            elif target_dt is None and t.dtype == torch.float64:
                target_dt = torch.float32
        if target_dt is not None and t.dtype != target_dt:
            if eff_dev.type == "mps" and t.dtype == torch.float64:
                t = t.to(dtype=target_dt)
            elif t.device.type == "mps" and eff_dev.type != "mps" and target_dt == torch.float64:
                return t.to(device=dev).to(dtype=target_dt)
        if dev is not None and target_dt is not None:
            return t.to(device=dev, dtype=target_dt)
        if dev is not None:
            return t.to(device=dev)
        if target_dt is not None:
            return t.to(dtype=target_dt)
        return t

    arr = np.asarray(data)
    if any(s < 0 for s in arr.strides) or not arr.flags["C_CONTIGUOUS"]:
        arr = np.ascontiguousarray(arr)

    target_dt = dtype
    if dev is not None and dev.type == "mps":
        if target_dt == torch.float64:
            target_dt = torch.float32
        elif target_dt is None and arr.dtype == np.float64:
            target_dt = torch.float32
    if arr.dtype == np.uint16 and target_dt is not None:
        arr = arr.astype(np.int32, copy=False)

    t = torch.from_numpy(arr)
    if target_dt is not None and t.dtype != target_dt:
        t = t.to(dtype=target_dt)
    if dev is not None:
        t = t.to(device=dev)
    return t


def normalize_invalid_values(invalid_values: int | float | Sequence[int | float] | None) -> tuple[int | float, ...]:
    if invalid_values is None:
        return ()
    if isinstance(invalid_values, (int, float, np.number)):
        return (invalid_values.item() if isinstance(invalid_values, np.number) else invalid_values,)
    return tuple(v for v in invalid_values if v is not None)


def maybe_compile(
    fn: F,
    *,
    compile_mode: str | None = None,
    device: str | Any | None = None,
) -> F:
    """Optionally wrap ``fn`` with ``torch.compile``, falling back cleanly to eager."""
    mode = compile_mode
    if mode is None:
        env_mode = os.environ.get("AWARDS_TORCH_COMPILE", "").strip()
        mode = None if env_mode.lower() in ("", "0", "false", "none", "off") else env_mode
    if not mode or os.environ.get("AWARDS_DISABLE_COMPILE", "").strip().lower() in ("1", "true", "yes"):
        return fn

    import torch

    resolved = resolve_device(device) if device is not None else resolve_device("auto")
    if resolved.type == "mps":
        return fn

    try:
        compiled = torch.compile(fn, mode=mode)
    except Exception as exc:
        logger.warning("torch.compile failed (%s); falling back to eager execution.", exc)
        return fn

    backend_error_types: list[type[BaseException]] = []
    try:
        from torch._dynamo.exc import TorchDynamoException

        backend_error_types.append(TorchDynamoException)
    except ImportError:
        pass
    try:
        from torch._inductor.exc import CppCompileError, InductorError

        backend_error_types.extend([InductorError, CppCompileError])
    except ImportError:
        pass
    backend_errors = tuple(backend_error_types)

    active_fn: Callable[..., Any] = compiled

    @wraps(fn)
    def compiled_wrapper(*args: Any, **kwargs: Any) -> Any:
        nonlocal active_fn
        if active_fn is fn:
            return fn(*args, **kwargs)
        try:
            return active_fn(*args, **kwargs)
        except backend_errors as exc:  # type: ignore[misc]
            logger.warning(
                "torch.compile backend failed for %s (%s); falling back permanently to eager execution.",
                getattr(fn, "__name__", fn),
                exc,
            )
            active_fn = fn
            return fn(*args, **kwargs)

    return compiled_wrapper  # type: ignore[return-value]


def default_cache_dir(cache_dir: str | Path | None = None) -> Path:
    """Resolve static LUT cache directory: explicit path > ``AWARDS_CACHE_DIR`` > ``~/.cache/awards``."""
    if cache_dir is not None:
        return Path(cache_dir).expanduser()
    env_dir = os.environ.get("AWARDS_CACHE_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.home() / ".cache" / "awards"


def load_run_yaml(
    yaml_path: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Load an optional run YAML mapping and merge overrides on top.

    Override values equal to ``UNSET`` are ignored; explicit ``None`` values
    override YAML settings so callers can clear YAML options.
    """
    merged: dict[str, Any] = {}
    if yaml_path is not None:
        p = Path(yaml_path).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Run config YAML not found: {p}")
        loaded = yaml.safe_load(p.read_text(encoding="utf-8"))
        if loaded is not None:
            if not isinstance(loaded, dict):
                raise ValueError(f"Run config YAML must be a mapping, got {type(loaded).__name__}")
            bad_keys = [k for k in loaded if not isinstance(k, str)]
            if bad_keys:
                raise ValueError(f"Run config YAML keys must be strings, got {bad_keys!r}")
            merged.update(loaded)
    if overrides:
        for k, v in overrides.items():
            if v is not UNSET:
                merged[k] = v
    return merged
