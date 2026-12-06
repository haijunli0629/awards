from __future__ import annotations

import multiprocessing as mp
import queue
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence, TypeVar

import torch

from awards.geo.warp_lut import parse_deg_tile_bounds
from awards.pipelines.hls import HlsPipelineResult, run_hls_pipeline

T = TypeVar("T")

RESERVED_HLS_TILE_KEYS: frozenset[str] = frozenset({"deg_tile", "start", "end", "indir", "outdir", "device"})


@dataclass(frozen=True)
class ParallelRunResult:
    """Aggregated results and per-item timings from ``run_tiles_parallel``."""

    results: list[Any]
    devices_used: tuple[str, ...]
    item_devices: list[str]
    item_elapsed_sec: list[float]
    total_elapsed_sec: float
    timings_summary: dict[str, float] = field(default_factory=dict)


def available_devices(devices: str | Sequence[str] = "auto") -> tuple[str, ...]:
    """Resolve target execution devices (returns all visible CUDA GPUs when ``'auto'`` or ``'cuda'``)."""
    if isinstance(devices, str):
        key = devices.strip().lower()
        if not key:
            raise ValueError("devices string must not be empty.")
        if "," in key:
            parts = tuple(p.strip() for p in key.split(",") if p.strip())
            if not parts:
                raise ValueError("devices string must not be empty.")
            return parts
        if key == "auto":
            if torch.cuda.is_available() and torch.cuda.device_count() > 0:
                return tuple(f"cuda:{i}" for i in range(torch.cuda.device_count()))
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return ("mps",)
            return ("cpu",)
        if key == "cuda":
            if not (torch.cuda.is_available() and torch.cuda.device_count() > 0):
                raise RuntimeError("CUDA requested but no CUDA device is available.")
            return tuple(f"cuda:{i}" for i in range(torch.cuda.device_count()))
        return (key,)

    resolved = tuple(str(d).strip().lower() for d in devices if str(d).strip())
    if not resolved:
        raise ValueError("devices sequence must not be empty.")
    return resolved


def tile_worker_loop(
    device_str: str,
    fn: Callable[[Any, str], Any],
    task_q: Any,
    result_q: Any,
) -> None:
    """Spawned worker process pinned to ``device_str`` pulling tasks until sentinel."""
    if device_str.startswith("cuda:"):
        torch.cuda.set_device(int(device_str.split(":", 1)[1]))
    while True:
        item = task_q.get()
        if item is None:
            break
        idx, payload = item
        t0 = time.perf_counter()
        try:
            out = fn(payload, device_str)
            result_q.put((idx, device_str, time.perf_counter() - t0, True, out))
        except Exception:
            result_q.put((idx, device_str, time.perf_counter() - t0, False, traceback.format_exc()))


def run_tiles_parallel(
    items: Sequence[T],
    fn: Callable[[T, str], Any],
    *,
    devices: str | Sequence[str] = "auto",
    max_workers: int | None = None,
) -> ParallelRunResult:
    """Execute ``fn(item, device_str)`` over ``items`` across available GPUs or CPU workers."""
    if max_workers is not None and int(max_workers) < 1:
        raise ValueError(f"max_workers must be >= 1, got {max_workers}")

    n = len(items)
    dev_tuple = available_devices(devices)
    if n == 0:
        return ParallelRunResult(
            results=[],
            devices_used=dev_tuple,
            item_devices=[],
            item_elapsed_sec=[],
            total_elapsed_sec=0.0,
        )

    n_workers = min(int(max_workers), n) if max_workers is not None else min(len(dev_tuple), n)
    t0_total = time.perf_counter()

    if n_workers == 1:
        dev_str = dev_tuple[0]
        if dev_str.startswith("cuda:"):
            torch.cuda.set_device(int(dev_str.split(":", 1)[1]))
        results: list[Any] = []
        item_devs: list[str] = []
        item_times: list[float] = []
        for it in items:
            t0 = time.perf_counter()
            results.append(fn(it, dev_str))
            item_devs.append(dev_str)
            item_times.append(time.perf_counter() - t0)
        total = time.perf_counter() - t0_total
        return ParallelRunResult(
            results=results,
            devices_used=(dev_str,),
            item_devices=item_devs,
            item_elapsed_sec=item_times,
            total_elapsed_sec=total,
            timings_summary={"items_per_sec": n / total if total > 0 else 0.0},
        )

    worker_devices = tuple(dev_tuple[i % len(dev_tuple)] for i in range(n_workers))
    ctx = mp.get_context("spawn")
    task_q = ctx.Queue()
    result_q = ctx.Queue()

    for idx, it in enumerate(items):
        task_q.put((idx, it))
    for _ in range(n_workers):
        task_q.put(None)

    procs = [
        ctx.Process(target=tile_worker_loop, args=(wdev, fn, task_q, result_q))
        for wdev in worker_devices
    ]

    collected: list[Any] = [None] * n
    item_devs = [""] * n
    item_times = [0.0] * n
    errors: list[tuple[int, str, str]] = []

    try:
        for p in procs:
            p.start()

        completed = 0
        while completed < n:
            try:
                idx, d_str, elapsed, ok, payload = result_q.get(timeout=0.5)
            except queue.Empty:
                crashed = [p for p in procs if not p.is_alive() and p.exitcode not in (0, None)]
                if crashed:
                    details = ", ".join(f"pid={p.pid} exitcode={p.exitcode}" for p in crashed)
                    raise RuntimeError(f"Parallel worker process terminated unexpectedly ({details}).")
                if all(not p.is_alive() for p in procs):
                    try:
                        idx, d_str, elapsed, ok, payload = result_q.get_nowait()
                    except queue.Empty:
                        raise RuntimeError(
                            f"All parallel workers exited after completing {completed}/{n} items."
                        )
                else:
                    continue

            completed += 1
            item_devs[idx] = d_str
            item_times[idx] = elapsed
            if ok:
                collected[idx] = payload
            else:
                errors.append((idx, d_str, str(payload)))
    except BaseException:
        for p in procs:
            if p.pid is not None and p.is_alive():
                p.terminate()
        task_q.cancel_join_thread()
        result_q.cancel_join_thread()
        raise
    finally:
        for p in procs:
            if p.pid is not None:
                p.join(timeout=5.0)
                if p.is_alive():
                    p.kill()
                    p.join(timeout=2.0)
        task_q.close()
        result_q.close()

    if errors:
        msg = "\n".join(f"item[{idx}] on {d}:\n{err}" for idx, d, err in sorted(errors))
        raise RuntimeError(f"Parallel tile execution failed:\n{msg}")

    total = time.perf_counter() - t0_total
    return ParallelRunResult(
        results=collected,
        devices_used=tuple(dict.fromkeys(worker_devices)),
        item_devices=item_devs,
        item_elapsed_sec=item_times,
        total_elapsed_sec=total,
        timings_summary={
            "items_per_sec": n / total if total > 0 else 0.0,
            "sum_worker_sec": sum(item_times),
            "parallel_efficiency": (sum(item_times) / (total * n_workers)) if total > 0 else 0.0,
        },
    )


def run_hls_tile_worker(spec: Mapping[str, Any], device_str: str) -> HlsPipelineResult:
    kwargs = dict(spec)
    kwargs["device"] = device_str
    return run_hls_pipeline(**kwargs)


def run_hls_tiles_parallel(
    deg_tiles: Sequence[str],
    start: str | int,
    end: str | int,
    indir: str | Path,
    outdir: str | Path,
    *,
    devices: str | Sequence[str] = "auto",
    max_workers: int | None = None,
    io_workers: int | None = None,
    **hls_kwargs: Any,
) -> ParallelRunResult:
    """Run ``run_hls_pipeline`` in parallel across multiple degree tiles and available GPUs."""
    colliding = RESERVED_HLS_TILE_KEYS.intersection(hls_kwargs)
    if colliding:
        raise ValueError(f"Reserved per-tile arguments cannot be passed in hls_kwargs: {sorted(colliding)}")

    normalized_tiles: list[str] = []
    seen_tiles: set[str] = set()
    for dt in deg_tiles:
        norm = dt.strip().upper()
        parse_deg_tile_bounds(norm)
        if norm in seen_tiles:
            raise ValueError(f"Duplicate deg_tile {norm!r} in deg_tiles would race on the same output directory.")
        seen_tiles.add(norm)
        normalized_tiles.append(norm)

    base_kwargs = dict(hls_kwargs)
    if io_workers is not None:
        base_kwargs["max_workers"] = int(io_workers)

    out_base = Path(outdir)
    specs = [
        {
            **base_kwargs,
            "deg_tile": dt,
            "start": start,
            "end": end,
            "indir": indir,
            "outdir": out_base / dt,
        }
        for dt in normalized_tiles
    ]
    return run_tiles_parallel(specs, run_hls_tile_worker, devices=devices, max_workers=max_workers)
