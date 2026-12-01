"""Modality-agnostic host OOM guard, device selection, and generic PyTorch loop helpers."""

from __future__ import annotations

import contextlib
import gc
import math
import resource
import sys
from typing import Any, Callable, Dict, Iterable, List, Optional, TypeVar

import psutil

from .telemetry import CancelSentinel, ProgressSink

T = TypeVar("T")


def _try_import_torch() -> Any:
    try:
        import torch  # type: ignore

        return torch
    except ImportError:
        return None


def select_device(preferred: Optional[str] = None) -> str:
    """Select compute device with priority `cuda` > `mps` > `cpu` (respecting `preferred` if available)."""
    torch = _try_import_torch()
    if torch is None:
        return "cpu"

    has_cuda = bool(torch.cuda.is_available())
    has_mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())

    if preferred and preferred.lower() != "auto":
        pref = preferred.lower()
        if pref.startswith("cuda") and has_cuda:
            return pref
        if pref == "mps" and has_mps:
            return "mps"
        if pref == "cpu":
            return "cpu"

    if has_cuda:
        return "cuda"
    if has_mps:
        return "mps"
    return "cpu"


def configure_torch_threads(threads: int) -> None:
    """Cap PyTorch intra-op threads safely on host."""
    torch = _try_import_torch()
    if torch is None:
        return
    n = max(1, int(threads))
    torch.set_num_threads(n)
    try:
        torch.set_num_interop_threads(max(1, min(2, n)))
    except RuntimeError:
        # Interop threads cannot be altered once parallel work has started.
        pass


def clear_device_cache(device: Optional[str] = None) -> None:
    """Trigger Python GC and clear CUDA/MPS allocator caches if available."""
    gc.collect()
    torch = _try_import_torch()
    if torch is None:
        return
    dev = (device or "").lower()
    if (not dev or dev.startswith("cuda")) and torch.cuda.is_available():
        torch.cuda.empty_cache()
    if (
        (not dev or dev == "mps")
        and getattr(torch.backends, "mps", None)
        and torch.backends.mps.is_available()
        and hasattr(torch, "mps")
        and hasattr(torch.mps, "empty_cache")
    ):
        torch.mps.empty_cache()


def get_process_rss_bytes(pid: Optional[int] = None) -> int:
    """Return current resident set size (RSS) in bytes."""
    try:
        return int(psutil.Process(pid).memory_info().rss)
    except Exception:
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(ru if sys.platform == "darwin" else ru * 1024)


def get_system_available_ram_bytes() -> int:
    """Return available system RAM in bytes."""
    return int(psutil.virtual_memory().available)


def is_oom_error(exc: BaseException) -> bool:
    """Detect Python MemoryError, CUDA/PyTorch OOM, and MPS/Metal out-of-memory RuntimeErrors."""
    if isinstance(exc, MemoryError):
        return True
    torch = _try_import_torch()
    if torch is not None:
        cuda_oom = getattr(torch.cuda, "OutOfMemoryError", None)
        if cuda_oom is not None and isinstance(exc, cuda_oom):
            return True
        torch_oom = getattr(torch, "OutOfMemoryError", None)
        if torch_oom is not None and isinstance(exc, torch_oom):
            return True
    msg = str(exc).lower()
    oom_markers = (
        "out of memory",
        "mps backend out of memory",
        "cannot allocate memory",
        "not enough memory",
        "cuda error: out of memory",
        "insufficient memory",
    )
    return any(m in msg for m in oom_markers)


def run_with_oom_backoff(
    fn: Callable[[int], T],
    initial_batch_size: int,
    *,
    min_batch_size: int = 1,
    backoff_factor: float = 0.5,
    max_retries: int = 6,
    device: Optional[str] = None,
    progress: Optional[ProgressSink] = None,
    cancel_sentinel: Optional[CancelSentinel] = None,
) -> tuple[T, int]:
    """Execute `fn(batch_size)` with automatic OOM cache clearing and batch-size backoff."""
    batch_size = max(min_batch_size, int(initial_batch_size))
    attempts = 0
    while True:
        if cancel_sentinel is not None:
            cancel_sentinel.check("oom_backoff")
        try:
            return fn(batch_size), batch_size
        except Exception as exc:
            if not is_oom_error(exc) or batch_size <= min_batch_size or attempts >= max_retries:
                raise
            attempts += 1
            clear_device_cache(device)
            next_bs = max(min_batch_size, int(math.floor(batch_size * backoff_factor)))
            if next_bs >= batch_size:
                next_bs = max(min_batch_size, batch_size - 1)
            if progress is not None:
                progress.oom_backoff(
                    old_batch_size=batch_size,
                    new_batch_size=next_bs,
                    device=device or select_device(),
                    reason=str(exc),
                )
            batch_size = next_bs


def probe_max_batch_size(
    probe_fn: Callable[[int], Any],
    start_batch_size: int,
    *,
    min_batch_size: int = 1,
    max_batch_size: Optional[int] = None,
    device: Optional[str] = None,
    progress: Optional[ProgressSink] = None,
    cancel_sentinel: Optional[CancelSentinel] = None,
) -> int:
    """Find largest working batch size via safe doubling probe followed by OOM backoff if needed."""
    bs = max(min_batch_size, int(start_batch_size))
    if max_batch_size is not None:
        bs = min(bs, int(max_batch_size))

    # First ensure start_batch_size works (backing off if it OOMs)
    _, safe_bs = run_with_oom_backoff(
        probe_fn,
        bs,
        min_batch_size=min_batch_size,
        device=device,
        progress=progress,
        cancel_sentinel=cancel_sentinel,
    )
    if safe_bs < bs or (max_batch_size is not None and safe_bs >= max_batch_size):
        return safe_bs

    best = safe_bs
    while True:
        if cancel_sentinel is not None:
            cancel_sentinel.check("probe_max_batch_size")
        cand = best * 2
        if max_batch_size is not None:
            cand = min(cand, int(max_batch_size))
        if cand <= best:
            break
        try:
            probe_fn(cand)
            best = cand
            clear_device_cache(device)
            if max_batch_size is not None and best >= max_batch_size:
                break
        except Exception as exc:
            if is_oom_error(exc):
                clear_device_cache(device)
                if progress is not None:
                    progress.oom_backoff(
                        old_batch_size=cand,
                        new_batch_size=best,
                        device=device or select_device(),
                        reason=f"Probe hit OOM at batch_size={cand}",
                    )
                break
            raise
    return best


def amp_autocast_context(
    device: str,
    enabled: bool = True,
    dtype: Optional[Any] = None,
) -> Any:
    """Return an AMP autocast context appropriate for `cuda`, `mps`, or `cpu`."""
    if not enabled:
        return contextlib.nullcontext()
    torch = _try_import_torch()
    if torch is None:
        return contextlib.nullcontext()
    dev = device.split(":", 1)[0].lower()
    if dev == "cuda" and torch.cuda.is_available():
        dt = dtype or torch.float16
        return torch.amp.autocast(device_type="cuda", dtype=dt)
    if dev == "mps" and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        dt = dtype or torch.float16
        return torch.amp.autocast(device_type="mps", dtype=dt)
    return contextlib.nullcontext()


def _default_step(
    model: Any,
    batch: Any,
    device: str,
    loss_fn: Optional[Callable[[Any, Any], Any]],
) -> Any:
    torch = _try_import_torch()
    if isinstance(batch, dict):
        moved = {
            k: v.to(device) if torch is not None and hasattr(v, "to") else v
            for k, v in batch.items()
        }
        target = moved.pop("target", moved.pop("labels", None))
        out = model(**moved)
        if loss_fn is None:
            if isinstance(out, dict) and "loss" in out:
                return out["loss"]
            if hasattr(out, "loss") and out.loss is not None:
                return out.loss
            raise ValueError("loss_fn is required when model output does not contain 'loss'")
        return loss_fn(out, target)

    if isinstance(batch, (tuple, list)) and len(batch) >= 2:
        x, y = batch[0], batch[1]
        if torch is not None:
            if hasattr(x, "to"):
                x = x.to(device)
            if hasattr(y, "to"):
                y = y.to(device)
        out = model(x)
        if loss_fn is None:
            raise ValueError("loss_fn is required for tuple (x, y) batches")
        return loss_fn(out, y)

    raise TypeError("Unsupported batch type for default step; pass a custom `step_fn`")


def train_torch_epochs(
    model: Any,
    train_loader: Iterable[Any],
    optimizer: Any,
    loss_fn: Optional[Callable[[Any, Any], Any]] = None,
    *,
    device: Optional[str] = None,
    epochs: int = 1,
    grad_accum_steps: int = 1,
    use_amp: bool = False,
    amp_dtype: Optional[Any] = None,
    max_grad_norm: Optional[float] = None,
    scheduler: Optional[Any] = None,
    step_fn: Optional[Callable[[Any, Any, str], Any]] = None,
    val_fn: Optional[Callable[[Any, str, int], Any]] = None,
    cancel_sentinel: Optional[CancelSentinel] = None,
    progress: Optional[ProgressSink] = None,
    fold: Optional[int] = None,
) -> Dict[str, Any]:
    """Modality-agnostic PyTorch training loop with AMP, grad accumulation, and cooperative cancel checks."""
    torch = _try_import_torch()
    if torch is None:
        raise ImportError("PyTorch is required for train_torch_epochs")

    resolved_device = select_device(device)
    model.to(resolved_device)
    accum = max(1, int(grad_accum_steps))
    scaler = (
        torch.amp.GradScaler("cuda", enabled=True)
        if use_amp and resolved_device.startswith("cuda") and torch.cuda.is_available()
        else None
    )

    train_losses: List[float] = []
    val_metrics: List[Any] = []

    for epoch in range(max(1, int(epochs))):
        if cancel_sentinel is not None:
            cancel_sentinel.check(f"epoch_{epoch}_start")

        model.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_loss_sum = 0.0
        n_steps = 0

        for step_idx, batch in enumerate(train_loader):
            if cancel_sentinel is not None:
                cancel_sentinel.check(f"epoch_{epoch}_step_{step_idx}")

            with amp_autocast_context(resolved_device, enabled=use_amp, dtype=amp_dtype):
                loss = (
                    step_fn(model, batch, resolved_device)
                    if step_fn is not None
                    else _default_step(model, batch, resolved_device, loss_fn)
                )
                scaled_loss = loss / accum

            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            epoch_loss_sum += float(loss.detach().item())
            n_steps += 1

            if (step_idx + 1) % accum == 0:
                if max_grad_norm is not None:
                    if scaler is not None:
                        scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(max_grad_norm))
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        # Flush remainder gradients if dataset size is not divisible by accum
        if n_steps > 0 and (n_steps % accum) != 0:
            if max_grad_norm is not None:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(max_grad_norm))
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        if scheduler is not None:
            scheduler.step()

        mean_loss = epoch_loss_sum / max(1, n_steps)
        train_losses.append(mean_loss)

        if val_fn is not None:
            if cancel_sentinel is not None:
                cancel_sentinel.check(f"epoch_{epoch}_val")
            model.eval()
            val_res = val_fn(model, resolved_device, epoch)
            val_metrics.append(val_res)

        if progress is not None:
            progress.stage_started(
                stage="torch_epoch",
                message=f"epoch={epoch} loss={mean_loss:.6f}",
                epoch=epoch,
                fold=fold,
                train_loss=mean_loss,
            )

    return {
        "device": resolved_device,
        "epochs_completed": len(train_losses),
        "train_losses": train_losses,
        "val_metrics": val_metrics,
        "cancelled": False,
    }
