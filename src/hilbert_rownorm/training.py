"""Training and evaluation operations for the pretraining harness."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from contextlib import nullcontext

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn
from torch.optim import Optimizer
from torch.utils.hooks import RemovableHandle

from .data import FineWebBatchLoader
from .hilbert_diagnostics import HilbertRmsAccumulator, HilbertStepRms
from .optimizer_factory import set_lr_scale


def schedule_scale(
    step: int,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float,
) -> float:
    """Linearly warm up, then cosine-decay to a fraction of the peak LR."""

    if not 0 <= warmup_steps < total_steps:
        raise ValueError("warmup_steps must be in [0, total_steps)")
    if not 0 <= min_lr_ratio <= 1:
        raise ValueError("min_lr_ratio must be in [0, 1]")
    if step < warmup_steps:
        return step / warmup_steps
    decay_updates = total_steps - warmup_steps
    if decay_updates == 1:
        return min_lr_ratio
    progress = min(1.0, (step - warmup_steps) / (decay_updates - 1))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


def sigmoid_head_loss(logits: Tensor, targets: Tensor) -> Tensor:
    """Mean over tokens of ``sum_v softplus(z_v) - z_target``, in FP32.

    This is the binary cross-entropy of independent per-vocabulary sigmoids
    against the one-hot target, summed over the vocabulary, computed without
    materializing the one-hot matrix. It averages over tokens like
    ``F.cross_entropy``.
    """

    logits = logits.float().reshape(-1, logits.shape[-1])
    targets = targets.reshape(-1)
    target_logits = logits.gather(1, targets[:, None]).squeeze(1)
    return (F.softplus(logits).sum(dim=-1) - target_logits).mean()


def _distributed_mean(value: Tensor) -> Tensor:
    tensor = value.detach().clone()
    if dist.is_initialized():
        dist.all_reduce(tensor)
        tensor /= dist.get_world_size()
    return tensor


def _accumulate_gradients(
    model: nn.Module,
    loader: FineWebBatchLoader,
    *,
    accumulation_steps: int,
    device: torch.device,
    autocast_dtype: torch.dtype | None = None,
    sigmoid_head: bool = False,
) -> Tensor:
    """Accumulate one synchronized global batch without modifying its gradients.

    The loss is softmax cross-entropy, or ``sigmoid_head_loss`` for a sigmoid
    LM head.
    """

    loss_sum = torch.zeros((), device=device)
    no_sync = getattr(model, "no_sync", None)

    for micro_step in range(accumulation_steps):
        inputs, targets = loader.next_batch()
        inputs = inputs.to(device)
        targets = targets.to(device)
        sync = micro_step + 1 == accumulation_steps or not callable(no_sync)
        sync_context = nullcontext() if sync else no_sync()
        autocast = (
            torch.autocast(device.type, dtype=autocast_dtype)
            if autocast_dtype is not None
            else nullcontext()
        )
        with sync_context, autocast:
            logits = model(inputs)
            if sigmoid_head:
                loss = sigmoid_head_loss(logits, targets)
            else:
                loss = F.cross_entropy(
                    logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1)
                )
        (loss / accumulation_steps).backward()
        loss_sum += loss.detach()
    return loss_sum / accumulation_steps


def train_step(
    model: nn.Module,
    optimizers: list[Optimizer],
    loader: FineWebBatchLoader,
    *,
    accumulation_steps: int,
    lr_scale: float,
    max_gradient_norm: float,
    device: torch.device,
    autocast_dtype: torch.dtype | None = None,
    gradient_clipping: bool = True,
    sigmoid_head: bool = False,
) -> tuple[Tensor, Tensor]:
    """Run one optimizer update and return its pre-clipping global gradient norm."""

    model.train()
    for optimizer in optimizers:
        optimizer.zero_grad(set_to_none=True)
    loss = _accumulate_gradients(
        model,
        loader,
        accumulation_steps=accumulation_steps,
        device=device,
        autocast_dtype=autocast_dtype,
        sigmoid_head=sigmoid_head,
    )
    grad_norm = nn.utils.clip_grad_norm_(
        model.parameters(),
        max_gradient_norm if gradient_clipping else math.inf,
        error_if_nonfinite=True,
    )
    set_lr_scale(optimizers, lr_scale)
    for optimizer in optimizers:
        optimizer.step()
    return loss, grad_norm.detach()


class _GateMeans:
    """Average sigmoid-gate values over tokens, channels, and layers.

    Forward hooks on the gate projections see their pre-activation outputs;
    each call adds the mean sigmoid of one layer on one batch. Every call
    covers the same number of values, so the mean of these means is the mean
    over all of them.
    """

    def __init__(self, model: nn.Module, kinds: Sequence[str], device: torch.device) -> None:
        self.sums = {kind: torch.zeros((), device=device) for kind in kinds}
        self.calls = dict.fromkeys(kinds, 0)
        self.handles: list[RemovableHandle] = []
        layers = getattr(model, "module", model)
        try:
            for kind in kinds:
                for layer in layers.gate_layers(kind):
                    self.handles.append(layer.register_forward_hook(self._hook(kind)))
        except BaseException:
            self.close()
            raise

    def _hook(self, kind: str) -> Callable[[nn.Module, object, Tensor], None]:
        def record(module: nn.Module, inputs: object, output: Tensor) -> None:
            self.sums[kind] += torch.sigmoid(output.float()).mean()
            self.calls[kind] += 1

        return record

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def means(self) -> dict[str, Tensor]:
        return {
            f"{kind}_gate/mean": self.sums[kind] / max(self.calls[kind], 1)
            for kind in self.sums
        }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: FineWebBatchLoader,
    batches: int,
    device: torch.device,
    autocast_dtype: torch.dtype | None,
    *,
    head_step: Tensor | None = None,
    hilbert_probe_tokens: int = 0,
    sigmoid_head: bool = False,
    gate_kinds: Sequence[str] = (),
) -> tuple[float, HilbertStepRms | None, dict[str, float]]:
    """Return the validation loss, the optional Hilbert RMS, and extra metrics.

    The loss is always the softmax cross-entropy of the logits, so a sigmoid
    head's curve compares with a softmax head's: conditioning its independent
    per-vocabulary Bernoullis on exactly one true token gives ``softmax(z)``.
    Extra metrics, keyed without the ``validation/`` prefix, are a sigmoid
    head's ``sigmoid_head/bce_loss`` (its training objective) and
    ``sigmoid_head/total_mass`` (mean over tokens of ``sum_v sigmoid(z_v)``),
    and ``<kind>_gate/mean`` for each kind in ``gate_kinds``.
    """

    if hilbert_probe_tokens < 0:
        raise ValueError("Hilbert probe tokens must be non-negative")
    if (head_step is None) != (hilbert_probe_tokens == 0):
        raise ValueError("Hilbert probes require both a head step and positive token count")
    model.eval()
    loader.reset()
    gate_means = _GateMeans(model, gate_kinds, device) if gate_kinds else None
    try:
        loss, hilbert, extra = _evaluate_batches(
            model,
            loader,
            batches,
            device,
            autocast_dtype,
            head_step=head_step,
            hilbert_probe_tokens=hilbert_probe_tokens,
            sigmoid_head=sigmoid_head,
        )
    finally:
        if gate_means is not None:
            gate_means.close()
    if gate_means is not None:
        extra.update(gate_means.means())
    if not extra:
        return loss, hilbert, {}
    names = list(extra)
    values = _distributed_mean(torch.stack([extra[name] for name in names])).tolist()
    return loss, hilbert, dict(zip(names, values, strict=True))


def _evaluate_batches(
    model: nn.Module,
    loader: FineWebBatchLoader,
    batches: int,
    device: torch.device,
    autocast_dtype: torch.dtype | None,
    *,
    head_step: Tensor | None,
    hilbert_probe_tokens: int,
    sigmoid_head: bool,
) -> tuple[float, HilbertStepRms | None, dict[str, Tensor]]:
    total = torch.zeros((), device=device)
    bce_total = torch.zeros((), device=device)
    mass_total = torch.zeros((), device=device)
    hilbert_diagnostics = (
        HilbertRmsAccumulator(device) if head_step is not None else None
    )
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_initialized() else 0
    local_probe_tokens, remainder = divmod(hilbert_probe_tokens, world_size)
    local_probe_tokens += int(rank < remainder)
    observed_probe_tokens = 0
    for _ in range(batches):
        inputs, targets = loader.next_batch()
        inputs = inputs.to(device)
        targets = targets.to(device)
        autocast = (
            torch.autocast(device.type, dtype=autocast_dtype)
            if autocast_dtype is not None
            else nullcontext()
        )
        collect_hidden = (
            hilbert_diagnostics is not None
            and observed_probe_tokens < local_probe_tokens
        )
        with autocast:
            if collect_hidden:
                output = model(inputs, return_hidden=True)
                if not isinstance(output, tuple):
                    raise TypeError("model must return logits and hidden states")
                logits, hidden = output
                remaining = local_probe_tokens - observed_probe_tokens
                selected = hidden.reshape(-1, hidden.shape[-1])[:remaining]
                assert head_step is not None
                step_logits = F.linear(selected, head_step)
            else:
                output = model(inputs)
                if isinstance(output, tuple):
                    raise TypeError("model returned hidden states unexpectedly")
                logits = output
        logits = logits.float()
        total += F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
        if sigmoid_head:
            bce_total += sigmoid_head_loss(logits, targets)
            mass_total += torch.sigmoid(logits).sum(dim=-1).mean()
        if collect_hidden:
            hilbert_diagnostics.add(step_logits)
            observed_probe_tokens += step_logits.shape[0]
    hilbert = hilbert_diagnostics.compute() if hilbert_diagnostics is not None else None
    if hilbert is not None and hilbert.tokens != hilbert_probe_tokens:
        raise RuntimeError(
            f"Hilbert panel requested {hilbert_probe_tokens} tokens, "
            f"but validation supplied {hilbert.tokens}"
        )
    extra = (
        {
            "sigmoid_head/bce_loss": bce_total / batches,
            "sigmoid_head/total_mass": mass_total / batches,
        }
        if sigmoid_head
        else {}
    )
    return _distributed_mean(total / batches).item(), hilbert, extra
