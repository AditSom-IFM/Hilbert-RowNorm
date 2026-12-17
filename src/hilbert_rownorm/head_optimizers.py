"""LM-head optimizers used by the row-geometry comparison."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import torch
from torch import Tensor
from torch.optim import AdamW, Optimizer


class HeadAdamW(AdamW):
    """Stock AdamW for the LM head."""

    def __init__(
        self,
        params: Iterable[Tensor],
        *,
        lr: float,
        betas: tuple[float, float],
        eps: float,
        weight_decay: float,
    ) -> None:
        parameters = tuple(params)
        if len(parameters) != 1 or parameters[0].ndim != 2:
            raise ValueError("the LM-head optimizer must own exactly one matrix")
        group = {
            "params": list(parameters),
            "role": "lm_head",
            "base_lr": float(lr),
        }
        super().__init__(
            [group],
            lr=float(lr),
            betas=betas,
            eps=float(eps),
            weight_decay=float(weight_decay),
        )

    @torch.no_grad()
    def lm_head_step(self) -> Tensor:
        """Reconstruct the latest signed step, excluding decoupled weight decay."""

        group = self.param_groups[0]
        parameter = group["params"][0]
        gradient = parameter.grad
        state = self.state[parameter]
        if gradient is None or "step" not in state:
            raise RuntimeError("head diagnostics require a completed optimizer step")

        step = int(state["step"].item())
        beta1, beta2 = (float(value) for value in group["betas"])
        signal = state["exp_avg"] / (1.0 - beta1**step)
        second_moment = state["exp_avg_sq"] / (1.0 - beta2**step)
        update = signal / (second_moment.sqrt() + float(group["eps"]))
        return (-float(group["lr"]) * update).detach()


class MatrixRowNorm(Optimizer):
    """Row-normalized EMA with decoupled weight decay for one or more matrices.

    For gradient ``G`` and stored momentum ``M``, each step computes
    ``M = beta * M + (1 - beta) * G`` and normalizes each row of the
    bias-corrected moment ``M_hat = M / (1 - beta**step)``. It then applies
    ``W = (1 - lr * weight_decay) * W - lr * update``. Rows are the output
    dimension of an ``nn.Linear`` (out, in) weight.

    Without centering, ``update = RN(M_hat)``. With ``center=True``,
    ``update = P RN(P M_hat)``, where ``P`` subtracts the mean row (the mean
    over the first dimension) from every row. The stored momentum stays
    uncentered, so the optimizer state has the same layout either way.

    ``role`` names the parameter group in logs, schedules, and checkpoints.
    """

    def __init__(
        self,
        params: Iterable[Tensor],
        *,
        lr: float,
        beta: float,
        eps: float,
        weight_decay: float,
        role: str,
        center: bool = False,
    ) -> None:
        values = (lr, beta, eps, weight_decay)
        if any(not math.isfinite(value) for value in values):
            raise ValueError("RowNorm hyperparameters must be finite")
        if lr < 0 or not 0 <= beta < 1 or eps <= 0 or weight_decay < 0:
            raise ValueError(
                "RowNorm requires lr >= 0, beta in [0, 1), eps > 0, and weight_decay >= 0"
            )
        if not isinstance(center, bool):
            raise TypeError("RowNorm center must be a bool")
        parameters = tuple(params)
        self._check_matrices(parameters)
        defaults = {
            "lr": float(lr),
            "base_lr": float(lr),
            "role": role,
            "beta": float(beta),
            "eps": float(eps),
            "weight_decay": float(weight_decay),
            "bias_correction": True,
        }
        if center:
            # Recorded only when enabled, so uncentered groups and their
            # checkpoints keep their original keys.
            defaults["center"] = True
        super().__init__(parameters, defaults)

    @staticmethod
    def _check_matrices(parameters: tuple[Tensor, ...]) -> None:
        if not parameters or any(parameter.ndim != 2 for parameter in parameters):
            raise ValueError("RowNorm must own one or more two-dimensional matrices")

    @staticmethod
    def _normalize_rows(buffer: Tensor, eps: float) -> Tensor:
        return buffer / (torch.linalg.vector_norm(buffer, dim=1, keepdim=True) + eps)

    @staticmethod
    def _bias_correction_factor(beta: float, step: int) -> float:
        if step < 1:
            raise ValueError("RowNorm step must be positive for bias correction")
        if beta == 0:
            return 1.0
        return -math.expm1(step * math.log(beta))

    @classmethod
    def _normalized_ema(
        cls,
        buffer: Tensor,
        *,
        beta: float,
        step: int,
        eps: float,
        center: bool = False,
    ) -> Tensor:
        correction = cls._bias_correction_factor(beta, step)
        if not center:
            # This is algebraically identical to normalizing buffer / correction,
            # but avoids materializing another full LM-head-sized tensor.
            return cls._normalize_rows(buffer, eps * correction)
        # P RN(P M_hat): P is linear, so P M_hat = (P M) / correction, and the
        # correction folds into eps as above. One matrix-sized temporary is
        # allocated, as in the uncentered path; the rest happens in place.
        update = buffer - buffer.mean(dim=0, keepdim=True)
        norms = torch.linalg.vector_norm(update, dim=1, keepdim=True)
        update.div_(norms.add_(eps * correction))
        return update.sub_(update.mean(dim=0, keepdim=True))

    @torch.no_grad()
    def step(self, closure: Any = None) -> Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta = float(group["beta"])
            learning_rate = float(group["lr"])
            weight_decay = float(group["weight_decay"])
            center = bool(group.get("center", False))
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                gradient = parameter.grad
                if gradient.is_sparse:
                    raise RuntimeError("RowNorm does not support sparse gradients")
                state = self.state[parameter]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(parameter)
                    state["step"] = 0
                elif "step" not in state:
                    raise RuntimeError(
                        "cannot resume a legacy RowNorm optimizer state without a step counter"
                    )
                buffer = state["momentum_buffer"]
                buffer.mul_(beta).add_(gradient, alpha=1.0 - beta)
                state["step"] += 1
                update = self._normalized_ema(
                    buffer,
                    beta=beta,
                    step=int(state["step"]),
                    eps=float(group["eps"]),
                    center=center,
                )
                parameter.mul_(1.0 - learning_rate * weight_decay)
                parameter.add_(update, alpha=-learning_rate)
        return loss


class RowNorm(MatrixRowNorm):
    """Row-normalized EMA with decoupled LM-head weight decay.

    The LM-head specialization of ``MatrixRowNorm``: it owns exactly one
    matrix under the ``lm_head`` role and can reconstruct its latest step for
    the head diagnostics. ``center=True`` selects the projected-centered
    update ``P RN(P M_hat)``.
    """

    def __init__(
        self,
        params: Iterable[Tensor],
        *,
        lr: float,
        beta: float,
        eps: float,
        weight_decay: float,
        center: bool = False,
    ) -> None:
        super().__init__(
            params,
            lr=lr,
            beta=beta,
            eps=eps,
            weight_decay=weight_decay,
            role="lm_head",
            center=center,
        )

    @staticmethod
    def _check_matrices(parameters: tuple[Tensor, ...]) -> None:
        if len(parameters) != 1 or parameters[0].ndim != 2:
            raise ValueError("RowNorm must own exactly one LM-head matrix")

    @torch.no_grad()
    def lm_head_step(self) -> Tensor:
        """Reconstruct the latest signed step, excluding decoupled weight decay."""

        group = self.param_groups[0]
        parameter = group["params"][0]
        gradient = parameter.grad
        state = self.state[parameter]
        if gradient is None or "momentum_buffer" not in state:
            raise RuntimeError("head diagnostics require a completed optimizer step")
        if "step" not in state:
            raise RuntimeError(
                "cannot report RowNorm diagnostics without a step counter"
            )
        buffer = state["momentum_buffer"]
        step = int(state["step"])
        update = self._normalized_ema(
            buffer,
            beta=float(group["beta"]),
            step=step,
            eps=float(group["eps"]),
            center=bool(group.get("center", False)),
        )
        return (-float(group["lr"]) * update).detach()
