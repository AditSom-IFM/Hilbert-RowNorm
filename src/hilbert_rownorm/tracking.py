"""Interval metrics saved locally on rank zero, with optional W&B logging."""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TextIO
from uuid import uuid4

import torch
import torch.distributed as dist
from torch import Tensor
from torch.optim import Optimizer

from .checkpointing import ResumePoint
from .hilbert_diagnostics import HilbertStepRms
from .tracking_records import (
    add_checkpoint_metrics,
    add_head_diameter,
    add_training_metrics,
    add_validation_metrics,
    build_final_summary,
)
from .training_metrics import TrainingIntervalAccumulator

INHERITED_RUN_VARIABLES = (
    "WANDB_RUN_ID",
    "WANDB_RESUME",
    "WANDB_RESUME_FROM",
    "WANDB_FORK_FROM",
    "WANDB_SWEEP_ID",
    "WANDB_LAUNCH",
    "WANDB_LAUNCH_CONFIG_PATH",
)


def _check_wandb_target(project: str) -> None:
    if project == "Hilbert-RowNorm":
        raise ValueError(
            "Hilbert-RowNorm is the curated paper project; use "
            "Hilbert-RowNorm-training or another training project"
        )
    inherited = [name for name in INHERITED_RUN_VARIABLES if os.environ.get(name)]
    if inherited:
        raise ValueError("training requires unsetting " + ", ".join(inherited))


def fresh_wandb_identity(project: str) -> dict[str, str]:
    """Prevent fresh training from resuming a run or modifying the paper mirror."""

    _check_wandb_target(project)
    return {"id": uuid4().hex, "resume": "never"}


def resumed_wandb_identity(project: str, run_id: str) -> dict[str, str]:
    """Continue the W&B run a checkpoint names, or create it if it never synced."""

    _check_wandb_target(project)
    if not run_id:
        raise ValueError("a resumed W&B run needs the run ID saved in the checkpoint")
    return {"id": run_id, "resume": "allow"}


def truncate_metrics(path: Path, update: int) -> list[str]:
    """Keep only records up to ``update``; return the removed lines.

    A final line cut short by a crash is dropped. Any other unreadable line
    is an error, because it means the file is not this tracker's output.
    """

    if not path.exists():
        return []
    lines = path.read_text().splitlines()
    kept: list[str] = []
    removed: list[str] = []
    for index, line in enumerate(lines):
        try:
            record_update = json.loads(line)["progress/update"]
        except (json.JSONDecodeError, KeyError, TypeError) as error:
            if index == len(lines) - 1:
                removed.append(line)
                break
            raise ValueError(f"{path} line {index + 1} is not a metrics record") from error
        (kept if record_update <= update else removed).append(line)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text("".join(line + "\n" for line in kept))
    os.replace(temporary, path)
    return removed


def _first_free(directory: Path, stem: str, suffix: str) -> Path:
    index = 1
    while (directory / f"{stem}-{index}{suffix}").exists():
        index += 1
    return directory / f"{stem}-{index}{suffix}"


def optimizer_configuration(optimizers: list[Optimizer]) -> list[dict[str, Any]]:
    """Serialize the few optimizer values needed to reproduce a run."""

    result = []
    for optimizer in optimizers:
        for group in optimizer.param_groups:
            values = {
                "optimizer": type(optimizer).__name__,
                "role": group["role"],
                "peak_lr": float(group["base_lr"]),
                "weight_decay": float(group["weight_decay"]),
            }
            for key in (
                "betas",
                "beta",
                "bias_correction",
                "center",
                "eps",
                "momentum",
                "nesterov",
                "ns_steps",
                "mp",
                "damping",
                "whitening",
            ):
                if key in group:
                    value = group[key]
                    values[key] = list(value) if isinstance(value, tuple) else value
            result.append(values)
    return result


def _role_lrs(optimizers: list[Optimizer]) -> tuple[dict[str, float], dict[str, float]]:
    current: dict[str, float] = {}
    peak: dict[str, float] = {}
    for optimizer in optimizers:
        for group in optimizer.param_groups:
            role = group.get("role")
            if not isinstance(role, str) or role in current:
                raise ValueError("optimizer groups need unique semantic roles")
            current[role] = float(group["lr"])
            peak[role] = float(group["base_lr"])
    return current, peak


class Tracker:
    """Aggregate without per-step host sync; write local records and optional W&B."""

    def __init__(
        self,
        *,
        rank: int,
        device: torch.device,
        optimizers: list[Optimizer],
        parameter_count: int,
        tokens_per_step: int,
        validation_tokens: int,
        max_gradient_norm: float,
        gradient_clipping: bool,
        project: str,
        entity: str | None,
        name: str,
        group: str,
        mode: str,
        directory: Path,
        config: dict[str, Any],
        resume: ResumePoint | None = None,
    ) -> None:
        self.rank = rank
        self.device = device
        self.optimizers = optimizers
        self.parameter_count = parameter_count
        self.tokens_per_step = tokens_per_step
        self.validation_tokens = validation_tokens
        self._training_metrics = TrainingIntervalAccumulator(
            device=device,
            max_gradient_norm=max_gradient_norm,
            gradient_clipping=gradient_clipping,
        )
        self.started = self.last_log_time = time.perf_counter()
        self.last_log_update = 0
        self.last_validation_loss: float | None = None
        self.last_validation_hilbert: HilbertStepRms | None = None
        self.elapsed_before = 0.0
        self.resumes = 0
        self.wandb_run_id: str | None = None
        if resume is not None:
            saved = resume.tracker
            self.last_log_update = resume.update
            self.elapsed_before = float(saved.get("elapsed_seconds", 0.0))
            self.last_validation_loss = saved.get("last_validation_loss")
            hilbert = saved.get("last_validation_hilbert")
            if hilbert is not None:
                self.last_validation_hilbert = HilbertStepRms(
                    rms=float(hilbert["rms"]), tokens=int(hilbert["tokens"])
                )
            self.resumes = int(saved.get("resumes", 0)) + 1
            self.wandb_run_id = saved.get("wandb_run_id")
        self.run = None
        self.directory = directory
        self._metrics_file: TextIO | None = None

        error = None
        if rank == 0:
            try:
                if resume is None:
                    self._metrics_file = (directory / "metrics.jsonl").open("x")
                    with (directory / "config.json").open("x") as config_file:
                        json.dump(config, config_file, indent=2, allow_nan=False)
                        config_file.write("\n")
                else:
                    self._continue_directory(resume, config)
                if mode != "disabled":
                    self._start_wandb(
                        project=project,
                        entity=entity,
                        name=name,
                        group=group,
                        mode=mode,
                        directory=directory,
                        config=config,
                    )
                if resume is not None:
                    self._record_resume(resume)
            except Exception as exception:
                error = f"{type(exception).__name__}: {exception}"
                self._finish_wandb_after_error()
                self._close_metrics()
        if dist.is_initialized():
            failed = torch.tensor(int(error is not None), device=device)
            dist.broadcast(failed, src=0)
            if failed.item():
                raise RuntimeError(error or "tracking initialization failed on rank zero")
        elif error:
            raise RuntimeError(error)
        self.started = self.last_log_time = time.perf_counter()

    def _continue_directory(self, resume: ResumePoint, config: dict[str, Any]) -> None:
        """Rewind local records to the checkpoint and note what changed."""

        directory = self.directory
        removed = truncate_metrics(directory / "metrics.jsonl", resume.update)
        if removed:
            discarded = _first_free(directory, "metrics.discarded", ".jsonl")
            discarded.write_text("".join(line + "\n" for line in removed))
        self._metrics_file = (directory / "metrics.jsonl").open("a")

        config_path = directory / "config.json"
        changes: dict[str, list[Any]] = {}
        if config_path.exists():
            original = json.loads(config_path.read_text())
            changes = {
                key: [original.get(key), value]
                for key, value in json.loads(json.dumps(config)).items()
                if original.get(key) != value
            }
        else:
            with config_path.open("x") as config_file:
                json.dump(config, config_file, indent=2, allow_nan=False)
                config_file.write("\n")
        summary = directory / "summary.json"
        if summary.exists():
            os.replace(summary, _first_free(directory, "summary.before-resume", ".json"))
        # Count earlier resumes from the log, which also covers attempts that
        # crashed before writing a checkpoint of their own.
        log_path = directory / "resumes.jsonl"
        if log_path.exists():
            self.resumes = len(log_path.read_text().splitlines()) + 1
        entry = {
            "resume": self.resumes,
            "from_update": resume.update,
            "checkpoint": resume.path.name,
            "discarded_records": len(removed),
            "config_changes": changes,
        }
        with log_path.open("a") as log:
            log.write(json.dumps(entry, allow_nan=False) + "\n")

    def _record_resume(self, resume: ResumePoint) -> None:
        tokens = resume.update * self.tokens_per_step
        self._write(
            {
                "progress/update": resume.update,
                "progress/tokens": tokens,
                "progress/tpp": tokens / self.parameter_count,
                "events/resume": 1,
            }
        )
        print(f"resumed from {resume.path} at update {resume.update}", flush=True)
        if self.run is not None:
            self.run.summary.update(
                {"resumes": self.resumes, "resumed_from_update": resume.update}
            )

    def _write(self, record: dict[str, Any]) -> None:
        assert self._metrics_file is not None
        self._metrics_file.write(json.dumps(record, allow_nan=False) + "\n")
        self._metrics_file.flush()
        if self.run is not None:
            self.run.log(record)

    def checkpoint_state(self) -> dict[str, Any]:
        """Values a resumed tracker needs; meaningful on rank zero."""

        hilbert = self.last_validation_hilbert
        return {
            "wandb_run_id": self.wandb_run_id,
            "elapsed_seconds": self.elapsed_seconds(),
            "last_validation_loss": self.last_validation_loss,
            "last_validation_hilbert": None
            if hilbert is None
            else {"rms": hilbert.rms, "tokens": hilbert.tokens},
            "resumes": self.resumes,
        }

    def elapsed_seconds(self) -> float:
        """Training time across attempts, excluding work redone after a resume."""

        return self.elapsed_before + time.perf_counter() - self.started

    def _start_wandb(
        self,
        *,
        project: str,
        entity: str | None,
        name: str,
        group: str,
        mode: str,
        directory: Path,
        config: dict[str, Any],
    ) -> None:
        identity = (
            fresh_wandb_identity(project)
            if self.wandb_run_id is None
            else resumed_wandb_identity(project, self.wandb_run_id)
        )
        import wandb

        self.run = wandb.init(
            **identity,
            project=project,
            entity=entity,
            name=name,
            group=group,
            job_type="train",
            mode=mode,
            dir=str(directory),
            config=config,
            force=mode == "online",
            settings=wandb.Settings(init_timeout=60, disable_git=True, disable_code=True),
        )
        if self.run is None:
            raise RuntimeError("wandb.init() did not return a run")
        self.wandb_run_id = identity["id"]
        self.run.define_metric("progress/tokens")
        self.run.define_metric("progress/update")
        for prefix in ("train", "validation", "optimizer", "performance", "memory", "events"):
            self.run.define_metric(f"{prefix}/*", step_metric="progress/tokens")
        self.run.define_metric("diagnostics/*", step_metric="progress/update")
        self.run.define_metric("validation/loss", step_metric="progress/tokens", summary="min")

    def _finish_wandb_after_error(self) -> None:
        """Mark a started run failed without replacing the primary exception."""

        if self.run is not None:
            try:
                self.run.finish(exit_code=1)
            except Exception:
                logging.getLogger(__name__).warning(
                    "W&B shutdown failed while handling a tracking error", exc_info=True
                )

    def _close_metrics(self) -> None:
        """Close the sink, preserving any exception already being handled."""

        error_in_flight = sys.exc_info()[0] is not None
        if self._metrics_file is not None and not self._metrics_file.closed:
            try:
                self._metrics_file.close()
            except Exception:
                if not error_in_flight:
                    raise
                logging.getLogger(__name__).warning(
                    "Local metrics close failed while handling a tracking error", exc_info=True
                )

    @property
    def active(self) -> bool:
        """Whether this rank owns an active W&B run."""

        return self.run is not None

    def add(self, loss: Tensor, grad_norm: Tensor) -> None:
        self._training_metrics.add(loss, grad_norm)

    def report(
        self,
        update: int,
        schedule_scale: float,
        *,
        log_train: bool,
        head_diameter: float | None = None,
        validation_loss: float | None = None,
        validation_hilbert: HilbertStepRms | None = None,
        validation_seconds: float | None = None,
        validation_extra: Mapping[str, float] | None = None,
        checkpoint_path: Path | None = None,
        checkpoint_seconds: float | None = None,
        checkpoint_failed: bool = False,
    ) -> None:
        if (
            not log_train
            and head_diameter is None
            and validation_loss is None
            and checkpoint_path is None
            and not checkpoint_failed
        ):
            return
        train = self._training_metrics.collect() if log_train else None
        if self.rank != 0:
            return
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        now = time.perf_counter()
        tokens = update * self.tokens_per_step
        current_lrs, peak_lrs = _role_lrs(self.optimizers)
        record: dict[str, Any] = {
            "progress/update": update,
            "progress/tokens": tokens,
            "progress/tpp": tokens / self.parameter_count,
            "optimizer/schedule_scale": schedule_scale,
        }
        for role in current_lrs:
            record[f"optimizer/lr_{role}"] = current_lrs[role]
            record[f"optimizer/peak_lr_{role}"] = peak_lrs[role]

        if head_diameter is not None:
            add_head_diameter(record, head_diameter)

        if train is not None:
            seconds = now - self.last_log_time
            add_training_metrics(
                record,
                train,
                update=update,
                previous_update=self.last_log_update,
                tokens_per_step=self.tokens_per_step,
                interval_seconds=seconds,
                elapsed_seconds=self.elapsed_before + now - self.started,
            )
            print(
                f"step={update} tokens={tokens} loss={train.loss:.5f} "
                f"grad_norm={train.grad_norm:.3f} lr={current_lrs['backbone']:.3e} "
                f"interval_tok/s={record['performance/tokens_per_second']:,.0f} "
                f"peak_allocated_gib={train.peak_allocated_gib:.2f} "
                f"peak_reserved_gib={train.peak_reserved_gib:.2f}",
                flush=True,
            )
            self.last_log_time, self.last_log_update = now, update

        if validation_loss is not None and validation_seconds is not None:
            self.last_validation_loss = validation_loss
            add_validation_metrics(
                record,
                loss=validation_loss,
                tokens=self.validation_tokens,
                seconds=validation_seconds,
                hilbert=validation_hilbert,
                extra=validation_extra,
            )
            if validation_hilbert is not None:
                self.last_validation_hilbert = validation_hilbert
            print(f"step={update} val_loss={validation_loss:.5f}", flush=True)

        if checkpoint_path is not None and checkpoint_seconds is not None:
            add_checkpoint_metrics(record, checkpoint_seconds)
            if self.run is not None:
                self.run.summary.update(
                    {
                        "checkpoint_file": checkpoint_path.name,
                        "checkpoint_update": update,
                    }
                )
        if checkpoint_failed:
            record["events/checkpoint_failed"] = 1
        self._write(record)

    def finish(self, updates: int, exit_code: int) -> None:
        if self.rank != 0:
            return
        try:
            summary: dict[str, Any] = {"exit_code": exit_code}
            if exit_code == 0:
                final = build_final_summary(
                    updates=updates,
                    tokens_per_step=self.tokens_per_step,
                    parameter_count=self.parameter_count,
                    elapsed_seconds=self.elapsed_seconds(),
                    validation_loss=self.last_validation_loss,
                    validation_hilbert=self.last_validation_hilbert,
                )
                summary.update(final)
                if self.run is not None:
                    self.run.summary.update(final)
            self._close_metrics()
            with (self.directory / "summary.json").open("x") as summary_file:
                json.dump(summary, summary_file, indent=2, allow_nan=False)
                summary_file.write("\n")
        except Exception:
            self._finish_wandb_after_error()
            raise
        else:
            if self.run is not None:
                self.run.finish(exit_code=exit_code)
        finally:
            self._close_metrics()
