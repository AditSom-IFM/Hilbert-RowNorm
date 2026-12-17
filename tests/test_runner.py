from __future__ import annotations

from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import hilbert_rownorm.runner as runner
from hilbert_rownorm.cli import build_parser
from hilbert_rownorm.config import ModelConfig
from hilbert_rownorm.optimizer_recipes import OptimizerRecipe
from hilbert_rownorm.run_plan import RunPlan


def _config() -> ModelConfig:
    return ModelConfig(
        dim=4,
        n_layers=1,
        head_dim=2,
        vocab_size=8,
        max_seq_len=16,
    )


def _plan(run_steps: int = 1) -> RunPlan:
    return RunPlan(
        accumulation_steps=1,
        tokens_per_step=16,
        target_tokens=160,
        schedule_steps=10,
        run_steps=run_steps,
        warmup_steps=2,
    )


def test_prepare_run_preserves_deterministic_construction_order(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    events: list[object] = []
    config = _config()
    plan = _plan(run_steps=10)
    base_model = SimpleNamespace(config=config)
    wrapped_model = object()
    optimizers = [object()]
    geometry = object()
    args = Namespace(
        model="tiny",
        seed=17,
        gradient_checkpointing=True,
        optimizer="adamw",
        lm_head_optimizer="adamw",
        micro_batch=2,
        data=tmp_path / "data",
        eval_tokens=100,
        output=tmp_path / "run",
        exact_head_diameter_every_log=True,
        exact_head_diameter_block_rows=64,
        hilbert_step_probe_tokens=128,
        log_every=10,
    )

    monkeypatch.setattr(
        runner,
        "validate_arguments",
        lambda received, world_size: events.append(("validate", world_size)),
    )
    monkeypatch.setattr(
        runner,
        "model_preset",
        lambda name: events.append(("preset", name)) or config,
    )
    monkeypatch.setattr(
        runner,
        "build_run_plan",
        lambda received, received_config, world_size: (
            events.append(("plan", world_size)) or plan
        ),
    )
    monkeypatch.setattr(
        runner.torch,
        "manual_seed",
        lambda seed: events.append(("seed", seed)),
    )
    monkeypatch.setattr(
        runner,
        "TransformerLM",
        lambda received_config, **kwargs: (
            events.append(("model", received_config, kwargs)) or base_model
        ),
    )
    optimizer_config = {"recipe": "test"}
    optimizer_recipe = OptimizerRecipe("adamw-backbone:tiny:adamw:adamw", optimizer_config)
    monkeypatch.setattr(
        runner,
        "resolve_optimizer_recipe",
        lambda model, backbone, head, **kwargs: (
            events.append(("optimizer_recipe", model, backbone, head, kwargs))
            or optimizer_recipe
        ),
    )
    monkeypatch.setattr(
        runner,
        "build_optimizers",
        lambda model, name, recipe: (
            events.append(("optimizers", model, name, recipe)) or optimizers
        ),
    )
    monkeypatch.setattr(
        runner,
        "HeadGeometry",
        lambda received, **kwargs: (
            events.append(("geometry", received, kwargs)) or geometry
        ),
    )
    monkeypatch.setattr(
        runner,
        "DDP",
        lambda model, **kwargs: events.append(("ddp", model, kwargs)) or wrapped_model,
    )

    def broadcast_output_status(values, *, src, device) -> None:
        assert values == [None]
        assert src == 0
        assert device == torch.device("cpu")
        assert args.output.is_dir()

    monkeypatch.setattr(runner.dist, "broadcast_object_list", broadcast_output_status)

    class FakeLoader:
        shards = ("shard",)
        global_tokens_per_batch = 32

        def __init__(self, root, pattern, **kwargs) -> None:
            self.pattern = pattern
            events.append(("loader", pattern, kwargs))

        def identity(self) -> str:
            return f"identity of {self.pattern}"

    monkeypatch.setattr(runner, "FineWebBatchLoader", FakeLoader)
    monkeypatch.setattr(
        runner,
        "evaluation_batches",
        lambda requested, size: (
            events.append(("evaluation_batches", requested, size)) or (3, 96)
        ),
    )
    def build_run_config(*values, **kwargs):
        assert kwargs == {"compute_dtype": None}
        events.append("run_config")
        return {"purpose": "test"}

    monkeypatch.setattr(runner, "build_run_config", build_run_config)

    prepared = runner.prepare_run(
        args,
        rank=0,
        world_size=2,
        device=torch.device("cpu"),
    )

    assert [event[0] if isinstance(event, tuple) else event for event in events] == [
        "validate",
        "preset",
        "plan",
        "seed",
        "model",
        "optimizer_recipe",
        "optimizers",
        "geometry",
        "ddp",
        "loader",
        "loader",
        "evaluation_batches",
        "run_config",
    ]
    assert events[3] == ("seed", 17)
    assert events[4] == (
        "model",
        config,
        {
            "device": torch.device("cpu"),
            "compute_dtype": None,
            "gradient_checkpointing": True,
        },
    )
    assert events[5] == (
        "optimizer_recipe",
        "tiny",
        "adamw",
        "adamw",
        {
            "head_overrides": {},
            "attention_qk": "muon",
            "attention_qk_overrides": {},
            "qk_norm": True,
            "tie_embeddings": False,
            "attn_gate": False,
            "mlp_activation": "silu",
            "sigmoid_head": False,
            "head_bias_lr": None,
            "lm_head_rownorm_centering": "none",
            "gate_matrices": None,
            "gate_options": {},
        },
    )
    assert events[6] == ("optimizers", base_model, "adamw", optimizer_config)
    assert events[7] == (
        "geometry",
        optimizers,
        {
            "rank": 0,
            "total_updates": 10,
            "exact_diameter_every_log": True,
            "log_every": 10,
            "diameter_block_rows": 64,
            "hilbert_probe_tokens": 128,
        },
    )
    assert events[8] == (
        "ddp",
        base_model,
        {"device_ids": None, "broadcast_buffers": False},
    )
    assert events[9] == (
        "loader",
        "fineweb_train_*.bin",
        {
            "gradient_accumulation_steps": 1,
            "seed": 17,
            "batch_size": 2,
            "sequence_length": 16,
            "rank": 0,
            "world_size": 2,
        },
    )
    assert events[10] == (
        "loader",
        "fineweb_val_*.bin",
        {
            "shuffle": False,
            "batch_size": 2,
            "sequence_length": 16,
            "rank": 0,
            "world_size": 2,
        },
    )
    assert events[11] == ("evaluation_batches", 100, 32)
    assert prepared.model is base_model
    assert prepared.train_model is wrapped_model
    assert prepared.optimizers is optimizers
    assert prepared.head_geometry is geometry
    assert prepared.run_config == {"purpose": "test"}
    assert prepared.fingerprint == {
        "purpose": "test",
        "train_data_identity": "identity of fineweb_train_*.bin",
        "validation_data_identity": "identity of fineweb_val_*.bin",
    }
    assert prepared.resume is None
    assert prepared.start_update == 0
    assert not prepared.already_complete


def test_prepare_run_rejects_the_final_parsed_output_before_allocating_resources(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    existing = tmp_path / "existing"
    existing.mkdir()
    checkpoint = existing / "final.pt"
    checkpoint.write_bytes(b"previous run")
    arguments = {
        "model": "190M",
        "optimizer": "adamw",
        "lm-head-optimizer": "adamw",
        "data": str(tmp_path / "data"),
        "output": str(tmp_path / "unused"),
        "micro-batch": "1",
        "global-batch": "1",
        "tokens-per-parameter": "1",
        "seed": "0",
        "warmup-fraction": "0.1",
        "min-lr-ratio": "0.1",
        "max-gradient-norm": "1",
        "log-every": "1",
        "eval-every": "1",
        "eval-tokens": "32",
        "save-every": "0",
    }
    argv = [argument for name, value in arguments.items() for argument in (f"--{name}", value)]
    args = build_parser().parse_args([*argv, "--output", str(existing)])
    monkeypatch.setattr(runner, "model_preset", lambda name: _config())

    def allocate(*values, **kwargs):
        pytest.fail("resource allocation ran before checking the output directory")

    monkeypatch.setattr(runner.torch, "manual_seed", allocate)
    monkeypatch.setattr(runner, "TransformerLM", allocate)

    with pytest.raises(RuntimeError, match="choose an unused, writable --output"):
        runner.prepare_run(args, 0, 1, torch.device("cpu"))

    assert checkpoint.read_bytes() == b"previous run"
    assert not (tmp_path / "unused").exists()


@pytest.mark.parametrize("failure_kind", ["existing", "permission"])
def test_output_creation_failure_reaches_every_rank_before_resource_allocation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    failure_kind: str,
) -> None:
    args = Namespace(output=tmp_path)
    monkeypatch.setattr(runner, "validate_arguments", lambda *values: None)
    monkeypatch.setattr(runner, "model_preset", lambda *values: _config())
    monkeypatch.setattr(runner, "build_run_plan", lambda *values: _plan())
    args.model = "tiny"

    if failure_kind == "permission":
        def deny_creation(*values, **kwargs):
            raise PermissionError("directory is not writable")

        monkeypatch.setattr(Path, "mkdir", deny_creation)

    def allocate(*values, **kwargs):
        pytest.fail("resource allocation ran after output creation failed")

    monkeypatch.setattr(runner.torch, "manual_seed", allocate)
    broadcasts: list[str | None] = []
    rank_zero_status: list[str | None] = []
    for rank in (0, 1):
        def broadcast(values, *, src, device, rank=rank):
            assert src == 0
            assert device == torch.device("cpu")
            if rank == 0:
                rank_zero_status[:] = values
            else:
                assert values == [None]
                values[:] = rank_zero_status
            broadcasts.append(values[0])

        monkeypatch.setattr(runner.dist, "broadcast_object_list", broadcast)

        with pytest.raises(RuntimeError, match="cannot create fresh output directory"):
            runner.prepare_run(args, rank, 2, torch.device("cpu"))

    assert len(broadcasts) == 2
    assert broadcasts[0] == broadcasts[1]
    assert broadcasts[0] is not None


@pytest.mark.parametrize("tracking_active", [True, False])
def test_final_update_collects_all_retained_outputs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    tracking_active: bool,
) -> None:
    events: list[object] = []
    head_step = torch.ones(8, 4)
    base_model = object()
    wrapped_model = object()
    train_loader = object()
    val_loader = object()

    class FakeGeometry:
        def exact_diameter_due(self, update: int) -> bool:
            events.append(("diameter_due", update))
            return True

        def exact_diameter(self, enabled: bool) -> float | None:
            events.append(("diameter", enabled))
            return 0.25 if enabled else None

        def optimizer_step(self, enabled: bool) -> torch.Tensor | None:
            events.append(("head_step", enabled))
            return head_step if enabled else None

    class FakeTracker:
        active = tracking_active

        def add(self, loss: torch.Tensor, norm: torch.Tensor) -> None:
            events.append(("tracker_add", loss.item(), norm.item()))

        def report(self, update: int, scale: float, **kwargs) -> None:
            events.append(("tracker_report", update, scale, kwargs))

        def checkpoint_state(self) -> dict[str, object]:
            return {"tracker": "state"}

    args = Namespace(
        log_every=100,
        min_lr_ratio=0.1,
        max_gradient_norm=1.0,
        no_gradient_clipping=False,
        eval_every=100,
        hilbert_step_probe_tokens=8,
        save_every=100,
        keep_checkpoints=3,
        output=tmp_path / "run",
    )
    run = runner.PreparedRun(
        args=args,
        rank=0,
        world_size=1,
        device=torch.device("cpu"),
        config=_config(),
        plan=_plan(),
        model=base_model,  # type: ignore[arg-type]
        train_model=wrapped_model,  # type: ignore[arg-type]
        optimizers=[],
        head_geometry=FakeGeometry(),  # type: ignore[arg-type]
        train_loader=train_loader,  # type: ignore[arg-type]
        val_loader=val_loader,  # type: ignore[arg-type]
        val_batches=3,
        actual_val_tokens=96,
        device_name="CPU",
        run_config={},
        fingerprint={"fingerprint": 1},
    )
    tracker = FakeTracker()

    monkeypatch.setattr(
        runner,
        "schedule_scale",
        lambda *values: events.append(("schedule", values)) or 0.5,
    )
    def train_step(model, optimizers, loader, **kwargs):
        assert model is wrapped_model
        assert optimizers is run.optimizers
        assert loader is train_loader
        assert kwargs == {
            "accumulation_steps": 1,
            "lr_scale": 0.5,
            "max_gradient_norm": 1.0,
            "device": torch.device("cpu"),
            "autocast_dtype": None,
            "gradient_clipping": True,
            "sigmoid_head": False,
        }
        events.append("train_step")
        return torch.tensor(2.0), torch.tensor(3.0)

    monkeypatch.setattr(runner, "train_step", train_step)

    def evaluate(model, loader, *values, **kwargs):
        assert model is wrapped_model
        assert loader is val_loader
        assert values == (3, torch.device("cpu"), None)
        assert kwargs["head_step"] is head_step
        assert kwargs["hilbert_probe_tokens"] == 8
        assert kwargs["sigmoid_head"] is False
        assert kwargs["gate_kinds"] == ()
        events.append("evaluate")
        return 4.0, "hilbert-rms", {}

    monkeypatch.setattr(runner, "evaluate", evaluate)
    saved = tmp_path / "run" / "checkpoints" / "update-00000001.pt"

    def save_checkpoint(output, **kwargs):
        assert output == args.output
        assert kwargs == {
            "update": 1,
            "model": base_model,
            "optimizers": run.optimizers,
            "train_loader": train_loader,
            "fingerprint": {"fingerprint": 1},
            "tracker_state": {"tracker": "state"},
            "args": args,
            "keep": 3,
            "rank": 0,
            "world_size": 1,
            "device": torch.device("cpu"),
        }
        events.append("checkpoint")
        return saved

    monkeypatch.setattr(runner, "save_checkpoint", save_checkpoint)
    clock = iter((10.0, 12.0, 20.0, 23.0))
    monkeypatch.setattr(runner.time, "perf_counter", lambda: next(clock))

    runner.execute_updates(run, tracker)  # type: ignore[arg-type]

    names = [event[0] if isinstance(event, tuple) else event for event in events]
    assert names == [
        "schedule",
        "train_step",
        "tracker_add",
        "diameter_due",
        "diameter",
        "head_step",
        "evaluate",
        "tracker_report",
        "checkpoint",
        "tracker_report",
    ]
    report = events[-3]
    assert isinstance(report, tuple)
    assert report[1:3] == (1, 0.5)
    assert report[3] == {
        "log_train": True,
        "head_diameter": 0.25,
        "validation_loss": 4.0,
        "validation_hilbert": "hilbert-rms",
        "validation_seconds": 2.0,
        "validation_extra": None,
    }
    checkpoint_report = events[-1]
    assert isinstance(checkpoint_report, tuple)
    assert checkpoint_report[1:3] == (1, 0.5)
    assert checkpoint_report[3] == {
        "log_train": False,
        "checkpoint_path": saved,
        "checkpoint_seconds": 3.0,
        "checkpoint_failed": False,
    }


def test_run_pretraining_finishes_success_before_destroy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[object] = []
    prepared = SimpleNamespace(plan=SimpleNamespace(run_steps=3), already_complete=False)

    class FakeTracker:
        def finish(self, updates: int, exit_code: int) -> None:
            events.append(("finish", updates, exit_code))

    monkeypatch.setattr(
        runner,
        "prepare_run",
        lambda *values: events.append("prepare") or prepared,
    )
    monkeypatch.setattr(
        runner,
        "start_tracker",
        lambda run: events.append("start_tracker") or FakeTracker(),
    )
    monkeypatch.setattr(
        runner,
        "print_run_summary",
        lambda run: events.append("summary"),
    )
    monkeypatch.setattr(
        runner,
        "execute_updates",
        lambda run, tracker: events.append("execute"),
    )
    monkeypatch.setattr(runner.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(
        runner.dist,
        "destroy_process_group",
        lambda: events.append("destroy"),
    )

    runner.run_pretraining(Namespace(), 0, 1, torch.device("cpu"))

    assert events == [
        "prepare",
        "start_tracker",
        "summary",
        "execute",
        ("finish", 3, 0),
        "destroy",
    ]


def test_run_pretraining_reports_failure_before_destroy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[object] = []
    prepared = SimpleNamespace(plan=SimpleNamespace(run_steps=3), already_complete=False)

    class FakeTracker:
        def finish(self, updates: int, exit_code: int) -> None:
            events.append(("finish", updates, exit_code))

    monkeypatch.setattr(runner, "prepare_run", lambda *values: prepared)
    monkeypatch.setattr(runner, "start_tracker", lambda run: FakeTracker())
    monkeypatch.setattr(runner, "print_run_summary", lambda run: None)

    def fail(run, tracker) -> None:
        events.append("execute")
        raise RuntimeError("sentinel failure")

    monkeypatch.setattr(runner, "execute_updates", fail)
    monkeypatch.setattr(runner.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(
        runner.dist,
        "destroy_process_group",
        lambda: events.append("destroy"),
    )

    with pytest.raises(RuntimeError, match="sentinel failure"):
        runner.run_pretraining(Namespace(), 0, 1, torch.device("cpu"))

    assert events == ["execute", ("finish", 0, 1), "destroy"]


@pytest.mark.parametrize("fail_training", [False, True])
def test_tracking_shutdown_failure_preserves_training_error_and_always_destroys(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    fail_training: bool,
) -> None:
    events: list[object] = []
    prepared = SimpleNamespace(plan=SimpleNamespace(run_steps=3), already_complete=False)
    training_error = ValueError("training failed")
    finish_error = RuntimeError("tracking shutdown failed")

    class FakeTracker:
        def finish(self, updates: int, exit_code: int) -> None:
            events.append(("finish", updates, exit_code))
            raise finish_error

    def execute(run, tracker):
        if fail_training:
            raise training_error

    monkeypatch.setattr(runner, "prepare_run", lambda *values: prepared)
    monkeypatch.setattr(runner, "start_tracker", lambda run: FakeTracker())
    monkeypatch.setattr(runner, "print_run_summary", lambda run: None)
    monkeypatch.setattr(runner, "execute_updates", execute)
    monkeypatch.setattr(runner.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(runner.dist, "destroy_process_group", lambda: events.append("destroy"))

    expected = training_error if fail_training else finish_error
    with pytest.raises(type(expected)) as caught:
        runner.run_pretraining(Namespace(), 0, 1, torch.device("cpu"))

    assert caught.value is expected
    assert events == [("finish", 0 if fail_training else 3, int(fail_training)), "destroy"]
    if fail_training:
        assert "Tracking shutdown failed while handling the run failure" in caplog.text
        assert "RuntimeError: tracking shutdown failed" in caplog.text
