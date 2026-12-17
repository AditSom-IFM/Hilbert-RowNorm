"""Exercise the real runner, optimizers, loader, and local diagnostics together."""

import json
import math
import sys

import numpy as np
import pytest
import torch

import hilbert_rownorm.runner as runner
from hilbert_rownorm.cli import build_parser
from hilbert_rownorm.config import ModelConfig
from hilbert_rownorm.data import FINEWEB_MAGIC, FINEWEB_VERSION, HEADER_INTS

COMPOSITIONAL_SWEEP = [
    "--no-qk-norm",
    "--attention-qk-optimizer",
    "compositional",
    "--lm-head-beta",
    "0.9",
]


MUON_QK_SWEEP = [
    "--no-qk-norm",
    "--qk-lr",
    "4e-3",
    "--qk-momentum",
    "0.9",
    "--qk-weight-decay",
    "0",
]


@pytest.mark.parametrize(
    ("head", "extra"),
    [
        ("adamw", []),
        ("rownorm", []),
        ("rownorm", COMPOSITIONAL_SWEEP),
        ("rownorm", MUON_QK_SWEEP),
        ("rownorm", ["--tie-embeddings"]),
    ],
    ids=[
        "adamw",
        "rownorm",
        "rownorm-compositional-sweep",
        "rownorm-muon-qk-sweep",
        "rownorm-tied-embeddings",
    ],
)
def test_real_cpu_run_writes_three_curves_without_wandb(tmp_path, monkeypatch, head, extra):
    config, output, records = run_tiny(tmp_path, monkeypatch, head, extra)
    summary = json.loads((output / "summary.json").read_text())
    assert summary["exit_code"] == 0
    assert summary["final_update"] == 2
    assert summary["final_validation_loss"] == records[-1]["validation/loss"]
    metadata = json.loads((output / "config.json").read_text())
    assert metadata["diameter_algorithm"] == "centered_cdist_v2"
    assert metadata["precision_details"]["autocast"] is None
    assert not (output / "wandb").exists()
    roles = [group["role"] for group in metadata["optimizer_groups"]]
    if "--tie-embeddings" in extra:
        assert metadata["model_config"]["tie_embeddings"] is True
        assert metadata["parameter_count"] == config.parameter_count - 31 * 16
        assert roles == ["backbone", "lm_head"]
        assert metadata["optimizer_recipe_id"] == "sweep:190m:muon:rownorm"
    elif extra:
        assert metadata["model_config"]["qk_norm"] is False
        assert roles == ["backbone", "attention_qk", "input_embedding", "lm_head"]
        assert metadata["optimizer_recipe_id"] == "sweep:190m:muon:rownorm"
    else:
        assert metadata["model_config"]["qk_norm"] is True
        assert roles == ["backbone", "input_embedding", "lm_head"]
        assert metadata["optimizer_recipe_id"] == f"paper:190m:muon:{head}"
    # Optional-feature validation metrics appear only when their flags are set.
    assert not [key for key in records[-1] if key.endswith(("_gate/mean", "/total_mass"))]


# Each opt-in flag: (LM-head optimizer, flags, optimizer roles, extra validation keys).
OPT_IN_FEATURES = {
    "attention-gate": (
        "rownorm",
        ["--attn-gate"],
        ["backbone", "input_embedding", "lm_head"],
        ["validation/attention_gate/mean"],
    ),
    "sigmoid-mlp": (
        "adamw",
        ["--mlp-activation", "sigmoid"],
        ["backbone", "input_embedding", "lm_head"],
        ["validation/mlp_gate/mean"],
    ),
    "sigmoid-head-adamw": (
        "adamw",
        ["--sigmoid-head"],
        ["backbone", "input_embedding", "lm_head", "lm_head_bias"],
        ["validation/sigmoid_head/bce_loss", "validation/sigmoid_head/total_mass"],
    ),
    "sigmoid-head-rownorm-compositional": (
        "rownorm",
        [*COMPOSITIONAL_SWEEP, "--sigmoid-head", "--sigmoid-head-bias-init", "zero"],
        ["backbone", "attention_qk", "input_embedding", "lm_head", "lm_head_bias"],
        ["validation/sigmoid_head/bce_loss", "validation/sigmoid_head/total_mass"],
    ),
    "sigmoid-head-tied": (
        "rownorm",
        ["--sigmoid-head", "--tie-embeddings", "--head-bias-lr", "1e-3"],
        ["backbone", "lm_head", "lm_head_bias"],
        ["validation/sigmoid_head/bce_loss", "validation/sigmoid_head/total_mass"],
    ),
    "centered-rownorm": (
        "rownorm",
        ["--lm-head-rownorm-centering", "projected"],
        ["backbone", "input_embedding", "lm_head"],
        [],
    ),
    "attention-gate-rownorm-group": (
        "rownorm",
        ["--attn-gate", "--gate-matrices", "attention", "--gate-lr", "4e-3"],
        ["backbone", "gate", "input_embedding", "lm_head"],
        ["validation/attention_gate/mean"],
    ),
    "mlp-gate-adamw-group": (
        "adamw",
        [
            "--mlp-activation",
            "sigmoid",
            *MUON_QK_SWEEP,
            "--gate-matrices",
            "mlp",
            "--gate-optimizer",
            "adamw",
            "--gate-lr",
            "3e-3",
        ],
        ["backbone", "attention_qk", "gate", "input_embedding", "lm_head"],
        ["validation/mlp_gate/mean"],
    ),
}


@pytest.mark.parametrize("feature", list(OPT_IN_FEATURES))
def test_real_cpu_run_with_an_opt_in_feature(tmp_path, monkeypatch, feature):
    head, extra, roles, validation_keys = OPT_IN_FEATURES[feature]
    _, output, records = run_tiny(tmp_path, monkeypatch, head, extra)

    metadata = json.loads((output / "config.json").read_text())
    assert [group["role"] for group in metadata["optimizer_groups"]] == roles
    assert metadata["optimizer_recipe_id"] == f"sweep:190m:muon:{head}"
    assert json.loads((output / "summary.json").read_text())["exit_code"] == 0
    for record in records:
        assert math.isfinite(record["validation/loss"])
        for key in validation_keys:
            assert math.isfinite(record[key]) and record[key] > 0
            if key.endswith("_gate/mean"):
                assert record[key] < 1
        for role in roles:
            assert f"optimizer/lr_{role}" in record
    # The scheduled learning rate starts at zero and then rises for every group.
    for role in roles:
        assert records[0][f"optimizer/lr_{role}"] == 0
        assert records[1][f"optimizer/lr_{role}"] > 0


def run_tiny(tmp_path, monkeypatch, head, extra):
    """Run two real CPU updates of a tiny model and return its metrics records."""

    # Only shrink the architecture; retain the actual selected optimizer recipe.
    config = ModelConfig(dim=16, n_layers=1, head_dim=8, vocab_size=31, max_seq_len=8)
    monkeypatch.setattr(runner, "model_preset", lambda name: config)
    monkeypatch.setitem(sys.modules, "wandb", None)
    data = tmp_path / "data"
    data.mkdir()
    tokens = (np.arange(513) % config.vocab_size).astype("<u2")
    header = np.zeros(HEADER_INTS, dtype="<i4")
    header[:3] = FINEWEB_MAGIC, FINEWEB_VERSION, len(tokens)
    for split in ("train", "val"):
        with (data / f"fineweb_{split}_000000.bin").open("wb") as handle:
            header.tofile(handle)
            tokens.tofile(handle)

    output = tmp_path / "run"
    args = build_parser().parse_args(
        [
            "--model",
            "190m",
            "--optimizer",
            "muon",
            "--lm-head-optimizer",
            head,
            "--data",
            str(data),
            "--output",
            str(output),
            "--micro-batch",
            "2",
            "--global-batch",
            "4",
            "--tokens-per-parameter",
            "20",
            "--seed",
            "0",
            "--max-steps",
            "2",
            "--warmup-fraction",
            "0.1",
            "--min-lr-ratio",
            "0.1",
            "--max-gradient-norm",
            "1",
            "--log-every",
            "1",
            "--eval-every",
            "1",
            "--eval-tokens",
            "32",
            "--save-every",
            "0",
            "--wandb-mode",
            "disabled",
            "--exact-head-diameter-every-log",
            "--exact-head-diameter-block-rows",
            "8",
            "--hilbert-step-probe-tokens",
            "16",
            *extra,
        ]
    )
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        runner.run_pretraining(args, 0, 1, torch.device("cpu"))
    finally:
        torch.set_num_threads(threads)

    records = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    assert [record["progress/update"] for record in records] == [1, 2]
    for record in records:
        for key in (
            "validation/loss",
            "diagnostics/lm_head_step/diameter_exact",
            "validation/hilbert_step/rms",
        ):
            assert math.isfinite(record[key]) and record[key] >= 0
        assert record["validation/hilbert_step/tokens"] == 16
    # The existing zero-based warmup starts at LR zero; logging still records it.
    for key in ("diagnostics/lm_head_step/diameter_exact", "validation/hilbert_step/rms"):
        assert records[0][key] == 0
        assert records[1][key] > 0
    return config, output, records
