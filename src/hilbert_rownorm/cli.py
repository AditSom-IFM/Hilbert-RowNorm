"""Command-line arguments for the pretraining harness."""

from __future__ import annotations

import argparse
from pathlib import Path

DEFAULT_WANDB_PROJECT = "Hilbert-RowNorm-training"


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line interface without parsing process state."""

    parser = argparse.ArgumentParser(
        description="Single-node trainer for the final LM-head optimizer experiments.",
        allow_abbrev=False,
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--optimizer", choices=("adamw", "muon"), required=True)
    parser.add_argument(
        "--lm-head-optimizer", choices=("adamw", "rownorm"), required=True
    )
    sweep = parser.add_argument_group(
        "LM-head sweep overrides",
        "Replace single LM-head values from the selected recipe; any override "
        "marks the run's recipe identifier as a sweep.",
    )
    sweep.add_argument("--lm-head-lr", type=float)
    sweep.add_argument("--lm-head-betas", type=float, nargs=2, metavar=("BETA1", "BETA2"))
    sweep.add_argument("--lm-head-beta", type=float, help="RowNorm EMA coefficient")
    sweep.add_argument("--lm-head-weight-decay", type=float)
    parser.add_argument(
        "--tie-embeddings",
        action="store_true",
        help="share one matrix between the input embedding and the LM head; "
        "the LM-head optimizer trains it",
    )
    attention = parser.add_argument_group("attention")
    attention.add_argument(
        "--no-qk-norm", action="store_true", help="remove the per-head query/key RMSNorm"
    )
    attention.add_argument(
        "--attention-qk-optimizer", choices=("muon", "compositional"), default="muon"
    )
    attention.add_argument(
        "--qk-lr",
        type=float,
        help="query/key learning rate; any --qk-* value gives Q/K their own optimizer group",
    )
    attention.add_argument("--qk-momentum", type=float, help="query/key momentum")
    attention.add_argument("--qk-weight-decay", type=float, help="query/key weight decay")
    attention.add_argument("--cm-mp", type=float, help="Compositional Muon LR multiplier")
    attention.add_argument("--cm-whitening", choices=("isotropic", "full"))
    parser.add_argument("--exact-head-diameter-every-log", action="store_true")
    parser.add_argument("--exact-head-diameter-block-rows", type=int, default=4_096)
    parser.add_argument("--hilbert-step-probe-tokens", type=int, default=0)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--micro-batch", type=int, required=True)
    parser.add_argument("--global-batch", type=int, required=True)
    budget = parser.add_mutually_exclusive_group(required=True)
    budget.add_argument("--tokens-per-parameter", type=int)
    budget.add_argument(
        "--train-tokens",
        type=int,
        help="train on exactly this many tokens instead of a tokens-per-parameter budget, "
        "e.g. to match an untied run with a tied model",
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--max-steps",
        type=int,
        help="stop early without changing the full-run learning-rate schedule",
    )
    parser.add_argument("--warmup-fraction", type=float, required=True)
    parser.add_argument("--min-lr-ratio", type=float, required=True)
    parser.add_argument("--max-gradient-norm", type=float, required=True)
    parser.add_argument("--no-gradient-clipping", action="store_true")
    parser.add_argument("--log-every", type=int, required=True)
    parser.add_argument("--eval-every", type=int, required=True)
    parser.add_argument("--eval-tokens", type=int, required=True)
    parser.add_argument(
        "--save-every",
        type=int,
        required=True,
        help="write a resumable checkpoint every N updates and at the end; 0 disables",
    )
    parser.add_argument(
        "--keep-checkpoints",
        type=int,
        default=2,
        help="number of newest checkpoints to keep (default: 2)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue from the newest checkpoint in --output if there is one, "
        "otherwise start there; the output directory may already exist",
    )
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--wandb-project", default=DEFAULT_WANDB_PROJECT)
    parser.add_argument("--wandb-entity")
    parser.add_argument("--wandb-run-name")
    parser.add_argument(
        "--wandb-mode", choices=("online", "offline", "disabled"), default="online"
    )
    return parser
