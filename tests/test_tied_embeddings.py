"""One matrix as input embedding and LM head, trained by the LM-head optimizer."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from hilbert_rownorm.cli import build_parser
from hilbert_rownorm.config import ModelConfig, model_preset
from hilbert_rownorm.head_optimizers import HeadAdamW, RowNorm
from hilbert_rownorm.model import TransformerLM
from hilbert_rownorm.muon import Muon
from hilbert_rownorm.optimizer_factory import build_optimizers
from hilbert_rownorm.optimizer_recipes import resolve_optimizer_recipe


def tiny_config(**changes: object) -> ModelConfig:
    values = dict(dim=32, n_layers=2, head_dim=8, vocab_size=101, max_seq_len=16)
    values.update(changes)
    return ModelConfig(**values)  # type: ignore[arg-type]


def test_tied_model_shares_one_matrix_and_counts_it_once() -> None:
    config = tiny_config(tie_embeddings=True)
    model = TransformerLM(config)

    assert model.lm_head.weight is model.embed.weight
    assert model.num_parameters() == config.parameter_count
    assert config.parameter_count == tiny_config().parameter_count - 101 * 32
    assert ModelConfig(dim=32, head_dim=8).tie_embeddings is False


def test_tied_preset_parameter_count() -> None:
    untied = model_preset("190m")
    tied = ModelConfig(dim=untied.dim, tie_embeddings=True)
    assert tied.parameter_count == untied.parameter_count - 50_257 * 512 == 159_949_312


def test_tie_embeddings_must_be_a_bool() -> None:
    with pytest.raises(TypeError, match="tie_embeddings"):
        tiny_config(tie_embeddings=1)


def test_tied_recipe_drops_the_input_embedding_group() -> None:
    recipe = resolve_optimizer_recipe("190m", "muon", "rownorm", tie_embeddings=True)
    assert set(recipe.config["auxiliary_adamw"]["groups"]) == {"lm_head"}
    assert recipe.identifier == "sweep:190m:muon:rownorm"

    adamw = resolve_optimizer_recipe("190m", "adamw", "adamw", tie_embeddings=True)
    assert set(adamw.config["groups"]) == {"backbone", "lm_head"}

    untied = resolve_optimizer_recipe("190m", "muon", "rownorm")
    assert "input_embedding" in untied.config["auxiliary_adamw"]["groups"]
    assert untied.identifier == "paper:190m:muon:rownorm"


@pytest.mark.parametrize(("head", "head_type"), [("rownorm", RowNorm), ("adamw", HeadAdamW)])
def test_head_optimizer_owns_the_shared_matrix(head: str, head_type: type) -> None:
    model = TransformerLM(tiny_config(tie_embeddings=True))
    recipe = resolve_optimizer_recipe("190m", "muon", head, tie_embeddings=True)
    optimizers = build_optimizers(model, "muon", recipe.config)

    assert [type(optimizer) for optimizer in optimizers] == [Muon, head_type]
    owned = [p for optimizer in optimizers for g in optimizer.param_groups for p in g["params"]]
    assert sum(p is model.embed.weight for p in owned) == 1
    assert {id(p) for p in owned} == {id(p) for p in model.parameters()}


def test_adamw_backbone_with_tied_embeddings() -> None:
    model = TransformerLM(tiny_config(tie_embeddings=True))
    recipe = resolve_optimizer_recipe("190m", "adamw", "adamw", tie_embeddings=True)
    backbone, head = build_optimizers(model, "adamw", recipe.config)

    assert [group["role"] for group in backbone.param_groups] == ["backbone"]
    assert head.param_groups[0]["params"] == [model.embed.weight]


def test_tied_model_rejects_an_input_embedding_group() -> None:
    model = TransformerLM(tiny_config(tie_embeddings=True))
    recipe = resolve_optimizer_recipe("190m", "muon", "rownorm")
    with pytest.raises(ValueError, match=r"exactly \['lm_head'\]"):
        build_optimizers(model, "muon", recipe.config)


def test_sharing_without_the_config_flag_is_still_rejected() -> None:
    model = TransformerLM(tiny_config())
    model.lm_head.weight = model.embed.weight
    recipe = resolve_optimizer_recipe("190m", "muon", "rownorm")
    with pytest.raises(ValueError, match="overlap"):
        build_optimizers(model, "muon", recipe.config)


def test_rownorm_step_uses_both_roles_gradients_and_bounds_every_row() -> None:
    torch.manual_seed(0)
    model = TransformerLM(tiny_config(tie_embeddings=True))
    recipe = resolve_optimizer_recipe(
        "190m", "muon", "rownorm", tie_embeddings=True, head_overrides={"beta": 0.0}
    )
    optimizers = build_optimizers(model, "muon", recipe.config)
    shared = model.embed.weight
    tokens = torch.randint(101, (2, 9))
    logits = model(tokens[:, :-1])
    nn.functional.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten()).backward()

    # The shared gradient is the head gradient plus the embedding gradient.
    head_only = nn.functional.linear(
        model.out_norm(model.forward_features(tokens[:, :-1])).detach(), shared
    )
    shared_grad = shared.grad.clone()
    shared.grad = None
    nn.functional.cross_entropy(head_only.flatten(0, 1), tokens[:, 1:].flatten()).backward()
    assert not torch.allclose(shared.grad, shared_grad)
    shared.grad = shared_grad

    before = shared.detach().clone()
    head = optimizers[-1]
    head.step()
    step = shared.detach() - before
    lr = head.param_groups[0]["lr"]
    torch.testing.assert_close(
        torch.linalg.vector_norm(step, dim=1), torch.full((101,), lr), rtol=1e-4, atol=0
    )
    torch.testing.assert_close(head.lm_head_step(), step, rtol=1e-4, atol=1e-7)


def test_cli_flag() -> None:
    required = [
        "--model", "190m", "--optimizer", "muon", "--lm-head-optimizer", "rownorm",
        "--data", "d", "--output", "o", "--micro-batch", "1", "--global-batch", "1",
        "--tokens-per-parameter", "1", "--seed", "0", "--warmup-fraction", "0.1",
        "--min-lr-ratio", "0.1", "--max-gradient-norm", "1", "--log-every", "1",
        "--eval-every", "1", "--eval-tokens", "1", "--save-every", "0",
    ]
    parser = build_parser()
    assert parser.parse_args(required).tie_embeddings is False
    assert parser.parse_args([*required, "--tie-embeddings"]).tie_embeddings is True


def test_state_dict_round_trip_keeps_the_matrix_shared() -> None:
    torch.manual_seed(1)
    source = TransformerLM(tiny_config(tie_embeddings=True))
    target = TransformerLM(tiny_config(tie_embeddings=True))
    target.load_state_dict(source.state_dict(), strict=True)

    assert target.lm_head.weight is target.embed.weight
    torch.testing.assert_close(target.embed.weight, source.embed.weight)


def test_train_tokens_matches_the_untied_380m_budget_exactly() -> None:
    from argparse import Namespace

    from hilbert_rownorm.run_plan import build_run_plan, validate_arguments

    untied = model_preset("380m")
    tied = ModelConfig(dim=untied.dim, tie_embeddings=True, qk_norm=False)
    common = dict(
        global_batch=256, micro_batch=16, warmup_fraction=0.1, min_lr_ratio=0.1,
        max_gradient_norm=1.0, eval_tokens=8, max_steps=None, optimizer="muon",
        lm_head_optimizer="rownorm",
    )
    reference = build_run_plan(Namespace(**common, tokens_per_parameter=20), untied, 8)
    args = Namespace(**common, tokens_per_parameter=None, train_tokens=reference.target_tokens)
    validate_arguments(args, 8)
    plan = build_run_plan(args, tied, 8)

    assert plan.run_steps == reference.run_steps == 14_464
    assert plan.target_tokens == reference.target_tokens


def test_token_budget_needs_exactly_one_source() -> None:
    required = [
        "--model", "380m", "--optimizer", "muon", "--lm-head-optimizer", "rownorm",
        "--data", "d", "--output", "o", "--micro-batch", "1", "--global-batch", "1",
        "--seed", "0", "--warmup-fraction", "0.1", "--min-lr-ratio", "0.1",
        "--max-gradient-norm", "1", "--log-every", "1", "--eval-every", "1",
        "--eval-tokens", "1", "--save-every", "0",
    ]
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(required)
    with pytest.raises(SystemExit):
        parser.parse_args([*required, "--tokens-per-parameter", "20", "--train-tokens", "5"])
    args = parser.parse_args([*required, "--train-tokens", "7583301632"])
    assert (args.tokens_per_parameter, args.train_tokens) == (None, 7_583_301_632)
