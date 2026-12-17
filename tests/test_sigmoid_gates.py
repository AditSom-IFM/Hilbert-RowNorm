"""Opt-in sigmoid gates, the sigmoid LM head, centered RowNorm, and gate groups."""

from __future__ import annotations

import math
from argparse import Namespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import AdamW

import hilbert_rownorm.runner as runner
from hilbert_rownorm.checkpointing import fingerprint_differences
from hilbert_rownorm.cli import build_parser
from hilbert_rownorm.compositional_qk import CompositionalQK
from hilbert_rownorm.config import ModelConfig, model_preset
from hilbert_rownorm.head_geometry import HeadGeometry, HeadStepProvider
from hilbert_rownorm.head_optimizers import HeadAdamW, MatrixRowNorm, RowNorm
from hilbert_rownorm.model import Attention, Block, RotaryEmbedding, TransformerLM, apply_rotary
from hilbert_rownorm.muon import Muon
from hilbert_rownorm.optimizer_factory import build_optimizers, set_lr_scale
from hilbert_rownorm.optimizer_recipes import resolve_optimizer_recipe
from hilbert_rownorm.run_plan import validate_arguments
from hilbert_rownorm.tracking import optimizer_configuration
from hilbert_rownorm.training import evaluate, sigmoid_head_loss, train_step


def tiny_config(**changes: object) -> ModelConfig:
    values = dict(dim=16, n_layers=2, head_dim=8, vocab_size=11, max_seq_len=6)
    values.update(changes)
    return ModelConfig(**values)  # type: ignore[arg-type]


class Batches:
    def __init__(self, vocab_size: int, seed: int = 0) -> None:
        generator = torch.Generator().manual_seed(seed)
        self.inputs = torch.randint(vocab_size, (2, 6), generator=generator)
        self.targets = torch.randint(vocab_size, (2, 6), generator=generator)

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.inputs, self.targets

    def reset(self) -> None:
        pass


def owned(optimizers: list) -> list[nn.Parameter]:
    return [p for optimizer in optimizers for g in optimizer.param_groups for p in g["params"]]


def rms(value: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return value * torch.rsqrt(value.square().mean(-1, keepdim=True) + eps)


def reference_attention(attention: Attention, x: torch.Tensor, cos, sin) -> torch.Tensor:
    """Ungated causal attention written out with an explicit softmax."""

    batch, length, width = x.shape
    shape = (batch, length, attention.n_heads, attention.head_dim)
    q = rms(F.linear(x, attention.q.weight).view(shape))
    k = rms(F.linear(x, attention.k.weight).view(shape))
    q = apply_rotary(q, cos, sin).transpose(1, 2)
    k = apply_rotary(k, cos, sin).transpose(1, 2)
    v = F.linear(x, attention.v.weight).view(shape).transpose(1, 2)
    scores = q @ k.mT / math.sqrt(attention.head_dim)
    mask = torch.ones(length, length, dtype=torch.bool).triu(1)
    weights = scores.masked_fill(mask, float("-inf")).softmax(-1)
    return (weights @ v).transpose(1, 2).reshape(batch, length, width)


def reference_logits(model: TransformerLM, tokens: torch.Tensor) -> torch.Tensor:
    """The forward pass as it was before the opt-in flags, written out."""

    x = model.embed(tokens)
    cos, sin = model.rope(tokens.shape[1])
    for block in model.blocks:
        attention = block.attn
        h = rms(x)
        batch, length, width = h.shape
        shape = (batch, length, attention.n_heads, attention.head_dim)
        q = rms(attention.q(h).view(shape))
        k = rms(attention.k(h).view(shape))
        q = apply_rotary(q, cos, sin).transpose(1, 2)
        k = apply_rotary(k, cos, sin).transpose(1, 2)
        v = attention.v(h).view(shape).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + attention.out(y.transpose(1, 2).contiguous().view(batch, length, width))
        y = rms(x)
        x = x + block.down(F.silu(block.gate(y)) * block.up(y))
    return model.lm_head(rms(x))


# ---------------------------------------------------------------------------
# With every new flag off, nothing changes.


def test_default_flags_keep_the_original_parameters_and_forward_pass() -> None:
    config = tiny_config()
    assert (config.attn_gate, config.mlp_activation) == (False, "silu")
    assert (config.sigmoid_head, config.sigmoid_head_bias_init) == (False, "calibrated")
    torch.manual_seed(0)
    model = TransformerLM(config)

    block = ["attn.q", "attn.k", "attn.v", "attn.out", "gate", "up", "down"]
    assert [name for name, _ in model.named_parameters()] == [
        "embed.weight",
        *[f"blocks.{index}.{name}.weight" for index in range(2) for name in block],
        "lm_head.weight",
    ]
    assert list(model.state_dict()) == [name for name, _ in model.named_parameters()]
    assert config.parameter_count == 2 * 16 * 16**2 + 2 * 11 * 16 == model.num_parameters()
    assert model.lm_head_bias is None
    assert all(block.attn.gate is None for block in model.blocks)

    tokens = Batches(config.vocab_size).inputs
    with torch.no_grad():
        torch.testing.assert_close(model(tokens), reference_logits(model, tokens), rtol=0, atol=0)


@pytest.mark.parametrize(
    ("backbone", "head", "options"),
    [
        ("adamw", "adamw", {}),
        ("muon", "adamw", {}),
        ("muon", "rownorm", {}),
        ("muon", "rownorm", {"attention_qk": "compositional", "qk_norm": False}),
        ("muon", "rownorm", {"tie_embeddings": True}),
    ],
)
def test_default_flags_keep_recipes_and_optimizer_groups(backbone, head, options) -> None:
    recipe = resolve_optimizer_recipe("190m", backbone, head, **options)
    explicit = resolve_optimizer_recipe(
        "190m",
        backbone,
        head,
        **options,
        attn_gate=False,
        mlp_activation="silu",
        sigmoid_head=False,
        head_bias_lr=None,
        lm_head_rownorm_centering="none",
        gate_matrices=None,
        gate_options={},
    )
    assert explicit == recipe
    assert not {"lm_head_bias", "gate"} & set(recipe.config)
    head_config = (
        recipe.config["groups"]["lm_head"]
        if backbone == "adamw"
        else recipe.config["auxiliary_adamw"]["groups"]["lm_head"]
    )
    assert "centering" not in head_config

    config = tiny_config(
        qk_norm=options.get("qk_norm", True), tie_embeddings=options.get("tie_embeddings", False)
    )
    optimizers = build_optimizers(TransformerLM(config), backbone, recipe.config)
    roles = [group["role"] for optimizer in optimizers for group in optimizer.param_groups]
    assert "gate" not in roles and "lm_head_bias" not in roles
    rownorm = [optimizer for optimizer in optimizers if isinstance(optimizer, RowNorm)]
    for optimizer in rownorm:
        assert set(optimizer.param_groups[0]) == {
            "params",
            "lr",
            "base_lr",
            "role",
            "beta",
            "eps",
            "weight_decay",
            "bias_correction",
        }
    assert all("center" not in group for group in optimizer_configuration(optimizers))


def test_default_arguments_keep_the_model_preset() -> None:
    args = build_parser().parse_args(BASE_ARGUMENTS)
    assert runner.model_config(args) == model_preset("190m")
    assert runner.gate_options(args) == {}
    assert runner.gate_kinds(runner.model_config(args)) == ()


def test_a_checkpoint_from_before_the_new_flags_still_resumes() -> None:
    old_model = {"dim": 16, "qk_norm": True, "tie_embeddings": False}
    saved = {"model": "190m", "tie_embeddings": False, "model_config": old_model}
    new_settings = {
        "lm_head_rownorm_centering": "none",
        "sigmoid_head": False,
        "sigmoid_head_bias_init": "calibrated",
        "head_bias_lr": None,
        "mlp_activation": "silu",
        "attn_gate": False,
        "gate_matrices": None,
        "gate_optimizer": None,
        "gate_lr": None,
        "gate_weight_decay": None,
        "gate_momentum": None,
    }
    model_defaults = {
        "attn_gate": False,
        "mlp_activation": "silu",
        "sigmoid_head": False,
        "sigmoid_head_bias_init": "calibrated",
    }
    current = {**saved, **new_settings, "model_config": {**old_model, **model_defaults}}
    assert fingerprint_differences(saved, current) == []

    gated = {**current, "attn_gate": True, "model_config": {**current["model_config"]}}
    gated["model_config"]["attn_gate"] = True
    differences = fingerprint_differences(saved, gated)
    assert [line.split(":")[0] for line in differences] == ["attn_gate", "model_config"]


# ---------------------------------------------------------------------------
# Attention output gate.


def test_attention_gate_multiplies_each_channel_by_a_sigmoid_of_the_input() -> None:
    config = tiny_config(attn_gate=True)
    torch.manual_seed(1)
    attention = Attention(config, None, torch.float32)
    cos, sin = RotaryEmbedding(config, None)(6)
    x = torch.randn(2, 6, 16)

    with torch.no_grad():
        ungated = reference_attention(attention, x, cos, sin)
        gate = torch.sigmoid(x @ attention.gate.weight.T)
        expected = (ungated * gate) @ attention.out.weight.T
        torch.testing.assert_close(attention(x, cos, sin), expected, rtol=1e-5, atol=1e-6)

        # A zero gate weight halves every channel: sigmoid(0) = 1/2.
        attention.gate.weight.zero_()
        torch.testing.assert_close(
            attention(x, cos, sin), 0.5 * ungated @ attention.out.weight.T, rtol=1e-5, atol=1e-6
        )


def test_attention_gate_parameters_are_counted_and_initialized() -> None:
    config = tiny_config(dim=64, attn_gate=True)
    torch.manual_seed(2)
    model = TransformerLM(config)

    assert config.parameter_count == tiny_config(dim=64).parameter_count + 2 * 64**2
    assert model.num_parameters() == config.parameter_count
    for block in model.blocks:
        assert block.attn.gate.weight.shape == (64, 64)
        assert block.attn.gate.weight.std().item() == pytest.approx(0.02, rel=0.1)
        assert block.attn.gate.weight in set(model.hidden_parameters())


# ---------------------------------------------------------------------------
# MLP activation.


def test_sigmoid_mlp_activation_is_a_glu() -> None:
    config = tiny_config(mlp_activation="sigmoid")
    torch.manual_seed(3)
    block = Block(config, None, torch.float32)
    cos, sin = RotaryEmbedding(config, None)(6)
    x = torch.randn(2, 6, 16)

    with torch.no_grad():
        x_attn = x + block.attn(rms(x), cos, sin)
        y = rms(x_attn)
        expected = x_attn + block.down(torch.sigmoid(block.gate(y)) * block.up(y))
        torch.testing.assert_close(block(x, cos, sin), expected, rtol=0, atol=0)
    assert tiny_config(mlp_activation="sigmoid").parameter_count == tiny_config().parameter_count


def test_unknown_mlp_activation_is_rejected() -> None:
    with pytest.raises(ValueError, match="mlp_activation"):
        tiny_config(mlp_activation="gelu")


# ---------------------------------------------------------------------------
# Sigmoid LM head.


def test_sigmoid_head_loss_is_summed_binary_cross_entropy_per_token() -> None:
    torch.manual_seed(4)
    logits = torch.randn(2, 3, 7, requires_grad=True)
    targets = torch.randint(7, (2, 3))
    one_hot = F.one_hot(targets, 7).float()

    loss = sigmoid_head_loss(logits, targets)
    expected = F.binary_cross_entropy_with_logits(logits, one_hot, reduction="sum") / 6
    torch.testing.assert_close(loss, expected)
    (gradient,) = torch.autograd.grad(loss, logits)
    torch.testing.assert_close(gradient, (torch.sigmoid(logits) - one_hot).detach() / 6)


@pytest.mark.parametrize("accumulation_steps", [1, 2])
def test_training_with_a_sigmoid_head_minimizes_the_summed_bce(accumulation_steps: int) -> None:
    config = tiny_config(sigmoid_head=True)
    torch.manual_seed(5)
    model = TransformerLM(config)
    batches = Batches(config.vocab_size)
    with torch.no_grad():
        expected = sigmoid_head_loss(model(batches.inputs), batches.targets)
    recipe = resolve_optimizer_recipe("190m", "muon", "rownorm", sigmoid_head=True)
    optimizers = build_optimizers(model, "muon", recipe.config)
    bias_before = model.lm_head_bias.detach().clone()

    loss, _ = train_step(
        model,
        optimizers,
        batches,  # type: ignore[arg-type]
        accumulation_steps=accumulation_steps,
        lr_scale=1.0,
        max_gradient_norm=1.0,
        device=torch.device("cpu"),
        sigmoid_head=True,
    )

    torch.testing.assert_close(loss, expected)
    assert not torch.equal(bias_before, model.lm_head_bias)


def test_calibrated_bias_gives_unit_total_mass_with_zero_head_weights() -> None:
    config = tiny_config(sigmoid_head=True)
    model = TransformerLM(config)
    assert config.parameter_count == tiny_config().parameter_count + 11
    assert model.num_parameters() == config.parameter_count
    torch.testing.assert_close(
        model.lm_head_bias.detach(), torch.full((11,), -math.log(10.0))
    )

    with torch.no_grad():
        model.lm_head.weight.zero_()
        logits = model(Batches(config.vocab_size).inputs)
    torch.testing.assert_close(torch.sigmoid(logits).sum(-1), torch.ones(2, 6))

    with torch.no_grad():
        model.lm_head_bias.normal_()
    model.reset_parameters()
    torch.testing.assert_close(
        model.lm_head_bias.detach(), torch.full((11,), -math.log(10.0))
    )
    zero = TransformerLM(tiny_config(sigmoid_head=True, sigmoid_head_bias_init="zero"))
    assert torch.equal(zero.lm_head_bias.detach(), torch.zeros(11))


def test_sigmoid_head_bias_draws_no_random_numbers() -> None:
    torch.manual_seed(6)
    softmax = TransformerLM(tiny_config())
    torch.manual_seed(6)
    sigmoid = TransformerLM(tiny_config(sigmoid_head=True))
    for name, tensor in softmax.state_dict().items():
        assert torch.equal(tensor, sigmoid.state_dict()[name]), name


def test_sigmoid_head_adds_the_bias_in_fp32_under_autocast() -> None:
    model = TransformerLM(tiny_config(sigmoid_head=True))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert model(Batches(11).inputs).dtype == torch.float32
        assert TransformerLM(tiny_config())(Batches(11).inputs).dtype == torch.bfloat16


def test_sigmoid_head_validation_loss_is_softmax_cross_entropy() -> None:
    config = tiny_config(sigmoid_head=True)
    torch.manual_seed(7)
    model = TransformerLM(config)
    with torch.no_grad():
        model.lm_head_bias.normal_()
    batches = Batches(config.vocab_size)
    with torch.no_grad():
        logits = model(batches.inputs)
        flat, targets = logits.reshape(-1, 11), batches.targets.reshape(-1)
        softmax_ce = F.cross_entropy(flat, targets)
        without_bias = F.cross_entropy(flat - model.lm_head_bias, targets)

    loss, hilbert, extra = evaluate(
        model,
        batches,  # type: ignore[arg-type]
        batches=2,
        device=torch.device("cpu"),
        autocast_dtype=None,
        sigmoid_head=True,
    )

    assert loss == pytest.approx(softmax_ce.item())
    assert loss != pytest.approx(without_bias.item())
    assert hilbert is None
    assert extra == pytest.approx(
        {
            "sigmoid_head/bce_loss": sigmoid_head_loss(logits, batches.targets).item(),
            "sigmoid_head/total_mass": torch.sigmoid(logits).sum(-1).mean().item(),
        }
    )


@pytest.mark.parametrize(
    ("backbone", "head", "options", "lr"),
    [
        ("muon", "rownorm", {}, 0.004),
        ("muon", "adamw", {}, 0.004),
        ("adamw", "adamw", {}, 0.002),
        ("muon", "rownorm", {"tie_embeddings": True}, 4e-3),
        ("adamw", "adamw", {"tie_embeddings": True}, 4e-3),
        ("muon", "rownorm", {"head_bias_lr": 1e-3}, 1e-3),
    ],
)
def test_head_bias_group_takes_the_recipe_adamw_values(backbone, head, options, lr) -> None:
    recipe = resolve_optimizer_recipe("190m", backbone, head, sigmoid_head=True, **options)
    assert recipe.identifier == f"sweep:190m:{backbone}:{head}"
    assert recipe.config["lm_head_bias"] == {
        "lr": lr,
        "betas": [0.9, 0.999],
        "eps": 1e-10,
        "weight_decay": 0.0,
    }


@pytest.mark.parametrize(
    ("backbone", "head", "options", "types"),
    [
        ("adamw", "adamw", {}, [AdamW, HeadAdamW, AdamW]),
        ("muon", "adamw", {}, [Muon, AdamW, HeadAdamW, AdamW]),
        ("muon", "rownorm", {}, [Muon, AdamW, RowNorm, AdamW]),
        (
            "muon",
            "rownorm",
            {"attention_qk": "compositional", "qk_norm": False},
            [Muon, CompositionalQK, AdamW, RowNorm, AdamW],
        ),
        ("muon", "rownorm", {"tie_embeddings": True}, [Muon, RowNorm, AdamW]),
    ],
)
def test_head_bias_has_its_own_scheduled_adamw_group(backbone, head, options, types) -> None:
    config = tiny_config(
        sigmoid_head=True,
        qk_norm=options.get("qk_norm", True),
        tie_embeddings=options.get("tie_embeddings", False),
    )
    model = TransformerLM(config)
    recipe = resolve_optimizer_recipe("190m", backbone, head, sigmoid_head=True, **options)
    optimizers = build_optimizers(model, backbone, recipe.config)

    assert [type(optimizer) for optimizer in optimizers] == types
    (group,) = optimizers[-1].param_groups
    assert group["role"] == "lm_head_bias"
    assert group["params"] == [model.lm_head_bias]
    assert group["weight_decay"] == 0.0 and group["betas"] == (0.9, 0.999)
    parameters = owned(optimizers)
    assert len(parameters) == len({id(p) for p in parameters})
    assert {id(p) for p in parameters} == {id(p) for p in model.parameters()}
    set_lr_scale(optimizers, 0.25)
    assert group["lr"] == pytest.approx(0.25 * group["base_lr"])


def test_head_bias_config_must_match_the_model() -> None:
    sigmoid = resolve_optimizer_recipe("190m", "muon", "rownorm", sigmoid_head=True)
    softmax = resolve_optimizer_recipe("190m", "muon", "rownorm")
    with pytest.raises(ValueError, match="lm_head_bias"):
        build_optimizers(TransformerLM(tiny_config(sigmoid_head=True)), "muon", softmax.config)
    with pytest.raises(ValueError, match="lm_head_bias"):
        build_optimizers(TransformerLM(tiny_config()), "muon", sigmoid.config)
    with pytest.raises(ValueError, match="sigmoid LM head"):
        resolve_optimizer_recipe("190m", "muon", "rownorm", head_bias_lr=1e-3)


# ---------------------------------------------------------------------------
# Centered RowNorm on the LM head.


def project(matrix: torch.Tensor) -> torch.Tensor:
    return matrix - matrix.mean(dim=0, keepdim=True)


def normalize_rows(matrix: torch.Tensor, eps: float) -> torch.Tensor:
    return matrix / (matrix.norm(dim=1, keepdim=True) + eps)


def test_centered_rownorm_update_is_projected_row_normalization() -> None:
    torch.manual_seed(8)
    weight = nn.Parameter(torch.randn(7, 4))
    gradients = [torch.randn(7, 4) + 3.0, torch.randn(7, 4) - 1.0]
    lr, beta, eps = 0.1, 0.9, 1e-3
    optimizer = RowNorm([weight], lr=lr, beta=beta, eps=eps, weight_decay=0.0, center=True)
    assert optimizer.param_groups[0]["center"] is True

    momentum = torch.zeros(7, 4)
    for step, gradient in enumerate(gradients, start=1):
        before = weight.detach().clone()
        weight.grad = gradient
        optimizer.step()
        momentum = beta * momentum + (1 - beta) * gradient
        corrected = momentum / (1 - beta**step)
        update = project(normalize_rows(project(corrected), eps))

        change = weight.detach() - before
        torch.testing.assert_close(change, -lr * update)
        torch.testing.assert_close(change.mean(dim=0), torch.zeros(4), atol=1e-7, rtol=0)
        torch.testing.assert_close(optimizer.lm_head_step(), change)
    # The stored momentum stays uncentered, as in the uncentered optimizer.
    torch.testing.assert_close(optimizer.state[weight]["momentum_buffer"], momentum)


def test_centering_is_recorded_and_requires_the_rownorm_head() -> None:
    recipe = resolve_optimizer_recipe(
        "190m", "muon", "rownorm", lm_head_rownorm_centering="projected"
    )
    head = recipe.config["auxiliary_adamw"]["groups"]["lm_head"]
    assert head["centering"] == "projected"
    assert recipe.identifier == "sweep:190m:muon:rownorm"
    optimizers = build_optimizers(TransformerLM(tiny_config()), "muon", recipe.config)
    assert isinstance(optimizers[-1], RowNorm)
    assert optimizer_configuration(optimizers)[-1]["center"] is True
    with pytest.raises(ValueError, match="RowNorm LM head"):
        resolve_optimizer_recipe("190m", "muon", "adamw", lm_head_rownorm_centering="projected")


# ---------------------------------------------------------------------------
# Separate optimizer for sigmoid-gate matrices.


def test_model_lists_its_gate_matrices() -> None:
    plain = TransformerLM(tiny_config())
    gated = TransformerLM(tiny_config(attn_gate=True))
    with pytest.raises(ValueError, match="attn_gate"):
        plain.gate_matrices("attention")
    with pytest.raises(ValueError, match="gate kind"):
        plain.gate_matrices("output")
    assert gated.gate_matrices("attention") == tuple(b.attn.gate.weight for b in gated.blocks)
    assert plain.gate_matrices("mlp") == tuple(block.gate.weight for block in plain.blocks)
    assert all(matrix.shape == (64, 16) for matrix in plain.gate_matrices("mlp"))


@pytest.mark.parametrize("matrices", ["attention", "mlp"])
@pytest.mark.parametrize("algorithm", ["rownorm", "adamw"])
@pytest.mark.parametrize("compositional", [False, True])
def test_gate_group_owns_exactly_the_requested_matrices(
    matrices: str, algorithm: str, compositional: bool
) -> None:
    config = tiny_config(attn_gate=True, mlp_activation="sigmoid", qk_norm=not compositional)
    model = TransformerLM(config)
    recipe = resolve_optimizer_recipe(
        "190m",
        "muon",
        "rownorm",
        attention_qk="compositional" if compositional else "muon",
        qk_norm=not compositional,
        attn_gate=True,
        mlp_activation="sigmoid",
        gate_matrices=matrices,
        gate_options={"algorithm": algorithm, "lr": 0.01},
    )
    optimizers = build_optimizers(model, "muon", recipe.config)

    gate = optimizers[2 if compositional else 1]
    assert type(gate) is (MatrixRowNorm if algorithm == "rownorm" else AdamW)
    assert [group["role"] for group in gate.param_groups] == ["gate"]
    gate_ids = {id(p) for p in gate.param_groups[0]["params"]}
    assert gate_ids == {id(p) for p in model.gate_matrices(matrices)}
    muon_ids = {id(p) for p in owned([optimizers[0]])}
    assert muon_ids.isdisjoint(gate_ids)
    qk_ids = {id(p) for pair in model.qk_pairs() for p in pair} if compositional else set()
    assert muon_ids == {id(p) for p in model.hidden_parameters()} - gate_ids - qk_ids
    parameters = owned(optimizers)
    assert len(parameters) == len({id(p) for p in parameters})
    assert {id(p) for p in parameters} == {id(p) for p in model.parameters()}
    set_lr_scale(optimizers, 0.5)
    assert gate.param_groups[0]["lr"] == pytest.approx(0.005)


def test_gate_group_values_follow_the_recipe() -> None:
    def gate(**options: object) -> dict[str, object]:
        recipe = resolve_optimizer_recipe(
            "190m",
            "muon",
            "adamw",
            mlp_activation="sigmoid",
            gate_matrices="mlp",
            gate_options=options,
        )
        assert recipe.identifier == "sweep:190m:muon:adamw"
        return recipe.config["gate"]

    assert gate(lr=0.01) == {
        "matrices": "mlp",
        "algorithm": "rownorm",
        "lr": 0.01,
        "beta": 0.95,
        "eps": 1e-8,
        "weight_decay": 0.0,
    }
    assert gate(algorithm="adamw", lr=0.01, weight_decay=0.1) == {
        "matrices": "mlp",
        "algorithm": "adamw",
        "lr": 0.01,
        "betas": [0.9, 0.999],
        "eps": 1e-10,
        "weight_decay": 0.1,
    }
    assert gate(lr=0.01, beta=0.8)["beta"] == 0.8


@pytest.mark.parametrize(
    ("backbone", "options", "message"),
    [
        ("muon", {"gate_matrices": "attention", "gate_options": {"lr": 0.01}}, "attention gate"),
        ("adamw", {"gate_matrices": "mlp", "gate_options": {"lr": 0.01}}, "Muon backbone"),
        ("muon", {"gate_matrices": "mlp", "gate_options": {}}, "learning rate"),
        (
            "muon",
            {"gate_matrices": "mlp", "gate_options": {"algorithm": "adamw", "lr": 1, "beta": 0.9}},
            "RowNorm gate",
        ),
        ("muon", {"gate_options": {"lr": 0.01}}, "require gate matrices"),
    ],
)
def test_invalid_gate_groups_are_rejected(backbone, options, message) -> None:
    with pytest.raises(ValueError, match=message):
        resolve_optimizer_recipe("190m", backbone, "adamw", **options)


def test_gate_rownorm_normalizes_each_row_of_several_matrices() -> None:
    torch.manual_seed(9)
    matrices = [nn.Parameter(torch.randn(6, 4)), nn.Parameter(torch.randn(8, 4))]
    optimizer = MatrixRowNorm(
        matrices, lr=0.1, beta=0.5, eps=1e-8, weight_decay=0.2, role="gate"
    )
    assert optimizer.param_groups[0]["role"] == "gate"
    assert not isinstance(optimizer, HeadStepProvider)
    before = [matrix.detach().clone() for matrix in matrices]
    gradients = [torch.randn_like(matrix) for matrix in matrices]
    for matrix, gradient in zip(matrices, gradients, strict=True):
        matrix.grad = gradient
    optimizer.step()

    for matrix, start, gradient in zip(matrices, before, gradients, strict=True):
        # One step: the bias-corrected moment is the gradient itself.
        expected = (1 - 0.1 * 0.2) * start - 0.1 * normalize_rows(gradient, 1e-8)
        torch.testing.assert_close(matrix.detach(), expected)
    with pytest.raises(ValueError, match="two-dimensional"):
        MatrixRowNorm([], lr=0.1, beta=0.5, eps=1e-8, weight_decay=0.0, role="gate")


def test_head_geometry_ignores_the_gate_rownorm() -> None:
    model = TransformerLM(tiny_config(attn_gate=True))
    recipe = resolve_optimizer_recipe(
        "190m",
        "muon",
        "rownorm",
        attn_gate=True,
        gate_matrices="attention",
        gate_options={"lr": 0.01},
    )
    optimizers = build_optimizers(model, "muon", recipe.config)
    geometry = HeadGeometry(
        optimizers,
        rank=0,
        total_updates=2,
        exact_diameter_every_log=True,
        log_every=1,
        diameter_block_rows=8,
        hilbert_probe_tokens=0,
    )
    assert geometry.provider is optimizers[-1]


def test_evaluate_reports_mean_gate_values() -> None:
    config = tiny_config(attn_gate=True, mlp_activation="sigmoid")
    torch.manual_seed(10)
    model = TransformerLM(config)
    batches = Batches(config.vocab_size)
    with torch.no_grad():
        for block in model.blocks:
            block.attn.gate.weight.zero_()

    loss, _, extra = evaluate(
        model,
        batches,  # type: ignore[arg-type]
        batches=2,
        device=torch.device("cpu"),
        autocast_dtype=None,
        gate_kinds=("attention", "mlp"),
    )

    assert math.isfinite(loss)
    assert set(extra) == {"attention_gate/mean", "mlp_gate/mean"}
    assert extra["attention_gate/mean"] == pytest.approx(0.5)
    assert 0 < extra["mlp_gate/mean"] < 1 and extra["mlp_gate/mean"] != pytest.approx(0.5)
    # The hooks are removed afterwards.
    assert all(not block.gate._forward_hooks for block in model.blocks)
    assert all(not block.attn.gate._forward_hooks for block in model.blocks)


# ---------------------------------------------------------------------------
# Command line.

BASE_ARGUMENTS = [
    "--model",
    "190m",
    "--optimizer",
    "muon",
    "--lm-head-optimizer",
    "rownorm",
    "--data",
    "data",
    "--output",
    "run",
    "--micro-batch",
    "1",
    "--global-batch",
    "1",
    "--tokens-per-parameter",
    "1",
    "--seed",
    "0",
    "--warmup-fraction",
    "0",
    "--min-lr-ratio",
    "0",
    "--max-gradient-norm",
    "1",
    "--log-every",
    "1",
    "--eval-every",
    "0",
    "--eval-tokens",
    "1",
    "--save-every",
    "0",
]


def parse(*extra: str) -> Namespace:
    return build_parser().parse_args(BASE_ARGUMENTS + list(extra))


def test_new_flags_default_to_off() -> None:
    args = parse()
    assert args.attn_gate is False and args.mlp_activation == "silu"
    assert args.sigmoid_head is False and args.sigmoid_head_bias_init == "calibrated"
    assert args.head_bias_lr is None and args.lm_head_rownorm_centering == "none"
    gate_values = (args.gate_optimizer, args.gate_lr, args.gate_weight_decay, args.gate_momentum)
    assert args.gate_matrices is None and gate_values == (None,) * 4
    validate_arguments(args, 1)


def test_flags_reach_the_model_config_and_recipe_options() -> None:
    args = parse(
        "--attn-gate",
        "--mlp-activation",
        "sigmoid",
        "--sigmoid-head",
        "--sigmoid-head-bias-init",
        "zero",
        "--gate-matrices",
        "attention",
        "--gate-optimizer",
        "adamw",
        "--gate-lr",
        "0.01",
        "--gate-weight-decay",
        "0.1",
    )
    validate_arguments(args, 1)
    config = runner.model_config(args)
    assert (config.attn_gate, config.mlp_activation) == (True, "sigmoid")
    assert (config.sigmoid_head, config.sigmoid_head_bias_init) == (True, "zero")
    assert runner.gate_kinds(config) == ("attention", "mlp")
    assert runner.gate_options(args) == {"algorithm": "adamw", "lr": 0.01, "weight_decay": 0.1}


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--head-bias-lr", "0.01"], "--head-bias-lr requires --sigmoid-head"),
        (["--sigmoid-head-bias-init", "zero"], "--sigmoid-head-bias-init requires"),
        (["--sigmoid-head", "--head-bias-lr", "0"], "--head-bias-lr must be finite and positive"),
        (["--gate-lr", "0.01"], "--gate-\\* options require --gate-matrices"),
        (["--gate-matrices", "attention", "--gate-lr", "0.01"], "requires --attn-gate"),
        (["--gate-matrices", "mlp"], "requires --gate-lr"),
        (
            ["--gate-matrices", "mlp", "--gate-lr", "0.01", "--gate-optimizer", "adamw"]
            + ["--gate-momentum", "0.9"],
            "--gate-momentum applies only",
        ),
        (["--gate-matrices", "mlp", "--gate-lr", "0.01", "--gate-momentum", "1"], "in \\[0, 1\\)"),
    ],
)
def test_invalid_flag_combinations_fail_fast(extra: list[str], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        validate_arguments(parse(*extra), 1)


def test_centering_and_gate_groups_need_their_optimizers() -> None:
    args = parse("--lm-head-rownorm-centering", "projected")
    validate_arguments(args, 1)
    args.lm_head_optimizer = "adamw"
    with pytest.raises(ValueError, match="requires --lm-head-optimizer rownorm"):
        validate_arguments(args, 1)
    args = parse("--gate-matrices", "mlp", "--gate-lr", "0.01")
    args.optimizer = "adamw"
    with pytest.raises(ValueError, match="requires --optimizer muon"):
        validate_arguments(args, 1)


def test_training_record_survives_a_summed_bce_loss_beyond_exp_range() -> None:
    import json
    import math

    from hilbert_rownorm.tracking_records import PERPLEXITY_LOG_CAP, add_training_metrics
    from hilbert_rownorm.training_metrics import TrainingIntervalMetrics

    # A zero-bias sigmoid head starts near V*log(2) = 34,835 nats at V = 50257.
    metrics = TrainingIntervalMetrics(
        loss=50257 * math.log(2.0),
        grad_norm=1.0,
        grad_norm_max=1.0,
        clipped_fraction=0.0,
        would_clip_fraction=0.0,
        updates=10,
        peak_allocated_gib=0.0,
        peak_reserved_gib=0.0,
    )
    record: dict[str, object] = {}
    add_training_metrics(
        record,
        metrics,
        update=10,
        previous_update=0,
        tokens_per_step=8,
        interval_seconds=1.0,
        elapsed_seconds=1.0,
    )
    assert record["train/perplexity"] == math.exp(PERPLEXITY_LOG_CAP)
    json.dumps(record, allow_nan=False)
