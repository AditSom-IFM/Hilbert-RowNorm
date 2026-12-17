"""Paper recipes, the supported AdamW-backbone comparisons, and sweep variants."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class OptimizerRecipe:
    """A stable recipe identifier and its fully resolved optimizer config."""

    identifier: str
    config: dict[str, Any]


_ADAMW_LRS = {
    "190m": {
        "backbone": 0.002,
        "input_embedding": 0.002,
        "lm_head": 0.002,
    },
    "380m": {
        "backbone": 0.0013333333333333333,
        "input_embedding": 0.002,
        "lm_head": 0.0013333333333333333,
    },
}

_MUON_HEAD_LRS = {
    "190m": {"adamw": 0.004, "rownorm": 0.0032},
    "380m": {
        "adamw": 0.0026666666666666666,
        "rownorm": 0.0021333333333333333,
    },
    "640m": {"adamw": 0.002, "rownorm": 0.0016},
}

# Compositional Muon on query/key pairs. Learning rate, momentum, Nesterov,
# weight decay, and Newton-Schulz settings are inherited from the Muon
# backbone unless overridden; mp=2 cancels the half-split budget at
# initialization.
COMPOSITIONAL_QK_DEFAULTS = {"mp": 2.0, "damping": 1e-2, "whitening": "isotropic"}

# Query/key keys a sweep may override for either query/key optimizer. Any
# override gives the query/key pairs their own optimizer group.
QK_OVERRIDE_KEYS = ("lr", "momentum", "weight_decay")

# LM-head keys a sweep may override, per head algorithm.
HEAD_OVERRIDE_KEYS = {
    "adamw": ("lr", "betas", "weight_decay"),
    "rownorm": ("lr", "beta", "weight_decay"),
}

# LM-head RowNorm centering: ``none`` is the paper's RN(M_hat); ``projected``
# is P RN(P M_hat), with P subtracting the mean row.
ROWNORM_CENTERINGS = ("none", "projected")

# The sigmoid-head bias trains with AdamW and no weight decay. Its default
# learning rate is the recipe's input-embedding AdamW rate, or this value
# when the recipe has no input-embedding group (tied embeddings).
HEAD_BIAS_FALLBACK_LR = 4e-3

# Sigmoid-gate matrices that may leave Muon for their own optimizer group, and
# the values a gate group takes unless the command line sets them. A gate
# group has no default learning rate.
GATE_MATRICES = ("attention", "mlp")
GATE_OPTIMIZERS = ("rownorm", "adamw")
GATE_OPTION_KEYS = ("algorithm", "lr", "weight_decay", "beta")
GATE_DEFAULTS = {"algorithm": "rownorm", "weight_decay": 0.0, "beta": 0.95}
# Epsilons of the recipes' LM-head optimizers, reused by the gate group.
ROWNORM_EPS = 1e-8
ADAMW_EPS = 1e-10


def _apply_head_overrides(
    head: dict[str, Any], overrides: Mapping[str, Any]
) -> None:
    allowed = HEAD_OVERRIDE_KEYS[head["algorithm"]]
    unknown = sorted(set(overrides) - set(allowed))
    if unknown:
        raise ValueError(
            f"{head['algorithm']} LM head cannot override {unknown}; choose from {allowed}"
        )
    for key, value in overrides.items():
        head[key] = [float(v) for v in value] if key == "betas" else float(value)


def _canonical_model_name(name: str) -> str:
    return name.lower().replace(".", "p").replace("-", "").replace("_", "")


def _adamw_recipe(model: str) -> dict[str, Any]:
    try:
        learning_rates = _ADAMW_LRS[model]
    except KeyError as error:
        raise ValueError(
            f"no final AdamW-backbone optimizer recipe exists for model {model!r}"
        ) from error

    def group(role: str) -> dict[str, float | str]:
        values: dict[str, float | str] = {
            "lr": learning_rates[role],
            "eps": 1e-10,
            "weight_decay": 0.1,
        }
        if role == "lm_head":
            values = {"algorithm": "adamw", **values}
        return values

    return {
        "betas": [0.9, 0.999],
        "groups": {
            "backbone": group("backbone"),
            "input_embedding": group("input_embedding"),
            "lm_head": group("lm_head"),
        },
    }


def _muon_recipe(model: str, lm_head_optimizer: str) -> dict[str, Any]:
    try:
        head_lr = _MUON_HEAD_LRS[model][lm_head_optimizer]
    except KeyError as error:
        raise ValueError(
            "no final Muon optimizer recipe exists for "
            f"model {model!r} with LM-head optimizer {lm_head_optimizer!r}"
        ) from error

    if lm_head_optimizer == "adamw":
        head: dict[str, Any] = {
            "algorithm": "adamw",
            "lr": head_lr,
            "eps": 1e-10,
            "weight_decay": 0.1,
        }
    else:
        head = {
            "algorithm": "rownorm",
            "lr": head_lr,
            "beta": 0.95,
            "eps": 1e-8,
            "weight_decay": 0.0,
        }

    return {
        "backbone": {
            "lr": 0.008,
            "momentum": 0.95,
            "nesterov": True,
            "weight_decay": 0.1,
            "ns_steps": 5,
            "eps": 1e-5,
        },
        "auxiliary_adamw": {
            "betas": [0.9, 0.999],
            "groups": {
                "input_embedding": {
                    "lr": 0.004,
                    "eps": 1e-10,
                    "weight_decay": 0.1,
                },
                "lm_head": head,
            },
        },
    }


def _head_bias_config(
    config: Mapping[str, Any], backbone: str, lr: float | None
) -> dict[str, Any]:
    """AdamW values for the sigmoid-head bias, taken from the recipe's AdamW."""

    adamw = config if backbone == "adamw" else config["auxiliary_adamw"]
    embedding = adamw["groups"].get("input_embedding")
    if embedding is not None:
        eps = embedding["eps"]
    elif backbone == "adamw":
        eps = adamw["groups"]["backbone"]["eps"]
    else:
        eps = ADAMW_EPS
    if lr is None:
        lr = HEAD_BIAS_FALLBACK_LR if embedding is None else embedding["lr"]
    return {
        "lr": float(lr),
        "betas": [float(beta) for beta in adamw["betas"]],
        "eps": float(eps),
        "weight_decay": 0.0,
    }


def _gate_config(
    config: Mapping[str, Any],
    matrices: str,
    options: Mapping[str, Any],
    *,
    attn_gate: bool,
) -> dict[str, Any]:
    """Resolve the optimizer group for sigmoid-gate matrices taken from Muon."""

    if matrices not in GATE_MATRICES:
        raise ValueError(f"gate matrices must be one of {GATE_MATRICES}, got {matrices!r}")
    if matrices == "attention" and not attn_gate:
        raise ValueError("attention gate matrices require the attention gate")
    unknown = sorted(set(options) - set(GATE_OPTION_KEYS))
    if unknown:
        raise ValueError(f"gate optimizer cannot set {unknown}; choose from {GATE_OPTION_KEYS}")
    values = {**GATE_DEFAULTS, **options}
    algorithm = values["algorithm"]
    if algorithm not in GATE_OPTIMIZERS:
        raise ValueError(f"gate optimizer must be one of {GATE_OPTIMIZERS}, got {algorithm!r}")
    if "lr" not in values:
        raise ValueError("a separate gate optimizer requires a gate learning rate")
    gate: dict[str, Any] = {
        "matrices": matrices,
        "algorithm": algorithm,
        "lr": float(values["lr"]),
    }
    if algorithm == "rownorm":
        gate.update(beta=float(values["beta"]), eps=ROWNORM_EPS)
    else:
        if "beta" in options:
            raise ValueError("the gate beta (momentum) applies only to the RowNorm gate optimizer")
        # The recipe's AdamW LM head: the shared auxiliary betas and its epsilon.
        gate.update(
            betas=[float(beta) for beta in config["auxiliary_adamw"]["betas"]],
            eps=ADAMW_EPS,
        )
    gate["weight_decay"] = float(values["weight_decay"])
    return gate


def resolve_optimizer_recipe(
    model: str,
    backbone_optimizer: str,
    lm_head_optimizer: str,
    *,
    head_overrides: Mapping[str, Any] | None = None,
    attention_qk: str = "muon",
    attention_qk_overrides: Mapping[str, Any] | None = None,
    qk_norm: bool = True,
    tie_embeddings: bool = False,
    attn_gate: bool = False,
    mlp_activation: str = "silu",
    sigmoid_head: bool = False,
    head_bias_lr: float | None = None,
    lm_head_rownorm_centering: str = "none",
    gate_matrices: str | None = None,
    gate_options: Mapping[str, Any] | None = None,
) -> OptimizerRecipe:
    """Resolve a paper recipe or a supported AdamW-backbone comparison.

    ``head_overrides`` replaces LM-head values for hyperparameter sweeps. Any
    override, like ``attention_qk="compositional"`` (which moves query/key
    pairs from Muon to Compositional Muon) or ``qk_norm=False`` (which
    removes the paper's query/key RMSNorm), or ``tie_embeddings=True`` (which
    shares one matrix between the input embedding and the LM head and drops the
    input-embedding group, so the LM-head optimizer trains both roles), turns the
    identifier family into
    ``sweep``, so paper identifiers
    always denote the exact paper configuration; the resolved values are
    recorded in the run configuration.

    The architecture options ``attn_gate=True`` and ``mlp_activation="sigmoid"``
    change no optimizer value but also mark a sweep. ``sigmoid_head=True`` adds
    an ``lm_head_bias`` AdamW group (learning rate ``head_bias_lr``, no weight
    decay, the recipe's AdamW betas and epsilon).
    ``lm_head_rownorm_centering="projected"`` centers the RowNorm LM-head
    update. ``gate_matrices`` (Muon backbone only) moves the attention or MLP
    gate matrices out of Muon into a ``gate`` group configured by
    ``gate_options`` (``algorithm``, ``lr``, ``weight_decay``, and the RowNorm
    ``beta``); ``lr`` is required.
    """

    model_name = _canonical_model_name(model)
    backbone = backbone_optimizer.lower()
    head = lm_head_optimizer.lower()

    if backbone not in {"adamw", "muon"}:
        raise ValueError(
            f"backbone optimizer must be 'adamw' or 'muon', got {backbone_optimizer!r}"
        )
    if head not in {"adamw", "rownorm"}:
        raise ValueError(
            f"LM-head optimizer must be 'adamw' or 'rownorm', got {lm_head_optimizer!r}"
        )
    if backbone == "adamw" and head != "adamw":
        raise ValueError("final AdamW-backbone recipes require the AdamW LM head")
    if attention_qk not in ("muon", "compositional"):
        raise ValueError(
            f"attention QK optimizer must be 'muon' or 'compositional', got {attention_qk!r}"
        )
    qk_overrides = dict(attention_qk_overrides or {})
    allowed = QK_OVERRIDE_KEYS
    if attention_qk == "compositional":
        allowed += tuple(COMPOSITIONAL_QK_DEFAULTS)
    unknown = sorted(set(qk_overrides) - set(allowed))
    if unknown:
        raise ValueError(f"{attention_qk} attention_qk cannot override {unknown}")
    separate_qk = attention_qk == "compositional" or bool(qk_overrides)
    if separate_qk and backbone != "muon":
        raise ValueError("A separate query/key optimizer requires the Muon backbone")
    if mlp_activation not in ("silu", "sigmoid"):
        raise ValueError(f"MLP activation must be 'silu' or 'sigmoid', got {mlp_activation!r}")
    if head_bias_lr is not None and not sigmoid_head:
        raise ValueError("a head-bias learning rate requires the sigmoid LM head")
    if lm_head_rownorm_centering not in ROWNORM_CENTERINGS:
        raise ValueError(
            f"LM-head RowNorm centering must be one of {ROWNORM_CENTERINGS}, "
            f"got {lm_head_rownorm_centering!r}"
        )
    centered = lm_head_rownorm_centering != "none"
    if centered and head != "rownorm":
        raise ValueError("LM-head RowNorm centering requires the RowNorm LM head")
    gate_values = dict(gate_options or {})
    if gate_matrices is None and gate_values:
        raise ValueError("gate optimizer options require gate matrices")

    config = (
        _adamw_recipe(model_name)
        if backbone == "adamw"
        else _muon_recipe(model_name, head)
    )
    family = "paper" if backbone == "muon" else "adamw-backbone"
    if head_overrides:
        head_config = (
            config["groups"]["lm_head"]
            if backbone == "adamw"
            else config["auxiliary_adamw"]["groups"]["lm_head"]
        )
        _apply_head_overrides(head_config, head_overrides)
        family = "sweep"
    if separate_qk:
        backbone_config = config["backbone"]
        qk_config: dict[str, Any] = {
            "algorithm": attention_qk,
            **{
                key: backbone_config[key]
                for key in ("lr", "momentum", "nesterov", "weight_decay", "ns_steps", "eps")
            },
        }
        for key in QK_OVERRIDE_KEYS:
            if key in qk_overrides:
                qk_config[key] = float(qk_overrides[key])
        if attention_qk == "compositional":
            values = {**COMPOSITIONAL_QK_DEFAULTS, **qk_overrides}
            qk_config["mp"] = float(values["mp"])
            qk_config["damping"] = float(values["damping"])
            qk_config["whitening"] = values["whitening"]
        config["attention_qk"] = qk_config
        family = "sweep"
    if not qk_norm:
        family = "sweep"
    adamw_groups = (
        config["groups"] if backbone == "adamw" else config["auxiliary_adamw"]["groups"]
    )
    if tie_embeddings:
        del adamw_groups["input_embedding"]
        family = "sweep"
    if attn_gate or mlp_activation != "silu":
        family = "sweep"
    if centered:
        adamw_groups["lm_head"]["centering"] = lm_head_rownorm_centering
        family = "sweep"
    if sigmoid_head:
        config["lm_head_bias"] = _head_bias_config(config, backbone, head_bias_lr)
        family = "sweep"
    if gate_matrices is not None:
        if backbone != "muon":
            raise ValueError("a separate gate optimizer requires the Muon backbone")
        config["gate"] = _gate_config(
            config, gate_matrices, gate_values, attn_gate=attn_gate
        )
        family = "sweep"
    return OptimizerRecipe(
        identifier=f"{family}:{model_name}:{backbone}:{head}", config=config
    )
