# Pre-registration: sigmoid nonlinearity experiments at 190M

Written before any of these runs started. The theory is in
`reports/sigmoid_gate_geometry.md`.

## Common recipe (every arm)

Base: the best existing 190M run, `190m-qkgrid-qk-cm-mp1-lr1.6e-2-mom0.95-wd0.05-seed0`,
final validation loss **3.1365**, 7,083 updates.

- **Model:** `190m` (d=512, 32 layers), `--no-qk-norm`.
- **Optimizers:**
  - Q/K: compositional Muon, mp 1, lr 1.6e-2, momentum 0.95, wd 0.05.
  - Other hidden matrices: Muon, lr 8e-3, momentum 0.95, Nesterov, wd 0.1.
  - Input embedding: AdamW, lr 4e-3, wd 0.1.
  - LM head: AdamW, lr 4e-3, betas (0.9, 0.999), wd 0.1.
- **Token budget:** `--train-tokens 3713617920`. This equals the baseline's
  20-tokens-per-parameter budget, so every arm runs the same 7,083 updates
  even when a gate adds parameters.
- **Seed:** 0 unless noted. Global batch 256 × 2048, eval every 500 updates
  on 5.24M tokens.
- **Hardware:** one 8×H200 node per run.

Hyperparameter centers come from existing 190M optima **[CALIBRATED]**. There
is no new grid search beyond the small learning-rate brackets listed:
- RowNorm: the 190M RowNorm-head optimum, lr 5e-3, β 0.98, wd 0. A gate sees
  the same input radius √d as the head.
- AdamW: the recipe's head/embedding AdamW default, lr 4e-3, wd 0.1.

## Arms (17 runs)

**A. Sigmoid gate on the attention output** (`--attn-gate`: elementwise
`σ(W_g x)` on the attention output before `W_O`, as in Qiu et al. 2025)

| Arm | W_g optimizer | Settings |
|---|---|---|
| A0 | no gate, **seed 1** | noise reference against the seed-0 baseline |
| A1 | Muon (gate stays in the hidden group) | hidden defaults |
| A2 a, b, c | RowNorm, uncentered | lr {2.5e-3, 5e-3, 1e-2}, β 0.98, wd 0 |
| A3 a, b | AdamW | lr {2e-3, 4e-3}, betas (0.9, 0.999), wd 0.1 |

**B. MLP gate nonlinearity** (2×2 design; the B0 cell is the baseline plus A0)

| Arm | Activation | W_gate optimizer |
|---|---|---|
| B1 a, b | SiLU | RowNorm, lr {2.5e-3, 5e-3}, β 0.98, wd 0 |
| B2 | sigmoid (GLU) | Muon (default) |
| B3 a, b | sigmoid (GLU) | RowNorm, lr {2.5e-3, 5e-3}, β 0.98, wd 0 |

**C. Sigmoid LM head** (training loss `Σ_v softplus(z_v) − z_c`; validation
loss is the **softmax CE of the same logits**; micro-batch 16)

| Arm | Head | Head optimizer | Bias init |
|---|---|---|---|
| C0 | softmax | RowNorm, uncentered, lr 5e-3, β 0.98, wd 0 | — |
| C1 | sigmoid | RowNorm, **centered** (P·RN(P·M̂)), same lr | calibrated, −log(V−1) (total mass 1) |
| C2 | sigmoid | RowNorm, uncentered, same lr | calibrated |
| C3 | sigmoid | RowNorm, centered, same lr | **zero** (total mass ≈ V/2) |
| C4 | sigmoid | AdamW, recipe defaults | calibrated |

The per-vocabulary bias is trained by AdamW at lr 4e-3 with wd 0.

## Known confound (from code review)

Constructing the extra attention-gate `Linear` consumes random numbers before
`reset_parameters` redraws all weights. A1–A3 therefore start from a
different initial draw than A0 and the baseline, although A1–A3 share one
draw among themselves. `--mlp-activation` and `--sigmoid-head` leave every
other weight bit-identical. The seed-noise term in the decision rule covers
this difference.

## Decision rule [ASSUMED]

- Single seed per arm. A difference counts only if it is at least
  **max(0.003, 2·|A0 − 3.1365|)** nats.
- The seed-noise term comes from A0 (seed 1) against the existing seed-0
  baseline.
- For arms with a learning-rate bracket, the comparison uses the best
  learning rate. If the best is at the edge of the bracket, the comparison is
  reported as **inconclusive** for that arm.

## Predictions

**A. Attention output gate**
- **PA1** [literature prior]: the best gated arm beats A0 and the baseline.
- **PA2** [discriminator between the two theory views]:
  - "What consumes the output" view (ℓ2 into the residual stream): A1 (Muon)
    ≤ best A2 (RowNorm), within the decision threshold or better.
  - Per-gate Hilbert view: best A2 < A1 by at least the threshold.
- **PA3** [diagnostic, no number pre-specified]: mean attention-gate value
  over training.

**B. MLP gate**
- **PB1** [literature prior, Shazeer 2020]: B2 (sigmoid GLU, Muon) is worse
  than the SwiGLU baseline.
- **PB2** [discriminator]: interaction I = (B3* − B2) − (B1* − baseline),
  where * means the best learning rate in that cell.
  - Per-gate Hilbert view: I ≤ −threshold, i.e. RowNorm helps specifically
    with sigmoid.
  - "What consumes the output" view: |I| < threshold, with Muon ≤ RowNorm in
    both rows.

**C. Sigmoid LM head**
- **PC1** [derived, §1c]:
  - C1 trains stably at the softmax-head RowNorm learning rate with no
    retuning.
  - C1 is worse than C0 in softmax CE, because the sigmoid loss equals softmax
    CE plus −log P(exactly one token true). No size is predicted.
- **PC2** [derived: centering is first-order irrelevant at calibrated mass]:
  |C1 − C2| < threshold.
- **PC3** [derived: mass calibration matters]:
  - C3 is worse than C1 by at least the threshold at the end, with a larger
    gap at the first evaluation (step 500).
  - C1's mean total mass Σ_v σ(z_v) stays within [0.5, 2] at every
    evaluation from step 500 on.
- **PC4**: C4 against C1, exploratory, no prediction.

## Process (math-bank roles)

- The implementation was written by one agent and reviewed by a separate
  agent before launch.
- Runs are pinned to a single commit.
- Results go to an audit table against these predictions, and every
  prediction is reported, including failures. No "win" from one seed is
  claimed under the threshold.
