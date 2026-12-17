# Sigmoid gates: is Hilbert geometry the right check?

Status: theory, 0 GPU. Third revision.
- An independent red-team found false claims in the first draft; they are
  removed (§6).
- The question "is Hilbert even right for sigmoid?" changed the framing (§1).
- Labels: **[DERIVED]** = proved and checked numerically. **[HYPOTHESIS]** =
  testable, not yet tested. **[DESIGN]** = a choice motivated by a derived
  result.
- §1 has not yet been red-teamed.

## 0. Bottom line

The paper does **not** justify Hilbert distance by "softmax outputs are
distributions". Its argument is that Hilbert distance equals the *largest gap
between the loss changes of two possible targets*. So the right test for any
output, sigmoid included, is: **what consumes this output, and how much can the
consumer's result change?** Applying that test:

| Sigmoid use | What the output is | Who consumes it | Right check | Optimizer that falls out |
|---|---|---|---|---|
| Sigmoid LM head (BCE, one-hot target) | $V$ independent Bernoullis | summed BCE $=\sum_v\mathrm{softplus}(z_v)-z_c$ | target spread $=\|\Delta z\|_{\mathrm{var}}$, **identical to softmax's Hilbert distance**, plus one mass term | the paper's projected RowNorm, unchanged, plus a bias for mass |
| Gated-attention output gate, other multiplicative gates | coefficients in the cube $(0,1)^n$, not a distribution | multiplied into a signal, then $W_O$, then the residual stream (ℓ2) | $\|o\odot\Delta s\|_2\le\tfrac14\|o\|_\infty\|\Delta z\|_2$ | spectral, i.e. **Muon**, the default for hidden matrices; Hilbert is the wrong check here |
| DeepSeek-V3 normalized router gates | a distribution on the selected set $S$ | linear mixture of experts | total variation (TV); Hilbert is a conservative stand-in that over-counts tiny gates | R1–R4 below |
| Sigmoid attention (unnormalized) | weights that need not sum to 1 | linear mixture of values | mass $\times$ logit change | Compositional Muon (CM) on Q/K, unchanged, plus mass control ($b=-\log n$) |
| Decay / forget gates | multiplicative, compounding over time | products over time | $\Delta\log$ of the kernel (a relative change) | per-gate log metric |

## 0b. The direct analogue: linear layer followed by sigmoid

Set $z=Wx$ with $\|x\|\le R$, and output $s=\sigma(z)\in(0,1)^n$. Each
output coordinate is treated as its own two-outcome prediction.

| Step | Softmax (paper) | Sigmoid |
|---|---|---|
| Output metric | $\mathcal H=\|\Delta z\|_{\mathrm{var}}$, a seminorm (common shifts are free) | per-output Hilbert distance $|\Delta z_v|$, worst case $\|\Delta z\|_\infty$, a full norm with no free direction (equals the cube's Hilbert metric up to ×2) |
| Forward bound | $\sup_{\|x\|\le R}=R\,D(\Delta W)$, the row diameter | $\sup_{\|x\|\le R}=R\max_v\|\Delta w_v\|$, the largest row norm |
| Steepest descent problem | $\min\langle G,\Delta W\rangle$ s.t. $D(\Delta W)\le\eta$, $\mathbf 1^\top\Delta W=0$ | $\min\langle G,\Delta W\rangle$ s.t. $\max_v\|\Delta w_v\|\le\eta$ (no centering) |
| Solution | no closed form (pairwise flows); projected RowNorm is a radius relaxation within $\sqrt{(k+1)/2k}$ | **plain RowNorm, exact:** $\Delta w_v=-\eta\,g_v/\|g_v\|$, decrease $\eta\sum_v\|g_v\|$ |
| Practical step $\gamma$ | per-output change $\le2\gamma R$ | per-output change $\le\gamma R$ |
| Backward bound | $\|\Delta W^\top r\|\le\tfrac{D}{2}\|r\|_1$, using $\mathbf 1^\top r=0$ | $\|\Delta W^\top r\|\le\max_v\|\Delta w_v\|\,\|r\|_1$ ($\mathbf 1^\top r\ne0$, so no halving) |
| Bias | none needed | include $b$ as an extra column: RowNorm on $[w_v;b_v]$ with input $[x;1]$ |

Sigmoid gives the steepest descent in closed form because its constraint
treats each row separately. Softmax ties rows together through pairwise
differences, so it needs the projected-RowNorm approximation.

The analogue changes when the label structure or consumer changes (§1):

| Label structure or consumer | Worst-case quantity | Optimizer |
|---|---|---|
| one-hot target (sigmoid LM head) | $\|\Delta z\|_{\mathrm{var}}$ plus a mass term | back to projected RowNorm, plus a mass bias |
| multi-label, summed BCE | $\|\Delta z\|_1$, giving the $\|\Delta W\|_{2\to1}$ norm (NP-hard; $\|\cdot\|_{op}\le\|\cdot\|_{2\to1}\le\sqrt n\|\cdot\|_{op}$) | Muon as the relaxation |
| gate feeding the residual stream | $\ell_2$ | Muon |

A saturation-aware alternative replaces the per-output Hilbert distance with
the per-gate Fisher metric $F_v=\mathbb E[\sigma'(z_v)\,xx^\top]$. Its steepest
descent is
$$\Delta w_v=-\eta\,F_v^{-1}g_v\big/\|g_v\|_{F_v^{-1}},$$
a row-wise natural gradient. It moves saturated gates faster, and it needs
damping because $F_v\to0$ as a gate saturates.

## 1. The right check, derived

**1a. For one gate, the choice of metric changes only a constant. [DERIVED]**
Suppose the metric must not depend on the current state $z$, so that it gives
a weight-space trust region. Then every natural output metric on one gate is a
constant times $|\Delta z|$:
- Hilbert distance on $(s,1-s)$ is exactly $|\Delta z|$.
- Fisher–Rao distance is at most $\tfrac12|\Delta z|$.
- Euclidean distance on $s$ is at most $\tfrac14|\Delta z|$.

The bounds are tight at $z=0$. So "Hilbert or not" is the wrong question for a
single gate. The real choices are two:
- **(i)** the norm *across* gates, which the consumer fixes;
- **(ii)** whether to use a state-dependent metric, such as Fisher weight
  $\sigma'(z)$ or Euclidean weight $\sigma'(z)^2$.

A state-dependent metric gives a natural-gradient-type optimizer that moves
saturated gates further in logit space. It is the only sigmoid-specific
optimizer that falls out, and it is risky because the step scales like
$1/\sigma'$.

**1b. The consumer's norm fixes the weight-space geometry. [DERIVED]**
For gates $z=Wx$ with $\|x\|\le R$, the norm the consumer uses across gates
determines the optimizer:
- **$\ell_\infty$ across gates** (each gate is a separate decision or loss):
  $\max_e|\Delta z_e|\le R\max_e\|\Delta w_e\|$, so the ball is a max-row-norm
  ball and the optimizer is **RowNorm**.
- **$\ell_2$ across gates** (the gated vector feeds a linear map and the
  residual stream): $\|\Delta z\|_2\le R\|\Delta W\|_{op}$, so the optimizer is
  **Muon**.
- **$\ell_1$ across gates** (summed losses, unnormalized mixtures): the
  $\|\cdot\|_{2\to1}$ norm, which is intractable; it is handled with mass
  weights (1c).

**1c. Sigmoid LM head: the softmax geometry carries over exactly. [DERIVED, `check_sigmoid_head.py`]**
With one-hot target $c$, summed BCE is
$$L_c=\sum_v\mathrm{softplus}(z_v)-z_c \qquad\text{vs. softmax}\qquad L_c=\mathrm{logsumexp}(z)-z_c .$$
Only the "partition" term differs. Hence:
- *Target spread:* $\max_c\Delta L_c-\min_c\Delta L_c=\|\Delta z\|_{\mathrm{var}}$
  exactly, the same quantity as softmax's Hilbert distance. So the row
  diameter, centering and projected RowNorm all carry over unchanged.
- *Loss change:* let $\bar m=\sum_v\int_0^1\sigma(z_v+t\Delta z_v)\,dt$. Then
  $|\Delta L_c|\le\bar m\,\|\Delta z\|_{\mathrm{var}}+|\bar m-1|\,|\Delta z_c|$.
  At calibrated mass ($\bar m=1$) this is exactly softmax's bound
  $|\Delta L_c|\le\mathcal H$.
- *Common shift:* $\partial L/\partial c=m-1$. At calibrated mass the common
  shift is a first-order null direction, as in softmax. Unlike softmax, it is
  also a restoring direction with curvature $\sum_v\sigma'(z_v)$.
- *Initialization:* set the bias to $\beta_v=\mathrm{logit}(p_v)$ (unigram), so
  $m\approx1$ from the first step.
- *Next-token distribution:* condition the product of Bernoullis on exactly
  one true token. Since $\sigma(z_c)\prod_{v\ne c}(1-\sigma(z_v))\propto e^{z_c}$,
  this gives exactly $\mathrm{softmax}(z)$. A sigmoid head is therefore
  evaluated with the softmax CE of its own logits.
- *Training loss:* summed BCE $=$ softmax CE $-\log P_{\text{model}}(\text{exactly one token true})$.
  The extra term is about 1 nat at $m\approx1$. It pulls predictions toward
  one-hot, so a sigmoid head should trail softmax in CE.

**1d. Multiplicative gates: Hilbert is the wrong check. [DERIVED]**
For $o'=o\odot\sigma(z)$ followed by $W_O$ and the residual stream:
$$\|W_O(o\odot\Delta s)\|\le\tfrac14\,\|W_O\|_{op}\,\|o\|_\infty\,R\,\|\Delta W_g\|_{op}.$$
That is a spectral geometry, which points to **Muon**.

The Hölder step can be paired the other way, however:
$\|o\odot\Delta s\|_2\le\|o\|_2\,\|\Delta s\|_\infty$ gives a max-row-norm
geometry, which points to **RowNorm**. Which pairing is tighter depends on
how spread out $o$ and $\Delta s$ are. So the theory does not settle this
case. It is an empirical question (§5, probe 1).

**1e. The Hilbert metric of the sigmoid's own output space. [DERIVED, `check_cube_hilbert.py`]**
$n$ gates live in the open cube $(0,1)^n$, which is convex and so has its own
Hilbert metric. For any polytope, the Hilbert metric equals the
max-minus-min of the log-ratios of its facet functionals. For the cube this is
$$d_{\text{cube}}(s,s')=\max-\min\ \text{over}\ \Big\{\log\tfrac{s_v}{s'_v},\ \log\tfrac{1-s_v}{1-s'_v}\Big\}_{v},\qquad \|\Delta z\|_\infty\le d_{\text{cube}}\le2\|\Delta z\|_\infty .$$
- Matches the cross-ratio definition to $9\times10^{-12}$.
- The ratio stays within the stated bounds: observed range $[1.000,\,1.967]$.
- It equals the largest gap between the changes in per-gate, per-label log
  loss.

If one insists on Hilbert, per-gate $\ell_\infty$ is therefore the canonical
choice, not the joint law (whose Hilbert distance is $\|\Delta z\|_1$). But it
is only the right check when each gate's output is scored by its own log loss.

## 2. Router results that survive (normalized DeepSeek-V3 gates)

**R1 [DERIVED].** The normalized gates are
$g=\mathrm{softmax}_S(\log\sigma(z))$, with gradient
$\partial L/\partial z_e=(1-s_e)\,g_e\,a_e$, where $a_e$ is the gradient with
respect to $g_e$ minus its $g$-weighted mean.
- Anchor B's (LLM360 math bank) formula is missing the factor $1/\sum_S s$.
- A selected gate's gradient is small exactly when $s_e\to1$ or
  $s_e\ll\sum_S s$.

**R2 [DERIVED].** Shifting all logits together has gradient
$-\mathrm{Cov}_g(s,a)$. It also strictly lowers sharpness:
$$\mathcal H(g,\mathrm{unif})=\int_{z_{\min}}^{z_{\max}}\big(1-\sigma(u+c)\big)\,du .$$
So the common shift is a real control on routing sharpness, not a null
direction.

**R3 [DERIVED, tight].** Let $\delta s$ be the largest spread of selected
scores along the step. Then
$$\mathcal H(g,g')\le\max_{e,f\in S}\Big[|\Delta z_e-\Delta z_f|+\delta s\cdot\min(|\Delta z_e|,|\Delta z_f|)\Big].$$
This is the LM-head diameter geometry when selected scores are close
($\delta s\to0$). As they spread, the common shift gets more expensive. Because
the consumer is a linear mixture (§0), TV is the tighter check;
$\mathrm{TV}\le\tanh(\mathcal H/4)$.

**R4 [DERIVED].** Logit-space selection $\text{top-}k(z+b)$ is exactly
invariant to common drift: 0 of 5,000 random cases changed, against 2,298 of
5,000 for score-space selection.

**R5 [DERIVED for exact polar].** Muon's common row is bounded by
$\gamma/\sqrt E$. With NS5 (five-step Newton–Schulz) this becomes about
$1.2\,\gamma/\sqrt E$.

**R6.** Anchor B's `sat_frac` counts all pairs, at least 94% of them
unselected. Its fitted law cannot identify the sign of the mean logit.

## 3. Toy router probe (CPU, pre-registered, 36 runs)

Router-only training, $d=128$, $E=32$, $k=4$, 3 seeds. The main confound:
the balancing bias fights an imbalanced teacher. Results:
- Step bounds and gradient identities held.
- The drift-ordering prediction **failed**; the drift was a learned level.
- Centered RowNorm was worse than RowNorm (MSE .1523 vs .1361, beyond 2 std).
- Adding an explicit level recovered .1355, in 3 of 3 seeds but within noise.

Consistent with R2: keep the common shift, or make it an explicit
parameter. Not evidence about LM loss.

## 4. What changed versus the earlier drafts

- Gated-attention gate: the earlier recommendation was RowNorm, from the
  per-gate Hilbert view. It is now **Muon**, from the consumer's ℓ2 view.
- Sigmoid LM head: the earlier bound was "plain RowNorm with
  $(1+m)\|\Delta z\|_\infty$". It is now **projected RowNorm with centering,
  exactly as for softmax**, plus one mass coordinate. This is the strongest
  result of the three revisions.
- Router: Hilbert is demoted to a conservative stand-in for TV. R1–R4 remain.

## 5. Next probes, cheapest first

1. **Gated-attention output gate at 190M (our codebase, one extra
   `Linear`).** Train $W_g$ with Muon, RowNorm or AdamW. This directly tests
   "consumer ℓ2 → Muon" against "per-gate Hilbert → RowNorm".
   **[HYPOTHESIS: Muon ≥ RowNorm]**
2. **Sigmoid LM head at 190M.** Projected RowNorm at the softmax-head
   learning rate, comparing the unigram-logit bias with zero bias.
   **[HYPOTHESIS: with the calibrated bias it trains at the softmax learning
   rate with no retuning; with zero bias it does not]** Perplexity needs
   normalized $\sigma(z)$ or BCE reporting; this must be decided before
   running.
3. **Router (R2–R4).** Our codebase has no MoE; anchor B's stack is the
   cheapest place to test.

## 6. Dropped (red-team, verified)

- The claim that anchor B's telemetry shows negative logits or common-mode
  alignment.
- "Negative saturation never freezes selected gates."
- "A common shift is the cheapest way to sharpen."
- The logit-space gate floor and the churn bound as stated.
- The decay bound using the current $s$.
- Learning-rate transfer as $1/\sqrt d$. The paper's tuned head learning rates
  scale as $1/d$.
- "AdamW's level bound is $\sqrt d$ larger."
- GateNorm presented as *the* derived optimizer.
- The ×2 sigmoid-attention learning-rate budget.
- The drift ordering.
- Applying the "correction" to anchor B's $E/k=64$ routers.

## Check scripts (local scratch, not committed)

Kept in a local scratch directory (not part of the repository):
- `check_identities.py`, C1–C10b
- `check_identities_2.py`, C11–C16
- `check_router_bound.py`, R3
- `check_cube_hilbert.py`, 1e
- `check_sigmoid_head.py`, 1c
- `toy/`, `redteam/`
