# RGCone

**Spatial Error Redistribution in Physics-Informed Generative Models**

[Physical supervision](#physical-supervision-for-cell-averages) · [Mechanism](#why-the-same-shift-helps-one-region-and-hurts-another) · [RGCone](#regional-optimization-with-rgcone) · [Results](#results-on-generated-fields) · [Quick start](#quick-start) · [Reproduction](#reproduction)

**Can more accurate physics make a prediction worse?** In our UAV acoustics study, calibrating a local physical target reduces prediction MAE by **0.0501 dB** in the supervised band but increases it by **0.0811 dB** closer to the source. Citywide MAE changes by just **+0.0011 dB**.

We build physical targets for cell averages and trace how local changes spread during generation. **RGCone** uses regional gradients to steer physical supervision in flow matching and diffusion. **RGCone+** allocates predicted gains across regions in flows.

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="assets/feedback.png">
    <img src="assets/feedback.svg" width="100%" alt="Nine horizontal sections of one final sound field. Switching velocity in the orange shell changes the blue core.">
  </picture>
</p>

**A response outside the intervention.** We start two trajectories from identical noise. One follows the baseline flow throughout. At each of 20 Euler steps, the other switches to a second flow’s velocity only in the orange shell at 10–20 m. Both models remain frozen. The mean sound pressure level (SPL) inside 10 m rises in **all ten validation cities**, by 0.0419 dB on average across cities and two seeds. The animation scans nine heights of one final field. Each square represents a 5 m cell.

[Figure code](examples/feedback.py) · [City responses](results/offset.csv)

## Physical supervision for cell averages

Each 5 m cell stores mean-square pressure averaged over its air volume. This observation retains the effects of interference but loses the phase needed to evaluate a complex Helmholtz residual. We use ray power balance to construct a direct-sound target in the same units as the observation.

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="assets/physical.png">
    <img src="assets/physical.svg" width="90%" alt="Ray tube area, two sets of 16 receivers in a cell, and a common shift that changes the pair mean while preserving the difference.">
  </picture>
</p>

Geometric spreading supplies the training reference. Dynamic ray tracing provides a second estimate of the ray tube area for comparison. We average pressure squared over the same receivers as the Gaussian beam tracing (GBT) solver before converting to decibels. GBT supervises the entire field. The additional physical loss acts on the mean level of adjacent visible cells at 10–20 m.

Direct sound alone can overestimate or underestimate the full field. Subtracting the average bias of **0.133 dB** reduces physical target MAE from 0.1588 to 0.0658 dB across 10,020 training pairs. This calibration produces the opening result on ten flow test cities with one paired draw per seed.

<details>
<summary>Power balance, cell averaging and the offset control</summary>

For power $P$, acoustic impedance $Z$ and ray tube area $A$, direct mean-square pressure is $PZ/A$. Geometric spreading approximates area per launch solid angle by squared path length. Dynamic ray tracing estimates it from neighboring ray variations.

The center panel shows the horizontal coordinates of two independently scrambled Sobol sets in one cell. We use air-volume quadrature weights to average the samples. For mean-square pressure $m$, the smooth training level is $\ell(m)=10\log_{10}(1+m/p_0^2)$ with $p_0=20$ µPa.

Adding the same offset to two levels shifts their mean $(\ell_i+\ell_j)/2$ and preserves their difference $\ell_j-\ell_i$. We average geometric minus GBT pair means within each training city, then weight the 80 cities equally. Calibration lowers target MAE in 76 cities.

[Receiver coordinates](results/receivers.csv) · [Calibration records](results/calibration.csv)

</details>

[Figure code](examples/diagnostics.py) · [Physical targets](rgcone/acoustics.py)

## Why the same shift helps one region and hurts another

To isolate the common bias, we reverse the intervention. We **add 0.133 dB** to GBT pair targets at the same locations. Both generators improve near the source and lose accuracy in the other two bands.

| Change in MAE, shifted GBT minus GBT (dB) | 0–10 m | 10–20 m | 20–40 m | City |
|---|---:|---:|---:|---:|
| Flow matching | −0.0992 | +0.0458 | +0.0433 | −0.0124 |
| VP diffusion | −0.1053 | +0.0948 | +0.0732 | −0.0022 |

Negative values indicate improvement. Each row averages ten validation cities, three training seeds and eight paired noise draws. The opening experiment switches from the original GBT flow to the shifted GBT flow.

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="assets/redistribution.png">
    <img src="assets/redistribution.gif" width="100%" alt="As the output shift grows, near-source underprediction decreases. Supervised MAE dips then rises. Outer MAE rises immediately.">
  </picture>
</p>

The animation interpolates between the two fitted flow outputs using one paired draw per city and seed. The markers show signed mean errors. The curves follow changes in MAE. For a fixed output shift scaled by $\beta$, the regional response separates into an initial slope and an overshoot term.

$$
\Delta_R(\beta)=\beta D_R+C_R(\beta).
$$

- **Near the source**, the upward shift compensates for underprediction.
- **At 10–20 m**, small shifts help. As predictions cross the reference, overshoot erodes and eventually reverses the gain.
- **At 20–40 m**, the initial slope is positive. No positive scaling of this direction improves outer MAE.

<details>
<summary>Derivation of the regional error criterion</summary>

Let $e_i$ be the initial signed SPL error and $d_i$ the observed shift at cell $i$. Define $\gamma_i=\mathrm{sign}(e_i)d_i$ for nonzero errors and $\gamma_i=|d_i|$ otherwise. For $\beta\geq 0$, expanding $|e_i+\beta d_i|-|e_i|$ on either side of a zero crossing gives

$$
D_R=\frac{1}{|R|}\sum_{i\in R}\gamma_i,
$$

$$
C_R(\beta)=\frac{2}{|R|}\sum_{i\in R}\max(0,-\beta\gamma_i-|e_i|).
$$

The crossing term is nonnegative and vanishes for sufficiently small positive shifts. Some positive scale improves regional MAE exactly when $D_R<0$. The supervised and outer slopes are −0.0123 and +0.0324 dB, respectively. Their full shifts increase MAE by similar amounts, 0.0413 and 0.0443 dB.

[Initial slopes](results/slopes.csv) · [Signed errors](results/bias.csv) · [Decomposition](rgcone/response.py)

</details>

[Figure code](examples/animate.py) · [Interpolation data](results/interpolation.csv)

## How local changes propagate during generation

Shared parameters can couple distant cells even in a single-pass network. Iterative generation adds another route. A change in the field alters the input to later velocity evaluations. Freezing the weights isolates this **state feedback**.

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="assets/propagation.png">
    <img src="assets/propagation.svg" width="95%" alt="A two-step illustration of spatial feedback and a separate all-cell intervention during the last seven Euler steps.">
  </picture>
</p>

To first order, each Euler step of size $h$ propagates the accumulated change $z_k$ and injects a new perturbation $q_k$.

$$
z_{k+1}=(I+hD_xv_k)z_k+hq_k,\qquad z_0=0.
$$

In the spatial switch, $q_k$ is the masked velocity difference. Direct accumulation ignores the state derivative and predicts zero change outside the shell.

A separate timing experiment switches **all cells for the final seven steps**. On ten test cities and two seeds, the forecast MAE for the inner mean SPL shift falls from **0.03921 to 0.00290 dB** with state feedback. Rescaling the direct sum on validation cities gives 0.00857 dB. Propagation improves on this fitted baseline in eight test cities.

[Figure code](examples/propagation.py) · [Switch and forecast](rgcone/response.py) · [Test records](results/late.csv)

## Regional optimization with RGCone

A parameter update along $w$ injects $q_k=D_\theta v_k\,w$ into the same recurrence. The update can therefore affect many cells immediately.

The Jacobian $T$ maps parameter perturbations to endpoint level changes. Let $b_r$ and $b_p$ denote loss gradients in level space for region $r$ and the physical target. Backpropagation gives the parameter gradients $g_r$ and $g_p$. The predicted regional gain per unit step along $-g_p$ is

$$
g_r^\top g_p=b_r^\top TT^\top b_p.
$$

The operator $TT^\top$ couples the local physical target to other regions. A regional product can be negative even when the pooled product is positive. In 8,000 replayed flow updates, pooling missed **57.4%** of the updates with a regional conflict (2,907 of 5,061).

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="assets/projection.png">
    <img src="assets/projection.svg" width="100%" alt="An analytic example where projection removes two conflicts and gain allocation increases mean predicted descent at the same norm.">
  </picture>
</p>

**RGCone** projects the physical gradient against each regional gradient in turn. **RGCone+** maximizes predicted mean regional descent within the projected norm budget while retaining at least 90% of positive projected physical descent. In the analytic example, mean predicted gain rises from 0.190 to 0.333 and then 0.507.

<details>
<summary>Projection rule and implementation</summary>

Starting from the physical gradient $d=g_p$, RGCone applies a one-sided PCGrad projection for each nonzero regional gradient.

$$
d\leftarrow d-\frac{\min(0,d^\top g_r)}{\Vert g_r\Vert_2^2}g_r.
$$

Three passes visit the inner, supervised and outer bands in order. On 2.80% of replay steps, at least one regional cosine remained below −0.001 after projection. We cap the physical contribution at 25% of the data gradient norm before adding the separate far-field gradient.

[Regional solver](rgcone/directions.py) · [Gradient assembly](rgcone/update.py) · [Method diagram](assets/method.png)

</details>

[Figure code](examples/projection.py) · [Replay records](results/conflicts.csv)

### Results on generated fields

**Flow matching.** On test cities, RGCone achieves the lowest supervised MAE among the four methods below. RGCone+ achieves the lowest outer MAE, improving on RGCone at every seed on both splits. The three-band score weights the bands equally.

| Test MAE (dB) | 0–10 m | 10–20 m | 20–40 m | Three bands | City |
|---|---:|---:|---:|---:|---:|
| Raw + Region | **0.14408** | 0.17301 | 0.24469 | 0.18726 | **0.87982** |
| Raw + Weighted Region | 0.14894 | 0.16436 | 0.24215 | 0.18515 | 0.87995 |
| RGCone | 0.15168 | **0.15354** | 0.24819 | **0.18447** | 0.88314 |
| RGCone+ | 0.15962 | 0.16795 | **0.23385** | 0.18714 | 0.88080 |

Relative to weighted supervision, RGCone lowers supervised MAE by 0.0108 dB and raises outer MAE by 0.0060 dB. The three-band difference is −0.00068 dB with a paired 95% city bootstrap interval of [−0.00334, +0.00193].

**Variance-preserving (VP) diffusion.** With identical shifted GBT targets, RGCone lowers validation three-band MAE from 0.2334 to 0.2006 dB, a **14.0% reduction**. All ten cities improve after seed averaging. Unshifted GBT gives 0.2125 dB. Both comparisons use three seeds and eight paired draws per city.

## From gradient gains to generated fields

How often does a predicted gain survive the optimizer and a full generation trajectory?

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="assets/transfer.png">
    <img src="assets/transfer.svg" width="90%" alt="AdamW improves ranking forecasts at 80 replay states. Short and full rollout rankings agree most often in the outer band.">
  </picture>
</p>

**One optimizer step.** At 80 shared training states, we reevaluate the mean regional Huber loss after each candidate update. Using the AdamW displacement improves the number of correct rankings from **58 to 75**. RGCone+ itself gives lower loss at 58 states.

**Full generation.** We compare four steps from an interpolated training state with 20 steps from noise on 80 training cities at each final seed-zero checkpoint. Mean-loss rankings agree in 69 cities at the RGCone checkpoint and 63 at RGCone+. At the latter checkpoint, always selecting RGCone+ succeeds in 65 cities. The outer band has the most stable rankings at both checkpoints.

[Figure code](examples/diagnostics.py) · [Replay probes](results/probes.csv) · [Rollout comparisons](results/transfer.csv)

## Quick start

Run the analytic projection example on CPU from the repository root with Python 3.10 or newer.

~~~bash
python -m pip install -e ".[paper]"
python -m examples.figure5
~~~

For another model, supply flat gradients in the same parameter order. Set `gain=True` for the flow extension.

~~~python
from rgcone import regional_update

auxiliary = regional_update(physical, regions, data, gain=False)
total = data + auxiliary + far
~~~

## Reproduction

~~~bash
python reproduce.py
python -m unittest discover -s tests -v
~~~

The saved [numerical records](results/README.md) reproduce Tables 1–4, the diffusion comparison and selected diagnostics without weights or acoustic solvers. The [training guide](docs/methods.md) includes a synthetic CPU example, the prepared data format and [figure commands](docs/methods.md#repository-figures). Repeating acoustic training requires the original city volumes. Tracing solvers and trained weights are external to this package.

## Acknowledgments

We thank the teams behind [Flow Matching](https://github.com/facebookresearch/flow_matching) and [DDPM](https://github.com/hojonathanho/diffusion) for sharing their reference implementations of flow matching and variance-preserving diffusion.
