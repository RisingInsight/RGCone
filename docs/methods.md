# Reproduction and training guide

## Map from the paper to the implementation

| Paper | Entry point | Input or convention |
|---|---|---|
| Section 3 and Appendix B | [acoustics.py](../rgcone/acoustics.py) | Ray lengths and normalized quadrature weights, or precomputed pair levels |
| Proposition 1 | [decomposition](../rgcone/response.py) | Fixed signed residual and observed shift in dB |
| Section 4.3 | [switch](../rgcone/response.py) | Two frozen velocity fields, shared noise, cell mask and zero-based step indices |
| Sections 5.1–5.3 | [directions.py](../rgcone/directions.py) | Gradients before the optimizer |
| Appendix C | [training.py](../rgcone/training.py), [fields.py](../rgcone/fields.py) | Flow state, endpoint and regional masks |
| Appendix J | [vp.py](../rgcone/vp.py) | VP velocity prediction and deterministic DDIM |
| Tables 1–4 | [reproduce.py](../reproduce.py) | Released paired scores and training probes |

The forecast in Figure 4b switches the supervised band for all 20 steps. Figure 4c switches all receivers at steps 13 through 19. The centered difference uses the baseline velocity at the state plus and minus 0.05 times the tangent. The four outputs of switch are amplitude states. Decode each as scale times squared amplitude before computing sound levels.

## CPU example

Run from the repository root after installation. Choose an unused output directory. The fixture contains small tensors with the same layout as the model inputs. Its repeated volumes exercise a single optimizer step per stage and have no scientific interpretation.

~~~bash
python -m examples.synthetic demo
python -m examples.train flow demo/rt demo/flow-rt --epochs 1
python -m examples.train flow demo/gbt demo/flow-plus --parent demo/flow-rt/ema.pt --method rgcone_plus --reference geometric --epochs 1
python -m examples.evaluate demo/flow-plus/ema.pt demo/gbt demo/flow.csv --draws 1
python -m examples.train vp demo/rt demo/vp-rt --epochs 1
python -m examples.train vp demo/gbt demo/vp-projected --parent demo/vp-rt/ema.pt --method rgcone --reference shift --epochs 1
python -m examples.evaluate demo/vp-projected/ema.pt demo/gbt demo/vp.csv --draws 1
~~~

## Prepared acoustic data

The original training used 2,400 RT fields and 100 GBT cities. The GBT split is 80 train, 10 validation and 10 test by parent geometry. The 80 training layouts occur in RT pretraining. Both held-out sets are excluded from pretraining. Separate each split into its own directory. Use a consistent filename order for all comparisons. The loader reads one trusted tensor dictionary per .pt file, in lexical order.

For the acoustic study each field covers 500 × 500 × 120 m with 5 m cells. Scalar tensors have shape [1,1,24,100,100] ordered by batch, channel, z, y, x. Use float32 except for masks and indices.

| Key | Meaning |
|---|---|
| energy | Air-volume mean-square pressure in Pa². Average the two quadrature replicates before encoding |
| mask | Boolean air mask including partially occupied cells |
| valid | Boolean supervision mask restricted to valid air cells |
| spatial | [1,6,Z,Y,X] air fraction, signed distance divided by 500 m, local sound speed divided by 340 m/s, then x, y, z displacement from the source divided by 500 m |
| context | [1,16] global descriptor in the order below |
| source | Integer flat index of the centered source cell |
| edges | For adaptation, int64 [E,2] full-grid flat indices with x varying fastest |
| geometric_db | [E] raw geometric pair targets |
| gbt_db | [E] GBT pair targets on the same edges |

The context contains domain lengths and source coordinates divided by 500 m, peak pressure at 1 m divided by 0.1 Pa, frequency divided by 1 kHz, reference sound speed divided by 340 m/s, density divided by 1.21 kg/m³, absorption in dB/m, the ground indicator, reflection order and three cell spacings divided by 5 m.

Compute geometric cell references with direct_reference using traced direct-path lengths in metres, the receiver to source sound-speed ratio, absorption in dB/m and two sets of normalized receiver weights. The last two dimensions index replicate and quadrature point. Supplying nonzero transverse area per launch solid angle gives the DRT comparison. Training uses geometric spreading. The original ray paths, quadrature construction and transport selection come from external solvers.

Use only uniquely oriented, face-adjacent, fully air-filled pairs at 10–20 m with valid labels and clear direct paths. In each replicate more than half the terminating receiver weight must pass through the same upstream cell. Compute geometric_db and gbt_db with pair_targets on the resulting cell means. Code stores 10 log10(M + 4e-10) relative to 1 Pa². The paper subtracts an additional constant for the SPL reference. That constant cancels in pair residuals and regional differences. Do not supply absolute dB SPL targets to the loader.

## Training runs

The following commands need separately prepared acoustic data. Every model uses its own RT pretraining EMA. Replace the data paths with the appropriate directories.

~~~bash
python -m examples.train flow data/rt runs/flow-rt --device cuda:0
python -m examples.train flow data/train runs/flow-cone --parent runs/flow-rt/ema.pt --reference geometric --method rgcone --device cuda:0
python -m examples.train flow data/train runs/flow-plus --parent runs/flow-rt/ema.pt --reference geometric --method rgcone_plus --device cuda:0
python -m examples.evaluate runs/flow-cone/ema.pt data/validation runs/flow-val.csv --device cuda:0
python -m examples.train vp data/rt runs/vp-rt --device cuda:0
python -m examples.train vp data/train runs/vp-cone --parent runs/vp-rt/ema.pt --reference shift --method rgcone --device cuda:0
python -m examples.evaluate runs/vp-cone/ema.pt data/validation runs/vp-val.csv --device cuda:0
~~~

Use a fresh output directory for each run. Repeat adaptation with --repeat 0, 1 and 2. Use --draws 1 for Table 1 and the default eight draws for Tables 2 and 3. Each evaluation draw uses noise seed 981 + zero-based city index + 1000 times the draw index. Match the same city order across methods. The single-run evaluator records actual seeds. The archived flow score table uses their indices.

| Paper arm | Generator | Reference | Method |
|---|---|---|---|
| Raw | Flow | geometric | raw |
| Calibrated | Flow | calibrated | raw |
| Same-edge GBT | Both | gbt | raw |
| GBT + δ or Shift | Both | shift | raw |
| Raw + Pooled | Flow | geometric | pooled |
| Raw + Region | Flow | geometric | direct |
| Raw + Weighted Region | Flow | geometric | weighted |
| RGCone | Flow | geometric | rgcone |
| RGCone+ | Flow | geometric | rgcone_plus |
| RGCone | VP | shift | rgcone |

Calibration subtracts the training-city mean offset from geometric pair means. Shift adds it to GBT pair means. For different data, estimate the offset on training cities before adapting the models.

RT pretraining uses Adam, 200 warmup steps, peak learning rate 0.001 and effective batch size 32. GBT adaptation uses AdamW at 0.0001 with zero weight decay, one city per update. Both stages use 100 epochs and EMA decay 0.99. The portable runner accumulates RT gradients one city at a time and saves a final EMA for evaluation. Original runs used dataset-specific loaders, microbatching and checkpoint infrastructure. The compact runner implements the objectives and schedule. It does not replicate those runtime details or guarantee bitwise retraining.

For flow, the time-weighted pair and regional losses share a differentiable endpoint with 1, 2, 3 or 4 Euler steps in successive quarters of training. For VP the signal power weights clean-estimate losses. Source and far losses use a single estimate. The data gradient includes the 0.01 source term. The physical contribution is capped at 25% of the data norm before adding the separate 0.013 far gradient. VP also clips the assembled gradient to norm 1. The far training mask uses distances strictly greater than 160 m. The corresponding reporting bin starts at 160 m.

RGCone cycles over inner, supervised and outer regional half-spaces three times. This finite procedure can leave residual conflicts. RGCone+ maximizes predicted mean descent in the reduced gradient span at no greater norm, preserving at least 90% of positive projected physical descent. It checks the regional lower bounds and returns the original direction when the candidate fails the checks. These are local comparisons before AdamW. The replay records measure how the rankings change after the optimizer.

## Attribution

The conditioned 3D network adapts the Darcy U-Net of Baldan et al., *Physics vs Distributions: Pareto Optimal Flow Matching with Physics Constraints*, ICLR 2026. The adaptation uses volumetric kernels, spatial attention and acoustic conditioning. See the [upstream license](PBFM-LICENSE). The half-space projection follows Yu et al., *Gradient Surgery for Multi-Task Learning*, NeurIPS 2020. The paper describes the regional references and constrained gain objective.

The included Apache license applies to the upstream material. No additional license grant for the study code, records or figures is made in this review copy.

## Repository figures

The illustrations use Times New Roman. The SVG labels are stored as outlines for consistent rendering across devices. Only regeneration requires the regular and bold faces to be installed locally. With the paper dependencies installed, run these commands from the repository root.

~~~bash
python -m examples.feedback
python -m examples.animate
python -m examples.propagation
python -m examples.projection
python -m examples.diagnostics
~~~

- [Spatial response](../examples/feedback.py) scans the final SPL shift in one validation city at nine heights. The horizontal source plane reproduces Figure 4a. Each square is a 5 m cell and the plus sign locates the excluded source. All heights share the same color scale. The mask is defined by 3D distance to the source. Its horizontal cross-section changes with height. The footer averages the inner response over ten validation cities and two seeds.
- [Error redistribution](../examples/animate.py) draws the three curves from 201 interpolation samples. The animation pauses at the sampled minimum in the supervised band. The shading spans the inner and supervised curves, and the signed bars use a common scale. The interpolation is between outputs of two fitted models.
- [Regional gains](../examples/projection.py) computes the three directions with the same solver as the command-line example. The moving arrow connects their endpoints for illustration. The green wedge shows where the norm and regional constraints permit at least 90% of the projected physical descent in this example. The bars show the exact directional products at each solution.
- [Generation dynamics](../examples/propagation.py) illustrates the spatial switch and reports the separate late-window forecast errors from paired test records.
- [Physical supervision and update rankings](../examples/diagnostics.py) builds the [cell supervision](../README.md#physical-supervision-for-cell-averages) and [update ranking](../README.md#from-gradient-gains-to-generated-fields) figures from local receiver coordinates, paired probe losses and rollout comparisons.
