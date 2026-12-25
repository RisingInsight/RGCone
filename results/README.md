# Numerical records

All level errors and shifts are in dB. Relative L2 is dimensionless. Training probes report loss differences. City indices are local to each export and split. Pair methods within a file using their shared keys.

| File | Unit of observation | Paper |
|---|---|---|
| receivers.csv | Horizontal coordinates in metres from the lower corner of one example cell, grouped by Sobol set | Figure 2 |
| calibration.csv | One row per GBT training city, with eligible pair count, signed geometric bias and two mean absolute errors | Figure 1, Appendix B |
| single.csv | Test city × flow seed index × method, one paired draw | Table 1 |
| draws.csv | Generator × split × city × seed × noise draw × method | Tables 2, 3, 18, 22 |
| conflicts.csv | One flow replay step, three regional dot products, pooled product and largest remaining negative cosine magnitude | Figure 1c, Table 15 |
| probes.csv | Four candidate directions at each of 80 steps from a separate replay | Tables 4 and 5 |
| transfer.csv | RGCone+ minus RGCone at a frozen checkpoint, one training city and one band | Table 6 |
| interpolation.csv, slopes.csv | Saved error changes on the 201-point output interpolation and the initial slopes | Figures 3 and 8 |
| bias.csv | Signed mean SPL error at each interpolation weight, averaged over the same city and seed pairs | Figure 3 companion |
| spatial.csv | Horizontal slice of the GBT offset response after 20 steps in one validation city, averaged over two seeds | Figure 4a |
| slices.csv | Nine 9 × 9 horizontal sections of the same final SPL shift, ordered by source-relative height from −20 to +20 m in 5 m steps. Rows and columns increase along y and x. The center plane matches spatial.csv. The excluded source is NaN. | Figures 4a and 9 |
| geom.csv, offset.csv | Spatial switch at 10–20 m for 20 steps, one row per validation city averaged across two seeds | Figure 4b |
| late.csv | Late switch at all receivers for seven steps, one row per test city and seed | Figure 4c |
| scaled.csv | Rescaled direct forecasts for the same ten test cities, with one column per training seed | Figure 4c companion |

## Pairing

Flow seed indices 0, 1 and 2 correspond to 4182704337, 1174785599 and 1100562094. Diffusion rows store the actual seeds 3407, 3507 and 3607. The two generators have distinct pretrained parents. For each split and generator, all compared methods use the same sampled noise per city and seed.

The repeated evaluation includes 2,880 flow fields and 720 VP validation fields. The three far-distance columns are available only for flow. GBT and Shift use the same GBT pair targets with offsets 0 and +0.132875658 dB, respectively. The RGCone label uses geometric targets in the flow comparison and shifted GBT targets in diffusion. The weighted baseline uses weights 1, 3 and 1 in order of increasing distance.

Average errors across draws and training seeds within each city. Use equal weight per city. Intervals are pointwise percentiles from paired city resampling conditional on the fitted models. The resampling seed is 3407, with 10,000 resamples for the flow comparison and 20,000 for VP. Earlier development included inspection of test scores. The draws share trained models and geometries.

## Diagnostics

For each candidate, the three columns under each prefix in probes.csv measure inner, supervised and outer responses. The prefix pre denotes the negative directional product, adam uses the AdamW displacement relative to the base step, and actual uses reevaluated losses relative to that same base. Compare directions by subtracting candidate scores within each step. Negative differences favor the first candidate. In transfer.csv the label middle denotes the supervised band and three is the mean of the three regions.

In spatial.csv, columns increase along x and rows increase along y, in 5 m increments from −20 to +20 m. The missing central entry marks the source. The map uses the same 0 to 0.16 dB scale as Figure 4. The inner mean in offset.csv includes the full three-dimensional region.

In late.csv, the first ten rows correspond to seed 0 and the next ten to seed 1. The columns of scaled.csv follow the same city order. Each scaling coefficient is a least-squares slope through the origin fitted on validation cities for that seed and window. The plotted error is the mean absolute difference from the observed shift across all 20 pairs.

The data support numerical aggregation and plotting. They omit raw acoustic arrays, optimizer states and field samples. Figure 3 uses the original single draw. Table 2 uses eight draws. See the [figure commands](../docs/methods.md#repository-figures) to regenerate the animations.
