# Dev19 LiH boundary and localization protocol

Freeze the comparison before fitting or seeing new electronic reference
data. Dev18 passed its aggregate interior target and missed the edges.
Keep LiH, both orbital bases, the 41 training lengths, centered axial
coordinate, all-electron FCI, five singlets, four-state target, degree-five
source Hamiltonian and nested K = 2,4 residual pivot unchanged. No BeH₂
calculation in this experiment.

## Four selections per basis

Cross two scoring rules with two representations. Measure each selection
separately. Use the same individual overlaps, physics and training split
wherever possible.

- Pooled scoring reproduces dev18. Use the 37 central indices 2 through 38
  and both distances of its 77-link training estimate. The pooled global
  choices must reproduce dev18 (five landmarks at degree 7 in STO-3G,
  ten at degree 11 in 6-31G).
- Regional scoring uses all 79 first- and second-neighbor pairs. At each
  distance compute symmetric losses at all centers with both neighbors.
  Interpolate each band in grid index using six consecutive centers
  starting at floor(index) minus two, clipped to the available range.
  This involves short extrapolation near the endpoints. Use the dev18
  two-distance expression to estimate loss at h = 0.006 Å. Evaluate the
  short-bond region at indices 0.48, 0.98, 1.48, 1.98, 2.48 and the long-bond
  region at their reflections around index 20. Evaluate the interior at
  indices 3 through 37. Score each region separately. These estimates
  use no additional electronic geometries.
- Global models use scaled Chebyshev features through degrees 5, 7, 9, 11,
  13 and 15. Local models use open uniform B-splines on the whole training
  interval with simple interior knots. Use odd degrees starting at 3 for
  5, 9 or 13 intervals, up to 16 coefficients per fitted scalar (degree
  plus intervals). Order by increasing coefficient count then increasing
  degree. Each local design has an equal-size global control.
- Score the maximum relative L1 error across the ground state and mean
  of roots 3 and 4, derivative and finite predictions, and all regions
  defined by that scoring rule. Divide summed absolute error by summed
  reference loss within each group. Use the first landmark count from 5
  through 16 with projection residual at most 2.5e-5 and any score strictly
  below 0.04%. Take its first passing design in the order above. Charge
  the union of scoring links and acquired columns. At exhaustion report
  the lowest-scoring eligible fit only as a failed diagnostic, charging
  the full cap. Stop explicitly if no prefix is eligible.
- Freeze all decisions before comparing larger budgets or computing
  held-out references. The regional arms are the proposed models.
  Prefer lower total overlap cost, then fewer fitted features, then the
  global model in a tie among training successes. Report all four arms
  even if the recommended choice fails. No test-driven changes.

## New lengths and endpoints

Use 8 equally spaced left source indices from 0.4813 through 2.4813, 24
interior indices from 2.6131 through 37.3869 and 8 reflected right
indices. Convert to Å by R = 1.35 + 0.0125 i. Include both signs of
h = 0.006 Å. Check all 120 new lengths against each other, the 389 earlier
lengths and the 45 proxy centers rounded to nine decimal places. Keep
every target strictly inside the fitted domain. Use the same FCI and
independent orbital-transform overlap checks as dev18. Verify the spin,
root gaps and residuals and repeat the endpoint and midpoint mixed-spin
checks.

Require all 12 relative L1 errors (three regions, two estimates, two
source blocks) strictly below 0.05% for a selected model to pass per
basis. Report individual errors separately. These samples cannot
establish a uniform bound. Separately check the training proxy against
the physical losses at the new sources after freezing decisions. Report
the complete matched budget sweep as a diagnostic only. Include a
derivative check and continuity across internal spline knots. A failure
is a result and cannot trigger reselection on these data.
