# Dev18 LiH model selection protocol

This protocol precedes dev18 scoring. Dev17's follow-up motivated a
test of intermediate budgets and polynomial degree. Its sparse degree
nine was promising in STO-3G, while 6-31G still benefited from more
overlaps. Leave BeH₂ to a later study.

## Fixed problem

Keep the 41 midpoint LiH training lengths from 1.35 to 1.85 Å,
anchor 20, five all-electron singlet roots, K = 4 target, and the
degree-five Hamiltonian from example 28. Keep the ground and mean
root 3–4 source losses separate. Evaluate STO-3G and 6-31G separately.
Retain all dev17 spectral and spin checks. Keep the original nested
K = 2,4 acquisition pivot and its 2.5e-5 maximum training residual
threshold. Resolve 1e-9 ties by index as before.

## Select without new electronic geometries

Compute symmetric physical losses for each training center i = 2,…,38
to its neighbors at one and two grid intervals (s = 0.0125 Å).
These require 38 + 39 = 77 unique unordered pairs, some already in
the landmark columns. Use the same cache and report the union.
The losses use the ground state or both members of the degenerate
pair at the center, projected into all four target states.

Use the even, smooth expansion of symmetric loss divided by squared
step. Extrapolate linearly in squared step through the two observed
values to estimate loss at h = 0.006 Å. These are in-sample estimates.
They may share columns with the fit. They are never test labels.

For each prefix m = 5,…,16 and odd degree d = 5,7,9,11,13,15 fit the
frame in a scaled Chebyshev basis. This spans the same polynomial
space as monomials. Keep one common predicted source Hamiltonian.
For each channel score both the analytic estimate h²g and the finite
model's symmetric loss against the extrapolated losses at the 37
centers. The score is the maximum of these four relative L1 errors.
Relative L1 is the sum of absolute differences divided by the sum of
the physical or estimated reference losses. Never pool channels.

Stop at the first prefix meeting the residual gate with any score
strictly below 0.04%. Take the lowest passing degree at that prefix.
The 0.01 percentage point margin below the 0.05% test goal is a design
choice, not a certified error bound. If the cap is exhausted without
success, report failure and the best eligible score for diagnosis,
charging all pairs through the cap. With no eligible prefix, fail
explicitly. Freeze the choices for both bases before running dense
or larger-budget comparisons. Include a selection-only run. No
validation data may alter the choice.

## Final test

Use 24 new source lengths R = 1.35 + 0.0125 (2.735 + 1.5j) Å,
j = 0,…,23, and both signs of 0.006 and 0.012 Å. Reject duplicates
among the 120 lengths and any match to the 245 dev17 lengths rounded
to nine decimal places. Keep coordinates centered on the bond midpoint.
Use independent orbital transformation contractions to check all
4 by 4 reference overlaps to absolute 1e-9. Check the same five roots,
spin, residuals and sampled boundaries as dev17.

The primary criterion requires relative L1 below 0.05% for derivative
and finite estimates, both channels, both bases at 0.006 Å. Report
the doubled step separately as a stress test. Only after selection
compare the full 5–16 by 5–15 grid and dense 41-column controls. Include
dev17's first residual-satisfying degree-five and degree-nine designs.
Identify the first passing grid cell by increasing budget and degree
only as a retrospective diagnostic. Sparse cost includes scoring links
and excludes dense comparison and validation work. All 41 training
FCI solves remain necessary. No claim of wall-clock speedup, chemical
accuracy or extrapolation outside this stretch.
