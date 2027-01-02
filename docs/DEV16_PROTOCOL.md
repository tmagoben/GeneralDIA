# Dev16 local transport protocol

This specification precedes the first evaluation on these probes.
The training-only pilot tested cutoffs 2 and 3 on the two diatomics.
For H₂ in 6-31G the smallest training gap after state 3 was about
0.00043 hartree and the three-state anchor projection failed. Use
two for both diatomics throughout. This is a deliberate local test
of reusing a fitting procedure. Every molecule and basis gets its own
overlaps, fitted coefficients and physical reference.

## Training

Use STO-3G and 6-31G. Keep the dev15 H₃⁺ training set, feature map,
joint cutoffs 3 and 6, coverage check and acquisition settings. Use
the central anchor 1 for predictions. For H₂ and HeH⁺ use ordered atoms
(H,H) and (He,H), centered on the z axis, and 41 equally spaced
lengths R from b − 0.15 to b + 0.15 Å. The chart centers b are 0.74
and 0.80 Å respectively. Fit powers 0 through 5 of (R − b)/0.15
with anchor 20. Use the same adaptive rule with no angular coverage
test. Stop at training residual at most 2.5e-5 with cap 16.
Compare this prefix and its immediate predecessor. Use the same
least-squares anchor Hamiltonian for the two fits at each cutoff.

## Unseen probes

For j = 0,…,11 use diatomic lengths b + (j − 5.36) × 0.01734 Å and
unit stretch. For H₃⁺ let θ = 0.231 + 2πj/12, R = 0.875 +
0.012 sin(θ + 0.4) Å and x + iy = (0.043 + 0.011 cos(3θ)) exp(iθ) Å
in the aligned dev10 chart. Use the unit direction in coordinates
(√3 R, x, y) proportional to (0.35 cos θ, cos(2θ + 0.4), sin(2θ + 0.4)).
Use both signs of h = 0.012, 0.006, 0.003 Å in labeled bond space.
Check unique shapes against training and earlier dev12–15 evaluation
sets for H₃⁺ with sorted bond lengths rounded to nine decimals.
Freeze predictions before computing validation electronic states.

## Measurements and decisions

Use the source ground state's lost squared norm on projection to the
target space, averaged over the two signs. The analytic normal derivative
predicts h²g. Compare it with both the fitted finite step and the
physical value using summed absolute deviations divided by summed
losses. Require improving relative agreement with the finite-step
fit at each halving. Report the physical error separately.

Estimate the magnitude E of the fitted symmetric loss error using
D = h²|g(final) − g(previous)|. Compare with the absolute difference
of the two finite-step predictions. Score each molecule, basis, cutoff
and step separately. A step-only predictor ties all sources. Report
Spearman rank correlation and recall of the three largest errors
(chance expectation 1/4, stable source order for ties). Report sum
|D − E| / sum E, where 1 equals predicting zero error. Test whether
D has positive rank correlation and beats zero in every setting at
the middle step. If either fails, keep this score exploratory.
No threshold or fit changes after seeing the physical probes.

Require physical ground and any external cutoff gap above 0.001 hartree
at training and evaluation geometries, a separated predicted ground state
at sources, and independent determinant FCI agreement within 1e-9
in each directed loss in the full run. Both references share PySCF
integrals. Reject physical losses below −1e-10. Retain all signed-step
results. No claims about extrapolation, accuracy of dynamics or
transfer of parameters between chemical species.
