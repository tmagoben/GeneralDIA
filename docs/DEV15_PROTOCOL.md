# Adaptive acquisition protocol for H₃⁺

This plan fixes the dev15 comparison before evaluation on the six new
paths. Development used training overlaps and the published dev14
findings. The dev14 path scores play no role in individual acquisitions.

## Training-only decision

Use dev14's ordered 219 frames in each basis. Start from the same three
equilateral references (0, 1, 2). Acquire only their block columns,
then request one new six-state column per step. Reuse each column's
upper-left three-state blocks. For each cutoff $K$ form the landmark
Gram matrix $W$ within the observed columns $C$ and let

$$
B=C U_r \Lambda_r^{-1/2},\qquad
r_i^{(K)}=\lambda_{\max}(I_K-B_i B_i^T),\qquad
\rho=\max_{i,K}r_i^{(K)}.
$$

Retain eigenvalues strictly above $10^{-10}\lambda_{\max}(W)$.
Use all training rows, including landmarks, when testing the maximum.
Choose an unused row maximizing its larger residual across both cutoffs.
Resolve ties within 1e-9 by lowest index. Require the existing 0.15
distortion-axis coverage floor. Stop at the first qualifying prefix with
$\rho\le 2.5\times10^{-5}$. At 16 landmarks, record failure if unmet.
No extension or fallback is allowed to count as success.

The threshold is pilot-informed. Training-only residuals of the fixed
eleven-landmark designs were 2.151e-6 (STO-3G) and 2.0695e-5 (6-31G).
Round the larger one up to the next multiple of 5e-6. This is a
dimensionless approximation target for the raw training blocks.
It is not a bound on held-out observables. The development pilot
explored prefixes through sixteen and both fixed controls. It incurs
additional work outside each prospective acquisition.

## Measurement

Freeze the IDs and stopping trace before constructing any dense
comparison. Keep Hamiltonian and dipole fits identical within each
basis, anchor and cutoff. Compare the adaptive model with its preceding
prefix, dev14's fixed nine and eleven, the geometry-only selection at
the adaptive count, and the dense model. Include the matched count
only once if identical to a fixed design. Check all 23,871 distinct
training pairs per basis against the raw projection bound with 1e-9
numerical slack. Count the training pairs of each design separately.
A standalone acquisition must not build the all-pairs training Gram.

Use three paired circles with $(b,\phi)$ equal to (0.858, 0.46),
(0.874, −1.07) and (0.892, 1.58). Define $t=0.157+2\pi j/28$,
$\theta=t+0.26\sin(t+\phi)$ and

$$
R=b+0.004\cos(2t+\phi),\qquad
z=(c+0.025 e^{i\theta})e^{i\phi}.
$$

Use $c=0$ and $0.051$ Å. Angles are in radians, distances in Å.
Require winding +1 and 0 respectively and equal **labeled bond step
vectors** within 1e-12 Å including closure. Reject overlap with
dev10–14 training and test shapes, using sorted bonds at nine decimals.
The primary mesh has 28 edges. A separate stress test takes every
second vertex for 14 edges, doubling the parameter increment.
These nested meshes reuse vertices. They are not independent replicates.

Evaluate the same three references, two state counts, two orbital bases
and both directions as dev14. Apply the original physical gates and
report optional determinant-FCI checks of every vector component within
1e-7 e·bohr. Require both families and the pooled group to meet the
dev14 criteria separately at each cutoff. Worst relative optical error
may exceed the dense worst by at most 1e-4, projection-loss MAE must
be at most 1e-7 and maximum polar-loop eigenangle error at most 0.002 rad.
Report normalized projection-loss MAE and paired optical excess as
diagnostics. Keep primary and stress decisions separate. Report any
failure without retuning. Compare costs to fixed eleven only where the
criteria hold, and distinguish a successful rule from a minimal budget.

## Pre-evaluation numerical amendment

The first draft used a 1e-12 pivot tie tolerance. On the initial
6-31G anchor columns, six symmetry-related maxima differed by up to
1.32e-11. Independent rotations within the two three-state blocks
changed the first pivot. Before computing test labels we increased
only the tie tolerance to 1e-9, below the observed gap to the first
distinct candidate at every acquisition. This does not relax the
stopping or evaluation thresholds.
