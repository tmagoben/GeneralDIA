# H₃⁺ transport with a limited overlap budget

**Use eleven landmarks as the primary sparse model.** They preserve the
accuracy of [dev12](DEV12_H3PLUS_TRANSPORT.md) on these six new loops while
requiring 2,343 rather than 23,871 distinct training pairs in each basis.
The six-landmark control passes the optical comparison but misses the
ground-state projection-loss target in three of four settings.

## Held-out measurements

Errors in the first three numerical columns are the maximum relative
dipole-weighted vector errors in **percent**, not fractions. The maximum is
over all three references, six loops and both directions. Projection loss
is the mean absolute error in a dimensionless probability deficit. The last
column is the maximum error in full-space polar loop eigenangles, in radians.

| Basis | States | Dense | 6 landmarks | 11 landmarks | Loss MAE, 11 | Angle error, 11 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| STO-3G | 3 | 0.088109% | 0.088497% | 0.088097% | 4.88e-9 | 4.59e-7 |
| STO-3G | 6 | 0.039447% | 0.039768% | 0.039447% | 5.67e-9 | 5.67e-8 |
| 6-31G | 3 | 0.017926% | 0.025679% | 0.017889% | 1.44e-8 | 1.83e-7 |
| 6-31G | 6 | 0.129049% | 0.128023% | 0.129048% | 1.24e-8 | 1.00e-3 |

The small changes in optical error are not evidence that a sparse fit
beats the dense model. For example, in six-state 6-31G the six-landmark
fit looks slightly **better** optically but its loss MAE rises from
1.04e-8 to 2.86e-7. The three-state fit still has lower optical error
in 6-31G; STO-3G favours six states. These are local, finite-basis tests.
Neither dynamics nor energy-gradient accuracy follows.

## How far can the budget fall?

After the primary six-versus-eleven comparison, a nested prefix sweep
found **nine** was the first tested count clearing all criteria in all
four settings. This is an exploratory choice on the same paths. It is
not proof that nine is minimal across landmark choices or molecules.

| Landmarks | Distinct pairs | Settings retained | Largest loss MAE |
| ---: | ---: | ---: | ---: |
| 6 | 1,293 | 1/4 | 3.83e-7 |
| 7 | 1,505 | 1/4 | 3.06e-7 |
| 8 | 1,716 | 2/4 | 1.81e-7 |
| 9 | 1,926 | 4/4 | 6.44e-8 |
| 10 | 2,135 | 4/4 | 1.79e-8 |
| 11 | 2,343 | 4/4 | 1.44e-8 |

Nine uses 8.07% of the pairs. Its worst optical errors for three/six
states are 0.08804%/0.03944% in STO-3G and 0.01781%/0.12882% in 6-31G.
Eleven has more margin on the projection test. The next prospective
test should freeze both counts and use different loop families.

## Design fixed before the new path comparison

The 219 training frames, 30 polynomial features, real gauge convention
and energy and dipole regressions are those of dev11 and dev12. Identify
the three equilateral frames by indices 0, 1 and 2. For each reference,
fit the operators once from its observed overlaps and keep them fixed
across all transport models. No fit uses test labels. For N frames and
M landmarks, the number of distinct unordered off-diagonal pairs is

$$
M(N-M)+M(M-1)/2=M(2N-M-1)/2.
$$

The rectangular integral path computes just the non-landmark/landmark
cross block and the landmark square. It never forms the N by N training
Gram matrix. All 219 geometry-specific singlet calculations are still
needed. Only the optional comparison run builds the dense matrix and
uses slices of it for the random controls. Pair counts are per fit, not
the total work of a benchmark with many fits, or an end-to-end speedup.

Use the normalized mean stretch and two E distortions from dev11.
For acquisition only, form a row $z=(1,t,x,y,t^2,tx,ty,x^2,xy,y^2)$.
Starting with the three references, select the unused row maximizing

$$
\log(1+z (Z_L^T Z_L+10^{-6}I)^{-1}z^T).
$$

Break ties within $10^{-8}$ by input order. This is a geometry-only
regularized log-volume design. It does not use the prediction errors.
The zero-based sequence is 0, 1, 2, 11, 14, 72, 107, 110, 217, 157, 122.
The first six are the matched lower-budget control. The additional
7–10 prefixes are exploratory comparisons, not new validation data.

Reject designs when the smaller/larger singular-value ratio of their
unshifted two-column E coordinates is below 0.15. This pilot-informed
guard is a coverage heuristic, not an identifiability theorem. The pilot
failure [0, 1, 2, 163, 33, 17] has effectively rank one in the distortion
plane despite having a full-rank electronic landmark Gram matrix in the
three-state case. Replacing index 17 by 124 restores coverage at the same
budget. Neither set is selected using the new test paths.

## Block Nyström regression

In the notation of dev12, each measured dimensionless column block is
$S_{i\ell}=\Phi_i^T\Phi_\ell$. For the chosen anchor $a\in L$ use
$Q_i=\mathrm{polar}(S_{ia}^T)$, preserving reflections. Form the aligned
rectangular matrix $C$ with blocks $Q_i S_{i\ell}Q_\ell^T$ and its
landmark submatrix $W=C[L,:]$. If $W=U\Lambda U^T$, keep eigenvalues
strictly above $10^{-10}\lambda_{\max}$ and compute

$$
B=C U_r\Lambda_r^{-1/2},\qquad
A=(X^+\otimes I_K)B,\qquad BB^T=CW_r^+C^T.
$$

This is the block-column version of the
[Nyström approximation](https://proceedings.neurips.cc/paper/2000/file/19de10adbaa1b2ee13f77f679fa1483a-Paper.pdf).
Regress the resulting frame coordinates, not zero-filled overlaps.
Partition A into K-row blocks, transpose each, and reuse dev12's
rectangular polar normalization at prediction. The predicted links are
reciprocal, contractive and compatible with a common Gram matrix. A
rectangular frame need not span the same subspace at every geometry.

Check reciprocity, self norms, positive semidefiniteness, weak-direction
compatibility and joint projection bounds before fitting. A numerical
shift for the compatibility check never enters B. The smallest accepted
anchor and raw prediction singular value is 0.85. With eleven landmarks
the fitted auxiliary ranks were 33 and 62 in STO-3G and 33 and 66 in
6-31G for three and six singlets respectively. Some retained condition
numbers exceed four billion: keep float64 and report the cutoff.

## Independent checks and interpretation

The [driver](../examples/23_h3plus_sparse.py) specifies six new
28-geometry loops at mean lengths 0.861, 0.876 and 0.889 Å with breathing,
a second harmonic in the distortion plane and different rotations. Three
enclose the seam and three do not. Sorted bond triples rounded to nine
decimal places are checked for duplication and overlap with dev11/12
training and evaluation paths. Both directions include the closing edge.
Directions and anchors are correlated, not independent trials.

The primary physical checks retain the dev12 energy, optical, gap, cosine
and Berry gates. Individual excited states require phase magnitudes of
π or zero, within 0.06 rad. Separately compare the sorted absolute
eigenangles of the closed product of polar factors of the full K-state
links. A correct projected Berry phase does not settle this comparison.
The optional determinant-FCI check tests all physical target components
against independent singlet diagonalization with tolerance 1e-7 e·bohr.

The JSON distinguishes successful physical evaluation from sparse
**retention**: the worst optical ratio may exceed the dense worst by at
most 0.0001 (0.01 percentage points), loss MAE must be at most 1e-7,
and maximum loop eigenangle error at most 0.002 rad. The latter two
are absolute limits against the physical reference, not differences
from dense. These are experiment-specific criteria. Failed retention
is recorded even when the solver is valid.

Random controls keep the three anchors and add eight indices without
replacement using NumPy seeds 200–224. Take the first six or nine
indices for paired smaller designs. Two six-landmark proposals failed coverage before
fitting; none failed at nine or eleven. All 25 draws at each of those
two budgets met retention in all four settings. Of the 23 accepted
six-landmark designs, 10 and 21 met retention for three and six states in
STO-3G, respectively, and none met it in either 6-31G setting.

## Reproduction

Run at the repository root in a clean environment (Python 3.12 tested).
On Windows set the thread-count variables with PowerShell instead.

~~~sh
python -m pip install -e ".[dev,pyscf]"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python examples/23_h3plus_sparse.py > sparse_only.json
python examples/23_h3plus_sparse.py --landmarks 9 > nine.json
python examples/23_h3plus_sparse.py --compare-dense --draws 25 --check-fci > comparison.json
python -m pytest -q tests/test_h3plus_sparse.py
~~~

The first two runs use no dense training comparator. The third
includes the nested 6–11 designs, random controls and independent FCI
checks. For the compact regression fixture, use the driver with
`--compare-dense --summary`. Metrics in JSON
are fractions unless the field specifies units. Timings are descriptive.
