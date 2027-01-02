# LiH transport at the edges of the training interval

**Score the short-bond end, interior and long-bond end separately.**
In both orbital bases, this change brought every regional relative L1
error below 0.05% on the 40 new LiH sources. It also reduced the largest
individual errors, although the strongest deviations at short bonds
still exceeded the regional target. A separate follow-up tests larger
models for pointwise accuracy.

## What changed

[Dev18](DEV18_LIH_ADAPTIVE.md) selected models with one score across
37 interior grid centers. On separate edge samples both bases missed the
target. To separate selection from representation, the [dev19 protocol](DEV19_PROTOCOL.md)
crossed two scoring rules with two kinds of polynomial fit. Training data
determined all eight choices before computing any new validation labels.
Each model uses the same degree-five source Hamiltonian within its basis.

The experiment follows the midpoint-centered LiH stretch from 1.35 to
1.85 Å, with the two nuclei displaced symmetrically. It retains four
singlet states and uses the fifth as a check on isolation. The reference
uses all four electrons in full configuration interaction (FCI) in each
orbital basis. At a source length $R$, project the ground state or the
equally weighted pair of roots 3 and 4 into the target four-state space.
Average the losses at $R\pm0.006$ Å. For source block $B$ and physical
overlap $S$, the symmetric loss is

$$
L_B(R,h)=1-\frac{1}{2|B|}\sum_{s\in\{-1,1\}}
\sum_{i\in B}\sum_{j=1}^4 |S_{ij}(R,R+sh)|^2 .
$$

Compare this with two predictions from a fitted orthonormal frame $Q$.
One evaluates the same finite step. The other uses
$h^2\|(I-QQ^T)Q'C_B\|_F^2/|B|$, where $C_B$ contains the source
eigenvectors in the anchor gauge. Averaging over the degenerate block
avoids attributing physical meaning to its internal rotation.

### Regional selection

The pooled control repeats dev18. For regional selection we use every
first- and second-neighbor overlap on the 41-point training grid. The
two bands cost 40 + 39 unique pairs. With spacing $s=0.0125$ Å, estimate
$L(s)$ and $L(2s)$ as functions of center index using six-point local
polynomials. Near the ends this requires short extrapolation. For
$t=(h/s)^2$ estimate the loss at the desired step by

$$
\widetilde L(h)=t\left[L(s)+\frac{1-t}{3}\left(L(s)-\frac{L(2s)}4\right)\right].
$$

This follows by extrapolating $L(x)/x^2$ linearly in $x^2$. The
[boundary stencil](../generaldia/boundary_stencil.py) uses 5 proxy
centers per edge and 35 interior centers in this experiment. It needs
no new electronic geometries. After choices were frozen, the largest
individual discrepancy between the proxy and physical loss over the
40 new sources was 0.0000493% in STO-3G and 0.000217% in 6-31G.
The proxy remains an approximation on a smooth one-dimensional path.

For each source block, estimator and region $G$, compute
$\sum_{R\in G}|\hat L_B-L_B|/\sum_{R\in G}L_B$. Selection uses
the training proxy for the reference. Evaluation substitutes physical
losses. Take the maximum across the four pooled scores or 12 regional
scores. The stopping rule requires a training score strictly below 0.04%
and a maximum projection residual of at most $2.5\times10^{-5}$ across
the two- and four-state subspaces. Increase the landmark count from
5 through 16 and take the first passing design in complexity order.
A failed search retains its best eligible diagnostic without a pass.

### Global and local fits

The global fits use scaled Chebyshev polynomials through odd degrees
5 to 15. A [B-spline fit](../generaldia/spline_transport.py) on $k$
intervals at degree $d$ has $k+d$ coefficients per scalar component.
At most $d+1$ are active at any one length. We fit all components with
one least-squares solve in the common landmark coordinates, then apply
the same polar normalization as for the global fits. Simple internal
knots preserve $d-1$ continuous derivatives. The implementation
differentiates the spline basis analytically and uses inward endpoint
limits. Tests compare values and slopes with SciPy, check continuity
from both sides of each knot and recover an analytic rotating frame.

Use 5, 9 or 13 intervals, odd degrees from 3, and at most 16 features.
Order by feature count, then degree. Every spline has an equal-size
global comparison. The controls cover 12 budgets times 15 designs per
basis. All models use the same pivot order within each basis.

## Primary results on 40 new sources

The short and long groups have eight sources each. The middle group has
24. Both signed targets are inside the fitted domain. All 120 lengths
are disjoint from each other, the previous 389 lengths and the proxy
centers at nine decimal places. The first three error columns below
show the maximum over two estimators and two blocks within that region.
Peak is the maximum individual relative error over all 40 sources and
four predictions per source. All values are percentages.

| Basis | Selection and fit | Degree | Intervals | Landmarks | Pairs | Short | Interior | Long | Peak |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| STO-3G | Pooled global | 7 | — | 5 | 253 | 0.06817 | 0.02251 | 0.09924 | 0.20154 |
| STO-3G | Pooled spline | 5 | 5 | 5 | 253 | 0.06976 | 0.02168 | 0.10060 | 0.21229 |
| STO-3G | Regional global | 7 | — | 6 | 284 | 0.03088 | 0.00999 | 0.01348 | 0.06432 |
| STO-3G | Regional spline | 5 | 5 | 6 | 284 | 0.03033 | 0.00799 | 0.00937 | 0.06671 |
| 6-31G | Pooled global | 11 | — | 10 | 398 | 0.05989 | 0.03375 | 0.03895 | 0.11872 |
| 6-31G | Pooled spline | 3 | 9 | 10 | 398 | 0.04214 | 0.03328 | 0.01207 | 0.15591 |
| 6-31G | Regional global | 13 | — | 10 | 398 | 0.03027 | 0.02985 | 0.01707 | 0.10998 |
| 6-31G | Regional spline | 5 | 9 | 10 | 398 | 0.03514 | 0.02965 | 0.01956 | 0.12163 |

The prespecified preference chooses the lower cost among regional
successes, then fewer coefficients, then the global family in a tie.
It selected the two regional global models. In STO-3G, the regional
spline used ten coefficients against eight for the degree-seven fit.
At equal size the degree-nine global fit had a worst regional error
of 0.02987%, close to the spline's 0.03033%. In 6-31G, both regional
fits used 14 coefficients. The global model had a smaller worst error.
A claim of general spline superiority would go beyond these results.

The two added short links were already covered by the endpoint landmark
columns. Counting the union of measured pairs, the STO-3G regional fits
spent 225 column pairs plus 59 extra scoring pairs, up 31 pairs from
dev18. In 6-31G they spent 355 plus 43, unchanged. These are savings of
65.37% and 51.46% relative to all 820 unordered off-diagonal training
pairs. All 41 training FCI solves remain necessary. These counts apply
to each standalone selection. The comparison sweep itself required
555 and 544 distinct pairs respectively through 16 landmarks. Costs
exclude evaluation, independent reruns and electronic solver time.

**Regional accuracy does not give a pointwise bound.** On the preferred
fits, one STO-3G source and four 6-31G sources exceeded 0.05% in at
least one prediction. Both peaks occurred at the shortest sampled
source, 1.35601625 Å. None of the 72 global 6-31G controls cleared
0.05% pointwise. The 14-landmark cubic spline on 13 intervals had a
peak of 0.02661%. This observation motivated a separate replication.

## Supplementary pointwise replication

We chose these comparisons after seeing the first grid and fixed the
[second protocol](DEV19_POINTWISE.md) before computing new reference
labels. We retained the first experiment's preferred global fits as
controls. Each additional model uses the same nested column order.
There are 56 more sources, including 12 per edge. Their two signed
targets bring the new count to 168 lengths, distinct from the 509
previously used. The closest target is 0.00000125 Å from an endpoint.

Each physical peak is the largest individual relative error over all
56 sources and all four predictions. A miss is a source with at least
one error at or above 0.05%. The final column is a different diagnostic,
the largest disagreement with the training proxy at 4,097 evenly
spaced source lengths. That fine grid includes no additional FCI labels.

| Basis | Landmarks | Representation | Features | Pairs | Physical peak | Misses | Proxy peak |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| STO-3G | 6 | Global degree 7 | 8 | 284 | 0.06440% | 2 | 0.06436% |
| STO-3G | 7 | Global degree 7 | 8 | 314 | 0.03682% | 0 | 0.03687% |
| STO-3G | 7 | Global degree 9 | 10 | 314 | 0.01061% | 0 | 0.01066% |
| STO-3G | 7 | Quintic, 5 intervals | 10 | 314 | 0.01669% | 0 | 0.01674% |
| 6-31G | 10 | Global degree 13 | 14 | 398 | 0.11004% | 6 | 0.10983% |
| 6-31G | 13 | Global degree 13 | 14 | 475 | 0.08428% | 9 | 0.08597% |
| 6-31G | 13 | Quintic, 9 intervals | 14 | 475 | 0.04920% | 0 | 0.04900% |
| 6-31G | 14 | Global degree 15 | 16 | 499 | 0.06808% | 5 | 0.06901% |
| 6-31G | 14 | Cubic, 13 intervals | 16 | 499 | 0.02854% | 0 | 0.02881% |

The local fit mattered most in 6-31G. At 499 pairs the cubic spline
reduced peak error by about 58% against a degree-15 polynomial using
the same 16 features per scalar. The largest spline error occurred
in the interior at 1.52335 Å. The 13-landmark quintic passed by only
0.00080 percentage points, leaving little margin. In STO-3G, the
degree-nine global fit had the lowest peak at seven landmarks.

For applications sensitive to individual geometries, retain these
two higher-budget LiH fits as candidates for future checks. They
use 314 and 499 pairs, saving 61.71% and 39.15% against dense training.
They were identified in the original control sweep and tested on a
separate sample. The automated regional choices remain unchanged.
The sampled peaks cannot certify a continuum bound, and closely
spaced samples on one stretch are correlated.

## Numerical checks and scope

The two reference contractions agreed within $2.3\times10^{-15}$ per
entry across 384 directed four-state overlap blocks in the two stages.
The independent mixed-spin calculation at the endpoints and midpoint
agreed within $4.3\times10^{-14}$ hartree in both bases. Over training
and primary validation, the minimum sampled gap after the fourth
singlet was 0.35029 hartree in STO-3G and 0.09115 hartree in 6-31G.
All sampled spectra satisfied the inherited gaps, spin and residual
checks. These calculations share PySCF integrals and finite bases.

Both tests cover a fixed step along one LiH bond coordinate. They
do not establish trajectory accuracy, convergence with orbital basis,
or transfer to bending, stretching and mode coupling in BeH₂. Before
extending the method, check orbital cost and isolated state windows
along each proposed coordinate. For a future selector, compare maximum
proxy error with the current regional score on unseen physical paths.

## Reproduction

From the repository root with a fresh Python environment, run

~~~sh
python -m pip install -e ".[dev,pyscf]"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python examples/30_lih_boundaries.py --select-only --archive models.npz > selection.json
python examples/30_lih_boundaries.py > report.json
python -I scripts/check_lih_boundaries.py selection.json report.json
python examples/31_lih_pointwise.py --archive point_models.npz > pointwise.json
~~~

[Example 30](../examples/30_lih_boundaries.py) freezes choices using
[the training driver](../examples/lih_regional_fit.py) before evaluating
the full grid. Its primary flag applies only to the preferred fits and
the three regional metrics per estimator and block. The
[offline check](../scripts/check_lih_boundaries.py) recomputes all
regional errors and the reported pass flags. [Example 31](../examples/31_lih_pointwise.py)
also accepts `--predict-only` to stop before solving its fresh
geometries. Predictions use axes estimator (derivative, finite), block
(ground, mean pair) and source. JSON values are fractions.
