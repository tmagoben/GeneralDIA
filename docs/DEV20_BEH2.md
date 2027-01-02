# BeH₂ feasibility on stretches and a planar bend

**A five-singlet space passed the isolation and overlap checks on all
four paths.** The model selected separately on each path stayed below
0.05% relative error at each tested source. The largest error was
0.01548% on the bend. Bending also put the most pressure on the
single reference frame, with a minimum projection singular value of
0.85532 against the 0.85 floor.

The [protocol](DEV20_PROTOCOL.md) fixes the paths, state screen and
model selection before the scan. This is a six-electron STO-3G
feasibility study. Four independent one-dimensional fits leave open
the question of transfer to an unseen combination of displacements.

## Spin and computational cost

The initial calculation at the linear reference returned a quintet
with $\langle S^2\rangle=6$ among the seven roots of the spin-exchange
symmetric solver. Discarding that root alone would leave too few
singlets and could still miss members of a degenerate pair.

The [six-electron implementation](../generaldia/electronic_structure/determinant_frames.py)
enumerates alpha and beta determinants in PySCF order. In the
$M_S=0$ sector, $S_+$ annihilates singlets. Its null space is obtained
from the complete QR factorization of the transpose of the raising
matrix. For an orthonormal basis $Q$ of that space we diagonalize
$Q^T H Q$, transform each root back to the full determinant space
and check its spin and full Hamiltonian residual. For $n$ spatial
orbitals, the dimension of the singlet space is

$$
D_0=\binom n3^2-\binom n4\binom n2.
$$

The second term counts states with $M_S=1$. One state in each
non-singlet spin multiplet contributes to each of the two sectors.

| Basis | Orbitals | Determinants at Mₛ = 0 | Singlets | One dense real matrix at Mₛ = 0 |
| --- | ---: | ---: | ---: | ---: |
| STO-3G | 7 | 1,225 | 490 | 11.45 MiB |
| 6-31G | 13 | 81,796 | 26,026 | 49.85 GiB |

The memory column is $8D^2$ bytes for a single matrix of dimension $D$.
Actual dense diagonalization needs additional workspace. Restricted
Hartree–Fock converged in both bases at the reference and eight path
endpoints. Only STO-3G was used for FCI. The six-electron route
rejects more than seven spatial orbitals before allocating a dense
Hamiltonian. An iterative solver could change the resource requirement.

## Geometry and retained states

The [coordinate functions and analytic Jacobian](../generaldia/beh2_coordinates.py)
hold Be at the origin and move ordered hydrogens in the xz plane.
For signed departure $b$ from linearity in radians, use
$r_1=1.33+s+a$ and $r_2=1.33+s-a$ in Å. The hydrogen coordinates are
$r_1(\sin(b/2),0,-\cos(b/2))$ and $r_2(\sin(b/2),0,\cos(b/2))$.
The reference length is a choice of origin. The signed coordinate
samples one of the two bending directions at linearity.

Multiply each direction by the dimensionless path coordinate
$u\in[-1,1]$. The same step $h=0.025$ therefore gives different
Cartesian step lengths on different paths. The final two columns
are minima over the training and validation geometries.

| Path | s (Å) | a (Å) | b (degrees) | Gap after root 5 (hartree) | Minimum anchor singular value |
| --- | ---: | ---: | ---: | ---: | ---: |
| Symmetric stretch | 0.12 | 0 | 0 | 0.12867 | 0.98123 |
| Asymmetric stretch | 0 | 0.10 | 0 | 0.15798 | 0.98777 |
| Planar bend | 0 | 0 | 24 | 0.16228 | 0.85532 |
| Mixed | 0.10 | 0.08 | 18 | 0.14795 | 0.88338 |

The seven computed singlets include degenerate roots 2–3 and 4–5 at
the linear center. Keeping four would split a pair. The ground-state
gap and the gap after the retained space must both exceed 0.001
hartree, and the smallest singular value of the overlap with the
linear reference must reach 0.85. Each of the two candidates, five
or three states, must satisfy those constraints on **all** training
paths. The prespecified preference for five preserves both pairs.
The selected space was checked again on every validation geometry.
The smallest ground gap observed was 0.24232 hartree. A large energy
gap alone would not have revealed the narrow bend projection margin.

## Model comparison

Each cut uses the complete 210 unordered training pairs from its
21 geometries. The four cuts share one center, giving 81 distinct
training geometries. This dense control isolates the effect of
representation. It makes no claim of sparse measurement savings.
The orbital overlap is lifted into the three-occupied spin sector
using ordered three-by-three minors, then applied to both indices
of the determinant coefficient matrix.

Within each path, the anchor and degree-seven source Hamiltonian
stay fixed. Compare global Chebyshev fits with cubic B-splines
at eight and twelve coefficients per scalar. At 81 training proxy
centers the [two-band estimator](DEV19_LIH_BOUNDARIES.md) predicts
symmetric physical loss from the nearest two neighbor distances.
The selector minimizes the maximum pointwise relative error over
the centers, both methods and both source blocks. All choices and
predictions are computed before the fresh electronic calculations.

For source block $B$, average over both signs of the step and over
the states of the block. The reference loss for each sign is
$1-\|S_{B,1:5}\|_F^2/|B|$. Use the ground state separately from
the mean over roots 2–5. The latter is insensitive to a rotation
within the excited block but can conceal errors of individual states.
Predictions use the normal derivative of the fitted frame times
the step in the quadratic loss formula, and a direct finite-step
projection onto the fitted target space.

### Worst individual relative error on fresh geometries

| Path | Global 7 | Cubic, 5 intervals | Global 11 | Cubic, 9 intervals | Selected worst regional |
| --- | ---: | ---: | ---: | ---: | ---: |
| Symmetric | 0.00194% | 0.00601% | **0.00171%** | 0.00211% | 0.00171% |
| Asymmetric | **0.00109%** | 0.00202% | 0.00109% | 0.00121% | 0.00109% |
| Bend | 0.12648% | 0.20076% | **0.01548%** | 0.02961% | 0.01283% |
| Mixed | 0.04785% | 0.11747% | **0.01007%** | 0.01755% | 0.00895% |

Bold marks the training choice. For each path there are 12 fresh
sources and 24 displaced targets. Together with training there are
225 geometries, distinct at nine decimal places in Cartesian Å.
The final column uses the maximum of the relative L1 errors
$\sum|\widehat L-L|/\sum L$ across left edge, interior and right edge
(2, 8 and 2 sources), both estimators and both blocks. The other
columns use the largest individual $|\widehat L-L|/L$ on those same
sources. The two global fits for asymmetric stretching are
nearly tied at the printed precision. The degree-seven global fit
missed the bend target at two sources. Both twelve-feature designs
passed there.

## Checks and next experiment

The [independent spectrum check](../examples/beh2_checks.py) uses
Löwdin-orthogonalized atomic orbitals, constructs the full fixed-spin-
projection Hamiltonian by acting on each determinant and resolves
spin within equal-energy subspaces. The largest discrepancy at the
nine checked geometries was $3.56\times10^{-14}$ hartree or less.
For all 96 directed validation links, PySCF CI orbital transformation
and explicit minors agreed within $1.45\times10^{-15}$ per entry.
Both routes share PySCF integrals. These are finite-basis consistency
checks. They do not establish basis-set convergence or dynamical
accuracy.

Next, fit one shared coordinate model and hold out entire mixed
directions. Inspect the overlap singular values before extending
the bend range. A second anchor may be needed near the boundary.
The present results cannot certify a uniform error bound.

## Reproduction

From the repository root in a fresh Python environment, run

~~~sh
python -m pip install -e ".[dev,pyscf]"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python examples/32_beh2_feasibility.py --freeze-to selection.json --archive models.npz > report.json
python -I scripts/check_beh2_report.py selection.json report.json
python -m pytest -q tests/test_beh2_*.py tests/test_six_electron.py
~~~

[Example 32](../examples/32_beh2_feasibility.py) also accepts
`--train-only`. The [NumPy audit](../scripts/check_beh2_report.py)
checks reported results against their data, keeping integrity failures
separate from scientific misses. The three flags are `states_pass`,
`regional_pass` and `pointwise_pass`. Predictions use estimator
(derivative, finite), source block (ground, mean excited) and geometry
axes. All JSON losses and relative errors are fractions.
