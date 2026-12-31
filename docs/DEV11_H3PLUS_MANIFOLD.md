# Do extra singlets improve the H₃⁺ link prediction?

Six singlets reduced the worst relative error and the root mean square
(RMS) error in both orbital bases. The effect was clearest in 6-31G.
At the primary equilateral reference (0.875 Å), all six paths improved in
both directions. In STO-3G, all three paths at 0.890 Å improved and the
three at 0.860 Å got slightly worse.

| Basis | Dev10 worst | Matched 3 worst | Matched 6 worst | RMS 3 | RMS 6 | Directions improved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| STO-3G | 1.884% | 1.012% | 0.839% | 0.864% | 0.789% | 6/12 |
| 6-31G | 2.459% | 2.793% | 1.697% | 2.569% | 1.293% | 12/12 |

The **matched columns** compare two fits with identical geometry inputs,
polynomial features and fitting procedure. The six-state fit has more
matrix elements and needs three additional roots per geometry. [Dev10](DEV10_H3PLUS_MIXING.md)
uses a different parameterization and training signal. Its column replays
all three archived fits as a historical comparison. Changes from dev10
alone cannot isolate the effect of adding states.

## What stays fixed

The target is the dipole-weighted overlap on a directed edge from geometry
$i$ to $j$. With physical singlet overlaps $S^{ij}_{mn}=\langle m_i|n_j\rangle$,

$$
B^{ij}_\alpha =
\frac{\sum_{e=1}^{2} S^{ij}_{0e}\langle e_j|\mu_\alpha|0_j\rangle}{S^{ij}_{00}}.
$$

Only the first excited pair contributes at either cutoff. Extra states can
change how that pair and the ground state move in the fitted representation.
Padding the smaller model with uncoupled high states preserves every vector,
even after a fixed change of basis that mixes the two blocks. A synthetic
test checks this identity and both closing directions.

Each path has 16 edges including closure. Reversal transposes the overlap and
uses the dipoles at the opposite endpoint. A path direction scores
$\|\widehat B-B\|_F/\|B\|_F$ over all 16 vectors. The RMS gives each of
the 12 path directions equal weight. The two directions reuse the same
edges and are correlated.

The geometry split comes from [example 20](../examples/20_h3plus_mixing.py).
The 39 training shapes comprise three equilateral triangles at 0.850,
0.875 and 0.900 Å and 36 distortions. All six proton labelings of each
distortion give 219 training frames including the equilateral triangles.
Each labeled triangle is centered and aligned to the equilateral axes in
the plane. An odd permutation requires a planar reflection. We check that
sorted bond triples remain disjoint from the 96 held-out geometries in
each basis. These are the original circles, ellipses and displaced circles
at 0.860 and 0.890 Å.

## How the two fits work

The [singlet solver](../generaldia/electronic_structure/h3plus_frames.py)
diagonalizes the two-electron Hamiltonian in symmetric products of
orthonormalized atomic orbitals (AOs). For coefficient matrices $C$ in
ordered AO products and mixed AO overlap $s^{ij}$, the physical overlap is

$$
S^{ij}=C_i^T(s^{ij}\otimes s^{ij})C_j.
$$

STO-3G has six singlets and 6-31G has 21. At the equilateral geometry,
retaining four splits a degenerate pair in STO-3G. Retaining five splits a
pair in 6-31G. Six is the smallest common expansion that keeps both pairs
intact. The ground state, the target band and the retained space must be
separated from adjacent excluded states by at least 0.001 hartree wherever
that boundary exists. Internal degeneracies are allowed during training.

For $K=3,6$, truncate the physical overlap from a common equilateral
reference $a$ to $i$ before taking its orthogonal polar factor. Write

$$
S^{ai}_{0:K,0:K}=U_i\Sigma_i V_i^T,\qquad Q_i=U_iV_i^T.
$$

Here the slice contains the first $K$ rows and columns. Require minimum
singular value at least 0.85. Retaining either determinant sign lets
arbitrary real eigenvector signs cancel. The real training operators are

$$
H_i=Q_i\,\mathrm{diag}(E_i)\,Q_i^T,\qquad
M_{i,\alpha}=Q_i\mu_{i,\alpha}Q_i^T.
$$

Energies include nuclear repulsion. The dipole matrices are electronic.
The nuclear term is proportional to the identity and drops out of transition
moments. The Cartesian components use the common aligned axes.

[Fit all four matrices](../generaldia/h3plus_manifold.py) by linear least
squares. For the ordered bond lengths $a,b,c$ in Å, define

$$
t=\frac{(a+b+c)/3-0.875}{0.025},\qquad
x=\frac{2a-b-c}{0.09\sqrt{6}},\qquad y=\frac{b-c}{0.09\sqrt{2}}.
$$

The 30 monomials $t^i x^j y^k$ have $0\le i\le2$ and $j+k\le3$ with
nonnegative powers. The training design has full rank and condition
number 37.98. Prediction requires only the new coordinates. Diagonalize
the entire fitted Hamiltonian, rotate the dipoles and use eigenvector
overlaps across points in the common frame. Then select the lowest three
states for scoring. Both fits preserve the expected excited-state Berry
phases and pass the energy and optical checks. In 6-31G the maximum
oscillator-sum error increases from $2.06\times10^{-5}$ to
$1.29\times10^{-4}$, still below the $3\times10^{-4}$ limit.

## Where the remaining error comes from

Three checks separate effects that a single prediction error can obscure.

**Reference geometry.** As a sensitivity check, we repeated both fits
with the other two equilateral training references. Each entry below is
the worst path-direction error. All three references use the same split.

| Reference | STO-3G, 3 | STO-3G, 6 | 6-31G, 3 | 6-31G, 6 |
| --- | ---: | ---: | ---: | ---: |
| 0.850 Å | 2.318% | 1.997% | 6.995% | 3.500% |
| 0.875 Å | 1.012% | 0.839% | 2.793% | 1.697% |
| 0.900 Å | 2.059% | 1.997% | 6.604% | 2.947% |

The improvement within each matched pair persists. At both alternate
references, even the six-state fit has a larger worst error than dev10.
The absolute accuracy depends on the reference.

**Regression.** For diagnosis only, compute $Q_i$ and the operators from
exact held-out labels after producing predictions. This replaces the
polynomial fit while retaining the approximation $Q_i^TQ_j$ to physical
transport. With six states at 0.875 Å, the resulting worst errors are
0.832% and 1.603%. The largest differences between fitted and exact
reference-frame vectors, normalized by the physical norm, are 0.039%
and 0.141%. The remaining discrepancy is already present with exact
operators. These norms need not add.

**Physical projection.** Compute the ground-state weight missing at the
destination directly from the physical overlaps in both directions,

$$
L_K^{ij}=1-\sum_{n=0}^{K-1}|S^{ij}_{0n}|^2.
$$

| Basis | Mean $L_3$ | Mean $L_6$ | Mean $L_{\rm full}$ | Fraction of missing weight recovered |
| --- | ---: | ---: | ---: | ---: |
| STO-3G | 0.00011204 | 0.00010324 | 0.00010324 | 7.85% |
| 6-31G | 0.00017892 | 0.00017854 | 0.00016009 | 0.21% |

The recovered fraction is $1-\overline L_6/\overline L_3$. The AO span
moves with the protons, so even the full finite singlet basis can lose
weight across a step. In 6-31G, the roughly halved RMS vector error
coexists with very little recovery of this missing weight. This local
aligned model does not establish a unique diabatic gauge, population
dynamics, derivative couplings or accuracy beyond the tested domain.

## Reproduce

Run from a checkout with the committed dev9 and dev10 checkpoints.

~~~sh
python -m pip install -e '.[dev,pyscf]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python examples/20_h3plus_mixing.py > h3plus_mixing.json
python examples/21_h3plus_manifold.py --check-dev10 h3plus_mixing.json > h3plus_manifold.json
python -m pytest -q tests/test_h3plus_frames.py tests/test_h3plus_manifold*.py
~~~

The [driver](../examples/21_h3plus_manifold.py) always checks the saved
closing links and dev10 worst errors. CI also compares every component
of every edge with the independent determinant-FCI calculation from
example 20 to within $10^{-7}\,e a_0$. It archives full vectors, physical
losses, model errors, phases, tolerances, input hashes and package versions.
The original per-direction 10% error limit, maximum component error of
$0.0015\,e a_0$, minimum cosine of 0.98, static limits and phase checks
apply at every reference. A six-state win is an outcome of the comparison.
Run example 21 with `--summary` to regenerate the [regression fixture](../tests/goldens/h3plus_manifold.json).
