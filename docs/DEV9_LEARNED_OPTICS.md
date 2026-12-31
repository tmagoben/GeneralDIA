# What optical data add to a learned H₃⁺ Hamiltonian

Two models can reproduce the same three energies and the entire Cartesian
line tensor, yet disagree about how strongly the excited pair absorbs.
This experiment asks whether the oscillator sum can distinguish those
models on distorted triangles. It connects the [dev7 Hamiltonian](DEV7_COMPATIBILITY_AND_LEARNING.md)
with the [dev8 optical reference](DEV8_TRANSITION_STRENGTHS.md).

## Results

Each fit uses 36 distinct training shapes and 98 held-out shapes of the
same ion. The table reports the largest absolute errors over held-out
geometries and seeds 0, 7 and 23. Tensor errors use the largest Cartesian
component in $e^2 a_0^2$. Oscillator sums are dimensionless.

| Basis | Energy (hartree) | Line tensor | Oscillator sum | Flipped oscillator sum |
| --- | ---: | ---: | ---: | ---: |
| STO-3G | 6.97e-5 | 9.54e-5 | 5.47e-5 | 7.85e-3 |
| 6-31G | 5.26e-5 | 7.59e-5 | 6.23e-5 | 3.14e-3 |

The flipped model exceeded the oscillator tolerance on every distorted
path. Both models passed at the two equilateral geometries. At degeneracy
the excitation energies are equal, so redistributing intensity between
the two states leaves the oscillator sum unchanged.

The [offline Berry-phase test](../tests/test_learned_h3plus_optics.py)
checks each excited eigenline for both signs on the six distorted paths.
Both signs give $|\gamma|=\pi$ on the enclosing circles and ellipses
and zero on the displaced circles. The minimum adjacent overlap magnitude
exceeded 0.95 across all 144 model loops. These are model-frame checks.
The physical cross-AO reference tests remain in dev7.

All six fits selected the original spectral fit's sign. These data
distinguish the two possible alignments within this model. They do not
demonstrate improved accuracy over the particular initial sign chosen by
the spectral optimizer. Synthetic tests require recovery with either sign.

[Saved models and numerical results](../tests/goldens/h3plus_learned_optics.json)
include training errors, coefficients, thresholds, solver settings,
software versions and source and geometry hashes. The offline test also
applies all six fits to the four dev8 geometries in each orbital basis.

## Transition model and fit

The latent coordinates label bonds (01, 02, 12). Set $P=I-\mathbf{1}\mathbf{1}^T/3$.
The columns of $X$ are the centered Cartesian vectors of the opposite
protons in order (2, 1, 0), in angstrom. For scalar weights $w_i$ in
$e a_0/\mathrm{angstrom}$ the ground-to-pair transition block is

$$
D=X\operatorname{diag}(w)P, \qquad Q=DD^T, \qquad
f=\frac{2}{3}\operatorname{tr}\left[D(H-E_A I)D^T\right].
$$

$D\mathbf{1}=0$ removes the spectator ground state. Translation cancels
through centering. Under a spatial orthogonal transformation $O$ and an
induced bond permutation $B$, the model gives $D'=ODB^T$, $H'=BHB^T$,
$Q'=OQO^T$ and $f'=f$. These predictions require no differentiation of
degenerate eigenvectors.

1. Fit the 16 dev7 Hamiltonian parameters to ordered training energies.
2. Choose an orthonormal basis $U$ for the E plane, put $Y=XU$ and form
   $W=U\sqrt{Y^+Q(Y^+)^T}U^T$ using the positive matrix square root.
   Here $Y^+$ denotes the pseudoinverse. On the molecular plane
   $XWW^TX^T=Q$. The choice of positive square root fixes a model
   convention. It does not recover molecular wavefunctions.
3. Invert $W=P\operatorname{diag}(w)P$ using
   $w_i=3W_{ii}-\operatorname{tr}(W)/2$. Fit one shared linear map
   to these weights by least squares. Its 12 inputs are the six dev7
   invariant features and $d_i,td_i,t^2d_i,\lVert d\rVert^2d_i,d_i^2,td_i^2$,
   where $t=(\bar r-0.875)/0.05$ and $d_i=(r_i-\bar r)/0.06$.
4. Write $H=E_A(I-P)+E_E P+T$, with $T$ traceless within E.
   Negating all four splitting coefficients sends $T$ to $-T$ and
   interchanges the two excitation energies assigned to the same
   eigenvectors. Hold $D$ fixed. The spectrum and $Q$ are unchanged.
   The centered contribution changes sign.

$$
\delta f=f-\frac{2}{3}(E_E-E_A)\operatorname{tr}(Q)
        =\frac{2}{3}\operatorname{tr}(DTD^T).
$$

Select the sign with smaller training mean absolute error in $\delta f$.
Each side uses its own energies and tensor when subtracting the mean-gap
term. Reject a tie within $10^{-10}$. For the two nonzero eigenvalues
$q_+\ge q_-$ of the line tensor the physical bound is
$|\delta f|\le(E_2-E_1)(q_+-q_-)/3$. The extremes assign the brighter
principal direction to one excitation energy or the other. The fit
rejects inconsistent training labels, rank loss and out-of-plane signal.
Use float64 labels for these numerical checks.

## Held-out experiment

Training uses one representative per dev7 symmetry orbit at mean bonds
0.850, 0.875 and 0.900 Å, radii 0.030, 0.060 and 0.090 Å, and angles
$0.17+k\pi/6$ for $k=0,1,2,3$. Four-root PySCF singlet FCI with charge
+1 provides the training energies and transition density matrices. Only
the first three energies enter the fit. The fourth root checks isolation.

An exploratory calculation used the dev7 evaluation lengths. The reported
experiment reserves 0.8575 and 0.8925 Å for evaluation. Each has an
equilateral center and three 16-point paths at angles $0.11+k\pi/8$.
The paths are a circle of radius 0.070 Å, an ellipse with semiaxes
0.065 and 0.040 Å, and a circle of radius 0.018 Å displaced by 0.055 Å
along the first branching axis. Sorted bond triples rounded to $10^{-9}$ Å
exclude symmetry-equivalent training shapes.

For each basis, all fits finish before held-out labels are computed.
The reference diagonalizes the two-electron Hamiltonian on symmetric
spatial products in orthonormalized AOs and explicitly sums the lines.
Training and evaluation share PySCF AO integrals. This checks the model
against a separate solver within each basis. It leaves basis convergence
and experimental accuracy open.

Every path and seed must pass all applicable limits.

| Quantity | Requirement |
| --- | --- |
| Maximum energy error | ≤ 0.005 hartree |
| Maximum Cartesian error in $Q$ | ≤ 0.0005 $e^2 a_0^2$ |
| Maximum errors in $f$ and $\delta f$ | ≤ 0.0003 and ≤ 0.00005 |
| Physical ground and upper isolation, model ground isolation | ≥ 0.001 hartree |
| Physical and model pair gaps | ≤ 1e-8 hartree at centers, ≥ 1e-4 hartree elsewhere |
| Flipped spectrum and tensor change | ≤ 1e-10 in their respective units |
| Flipped oscillator error | Within tolerance at centers and above tolerance somewhere on each distorted path |

Individual line tensors are a diagnostic only at resolved splittings.
Their worst component errors were 0.000491 and 0.00116 $e^2 a_0^2$ in
STO-3G and 6-31G respectively. A small band error can hide larger errors
in individual lines. Nuclear dynamics, A1–E Hamiltonian mixing, permanent
ionic dipoles and a unique electronic gauge remain outside this test.

## Reproduce

From the checkout with Python 3.10 or later, run the following commands.

```sh
python -m pip install -e '.[dev,pyscf]'
OMP_NUM_THREADS=1 python examples/19_learned_h3plus_optics.py > h3plus_learned_optics.json
OMP_NUM_THREADS=1 python examples/19_learned_h3plus_optics.py --summary > summary.json
python -m pytest -q tests/test_h3plus_optics.py tests/test_learned_h3plus_optics.py
```

The first command after installation emits full per-path JSON and exits
nonzero on a failed gate. The molecular CI job archives that report.
Use the summary option to regenerate the compact model fixture. The
offline replay also runs with only the dev dependencies installed via
`python -m pytest -q tests/test_learned_h3plus_optics.py -m "not optional"`.
