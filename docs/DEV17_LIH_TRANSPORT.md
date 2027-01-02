# Four-electron transport on an LiH stretch

**The four-electron calculation reproduces the reference energies
and overlap contractions. The original fit missed the dev16 accuracy
target on LiH.** In the primary test at 0.006 Å the derivative predicted
ground-state projection loss with 0.191% relative error in STO-3G
and 0.491% in 6-31G. Calibrating the previous warning score did not
make it useful for choosing where to add training data.

## What changed

[Example 27](../examples/27_lih_transport.py) uses the same real
frame transport and adaptive acquisition as dev16. Its new
[determinant solver](../generaldia/electronic_structure/determinant_frames.py)
keeps all four electrons, including the Li core. RHF supplies a complete
orbital basis. The solver checks each CI root for singlet character,
orthonormality and the eigenvalue residual using the full fixed-spin
projection Hamiltonian. The two supported bases give 6 and 11 spatial
orbitals, hence 225 and 3,025 determinants in the spin projection zero
sector. The implementation accepts two or four electrons and at most
11 orbitals. Larger active spaces need a different cost assessment.

For each pair of geometries let $S$ be the molecular orbital overlap
including the mixed AO metric. In one spin sector the overlap for
occupied pairs $i<j$ and $k<l$ is the minor

$$
D_{ij,kl}=S_{ik}S_{jl}-S_{il}S_{jk}.
$$

For CI coefficient matrices $C_a,C_b$ the [column reader](../generaldia/electronic_structure/determinant_overlaps.py)
contracts $\langle C_a,D C_b D^T\rangle_F$. It reuses transposes and
never needs a product of the two determinant overlap matrices in the
full configuration space. The electronic state signs are retained.

## Choosing a state window

The [protocol](DEV17_PROTOCOL.md) froze the scan and comparisons after
a development pilot. We sampled 41 training lengths from 1.35 to 1.85 Å.
Two disjoint groups each contain 12 source lengths and both directions
at three steps. Including the targets, there are 209 distinct lengths per
basis. Calibration and final probes are interleaved, sometimes separated
by only 0.0005 Å. These are local interpolation tests.

| Basis | Min gap after 1 | Min after 2 | Max split of 3–4 | Min after 4 | Pairs acquired |
| --- | ---: | ---: | ---: | ---: | ---: |
| STO-3G | 0.11767 | 0.04975 | 1.78e-14 | 0.35029 | 190 / 820 |
| 6-31G | 0.10808 | 0.03779 | 2.49e-14 | 0.09115 | 259 / 820 |

All energy differences are in hartree over the sampled points. The
three-state cutoff divides a degenerate pair. Use two or four states.
For K = 4 the pair measurement averages the loss from both source
states, projected onto all four target states. For orthonormal source
columns $C$ of width $b$ the mean local coefficient is

$$
g_B=b^{-1}\|(I-FF^T)\dot A H^{-1}C\|_F^2,\qquad A=FH.
$$

Here $H$ is the positive polar factor of the raw fitted frame, separate
from the fitted electronic Hamiltonian. This formula generalizes the
[dev16 derivative](DEV16_LOCAL_TRANSPORT.md) and is invariant under
orthogonal changes of basis within the pair. It measures loss out of
the retained space. It does not measure mixing inside the retained space.

The first 5 and 7 landmarks in STO-3G and 6-31G respectively met the
shared 2.5e-5 training threshold. The two cutoffs share the measured
columns. All training frames are still required. The pair counts
exclude validation and the separate dense comparison.

## Primary results

For each source, average the two directed losses at a given step.
Report summed absolute error divided by summed reference loss across
the 12 test sources. The derivative estimate is $h^2g_B$. The finite
model uses the predicted source and target frames directly.

| Basis | Source | K | Derivative error at 0.006 Å | Finite model error | Fixed Li / midpoint loss |
| --- | --- | ---: | ---: | ---: | ---: |
| STO-3G | Ground | 2 | 0.1912% | 0.1912% | 0.2572 |
| STO-3G | Ground | 4 | 0.1912% | 0.1912% | 0.2572 |
| STO-3G | Pair | 4 | 0.1899% | 0.1900% | 0.2959 |
| 6-31G | Ground | 2 | 0.4909% | 0.4911% | 0.2734 |
| 6-31G | Ground | 4 | 0.4909% | 0.4911% | 0.2734 |
| 6-31G | Pair | 4 | 0.4850% | 0.4853% | 0.2697 |

All 18 comparisons exceeded the 0.05% dev16 benchmark. The derivative
error relative to the finite model shrank by a factor between 3.99
and 4.01 at each halving. Its relative error against the electronic
reference persisted. Adding roots 3 and 4 changed the ground-state
projection loss negligibly along this axial scan. We sum the squared
overlaps into the two additional roots directly to avoid cancellation.

Holding Li fixed changes the electronic overlap between geometries.
The same translation applied to both endpoints would preserve the
overlap. Here the shift is different at each bond length. The last
column divides the mean physical loss with fixed lithium by its
midpoint counterpart. Neither is a frame-independent dissociation
probability. Only the midpoint convention was fitted.

## Calibrating the warning

We scaled the disagreement between successive fits by the ratio
of total observed error to total disagreement on calibration lengths.
At 0.006 Å, the test rank correlation was −0.161 in STO-3G and
−0.420 in 6-31G for each channel. The absolute error of the scaled
warning divided by the error of a zero forecast was 1.058 and 1.010
respectively. A constant median from calibration achieved 0.552 and
0.334. None of the six settings passed. Multiplication by one positive
number cannot repair a poor ordering. Keep the existing acquisition
rule and check physical losses independently.

## Separating fit flexibility from missing overlaps

After seeing the primary result, we fixed a [separate diagnostic](DEV17_FOLLOWUP.md).
[Example 28](../examples/28_lih_ablation.py) used 12 additional source
lengths and the two signed 0.006 Å steps. All 36 lengths are disjoint
from the earlier 209. Keep K = 4 and the degree-five Hamiltonian
unchanged. Vary only the degree used to regress the electronic frame
and the set of measured training overlaps. Each entry is the relative
L1 error of the derivative estimate on the new lengths.

| Basis | Source | Adaptive 5 | Dense 5 | Adaptive 9 | Dense 9 |
| --- | --- | ---: | ---: | ---: | ---: |
| STO-3G | Ground | 0.2286% | 0.2312% | 0.0175% | 0.0102% |
| STO-3G | Pair | 0.2273% | 0.2298% | 0.0174% | 0.0102% |
| 6-31G | Ground | 0.5590% | 0.5647% | 0.1019% | 0.0422% |
| 6-31G | Pair | 0.5519% | 0.5576% | 0.1003% | 0.0416% |

At degree five, measuring all 820 training pairs barely changed the
errors. Raising the degree to nine helped even with the same adaptive
columns. The dense degree-nine configuration alone met the benchmark
in both bases on this diagnostic. Its finite ground-state predictions
had relative errors of 0.00027% and 0.04610% respectively. This small
study motivates a test of intermediate overlap budgets at higher
degree on fresh paths. It does not establish the best polynomial
degree or validate a new default.

## Checks and reproduction

Against the mixed-spin calculation at three lengths per basis, the
maximum energy disagreement was 4.27e-14 hartree or less. All 288
primary calibration and test overlap blocks agreed with PySCF's
orbital transformation to within 2.23e-15 in each entry. The largest
absolute spin-squared expectation was below 2.1e-23 and the largest
eigen-residual below 1e-10 hartree. Additional squared ground-state
overlap into roots 3 and 4 was below 2.3e-30 on these axial steps,
consistent with numerical noise. Both reference routes share finite
orbital bases and PySCF integrals. The accuracy figures measure
electronic projection loss on local stretches. They do not establish
dynamics accuracy, basis convergence, or transfer between molecules.

From the repository root with a clean Python environment, run

~~~sh
python -m pip install -e ".[dev,pyscf]"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python examples/27_lih_transport.py --check --predict-only > predictions.json
python examples/27_lih_transport.py --check > lih.json
python examples/28_lih_ablation.py > diagnostic.json
python -m pytest -q tests/test_determinant*.py tests/test_lih_*.py tests/test_frame_transport.py
~~~

The first run computes training data and freezes all predictions. The
second adds calibration before testing and checks spectra and overlap
blocks. The third runs the separate diagnostic. Loss arrays in the
primary report are indexed by step, sign (minus first), then source.
A false scientific criterion appears in the JSON even when all solver
and numerical checks pass.
