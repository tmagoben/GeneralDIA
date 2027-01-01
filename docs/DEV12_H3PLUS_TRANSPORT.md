# Learning how the H₃⁺ electronic frame moves

[Dev11](DEV11_H3PLUS_MANIFOLD.md) compared states at adjacent geometries
as if they shared one fixed electronic frame. Changing the equilateral
reference changed the predictions. Dev12 keeps the fitted Hamiltonians and
dipoles fixed for each reference and learns how the frames overlap. It
uses extra electronic-structure data during training. Prediction takes
only the two geometries.

## Results on four new paths

The table gives the worst relative error in the dipole-weighted overlap
over three equilateral references (0.850, 0.875 and 0.900 Å), four paths
and both directions. The last two columns measure the largest change in
the prediction when the reference changes, normalized by the physical
vector norm. Lower is better in every column.

| Basis | Singlets | Fixed frame | Orthogonal part | Full overlap | Disagreement, fixed | Disagreement, full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| STO-3G | 3 | 2.178% | 0.272% | 0.0866% | 2.823% | 0.00392% |
| STO-3G | 6 | 1.924% | 0.263% | 0.0388% | 2.580% | 0.00433% |
| 6-31G | 3 | 6.734% | 0.384% | 0.0178% | 8.761% | 0.00180% |
| 6-31G | 6 | 3.192% | 0.377% | 0.1634% | 3.937% | 0.03257% |

Every matched path direction improved at every reference with the full
overlap. The comparisons share training data, geometries and reversed
edges. They are correlated. Under this transport model, six states have
the smaller worst error in STO-3G and three have the smaller worst error
in 6-31G. Increasing the state count alone is an unreliable way to choose
a model for this target.

The orthogonal part explains most of the reduction in reference sensitivity.
Keeping the full overlap further reduces the prediction error and permits
ground-state projection loss. In the six-state 6-31G calculation, the
mean absolute error in that loss on the new paths falls from
$5.54\times10^{-5}$ with either orthogonal model to $1.41\times10^{-8}$
with the full overlap.

## Comparison on the six original paths

The fixed-frame column includes the two alternate references as well as
the primary 0.875 Å reference. The [driver](../examples/22_h3plus_transport.py)
can check all original physical and fixed-frame vectors directly against
example 21. The new paths play no role in this comparison.

| Basis | Singlets | Fixed frame | Orthogonal part | Full overlap | Disagreement, fixed | Disagreement, full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| STO-3G | 3 | 2.318% | 0.306% | 0.0907% | 2.719% | 0.00412% |
| STO-3G | 6 | 1.997% | 0.353% | 0.0411% | 2.484% | 0.00455% |
| 6-31G | 3 | 6.995% | 0.470% | 0.0190% | 8.599% | 0.00190% |
| 6-31G | 6 | 3.500% | 0.559% | 0.1477% | 3.860% | 0.03466% |

## Training from physical overlaps

Use the same 39 training shapes, 219 labeled frames and 30 polynomial
features as dev11. Let $\Phi_i$ have the first $K$ physical singlets as
columns at training point $i$, where $K$ is three or six. We compute
all $S_{ij}=\Phi_i^T\Phi_j$ with cross-geometry atomic-orbital (AO)
integrals. There are 23,871 distinct off-diagonal pairs per basis.
[The batched calculation](../generaldia/electronic_structure/h3plus_gram.py)
uses a combined AO list only to obtain the mixed overlap blocks. Each
singlet calculation still describes one two-electron ion.

For reference index $a$, take $Q_i=\mathrm{polar}(S_{ai})$, retaining
either determinant sign. In the coordinates of the dev11 operators the
frame is $F_i=\Phi_iQ_i^T$. Its pairwise Gram matrix has blocks

$$
G_{ij}=Q_i S_{ij}Q_j^T.
$$

Let $X$ be the dev11 design matrix and $X^+$ its pseudoinverse. If we
could regress the columns of $F$ directly in a common Hilbert space,
the Gram matrix of the resulting polynomial coefficients would be

$$
C=(X^+\otimes I_K)G(X^+\otimes I_K)^T.
$$

[The fit](../generaldia/h3plus_transport.py) uses this expression to
avoid constructing the wavefunctions on a common real-space grid.
Factor $C=A^TA$ and partition $A$ into 30 column blocks $A_m$ of width
$K$. At any aligned geometry $R$, evaluate

$$
\widehat F(R)=\mathrm{polar}\left(\sum_m X_m(R) A_m\right),\qquad
T_{ij}=\widehat F(R_i)^T\widehat F(R_j).
$$

The rectangular polar factor has orthonormal columns. Each predicted
frame uses at most $30K$ auxiliary coordinates. These coordinates are a
factorization of the fitted overlaps. The Hamiltonian still has $K$ states.
The construction gives identity self-overlap, reciprocity
$T_{ji}=T_{ij}^T$, singular values at most one and a positive semidefinite
Gram matrix for any set of predictions. It allows different geometries
to span different subspaces.

The fit checks block symmetry, identity diagonal and positivity of the
training Gram matrix. The $10^{-9}$ diagonal shift appears only in the
positivity check. The fit rejects unresolved projections onto the anchor
and predicted frames with minimum singular value below 0.85. The tests
include inconsistent triples whose individual pairwise overlaps are
contractions, local sign and basis changes, and an independent fit in
a known ambient space.

## What changes at prediction time

Let $V_i$ diagonalize the frozen fitted Hamiltonian at point $i$.
The overlap in the energy basis is $V_i^T T_{ij} V_j$. The fixed-frame
control substitutes the identity for $T_{ij}$. The orthogonal control
takes its square polar factor, discarding contraction on each link.
The dipoles and energies remain identical across these three comparisons.

We score the original [dev10 target](DEV10_H3PLUS_MIXING.md) using only
the lowest excited pair, even for the six-state models. Both directions
include the closing edge and use the destination dipoles. For each
directed path and reference $a$, the relative error is
$\|\widehat B_a-B\|_F/\|B\|_F$. Disagreement is the maximum over pairs
$a,b$ of $\|\widehat B_a-\widehat B_b\|_F/\|B\|_F$. This measures changes
in the vectors themselves, including direction. Each table reports the
largest value over the indicated paths and directions.

For each directed edge, we also compare the predicted and physical
projection deficits $1-\sum_{n=0}^{K-1}|S_{0n}|^2$ at the same cutoff.
This diagnostic concerns one electronic projection. It cannot establish
time-dependent populations or propagation accuracy.

## Validation and limits

The four new loops contain 24 geometries each. Their mean bond length is
$R_0+0.003\sin(2\theta+\alpha)$ Å, with $(R_0,\alpha)$ equal to
$(0.864,0.38)$ or $(0.886,-0.61)$. For each choice we rotate two
ellipses in the dev11 distortion plane by $\alpha$ radians. One encloses
the intersection with semiaxes 0.058 and 0.039 Å. The other has center
$(0.051,0)$ Å and semiaxes 0.019 and 0.014 Å before rotation.
Angles start at 0.23 radians and increase by $\pi/12$. Sorted bond triples
at $10^{-9}$ Å precision exclude any duplication between training, the
96 original tests and the 96 additional tests.

All comparisons retain the dev11 energy, optical, gap, phase and
directional error tolerances. The tests require an absolute Berry phase
of $\pi$ for each excited state on enclosing loops and zero on displaced
loops, within 0.06 radians. Predictions are frozen before the driver
computes physical labels for each path. The benchmark also checks the
learned links against a direct fit in a synthetic space of known dimension.

These loops sample a local interpolation region with fixed atom labeling
and aligned Cartesian axes. The results do not establish accuracy for a
different molecule, a unique diabatic gauge or a reliable time evolution.
The dense training matrix grows quadratically in the number of geometries.
The next test is how much of the gain survives when only a subset of
pairwise overlaps is available.

## Reproduce

Run from a source checkout. Example 22 works on its own. The commands
below also verify all the original predictions against dev11 and compare
every new physical vector against a second determinant-FCI implementation.

~~~sh
python -m pip install -e '.[dev,pyscf]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python examples/21_h3plus_manifold.py > h3plus_manifold.json
python examples/22_h3plus_transport.py --check-dev11 h3plus_manifold.json --check-fci > h3plus_transport.json
python -m pytest -q tests/test_h3plus_gram.py tests/test_h3plus_transport*.py
~~~

The molecular workflow archives all vectors, deficits, phases, per-path
metrics, source fingerprints and environment versions. Run example 22
with `--summary` to regenerate the [compact fixture](../tests/goldens/h3plus_transport.json).
