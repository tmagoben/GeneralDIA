# Which data constrain A₁–E mixing in H₃⁺?

The [dev9 optical fit](DEV9_LEARNED_OPTICS.md) leaves its ground vector fixed.
Dev10 lets that vector rotate into the excited plane as the triangle distorts.
We fit the rotation using electronic overlaps between geometries, weighted by
transition dipoles at the destination. With identity transport in a fixed
bond frame, the fitted model distinguishes the direction of mixing even
when spectra, static optical observables and Berry phases agree.

## Results

The table gives worst errors over both directions of six held-out paths and
three frozen optical checkpoints per orbital basis. A path error is the
Frobenius norm of the vector residual divided by the Frobenius norm of the
physical vectors on that path. The last column gives the smallest cosine
between any predicted vector and its reference.

| Orbital basis | Fitted | No mixing | Reversed sign | Minimum cosine |
| --- | ---: | ---: | ---: | ---: |
| STO-3G | 1.884% | 100% | 199.90% | 0.99968 |
| 6-31G | 2.459% | 100% | 200.10% | 0.99946 |

The unmixed model predicts zero. The opposite sign predicts the negative
of the fitted vector. Both controls pass the static and Berry checks.
The three seeds initialize the earlier spectral fit. For a fixed basis
their optical transition weights agree to numerical precision, so they
provide little independent variation in this deterministic regression.

### What the result leaves unresolved

The three-state model has a unitary overlap matrix between complete model
frames. The physical three-state submatrix can lose weight to the remaining
electronic space. We record the forward ground-state deficit

$$
L_i=1-\sum_{k=0}^{2}|\langle g_i|k_{i+1}\rangle|^2.
$$

Its maximum was $2.329\times10^{-4}$ in STO-3G and $3.654\times10^{-4}$
in 6-31G. These are single-step projection deficits. They do not measure
time-dependent populations or accumulated trajectory errors. A fit to a
normalized ratio can succeed despite this missing weight. Testing the
dependence on step size and the number of retained states is a natural
next check.

## Directed cross-geometry target

Let $S^{ij}_{mn}=\langle m_i|n_j\rangle$ be the physical overlap from
geometry $i$ to $j$ and $D^j_{\alpha e}=\langle g_j|\mu_\alpha|e_j\rangle$
the ground-to-pair transition moments. We evaluate

$$
B^{ij}_\alpha =
\frac{\sum_{e=1}^2 S^{ij}_{0e}(D^j_{\alpha e})^*}{S^{ij}_{00}}
=\frac{\langle g_i|P_{E,j}\mu_\alpha|g_j\rangle}
       {\langle g_i|g_j\rangle}.
$$

Here $P_{E,j}$ projects onto the two excited states at the destination.
The numerator and denominator pick up the same ground-state phase.
A unitary change of the destination pair cancels inside the projector.
The vector has units of $e a_0$. It is a computed cross-geometry constraint,
not a directly measured spectrum or a derivative coupling. No energy gap
appears in its denominator. We require $|S^{ij}_{00}|\ge0.95$.

Reversal uses $(S^{ij})^\dagger$ and the dipoles at $i$. Simply negating
the forward result would lose information. A common rigid motion of the
two geometries preserves the comparison after transforming the Cartesian
vector. Moving one geometry relative to the other changes the overlap.

## Model and identifiability

Let $a=(1,1,1)^T/\sqrt{3}$, $P=I-aa^T$ and $H_9,D_9$ denote the frozen
Hamiltonian and Cartesian transition block. With the [dev7 bond
coordinates](DEV7_COMPATIBILITY_AND_LEARNING.md) $d$ and $t$, set

$$
F=P[d,td,t^2d,\|d\|^2d,d^{\circ2},td^{\circ2}],\qquad
v=F\beta,\qquad c=(1+v^Tv)^{-1/2},\qquad u=cv.
$$

The square in $d^{\circ2}$ acts elementwise. A smooth orthogonal rotation
uses no division by the distortion magnitude.

$$
U=P+caa^T+ua^T-au^T-\frac{uu^T}{1+c},\qquad g=Ua=c(a+v).
$$

The model returns $H=U H_9 U^T$ and $D=D_9 U^T$. This preserves the
eigenvalues, line tensor and oscillator sum by construction. Mixing is
visible in $P H a$ away from the equilateral geometry. The model assumes
identity transport between points in its mixed bond frame, giving

$$
B^{ij}_{\rm model}=\frac{D_j g_i}{g_j^Tg_i}.
$$

At an equilateral source, $g_i=a$ and $U_j^Ta=c_j(a-v_j)$. Since
$D_{9,j}a=0$, the target reduces to $-D_{9,j}F_j\beta$. We solve for six
real coefficients by linear least squares on the training pairs only.

The data constrain **relative transport under this convention**.
In the unmixed coordinates, keeping $H_9,D_9$ and inserting the connection
$U_i^TU_j$ gives identical predictions. The replay test verifies this
equivalence. Choosing identity transport in those unmixed coordinates
instead gives the zero-vector control. The results therefore leave the
absolute diabatic gauge undetermined.

## Molecular experiment and acceptance

1. Load the three [dev9 checkpoints](../tests/goldens/h3plus_learned_optics.json)
   per basis. Freeze every existing parameter. Use charge +1 and four
   all-electron singlet FCI roots with PySCF convergence tolerance 1e-11.
   The fourth root checks isolation. Compute physical determinant overlaps
   with cross-AO integrals, including direct last-to-first closure.
2. Center the labeled protons and use a proper in-plane least-squares
   rotation to align every triangle to an equilateral anchor. A pilot on
   training shapes showed sensitivity to the relative orientation when
   holding the first bond horizontal. The reported errors use this
   common aligned embedding.
3. Train on 36 links from three equilateral anchors to the 36 distinct
   dev9 distorted shapes. Anchor and destination share their mean bond
   length of 0.850, 0.875 or 0.900 Å. Ignore any adjacency between
   successive training pairs. The fit must have relative error ≤ 5%.
4. Evaluate mean bonds 0.860 and 0.890 Å. Each has a circle of radius
   0.052 Å, an ellipse with semiaxes 0.064 and 0.044 Å, and a displaced
   circle of radius 0.017 Å centered at $(0.054,0)$ Å in mode space.
   Sample angles $0.11+k\pi/8$ for $k=0,\ldots,15$. Reject duplicate
   or leaked sorted bond triples at 1e-9 Å precision. These are 96
   geometries and 96 edges per basis. Evaluating both directions reuses
   the same overlaps.
5. Require ≤ 10% relative error in each direction on each path,
   ≤ 0.0015 $e a_0$ maximum component error and ≥ 0.98 cosine on every
   link. Require nonzero reference norms, nonzero mixed coupling and
   rejection of both controls in each direction.
6. Check the dev9 energy, line tensor, oscillator and centered oscillator
   limits against fresh FCI data. Verify both excited-state Berry phases
   on the physical and all three model paths, with absolute phase π on
   enclosing loops and zero on displaced loops. Require error ≤ 0.06 rad
   and minimum link magnitude ≥ 0.65. The full numerical thresholds are
   recorded in the [driver](../examples/20_h3plus_mixing.py).

## Reproduce

Run from a source checkout with the committed optical checkpoint.

```sh
python -m pip install -e '.[dev,pyscf]'
OMP_NUM_THREADS=1 python examples/20_h3plus_mixing.py > h3plus_mixing.json
OMP_NUM_THREADS=1 python -m pytest -q tests/test_h3plus_mixing*.py
```

The molecular workflow archives the full JSON with both directional
reference vectors, per-path errors, phases, margins, coefficients,
environment and input hashes. Add `--replay` to emit the
[compact fixture](../tests/goldens/h3plus_mixing_replay.json) after a
successful run. With only the dev dependencies, run
`python -m pytest -q tests/test_h3plus_mixing*.py -m "not optional"`
to refit the saved training vectors and check the measured closing links.
