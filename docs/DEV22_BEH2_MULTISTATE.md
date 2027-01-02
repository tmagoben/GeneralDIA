# BeH₂ · Electronic transport and nuclear branching

**In a deliberately excited wave packet, 44.15% reaches the upper
excited sheet at 3.650 fs.** By 5 fs its population is 41.79%.
The lower excited packet is broader in the bend, while the upper one
is centered at a longer bond length. This short-time population is
specific to a prepared state and an electronic representation.

## What changed from dev21

The dev21 packet evolved on a single ground-state surface. First use
that trajectory to ask where a fixed electronic reference is accurate.
Then solve a new scattering problem with an excited initial state and
an outward momentum. No laser pulse, experimental preparation, or
spontaneous excitation of the original packet is assumed.

Both studies keep the Be–H lengths equal and fix the H–H direction.
With signed departure $b$ from linearity and common bond length $R$,

$$
u=R\cos(b/2),\qquad v=R\sin(b/2),\qquad
\mu_u=2m_{\rm H},\quad \mu_v=\frac{2m_{\rm H}m_{\rm Be}}{2m_{\rm H}+m_{\rm Be}}.
$$

With $\alpha=2m_{\rm H}/(2m_{\rm H}+m_{\rm Be})$, place Be at
$(-\alpha v,0,0)$ and the hydrogens at $((1-\alpha)v,0,\pm u)$.
Calculate electronic overlaps in this center-of-mass frame.

## 1. Test one frame across mixed geometries

The five lowest singlets from the dev20 screen remain separated from
the sixth throughout the 546-point sample within the dev21 display
window, $1.02\le R\le1.74$ Å and $|b|\le40^\circ$. The smallest
sampled gap is 0.02923 hartree. A common 13 × 17 bivariate spline
fit of the aligned Hamiltonian gives at most 0.0000171 eV spectral-norm
error across 80 fresh mixed-direction probes.

An accurate energy matrix can coexist with a poorly represented
electronic subspace. For $S_{ij}=\Phi_i^\dagger\Phi_j$, measure the
worst retained amplitude by $\sigma_{\min}(S_{ij})$. The 1.33 Å linear
reference misses the dev20 floor of 0.85 at 244 of 546 geometries.
Nearest-reference selection among 15 fixed landmarks clears the floor
at every sampled geometry, with minimum 0.92302. This checks coverage
only. A discontinuous switch between independently aligned matrices
would leave the required inter-frame rotations unspecified.

At 11.36 fs, an estimated 16.91% of the dev21 probability lies inside
the displayed region where the single-reference projection is weak.
The maximum unclassified mass outside that window is 2.11%. The
five-state polar-link product around the positive-bend half of the
window gives a maximum absolute eigenphase of 0.06996 rad with 128
links. This residual rotation motivates keeping electronic transport
in the kinetic operator. See the separate frame audit for full details.

## 2. Identify the crossing and keep a closed symmetry sector

The actual dynamics extend beyond that first rectangle. They use a
new physical link grid. The equal-bond planar Hamiltonian commutes
with $y\mapsto-y$ and $z\mapsto-z$ at every geometry. The second
reflection exchanges identical H atoms. The nuclear derivatives with
respect to $u,v$ preserve both symmetries.

Retain the three lowest singlets even under both reflections, labeled
$A_1$ on the bent geometries, with continuity of that symmetry choice
at linearity. The state indices 0, 1 and 2 refer to the ground, lower
excited and upper excited **within this sector**. They need not be
consecutive energy ranks across all spatial symmetries. A fourth
even-even state is computed to check separation.

Use a six-electron, seven-orbital STO-3G full configuration interaction
calculation. Symmetric and antisymmetric H combinations and symmetric
orthogonalization give orbitals of definite reflection parity. The 1,225
determinants at $M_S=0$ reduce to 321 even-even determinants and then
152 singlets. A separate full-singlet diagonalization using RHF orbitals
and subsequent reflection projection checks 20 geometries. Maximum
energy discrepancy is $2.85\times10^{-14}$ hartree. Independent orbital
transformations on 48 links reproduce the signed overlap matrices to
$1.48\times10^{-12}$ per entry after aligning the local signs. These
routes share the atomic integrals and the singlet projector.

On the linear cut the two excited states have opposite parity under
$x\mapsto-x$. Their signed energy gap vanishes at $u=1.821029873$ Å,
$v=0$, 11.06025 eV above the linear ground minimum. The gap opens
linearly at approximately 9.737 and 4.695 eV/Å along $u$ and $v$.
A 0.04 Å radius loop with 16 and 32 samples returns the signs
$(+1,-1,-1)$ from products of single-sheet overlaps. The two excited
sheets each acquire a geometric phase of $\pi$. Moving the loop center
0.12 Å toward larger $u$ gives $(+1,+1,+1)$. These tests identify a
conical intersection in this constrained symmetry sector.

## 3. Propagate with physical overlaps

Expand the molecular state as $\Psi=\sum_{a=0}^{2}\Phi_a(q)\chi_a(q,t)$.
For a real orthonormal frame $\Phi$, define the projector
$\Pi=\Phi\Phi^\dagger$, the connection $A_d=\Phi^\dagger\partial_d\Phi$
and the positive matrix $G_d=(\partial_d\Phi)^\dagger(1-\Pi)\partial_d\Phi$.
Projection of the nuclear kinetic operator gives, in atomic units,

$$
i\partial_t\boldsymbol\chi=
\left[\mathbf E+
\sum_{d=u,v}\frac{-(\partial_d+A_d)^2+G_d}{2\mu_d}\right]\boldsymbol\chi.
$$

Use determinant overlaps between neighbors, including the cross-geometry
atomic-orbital overlaps. For $S_{ij}=L\Sigma W^\dagger$, the orthogonal
link $U_{ij}=LW^\dagger$ maps coefficients at $j$ back to $i$. For a
line of step $\delta_d$ in bohr, approximate the metric term by

$$
G_d(i)\simeq
\frac{2I-S_{i-,i}^\dagger S_{i-,i}-S_{i,i+}S_{i,i+}^\dagger}{2\delta_d^2}.
$$

Along each coordinate line set $Q_0=I$ and $Q_{i+1}=Q_iU_{i,i+1}$.
Transform the coefficients with $Q_i$, apply the sine-basis kinetic
phase, and rotate back. The two directions have different rotations.
The split operator uses local matrix exponentials of
$W=\mathbf E+\sum_d G_d/(2\mu_d)$ and each directional kinetic operator
$K_d$. With $F_X(t)=\exp(-itX)$, one second-order step is

$$
S_2(h)=F_W(h/2)F_{K_u}(h/2)F_{K_v}(h)F_{K_u}(h/2)F_W(h/2).
$$

Compose three steps of duration $wh,(1-2w)h,wh$ with
$w=(2-2^{1/3})^{-1}$ for fourth-order time propagation. A 40-dimensional
coupled model provides a dense diagonalization check. The grid step
affects both electronic link transport and nuclear quadrature.

The primary grid uses 225 × 257 nodes including zero-amplitude walls.
Direct electronic solutions at 29,025 geometries cover $1.14\le u\le3.38$
Å and $0\le v\le1.28$ Å. Reflection in $x$ supplies negative $v$, including
the reflection parities at the seam. The sampled minimum third-to-fourth
gap is 0.10983 eV and the minimum neighbor singular value is 0.98771.
The local state count remains a model approximation.

## 4. Specify the initial state and read the film

Prepare the lower excited sheet with the quadrature-weighted equivalent of

$$
\chi_1(u,v,0)=C f(u)\exp\left[
-\frac{(u-1.60)^2}{4(0.040)^2}
-\frac{(v-0.020)^2}{4(0.055)^2}
+i\,18\,\frac{u-1.60}{a_0}\right].
$$

Lengths here are in Å and $a_0$ is one bohr in Å. The other two
amplitudes start at zero. Sign transport orients the initial eigenvector
continuously over the incoming support. A cosine-squared taper $f$
falls from one at 1.76 Å to zero at 1.82 Å before the sign cut. Normalize
once. Propagate with a 0.025 fs step for 5 fs, recording all 201 states.
The initial total energy is 11.728317 eV above the dev21 reference.

In the film each channel uses its actual weight. Transform density
by $R/2$ for the Jacobian and $\pi/180$ for degrees. Every map shares
the same logarithmic scale. The diamond locates the intersection.
Means and populations use the whole grid. For $P_a=\int|\chi_a|^2du\,dv$,
the conditional mean is $\int R|\chi_a|^2du\,dv/P_a$.

| Time (fs) | Ground | Lower excited | Upper excited | Mean R lower (Å) | Mean R upper (Å) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 100% | 0 | 1.601 | — |
| 2.000 | 1.62 ppm | 72.83% | 27.17% | 1.752 | 1.877 |
| 3.650 | 21.03 ppm | 55.85% | 44.15% | 1.831 | 1.972 |
| 5.000 | 125.74 ppm | 58.20% | 41.79% | 1.903 | 2.045 |

At 5 fs, the bend standard deviations are 15.65° and 7.75° on the
lower and upper excited sheets. Conditional fractions beyond $|b|=10°$
are 64.26% and 19.39%. The overlap of the square roots of the two
normalized nuclear densities is 0.545. The branches still overlap in
configuration space. No measurement, decoherence model or eventual
chemical product assignment enters the calculation.

## 5. Interpret the controls

| Variation | Peak upper population | Population at 5 fs |
| --- | ---: | ---: |
| Main incoming packet | 44.147% | 41.785% |
| Initial v = 0.140 Å, same momentum | 23.225% | 21.100% |
| Initial v = 0.140 Å, matched mean energy | 24.891% | 22.745% |
| Keep only the two excited sheets | 44.148% | 41.786% |
| Omit the external-state metric | 44.186% | 41.838% |
| Independent adiabatic surfaces | 0 | 0 |

Changing the offset at fixed momentum lowers the mean initial energy by
0.08755 eV. Matching the original energy by solving for momentum
18.6448206443 atomic units leaves a substantial difference in transfer.
The energy distributions and momenta can still differ. The excited-pair
control projects the links onto the pair before taking their polar
factors. The independent-surface control sets every link to the identity
in the energy basis and uses 0.0125 fs steps. A separate ground-sheet
launch with the same incoming nuclear packet keeps the combined excited
probability below $3.52\times10^{-6}$ over the 3 fs checked.

## 6. Numerical checks and limits

| Test | Result |
| --- | ---: |
| Maximum norm-squared drift | 1.62e−12 |
| Maximum energy drift (eV) | 1.52e−9 |
| Largest mass in the outer 0.08 Å strips | 5.16e−6 |
| Halve the step, maximum population difference | 2.56e−9 |
| Reduce the box, maximum population difference | 1.70e−6 |
| Double grid spacing to 0.02 Å, maximum population difference | 0.00250 |
| Rotate each local basis and reverse all steps, state error | 1.96e−12 |

The spatial comparison gives a 0.25 percentage point difference at
worst. The peak shifts one frame on the coarser grid. Extra digits
identify the recorded frames and help reproduce the calculation.
The numerical checks do not estimate basis-set or dimensional reduction
errors. Asymmetric stretching, the second bending component, rotation
and higher even-even singlet channels remain outside this model. The
physical meaning of each population is tied to an energy-ordered
adiabatic projector within the stated symmetry sector.

## Run example 34

The [five-state frame audit](../examples/34_beh2_multistate/frames/FRAME_AUDIT.md)
describes the 546 geometries and the original packet coverage check.
To replay the multistate example with the supplied physical link files,
start at the repository root with Python 3.10 or later.

~~~sh
python -m pip install -e ".[dynamics]" "Pillow>=10"
cd examples/34_beh2_multistate
python frames/frames.py
python run.py
python viewer.py outputs/main.npz --csv outputs/main.csv
~~~

Open the generated HTML in a browser. Use `python run.py --case all`
to produce the main calculation and all nine variations, then run
`python validate.py`. Validation checks every density frame against
the population CSV, changes local bases and propagates backward. The
`outputs/` directory is ignored by Git. The 201-frame history uses
about 262 MiB. Keep at least 500 MB free for dynamics and 1.5 GB for
the optional electronic rebuild.

With the `pyscf` extra installed, the following commands independently
check the supplied physical grids and optionally recalculate them.
Limit BLAS and OpenMP to one thread per worker.

~~~sh
python check_electronic.py --grids data/grid1.npz data/grid2.npz --out outputs/check.json
python build_grid.py --workers 2 --fine
~~~

The rebuild stores new grids under `outputs/recomputed/`. Validate
them by passing those two paths to `check_electronic.py --grids`.
Across eigensolvers the signs of the states can change. Compare the
invariant quantities. To reuse the main input filenames, keep the
original data in a separate copy. The numerical tests in
`tests/test_coupled_plane.py` include a gauge test, scalar limit,
direct diagonalization check, and invalid input checks.
