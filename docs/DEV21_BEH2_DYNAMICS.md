# BeH₂ nuclear dynamics on the lowest singlet surface

**The mean geometry nearly returns before the nuclear state does.**
At 42.88 fs the mean bond length and bend are within 0.001 Å and
0.001° of their initial values, while the stretch distribution is
3.75 times as wide. The squared overlap with the initial state is
63.37%. It reaches a local maximum of **88.04% at 44.64 fs**, the
largest recurrence after initial spreading in the 80 fs record.

This calculation follows the equal-bond slice of the dev20 geometry.
It uses the six-electron singlet solver to calculate a two-dimensional
potential. The four electronic transport fits in dev20 were trained
along individual paths. The dynamics here use directly computed energies
and a two-dimensional interpolant independent of those fits.

## 1. Keep one stretch and one signed bend

Let $m$ denote the mass of H and $M$ that of Be. Both Be–H bonds have
length $R$. The signed planar bend $b$ is zero at linearity. The usual
H–Be–H angle is $\pi-|b|$ when $b$ is measured in radians. The sign
tells us which side of the straight geometry the molecule occupies.

Keep the direction of the H–H axis fixed and take

$$
u=R\cos(b/2), \qquad v=R\sin(b/2),\qquad
R=\sqrt{u^2+v^2},\quad b=2\operatorname{atan2}(v,u).
$$

Thus $u$ is half the H–H separation and $v$ gives the signed transverse
displacement from Be to the midpoint of the two H atoms. With
$\alpha=2m/(2m+M)$ the center-of-mass coordinates are

$$
\mathbf r_{\mathrm{Be}}=(-\alpha v,0,0),\qquad
\mathbf r_{\mathrm{H}_{\pm}}=((1-\alpha)v,0,\pm u).
$$

Substitution into $\frac12\sum_i m_i|\dot{\mathbf r}_i|^2$
makes the mass metric constant and diagonal,

$$
T_{\rm cl}=\tfrac12\mu_u\dot u^2+\tfrac12\mu_v\dot v^2,\qquad
\mu_u=2m,\qquad \mu_v=\frac{2mM}{2m+M}.
$$

Be moves during bending. Holding it stationary in the kinetic energy
would change $\mu_v$. The chosen masses are $m=1836.152673426\,m_e$
and $M\simeq16424.2\,m_e$ for hydrogen and beryllium-9.

## 2. Extend the electronic potential

For each geometry, use six electrons and seven spatial orbitals in
STO-3G. Solve for two singlet roots by full configuration interaction
(FCI) including nuclear repulsion. Only the lower root enters
$V(u,v)=E_0(u,v)-E_{\rm ref}$. The second root provides a gap check.
The energy reference is the linear minimum from the earlier calculation,
$E_{\rm ref}=-15.595246751245$ hartree at $R_e=1.3164790034$ Å.

- Solve at 73 values of $u$ from 0.38 to 3.62 Å and 37 nonnegative
  values of $v$ up to 1.62 Å, in steps of 0.045 Å. The 2,701 solves
  have a maximum electronic residual of $4.87\times10^{-14}$ hartree
  and a minimum sampled gap between singlets of 0.006179 hartree.
- Reflect using $V(u,v)=V(u,-v)$ to get 73 × 73 points. Fit a
  tensor-product degree-five interpolating spline inside that box.
- Reproduce the earlier 21 × 21 plot to $7.62\times10^{-9}$ eV maximum
  absolute error. At 117 additional geometries off the fitting grid,
  the maximum error is $1.59\times10^{-8}$ eV and the RMS error is
  $4.49\times10^{-9}$ eV. Those checks cover 13 distances from 1.02
  to 1.74 Å and nine bends from 0° to 40° in the independent half-plane.

These differences measure interpolation against FCI in the same finite
basis. They give no estimate of the basis-set error. A gap on a finite
grid alone cannot establish adiabaticity.

## 3. Translate the plotted Gaussian into a state

Define the initial probability density relative to $dR\,db$. Use a
real packet with no initial phase gradient, centered at 1.35 Å and
+4° with density standard deviations 0.028 Å and 6°. Convert angle
inputs to radians before transforming coordinates. Since the Jacobian is

$$
J=\left|\frac{\partial(u,v)}{\partial(R,b)}\right|=\frac R2,
\qquad du\,dv=J\,dR\,db,
$$

the amplitude and the density plotted in the original coordinates obey

$$
\chi(u,v,0)=\mathcal N\sqrt{\frac{2}{R}}\,
  \exp\left[-\frac14\left(
  \frac{(R-R_0)^2}{\sigma_R^2}+
  \frac{(b-b_0)^2}{\sigma_b^2}\right)\right],
\qquad
P(R,b,t)=\frac R2|\chi(u,v,t)|^2 .
$$

Multiply $P$ by $\pi/180$ to obtain density per Å per degree when
lengths are in Å. The stored array is $\psi_{ij}=\chi_{ij}\sqrt{\Delta u\Delta v}$,
so $\sum_{ij}|\psi_{ij}|^2=1$ initially. Normalize once. The propagation
uses no absorbing potential and no renormalization.

## 4. Propagate the full complex amplitude

The one-surface Born–Oppenheimer equation in atomic units is

$$
i\partial_t\chi=\left[
-\frac{\partial_u^2}{2\mu_u}
-\frac{\partial_v^2}{2\mu_v}+V(u,v)
\right]\chi.
$$

Use 215 × 215 interior nodes with zero amplitude at the four walls.
The spacing is 0.015 Å. The orthonormal type-I discrete sine transform
$\mathcal S$ diagonalizes the spectral kinetic operator. Use lengths in
bohr for $L_u,L_v$ and time in atomic units for $h$.

$$
T_{kl}=\frac{(k\pi/L_u)^2}{2\mu_u}
      +\frac{(l\pi/L_v)^2}{2\mu_v},\qquad k,l=1,\ldots,215.
$$

One symmetric second-order step and its fourth-order composition are

$$
S_2(h)=e^{-iVh/2}\mathcal S^{-1}e^{-iT_{kl}h}\mathcal S e^{-iVh/2},
$$

$$
S_4(h)=S_2(wh)S_2((1-2w)h)S_2(wh),\qquad
w=(2-2^{1/3})^{-1}.
$$

Use $h=0.04$ fs after conversion, with 2,000 steps and a sample every
four steps. The 501 records include both endpoints. The evolving state
can broaden, develop nodes and interfere freely. A Gaussian assumption
enters only at initialization.

## 5. Distinguish mean motion from a quantum recurrence

For $q=R,b$ compute $\langle q\rangle=\sum_{ij}q_{ij}|\psi_{ij}|^2/
\sum_{ij}|\psi_{ij}|^2$ and the corresponding standard deviation on
the entire grid. The phase-sensitive diagnostic is

$$
P_{\rm ret}(t)=\left|\sum_{ij}\psi_{ij}(0)^*\psi_{ij}(t)\right|^2.
$$

| Time (fs) | Mean R (Å) | Mean bend (°) | SD of R (Å) | SD of bend (°) | Return |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | 1.35000 | +4.000 | 0.02800 | 6.00 | 100.00% |
| 3.68 | 1.33253 | +3.414 | 0.13423 | 9.83 | 31.91% |
| 21.44 | 1.33536 | −3.966 | 0.08346 | 6.92 | 36.42% |
| 42.88 | 1.35087 | +4.000 | 0.10497 | 6.23 | 63.37% |
| 44.64 | 1.35023 | +3.881 | 0.06848 | 7.03 | 88.04% |
| 80.00 | 1.32161 | +2.622 | 0.09974 | 13.46 | 34.72% |

The signed bend completes a cycle in about 43 fs. The width along $R$
has successive maxima roughly 7.5 fs apart. That spacing describes
the width oscillation. It is distinct from the period of the mean bond
length. Times of extrema have the 0.16 fs resolution of the output.

For a control, change only the potential to

$$
V_{\rm sep}(u,v)=V(u,0)+V(R_e,v)-V(R_e,0).
$$

This retains two cuts through the equilibrium geometry and removes
mixed potential terms in $u,v$. The initial state, kinetic operator,
box and propagation parameters are identical. A Gaussian in $R,b$
need not factor into a product in $u,v$. At 44.64 fs the control
returns 77.02% compared with 88.04% for the full potential. At 80 fs
the ordering reverses to 48.29% and 34.72% respectively. The difference
depends on time and on the coordinate choice for this control.

## 6. Assess the numerical error

The initial total energy is 0.44148954 eV above the reference. Maximum
deviations over the stored frames are $5.70\times10^{-12}$ in squared
norm and $9.80\times10^{-10}$ eV in energy. Reflection in $v$ commutes
with the Hamiltonian. The initial reflection expectation is
$\exp[-b_0^2/(2\sigma_b^2)]=0.8007374$ and its maximum drift is
$4.54\times10^{-12}$. Reversing all 2,000 steps recovers the initial
complex vector to $5.70\times10^{-12}$ in the Euclidean norm.

The following entries are maxima of absolute differences at matched
times, with the primary run as the reference.

| Variation | Mean R (Å) | Mean bend (°) | SD of R (Å) | SD of bend (°) | Return probability |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.02 fs step | 3.75e−9 | 2.81e−8 | 7.24e−9 | 8.15e−8 | 1.12e−7 |
| 287 × 287 interior nodes | 4.12e−12 | 1.18e−10 | 9.29e−11 | 2.35e−10 | 7.72e−12 |
| 2.88 Å box, same spacing | 1.43e−6 | 1.14e−5 | 2.15e−5 | 9.80e−5 | 2.92e−6 |
| Cubic potential spline | 7.64e−7 | 1.26e−4 | 1.92e−7 | 2.74e−4 | 7.35e−6 |

An independent 56-dimensional coupled test builds the sine Hamiltonian
as a dense matrix. Against its eigendecomposition, halving the step
from 0.02 to 0.01 fs reduces the state error by a factor of 16,
consistent with fourth-order convergence.

The maximum probability within 0.12 Å of a wall is below
$7.46\times10^{-7}$. In contrast, the earlier plot window (1.21 to
1.45 Å, ±24°) misses about 47.52% at 33.12 fs. The enlarged display
window (1.02 to 1.74 Å, ±40°) contains at least 97.89% at sampled times.
These fractions use subcell quadrature. A display crop never truncates
the state used for propagation or for the observables.

## Scope

These results describe a specific initial packet and a constrained
planar model in a minimal electronic basis. The asymmetric stretch,
second bending direction, overall rotation, electronic transitions and
diagonal Born–Oppenheimer correction are omitted. A partial recurrence
here is a prediction of this model. It does not establish an experimental
vibrational period or a full-dimensional revival.

## Run example 33

From the repository root in a Python 3.10+ environment, run

```sh
python -m pip install -e ".[dynamics]"
python examples/33_beh2_wavepacket/propagate.py
```

The example writes a CSV, final state and 354 MiB memory-mapped complex
history to `examples/33_beh2_wavepacket/outputs/`. To build an interactive
animation in that directory, run

```sh
python -m pip install "Pillow>=10"
python examples/33_beh2_wavepacket/viewer.py
```

Open `BeH2-dev21.html` in a browser. It works offline. The crosshair
marks the full-grid means, contours are spaced by 0.2 eV and the color
scale uses the square root of the density relative to the initial peak.
Select a marked time or either trace to inspect a frame.

To regenerate all six
trajectories, including the primary one, and check the results, run

```sh
python examples/33_beh2_wavepacket/validate.py --workers 2
```

The validator saves `validation.json` and exits with an error if a test
fails. Use `--audit-only` after all six trajectories exist. For optional
electronic reconstruction, the commands below write separate copies to
`outputs/recomputed/`. The validated reference data stay under `data/`.

```sh
python -m pip install -e ".[dynamics,pyscf]"
python examples/33_beh2_wavepacket/electronic_grid.py --workers 2
python examples/33_beh2_wavepacket/electronic_grid.py --probe --workers 2
```
