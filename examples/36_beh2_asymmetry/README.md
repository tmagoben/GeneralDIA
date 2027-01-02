# BeH₂ • Asymmetric stretch and the excited-state crossing

**The two mean bond lengths exchange order six times in 40 fs.** A separate electronic calculation finds that introducing an axial displacement moves the conical intersection along the linear geometry. Its electronic sign change persists. An excited-state simulation then tests a two-state model near this seam.

![Stretch, purity, seam and numerical integration](BeH2-dev24-stretch.png)

The ground-state run and the excited-state run use different preparations, potentials and time windows. Neither is a continuation of the other. The two phase studies below remain on the equal-bond plane to isolate one change at a time.

| Study | Main result | Interpretation |
|---|---|---|
| [Geometric phase](core/README.md) | At 3 fs the central strip holds 0.570% with π phase and 4.469% in the zero-phase control | The dip survives four resolutions. The final refinement changes the difference by 0.109 percentage points. |
| [Coherent launch](matched/README.md) | 26.21% versus 15.63% upper population at 5 fs at the same mean energy | Changing relative phase and retuning momentum changes parity weights and energy spread. |
| [3D ground singlet](movie/README.md) | Axial purity reaches 0.9162 at 35.4 fs | Coupling builds correlations with the other two nuclear coordinates. |
| [3D excited pair](pair_movie/README.md) | Refined upper population of 54.60% at 1.25 fs for the displaced packet | A local approximation to two excited channels. Its accuracy as a molecular prediction is unestablished. |

## 1. Release the equal-bond constraint

Write $u$ for half the H–H separation, $v$ for the transverse displacement of the H midpoint from Be, and $a$ for its new longitudinal component. For $\alpha=2m_\mathrm{H}/(2m_\mathrm{H}+m_\mathrm{Be})$ the center-of-mass coordinates are

$$
\mathbf r_{\mathrm{Be}}=(-\alpha v,0,-\alpha a),\qquad
\mathbf r_{\pm}=((1-\alpha)v,0,(1-\alpha)a\pm u).
$$

Thus $R_\pm=\sqrt{(u\pm a)^2+v^2}$ and $R_+^2-R_-^2=4ua$. At $a=0$ both lengths recover the dev21 result. These are three nuclear coordinates with the H–H direction fixed and a single bending plane. Rotation and the second bending direction of a linear molecule are excluded. “Right” and “left” label the two H sites along this oriented axis. Crossing mean bond lengths does not exchange atoms.

Removing translation gives a constant diagonal mass metric. In atomic units the equation is

$$
i\partial_t\Psi =
\left[-\frac{\partial_u^2}{2\mu_u}
-\frac{\partial_v^2+\partial_a^2}{2\mu_v}+V(u,v,a)\right]\Psi,\qquad
\mu_u=2m_{\rm H},\quad
\mu_v=\mu_a=\frac{2m_{\rm H}m_{\rm Be}}{2m_{\rm H}+m_{\rm Be}}.
$$

Use the existing H and Be-9 masses. The sine-DVR states include square roots of quadrature weights and obey Dirichlet conditions. A fourth-order composition of symmetric split steps evolves the packet without normalizing between steps. Unit tests compare against analytic Cartesian tangents, dense diagonalization, a separable two-dimensional limit, reverse propagation and direct Schmidt singular values.

## 2. The ground-state film

Compute 4,225 direct six-electron, seven-orbital FCI/STO-3G solutions on 25 × 13 × 13 nodes. Use the singlet sector even under $y\mapsto-y$. At unequal lengths the old $z$ reflection relates opposite values of $a$. It no longer acts within a generic geometry, so we remove that restriction. Extend the energy by reflection in $a$ and $v$ and use tensor quintic interpolation with no extrapolation. The zero is the earlier linear minimum of −15.595246751245046 hartree.

At 104 additional geometries, an independent full-singlet calculation changes orbital orthogonalization, atom order and origin. It shares the PySCF integrals and spin projector. The restricted ground energies agree with full singlets to within $6.3\times10^{-13}$ eV. The largest interpolation errors are 4.75 µeV on 64 probes around the packet and 19.7 µeV across all probes. These are sampled checks within one basis.

The initial state is a real product Gaussian with density means $(1.365,0.170,0.085)$ Å and standard deviations $(0.055,0.105,0.056)$ Å. Its energy is 0.56741 eV above the minimum. The domain spans $[0.83,2.27]\times[-1.08,1.08]\times[-0.54,0.54]$ Å. Use 64 × 72 × 48 intervals and a 0.1 fs step. Record every 0.2 fs. The movie shows shells enclosing approximately 50% and 90% of the same probability.

The initial means of $R_+$ and $R_-$ are 1.464 and 1.295 Å. Their difference changes sign near 3.60, 9.94, 17.06, 23.54, 30.46 and 37.18 fs by linear interpolation between samples. At 40 fs the squared overlap with the initial packet is 0.563. The reduced density operator and purity for the asymmetric coordinate are

$$
(\rho_a)_{kl}=\sum_{ij}\Psi_{ijk}\Psi^*_{ijl},\qquad
\mathcal P_a=\mathrm{Tr}\,\rho_a^2 .
$$

For the separate potential $V(u,v,0)+V(u_e,0,a)-V(u_e,0,0)$, $u_e=1.3164790034$ Å, the product remains separable within numerical error. Under the full potential the purity falls and recovers repeatedly. This diagnoses correlations between coordinates of a pure nuclear state. It is independent of electronic decoherence.

- In the main run, norm error stays below $6\times10^{-13}$ and energy drift below $1.1\times10^{-7}$ eV. The maximum mass within 0.09 Å of a wall is $1.77\times10^{-7}$ or less.
- Refining to 80 × 90 × 60 intervals changes the mean bond difference by less than $4\times10^{-11}$ Å. Halving the time step changes it by at most $1.01\times10^{-6}$ Å. Cubic interpolation changes it by at most $1.60\times10^{-6}$ Å. Mirroring the initial displacement exchanges the mean bond lengths.
- A smaller box reaches $1.12\times10^{-5}$ at the edge. The original narrower trial, with widths $(0.038,0.070,0.036)$ Å, reaches $7.91\times10^{-4}$ using an inclusive 0.09 Å strip. Both exceed the $10^{-5}$ screen. The narrower trial has higher momentum variance and is preserved as a warning. The film uses the wider preparation.

## 3. Follow the intersection through three coordinates

On the linear cut $v=0$ the two crossing states retain opposite $x$ parity. They are ranks **2 and 3 counting from zero** in the larger $y$-even singlet sector. An additional state that was odd under the discarded reflection lies below them. The smaller dev22 sector labeled the pair 1 and 2. We track the pair via the signed gap $\mathrm{Tr}[X(H-\bar E I)]$ within the two-root space. Here $X$ represents $x$ reflection and $\bar E$ is the mean pair energy. This avoids choosing individual eigenvectors at a degeneracy.

| $a$ in Å | Crossing $u_c$ in Å | Energy in eV | Gap at the old $u_c$ in eV |
|---:|---:|---:|---:|
| 0 | 1.821030 | 11.0603 | 0 |
| 0.08 | 1.819452 | 11.0917 | 0.0151 |
| 0.16 | 1.814747 | 11.1862 | 0.0577 |
| 0.24 | 1.806922 | 11.3459 | 0.1209 |

Seven nonnegative displacements and a mirrored −0.12 Å control are recorded in results/seam.csv. Both local gap slopes remain nonzero. At each displacement, 12- and 24-link circular loops of radius 0.02 Å around the shifted crossing give sign −1 for each sheet. Moving each loop center 0.06 Å to the right gives +1. The overlaps include the moving atomic orbitals and determinant minors. A finite gap evaluated at the old geometry is therefore compatible with a displaced seam.

## 4. A short excited-state passage

Build a separate model at 1,215 geometries. The reference pair at $(1.80,0,0)$ Å is ordered by $x$ parity, odd then even. For the physical two-state overlap $S=L\Sigma R^T$ against this reference use the polar rotation $O=LR^T$. Fit

$$
V_\mathrm{pair}=O\,\mathrm{diag}(E_2,E_3)\,O^T .
$$

The diagonal entries are even in $v$ and $a$. The off-diagonal is odd in $v$ and even in $a$. At 64 held-out points maximum matrix-element interpolation error is below 1.21 µeV for each of three reference choices. The reference overlap is weaker near the box corners. For the main trajectory less than 0.655% of the probability encounters interpolated minimum singular values below 0.85 at any sample. Changing the reference from 1.80 to 1.70 or 1.94 Å moves the upper population by up to 0.029 percentage points. This tests sensitivity within an approximate representation. The 1.94 Å chart has poor coverage at launch.

**Approximation.** The two-channel model uses a scalar kinetic operator in the fitted frame. It omits residual derivative couplings, the external-state metric correction and other electronic states. Matching two energies or a seam does not validate those omissions. The 3D pair calculation is exploratory. Its populations cannot be compared directly with the three-channel 2D result.

Launch the first quasi-diabatic component with means $(1.675,0.020,0.080)$ Å, widths $(0.043,0.048,0.045)$ Å and $p_u=24$ a.u. This gives 1.56% initial upper adiabatic occupation. Use a fourth-order split with exact local two-by-two exponentials on $[1.38,2.22]\times[-0.48,0.48]^2$ Å with 42 × 48 × 48 intervals, time step 0.0125 fs and 101 samples. The 0.06 Å edge mass stays below $6.2\times10^{-7}$. At 1.25 fs the movie's native-grid upper population is 54.55%. Halving the time step changes the trace by less than $3\times10^{-11}$ in probability.

### Why the population measurement needs its own grid

The projector onto the upper adiabatic state varies rapidly near the seam. With $V_\mathrm{pair}=\bar E I+D$ and $r^2=\tfrac12\mathrm{Tr}(D^2)$, $P_+=(I+D/r)/2$. The smooth two-component state and this projector require different numerical resolutions. For a centered control set $a_0=0$ and solve for $p_u=24.33346$ a.u. to match the displaced mean energy of 13.14909 eV. At fixed momentum the centered energy differs.

| Endpoint measurement at 1.25 fs | Displaced | Centered, matched | Difference in percentage points |
|---|---:|---:|---:|
| Native 42 × 48 × 48 | 54.554% | 54.529% | +0.026 |
| Native 56 × 64 × 64 | 54.451% | 54.686% | −0.236 |
| Common 336 × 384 × 96 | 54.596% | 54.829% | −0.233 |

For each of the two propagation grids, zero-pad the terminal sine coefficients, invert on the measurement grid with orthonormal scaling and evaluate $P_+$ there. No additional time evolution is involved. The two propagated solutions agree to within $1.1\times10^{-8}$ in absolute population on the finest shared measurement grid. The apparent sign reversal comes from sampling the projector. The final difference is small, depends on this model and preparation, and has no established molecular error bound. The movie reports native-grid values for all frames. Only the endpoints are remeasured.

## Reproduction

In a repository checkout, install GeneralDIA with the dynamics extra. Run the following from this example directory. The numeric audit uses the archived CSVs and fitted surfaces. The figure needs Matplotlib.

~~~sh
python validate.py
python core/audit.py
python matched/audit.py
python plot.py
~~~

Use the following commands to regenerate the full ground and pair histories from the supplied grids. The controls write only compact records and pair endpoints. About 350 MB of free space suffices for these histories.

~~~sh
python propagate.py
python pair.py
python pair.py --case fine
python pair.py --case matched
python pair.py --case matched_fine
python project.py
~~~

For a full numerical replay, also run **python propagate.py --case NAME** for coarse, fine, half, mirror, cubic, separable, smaller and narrow. Run **python pair.py --case NAME** for left, right, cubic, centered and half. Then run **python validate.py --folder outputs**. This uses the archived electronic checks by default. See the two movie directories for rendering and the core and matched directories for the separate 2D studies.

For optional electronic regeneration, install the PySCF extra and use **python build_volume.py**, **python check_volume.py**, **python seam.py** and **python pair_grid.py**. These require the package and support a workers option. Rebuilt grids go into outputs/recomputed. The new probe and seam tables go into outputs. Use **--electronic outputs** on the validation command after regeneration. The dynamics scripts read the grids in data. Compare physical quantities across eigensolver environments since signs of the reference basis can differ.
