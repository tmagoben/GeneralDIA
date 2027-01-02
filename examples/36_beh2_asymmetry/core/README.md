# BeH₂ geometric phase • Refining the crossing

**At 3 fs, the central detector contains 0.570% of the nuclear probability with a π phase and 4.469% in the zero-phase control on the 0.005 Å mesh.** The ordering survives all four resolutions. The measured contrast still depends on resolution.

![Probability and contrast versus grid spacing](BeH2-dev24-core.png)

This is the single-sheet sign experiment from dev23. We hold the lower excited adiabatic energy, scalar metric, incoming density and mean energy identical within each comparison. Electronic transitions are absent in both evolutions. These results describe planar propagation on one sheet and cannot identify a phase contribution to a multistate yield or to motion along the asymmetric stretch.

## How to read the comparison

Use half the H–H distance $u$, signed bend displacement $v$, and intersection $(u_c,0)$ with $u_c=1.8210298728$ Å. The tapered Gaussian starts at $(1.60,0.02)$ Å with standard deviations $(0.040,0.055)$ Å and momenta $(18,0)$ in atomic units. Integrate the quadrature-weighted density over $0.12<u-u_c<0.48$ Å and $|v|<0.06$ Å. Each value uses the full initial norm as its denominator.

| Spacing (Å) | π phase | Zero phase | Difference (percentage points) |
|---:|---:|---:|---:|
| 0.020000 | 0.5854% | 5.6192% | 5.0338 |
| 0.010000 | 0.5738% | 4.8190% | 4.2452 |
| 0.006667 | 0.5709% | 4.5790% | 4.0081 |
| 0.005000 | 0.5697% | 4.4685% | 3.8989 |

The 0.02 Å row reuses dev23's fourth-order split result. We independently evolve the 0.01 Å grid and the two finer grids with a Chebyshev expansion. The dev23 half-step result at 0.01 Å agrees within 0.000091 percentage points in the detector at the four common observation times. The last refinement changes the contrast by 0.1092 percentage points. Almost all that difference comes from the zero-phase control. The sequence supports a depletion, with no extrapolation to zero spacing.

## Electronic resolution and checks

The positive scalar correction at a node uses its four physical neighbor overlaps from the six-electron, seven-orbital FCI/STO-3G calculation. With $h$ in Å, $a_0$ in Å and masses in atomic units, the correction in hartree is

$$
M_h=\sum_{q=u,v}\frac{a_0^2}{4\mu_q h^2}
\left(2-|s_{q,-}|^2-|s_{q,+}|^2\right).
$$

- At 0.01 Å every node and link comes from dev23. For each finer mesh the inner square $\max(|u-u_c|,|v|)<0.12$ Å has fresh direct FCI values, including a one-node halo for the metric. The reflection of positive bends supplies negative bends. Each inner grid contains exactly one plaquette with a negative loop product at the intersection.
- Outside that square, bicubic interpolation of the 0.01 Å grid supplies the energy. Bicubic interpolation gives the two scalar corrections $M_{0.01}$ and $M_{0.02}$ at the new nodes. To remove the leading spacing error in the smooth region, approximate $M_h=M_{0.01}+(M_{0.01}-M_{0.02})(0.01^2-h^2)/(0.02^2-0.01^2)$. We assume that the exterior retains the loop topology measured on the two dev23 meshes.
- At 84 sampled outer nodes on each centered refined grid, direct calculations give maximum errors below 1.33 µeV in energy and 0.122 meV in the metric correction. These are sample maxima. The singular core is never interpolated. Its peak correction grows from 5.960 eV at 0.01 Å to 23.772 eV at 0.005 Å.
- On the 0.006667 Å mesh, reducing the direct square's half-width from 0.12 Å to 0.08 Å shifts the contrast by 0.000157 percentage points. A separate calculation shifts the longitudinal nodes by a quarter cell toward smaller $u$ and recomputes the direct patch. Partial-cell weights keep the detector boundaries fixed. This changes the contrast by 0.02656 percentage points. The latter test includes both core placement and quadrature sensitivity.

## Independent time evolution

In a real scalar gauge all horizontal links are positive. The only negative vertical links cross $v=0$ where $u>u_c$. Let $D=-1$ in the quadrant $u>u_c$, $v>0$ and $+1$ elsewhere. Use $D=I$ for the matched zero-phase control. The Hamiltonian acts as

$$
H=K_u+D K_v D+E_1+M_h.
$$

Both $K_q$ use a type-I sine basis and zero-amplitude walls. Take bounds $L=\min(E_1+M_h)$ and $U=\max(E_1+M_h)+\max K_u+\max K_v$, where the kinetic maxima are the largest sine-mode eigenvalues. Set $c=(U+L)/2$, $a=(U-L)/2$, and $X=(H-cI)/a$. For each one-femtosecond interval $\tau$ expressed in atomic units, compute

$$
e^{-iH\tau}z=e^{-ic\tau}
\left[J_0(a\tau)z+2\sum_{n=1}^N(-i)^nJ_n(a\tau)T_n(X)z\right].
$$

The polynomial degree is $\lceil a\tau+17(a\tau)^{1/3}+24\rceil$. The last eight coefficient magnitudes must stay below $10^{-16}$. The dense 48-dimensional check compares both ray choices with explicit diagonalization and gives an amplitude error below $1.1\times10^{-13}$. No normalization is applied after launch.

All ten new trajectories are sampled at 0, 1, 2 and 3 fs. Maximum sampled norm error is 1.15 × 10⁻¹² and the maximum energy range is 1.40 × 10⁻¹¹ eV. The 0.01, 0.006667 and 0.005 Å meshes contain 222 × 254, 314 × 374 and 404 × 494 interior nodes. To avoid extrapolating the outer electronic fields, the refined boxes are slightly smaller than the original box. The largest sampled probability in the outer 0.08 Å strips is 1.56 × 10⁻⁶, below the $10^{-5}$ screen. This diagnostic does not bound unsampled wall effects.

## Reproduce

Run in this directory with Python 3.10+, NumPy and SciPy. Matplotlib is needed only to redraw the chart. The audit reads the saved traces and checks the independent dense propagation. The repeated calculations use dev23's scalar1.npz and scalar2.npz by default in a repository checkout. Outside the checkout pass **--data DIRECTORY** to repeat.py, pointing at the folder containing those files. The same option on audit.py additionally verifies the sampled electronic interpolation errors.

~~~sh
python audit.py
python plot.py
python repeat.py
python audit.py --folder outputs
~~~

The file data/dev23.csv extracts every 40th sample through 3 fs from the dev23 scalar comparisons. The compact inner patches under data include signed overlaps and independent outer probes. Each output stem begins with berry or positive, then a divisor $d$ for $h=0.02/d$, the patch half-width in hundredths of an Å and an optional shift suffix. The 0.01 Å reference uses the entire direct grid. The band column integrates all $v$ within the longitudinal detector window. The core column uses the square with half-width 0.02 Å.

For an optional electronic rebuild, install GeneralDIA with PySCF. Outside the repository pass **--base DIRECTORY** pointing to the folder containing the dev22 electronic.py solver. These commands write new patch files to outputs. Physical overlap signs can change between eigensolvers. Check the loop products and squared magnitudes before using regenerated patches in data.

~~~sh
python electronic_patch.py
python electronic_patch.py --divisor 3 --shifted
~~~
