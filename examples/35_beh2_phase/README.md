# BeH₂ at an excited-state crossing

**The fastest flow through the crossing and the largest electronic transfer occur at different times.** In the original three-channel launch the flux peaks at 1.775 fs. The upper electronic population peaks 1.875 fs later, at 44.15%. At 5 fs, 71.48% of the nuclear probability is beyond the dividing line and 41.79% occupies the upper channel.

This experiment uses the two coordinates of dev22. The two Be–H lengths are equal, $u$ is half the H–H distance and $v$ is the signed transverse displacement of the H midpoint relative to Be. A signed displacement represents a planar bend. The two signs are related by reflection. The film shows probability amplitudes squared and a current field. Its arrows do not trace classical paths.

Use the three lowest even–even singlets in the chosen reflection sector of a six-electron, seven-orbital FCI/STO-3G calculation. Ranks 0, 1 and 2 are local energies within that sector. All electronic populations sum over the entire nuclear mesh. The crossing between 1 and 2 is at $(u_c,0)$ with $u_c=1.821029873$ Å. The tapered lower-excited packet starts at $(1.60,0.02)$ Å with standard deviations $(0.040,0.055)$ Å, momentum $(18,0)$ in atomic units and zero initial population on the other sheets. This is a constrained, deliberately excited first passage. Product yields, other symmetry sectors, other basis sets and an unconstrained molecule remain outside the calculation.

## 1. Which way does the probability move?

Work on the 0.01 Å dev22 grid with a fourth-order step of 0.025 fs. For axis $d$, let $Q_d$ be the cumulative product of orthogonal polar factors of the neighbor overlap matrices along that line. Each component vector $z$ includes a factor $\sqrt{\Delta u\Delta v}$ for quadrature. Use $y_d=Q_dz$ and differentiate the sine interpolant in this transported frame. With $a_0$ in Å, atomic time $t_a$ in fs, masses in electron masses and $d$ measured in Å,

$$
j_d=\frac{a_0^2}{\mu_d t_a\Delta u\Delta v}
\operatorname{Im}\left(y_d^\dagger\partial_d y_d\right).
$$

Changing the local real electronic basis leaves only a constant orthogonal transformation per line in $y_d$. The resulting current density, in Å⁻¹ fs⁻¹, is invariant. A type-I sine transform gives the mode coefficients and a cosine transform evaluates the derivative. Tests compare with analytic functions, random local rotations and reflections, time reversal and a direct change of occupancy.

Put the cut at $u_*=1.825$ Å, between the same two nodes that bracket the intersection. Use the diagonal projector $D$ onto $u>u_*$ and the line kinetic matrix $K_u$ in hartree. Every other term commutes with $D$. The exact semidiscrete flux in fs⁻¹ is

$$
F(t)=\frac{d}{dt}\langle D\rangle
=\frac{2}{t_a}\operatorname{Im}
\sum_{u>u_*,v} y_u^\dagger(K_u y_u).
$$

| Quantity | Reference result |
|---|---:|
| Peak net flux | 0.391608 fs⁻¹ |
| Integrated flux at 5 fs, Simpson rule | 0.71477083 |
| Direct probability beyond the cut at 5 fs | 0.71476662 |
| Net flux integral through the $v>0$ side | 0.42481 |
| Net flux integral through the $v<0$ side | 0.28994 |

The largest continuity residual at 0.05 fs intervals is $4.22\times10^{-6}$ or less. The two side estimates come from six-node interpolation of $j_u$ to the cut, dividing the $v=0$ weight equally. Their instantaneous sum differs from the exact discrete flux by at most $3.88\times10^{-4}$ fs⁻¹. These are signed spatial crossings, including any backflow. They say where probability crosses a line. The electronic population measures a different quantity.

## 2. Does the electronic sign change redirect the packet?

![Single-sheet density and three-state interference](BeH2-dev23-phase.png)

Project onto the lower excited sheet alone. This removes electronic transitions in both runs. A nearly orthogonal scalar link on the original mesh makes its sign unreliable, even though the coupled subspace is smooth. Recompute the FCI energies and determinant overlaps with the intersection centered in a grid cell. The 0.01 and 0.02 Å grids use 28,672 and 7,168 independent positive-bend electronic solutions respectively. Reflection supplies the other half. The maximum eigenpair residual is below $3.6\times10^{-14}$ hartree.

For each real overlap $s_{ij}$ the transport sign is $\ell_{ij}=\operatorname{sgn}(s_{ij})$. The product of the four signs around a cell is independent of local eigenvector signs. Exactly one product is negative on each grid. Both minimum overlap magnitudes exceed 0.434. A sign choice constructed by parallel transport places all remaining negative links on one ray from the crossing to the boundary.

Compare these links with $s_{ij}\mapsto |s_{ij}|$. This removes the negative loop product while leaving the metric correction unchanged, since it uses squared overlaps. Both runs have identical incoming density, masses, local potential, taper and mean energy within each grid. The diagnostic measures sensitivity to the geometric sign on a **single adiabatic sheet**. It cannot assign a geometric-phase percentage to three-state transfer.

At 3 fs measure the unconditional mass inside $0.12<u-u_c<0.48$ Å and $|v|<0.06$ Å.

| Grid | Step | π phase | Zero phase | Difference in percentage points |
|---|---:|---:|---:|---:|
| 0.02 Å | 0.0125 fs | 0.585% | 5.619% | 5.034 |
| 0.01 Å | 0.0125 fs | 0.574% | 4.820% | 4.246 |
| 0.01 Å | 0.00625 fs | 0.574% | 4.819% | 4.245 |

The central depletion also survives conditioning on occupancy of the same longitudinal band, giving 2.93% versus 20.83% at the finer spacing. Varying the strip half-width over 0.02–0.10 Å in 0.02 Å increments preserves the ordering. The fine-grid half-step changes strip probability by at most 0.00103 percentage points through 3 fs. The full-step maximum energy drift of 0.000146 eV decreases to 0.0000158 eV or less with half steps. The geometric correction is sharply concentrated at the crossing. The substantial change of the zero-phase result with grid spacing limits quantitative interpretation. No continuum extrapolation is made.

Monitor the outer 0.08 Å strips for probability above $10^{-5}$. At 3 fs all six runs remain below $6.1\times10^{-7}$. The first fine-grid warnings occur at 3.425 fs with the π phase and 3.525 fs in the control. Later records are retained to expose the boundary effect. Only the first 3 fs enter the scalar figure and comparison.

## 3. Can the incoming relative phase change transfer?

Return to the full three-state Hamiltonian. Prepare two packets $A$ and $B$ at $v_0=\pm0.14$ Å with the same longitudinal momentum of 18 a.u. and the same incoming electronic sign convention. Propagate both independently. Their real overlap $S=0.039176844$ matters for normalization.

$$
\Psi_\phi(t)=\frac{A(t)+e^{i\phi}B(t)}
{\sqrt{2(1+S\cos\phi)}} .
$$

For an operator invariant under the reflection exchanging the packets, the two opposite-parity sectors have a zero cross matrix element. Its expectation at any phase is $wO_0+(1-w)O_\pi$ with $w=(1+S)(1+\cos\phi)/[2(1+S\cos\phi)]$. This identity drives the viewer's phase control. It applies to the integrated upper population and the reflection-symmetric detectors, including the line density at $v=0$. The map and net flux in the viewer always show the original single launch.

| Preparation | Mean energy above reference | Peak upper population | Peak time | At 5 fs |
|---|---:|---:|---:|---:|
| In phase | 11.61852 eV | 26.80% | 3.775 fs | 25.77% |
| Incoherent 50:50 mixture | 11.64077 eV | 23.22% | 3.275 fs | 21.10% |
| Opposite phase | 11.66484 eV | 20.07% | 2.950 fs | 16.05% |

The relative phase changes the initial state, its parity content and its energy. The 9.71 percentage point spread at 5 fs includes all those changes. The mirror relation holds to $8\times10^{-13}$ in amplitude norm and the expected downstream nodes switch sheets. At $v=0$ beyond the crossing the lower excited density vanishes for the in-phase pair and the upper excited density vanishes for the opposite pair. The two meshes differ by at most 0.132 percentage points in these population traces. Both meshes pass the edge check through 5 fs.

## 4. What matters for the next model?

- **Launch geometry.** The [16-launch study](sweep/SWEEP.md) holds the mean initial energy fixed while varying the starting displacement. Peak transfer decreases monotonically at the six sampled offsets on the 0.02 Å grid. Fine-grid endpoint checks give 44.70% at zero offset and 17.60% at 0.18 Å. Separate momentum and width controls are included. The slow and fixed-momentum 0.18 Å cases trigger late edge warnings on the coarse grid. All sampled peaks precede the warnings.
- **Electronic truncation.** The [state-count study](states/README.md) screens every contiguous window of 3–12 singlets. Only 3 and 6 have full-rank links everywhere on both meshes. Keeping 4 or 5 loses a symmetry partner. On the refined longitudinal grid, increasing the number from 3 to 6 changes the upper population by at most 0.00821 percentage points. The three new channels carry less than 20 ppm together. Halving the longitudinal spacing alone shifts the six-state trace by up to 0.1891 percentage points.
- **Decision.** Use three states for this short launch in this sector. Prioritize resolving the single-sheet core and checking a larger box before using a quantitative geometric-phase contrast or extending the observation time. Other launches and molecular models need their own state-count checks.

## Reproduce

For a checkout, install GeneralDIA with its dynamics extra from the repository root. Run these commands from this example directory. The numerical audit reads existing data and requires NumPy and SciPy. Plotting adds Matplotlib. For the viewer and movie see the [renderer guide](movie/README.md).

~~~sh
python validate.py
python sweep/sweep.py --audit-only
python sweep/sensitivity.py --audit-only
python states/audit.py
python plot.py
~~~

Regenerate all main observables with the supplied grids. The flow record alone needs about 218 MiB on disk. The later validation reads the new outputs. The two substudies have their own instructions above.

~~~sh
python flow.py
python interference.py
python interference.py --stride 2
python phase.py
python phase.py --positive
python phase.py --half
python phase.py --positive --half
python phase.py --stride 2
python phase.py --stride 2 --positive
python validate.py --folder outputs
python plot.py --folder outputs --out outputs/comparison.png
~~~

To rebuild both staggered electronic grids, install the PySCF extra and run **python staggered.py --workers 2**. This takes considerably longer than the numerical audit. Recomputed grids go under outputs/recomputed. The row caches under outputs/scalar_cache1 and outputs/scalar_cache2 are reused. Start with empty caches after changes to the molecule, mesh or solver. Independent eigensolvers can change individual signs. Compare loop signs, overlap magnitudes and observables.

The primary data files are in results. The CSVs use fs, eV, Å and probability fractions. The two 3 fs NPZ snapshots contain density per Å² in axis order $(u,v)$. The numeric summary includes the boundary warnings. In the interference CSVs, columns ending in axis_Ainv are line densities in inverse Å. The flow CSV side columns are signed rates in inverse fs. The full arrays in outputs are regenerated locally to keep the example compact.
