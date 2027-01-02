# BeH₂ • Launch geometry and upper-sheet transfer

At the six sampled starting offsets the peak upper population decreases monotonically, even when all packets have the same mean initial energy. The decline from 0 to 0.18 Å is 27.04 percentage points at matched energy. The peak also arrives 0.725 fs earlier.

![Peak and time-dependent upper population](BeH2-dev23-launches.png)

## How to read the sweep

Here the impact parameter is the **initial signed transverse displacement** $v_0$ of a finite-width wave packet. Its value can differ from the packet's mean displacement at the intersection. The launch is the dev22 tapered Gaussian on the lower excited A₁ sheet with $u_0=1.60$ Å, $\sigma_u=0.040$ Å and $\sigma_v=0.055$ Å. The transverse phase gradient is zero. The propagation keeps the three local singlets, overlap transport, metric correction and fourth-order step with Δt = 0.025 fs. The full domain spans 1.14 to 3.38 Å along $u$ and −1.28 to 1.28 Å along $v$. The sweep uses 0.02 Å spacing.

The fixed series uses $p_u=18$ a.u. At each offset in the matched series Brent's method solves for a positive momentum with the same initial expectation of the discrete Hamiltonian as the +0.02 Å launch, 11.72831248 eV relative to the dev21 reference. The two series share this launch. At 0.18 Å the fixed series starts 0.139 eV below this reference launch. Restoring the mean energy raises the peak by 1.90 percentage points. The offset trend survives this control. The distribution of energies and the speed still vary.

| $v_0$ (Å) | Fixed peak | Fixed at 5 fs | Matched $p_u$ (a.u.) | Matched peak | Peak time (fs) | Matched at 5 fs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | 44.68% | 42.35% | 17.985 | 44.61% | 3.675 | 42.28% |
| 0.02 | 44.05% | 41.74% | 18.000 | 44.05% | 3.675 | 41.74% |
| 0.06 | 39.42% | 37.16% | 18.117 | 39.89% | 3.600 | 37.64% |
| 0.10 | 31.71% | 29.54% | 18.338 | 32.85% | 3.450 | 30.69% |
| 0.14 | 23.17% | 21.08% | 18.645 | 24.84% | 3.225 | 22.72% |
| 0.18 | 15.67% | 13.59%† | 19.012 | 17.57% | 2.950 | 15.38% |

The three populations sum over the full nuclear mesh. P₂ is the highest of three local energy ranks in the selected symmetry sector. Peaks are maxima over the 201 recorded samples. Values at 5 fs describe the first passage in this reduced model. They do not establish asymptotic product yields.

## Controls and numerical checks

- At +0.02 Å, changing $p_u$ to 16 and 20 a.u. gives peaks of 35.10% and 52.83% and final values of 32.73%† and 50.73%. Changing $σ_v$ to 0.045 and 0.065 Å at fixed $p_u=18$ gives peaks of 42.60% and 44.06% and final values of 40.22% and 41.83%. Both controls change the mean energy. The 0.01 percentage point difference between the broad and baseline peaks is below the observed scale of grid sensitivity.
- Reflection from +0.10 to −0.10 Å changes populations by at most 2.22 × 10⁻¹³. For excited channels with population above 10⁻⁶, the mean bond lengths agree within 4.05 × 10⁻¹⁴ Å and the signed mean bends reverse within 2.80 × 10⁻¹² degrees.
- The taper shifts mean $u$ by 7.82 × 10⁻⁷ Å or less. The largest absolute errors in mean $v$ and its standard deviation are below 1.4 × 10⁻¹⁶ Å. Energy matching is accurate to 3.1 × 10⁻¹⁴ eV. Across 16 launches the maximum norm error is 3.60 × 10⁻¹² and the maximum energy drift is 5.14 × 10⁻⁹ eV.
- † The edge screen requires less than 10⁻⁵ probability in the outer 0.08 Å strips. The slow launch first exceeds it at 4.550 fs and the fixed 0.18 Å case at 4.950 fs. Treat their 5 fs values as provisional. All matched-energy runs pass through 5 fs. A follow-up check through 4 fs covers every peak and gives a maximum edge mass of 2.79 × 10⁻⁶. Moving the walls inward by 0.06 Å at small $u$ and 0.16 Å elsewhere changes P₂ by at most 2.21 × 10⁻⁶ in the two flagged runs. This stress test leaves both warnings in place.
- The 0.01 Å grid gives matched peaks of 44.703% and 17.602% at 0 and 0.18 Å, a decline of 27.101 percentage points. Across eight fine comparisons the largest change is 0.098 percentage points or less at peak and 0.258 points or less at any sampled time. At 5 fs the fine fixed 0.18 Å case just clears the screen (9.86 × 10⁻⁶). The fine slow case still fails (2.05 × 10⁻⁵). These checks probe discretization and boundary sensitivity within the same electronic model.

## Reproduce

Use Python 3.10+, NumPy, SciPy and Matplotlib. In this directory, audit the saved records and regenerate the graphic with

~~~sh
python sweep.py --audit-only
python sensitivity.py --audit-only
python plot.py
~~~

For new propagations, supply a directory containing the dev22 run.py, its importable dependencies, and data/grid1.npz and data/grid2.npz. The extracted dev22 bundle works directly. The repository's examples/34_beh2_multistate directory works with GeneralDIA installed. The following commands keep the supplied results unchanged.

~~~sh
python sweep.py --base ../../34_beh2_multistate --workers 2 --out replay
python sensitivity.py --base ../../34_beh2_multistate --workers 2 --out replay
python plot.py --results replay --out replay/launches.png
~~~

The results folder contains launch parameters, trajectories, and per-launch summaries in launches.csv, traces.csv and summary.csv. Columns p0, p1 and p2 are probabilities. R and b are conditional mean bond lengths (Å) and signed bends (degrees), blank for essentially unoccupied channels. The checks.json record gives conservation, mirror, boundary and dev22 grid checks. The script prints the two 5 fs edge warnings even on successful reproduction. The compact dev22_fine.csv preserves time_fs and p2 from dev22 main, offset and matched_offset on the fine mesh. The sensitivity.csv and sensitivity.json records cover five additional fine runs and two smaller-box checks. Differences in checks.json use coarse minus fine. The sensitivity.json differences use the alternative run minus the full coarse run.
