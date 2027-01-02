# BeH₂ • Four electronic states in three nuclear coordinates

**The two-state model gets the main branching ratio close for this launch. It misses a small excursion into two lower singlets.** Their combined probability peaks at 0.05433% at 0.6625 fs and falls to 0.00513% at 1.25 fs. The two levels contribute differently. Rank 1 reaches 541.67 parts per million (ppm) and rank 0 peaks earlier at 2.73 ppm. These are time-sampled populations, with 1 ppm equal to $10^{-6}$ of the total probability.

![Four-channel wave packet at the final sample](movie/BeH2-dev25-0100.png)

The [movie and interactive viewer](movie/README.md) show the nuclear density on the two crossing states. Rank 2 is cyan and rank 3 is amber. Ranks count from zero in the singlet sector even under reflection in the molecular plane. The dashed line follows the dev24 crossing seam. The contours use absolute density and the populations integrate the whole grid. The film shows the **native-grid** measurement at every frame.

## What changed

[The derivation](METHOD.md) extends the planar overlap transport to half separation, signed bend and asymmetric stretch. All three directions use physical electronic overlaps, polar transport and a positive correction for derivatives outside the retained space. The two directions of motion through a grid face can give different electronic rotations. A single globally frozen frame discards this effect.

Hold the displaced preparation at $p_u=24$ a.u. on the dev24 box. Use a common 672 × 768 × 128 midpoint quadrature of the final upper-state projector for every row below. The dev24 row remeasures its original endpoint on this same grid. Absolute populations have more uncertainty than several of the paired differences.

| Model at 1.25 fs | Rank 3 | Change from preceding row |
|---|---:|---:|
| dev24 fitted pair, scalar kinetic energy | 54.59663% | — |
| Direct pair, identity links, no correction | 54.59663% | <0.01 ppm in magnitude |
| Two states with transport | 54.61715% | +205.2 ppm |
| Two states with transport and metric | 54.60528% | −118.7 ppm |
| Three states, adding rank 1 | 54.60799% | +27.1 ppm |
| Four states, adding rank 0 | **54.60826%** | +2.7 ppm |

Transport and the metric partially cancel. At fixed momentum the net shift from the direct frozen pair is **+0.01163 percentage points**. With all four states present, omitting the metric alone gives 54.64224%, or 339.8 ppm more than the full model. The size of a correction depends on the electronic space in which it is defined. The rows describe one order of changes.

![Transport, metric and electronic-space comparisons](BeH2-dev25-comparison.png)

## Does the asymmetric stretch matter?

The answer depends on the preparation and the observable. At fixed momentum, the four-state mean energy exceeds the dev24 value by 13.3434 meV. Retuning the momentum to match the dev24 mean changes rank 3 by more than the entire fixed-momentum model comparison.

| Four-state launch | Axial center in Å | Momentum in a.u. | Mean energy in eV | Refined rank 3 |
|---|---:|---:|---:|---:|
| Displaced, same momentum as dev24 | +0.080 | 24.00000 | 13.162434 | 54.60826% |
| Centered, matched to displaced dev25 | 0 | 24.33242 | 13.162434 | 54.85119% |
| Displaced, matched to dev24 | +0.080 | 23.92485 | 13.149090 | 54.30959% |

At the dev25 energy, displaced minus centered is **−0.24293 percentage points**. At the dev24 energy, the displaced four-state packet ends 0.28703 points below the original displaced two-state packet. Retuning changes momentum. Neither comparison isolates a pure geometry effect. Matching the mean does not equate the energy distributions.

The native endpoint of the movie is 54.56602%. On that same native grid the centered control gives 54.55006%, which would imply the opposite sign. Near the seam, the adiabatic projector varies faster than the smooth two-component wavefunction. Holding each terminal state fixed and [refining only the projector integration](projection/README.md) resolves the sign. Over the last two measurement grids and both sampling rules the matched contrast varies by at most 0.00060 percentage points. For the main absolute population, switching between midpoint and interior on the final grid changes the result by 8.15 ppm. Replacing the electronic interpolant on a shared intermediate mesh shifts the main value by 0.0044 ppm or less.

![Energy-matched population comparison under quadrature refinement](projection/refinement.png)

## Checks and scope

- **Electronic space.** On the 0.02 Å grid the smallest four-state link singular value is 0.99420. In contrast, the minimum singular value for overlap of the pair with its fixed reference is 0.21781. The minimum sampled separation of ranks 3 and 4 is 0.67336 eV. All 78 [independently reconstructed signed links](spot/README.md) agree to within $3.46\times10^{-14}$ per matrix entry. Both paths use the same integrals and singlet solver.
- **Transport.** [Grid diagnostics](results/geometry.json) include the norm $\|U_xU_{y|x}-U_yU_{x|y}\|_F/\sqrt{k}$ for each elementary face, where the second link starts at the end of the first. For the fine four-state grid the largest value is $5.23\times10^{-4}$ or less. This tests local path dependence within a subspace. It is distinct from the sign of one adiabatic eigenstate around a seam.
- **Frame covariance.** On the 0.03 Å grid rotate or reflect every local basis independently, including the walls, and transform the initial state, links and observable consistently. After undoing the rotations the final state differs by $1.52\times10^{-12}$ in norm and the largest population difference is below $5.54\times10^{-13}$. Mirroring the axial launch reverses the bond difference and agrees after reflection to $3.35\times10^{-13}$ in state norm.
- **Propagation.** Halving the fine time step changes the native rank 3 trace by at most $5.10\times10^{-11}$ and the refined endpoint by less than $3.69\times10^{-12}$. Changing the grid from 0.03 to 0.02 Å shifts the refined endpoint by 0.402 ppm. Across [19 trajectories](results/summary.json), the largest norm error is below $4.14\times10^{-12}$, the largest energy drift below $1.17\times10^{-10}$ eV and the largest probability within 0.06 Å of a wall below $7.89\times10^{-7}$.
- **Interpretation.** The tests establish numerical consistency for a short, fixed-orientation FCI/STO-3G model in one symmetry sector. Population outside the four retained states is unavailable. The metric approximates the kinetic cost of omitted components. It does not evolve them. The next electronic convergence test should add roots **above** the crossing pair, recheck link rank and compare the same observable at matched preparation.

## Reproduce

From an environment with GeneralDIA installed with the dynamics extra, change to this example directory. Archived inputs suffice for the dynamics. The first two commands check the saved results, and the third replays the main calculation against every saved sample.

~~~sh
python validate.py
python projection/audit.py --history results
python replay.py --case main
python geometry.py
~~~

The following commands regenerate the 19 trajectories, including endpoint amplitudes, then check the states, remeasure the endpoints and rebuild the comparison figure. Plotting uses Matplotlib. The [movie instructions](movie/README.md) need only the main trajectory.

~~~sh
python run.py --case all
python validate.py --folder outputs --states --save
python projection/refine.py --folder outputs --links data
python projection/audit.py --folder projection/outputs --history outputs --save
python plot.py --folder outputs --report projection/outputs/audit.json
~~~

The optional dev24 baseline uses the earlier pair script. Run both commands below before adding the older endpoints to the quadrature audit.

~~~sh
python ../36_beh2_asymmetry/pair.py --case main
python ../36_beh2_asymmetry/pair.py --case matched
python projection/refine.py --dev24
python projection/audit.py --folder projection/outputs --history outputs --save
~~~

To rebuild the electronic inputs install the PySCF extra. Each grid caches rows under its output directory. Use a fresh output directory after changing the electronic solver. Replay with the same relative sign convention or compare gauge-invariant observables.

~~~sh
python build_links.py --m 2 --workers 2
python build_links.py --m 3 --workers 2
python replay.py --case coarse --data outputs/recomputed
python replay.py --case main --data outputs/recomputed
python spot/check_links.py
~~~
