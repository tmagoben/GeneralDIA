# BeH₂ electronic-window study

How much does adding three more electronic states change transfer to the second excited state in the first 5 fs? In the dev22 planar model, doubling the retained subspace from three to six states changes the sampled upper population by at most **0.00791 percentage points** on the 0.02 Å mesh. States 4–6 together carry at most **20 parts per million** of the packet. The result pertains to the boosted packet, the even–even singlet sector and the STO-3G basis.

## Why skip four and five states?

At each node, let Φ contain the lowest K electronic eigenstates in the sector. For neighboring nodes i and j, the singular values of S = Φᵢ†Φⱼ are the cosines of the principal angles between the two subspaces. The smallest value detects loss of a direction. The propagator uses the orthogonal polar factor for transport and keeps a correction for components outside the retained space. A singular link leaves that transport ambiguous.

On the linear cut v = 0 the additional x-reflection label separates two branches of opposite parity. Root-finding on their signed energy difference locates the 4/5 exchange at u = 2.032522 Å and the 5/6 exchange at 1.601669 Å. Both exchanges fall between coarse nodes, so a positive energy gap sampled at every node can miss a singular link.

| K | Smallest link singular value | Smallest value in occupied region | Peak probability incident on singular links |
|---|---:|---:|---:|
| 3 | 0.95531 | 0.98292 | 0 |
| 4 | 3.71 × 10⁻¹² | 3.71 × 10⁻¹² | 0.317% |
| 5 | 6.61 × 10⁻¹² | 6.61 × 10⁻¹² | 5.226% |
| 6 | 0.85827 | 0.85827 | 0 |

The table uses the coarse mesh. The occupied region combines the most probable cells that account for 99.99% of the three-state packet at each of 201 times. For each flagged link, both endpoints are eligible. A cell counts once per time. The last column takes the largest instantaneous mass of those cells over the entire run. These probabilities measure the packet’s exposure to singular links. The populations of individual electronic states are reported separately.

All contiguous energy windows K = 3 through 12 use physical determinant overlaps between molecular geometries. We kept the existing CoupledPlane requirement σₘᵢₙ ≥ 10⁻⁶ on every link. Only K = 3 and 6 passed on the coarse mesh. The extra 0.85 diagnostic in the JSON is descriptive. Neither criterion changes any matrix element. We did not propagate singular windows.

For K = 6 the next pair has the same x-reflection parity near a local avoided crossing on the linear cut. Minimizing the 6/7 gap on u ∈ [1.76, 1.82] Å gives 0.110339 eV at 1.795786 Å. Over both sampled meshes, the smallest 6/7 gap is 0.096537 eV at u = 1.62 Å, |v| = 0.92 Å. With half the longitudinal spacing the minimum K = 6 singular value improves to 0.95127, and the same two windows pass the screen.

## Numerical controls

| Grid spacing (u, v) in Å | Peak p2, K = 3 | Peak p2, K = 6 | Largest absolute difference in p2, percentage points | Largest combined p3–p5, ppm |
|---|---:|---:|---:|---:|
| 0.02, 0.02 | 44.05442% | 44.06193% | 0.007913 | 19.982 |
| 0.01, 0.02 | 44.12599% | 44.13370% | 0.008204 | 19.988 |

The peak of each trace and the greatest difference between traces can occur at different times. Added-state population peaks at 4.15 fs in both K = 6 runs. Halving the longitudinal spacing changes the K = 6 upper population by as much as 0.18901 percentage points, about 23 times the larger electronic-window effect. On the coarser mesh, halving the integration step from 0.025 fs to 0.0125 fs changes p2 by at most 9.19 × 10⁻¹⁰ in probability. Across all runs the largest norm error is below 6.5 × 10⁻¹² and the largest energy drift is below 5.8 × 10⁻⁹ eV.

The symmetric longitudinal coordinate u ranges from 1.14 to 3.38 Å. The transverse coordinate v ranges from −1.28 to 1.28 Å. The grid includes Dirichlet walls. At each nonnegative v we solve 13 singlet FCI roots in the center-of-mass frame and use reflection for negative v. The thirteenth root gives the gap beyond K = 12. The packet starts on the first excited state at (1.60, 0.02) Å with widths (0.040, 0.055) Å, outward momentum 18 atomic units and the dev22 longitudinal taper from 1.76 to 1.82 Å. All runs use fourth-order splitting, a 0.025 fs sampling interval and the external-state metric term.

The CSV columns p0, p1 and p2 denote the lowest three adiabatic populations, using zero-based indexing. The higher column sums p3 through p5 when available. Edge is the probability in an interior strip of width 0.08 Å at any wall. Energies are relative to the dev22 reference. The independently computed K = 3 upper population reproduces the dev22 coarse trace to within 1.4 × 10⁻¹².

## Reproduce

Run from this directory. The first command uses just NumPy and checks the packaged traces, electronic screens and crossing records. It regenerates results/comparison.json. The complete rebuild needs GeneralDIA with its dynamics and pyscf extras. The reference used Python 3.12 and PySCF 2.15.1. Start with an empty scratch directory if changing the solver or mesh. Row files are reused between meshes.

```bash
python audit.py

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python make_grid.py --workers 2 --refined
python windows.py --windows 3 --screen
python windows.py --windows 6
python windows.py --windows 6 --half
python windows.py --refined --windows 3 --screen
python windows.py --refined --windows 6
python crossings.py
python audit.py
```

These calculations test sensitivity to one extension of the electronic subspace. They leave the basis, planar geometry, symmetry restriction, transverse spacing and time interval fixed. A well-conditioned mesh alone cannot exclude unsampled degeneracies.
