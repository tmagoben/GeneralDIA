# Signed BeH₂ overlap checks

The maximum discrepancy over 78 held-out links was $3.46\times10^{-14}$ or less for signed overlaps and $2.85\times10^{-14}$ hartree or less for the electronic Hamiltonian. Both grids used $D=I$. Every deliberate error produced a peak discrepancy above 0.005 on each plane and grid.

[checks.csv](checks.csv) gives maximum absolute entry errors for 39 test edges on each grid. Each comparison uses the full real 4 × 4 overlap between electronic frames before taking its polar factor. The potential column checks the bare electronic Hamiltonian at both ends in hartree. The spectator column restricts the overlap error to rows or columns 0 and 1.

## Direct calculation

At each endpoint, solve the dev24 six-electron FCI problem directly at the signed Cartesian geometry. Request six roots and keep the first four. No coordinate reflection enters this calculation. Use PySCF's `fci.addons.overlap` for each matrix element, with the cross-geometry AO overlap transformed to the two orthonormal orbital bases. This independently checks the production determinant mapping and signed reconstruction. It shares the dev24 integrals, basis and singlet solver, so it tests implementation consistency within the model.

Use the reference at $(1.80,0,0)$ Å to fix each spectator sign and align the crossing pair by orthogonal Procrustes. The reference eigensolver can itself choose different signs. On three positive calibration edges starting at $(1.68,0.12,0.12)$ Å, identify a single diagonal sign matrix $D$ satisfying $S_{\mathrm{archive}}=D S_{\mathrm{direct}}D$ to within $10^{-9}$. Fix its first entry to $+1$ since a simultaneous sign flip cancels. Require a unique choice among the eight possibilities. Apply the same $D$ to every held-out edge and potential on that grid, retaining all entry signs.

| Test per grid | Forward edges | Geometries in Å |
|---|---:|---|
| Launch region | 12 | Three coordinate directions at $(1.68,0.06,0.06)$ and all reflections |
| Off axis | 12 | Same procedure at $(1.92,0.24,0.18)$ |
| Seam | 3 | $u$ edges bracketing the crossings at $v=0$, $a=0,\pm0.12$ |
| Bend plane | 6 | Both neighbors of $v=0$ at $u=1.80$, $a=0,\pm0.12$ |
| Axial plane | 6 | Both neighbors of $a=0$ at $u=1.80$, $v=0,\pm0.12$ |

The check requires every signed entry error below $10^{-9}$ and verifies the change of sign of the pair diagonal difference across each seam edge. On edges approaching each plane from negative coordinates, it also tries reversing endpoints or changing the second spectator's reflection parity. Both deliberate errors must be detectable above $10^{-6}$ on each plane.

## Reproduce

Install GeneralDIA with the dynamics and PySCF extras. From the dev25 example directory containing `run.py`, run

```sh
python spot/check_links.py --base ../36_beh2_asymmetry --source .
```

The script uses one thread. It reads both archived grids from `data` and writes `spot/outputs/checks.csv`. Small differences from the archived numbers are expected across eigensolver builds.
