# Dev20 BeH₂ feasibility protocol

Freeze this design after the initial linear state-count and spin checks
and before the path scans and model comparison. Test a bounded planar
chart first. Do not assume that the LiH state count, representation or
accuracy transfers.

## Coordinates and cost

Keep Be at the origin. The ordered Be–H distances in Å are 1.33 + s + a
and 1.33 + s − a. Each H turns by half the signed departure b from
linearity toward +x in the xz plane. The reference length is a design
choice. For dimensionless u from −1 to 1 multiply these directions by u.

| Path | s (Å) | a (Å) | b (degrees) |
| --- | ---: | ---: | ---: |
| Symmetric | 0.12 | 0 | 0 |
| Asymmetric | 0 | 0.10 | 0 |
| Bend | 0 | 0 | 24 |
| Mixed | 0.10 | 0.08 | 18 |

The four fits are independent one-dimensional cuts. Measure spatial
orbital counts and the fixed spin-projection and singlet dimensions
for STO-3G and 6-31G. Check restricted Hartree–Fock at the common center
and each endpoint in both bases. Run six-electron all-orbital FCI in
STO-3G. Estimate dense memory for 6-31G without allocating its many-body
Hamiltonian.

## State window and measurement

Use 21 uniformly spaced training geometries per cut and the shared
center as anchor. Solve seven singlets, monitor the first six gaps
and minimum singular value of each candidate anchor projection.
Check absolute spin-squared and energy residuals at 1e-7 and compare
the seven lowest singlet energies with a separate fixed M_s = 0
calculation at the nine center and endpoint geometries within 1e-8
hartree. Require reflection symmetry of energies within 1e-8 hartree
on the asymmetric stretch and bend.

Prefer five retained states, allowing the first two linear excited
pairs. Use three as fallback. For every path require the ground gap
and gap above the retained space both strictly greater than 0.001
hartree and smallest anchor singular value at least 0.85. Keep one
common window. If neither qualifies stop the fit and report the
state-screening result. Check the same window again on all fresh
geometries without changing it.

## Fit and validation

Use all 210 training pairs per path to isolate representation error
from landmark truncation. Use the same anchored Hamiltonian with
degree seven for all fits on a path. Compare global Chebyshev degrees
7 and 11 against cubic splines on 5 and 9 intervals respectively,
giving 8 or 12 coefficients per scalar. Reuse the dev19 two-band
training loss estimate for step h = 0.025 in u at 81 evenly spaced
centers from −0.975 to +0.975. Use the maximum pointwise relative
error over centers, the ground state and equally weighted remaining
retained states, and derivative and finite symmetric predictions.
Pick the smallest score, breaking ties by fewer features then global.
Do not substitute a better-performing fit after testing.

Freeze all four decisions before computing any fresh spectra or overlap
labels. Use 12 validation sources at ±0.073, ±0.239, ±0.467, ±0.711,
±0.913 and ±0.974, with targets at both signs of h. Require disjoint
geometries at nine decimals. Compare every directed validation overlap
against PySCF's orbital transformation within 1e-9 per entry. Report
the worst relative L1 error over three groups of 2, 8 and 2 sources
and four method/block combinations. Report the worst individual
relative error separately. Compare each metric with the strict 0.05%
LiH target. A failed target is evidence about the method. Numerical
integrity, state isolation and transport accuracy are separate decisions.
Use no trajectory or full-dimensional claims.
