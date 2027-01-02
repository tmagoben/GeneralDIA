# Dev17 LiH protocol

Record the following choices before computing calibration or test
labels. The development scan used 1.25, 1.35, 1.45, 1.60, 1.75, 1.85,
1.95 and 2.10 Å. The central anchor was also checked at 1.40 and 1.80 Å.
Roots 3 and 4 were degenerate throughout. Truncating after 3 would
split this pair. At 1.35 and 1.85 Å the smallest singular value of
the four-state anchor overlap exceeded 0.86 in both bases.

## Scope

Use neutral LiH, Li first, all four electrons, five singlet roots
in STO-3G and 6-31G. In the primary experiment place the nuclei at
−R/2 and +R/2 along z. Keep K = 2 and 4. Require the gaps after roots
1, 2 and 4 to exceed 0.001 hartree at every solved point, the splitting
of roots 3 and 4 below 1e-7 hartree, absolute spin squared below 1e-7
and CI residual norms at most 1e-7 hartree. Check the first five
singlet energies against an independent spin-complete
diagonalization of the same M_s = 0 orbital problem at the endpoints
and center to 1e-9 hartree. Compare the first four by four overlap
entries for every primary probe link with PySCF's orbital transformation
routine to 1e-9. Shared orbitals, finite bases and integrals limit the
independence of these checks.

## Fit, calibrate, test

Use 41 lengths R = 1.35 + 0.0125 i Å for i = 0,…,40. Train only here.
Use the dev16 degree-five diatomic features with center 1.60 and
scale 0.25 Å, anchor 20, joint adaptive acquisition, cap 16 and
residual tolerance 2.5e-5. Compare the final and preceding prefixes
with a common fitted Hamiltonian in each basis and cutoff.
For j = 0,…,11 choose paired fractional indices 2.36 + 3j and
3.36 + 3j. The lower is assigned to calibration for even j, the
upper for odd j. The other is reserved for final testing. Use the
source and both signs of 0.012, 0.006 and 0.003 Å at each index.
Reject any duplicate R rounded to nine decimals. All predictions
must be fixed before computing calibration references. Fit error
scales without test labels. Report results for every case.

## Outcomes

Follow dev16 for the ground state in K = 2 and 4. In K = 4 also
average the two losses starting in the complete root 3–4 eigenspace,
with the whole four-state space as target. Define the local derivative
for that block as the mean quadratic loss coefficient over its two
orthonormal vectors. Report the test relative L1 errors for the
derivative vs. symmetric physical loss, derivative vs. finite model
and finite model vs. physical loss. Check improving derivative
agreement with the model at both halvings. Test the descriptive
dev16 benchmark of relative derivative error below 0.05% in every
case. Check the effect of adding the degenerate pair on physical
ground-state loss. As a separate coordinate control on the final
test, translate each physical frame so Li is fixed at zero and
recompute overlaps with unchanged MO and CI coefficients. Report
the ratio of mean physical losses. Do not score midpoint fits on
the translated reference.

At h = 0.006 Å calibrate the dev16 warning D = h² |g_m − g_(m−1)|
against the absolute symmetric model error E. Within each basis and
channel use the single scale sum(E)/sum(D) on calibration sources.
Compare on the final sources against raw D, zero and the constant
median calibration E. Require positive Spearman rank correlation and
lower absolute error than both zero and the median baseline in every
case to adopt this warning. This is a fixed local test of magnitude
and ranking. No population coverage or extrapolation is inferred.
