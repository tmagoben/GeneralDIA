# Changelog

## Unreleased

- v3.4.0.dev25 adds CoupledVolume, a three-axis sine-DVR propagator
  with local orthogonal electronic transport and an optional external-state
  metric correction. Example 37 compares two to four BeH₂ singlets,
  tests basis changes, mirror symmetry and energy matching, and includes
  a reproducible movie and interactive viewer of the three nuclear modes.

- v3.4.0.dev24 adds a three-coordinate sine-DVR propagator with axial purity.
  Example 36 includes an asymmetric BeH₂ surface, a short two-channel study,
  adiabatic projection checks, crossing loops, energy-matched coherent
  controls and a refined geometric phase calculation.

- v3.4.0.dev23 adds probability current and discrete flux across a cut
  for multistate sine-DVR packets. Example 35 compares geometric phase
  and mirror-packet interference, matched-energy launches and changes
  in electronic subspace size on the BeH₂ plane.

- v3.4.0.dev22 adds nearest-neighbor electronic overlap transport in a
  multistate sine-DVR model. Example 34 checks physical frame coverage,
  resolves the even-even singlet intersection of planar BeH₂, and
  benchmarks a five-femtosecond passage with nine controls and variations.

- v3.4.0.dev21 adds a two-coordinate sine-basis nuclear propagator.
  Example 33 supplies an extended BeH₂ FCI surface, independent energy
  checks and a separable control. It tests convergence of the 80 fs
  quantum evolution and tracks the return probability.

- v3.4.0.dev20 adds six-electron singlet frames and determinant
  overlaps for up to seven spatial orbitals, planar BeH₂ coordinates
  and their Jacobian. Example 32 checks the state window, selection
  and transport predictions on four independent paths. The offline
  audit recomputes the validation metrics with NumPy.

- v3.4.0.dev19 adds analytic B-spline derivatives, an endpoint-aware
  loss estimate from training overlaps and a four-way LiH comparison.
  Example 30 exports the selected frames and tests all three regions.

- v3.4.0.dev18 adds nested minimum budgets, cached physical pair reads,
  two-distance loss estimates, Chebyshev derivatives and sequential
  degree selection. Example 29 tests the resulting LiH models against
  dense and intermediate budgets in two orbital bases.

- v3.4.0.dev17 adds all-electron two- and four-electron FCI frames,
  determinant overlap columns and the mean directional loss of a source
  subspace. Example 27 tests two state windows and two orbital bases on
  LiH with separate prediction, calibration and test data.

- v3.4.0.dev16 separates real frame transport and adaptive acquisition
  from the H3+ chart. Add analytic directional projection loss, two-electron
  singlet frames with ordered molecular identity checks, and example 26
  with held-out H3+, H2 and HeH+ probes in STO-3G and 6-31G. Retain the
  dev15 H3+ acquisition policy after testing a derivative-based error score.

- v3.4.0.dev15 adds adaptive H3+ landmark acquisition, cached rectangular
  overlap measurements, and a training projection error bound. Example 25
  compares the chosen designs, their preceding prefixes and fixed budgets
  against dense transport on matched loops at two step sizes.

- v3.4.0.dev14 tests the fixed nine- and eleven-landmark H3+ fits
  against dense transport on two new loop families. Example 24 reports
  separate family and pooled results, normalized projection-loss errors
  on three nested meshes and optional independent FCI checks.

- v3.4.0.dev13 adds geometry-selected block Nyström transport for H3+,
  rectangular PySCF overlap acquisition and a missing-axis rejection test.
  Compare sparse fits against frozen-operator dense transport and independent
  physical references in example 23.

- v3.4.0.dev12 learns geometry-dependent overlaps for the H3+ singlet
  models. Compare identity transport, the orthogonal part of each learned
  link and the full overlap on ten loops per basis. Measure sensitivity
  to the reference geometry and errors in ground-state projection loss.

- v3.4.0.dev11 compares matched three- and six-singlet H3+ models using
  physical overlaps with an equilateral reference. Check both directions
  of every dev10 edge against an independent singlet calculation. Measure
  the effect of the reference geometry and the remaining projection loss.

- v3.4.0.dev10 fits a six-parameter A1–E rotation from physical H3+
  cross-geometry overlaps and transition moments. Test directed links
  on six unseen paths per basis, include unmixed and reversed-sign
  controls, and replay the fitted models without PySCF.

- v3.4.0.dev9 adds a local H3+ ground-to-doublet transition model. Fit the
  line tensor and use oscillator sums to select between two isospectral
  Hamiltonians. Test both against held-out singlet calculations in STO-3G
  and 6-31G and replay all six fits against the archived dev8 reference.

- v3.4.0.dev7 adds a local permutation-covariant A1+E H3+ Hamiltonian,
  spectral fitting and held-out physical FCI topology checks in STO-3G and
  6-31G across three seeds. An exactly isospectral, wrong-topology control
  must be rejected. This is a restricted local model, not a completed
  learned-diabatic or dynamics certification.
- Test the declared scientific dependency floors together, add macOS core
  CI and opt-in CUDA hardware parity checks. Fix Qiskit 1.0 BasicSimulator
  execution by compiling its circuits to supported gates.
- Converge displaced SA-CASSCF energy references more tightly and require
  two finite-difference steps to agree, preserving the analytic-gradient
  acceptance tolerance when testing minimum-version solver behavior.

- v3.4.0.dev6 tests real PySCF failure paths, RHF/SA-CASSCF finite-difference
  gradients and quantum backend contracts. Reject fractional atom labels,
  complex coordinates and invalid solver controls before silent coercion.
- Add a combined `.[all]` CI job with no package-source exclusions, a 92%
  total coverage floor and individual 90% floors for the three optional
  wrappers. Preserve the existing core/PySCF gates and their source scope.
- Extend H3+ second-radius/bond and proton-permutation checks to 6-31G.
  Add an installed-wheel smoke check outside the source checkout.

- v3.4.0.dev5 adds independent STO-3G / 6-31G H3+ CI evidence on identical
  geometries, including individual x/y half/full-radius gaps, unchanged
  numerical thresholds, per-basis pass/fail and source fingerprints. The
  original single-basis JSON format remains unchanged. A standard-library
  checker independently validates both formats, rejects malformed or
  inconsistent evidence, and runs with site packages disabled in CI.
- Fix the dev4 final-head Ruff formatting failure without numerical changes.
  Validate refinement meshes before electronic evaluation and fail explicitly
  on unresolved branching gaps before computing ratios.

- v3.4.0.dev4 scientific reliability hardening: real/complex gauge dtype
  promotion, finite/Hermitian matrix guards, strict state-count and training
  control validation, deterministic NumPy/PyTorch seed compatibility,
  overflow-resistant two-state eigenvalues and normalized dataset split weights.
  Invalid physical references and undefined phases continue to fail closed;
  no synthetic numerical fallbacks or weakened molecular acceptance gates.
- Added adversarial unit and physical-backend regressions. The coverage policy
  distinguishes dependency-light core testing from the full PySCF-installed
  scientific suite and raises explicit minimums to 87% and 92%, respectively.


- v3.4.0.dev3 adds a physical charged H3+ singlet-FCI/STO-3G
  excited-state conical-intersection certification with explicit E-mode
  branching geometry, direct cross-AO cyclic overlaps, local energy-gap
  controls, independent pi Berry-phase convergence, physical nonenclosing
  negative control, reversal, gauge covariance, and CI-archived JSON evidence.
  This remains a finite-basis molecular topology check, not a validated
  nonadiabatic trajectory or SOC treatment.

- v3.4.0.dev2 begins the molecular CI benchmark pathway with explicitly
  charged, closed-shell singlet PySCF FCI references, consistent ionic dipole
  translation laws, and independent two-electron overlap controls for H3+.
  This is infrastructure, not a demonstrated molecular conical intersection.

- v3.4.0.dev1 introduces finite-state certification for Berry/Wilson topology,
  independent Hamiltonian derivative-coupling numerators, and omitted-state
  sensitivity with explicit near-gap and truncated-manifold rejection controls.
- Added physical last-to-first FCI cross-geometry molecular overlaps, rank-one
  Berry-loop refinement diagnostics, and mandatory PySCF H2 molecular-loop CI.
  The H2 loop is a topologically trivial molecular integration control, not
  a molecular conical-intersection result. Full polyatomic CI, omitted-state
  completeness, SOC and nonadiabatic trajectory certification remain open.

- v3.3.0.dev1 adds `SharedMolecularOperators` with real/complex Hermitian H and
  polar-vector dipoles, one common tracked reporting frame, dipole target transport,
  and dimensionless dipole/cross-operator path losses. Existing H-only APIs remain.
- Added tests for rotations/reflections/translations, complex electronic gauges,
  exactly degenerate gradients, independent finite differences, inconsistent
  operator phases, joint training, and exact checkpoint restoration.
- Added a neutral all-electron singlet FCI adapter with transition dipoles and
  cross-AO determinant overlaps, checked against finite electric fields and an
  explicit two-electron overlap oracle. It does not supply nuclear derivatives.
- Added a fixed-budget LiH held-out-geometry comparison against the v3.2 Hamiltonian
  model and an energy-only shared model. Results, physical scope, architecture
  restrictions, and the legacy derivative loss's spatial-rotation limitation are
  documented in [the validation record](docs/V33_VALIDATION.md).
- v3.2.0.dev2 adds independently tracked model predictions, block-invariant path
  losses, complete-path training/evaluation, family-preserving splits, and duplicate
  geometry checks. See [the path-loss contract](docs/PATH_INVARIANT_LOSS.md).
- Added real/complex permutation, phase, degenerate-block, central-finite-difference,
  leakage, deterministic training, and checkpoint regression controls.
- Fixed non-finite tracking tolerances, complex observable truncation and Jacobians,
  rank-order misuse, and broadcastable state-count mismatches before feature work;
  see [the prior-version audit](docs/AUDIT_2026_09_19.md).
- Established the staged v3.2-v3.5 roadmap: path-aware invariant supervision first,
  then a minimal shared Hamiltonian/dipole model, scientific certification, and only
  then a learned-Hamiltonian quantum benchmark.
- Added `MolecularPath` and `MolecularPathDataset` for ordered overlap-bearing data
  and deterministic train/validation/test splits that preserve complete paths.
- Added covariant path-target construction, including fail-closed handling when
  scalar gradients lack the matrix information required inside a degenerate block.
- Kept tracked state-character targets separate from the existing ascending-energy
  one-geometry loss; the separate path loss now supplies tracked supervision.
- Added a versioned state-tracking evidence schema and a self-contained interactive
  HTML report showing energy character, transition confidence, ambiguity reasons,
  and aligned-overlap heat maps.
- Added backend-independent reconstruction of grouped Pauli expectation values and
  Hamiltonian energies from shared finite-shot bitstring histograms.
- Added Qiskit and PennyLane grouped-shot execution helpers, including explicit
  cross-backend Pauli/bitstring-ordering regression tests.
- Added finite-shot grouped VQE paths while preserving the existing analytic VQE
  objective as the deterministic ideal-state reference.
- Added qubit-wise commuting Pauli measurement grouping using the paper's
  Largest-First conflict-graph coloring heuristic plus guarded exact minimum coloring
  for small term sets.
- Added tensor-product measurement-basis construction, local `H`/`Sdg` basis-change
  schedules, and explicit no-shot handling for the all-identity term.
- Added a regression oracle reproducing the two-group optimum for Eq. (7) of
  Verteletskyi, Yen, and Izmaylov (2020).
- Added overlap-based connected-path state tracking with complex phase correction,
  numerically degenerate-subspace Procrustes alignment, and fail-closed ambiguity
  diagnostics.
- Added covariant transformations for path-indexed state matrices and an independent
  two-state crossing example.
- Added adversarial two-, three-, and four-state regression tests for permutations,
  phases, degenerate rotations, assignment ties, and low-overlap failures.

## 3.0.1

- Locked the one-qubit Pauli coefficient normalization and Pauli-$Y$ sign against an
  independent closed-form oracle.
- Locked two-qubit labels to left-to-right Kronecker order with analytic `XI`, `IX`,
  `YZ`, and `ZZ` checks.
- Added backend-native PennyLane and Qiskit matrix reconstruction tests that do not
  depend on variational-optimizer convergence.
- Expanded the finite-state encoding example and documentation with explicit two- and
  four-state mappings, dimension requirements, and coefficient-pruning semantics.

## 3.0.0

- Added validated molecular datasets and electronic-structure result checks.
- Added observable-weighted losses, deterministic training, evaluation, and checkpoints.
- Vectorized unordered-pair feature construction.
- Added input, dtype, device, Hermiticity, and degeneracy validation.
- Added an end-to-end synthetic training experiment.
- Rebuilt the documentation around data shapes, units, claim boundaries, and reproducibility.
- Expanded tests, Python-version CI, package metadata, coverage, Ruff, and pre-commit checks.
- Renamed the quantum scope in documentation to finite-state ground-state VQE.

Version 3 changes error handling and validation. Code that relied on silent coercion or
undefined phase alignment may need updates.
