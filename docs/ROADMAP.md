# GeneralDIA development roadmap

This roadmap sequences scientific contracts before architectural expansion. A version
is complete only when its implementation, negative controls, documentation, and
reproducible examples pass together. Later-version code must not be used to weaken or
bypass an earlier validation gate.

## v3.2: path-aware supervision

Goal: make connected geometries first-class training data without leaking related
structures across evaluation partitions or assigning unsupported state identities.

Planned scope:

- path-aware datasets and deterministic whole-path train, validation, and test splits;
- overlap-guided permutation, phase, and degenerate-subspace tracking;
- covariant transformation of every state-indexed target;
- tracked supervision with losses invariant to admitted permutation, phase, and
  subspace-gauge choices;
- leakage tests at both path-identifier and higher-level molecular-family boundaries;
- visual evidence for assignments, confidence thresholds, and ambiguity decisions.

The v3.2.0.dev2 milestone adds the remaining core supervision layer: independently
tracked predictions, block-invariant losses, a complete-path trainer, explicit
molecular-family splits, and duplicate-geometry checks. Adversarial real/complex
tests cover permutation, phase, degenerate rotations, finite-difference gradients,
and incorrect state continuation. See [the loss contract](PATH_INVARIANT_LOSS.md).

The v3.2 change was reviewed and merged in PR #6; its core and optional-backend
workflows passed. The v3.3 work rechecked the merged baseline locally and adds a
limited molecular-reference closeout using physical LiH energies, dipoles and
adjacent overlaps. That is integration evidence, not nonadiabatic certification.
Block split/merge transitions remain fail-closed.

## v3.3: minimal shared latent operators

Goal: learn the smallest inspectable model that emits a Hamiltonian and dipole
operators in one shared latent basis.

Planned scope:

- a common molecular representation with separate Hermitian Hamiltonian and dipole
  heads;
- real-symmetric and complex-Hermitian modes with identical public contracts;
- one declared rotation from the shared latent basis to reported adiabatic operators;
- energy, gradient, derivative-matrix, and dipole supervision under the v3.2 tracking
  and loss conventions;
- ablations against the existing Hamiltonian-only reference model.

The release gate requires exact Hermiticity, gauge-covariant operator transformations,
deterministic checkpoints, and held-out-path results. This milestone does not require a
large attention architecture.

The v3.3.0.dev1 implementation supplies these interfaces and local checks, including
spatially covariant neutral dipoles and cross-operator moment supervision. The
fixed-budget molecular comparison uses held-out geometries within LiH, not unseen
families. Derivative/dipole coupling is currently validated on synthetic references.
See [the operator contract](SHARED_OPERATORS.md) and
[the validation record](V33_VALIDATION.md). This remains a development milestone;
v3.4 certification and broader molecular validation are separate gates.

## v3.4: scientific-boundary certification

Goal: certify the finite-state model exactly where nonadiabatic claims are most likely
to fail. Here **CI means conical intersection**, not continuous integration.

Planned scope:

- conical-intersection tests for local gap topology and state/subspace behavior;
- nonadiabatic-coupling numerator checks before any energy-gap division;
- closed-loop Berry-phase or holonomy tests with gauge-equivalent positive controls
  and topology-breaking negative controls;
- finite-state-boundary tests that expose omitted-state sensitivity rather than
  silently treating a truncated manifold as complete;
- machine-readable certification records linking every supported claim to its test,
  tolerance, dataset provenance, and software revision.

The v3.4 development branch now includes an initial analytic Berry/Wilson-loop
slice and a fixed-basis derivative-numerator certification slice with independent
five-point finite differences, optional operator oracles, and near-gap masks.
See [topology](V34_TOPOLOGY.md), [numerator checks](V34_NUMERATORS.md),
and [omitted-state sensitivity](V34_TRUNCATION.md). The third slice uses an
explicit larger-state reference and rejects energy-only false positives with
subspace leakage, principal-angle population and manifold-isolation tests.
A fourth development slice adds physical closed-loop FCI overlap links through
the direct last-to-first cross-AO determinant contraction, a rank-one Berry
phase grid-refinement certificate, and a separate PySCF CI gate. The analytic
CI and isospectral-trivial controls accompany an H2 molecular loop with
expected trivial phase; H2 is **not** a molecular conical-intersection test.
See [physical molecular loops](V34_MOLECULAR_LOOPS.md).
These are partial development gates, not a completed v3.4 release.

The dev3 checkpoint added the physical H3+ conical-intersection reference.
Dev4 hardens numerical boundaries and separates core/PySCF coverage gates.
Dev5 compares independent STO-3G and 6-31G certificates on identical geometry
paths and provides a dependency-free evidence checker. Dev6 adds backend
failure-path coverage. Dev7 starts issue #12 with a restricted A1+E spectral
fit, held-out physical-path validation in two bases and an energy-matched,
wrong-topology control. Its intersection structure is imposed by symmetry;
it does not infer a unique diabatic gauge from energies. See
[the dev7 scope](DEV7_COMPATIBILITY_AND_LEARNING.md).

Dev8 supplies a [two-solver optical reference](DEV8_TRANSITION_STRENGTHS.md).
Dev9 adds [supervision from transition strengths](DEV9_LEARNED_OPTICS.md)
and tests the relative alignment of the Hamiltonian and transition block.
Dev10 fits [A1–E Hamiltonian mixing](DEV10_H3PLUS_MIXING.md) under a
fixed transport convention and tests it against physical cross-geometry
links. The three-state model omits some ground-state weight on each step.
Dev11 [compares three and six singlets](DEV11_H3PLUS_MANIFOLD.md).
Six lower the worst path error at each tested reference geometry, yet
most of the missing projection weight remains outside those six states.
Dev12 [learns geometry-dependent transport](DEV12_H3PLUS_TRANSPORT.md)
and tests four additional paths. With the original operators held fixed,
both state counts become less sensitive to the reference. The smaller
model has the lower worst error in 6-31G. Dev13 [uses landmark overlaps](DEV13_H3PLUS_SPARSE.md)
to meet optical, projection and loop-spectrum targets with at most 10%
of the distinct training pairs. Dev14 [tests two frozen budgets](DEV14_H3PLUS_FROZEN.md)
on six new paths at 28, 56 and 112 edges. Eleven landmarks meet the
primary criteria on each family. Nine miss two projection-loss targets.
Dev15 [selects landmarks adaptively](DEV15_H3PLUS_ADAPTIVE.md) and
matches full bond-vector increments across path families. A maximum
training projection residual chooses ten landmarks in STO-3G and eleven
in 6-31G. The previous prefixes also pass both meshes. Dev16
[shares transport code across three two-electron molecules](DEV16_LOCAL_TRANSPORT.md).
The directional derivative predicts local loss, while successive fits
disagree by amounts that poorly track physical errors. Keep the current
stopping rule. Dev17 [extends transport to four-electron LiH](DEV17_LIH_TRANSPORT.md)
with determinant overlaps and a rotation-invariant measurement of a
degenerate pair. The original fit missed the dev16 target. A higher
polynomial degree helped on a separate diagnostic.

Dev18 [selects the frame degree and number of landmarks on LiH](DEV18_LIH_ADAPTIVE.md)
using training overlaps. Both bases passed the interior benchmark using
less than half the dense overlap pairs. Both missed the target in a
separate boundary check.

Dev19 [scores the two LiH edges separately](DEV19_LIH_BOUNDARIES.md).
Both regional model families passed the three aggregate checks.
A separate pointwise test favored a seven-landmark global fit for
STO-3G and a fourteen-landmark cubic spline for 6-31G. Keep these
as local LiH controls.

Dev20 [checks BeH₂ on four paths](DEV20_BEH2.md) in STO-3G. A
five-singlet window and independent path fits meet the sampled
criteria. Next, test a shared model on held-out combinations of
stretch and bend. Check the anchor projection at the domain edges
and separate directional interpolation from transfer across paths.
A larger basis needs a different electronic solver.

Passing these tests establishes only the documented finite-state and geometry-domain
claims. It does not by itself establish trajectory or chemical accuracy.

## v3.5: learned Hamiltonians on quantum backends

Goal: connect a learned finite-state Hamiltonian to the existing convention-locked
Pauli and grouped-measurement layers.

Planned scope:

- a runnable learned-Hamiltonian-to-Pauli example with exact matrix reconstruction;
- analytic, exact-state, and finite-shot energy comparisons using one stored model
  checkpoint and one declared basis/qubit ordering;
- grouped-shot benchmarks reporting term count, measurement-setting count, shot
  budget, statistical error, and reconstruction residual;
- real and complex finite-state cases with explicit Pauli-$Y$ and endianness checks;
- reproducible backend metadata and fail-closed dimension validation.

This release benchmarks finite-state encoding and measurement. It does not claim
quantum advantage or replace the v3.4 scientific certification.

## Later work

After v3.5, evidence may justify either a fuller attention-based molecular architecture
or integration with nonadiabatic trajectories. Those are separate decisions: neither
is implied by completion of the finite-state learning and quantum-measurement pathway.

Trajectory integration would require additional conservation, timestep-convergence,
surface-transition, decoherence, and long-time stability evidence. A larger
architecture would require controlled scaling and accuracy comparisons against the
minimal v3.3 model.

Dev21 [propagates a BeH₂ nuclear wave packet](DEV21_BEH2_DYNAMICS.md)
on a two-dimensional ground singlet surface. The single-surface result
provides a reference for coupled-state propagation. Before adding
electronic transitions, test a shared electronic frame on mixed
geometries where the evolving packet carries appreciable probability.

Dev22 [tests projection coverage and follows three BeH₂ singlets](DEV22_BEH2_MULTISTATE.md).
The electronic frame requires local transport. An excited launch crosses
a degeneracy inside a fixed symmetry sector. Next test convergence in
the number of higher electronic states retained and relax the equal-bond
constraint, which removes one of the two reflection symmetries.
