# GeneralDIA

GeneralDIA is a research package for constructing geometry-dependent, finite-state
Hermitian matrices whose eigenvalues and derivatives reproduce selected adiabatic
molecular observables. The model interprets each matrix as a latent diabatic
Hamiltonian.

The package keeps the scientific assumptions visible. You can inspect the molecular
representation, matrix construction, eigendecomposition, Cartesian derivatives, data
adapters, and finite-state qubit encoding without a hidden training framework.

## Scientific question

For atomic numbers $Z$ and nuclear coordinates $R$, GeneralDIA learns

$$
H_\theta(Z,R) \in \mathbb{C}^{N_s\times N_s}.
$$

Diagonalization produces adiabatic energies and states:

$$
H_\theta U = U E, \qquad U^\dagger U=I.
$$

Automatic differentiation then produces energy gradients and the matrix elements

$$
N_{ij}^{A\alpha} =
\left\langle \phi_i \middle|
\frac{\partial H_\theta}{\partial R_{A\alpha}}
\middle| \phi_j \right\rangle.
$$

The training loss can constrain energies, energy gradients, $N_{ij}$, and dipole
operators reported in the same electronic frame. Each target adds information about
the latent matrix.

## Claim boundary

Energy labels constrain the eigenvalues of $H_\theta$. They do not identify a unique
diabatic Hamiltonian. A geometry-dependent unitary transformation can change the
matrix while preserving its spectrum. Physical interpretation requires more
observables, a documented gauge convention, and validation along connected geometry
paths.

GeneralDIA currently provides a compact pair-distance model for method development.
It does not claim the accuracy or scaling of a modern E(3)-equivariant architecture.

The dev7 checkpoint also fits a restricted symmetry-aware H3+ Hamiltonian and
checks its topology on held-out physical FCI paths in two orbital bases.
See [the model, compatibility matrix and remaining limits](docs/DEV7_COMPATIBILITY_AND_LEARNING.md).

Two separate dev8 entry points:

- [Verify an existing H3+ conical-intersection report](services/evidence/README.md)
  over HTTP or inspect its verdict with read-only MCP tools. Neither runs a simulation.
- [Calculate and independently check a new H3+ optical observable](docs/DEV8_TRANSITION_STRENGTHS.md)
  at four static geometries in each of two orbital bases. This is a reference benchmark, not a learned dipole.

Dev9 [fits H3+ transition strengths](docs/DEV9_LEARNED_OPTICS.md) and tests
98 unseen geometries in each basis. A control keeps the energies and Cartesian
line tensor fixed while swapping which excited state carries each transition.

Dev10 [fits A1–E mixing across H3+ geometries](docs/DEV10_H3PLUS_MIXING.md).
A dipole-weighted overlap distinguishes two opposite mixing signs and the
unmixed model even when the energies, optical strengths and Berry phases
agree. The result depends on the specified transport between geometries.

Dev11 [compares three and six H3+ singlets](docs/DEV11_H3PLUS_MANIFOLD.md)
on those same paths. With a common 0.875 Å reference, six states reduce
the worst relative error from 1.01% to 0.84% in STO-3G and from 2.79% to
1.70% in 6-31G. Half the STO-3G path directions get slightly worse.
Changing the reference also changes the size of the error.

Dev12 [learns how the electronic frame moves with geometry](docs/DEV12_H3PLUS_TRANSPORT.md).
On four new loops, the six-state model's worst relative error across
three references falls from 1.924% to 0.039% in STO-3G and from 3.192%
to 0.163% in 6-31G. The three-state fit reaches 0.018% in 6-31G.
Training now requires overlaps between pairs of training geometries.

Dev13 [fits H3+ transport from landmark overlaps](docs/DEV13_H3PLUS_SPARSE.md).
Eleven training geometries as landmarks require 2,343 of 23,871 distinct
overlap pairs per basis. On six new loops this preserves the optical,
projection-loss and loop-spectrum targets. Six landmarks miss the
projection-loss target in three of four settings.

Dev14 [tests the same nine and eleven landmarks on new H3+ loops](docs/DEV14_H3PLUS_FROZEN.md).
Pooling the paths hides two projection-loss failures for nine landmarks
in 6-31G. Eleven meet the criteria on both loop families in both bases,
using 9.82% of the dense training pairs.

Dev15 [chooses landmarks from observed training overlaps](docs/DEV15_H3PLUS_ADAPTIVE.md).
With a common tolerance it takes ten landmarks in STO-3G and eleven in
6-31G. Both fits meet the targets on new pairs of enclosing and displaced
loops with matched bond increments. Smaller prefixes also pass, leaving
room to refine the stopping rule.

Dev16 [tests local projection loss across H₃⁺, H₂ and HeH⁺](docs/DEV16_LOCAL_TRANSPORT.md).
The same overlap acquisition and frame fitting code now accepts different
feature maps and retained state counts. Fit each system separately. In two
bases the analytic derivative predicted symmetric projection loss with less
than 0.05% relative L1 error on these local probes. Disagreement between
successive fits gave unreliable estimates of the remaining error.

Dev17 [extends overlap transport to four-electron LiH](docs/DEV17_LIH_TRANSPORT.md).
It fits the first two and four singlets, keeps the degenerate third and
fourth states together, and evaluates their mean projection loss. Example
27 checks the effect of changing the nuclear coordinate convention and
separates error calibration from testing.

Dev18 [selects polynomial degree and overlap budget on LiH](docs/DEV18_LIH_ADAPTIVE.md).
It chooses separately for each orbital basis using short links within
the training grid. The cost includes all unique scoring and fitting pairs.
Example 29 compares the frozen choices with a full budget sweep and
dense controls on 24 unseen source lengths.

Dev19 [tests both ends of the LiH stretch](docs/DEV19_LIH_BOUNDARIES.md).
Example 30 compares a pooled training score with separate short-bond,
interior and long-bond scores. It fits global polynomials and local
B-splines, then checks the frozen choices at 40 fresh bond lengths.

Dev20 [tests six-electron BeH₂ transport](docs/DEV20_BEH2.md) on
symmetric and asymmetric stretches, a signed bend and a mixed path.
It resolves the singlet subspace explicitly and chooses a frame fit
on each path before testing 48 fresh source geometries. All four
selected models meet the 0.05% projection-loss target on those probes.

Dev21 [propagates a BeH₂ nuclear wave packet](docs/DEV21_BEH2_DYNAMICS.md)
for 80 fs on the lowest singlet surface. Example 33 combines a symmetric
stretch with one planar bend. The mean geometry nearly returns at 42.88 fs.
The strongest subsequent wave packet recurrence occurs at 44.64 fs, with
88.04% squared overlap with the initial state.

Dev22 [tests a shared 2D BeH₂ frame and propagates three channels](docs/DEV22_BEH2_MULTISTATE.md).
Fifteen local references meet the projection criterion at all 546 probes.
Example 34 launches an excited packet toward a conical intersection on
the constrained plane and tracks the adiabatic populations and nuclear
branches. A self-contained interactive animation can be generated from
the included electronic grids.

Dev23 [measures nuclear current and compares two phase experiments](examples/35_beh2_phase/README.md).
The packet crosses the dividing line fastest at 1.775 fs. The upper excited
population peaks at 3.650 fs. Example 35 tests the initial bending offset,
relative launch phase, geometric sign around the intersection and stability
when the electronic space grows from three singlets to six.

Dev24 [opens the asymmetric stretch in BeH₂](examples/36_beh2_asymmetry/README.md).
Example 36 follows both bond lengths for 40 fs, maps the excited crossing seam,
and tests a local two-state 3D passage. The planar controls refine the geometric
phase and compare coherent packets at the same mean energy.

Dev25 [transports four electronic states through the BeH₂ volume](examples/37_beh2_covariant/README.md).
Example 37 uses physical overlaps along all three nuclear axes and tests the
external-state metric correction. The two lower singlets briefly carry 0.0543%
of the packet. At a fixed launch momentum, rank 3 ends at 54.61% compared
with 54.60% for the dev24 pair on the same measurement grid.

## Processing chain

```mermaid
flowchart TD
    A["Geometry paths and adjacent overlaps"] --> B["Validate MolecularPath data"]
    B --> C["Split paths or molecular families"]
    C --> D["Energy-ranked training samples"]
    C --> E["Overlap-based state tracking"]
    E --> F["Tracked targets and evidence"]
    F --> G["Interactive diagnostics report"]
    F --> M["Block-invariant path loss"]
    D --> H["Invariant molecular representation"]
    H --> I["Hermitian latent Hamiltonian"]
    I --> J["Classical eigensolver and derivatives"]
    J --> N["Track model predictions"]
    N --> M
    I --> K["Finite-state Pauli expansion"]
    K --> L["Grouped PennyLane or Qiskit execution"]
```

## Installation

Create and activate a virtual environment, then install the editable package:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Linux or macOS:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Verify the installation:

```bash
pytest
```

Optional integrations:

```bash
python -m pip install -e ".[pyscf]"
python -m pip install -e ".[quantum]"
```

## Five-minute example

```python
import torch

from generaldia import SimpleMolecularHamiltonian, derivative_matrix_elements

torch.set_default_dtype(torch.float64)
torch.manual_seed(7)

# Water geometry. Coordinates use angstrom in this example.
atomic_numbers = torch.tensor([8, 1, 1])
positions = torch.tensor(
    [
        [0.00, 0.00, 0.00],
        [0.96, 0.00, 0.00],
        [-0.24, 0.93, 0.00],
    ]
)

model = SimpleMolecularHamiltonian(n_states=2, hidden=32, n_rbf=12)
energies, eigenvectors, numerators = derivative_matrix_elements(model, atomic_numbers, positions)

print(energies.shape)  # (2,)
print(eigenvectors.shape)  # (2, 2), eigenvectors occupy columns
print(numerators.shape)  # (3, 3, 2, 2): atom, Cartesian axis, state, state
```

The untrained model returns numerical values with the claimed symmetry and tensor
shapes. Train it before interpreting those values as molecular predictions.

## End-to-end experiment

Run the synthetic experiment:

```bash
python examples/05_end_to_end_training.py
```

The script performs these operations:

1. Defines a known two-state Hamiltonian along a diatomic bond coordinate.
2. Calculates reference energies and Cartesian gradients from that Hamiltonian.
3. Stores each geometry and its targets in a validated `MolecularSample`.
4. Splits the geometry path into training, validation, and test partitions.
5. Trains `SimpleMolecularHamiltonian` against energies and gradients.
6. Reports held-out mean absolute errors.
7. Saves weights, loss settings, training history, and experiment metadata.
8. Reloads the checkpoint and checks that its predictions match.

The experiment establishes that the software connects data, training, evaluation,
and persistence. It does not establish chemical accuracy because the targets come
from a synthetic Hamiltonian.

## Shared Hamiltonian and dipole operators

The v3.3 development milestone introduced `SharedMolecularOperators`, which
provides real or complex Hermitian Hamiltonians and polar-vector dipoles from one
encoder, with a common tracked electronic frame. Dipole and cross-operator losses
preserve electronic block gauges and spatial rotations. The compact vector head
supports neutral systems and has explicit symmetry/expressivity limits.

```bash
python examples/10_shared_operators.py
python -m pip install -e ".[pyscf]"
python examples/pyscf/03_lih_shared_operators.py
```

The first example exercises complex coupled supervision on an analytic reference.
The second compares identical-initialization Hamiltonian-only, shared energy-only,
and energy/dipole training on physical LiH FCI/STO-3G paths. It is a one-molecule
interpolation experiment, with reference data and checkpoints saved locally.
See [the operator contract](docs/SHARED_OPERATORS.md) and
[the benchmark and validation record](docs/V33_VALIDATION.md).

## Scientific certification (v3.4.0.dev1)

The v3.4.0.dev1 checkpoint added explicit finite-state scientific failure
checks, but is **not** a validated nonadiabatic dynamics method or a completed
molecular conical-intersection benchmark:

- `certify_coupling_numerators` compares automatic derivatives to five-point
  finite differences, optionally checked against an independently supplied
  operator derivative, and rejects unresolved small energy-gap divisions.
- `wilson_loop` evaluates Berry phases and non-Abelian Wilson eigenphases
  from physical cyclic overlaps, including an explicit closing link.
- `certify_state_truncation` diagnoses omitted electronic-state sensitivity
  through principal angles, off-manifold residuals and spectral isolation.
- `FCIDipoleBackend.calculate_loop` computes physical singlet FCI cross-AO
  determinant overlap links, including direct last-to-first closure.
  `certify_abelian_loop_convergence` checks the rank-one Berry phase across
  refined grids; its H2 molecular control must have trivial phase.

```bash
python examples/11_berry_loop.py
python examples/12_coupling_numerator_certification.py
python examples/13_omitted_state_certification.py
python -m pip install -e ".[dev,pyscf]"
python examples/14_physical_fci_loop.py
```

See [topology](docs/V34_TOPOLOGY.md),
[numerator checks](docs/V34_NUMERATORS.md),
[truncation](docs/V34_TRUNCATION.md), and
[molecular loops](docs/V34_MOLECULAR_LOOPS.md). A real polyatomic molecular
conical-intersection reference, state-manifold completeness, and trajectory
certification remain separate scientific gates.

## Charged molecular reference development (v3.4.0.dev2)

The v3.4.0.dev2 checkpoint extended the optional singlet-FCI PySCF reference
adapter with explicit molecular charge. Its H3+ tests check charge/electron
count, orbital overlap and the ionic total-dipole translation law. They do
**not** by themselves establish a molecular conical-intersection Berry phase. See
[charged singlet references](docs/V34_CHARGED_FCI.md) and
[the next physical CI milestone](https://github.com/tmagoben/GeneralDIA/issues/9).

## Numerical reliability hardening (v3.4.0.dev4)

The dev4 checkpoint strengthens finite-value and state-dimension
checks, preserves complex electronic phases when aligning mixed real/complex
frames, and rejects undefined gauges rather than inventing reference results.
Safe numerical formulas use `hypot` for analytic two-state eigenvalues and
scale positive dataset split weights before normalization to avoid intermediate
overflow. Model-training seeds are explicitly bounded and normalized for both
NumPy and PyTorch. The molecular H3+ CI benchmark and its physical checks are
retained without weaker tolerances.

See [numerical failure and fallback policy](docs/NUMERICAL_FAILURE_POLICY.md)
and [coverage policy](docs/COVERAGE_POLICY.md). The full PySCF suite has a
separate mandatory coverage gate from the dependency-light core suite.

## Physical H3+ conical-intersection benchmark (v3.4.0.dev3)

The current branch computes **actual molecular** FCI wavefunctions around the
symmetry-required degeneracy of H3+'s first two excited singlet states. It
checks two-coordinate branching, state isolation, physical cross-AO cyclic
overlaps, enclosing pi Berry phases, nonenclosing zero phase, reverse
orientation, complex gauge covariance and mesh refinement. GitHub Actions
runs the real PySCF calculation and archives its pass/fail JSON evidence.

```bash
python -m pip install -e ".[dev,pyscf]"
pytest tests/test_h3plus_geometry.py tests/test_h3plus_ci.py -q
python examples/15_h3plus_molecular_ci.py
```

Read [the physical H3+ CI certificate](docs/V34_H3PLUS_CI.md) for the
scientific controls and limitations. This does not certify molecular
derivative couplings, SOC, or nonadiabatic nuclear trajectories.

## H3+ basis comparison and offline evidence (v3.4.0.dev5)

The next checkpoint runs independent FCI calculations in STO-3G and 6-31G
on the same geometries and 8/16/32-point loops. Each basis retains its own
wavefunctions, physical overlaps, energies, four branching gaps, settings and
ten acceptance checks. Geometry digests must match across bases.

```bash
OMP_NUM_THREADS=1 python examples/15_h3plus_molecular_ci.py > h3plus_ci_evidence.json
OMP_NUM_THREADS=1 python examples/16_h3plus_basis_comparison.py > h3plus_basis_comparison.json
python -I -S scripts/check_h3plus_report.py h3plus_ci_evidence.json h3plus_basis_comparison.json
```

The original single-basis command and JSON schema are preserved. The checker
uses only the Python standard library; it recomputes acceptance from the
reported numbers, rejects changed thresholds and inconsistent flags, and
exits nonzero with the failed check's name. It checks report consistency,
not the authenticity of supplied wavefunctions or provenance.

Both bases passed with PySCF 2.15.0 on 2026-11-11. The x/y full-to-half
branching ratios were **1.985799 / 2.003037** for STO-3G and
**1.979096 / 2.000038** for 6-31G; both excited-state Berry phases were pi
modulo 2 pi and the nonenclosing phases were zero. The corresponding gaps
and reproducible commands are in [the evidence record](docs/V34_H3PLUS_CI.md).
This is reference validation for [the learned-Hamiltonian milestone](https://github.com/tmagoben/GeneralDIA/issues/12),
which remains open; it does not establish complete-basis convergence or
certify the learned model.

## Backend validation and coverage (v3.4.0.dev6)

The dev6 checkpoint exercises real RHF/FCI nonconvergence, missing FCI roots
and nonfinite physical closing overlaps. RHF and SA-CASSCF gradients are
checked against energy finite differences. PySCF input validation now rejects
fractional atom labels, complex coordinates, invalid convergence tolerances
and nonintegral solver controls before conversion can alter the calculation.

The combined-backend job installs `.[all]` and measures **every `generaldia`
module**, using `.coveragerc.all` with a 92% total floor and separate 90%
floors for the PySCF, PennyLane and Qiskit wrappers. The original 87% core and
92% PySCF-only gates keep their historical source scope. The wheel is also
installed into a separate environment and exercised outside the checkout.
See [the dev6 validation record](docs/DEV6_BACKEND_VALIDATION.md).

## Learned local H3+ topology and compatibility (v3.4.0.dev7)

```bash
OMP_NUM_THREADS=1 python examples/17_learned_h3plus_topology.py > learned_h3plus.json
```

This fits a sixteen-parameter A1+E Hamiltonian separately in STO-3G and
6-31G, then checks three initializations on unseen bond lengths, radii and
loop shapes. Both excited-state Berry phases, branching gaps, isolation,
permutation covariance and a wrong-topology isospectral control must pass
their declared gates. The symmetry prior imposes the intersection structure;
the fit does not establish a unique diabatic gauge or validate dynamics.

CI now includes the minimum scientific dependency stack and macOS core
tests. CUDA parity tests have a separate manual hardware workflow; ordinary
CPU runs skip them explicitly. See [the dev7 scope and reproduction steps](docs/DEV7_COMPATIBILITY_AND_LEARNING.md).

## Path-aware visual diagnostics

The merged v3.2 milestone supplies invariant path supervision and family-level
leakage checks after a separately committed prior-version audit. Run the training
and incorrect-continuation controls with:

```bash
python examples/09_invariant_path_training.py
```

The example stores settings, split membership, invariant losses, and a checkpoint in
`outputs/invariant_path_training/`. See [the loss contract](docs/PATH_INVARIANT_LOSS.md)
for its mathematical assumptions and [the audit](docs/AUDIT_2026_09_19.md) for fixes.

Connected scans and trajectories can be stored as `MolecularPath` objects and split
as complete units with `MolecularPathDataset`. State tracking then transforms every
state-indexed target with the same permutation, phase, or subspace rotation used for
the electronic frame.

Run:

```bash
python examples/08_path_aware_diagnostics.py
```

The example checks that no path identifier leaks across train, validation, and test
partitions, tracks a phase-scrambled two-state crossing, and writes a self-contained
interactive report to `outputs/path_tracking_report.html`. The report compares raw
energy rank with tracked state character and exposes the overlap evidence and
thresholds behind every transition.

## Documentation map

- [Getting started](docs/GETTING_STARTED.md): installation and command-by-command checks.
- [End-to-end training](docs/TRAINING_WORKFLOW.md): data, losses, fitting, evaluation, and checkpoints.
- [Data and units](docs/DATA_AND_UNITS.md): tensor shapes and PySCF conversions.
- [Scientific scope](docs/SCIENTIFIC_SCOPE.md): supported conclusions and identifiability limits.
- [Architecture](docs/ARCHITECTURE.md): module boundaries and replacement points.
- [Mathematical conventions](docs/CONVENTIONS.md): eigenvectors, derivative elements, NACs, and Pauli labels.
- [Gauge and state tracking](docs/GAUGE_AND_STATE_TRACKING.md): connected-path overlap
  assignment, degenerate subspaces, covariance, and ambiguity diagnostics.
- [Path-aware workflow](docs/PATH_AWARE_WORKFLOW.md): leakage-resistant splits,
  covariant target construction, and visual evidence reports.
- [Invariant path loss](docs/PATH_INVARIANT_LOSS.md): block invariants, derivatives,
  complete-path training, family boundaries, and reproducible controls.
- [Shared operators](docs/SHARED_OPERATORS.md): Hamiltonian/vector dipole models,
  common gauges, coupled losses, molecular references, and expressivity limits.
- [v3.3 validation](docs/V33_VALIDATION.md): checks and held-out LiH comparisons.
- [v3.4 certification](docs/V34_MOLECULAR_LOOPS.md): physical FCI loop closure,
  analytic topology, coupling numerators, truncation, and phase refinement.
- [Development roadmap](docs/ROADMAP.md): release gates from path-aware supervision
  through learned-Hamiltonian quantum benchmarks.
- [Quantum encoding](docs/QUANTUM_ENCODING.md): finite-state encoding and its scaling.
- [Reproducibility](docs/REPRODUCIBILITY.md): records required for a repeatable experiment.
- [Coverage policy](docs/COVERAGE_POLICY.md): separate core-only and PySCF-installed
  scientific suite measurement, thresholds, source scope and remaining gaps.
- [Numerical failure policy](docs/NUMERICAL_FAILURE_POLICY.md): stable calculations,
  declared fallbacks and fail-closed scientific error handling.
- [Limitations](docs/LIMITATIONS.md): current model and backend constraints.

## Development checks

```bash
ruff check .
ruff format --check .
pytest --cov=generaldia --cov-report=term-missing
python -m build
python examples/06_state_tracking.py
```

GitHub Actions runs the core suite across supported Python versions and one Windows
job. A separate complete PySCF-installed test run enforces the stronger full-science
coverage threshold and archives its XML report; optional quantum integrations
have independent tests. See the [coverage policy](docs/COVERAGE_POLICY.md).

## License

GeneralDIA uses the MIT License. See [LICENSE](LICENSE).
