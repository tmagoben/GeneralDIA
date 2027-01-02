# Do nine H₃⁺ landmarks transfer to new paths?

**Keep eleven landmarks for these paths.** Nine pass the pooled dev13
criteria in all four basis and state combinations. On the corrugated
loops alone, nine exceed the projection-loss error limit for both
6-31G models. Eleven pass every pooled and family comparison with
2,343 of 23,871 distinct training pairs per basis (9.82%). The extra
417 pairs relative to nine buy a roughly fivefold reduction in
projection-loss error on those two comparisons.

We fixed the [comparison protocol](DEV14_PROTOCOL.md) locally before
evaluating the new paths. Dev13 selected nine during a prefix sweep.
This experiment tests the two fixed designs against dense transport.
It cannot determine the smallest sufficient landmark set.

## Primary results at 28 edges

Each entry below is the mean absolute error (MAE) in the ground-state
projection deficit, multiplied by $10^8$. **The limit is 10 in this table.**
Each family contains three paths. The pooled column uses all six. The
three references, two directions and all closing edges enter each MAE.

| Basis | States | 9 pooled | 9 corrugated | 9 figure eight | 11 corrugated | 11 figure eight | Dense corrugated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| STO-3G | 3 | 2.80 | 4.48 | 1.12 | 0.92 | 0.21 | 0.91 |
| STO-3G | 6 | 1.72 | 2.77 | 0.68 | 1.11 | 0.23 | 1.11 |
| 6-31G | 3 | 8.13 | **13.07** | 3.18 | 2.66 | 0.65 | 2.40 |
| 6-31G | 6 | 7.06 | **11.45** | 2.68 | 2.49 | 0.51 | 2.10 |

The optical comparison alone accepts both budgets. The table gives
worst relative dipole-weighted vector
errors in percent, over six paths, three anchors and both directions.
The last column gives the maximum error in the sorted absolute
eigenangles of the full polar loop product for eleven landmarks.

| Basis | States | Dense | 9 | 11 | Angle error, 11 (rad) |
| --- | ---: | ---: | ---: | ---: | ---: |
| STO-3G | 3 | 0.085021% | 0.085010% | 0.085011% | 7.73e-7 |
| STO-3G | 6 | 0.038233% | 0.038231% | 0.038233% | 1.17e-7 |
| 6-31G | 3 | 0.017908% | 0.017630% | 0.017873% | 2.72e-7 |
| 6-31G | 6 | 0.154420% | 0.154655% | 0.154413% | 8.99e-4 |

Both budgets meet the optical and eigenangle criteria in every group.
The optical gate compares the two maxima, which can occur on different
paths. The report also records the maximum signed increase on matched
paths, anchors and directions as `max_paired_excess`.

## Why the mesh matters

For an overlap matrix $S$ between adjacent retained frames the forward
deficit is $L=1-\sum_{j=0}^{K-1}|S_{0j}|^2$. The reverse direction uses
the transpose. We also report a dimensionless ratio

$$
\eta=\frac{\operatorname{mean}|L_{\mathrm{fit}}-L_{\mathrm{physical}}|}
{\operatorname{mean}L_{\mathrm{physical}}}.
$$

This is a ratio of means. It avoids dividing by individual small edge
deficits. When the retained subspace varies smoothly, the amplitude
outside the neighboring subspace is first order in step length, so
its squared norm can shrink quadratically. A smaller absolute error
under refinement can reflect this effect.

For the corrugated three-state 6-31G model, the normalized error for
nine landmarks stays near 0.165% through two refinements. Eleven stay
near 0.034%. The smaller absolute errors on the fine meshes do not
justify changing the decision on the primary mesh.

| Edges | Dense η | 9 η | 11 η |
| ---: | ---: | ---: | ---: |
| 28 | 0.0301% | 0.1641% | 0.0334% |
| 56 | 0.0306% | 0.1659% | 0.0338% |
| 112 | 0.0307% | 0.1663% | 0.0339% |

The corrugated paths enclose the seam and the displaced figure eights
have zero winding. At 28 edges the root-mean-square change in the vector
of three bond lengths is 0.01164 Å on corrugated paths and 0.00561 Å on
figure eights. As a diagnostic, compare corrugated paths at 56 edges
(0.00584 Å) with figure eights at 28. The nine-landmark three-state
6-31G MAEs are then 3.33e-8 and 3.18e-8 respectively. Step length
is a plausible contributor. This comparison cannot isolate topology
from shape and step length. All paths are
local to the same H₃⁺ training domain. The result concerns finite-basis
transport, with no timing, trajectory or other-molecule claim.

## Reproduction

From the repository root, in a clean Python environment, run

~~~sh
python -m pip install -e ".[dev,pyscf]"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python examples/24_h3plus_frozen.py --check-fci > frozen.json
python examples/24_h3plus_frozen.py --summary > summary.json
python -m pytest -q tests/test_h3plus_frozen.py
~~~

The [driver](../examples/24_h3plus_frozen.py) fits both sparse
models from a rectangular block, reusing the first nine columns for
the smaller design. The dense comparator uses all pairs and checks
the acquired columns. Each fit uses the same training-only operators
for a given state count and reference. Model predictions precede
path-specific reference evaluation.

To reproduce the test geometry hash from JSON, use `test_path_order`.
It lists curves in order of increasing nominal bond length, taking
the corrugated curve before the figure eight at each length. JSON sorts the keys
alphabetically. Compute the distances in proton order 01, 02, 12,
multiply by 1e8, round to nearest integer and hash the row-major
little-endian signed 64-bit array with SHA-256.

The full JSON stores ratios as fractions and separates `physical_pass`
from `primary_retained`. A valid comparison can reject a budget and
still exit successfully. The compact fixture summarizes the primary
groups and normalized errors on both finer meshes. Use the full report
for raw target vectors, fitted vectors, deficits, angles and FCI checks.
Only `--check-fci` requests the second solver. It compares every vector
component in both directions on all meshes and shares the underlying
PySCF integrals with the first solver. In the local Python 3.12 run,
the largest absolute discrepancy across 4,704 directed vectors was
8.26e-15 e·bohr or smaller. This check does not independently verify
the full-space projection deficits or loop spectra.
