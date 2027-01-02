# How many H₃⁺ landmarks should we measure?

**Ten in STO-3G and eleven in 6-31G** were the first selections to
meet the common training criterion. Their fitted models passed every
held-out comparison at both step sizes. The rule saved 208 of the
2,343 pairs used by the fixed eleven in STO-3G (8.88%) and saved
none in 6-31G. Both immediately preceding selections also passed the
held-out checks. These results support a conservative stopping rule.
They do not establish the smallest sufficient budget.

## Acquisition before evaluation

The [protocol](DEV15_PROTOCOL.md) records the training pilot, the
symmetry-tie amendment, controls and criteria. We used the same 219
training frames as [dev14](DEV14_H3PLUS_FROZEN.md), corresponding
to 39 distinct triangle shapes including the three equilateral anchors.
The two state counts share each six-state overlap calculation. Acquisition
uses no validation labels or dense training matrix.

| Basis | Landmarks | Pairs | Share of dense | Previous residual | Stopping residual |
| --- | ---: | ---: | ---: | ---: | ---: |
| STO-3G | 10 | 2,135 | 8.94% | 3.687e-5 | 5.385e-6 |
| 6-31G | 11 | 2,343 | 9.82% | 4.503e-5 | 1.903e-5 |

Indices in acquisition order, starting at zero, are

- STO-3G — 0, 1, 2, 11, 14, 110, 145, 108, 122, 85
- 6-31G — 0, 1, 2, 11, 156, 71, 121, 13, 36, 108, 179

For $N$ frames and $m$ landmarks the reader computes
$m(2N-m-1)/2$ unique off-diagonal pairs. It reuses the transpose of
earlier blocks and only requests mixed AO integrals for unmeasured
pairs. All single-geometry calculations are still required. Additional
work for the pilot, numerical checks and dense benchmark is excluded
from the per-design count. No wall-clock advantage is inferred.

## What the score controls

Write each orthonormal singlet frame as $\Phi_i$ and let $P$ be the
orthogonal projector onto the retained landmark span. For a fixed
cutoff the raw Nyström factors satisfy $B_i B_j^T=\Phi_i^T P\Phi_j$.
The missing component $E_i=(I-P)\Phi_i$ obeys

$$
r_i=\lambda_{\max}(I-B_iB_i^T)=\|E_i\|_2^2,
\qquad
\|S_{ij}-B_iB_j^T\|_2
=\|E_i^TE_j\|_2\le\sqrt{r_i r_j}.
$$

Thus $\rho=\max_{i,K}r_i^{(K)}$ bounds the spectral error of every
raw training block for both $K=3,6$. The corresponding difference
of squared row norms is at most $2\rho$ by contractivity. Neither
bound applies directly after polynomial regression, polar normalization
and diagonalization on a new geometry. In particular, the training
threshold of 2.5e-5 does not imply the physical MAE target of 1e-7.

Independent orthogonal changes of the electronic frame preserving the
two nested state spaces conjugate the residual blocks and leave their
spectra unchanged. Finite precision can split equivalent maxima. We
use the smallest eligible index within 1e-9 of the largest unused
score. Truncation can leave a nonzero residual at an acquired landmark,
so all rows contribute to stopping. A design also needs two-axis
coverage. The API returns `satisfied=False` if the cap is exhausted.

After both choices were established in a standalone run, a separate
comparison checked all 23,871 raw pairs at each cutoff in each basis.
The maximum excess above the pairwise bound was below 3e-15 with
1e-9 slack allowed. The largest measured off-diagonal block errors
were 5.26e-6 and 1.86e-5 in STO-3G and 6-31G, respectively.

## Matched paths

The [six curves](../examples/h3plus_matched_paths.py) give 168 new
triangles. Within each pair, translating the E-mode circle changes
its winding and its location relative to the seam. It preserves the
entire vector of three bond increments on every step, including
closure. The observed maximum mismatch was below 1e-15 Å.
The primary 28-edge mesh has RMS bond step 0.00609 Å. The 14-edge
stress test uses alternate vertices and has RMS step 0.01207 Å.

The table gives the **larger of the two family MAEs** in ground-state
projection loss, the worst relative dipole-weighted vector error over
the six paths, and the maximum absolute polar eigenangle error.
Each path includes both directions for the vectors and projection
deficits. The angles use the full closed polar product. Three anchor
choices enter every comparison.

| Basis | States | MAE at 28 | MAE at 14 | Optical at 28 | Angle at 28 (rad) |
| --- | ---: | ---: | ---: | ---: | ---: |
| STO-3G | 3 | 3.30e-9 | 1.27e-8 | 0.06479% | 1.34e-6 |
| STO-3G | 6 | 3.11e-9 | 1.20e-8 | 0.03124% | 1.08e-7 |
| 6-31G | 3 | 7.50e-9 | 2.89e-8 | 0.01355% | 4.34e-7 |
| 6-31G | 6 | 7.75e-9 | 3.00e-8 | 0.22464% | 9.93e-4 |

All controls passed on the primary mesh. On the stress mesh, the
fixed nine failed the 6-31G projection-loss target. For three states
the MAE was 6.16e-8 on enclosing paths and 1.68e-7 on displaced paths.
For six states those errors were 5.65e-8 and 1.47e-7. This reverses
which family is harder compared with dev14. Equal step vectors
exclude a difference in bond increments within each new pair.
The experiment still cannot isolate winding from location.

The fixed geometry-only designs at the adaptive counts also passed.
The preceding adaptive prefixes used nine and ten landmarks and
passed both meshes. Their largest stress-test family MAEs were
4.57e-8 and 3.38e-8. Future work should test a training estimate
targeting differences between nearby frames on fresh paths before
reducing the stopping threshold's stringency.

An independent determinant-FCI calculation agreed with every target
vector component to within 9.61e-15 e·bohr over 1,008 directed vectors
across the two bases and meshes. Both references share PySCF AO
integrals. This check covers the optical vectors. The full-space
projection deficits and polar spectra use the singlet reference.
These are local finite-basis tests of electronic transport.

## Reproduction

Use a clean environment from the repository root. The following
commands use a POSIX shell.

~~~sh
python -m pip install -e ".[dev,pyscf]"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python examples/25_h3plus_adaptive.py --acquire-only > acquisition.json
python examples/25_h3plus_adaptive.py --check-fci > adaptive.json
python examples/25_h3plus_adaptive.py --summary > summary.json
python -m pytest -q tests/test_h3plus_acquisition.py tests/test_h3plus_incremental.py \
  tests/test_h3plus_matched_paths.py tests/test_h3plus_adaptive.py
~~~

Use [example 25](../examples/25_h3plus_adaptive.py) with
`--acquire-only` for a standalone trace. The full comparison and
summary modes compute dense training overlaps after selection.
The full JSON separates acquisition and physical validity from the
primary and stress retention decisions. Summary arrays contain worst
optical fraction, projection-loss MAE, normalized MAE and angle error
in radians, in that order. A valid comparison may reject a design.
