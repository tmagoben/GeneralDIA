# LiH transport with adaptive degree and landmark count

**Both training-selected fits met the 0.05% interior target. Both missed it
near the ends of the scan.** In STO-3G, increasing the polynomial degree
sufficed at five landmarks. In 6-31G, the first seven landmarks left too
much error at every tested degree. The selector acquired three more.

| Orbital basis | Degree | Landmarks | Unique training pairs | Training score | Interior, 0.006 Å | Interior, 0.012 Å | Edges, 0.006 Å |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| STO-3G | 7 | 5 | 253 / 820 | 0.02326% | 0.02235% | 0.02241% | 0.09157% |
| 6-31G | 11 | 10 | 398 / 820 | 0.03443% | 0.03449% | 0.03235% | 0.05610% |

These are the largest of four relative L1 errors for each set of source
geometries. Each metric aggregates a whole set of bond lengths. A single
geometry can have a larger error. The last column comes from a separate
experiment designed after the interior evaluation.

## What was selected

[Dev17](DEV17_LIH_TRANSPORT.md) found that a more flexible electronic
frame could improve LiH transport. We fixed the [selection protocol](DEV18_PROTOCOL.md)
before evaluating the new geometries. The experiment uses four electrons
and five singlet roots from full configuration interaction (FCI). Keep the
bond midpoint fixed and project into the lowest four singlets. Keep the
degree-five source Hamiltonian fixed within each basis. Only the frame
degree and the number of overlap columns vary.

For source block $B$ and four-state overlap $S$ from $R$ to $R+h$, the
directed loss is

$$
L_B^+(R,h) = 1 - \frac{1}{|B|}\sum_{i\in B}\sum_{j=1}^4 |S_{ij}|^2.
$$

Average the two signs of $h$ to get $L_B$. Evaluate the ground state
and the mean over roots 3 and 4 separately. The latter is invariant under
rotations of the degenerate pair. Predict each loss in two ways. The
first uses the squared normal derivative of the fitted frame times
$h^2$. The second evaluates the finite displacement in both directions.
For each method and block compute $\sum_R |\hat L_B-L_B|/\sum_R L_B$,
then take the maximum across the four results.

1. Start with 41 training lengths from 1.35 to 1.85 Å at spacing
   $s=0.0125$ Å. Align to the central frame at index 20. Build nested
   landmark sets with the existing maximum residual rule over the
   two- and four-state windows.
2. Estimate the physical loss at $h=0.006$ Å from links of length $s$
   and $2s$ at the 37 centers with both neighbors on each side. For
   $t=(h/s)^2$, use $t[L(s)+(1-t)(L(s)-L(2s)/4)/3]$. This follows by
   fitting $L(x)/x^2$ linearly in $x^2$ for a smooth symmetric loss.
   These are in-sample estimates and can reuse overlaps in fitted columns.
3. Test 5 through 16 landmarks in order. At each count, fit the frame in
   a Chebyshev basis on $(R-1.60)/0.25$ with degrees 5, 7, 9, 11, 13, 15.
   Each fit includes even and odd powers through its specified degree.
   The design condition numbers ranged from 2.32 to 3.20.
4. Stop at the first count with maximum projection residual at most
   $2.5\times10^{-5}$ and a training score strictly below 0.04%. Choose
   the lowest passing degree. This prioritizes fewer measured pairs,
   then lower degree. The margin of 0.01 percentage points is heuristic.
   If no score passes by the cap, the best eligible fit is diagnostic
   only and all acquired pairs count. No eligible fit raises an error.

In STO-3G the chosen indices were 20, 40, 0, 31, 8. In 6-31G they were
20, 0, 40, 9, 32, 26, 4, 15, 37, 23. The respective maximum residuals
were $5.98\times10^{-6}$ and $2.16\times10^{-6}$.

## What the overlap savings cover

A landmark gives an entire overlap column against the training grid.
Each unordered off-diagonal geometry pair counts once, even if read in
both orientations. For $m$ columns this costs $m(81-m)/2$ pairs. The
two short-link bands require 77 unique pairs before reuse.

| Basis | Column pairs | Extra scoring pairs | Total | Fewer pairs than dense |
| --- | ---: | ---: | ---: | ---: |
| STO-3G | 190 | 63 | 253 | 69.15% |
| 6-31G | 355 | 43 | 398 | 51.46% |

All 41 training FCI calculations per basis remain necessary. The cost
above is for selecting and fitting one model. The subsequent control
sweep measured all 820 pairs in each basis. Validation required its own
electronic calculations. We did not measure a runtime speedup.

## Held-out test and controls

The training-only run and the full run made identical selections before
the controls or reference calculations. The 24 new source lengths range
from 1.3841875 to 1.8154375 Å. Including the four signed displacements per
source gives 120 unique lengths disjoint from all 245 previous lengths.

| Basis | Step (Å) | Derivative, ground | Derivative, pair | Finite, ground | Finite, pair |
| --- | ---: | ---: | ---: | ---: | ---: |
| STO-3G | 0.006 | 0.01407% | 0.01393% | 0.02235% | 0.02223% |
| STO-3G | 0.012 | 0.01846% | 0.01884% | 0.02241% | 0.02230% |
| 6-31G | 0.006 | 0.02558% | 0.02514% | 0.03449% | 0.03400% |
| 6-31G | 0.012 | 0.01736% | 0.01743% | 0.03235% | 0.03188% |

At 0.006 Å the largest single-geometry relative errors were 0.03832%
and 0.05728%, respectively. The protocol targets the four aggregate
errors, so the primary result does not guarantee a pointwise tolerance.

The controls used the same unseen geometries. Compare the worst of the
four aggregate errors at 0.006 Å.

| Basis | Landmarks | Degree 5 | Degree 7 | Degree 9 | Degree 11 | Degree 15 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| STO-3G | 5 | 0.18877% | 0.02235% | 0.02127% | 0.02126% | 0.02126% |
| STO-3G | 41 | 0.19624% | 0.01133% | 0.01025% | 0.01026% | 0.01026% |
| 6-31G | 7 | 0.50237% | 0.14572% | 0.11031% | 0.11230% | 0.11219% |
| 6-31G | 9 | 0.50364% | 0.12267% | 0.05188% | 0.04332% | 0.04213% |
| 6-31G | 10 | 0.50363% | 0.12263% | 0.04950% | 0.03449% | 0.02889% |
| 6-31G | 41 | 0.50388% | 0.12257% | 0.04979% | 0.02541% | 0.01062% |

The first passing cells in hindsight were (5, 7) and (9, 11), ordered
by count and then degree. The latter used 371 pairs and also passed at
0.012 Å with 0.04150% error. Its training score of 0.04280% exceeded the
predefined 0.04% cutoff. The selector therefore spent 27 extra pairs in
6-31G. The result supports intermediate budgets, with no claim that
the selector finds the cheapest passing model.

Of 78 comparisons per basis, 65 passed the primary target in STO-3G
and 35 in 6-31G. No score below 0.04% missed the primary target in this
sweep. Eleven 6-31G comparisons met the primary target despite a score
at or above 0.04%. These comparisons share training data, geometries
and overlap columns. They cannot estimate a general failure probability.

## Where the rule fails

The [supplemental boundary check](DEV18_EDGES.md) used eight more
sources and their two signed targets, all distinct and still within
the fitting domain. The same choices were kept throughout.

| Basis | Short-bond end | Long-bond end | Pooled edges | Largest individual error |
| --- | ---: | ---: | ---: | ---: |
| STO-3G | 0.07440% | 0.10832% | 0.09157% | 0.19003% |
| 6-31G | 0.07037% | 0.04183% | 0.05610% | 0.10682% |

The largest pooled error came from the finite ground-state estimator
in STO-3G and the derivative ground-state estimator in 6-31G. The
37-center training score omits the two outermost grid points on each
side and aggregates the rest. These results do not isolate whether
the dominant source is frame regression, landmark truncation or the
short-link approximation.

**Next LiH test before BeH₂.** Compare the present rule with a rule
that separately scores short and long bonds using additional near-edge
training links. Account for those pairs, keep the same interior checks
and evaluate on new boundary sources. If neither fit passes, report the
validated interior range and flag the edges. The current test covers
local axial LiH stretches only. It cannot establish dynamics accuracy,
orbital basis convergence or transfer to a new molecule.

## Numerical checks and reproduction

The largest entrywise discrepancy between determinant and orbital
transformation contractions was below $1.7\times10^{-15}$ over 192
directed interior overlap blocks, and below $1.9\times10^{-15}$ on
32 boundary blocks. Both routes use PySCF molecular integrals. The
minimum sampled gap after root 4 over training and interior data was
0.35029 hartree in STO-3G and 0.09115 hartree in 6-31G. The checks
also require gaps after roots 1 and 2 above 0.001 hartree, pair
splitting below $10^{-7}$ hartree, absolute spin-squared expectation
below $10^{-7}$ and eigen-residual at most $10^{-7}$ hartree.
A separate mixed-spin calculation checks the five singlet energies at
the two endpoints and midpoint within $10^{-9}$ hartree.

From the repository root, in a clean environment, run

~~~sh
python -m pip install -e ".[dev,pyscf]"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python examples/29_lih_adaptive.py --select-only > selection.json
python examples/29_lih_adaptive.py > adaptive.json
python scripts/check_lih_adaptive.py selection.json adaptive.json > boundary.json
~~~

[Example 29](../examples/29_lih_adaptive.py) reports errors as fractions.
The prediction axes are step, estimator (derivative then finite), block
(ground then pair) and source. The primary pass flag concerns the
0.006 Å interior result. The [independent run of the fixed choices](../scripts/check_lih_adaptive.py)
checks that both selections agree and repeats the boundary calculation.
Boundary errors remain separate from the primary pass flag.
