# BeH₂ shared electronic frame audit

**The five-singlet space stays spectrally isolated at the sampled points.
A single reference at 1.33 Å and 0° loses projection quality, even within
the earlier plot window.** At 1.45 Å and 24° the smallest overlap
singular value is 0.82325. Fifteen local references together pass the
0.85 threshold at all 546 geometries.

![Electronic frame coverage and nuclear probability](BeH2-dev22-coverage.png)

## From separate paths to a common reference

Keep both Be–H lengths equal to $R$ and let $b$ be the signed deviation
from linearity. Set $u=R\cos(b/2)$, $v=R\sin(b/2)$ with $b$ in radians,
and $\alpha=2m_\mathrm{H}/(2m_\mathrm{H}+m_\mathrm{Be})$. In the shared
center-of-mass frame, Be is at $(-\alpha v,0,0)$ and the hydrogens are
at $((1-\alpha)v,0,\pm u)$. Dev20 kept Be at the origin. Translating
each geometry by a different amount preserves electronic energies and
can alter cross-geometry overlaps. The dev21 kinetic model motivates
the center-of-mass convention here.

At each geometry $q=(R,b)$ solve for seven singlets by all-electron
FCI/STO-3G. Use dev20's determinant overlap, including the cross-geometry
atomic-orbital metric. Retain the five lowest singlets as columns of
$\Phi(q)$, preserving both excited pairs at linear geometries. Across
the sampled set, the minimum ground-state gap is 0.173169 hartree, and
the minimum gap above the fifth singlet is 0.029233 hartree. These exceed
the 0.001 hartree screen. The largest electronic residual is below
$3.5\times10^{-14}$ hartree.

For a fixed reference $q_*$, define

$$
S(q)=\Phi(q_*)^\dagger\Phi(q)=U\Sigma V^\dagger,\qquad Q=UV^\dagger.
$$

The aligned frame is $\Phi(q)Q^\dagger$. Its energy matrix and its
projection onto the reference are

$$
H_*(q)=Q\,\mathrm{diag}(E_1,\ldots,E_5)\,Q^\dagger,\qquad
P_*(q)=S Q^\dagger=U\Sigma U^\dagger.
$$

The lowest eigenvalue of $P_*$ is the smallest singular value of $S$.
The 0.85 criterion applies to this amplitude. It measures worst-case
projection quality over the retained states. A miss does not mean
the nuclear norm has decayed. Orthogonal rotations of the local basis,
with the energy matrix transformed consistently, change the aligned
Hamiltonian by less than $8\times10^{-14}$ hartree in the numerical check.

## Interpolation and fresh mixed directions

Fit every element of $H_*$ and $P_*$ on a common 13 × 17 grid over
1.02–1.74 Å and ±40° with degree-five tensor-product interpolating
splines. The fit is a diagnostic for the central reference, including
locations that miss the projection criterion. The reference itself is
the linear 1.33 Å geometry. Evaluate against 40 fresh points in each of
two rectangles, using four diagonal directions and ten signed positions
along each. Training and loop points are disjoint from
the mixed tests as checked by the design function. The mixed coordinates
and all training values are available in the archive.

| Fresh mixed probes | Inner rectangle | Display rectangle |
| --- | ---: | ---: |
| Bounds | 1.21–1.45 Å, ±24° | 1.02–1.74 Å, ±40° |
| Max aligned matrix error, spectral norm (eV) | 1.22e−6 | 1.70e−5 |
| Max error in the smallest singular value | 1.18e−6 | 8.90e−6 |
| Single-reference misses | 3/40 | 21/40 |
| Local-reference misses | 0/40 | 0/40 |
| Minimum single-reference singular value | 0.82969 | 0.49006 |
| Minimum local-reference singular value | 0.96754 | 0.94587 |

For local projection checks choose the nearest of 15 training landmarks
by Euclidean distance in $(u,v)$ before reading overlap values. Use
$R=1.08,1.38,1.68$ Å and $b=-30,-15,0,15,30$ degrees in all combinations.
Distances are rounded to 12 decimals in Å for tie-breaking in increasing
$R,b$ order. Across the full 546-point sample the central reference misses
244 times and its minimum is 0.46645. With the local references the
minimum is 0.92302. The sample combines regular grids, boundaries and
mixed tests, so point counts do not estimate area or probability. A
nearest-reference assignment tests coverage only. Switching Hamiltonian
matrices between independent local gauges would require explicit
transition maps.

## Loop transport

For each rectangle traverse the **positive-bend half** counterclockwise,
starting at the shorter linear geometry. For consecutive points form
the orthogonal polar factors of the directly calculated overlap blocks.
Multiply in the stated bra-to-ket order, including the closing edge,

$$
W=\prod_{j=0}^{N-1}
  \mathrm{polar}\!\left[\Phi(q_j)^\dagger\Phi(q_{j+1})\right],
\qquad q_N=q_0 .
$$

A change of basis conjugates $W$ at the initial point. The code checks
this relation using independent orthogonal rotations at every point
and checks the transpose relation on reversing the path. The largest
absolute eigenphases in radians are

| Edges | Inner | Display |
| ---: | ---: | ---: |
| 8 | 0.015026 | 0.063999 |
| 16 | 0.015243 | 0.068261 |
| 32 | 0.015298 | 0.069541 |
| 64 | 0.015312 | 0.069877 |
| 128 | 0.015316 | 0.069962 |

The two leading phases have equal magnitudes and opposite signs. This finite-subspace
rotation survives refinement. Small interpolation errors in an aligned
energy matrix therefore do not justify dropping the electronic
connection from the nuclear kinetic operator. The loop tests alone
do not identify a conical intersection or a topological Berry phase.

## How much of the original packet reaches weak projection?

For each of the 501 ground-state snapshots from dev21, sum the nuclear
probability in the part of the display rectangle where the interpolated
$\lambda_{\min}(P_*)<0.85$. Use 12 × 12 subcells per nuclear grid cell
with the cell probability split uniformly. The sampled fraction starts
at 0.0452%, reaches **16.91% at 11.36 fs**, and averages 8.40%. Probability
outside the rectangle reaches 2.11% and is tracked separately. Changing
to 6 × 6 subcells changes this weak-region fraction by at most 0.0205
percentage points. The result is an estimate for the original ground-state
trajectory. It does not measure electronic population transfer.

## Reproduction

The offline audit needs NumPy and SciPy. Run from the folder containing
the script and the supplied data. The second command is optional and
uses Matplotlib with the supplied time series.

~~~sh
python frames.py
python frame_plot.py
~~~

The NPZ stores the seven energies, spin and residual checks, coordinates,
central and nearest-anchor overlaps, and loop links. The offline command
recomputes the interpolants, test errors, projection scores, and loop
statistics. The summary in *frame_audit.json* also includes the optional
dev21 ground-state probability diagnostic. To regenerate it, use the
*main_psi.npy* produced by dev21's example 33 and supply its actual path.

~~~sh
python frames.py --history main_psi.npy --series frame_mass.csv --output frame_audit.json
~~~

With GeneralDIA and PySCF available, rebuild the full electronic sample
in a separate file using

~~~sh
python frames.py --rebuild --workers 2 --data recomputed.npz
~~~

Signs and rotations within degenerate electronic subspaces can depend
on the eigensolver. Compare invariant metrics across rebuilds.
