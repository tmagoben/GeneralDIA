# Local electronic transport in H₃⁺, H₂ and HeH⁺

**Use the analytic derivative to estimate local projection loss. Keep the
dev15 acquisition rule.** Across three two-electron systems, two orbital
bases and three step sizes, the derivative predicted symmetric projection
loss with less than 0.05% relative L1 error per setting. Comparing successive
landmark fits detected the largest remaining errors inconsistently.
Only one of eight settings passed both tests of the error estimate at
0.006 Å.

## What transfers

The [fit](../generaldia/frame_transport.py) accepts a real full-rank
feature matrix and physical overlap columns for any positive retained
state count K. The [acquisition routine](../generaldia/frame_acquisition.py)
can monitor several nested cutoffs together. For a molecule with a different
geometry, supply the features, their directional derivatives and an
optional geometry coverage test. The H₃⁺ wrappers retain their existing
restrictions and reproduce both dev15 landmark sequences.

Each row below has its own training frames. The H₃⁺ cutoffs share the
measurements within each basis. Pairs count distinct off-diagonal
training overlaps. All training geometries still need electronic states.

| System | Charge | Basis | States | Frames | Landmarks | Pairs / available |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| H₃⁺ | +1 | STO-3G | 3, 6 | 219 | 10 | 2,135 / 23,871 |
| H₃⁺ | +1 | 6-31G | 3, 6 | 219 | 11 | 2,343 / 23,871 |
| H₂ | 0 | STO-3G | 2 | 41 | 3 | 117 / 820 |
| H₂ | 0 | 6-31G | 2 | 41 | 3 | 117 / 820 |
| HeH⁺ | +1 | STO-3G | 2 | 41 | 3 | 117 / 820 |
| HeH⁺ | +1 | 6-31G | 2 | 41 | 4 | 154 / 820 |

The diatomics test a change in atom count, charge and nuclear identity.
Their one-dimensional stretches are simpler than aligned H₃⁺ distortions.
Every molecule, basis and cutoff has separately fitted coefficients.
No shared molecular parameters have been tested. The AO-product reference
is limited to real two-electron singlets, two to eight spatial orbitals
and two supported bases. Ordered nuclear identities must agree. Training
columns must also share an orbital basis. Keep the same ordering of identical
atoms, use fixed molecular axes, and check electronic isolation yourself
when supplying custom overlap arrays.

## What the derivative measures

Let $A(s)$ be the raw fitted matrix at path coordinate $s$.
Its thin polar decomposition $A=FH$ has $F^T F=I$ and $H$ positive
definite. The retained projector is $P=FF^T$. At the source, let
$c$ be the unit ground-state vector in the anchor coordinates, obtained
by diagonalizing the independently fitted anchor Hamiltonian. The
dimensionless projection loss on a directed step is

$$
L(h)=1-\|F(s+h)^T F(s)c\|^2.
$$

Hold the source state fixed. Differentiating $A=FH$ and projecting
normal to the current frame eliminates $F\dot H$. Consequently,

$$
g=\|(I-P)\dot F c\|^2
 =\|(I-P)\dot A H^{-1}c\|^2,\qquad
\bar L(h)=\tfrac12[L(h)+L(-h)]=h^2 g+O(h^4).
$$

Here $s$ measures labeled bond-vector arc length in Å, so $g$ has
units Å⁻². The [feature derivatives](../generaldia/transport_features.py)
are analytic. Computing the action of the inverse polar factor through
the thin SVD avoids inverse differences of singular values. Rotating
the retained frame within its span contributes no normal motion.
The source components must change with the frame. This quantity does
not recover rotations inside the subspace, signed derivative couplings,
or propagation errors.

For a fixed direction, the symmetric average removes the leading odd
term. Across both halvings from 0.012 to 0.003 Å, the relative error
against the fitted finite step fell by factors of 3.999 to 4.002.
Against physical references the corresponding errors did not fall
systematically. Step refinement alone cannot remove model error.

## Can the derivative flag an inaccurate fit?

The [protocol](DEV16_PROTOCOL.md) fixes the two fit sizes, probes,
controls and criteria. We recorded the predictions without evaluating
any electronic states at the probe geometries. We compared

$$
D=h^2|g_m-g_{m-1}|,\quad
D_{\rm finite}=|\bar L_m-\bar L_{m-1}|,\quad
E=|\bar L_m-\bar L_{\rm ref}|.
$$

The last quantity is the actual absolute error of the selected model.
A useful warning should rank large errors higher and improve on always
predicting zero. The ratio $Q=\sum|D-E|/\sum E$ measures the second
property. A predictor using step size alone ties all 12 sources in a
given row. The screen requires positive Spearman correlation and
$Q<1$ **in every row**. No validation labels enter acquisition.

Primary step of 0.006 Å, with both directions averaged before scoring.
The loss column is $100\sum|h^2 g_m-\bar L_{\rm ref}|/\sum\bar L_{\rm ref}$.
MAE is the dimensionless mean of $E$. Hits counts how many of the three
largest errors were among the three highest scores.

| System | Basis | K | Loss error | Fit MAE | Spearman ρ | Hits | Q | Finite Q |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| H₃⁺ | STO-3G | 3 | 0.01827% | 2.47e-9 | −0.091 | 1 | 1.85 | 1.86 |
| H₃⁺ | STO-3G | 6 | 0.01590% | 1.96e-9 | −0.063 | 1 | 1.03 | 1.03 |
| H₃⁺ | 6-31G | 3 | 0.02469% | 5.36e-9 | 0.350 | 2 | 0.780 | 0.779 |
| H₃⁺ | 6-31G | 6 | 0.01625% | 3.51e-9 | −0.091 | 2 | 0.814 | 0.812 |
| H₂ | STO-3G | 2 | 0.01079% | 2.31e-9 | −0.056 | 0 | 177 | 177 |
| H₂ | 6-31G | 2 | 0.02942% | 9.37e-9 | −0.021 | 0 | 76.8 | 76.9 |
| HeH⁺ | STO-3G | 2 | 0.04500% | 2.09e-8 | −0.014 | 0 | 96.5 | 96.6 |
| HeH⁺ | 6-31G | 2 | 0.02414% | 2.01e-8 | 0.629 | 1 | 5.46 | 5.47 |

H₂ in STO-3G makes the distinction clear. It gave the smallest relative
error for the loss itself. Yet the warning missed all three largest fit
errors and its absolute error was 177 times the zero baseline. The
finite-step comparison behaved similarly. Successive fits can share
bias, and a large change can also mean the new fit corrected most of
the previous error. These measurements cannot identify the contribution
of either mechanism. The 12 sources are a small deterministic set.
These rank correlations are descriptive.

The second determinant-FCI implementation agreed with the AO-product
reference to a maximum absolute difference of 9.99e-15 across 576
directed losses. Both methods use the same PySCF integrals. These
comparisons test finite-basis implementation consistency. The sampled
gaps do not guarantee isolation between points. The results give no
accuracy guarantee for unseen molecules, long trajectories or general
electronic structure.

## Reproduce

From the repository root in a fresh environment, run

~~~sh
python -m pip install -e ".[dev,pyscf]"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python examples/26_transport_metric.py --predict-only > predictions.json
python examples/26_transport_metric.py --check-fci > metric.json
python examples/26_transport_metric.py --summary > summary.json
python -m pytest -q tests/test_frame_acquisition.py tests/test_frame_transport.py \
    tests/test_transport_features.py tests/test_transport_probes.py \
    tests/test_two_electron_frames.py tests/test_transport_metric.py
~~~

The [driver](../examples/26_transport_metric.py) reports losses indexed
by step, sign (minus first) and source. A false passes_error_screen
records the scientific result. A broken numerical check raises an
exception. The summary omits independent determinant FCI and reports
the compact regression quantities.

For a four-electron LiH stretch the next experiment should use
determinant-based cross-geometry overlap columns, inspect the state
boundary along the whole scan, and split calibration geometries from
the final probes. This would test the electron-count assumption that
all three current experiments share.
