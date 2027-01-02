# Frozen H₃⁺ comparison protocol

This local plan precedes the dev14 electronic evaluations. It follows the
[dev13 exploratory sweep](DEV13_H3PLUS_SPARSE.md). In the old 6-31G
three-state data, the nine-landmark projection-loss MAE was 6.44e-8
pooled and 1.10e-7 on enclosing loops alone. This motivates the
family-specific test below.

## Primary comparison

- Keep the 219 training frames in dev11 order, both bases (STO-3G and
  6-31G), both state counts (3 and 6), the three original references,
  operator regressions and all dev13 physical and retention thresholds.
- Use exactly indices 0, 1, 2, 11, 14, 72, 107, 110, 217 and a second
  design appending 157, 122. Compare each to the same dense fit.
  Evaluate no other landmark counts. Keep the rank cutoff at 1e-10
  relative to the largest eigenvalue and the coverage floor at 0.15.
- Use 28 edges on each of three corrugated loops and three displaced
  figure eights. Preserve the closing edge and both directions.
  Compute the original pooled comparison and repeat it within each
  family. Require all three comparisons in all four basis and state
  combinations for a general recommendation on these paths.
- Within a comparison require the sparse worst relative vector error
  to be at most the dense worst plus 0.0001, mean absolute projection-loss
  error at most 1e-7 and maximum polar eigenangle error at most 0.002 rad.
  Use the same paths, anchors and directions for each model. Require valid
  physical references, dense predictions and corresponding sparse
  predictions. A negative retention result is a reportable finding.
- Compare determinant-FCI target components at 1e-7 e·bohr tolerance.
  The independent solver checks the vectors only. Both solvers share AO
  integrals. No fitting or threshold changes follow inspection of scores.

## Geometry and secondary checks

At 112 vertices use $t_j=0.243+2\pi j/112$ with $j=0,\ldots,111$.
For $(b,\phi)=(0.859,0.31),(0.873,-0.73),(0.891,1.29)$ set
$R=b+0.004\cos(2t+\phi)$ and $z=x+iy$ in the same labeled E modes as
dev13. Distances are in angstroms, angles in radians.

$$
z_{\mathrm{corrugated}}=(0.048+0.008\cos(3t+0.27))e^{i(t+\phi)},\qquad
z_{\mathrm{figure8}}=(0.048+0.020\sin t+0.013i\sin(2t))e^{i\phi}.
$$

Check the windings from the actual bond lengths on every mesh. Require
+1 and 0 respectively, with Berry-phase magnitudes π and 0 for each
excited line. Reject duplicates including proton permutations and matches
to dev10–13 training or validation shapes using sorted bonds at nine
decimal places. Pin the ordered training and finest test bond lengths
to the hashes in example 24, rounding to units of 1e-8 Å before hashing.

Take every fourth vertex for the primary test. Every second vertex and
all vertices give 56 and 112 edges. These are correlated diagnostics.
They cannot reverse a primary decision. Report the largest paired change
in relative optical error at matching path, reference and direction.
To check whether smaller steps merely shrink the signal, divide the
projection-loss MAE by the mean physical deficit on the same edges.
Neither diagnostic changes the acceptance thresholds.
