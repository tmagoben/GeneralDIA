# LiH diagnostic after the first dev17 result

The [primary protocol](DEV17_PROTOCOL.md) missed its 0.05% benchmark
in both bases. This follow-up was chosen after seeing that result.
It leaves the original evaluation unchanged. The following comparisons
were fixed before computing the new reference labels.

Use 12 new source lengths 1.35 + 0.0125 (1.67 + 3j) Å for j = 0,…,11
and both signs of 0.006 Å. Reject any overlap with the primary study.
Use K = 4 and the original midpoint convention, training set, anchor
and degree-five Hamiltonian. Compare all combinations of

- The original adaptive measurements or all 820 training pairs.
- A degree-five or degree-nine polynomial fit of the frame coordinates.

Hold the Hamiltonian and source states fixed. Report relative L1
errors for both the derivative and finite predictions of the ground
state and the mean over the root 3–4 pair. Label any improvement
as local to this diagnostic. Do not use the new data to select the
primary model, alter the pass criterion or refit the warning score.
