# Supplemental LiH boundary check

After observing the passing dev18 interior results, freeze both
selected models and check the two ends of the 1.35–1.85 Å training
range separately. This is an exploratory stress test. It cannot
alter the primary decision. No new degrees, training or tuning.

Use fractional grid indices 0.555, 1.085, 1.615 and 2.145 on the
left and their reflections about index 20 on the right. The step
is ±0.006 Å. All 24 lengths must be distinct from one another and
the 365 earlier lengths rounded to nine decimal places. Neither
endpoint of any link is outside the fitted domain. Use the same
physical reference, coordinate convention, overlap agreement and
state-isolation checks. Report the worst of the same four relative
L1 errors on each side and on the pooled eight sources. Retain
the 0.05% comparison value and report individual errors as well.
