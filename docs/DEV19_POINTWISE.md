# Dev19 supplementary pointwise check

The regional targets passed, while the selected models exceeded 0.05%
at individual lengths. The main comparison also suggested better
pointwise results for certain larger spline models. This second design
comes after inspecting those results and before generating any of its
new reference labels. It leaves the primary selection and pass criteria
unchanged. This check asks whether the pointwise differences repeat.

- Keep the existing training data, four-state target, two source blocks,
  two estimators, 0.006 Å step and landmark order. Include the preferred
  regional global fit per basis as a reference.
- In STO-3G compare seven landmarks at global degrees 7 and 9 and a
  quintic spline on five intervals. In 6-31G compare 13 landmarks with
  global degree 13 versus quintic splines on nine intervals, and 14
  landmarks with global degree 15 versus cubic splines on 13 intervals.
  These pairs use equal feature counts. The 14-landmark cubic had the
  smallest peak in the original 6-31G grid.
- Use 12 equal-spaced indices from 0.4801 to 2.5001 on the short side,
  32 from 2.7197 to 37.2803 in the interior, and 12 reflected indices
  on the long side. Require all 168 lengths distinct from each other,
  the previous 509 and the training scoring centers to nine decimals.
  Keep the same physical reference and validation checks. Compare the
  largest individual relative error across all 56 sources, both methods
  and both blocks with 0.05%, separately from the earlier regional loss.
- Also sample 4,097 evenly spaced sources from 1.356 to 1.844 Å using
  the approximate training proxy only. Record the worst disagreement
  and its location as a check for peaks between physical probes. Do
  not treat proxy agreement as an independent accuracy guarantee.
- Freeze predictions for both bases before computing the new labels.
  Report every variant without further tuning or replacing the primary
  choices. Nearby samples on a smooth stretch are highly correlated.
