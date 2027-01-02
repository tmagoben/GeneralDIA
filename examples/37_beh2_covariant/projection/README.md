# Measuring the terminal BeH₂ wave packet

Near a conical intersection, the adiabatic projector has sharp spatial structure even when the wavefunction in a smooth electronic frame has converged. This calculation holds each propagated endpoint fixed and changes the numerical integration of the upper-state projector. The propagation grid, number of electronic channels and preparation are separate controls.

![Displaced minus centered population with two quadrature rules](refinement.png)

At 1.25 fs the four-channel displaced packet has **54.6083%** in rank 3. The centered packet at the same initial mean energy has **54.8512%**. Their native difference of +0.0160 percentage points changes to **−0.2429 percentage points** under refinement. The largest change in this difference across the final two resolutions and both sampling rules is 0.00060 percentage points. Changing the propagation grid from 42 × 48 × 48 to 28 × 32 × 32 intervals changes the refined difference by 0.00013 percentage points.

For the displaced launch, removing rank 0 changes the refined upper population by 0.00027 percentage points. Removing both lower ranks changes it by 0.00298 percentage points. Omitting the four-channel metric correction raises it by 0.03398 percentage points. These comparisons use the same launch momentum. The phase-space preparation and electronic model both affect the result.

## Replay

Run these commands from this directory with the dynamics dependencies installed.

~~~sh
python audit.py
python refine.py --folder ../outputs --links ../data
python refine.py --dev24
python audit.py --folder outputs --history ../outputs --save
~~~

The first command checks the saved table and compares a synthetic example against explicit sine matrices and pointwise eigensolutions. For the other commands, first generate the endpoints with the parent example. The input files are **endpoint_NAME.npz**, with the native interior axes **u**, **v**, **a** in Å and complex **state** in that order with channels last. The default reference directory is the sibling example **36_beh2_asymmetry**. Pass **--base DIR** if the dev24 **data/pair.npz** is under another directory. The **--links** directory supplies **links3.npz** plus **links2.npz** for coarse cases. To process a subset append **--include main pair matched** to the refinement command. The scripts create **outputs/populations.csv** and **outputs/audit.json**. The checked-in results are in **results**.

Each endpoint is in its reference gauge. Undo any geometry-dependent electronic rotation before the sine transform. The first channels, where present, are individual electronic eigenstates of ranks 0 and 1. Their populations come directly from the native discrete norms. An absent rank contributes zero to the simulated norm. The last two amplitudes are in the smooth two-state chart of the dev24 reference, in odd then even bend parity. Only the relative sign between the two entire reference vectors can be corrected automatically.

The optional **--dev24** command reads the older **endpoint_main.npz** and **endpoint_matched.npz** under **BASE/outputs** and writes **dev24.csv** alongside the new table. Generate those legacy endpoints first using the dev24 pair script. Their channel axis moves from first to last, and the native interior axes are recovered from the known 42 × 48 × 48 interval grid. They use the fitted projector throughout. The audit includes these rows when the file exists.

After installing Matplotlib, run **python plot.py --folder outputs** to rebuild **refinement.png** from the main and centered cases. The first point uses the direct native matrices. The other points use the common dev24 projector at increasing quadrature resolution. The native-to-refined step also includes a small interpolation change, tabulated separately.

## Projection

Write the real symmetric pair Hamiltonian as

$$
H=\bar E I+
\begin{pmatrix}d&w\\w&-d\end{pmatrix},
\qquad r=\sqrt{d^2+w^2}.
$$

The projector uses the bare electronic Hamiltonian, with the kinetic correction excluded. For the smooth pair amplitudes $x,y$ and their total weight $M$, the electronic populations in ascending local energy order are

$$
P_3=\tfrac12 M+\int
\left[\frac{d}{2r}(|x|^2-|y|^2)+\frac{w}{r}\operatorname{Re}(x^*y)\right]\,dq,
\qquad P_2=M-P_3 .
$$

These are absolute populations. The sum includes any weight transferred to the first two ranks. A node with an unresolved degeneracy triggers an error. The fitted projector uses quintic tensor splines of $d,w$ followed by normalization, with the off-diagonal odd under $v\mapsto-v$ and both terms even under $a\mapsto-a$. The alternate **dev25** row fits the denser direct electronic grid in the same chart to test sensitivity to the interpolant.

A source sine expansion on $n$ intervals has modes through $n-1$. Each quadratic term in the integrand therefore has a finite cosine expansion through $2(n-1)$ in that coordinate. We evaluate the zero-padded pair amplitudes at midpoints, use a cosine transform to obtain these exact moment coefficients, and contract them with the corresponding discrete cosine moments of the projector at each measurement resolution. This is algebraically equivalent to interpolating both amplitudes anew at every target node. It allows many endpoints to share a single projector transform. The amplitudes carry the discrete quadrature normalization. The code checks that resampling preserves the pair norm.

## Reading the tables

- **source_u**, **source_v**, **source_a** count propagation intervals. **nu**, **nv**, **na** count measurement intervals. The interior rule includes the zero-bend plane and omits the walls, where the sine amplitudes vanish. The midpoint rule offsets all three coordinates by half a cell and avoids the zero-bend plane.
- **p_upper_direct** uses the propagation nodes and direct electronic matrices. **p_upper_native** uses the same nodes and the dev24 interpolant. **max_fit_error_eV** is the largest absolute discrepancy in $d$ or $w$ over all interior nodes, including low-density regions.
- **p_lower** and **p_upper** are the integrated ranks 2 and 3. The summary reports the dev24 midpoint value on 672 × 768 × 128 intervals. **placement_abs** changes to the interior rule at that resolution. **transverse_abs** uses 448 × 512 transverse intervals instead. **axial_abs** switches between 96 and 128 axial intervals at 336 × 384. **interpolant_abs** switches electronic fits at 336 × 384 × 128 midpoints.
- Each contrast is the left case minus the right case in $P_3$. Its mesh sensitivity repeats the difference on common quadratures at the two finest resolutions with both placements. These are observed numerical changes, without a rigorous error bound on propagation, electronic truncation or molecular accuracy.
