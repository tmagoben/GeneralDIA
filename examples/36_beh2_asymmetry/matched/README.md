# Equal-energy mirror packets on the BeH₂ plane

The incoming relative phase can change either the electronic population or the direction of nuclear motion. At 5 fs the in-phase and opposite-phase packets populate the upper channel by **26.21% and 15.63%** at the same mean energy. The +90° and −90° packets both give **21.10%** but their mean transverse displacements have opposite signs.

![Phase dependence of transfer and directional probability](BeH2-dev24-matched.png)

These calculations retain the equal-bond plane and the three coupled even–even singlets of dev22. The signed bend distinguishes two orientations related by reflection. The reported asymmetry concerns these coordinates, with no assignment to chemical product channels. The adjustable phase is imposed at launch. Electronic transport remains unchanged.

## What is matched?

Use the dev23 mirror packets $A_p$ and $B_p$ on the lower excited sheet, centered at $(u,v)=(1.60,\pm0.14)$ Å. The density widths are 0.040 Å along $u$ and 0.055 Å along $v$. Both packets have the same longitudinal phase gradient, with the original taper between 1.76 and 1.82 Å. Their real overlap $S=0.039176844$ enters the normalization,

$$
\Psi_{\phi,p}=\frac{A_p+e^{i\phi}B_p}{\sqrt{2(1+S\cos\phi)}}.
$$

For **each phase and each grid**, solve the scalar equation

$$
\langle\Psi_{\phi,p}|H|\Psi_{\phi,p}\rangle = 11.640771608847684\ \mathrm{eV}.
$$

This target is the dev23 fine-grid incoherent mixture energy at $p=18$ atomic units, relative to the same ground-state reference. Brent's method searches $16\le p\le20$ using the entire discrete Hamiltonian, including the exterior-state metric correction. A separate Hamiltonian application checks the result and gives $\sigma_E=\|(H-\langle H\rangle)\Psi\|$. For the equal-weight mixture, reflection makes the energy distribution of either arm identical to that of the mixture.

At fixed momentum, the normalized sum and difference of the two arms are orthogonal reflection eigenstates. The weight of the sum is

$$
w_\phi=\frac{(1+S)(1+\cos\phi)}{2(1+S\cos\phi)}.
$$

For every reflection-even observable, including the Hamiltonian and the integrated upper population $P_2$, its expectation is $w_\phi O_0+(1-w_\phi)O_\pi$ **at the same momentum**. This identity gives the dashed control curve in the figure from the archived dev23 endpoint traces. The matched runs require separate propagations because the selected momentum varies.

## Fine-grid results

| Phase | Momentum (a.u.) | Energy width (eV) | Peak upper | Peak time (fs) | Upper at 5 fs |
|---|---:|---:|---:|---:|---:|
| 0° | 18.16607 | 0.94176 | 27.24% | 3.750 | 26.21% |
| 30° | 18.14464 | 0.94069 | 26.68% | 3.675 | 25.55% |
| 60° | 18.08482 | 0.93769 | 25.17% | 3.475 | 23.70% |
| 90° | 18.00000 | 0.93330 | 23.22% | 3.275 | 21.10% |
| 120° | 17.91136 | 0.92857 | 21.38% | 3.100 | 18.41% |
| 150° | 17.84390 | 0.92487 | 20.09% | 3.000 | 16.38% |
| 180° | 17.81864 | 0.92347 | 19.63% | 2.950 | 15.63% |
| −90° | 18.00000 | 0.93330 | 23.22% | 3.275 | 21.10% |
| Mixture | 18.00000 | 0.93330 | 23.22% | 3.275 | 21.10% |

At fixed momentum in dev23, the endpoint energies differed by 0.04632 eV. Here the final population spread changes from 9.715 to 10.586 percentage points after energy matching. The spread survives eliminating the difference in mean energies. The 0° and 180° preparations still differ in longitudinal momentum, energy width, parity content and initial spatial interference. This comparison alone cannot assign the entire change to the relative phase at a common momentum.

## A directional control with identical initial density

Choose $Q=\operatorname{sgn}(v)$ and $D=P(v>0)-P(v<0)$. The central row contributes zero. Under reflection $Q$ is odd and $A_p$ and $B_p$ exchange, so $\langle A_p(t)|Q|B_p(t)\rangle$ is imaginary. Hence

$$
D_\phi(t)=-\frac{\sin\phi}{1+S\cos\phi}
\operatorname{Im}\langle A_p(t)|Q|B_p(t)\rangle.
$$

At $\phi=\pm\pi/2$ the initial spatial density equals that of the mixture because the arms start with the same local phase. The three preparations have the same longitudinal momentum and the same energy distribution. Every energy projector commutes with reflection, so the interference term for each projector vanishes at both phases. The two coherent launches have opposite transverse phase gradients. Direct propagation gives the following observations at 5 fs.

| Preparation | $P_2$ | $\langle v\rangle$ (Å) | $D$ | Upper contribution to $D$ |
|---|---:|---:|---:|---:|
| +90° | 21.10% | −0.01894 | −0.19623 | −0.11219 |
| 50:50 mixture | 21.10% | 0 | 0 | 0 |
| −90° | 21.10% | +0.01894 | +0.19623 | +0.11219 |

The last column is the unconditioned difference of probabilities on the upper sheet at positive and negative bend. The two maps show upper-sheet density on a common logarithmic scale. Their windows contain more than 99.8% of that sheet’s probability. All numerical totals refer to the full computational box.

## Numerical checks

On the 0.01 Å mesh all nine preparations remain below the $10^{-5}$ probability threshold within the outer 0.08 Å strips through 5 fs. The largest recorded edge mass there is $9.37\times10^{-6}$. On the 0.02 Å mesh, 120°, 150° and 180° first exceed the threshold at 5.000, 4.975 and 4.950 fs respectively. The half-step repeat of 180° also warns at 4.950 fs. Every peak occurs before 4 fs. Use the finer grid for the 5 fs comparison and retain the near-wall caveat, especially around 180°.

The two spatial grids differ by at most 0.133 percentage points in $P_2$ and 0.107 percentage points in signed asymmetry over the recorded times. Halving the fourth-order integration step on the coarse grid for the two endpoint phases changes the upper population by at most $1.67\times 10^{-9}$ in probability. These checks test discretization within the same restricted electronic model and observation window.

Across all 20 trajectories the maximum initial mismatch computed from the propagated state is below $8\times10^{-15}$ eV, the energy drift is below $4.2\times10^{-9}$ eV and the norm error is below $6.8\times10^{-12}$. The audit checks complementary downstream symmetry nodes for the two endpoint phases, duplication of the dev23 reference mixture, energy matching by parity projection and full Hamiltonian action, equivalence of reflected even observables and reversal of odd observables at ±90°, and the integrated upper probabilities of both density maps.

## Reproduction

From this directory, verify the stored traces with NumPy. Matplotlib adds the plot.

~~~sh
python audit.py
python plot.py
~~~

For a new calculation, use Python 3.10+, NumPy, SciPy and the dev22 run.py with its two data grids and dependencies. The base defaults to example 34 in the repository or a standalone launch folder immediately above this directory. Supply --base DIR to select a different copy. The following commands keep the stored data intact.

~~~sh
python prepare.py --workers 2
python audit.py --folder outputs --save
python plot.py --folder outputs --out outputs/matched.png
~~~

The input dev23_fixed.csv contains five columns from the fine-grid dev23 interference1.csv. The results directory has one trace per launch, launches.csv with energy and normalization checks, summary.csv with peak and boundary diagnostics, and checks.json with the convergence comparisons. In the trace names, grid1 denotes 0.01 Å and grid2 denotes 0.02 Å. The suffix half denotes 0.0125 fs steps, still sampled every 0.025 fs. Both NPZ files contain the upper density at 5 fs in Å⁻² with axes ordered $(u,v)$.
