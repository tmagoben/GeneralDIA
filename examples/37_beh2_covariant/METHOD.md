# Electronic frames and the nuclear Hamiltonian

The calculation keeps the dev24 orientation, box, energy zero and displaced packet. With the H–H axis along $z$, Be at the origin of the relative coordinates and the molecule in the $xz$ plane, the H sites lie at $(v,0,a\pm u)$. Remove the center of mass before computing electronic overlaps. Here $u$ is half the H–H separation, $v$ bends the molecule and $a$ changes the two bond lengths unequally. The lengths are $R_\pm=\sqrt{(u\pm a)^2+v^2}$. In atomic units

$$
\mu_u=2m_{\rm H},\qquad
\mu_v=\mu_a=\frac{2m_{\rm H}m_{\rm Be}}{2m_{\rm H}+m_{\rm Be}}.
$$

Use the [dev24 center-of-mass geometries and solver](../36_beh2_asymmetry/build_volume.py) and six electrons in seven STO-3G spatial orbitals. At each node solve five singlets even under $y\mapsto-y$. Ranks 0 through 3 are retained in the main run. Rank 4 checks separation from the next root. The reference energy is $-15.595246751245046$ hartree. This is a constrained three-coordinate model with a fixed H–H direction. It excludes overall rotation, the second bending direction, other symmetry sectors, spin–orbit coupling and basis-set convergence.

## Local electronic transport

At each geometry $i$, write the retained orthonormal electronic columns as $\Phi_i$ and the complex nuclear amplitudes as $z_i$. Choose the signs of ranks 0 and 1 by their diagonal reference overlaps. Rotate the crossing pair by the polar factor of its overlap with the pair at $(1.80,0,0)$ Å, ordered odd and even under $x$ reflection. This last choice defines a smooth preparation and readout chart. No derivative of a crossing eigenvector is needed.

Compute each neighbor overlap $S_{ij}=\Phi_i^T\Phi_j$ in the underlying electronic Hilbert space. A direct dot product of CI coefficients would omit the motion of the orbital basis. For orbital cross overlap $M=C_i^T S_{\rm AO}^{ij} C_j$, form the three-electron minors $D_{AB}=\det M_{A,B}$ and evaluate $\langle B_i,D B_j D^T\rangle_F$ for each pair of alpha–beta CI matrices. Store only the sector $v,a\geq0$. The signed reflection matrices in this convention are $X=\mathrm{diag}(1,-1,-1,1)$ and $Z=\mathrm{diag}(1,-1,1,1)$. Reverse an edge's endpoints when reflecting along its own direction.

For a forward link $S_{i,i+1}=L\Sigma R^T$, let $U_{i,i+1}=LR^T$. On each coordinate line set $Q_0=I$ and $Q_{i+1}=Q_i U_{i,i+1}$. With $F_d$ the orthonormal type-I sine transform on that line, the kinetic operator and external-state correction are

$$
T_d=Q_d^T F_d^T\,\mathrm{diag}\left(\frac{(n\pi/L_d)^2}{2\mu_d}\right)F_d Q_d,
$$

$$
G_{d,i}=\frac{(I-S_{i-1,i}^T S_{i-1,i})+(I-S_{i,i+1}S_{i,i+1}^T)}
 {4\mu_d(\Delta q_d)^2}.
$$

Lengths in these expressions are in bohr. $G$ estimates the kinetic contribution of derivatives pointing outside the retained space. It is positive semidefinite for contractive links. It contributes to the local potential and cannot populate a missing channel. The finite-spacing estimate is recomputed when the retained space changes. Thus adding rank 1 or 0 changes both the connection and the space represented by $G$.

The evolution is $i\dot z=(\sum_d T_d+W)z$ with $W=h+\sum_d G_d$. Exponentiate $W$ pointwise and each $T_d$ in its own line frame. A symmetric substep follows $W/2,u/2,v/2,a,v/2,u/2,W/2$, where each symbol specifies the corresponding evolution over the stated fraction of a time step. Compose three substeps with weights $c,1-2c,c$ and $c=1/(2-2^{1/3})$. The solver never renormalizes during propagation.

For any independent real orthogonal matrices $O_i$, the transformed data are

$$
h_i'=O_i^T h_i O_i,\quad S_{ij}'=O_i^T S_{ij} O_j,\quad z_i'=O_i^T z_i.
$$

The polar factors transform in the same way as the links. On a line $Q'_i=O_0^T Q_i O_i$, so the constant rotation at its origin cancels from $T_d$. Both $G_i$ and the electronic projectors transform by conjugation. This gives covariance under real orthogonal frame changes. The implementation takes real electronic inputs and complex nuclear amplitudes. Arbitrary complex unitary frames would require an extension.

## Launch and readout

The Dirichlet box spans $[1.38,2.22]\times[-0.48,0.48]^2$ Å. Use $42\times48\times48$ intervals at 0.02 Å or $28\times32\times32$ at 0.03 Å. The full signed fine grid has 41 × 47 × 47 interior sites. The archived positive-sector grids contain 26,875 and 8,381 geometries respectively. The fourth-order step is 0.0125 fs, with 101 samples including both ends. Half-step controls take two steps per sample.

Populate the first reference-aligned member of the crossing pair. The initial amplitude is proportional to

$$
\exp\left[-\sum_d\frac{(q_d-\bar q_d)^2}{4\sigma_d^2}
 +i p_u (u-\bar u)/a_0\right],
$$

where $\bar q=(1.675,0.020,0.080)$ Å, $\sigma=(0.043,0.048,0.045)$ Å, $p_u=24$ in atomic units and $a_0$ converts Å to bohr. Normalize using the discrete quadrature. The adiabatic populations use the spectral projectors of the **bare** electronic matrix $h$. In every trajectory CSV, omitted ranks have zero entries, and metric_eV is the expectation of the calculated correction even in runs where it is switched off. The frozen identity links give $G=0$. The edge diagnostic sums cells within 0.06 Å of any wall.

For a fixed prepared packet, changing the Hamiltonian changes its mean energy. The displaced equal_energy control matches the original dev24 mean, while matched sets the axial center to zero and matches the dev25 displaced mean. Both solve for positive $p_u$ using the full discrete Hamiltonian. Matching one moment still allows differences in momentum, energy variance and electronic character.
