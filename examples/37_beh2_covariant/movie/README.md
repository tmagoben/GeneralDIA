# BeH₂ at an excited-state crossing

The cyan and amber volumes show the nuclear density on adiabatic states 2 and 3. The four y-even singlets are numbered from 0 in order of electronic energy. The launch occupies a single quasi-diabatic component, which has weight on both crossing states. The two lower-energy states have much smaller populations, shown in parts per million with a separate vertical scale for each trace. These are predictions for a short propagation in a projected electronic model.

## How to read the views

The two H atoms are at $(a-u,v)$ and $(a+u,v)$ in the molecular plane relative to Be. The two axes in the base plane are half the H–H distance $u$ and the longitudinal shift $a$ of the H midpoint. The vertical coordinate $v$ is its transverse displacement. The axes have independent display scales. Each pair of panels uses identical scales and viewpoint.

If $w_{sijk}$ is a cell probability in state $s$ on the $(u,v,a)$ grid, the full-grid population and plotted density are

$$
P_s = \sum_{ijk} w_{sijk}, \qquad
\rho_{sijk}=\frac{w_{sijk}}{\Delta u\,\Delta v\,\Delta a}.
$$

Both panels use fixed contours at 2 Å⁻³ (translucent) and 45 Å⁻³ (solid). A missing core means the peak lies below 45 Å⁻³. The volumes include all disconnected components at each level. Use the population traces to measure transfer. Enclosed volumes alone do not specify probabilities.

The movie floor shows the marginal $\sum_j w_{sijk}/(\Delta u\,\Delta a)$ on a shared log scale. Its opacity follows $\log(1+2m)/\log(81)$ up to a display cap, where $m$ is the marginal in Å⁻². The movie uses trilinear interpolation in space and one frame per saved time. There are 101 frames spaced by 0.0125 fs, played at 8 frames per second.

The white dashes mark independent reference FCI crossings at $v=0$. The seven positive-side samples, including zero, in `seam.csv` come from the dev24 seam study. H exchange supplies points at negative $a$. The overlay joins samples out to $|a|=0.24$ Å and remains visible through both volumes. The reference curve can differ from the grid model’s crossing locus.

## Rebuild

Run these commands in this directory after generating the main trajectory. Both renderers read `../outputs/packet.npz` and `../outputs/main.csv`. Override those paths with `--input` and `--csv`. Both check the sum of cell probabilities against the trajectory populations.

Python needs NumPy, SciPy and Pillow. The MP4 export requires FFmpeg with libx264. The optional HTML export also needs VTK. Bundled fonts include their licenses.

```sh
python animate.py --output BeH2-dev25.mp4
python viewer.py --output BeH2-dev25.html
```

For faster movie export, compile the optional C++ ray sampler on Linux. The default SciPy sampler works without a compiler.

```sh
c++ -std=c++17 -O3 -shared -fPIC rays.cpp -o rays.so
python animate.py --accelerator ./rays.so --output BeH2-dev25.mp4
```

Add `--stills-only --frames 0 50 100` to the movie command to generate only PNG snapshots. The HTML viewer embeds the 3D contour meshes and the trajectory table. Open it locally, rotate either panel to change both views, or select a plane to compare projections. Click a population trace to set the time. Export data saves the trajectory table as CSV.
