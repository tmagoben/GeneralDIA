# BeH₂ nuclear probability current

Place the dev23 `flow.npz` next to `animate_currents.py`, or pass its path with `--input`. The renderer uses Python 3.10+, NumPy, SciPy, Pillow, and the included fonts. Video export also uses FFmpeg with libx264.

```bash
python animate_currents.py --input ../outputs/flow.npz --csv ../results/flow.csv --output BeH2-dev23.mp4
```

This writes 201 frames at 12 fps and four numbered PNGs at launch, peak net flux, maximum upper-state population and the final time. Each frame advances the simulation by 0.025 fs. Use `--stills-only --frames 0 71 146 200` for PNGs alone. Add `--csv flow.csv` to check all three electronic populations against the simulation record.

## Reading the movie

- The horizontal coordinate *u* measures half the H–H distance. The vertical coordinate *v* measures transverse displacement. Both use Å. The diamond marks the crossing of the two excited singlets at *u* ≈ 1.821 Å, *v* = 0.
- The main image sums all three channel densities. The two smaller maps show the lower and upper excited channels separately. All maps use fixed logarithmic scales from 0.01 to 100 Å⁻² with a thin contour at each interior power of ten. The fraction in view is the total probability in the plotted rectangle, including values below the display threshold.
- Each arrow shows the total probability current **J** at one grid point. The display samples every 0.06 Å in both directions. Arrow length in pixels equals 26 × log(1 + |**J**| / J₀) / log(1 + Jmax / J₀), where J₀ = 0.005 Å⁻¹ fs⁻¹ and Jmax is the largest magnitude over the entire record. Arrows shorter than 5 pixels, in regions below 0.01 Å⁻², or directly under the crossing marker are omitted. They show instantaneous flow direction, without tracing individual nuclei.
- The dashed line at *u* = 1.825 Å separates the two grid columns nearest the crossing. “Beyond cut” measures the instantaneous probability to its right. “Net flux” is the rate of change of that probability in fs⁻¹. The flux follows the discrete continuity equation. A positive value means net motion toward larger *u*.
- Each population, the probability beyond the cut, and the flux refer to the full computational grid. The ground-state population is in parts per million. The renderer checks normalization, the time integral of the supplied flux against changes in the probability beyond the cut, and the spatial integrals of the resampled maps.

## Archive layout

Each coordinate is a one-dimensional array. `u` and `v` are in Å and `time` is in fs. `density[time, channel, u, v]` gives probability per Å² for the ground, lower excited, and upper excited channels, in that order. `ju[time, u, v]` and `jv[time, u, v]` give the total current components in Å⁻¹ fs⁻¹. `flux[time]` is the signed net flux through the specified cut, in fs⁻¹.

## Interactive offline viewer

Open `BeH2-dev23.html` in a modern browser. The file embeds all maps, time series, controls, and fonts. Click on a graph or drag the timeline to inspect a specific time. The phase slider only controls the mirror pair traces. The original single-launch map and its time series remain independent of this slider.

Rebuild the viewer from the reference MP4, `flow.csv`, and `interference1.csv` using the command below. Keep `viewer.html.in` and the fonts alongside `build_viewer.py`. Set the data directory to the folder with both CSVs. The MP4 must use the supplied 1080p layout. The builder crops the 800 × 700 current map from each frame and encodes it with Pillow's WebP support. Chart values come directly from the CSVs.

```bash
python build_viewer.py --data ../results
```

The viewer uses mean energies for the reference launch and mirror pair from the original simulations. Its phase control uses reflection symmetry and the measured real overlap of the two input packets. The builder verifies the mixture identity for every sample of each selectable pair observable. To run the optional browser checks, install Playwright for Python and run `python check_viewer.py /path/to/chrome` from the viewer directory.
