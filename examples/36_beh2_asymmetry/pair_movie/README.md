# Two excited states of BeH₂

The movie follows the local two-state model over **1.25 fs**. The initial Gaussian occupies one quasi-diabatic component, so both adiabatic channels already carry probability at launch. The upper adiabatic population in this pair rises from 1.56% to 54.55%. These are short-time populations in the chosen projected model. Additional states and couplings outside that approximation may change the dynamics.

Each map integrates the full three-coordinate packet along one axis. The top row shows half the H–H separation $u$ and transverse displacement $v$, summed over the asymmetric coordinate $a$. The bottom row shows $u$ and $a$, summed over $v$. The two channels share a logarithmic density scale from 0.001 to 100 Å⁻². For adiabatic cell weights $w_{sijk}$ the upper-row density is $\sum_k w_{sijk}/(\Delta u\Delta v)$ and the lower-row density is $\sum_j w_{sijk}/(\Delta u\Delta a)$. Neither row is a slice at zero displacement.

The white traces show the projection of the independently computed FCI crossing seam at $v=0$. The included seam.csv contains the seven nonnegative $a$ samples from the seam study. Reflection supplies negative $a$. Lines join samples through $|a|=0.24$ Å. This reference does not assume an exact crossing at every interpolated node of the dynamical model.

The in-view percentage is the smaller of the two displayed marginal masses, summed over both channels and rounded to two decimal places. It counts grid centers in the plot window before display thresholding. The curves use the entire grid. The coordinate plot shows the displacement of mean $u$ from its initial value and the signed means of $v$ and $a$. Faint curves indicate later samples. The movie has 101 frames at 10 fps, advancing 0.0125 fs per frame.

## Rebuild

From this directory, run the following after generating the reference pair trajectory. Adjust the input paths if you select a different output directory. NumPy, SciPy, Pillow and FFmpeg with libx264 are required. The Inter and DM Mono font folders and their licenses are shared with the adjacent movie directory. A local fonts directory also works.

~~~sh
python animate_pair.py --input ../outputs/pair_movie.npz --csv ../outputs/pair_main.csv
~~~

The CSV argument checks populations, time and coordinate traces independently of the plotted raster. The renderer validates normalization and agreement between the integrated rows. Add --stills-only for snapshots without FFmpeg.
