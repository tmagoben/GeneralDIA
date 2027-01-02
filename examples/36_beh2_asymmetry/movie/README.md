# BeH₂ ground-state motion in 3D

The MP4 and offline HTML follow the simulated ground-state nuclear packet at 201 times, 0 to 40 fs in steps of 0.2 fs. The movie plays at 12 frames per second. The calculations use the interpolated FCI/STO-3G potential for one singlet. There is no electronic population transfer in these views.

## Read the animation

- The horizontal coordinate u is half the hydrogen separation. The transverse coordinate v measures bending. The longitudinal coordinate a moves the hydrogen midpoint relative to Be and permits unequal Be–H bonds. All three are in Å. The displays scale the axes independently.
- The amber core and translucent cyan shell enclose approximately 50% and 90% of the same packet. Each frame ranks uniform-grid probabilities in descending order. The two thresholds are the first values at which cumulative mass reaches each target. The maximum discrete excess is 0.085 percentage points or less. Surface interpolation introduces further visual approximation. Lighting, shading and opacity convey shape.
- The movie raycasts the frontmost trilinearly interpolated crossing at each threshold and shades it with interpolated finite-difference normals. The floor projects the density onto the u,v plane. The two maps sum out a and v, respectively, and divide by the displayed cell area. They share a fixed logarithmic scale of 0.01 to 100 Å⁻². The rectangular view contains at least 99.96% of the probability at every saved time.
- The centroid cartoon puts Be at the origin. Hydrogen coordinates in that sketch are (mean a ± mean u, mean v). The charts show full-grid averages of the two instantaneous lengths √[(a ± u)² + v²]. Averaging the distances and measuring the centroid sketch give slightly different values.
- Drag in the HTML view to rotate both triangulated surfaces. The two plane buttons change viewing direction. Click a chart to inspect a time, choose another wave packet observable, or export the full simulation CSV. Purity and return probability use the propagated wavefunction and are read from the record. The HTML embeds all 402 meshes, fonts, measurements and controls.

## Reproduce

After running the main dynamics, start in this movie directory. The native Python path requires NumPy, SciPy and Pillow. FFmpeg with libx264 must be available for MP4 output.

~~~sh
python animate.py --input ../outputs/packet.npz --output BeH2-dev24.mp4 --frames 0 55 105 177 200
~~~

Add **--stills-only** to render selected PNGs without FFmpeg. A compiled ray sampler is optional. The portable SciPy path samples the same rays. The following Linux commands reproduce the accelerated path used to render the reference.

~~~sh
g++ -std=c++17 -O3 -shared -fPIC rays.cpp -o rays.so
python animate.py --accelerator ./rays.so --frames 0 55 105 177 200
~~~

To rebuild the independent HTML viewer, install VTK for Python. Version 9.3.1 was used for this export. The geometry extraction uses Flying Edges on the three-dimensional grid, without an OpenGL context. Positions and normals use signed 16-bit coordinates. The browser handles depth testing and shading in software.

~~~sh
python -m pip install "vtk>=9.3,<10"
python viewer.py --input ../outputs/packet.npz --csv ../outputs/main.csv
~~~

Both renderers read arrays time, u, v, a and weights. The weights array contains integrated cell probabilities in (time, u, v, a) order. The viewer builder verifies the coordinates, mean distances, distance difference and times against the CSV before exporting. The supplied fonts retain their license texts under fonts.
