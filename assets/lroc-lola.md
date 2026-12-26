# Lunar data

The two lunar maps in this directory are derived from
[NASA's CGI Moon Kit](https://svs.gsfc.nasa.gov/4720/) by Ernie Wright, NASA's Scientific
Visualization Studio. Lunar Reconnaissance Orbiter: LROC (NASA/GSFC/Arizona State University)
and LOLA (NASA/GSFC/MIT).

- [lroc-orbit.png](lroc-orbit.png): grayscale reflectance from the 16K colour mosaic (read as sRGB).
- [lola-orbit.png](lola-orbit.png): tangent normals from residual LOLA height at 64 samples per degree
  (read as linear data). These affect shading only; the mesh determines visibility.

Both maps are lossless 512 × 512 crops at top-left offset (2304, 1152) of the original
4,096 × 3,840 tiles (which concentrate samples between 18°–102° E and 10°–78° N),
preserving their 8-bit grayscale and 8-bit RGB formats.
They are pre-generated and committed from `lroc_color_poles_16k.tif` and `ldem_64_uint.tif`
in [the Moon Kit](https://svs.gsfc.nasa.gov/vis/a000000/a004700/a004720/), and are used by
the Linux Scene3D transport resolution check (`tools/transport/stock.blood`).
