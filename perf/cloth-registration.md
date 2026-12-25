# How often does a decal stay attached on a new shot?

On the six final clips, **354 of 1,641 visible point samples (21.6%)**
were within 3 source pixels. The previous fitter got 307 (18.7%).
Most failures were missing predictions. This is still a poor fit for small
subjects moving past a different background.

## What changed

`bloodshot drape --input` starts with the same full-frame AllTracker and
Depth Anything observations as `5b35bea`. A few points following another
object can stretch the print across the screen. If an edge is longer than
four times its axis's median pitch plus two pixels, or the pitch falls
below half a pixel, try fitting the dominant affine motion and smoothing
only the residuals with a robust bending penalty. Fit confidence falls at
disagreeing points. Repaired poses need mean support of at least 2/3 and
at least 0.4 in each quadrant. A pose still violating the pitch limit
is hidden. This heuristic can reject legitimate strong foreshortening.

If fine detail correlation falls below 0.15, a second check accepts scores
of at least 0.06 only with high support (0.85), quadrant coverage, and
mean regional correlation of at least 0.30. The latter gives equal votes
to 36 tiles with a contrast floor. Both checks use the original reference
and run again after temporal stabilization. No per-shot parameters, shapes,
keyframes after frame zero, external mattes or label inputs.

## Protocol and results

Use the [TAP-Vid DAVIS release](https://storage.googleapis.com/dm-tapnet/tapvid_davis.zip).
The rectangles in `scripts/bench-drape.py` were chosen on unmarked
first-frame RGB thumbnails before scoring each set. Take up to 48 frames
per clip. Score only annotations visible at frame zero inside the actual
inset 17×17 lattice. Omit the reference itself. At each subsequent frame,
use the frontmost TL–BR material projection, in source pixels. Missing,
out-of-frame and self-hidden projections of visible points count as misses.
A return on a hidden point counts as leakage. The measure is geometric:
it assumes a printed material point and `pin.loss: hide`. It does not
measure shading, alpha, or the fraction of a decal that looks right.

These are correlated observations of sparse annotated trajectories,
not independent trials or the standard TAP-Vid metric. Rectangles can
include more than one object. This tests the actual placement someone
might make; it does not tell the solver which object they meant.

| Set | Within 3 px / visible | Missed | Returned >12 px off | Returned on hidden |
|---|---:|---:|---:|---:|
| Development, 5 | 134 → 141 / 306 | 89 → 67 | 20 → 23 | 0 → 0 / 70 |
| Second set, 5 | 409 → 437 / 713 | 286 → 253 | 0 → 0 | 2 → 2 / 54 |
| Blind challenge, 6 | 307 → 354 / 1,641 | 1,195 → 1,156 | 26 → 6 | 3 → 4 / 254 |

The second set influenced the final support rule. An earlier candidate
got 447/713 but leaked 10/54, especially on the cyclist. Only the last
six clips were scored blind with the final rule. No claim about the
training sets of the pretrained networks. `pigs`, `blackswan` and `libby`
had no eligible labels and contribute no point counts.

| Blind clip | Point IDs | Within 3 px / visible | Hidden returns / hidden | Lost frames after placement |
|---|---:|---:|---:|---:|
| parkour | 6 | 4 → 4 / 217 | 0 / 65 | 46 / 47 |
| horsejump-high | 10 | 58 → 77 / 461 | 0 / 9 | 37 / 47 |
| libby | 0 | — | — | 46 / 47 |
| scooter-black | 14 | 127 → 149 / 579 | 0 / 9 | 25 / 42 |
| soapbox | 6 | 80 → 86 / 272 | 4 / 10 | 31 / 47 |
| motocross-jump | 7 | 38 → 38 / 112 | 0 / 161 | 32 / 39 |

`--diagnose` compares against interpolated raw network positions. Of
1,156 missed visible point samples, 194 already had raw positions within
3 px, including 112 on the horse. The other 962 need better positions,
not just a looser acceptance rule. Dropping the checks also lets
independent background motion pull part of the decal away from the rest.

## Reproduce

Use the local model checkouts and checkpoints from
[correspondence](cloth-correspondence.md) and [depth](cloth-depth.md).
Run from the repo root, setting `DAVIS`, `ALLTRACKER`, `STANDARD`, `DAV2`
and `VITS` to the release zip, tracker checkout, tracker checkpoint,
depth checkout and depth checkpoint respectively. Use a fresh destination.
The harness reads the pinned archive with `pickletools`, without executing
pickle code. It discards annotation payloads in `observe`. Both solvers
receive the same cached observations. Only `score` decodes annotations.

```sh
root=target/registration
mkdir -p "$root/baseline"
git archive 5b35bea scripts/project | tar -x -C "$root/baseline"
cp scripts/bench-drape.py scripts/bench_observations.py "$root/baseline/scripts/"
bench() {
  uv run --with numpy,scipy,soundfile,pillow,opencv-python-headless,torch,torchvision,einops python -B "$@"
}
for set in dev test challenge; do
  bench scripts/bench-drape.py observe "$set" "$root/cache" --archive "$DAVIS" \
    --alltracker "$ALLTRACKER" --weights "$STANDARD" --dav2 "$DAV2" --vits "$VITS" --device mps
  bench "$root/baseline/scripts/bench-drape.py" fit "$set" "$root/cache" --tracks "$root/before"
  bench scripts/bench-drape.py fit "$set" "$root/cache" --tracks "$root/revised"
  for version in before revised; do
    bench scripts/bench-drape.py score "$set" "$root/cache" --tracks "$root/$version" \
      --archive "$DAVIS" --diagnose
  done
done
```

## Visual checks without labels

Both [printed references](cloth-visibility.md) still returned 121/121
with median detail agreement 0.687 (tee) and 0.701 (patterned cloth).
For the six Pexels sources in that report, use the first 48 pictures of
each trimmed plate with the frame-zero ROI below. These are new automatic
fits, without any of the earlier silhouette or handle guides. A tracked
frame only means the solver returned a mesh. It can still slide.

| Source | ROI x,y,w,h | Frames with mesh after placement / 47 |
|---|---|---:|
| Forearm | 544,1020,123,362 | 44 → 47 |
| Car door | 165,341,320,136 | 45 → 45 |
| Carton | 663,1227,318,139 | 33 → 33 |
| Bottle | 734,203,126,116 | 37 → 37 |
| Cover | 1562,149,276,357 | 1 → 1 |
| Flag | 411,495,484,153 | 0 → 0 |

The cover and the flag are failures. This flag placement differs from the
earlier frame-24 test. The full comparison plays all 22 clips in order at
20 fps with short holds on the endpoints; product views use the same
moving crop on both sides. No failed spans were cut.
