# Material tracking: image support and drift

A model prior can agree with a mesh because it pulled the mesh into place.
`bloodshot correspond` now verifies the fitted path on the source pictures.
It still produces a v1 surface; existing tracks and the renderer need no changes.
The marker benchmark improves, but [the visibility test](#separate-visibility-stress-test)
shows a tradeoff: fewer predictions on hidden points and more missed visible ones.

## Blind marker results

At **100% coverage** in both versions, 1,511,300 → 1,521,626 of
1,530,880 non-reference marker projections are within 3 px. Median / p90
improves from **0.855 / 1.826 to 0.761 / 1.576 px**. All 16 distinct
held-out recordings improve at 3 px and p90; three errors above 10 px
remain in each run. This is a paired comparison to `6c761ff` with the
solver frozen at `59a43b5`. No training or threshold fitting on test labels.

All rows below use decoded pixel distances. Each held-out recording has
95,680 targets, no out-of-frame projections and no abstentions.

| Sequence | Within 3 px | Median | p90 |
|---|---:|---:|---:|
| C11 | 99.08% → 99.64% | 0.825 → 0.742 | 1.751 → 1.526 |
| C12 | 98.56% → 99.71% | 0.845 → 0.730 | 1.830 → 1.480 |
| C13 | 99.51% → 99.72% | 0.818 → 0.745 | 1.635 → 1.478 |
| C14 | 98.47% → 98.98% | 0.846 → 0.750 | 1.787 → 1.580 |
| C15 | 99.50% → 99.80% | 0.801 → 0.729 | 1.596 → 1.435 |
| C16 | 99.64% → 99.87% | 0.803 → 0.716 | 1.625 → 1.403 |
| C17 | 98.31% → 99.08% | 0.884 → 0.796 | 1.908 → 1.688 |
| C18 | 98.61% → 99.58% | 0.874 → 0.773 | 1.915 → 1.615 |
| C19 | 99.32% → 99.73% | 0.855 → 0.786 | 1.784 → 1.609 |
| C20 | 99.24% → 99.62% | 0.850 → 0.781 | 1.765 → 1.603 |
| C21 | 99.16% → 99.68% | 0.810 → 0.724 | 1.751 → 1.504 |
| C22 | 98.89% → 99.52% | 0.846 → 0.761 | 1.824 → 1.581 |
| C23 | 94.18% → 97.09% | 1.240 → 0.907 | 2.583 → 1.937 |
| C24 | 98.93% → 99.52% | 0.830 → 0.733 | 1.786 → 1.559 |
| C25 | 98.90% → 99.39% | 0.856 → 0.781 | 1.822 → 1.669 |
| C26 | 99.22% → 99.39% | 0.821 → 0.761 | 1.694 → 1.563 |
| test | 98.72% → 99.40% | 0.855 → 0.761 | 1.826 → 1.576 |

## What changed

- Compare normalized patches at the **final** projected positions, both one
  and four pictures apart. The four-picture check restarts after a broken
  link. Reject reference patches with another nearly identical peak within
  24 analysis pixels. Check that support spans two UV directions; a sliver
  on the way out of frame cannot support a full grid.
- The network and corrections help fit the mesh. Only an image-verified
  reference match can reconnect it after loss. `model` still counts network
  samples close to the solution, including on rejected frames. Look at
  `verified_flow`, `verified_reference` and `source` in the report.
- When most direct-match frames have distributed reference observations,
  compare the original trajectory with two fits emphasizing those observations.
  One reduces the influence of conflicting flow in gaps within a clear
  reference match. The other reduces the model pull and bending penalty
  where local motion is well constrained. Compare high-pass correlation on
  a separate 12×12 lattice, at odd offsets where the reference LK fit took
  no measurements. Offscreen samples contribute zero. Use a single trajectory
  for the whole shot, requiring both mean and median improvement. This check
  still uses the same images; it is not a landmark benchmark.

## Protocol

[Li et al., ICCP 2024](https://fluorescentdot.github.io/) recorded fluorescent
cloth markers separately from the normal views. Download the three cloth
archives from [GMU DOT](https://doi.org/10.13021/ORC2020/XXLVXM). Leave
them compressed in an ignored directory. Each recording contributes just
`cam001`, from its first normal image to the last. No subclips, additional
views or label-derived crops. C01–10 are development, including all four
recordings from the [original study](cloth-correspondence.md). C11–30 were
reserved for testing. C16 and C30 have
identical SHA-256 digests of both the concatenated normal JPEGs and the
projected label files. Count them **once**, as C16. GMU stopped serving
the last archive at byte 515,899,392. Recovering complete members with
verified ZIP CRCs yielded all 599 pictures and annotations for C21–26
and C30. C27–29 were unavailable, so there are 26 distinct movies, 16
held out. Use the original `C01-10.zip`, `C11-20.zip`, `C21-30.zip`
for reproduction; the script fixes the same subset even on full archives.

Framing uses only the first normal views. The lab recordings repeat setups;
they do not represent 30 garments or 30 examples of occlusion.

The script stores the mesh and a digest of the normal JPEG sequence before
scoring. The solver never sees marker coordinates. Score the same 160
interior IDs as the original study where inside the fixed reference patch.
At scoring time only, project camera 001's first 3D points to distinguish
1× from 2× label coordinates. Decoded image size alone does not distinguish
the two. Use subsequent 2D projections as targets, in decoded pixel units.
Ignore only out-of-picture targets. DOT supplies no per-marker occlusion
flag here: **in picture does not imply visible**. Coverage is the fraction
of these targets with a returned mesh, regardless of confidence. A loss
counts as a miss at 3 px. Median and p90 are conditional on predictions;
errors over 10 px are counted against all targets. Compare within a recording:
a 3 px radius is different at 640×512 and 1224×1024.

### Reproduce

Use Python 3.14, NumPy 2.5.5, OpenCV 5.1.0, PyTorch 2.15, torchvision 0.29
and einops. See [model checkout and weights](cloth-correspondence.md).
The paired run uses identical network observations (standard, 512², MPS,
step 6), motion measurements and initial solve for each comparison. Below,
rerun both from source without a cache, keeping each prediction directory
separate. The script refuses to overwrite predictions.

```sh
mkdir -p target/before
git archive 6c761ff scripts/project | tar xf - -C target/before
cp scripts/bench-cloth.py target/before/scripts/
for split in dev test; do
  for version in before after; do
    script=scripts/bench-cloth.py
    if [ "$version" = before ]; then script=target/before/$script; fi
    python3 -B "$script" target/dot "target/$version/predictions" --split "$split" \
      --alltracker ../alltracker --weights standard.pth --device mps
  done
  for version in before after; do
    python3 -B scripts/bench-cloth.py target/dot "target/$version/predictions" \
      --split "$split" --score
  done
done
```

## Development results

Comparison with `6c761ff`, model assisted. All ten development videos
retained every target. Success within 3 px rose on nine, falling on C02.
The number of projections over 10 px fell from 10,800 to 59, mostly on
the dark hanging cloth in C01. It still misses one in four targets at
3 px there. Average the ten per-recording success rates with equal weight
and the change is 94.20% → 96.40%.

| Sequence | Within 3 px | Median | p90 |
|---|---:|---:|---:|
| C01 | 61.28% → 74.53% | 2.006 → 1.733 | 10.586 → 4.331 |
| C02 | 99.39% → 99.34% | 0.797 → 0.805 | 1.616 → 1.650 |
| C03 | 98.25% → 99.70% | 0.989 → 0.783 | 2.067 → 1.563 |
| C04 | 99.33% → 99.43% | 0.861 → 0.835 | 1.757 → 1.699 |
| C05 | 97.76% → 97.86% | 1.001 → 0.997 | 2.093 → 2.074 |
| C06 | 93.05% → 94.91% | 1.155 → 1.101 | 2.623 → 2.407 |
| C07 | 99.64% → 99.84% | 0.798 → 0.728 | 1.634 → 1.463 |
| C08 | 99.59% → 99.92% | 0.784 → 0.699 | 1.571 → 1.347 |
| C09 | 98.56% → 99.63% | 0.826 → 0.720 | 1.785 → 1.436 |
| C10 | 95.15% → 98.79% | 0.907 → 0.800 | 2.223 → 1.748 |
| dev | 94.20% → 96.40% | 0.931 → 0.853 | 2.251 → 1.972 |

In separate flow-only development runs, C01 p90 fell from 7.00 to 3.38 px
and C07 from 3.14 to 2.70 px; C05 stayed at 7.28 px. All retained 100%
coverage. Boosting reference matches alone helped easy shots but left the
C01 tail almost unchanged. Globally weakening the network could instead
shift partially hidden regions. This motivated the local support weighting
and the trajectory comparison.

## Separate visibility stress test

[Doersch et al., TAP-Vid DAVIS](https://github.com/google-deepmind/tapnet/tree/main/tapnet/tapvid)
provides independently annotated point tracks and per-frame occlusion
flags. These are sparse human annotations with interpolation, not precise
fluorescent markers. They do not identify individual fibres. Do not combine
the pixel errors with DOT or read this as the standard TAP-Vid protocol.

Choose garment, backpack or cap rectangles on the first unmarked RGB frame
of each movie. Keep every initially visible point inside each rectangle;
no reselecting rectangles after looking at annotations. Score all subsequent
visible endpoints, counting missing predictions against 3 px success.
A returned grid also predicts a location for every hidden ID. This counts
as a hidden return even if confidence is low. There is no visibility mask.
These small patches use the Python solver directly at source resolution
with a 5×5 grid, below the CLI's 128 px minimum, and step 2 for the model.

Six of the eight rectangles contain at least one initially visible ID.
Only those six count toward the **32 distinct videos with independent
landmarks** (10 development, 16 blind DOT, 6 blind DAVIS). No ROI changes
after scoring. The other two are shown to make selection explicit.

This exposes a real cost. Returned positions on annotated hidden targets
fall **103/324 → 44/324**. Visible coverage also falls **79.3% → 60.5%**.
Keeping every visible target in the denominator, 3 px success drops
**41.3% → 36.2%**. Most of the lost correct predictions are on the
bike-packing cap and the garment in India. On the 488 visible point-pictures
returned by both solvers, 297 → 292 are within 3 px; p90 is unchanged at
12.09 px. The other 152 predictions are baseline-only. Median interpolated
vertex confidence on common returns falls from 0.270 to 0.075 for 44
hidden targets and from 0.812 to 0.698 for 488 visible targets. The
new checks are too
conservative for some small, fast targets. Hidden returns still occur,
especially where a visible patch and a hidden point share a grid.

| Recording | IDs | Visible | Returned | Within 3 px | Hidden | Hidden returns |
|---|---:|---:|---:|---:|---:|---:|
| breakdance | 0 | 0 | 0 → 0 | 0 → 0 | 0 | 0 → 0 |
| judo | 0 | 0 | 0 → 0 | 0 → 0 | 0 | 0 → 0 |
| india | 2 | 109 | 103 → 68 | 61 → 48 | 51 | 1 → 0 |
| paragliding-launch | 3 | 216 | 123 → 123 | 49 → 49 | 21 | 0 → 0 |
| bike-packing | 2 | 107 | 79 → 35 | 55 → 29 | 29 | 21 → 9 |
| lab-coat | 4 | 121 | 116 → 116 | 66 → 66 | 63 | 24 → 16 |
| dance-twirl | 3 | 156 | 136 → 65 | 21 → 20 | 111 | 44 → 7 |
| loading | 3 | 98 | 83 → 81 | 81 → 80 | 49 | 13 → 12 |
| Total | 17 | 807 | 640 → 488 | 333 → 292 | 324 | 103 → 44 |

The table counts point-pictures; “within 3 px” counts only correct
predictions on visible targets, not all returned positions. The script
also prints conditional median and p90. The 17 annotated IDs are a
stress test, not a representative estimate of performance on clothing.

Download the [December 2022 release](https://storage.googleapis.com/dm-tapnet/tapvid_davis.zip).
The script checks the release digest, reads one movie at a time and skips
annotation payloads when predicting. Using the baseline copy above:

```sh
cp scripts/bench-cloth-davis.py target/before/scripts/
for version in before after; do
  script=scripts/bench-cloth-davis.py
  if [ "$version" = before ]; then script=target/before/$script; fi
  python3 -B "$script" target/tapvid_davis.zip "target/$version/davis" \
    --alltracker ../alltracker --weights standard.pth --device mps
done
python3 -B scripts/bench-cloth-davis.py target/tapvid_davis.zip target/before/davis --score
python3 -B scripts/bench-cloth-davis.py target/tapvid_davis.zip target/after/davis \
  --score --compare target/before/davis
```

## What happens on the production shots

Reuse the [materials inputs and settings](cloth-materials.md). Freeze the
five-frame image pairs from the original track, invert the grid separately
at each starting screen position, and compare projected endpoints. Do not
redetect features on a new mesh. These are image matches, **not** independent
marker truth. In particular, the striped color key admits a moving blue cuff.

- **Pink 9558220:** all 276 returned vertex arrays identical to the approved
  solve. All 988 original correspondence probes remain at 1.04 / 3.14 px
  median / p90. The separate set using the final foreground matte remains
  at 1.34 / 4.42 px on 4,917 pairs. Confidence values change.
- **Stripes 7171511:** 90 → 77 usable frames. Pictures 77–89 lose support
  on exit. On all 355 old pairs, the old median / p90 was 2.33 / 23.75 px.
  Counting missing predictions as misses, 200/355 → 191/355 are within
  3 px. Only 276 pairs remain comparable. On those exact pairs the change is
  **1.83 / 12.95 → 1.76 / 13.06 px**. Before the crossing (starts 0–48,
  163 pairs), 1.30 / 2.75 → 1.19 / 2.61 px. At starts 49–59 (111 pairs)
  p90 is still about 31 px. There are 35 common pairs above 10 px in
  both runs. For those baseline outliers, median minimum interpolated
  vertex confidence over the six pictures drops from 0.207 to 0.106.
  This is a reduction in false support, not a fix for cuff segmentation.
- **Loose fabric 7677254:** the step-1 network previously returned a mesh
  on all 96 pictures. On 47, over 200 model samples agreed with the fit
  despite zero flow inliers. The new solve keeps just the reference; all
  95 other pictures are lost. The three original probes had a 331 px
  median discrepancy. None now has a prediction. No accuracy claim.
- **Red 7415944:** all 210 remain usable with the supplied sleeve correction.

A controlled test in `test_correspond.py` moves an unmasked foreground
texture against a translating textured plate. With the same exact model
hints in both versions, peak center drift was 8.04 → 0.57 px. Other tests
cover a biased prior, tiled texture, a cut, thin remaining support and
re-entry. They isolate failures that the ordinary DOT shots do not.

## Returning after full cover

Follow-up to `5dbfb33`. The ordinary tracker only looks outwards from
the chosen reference and queries direct image matches at even offsets.
When the first clear picture is odd, we can have the right pose but no
evidence chain to the reference **yet**. A dropped picture is visible
as a missing print even if the following one is perfect.

The offline solver now checks a broken run from both ends:

1. Look for agreement with both the original material and a later view
   that was independently verified against it. Check short forward and
   backward Lucas–Kanade cycles and patch correlation at the **fitted**
   positions. Require two linked sightings and spatially distributed
   evidence. Recovered views cannot become keys.
2. From a verified return, walk back toward the gap. Each edge has to pass
   the original outward check and the reverse check, including the longer
   image baseline. Stop at a failed link or fold. Check adjacent sweeps so
   recovery cannot invalidate a previously good neighbor.
3. A grid with most of its samples outside the analysis image needs
   reference evidence; a narrow strip of flow no longer carries it forward.
   A matte covering part of a still-in-frame garment is a different case.

This changes **which fits are returned**, not the estimated vertex positions.
It uses later pictures, not a causal live estimate. A reversal is not an
interpolation across an invisible interval. The existing `hide` loss policy
is still important; `hold` deliberately keeps the last valid position.

### Controlled reveal test

Use the first 96 pictures of each of the same 16 DOT test recordings.
Replace the entire analysis image with moving, independently generated
texture on zero-based half-open intervals [13,19), [33,42), [55,67) and
[78,84). Supply the modified pixels to **both** AllTracker and local flow.
No cover flags go into the solver. Keep every original marker on the
unmodified pictures. Measure returns separately on the four reveal frames
and the covered frames. The four intervals balance odd and even reveals.
These are simulated interruptions, not 64 naturally occurring occlusions.

| Measure | `5dbfb33` | With recovery |
|---|---:|---:|
| Grids on the first clear picture | 32/64 | 64/64 |
| First-clear marker targets within 3 px, missing = miss | 5,075/10,240 | 10,192/10,240 |
| All visible targets within 3 px | 149,935/158,720 | 158,247/158,720 |
| Grids on fully covered pictures | 0/528 | 0/528 |
| Visible p90, conditional on a prediction | 1.001 px | 1.008 px |

The original tracker missed all first clears at 19 and 67 and none at 42
or 84. The new one recovered all four in each recording. The gain here is
mostly one picture of latency, **not** lower error on existing returns.
The comparison reused the same AllTracker observations and fitted poses
for both evidence passes. Predictions were saved before scoring. No
post-score adjustment to the solver. To rerun from scratch with the same
archives, standard weights and MPS, use the same benchmark file on both
versions. The interruption-specific digest includes the modified crops.

```sh
mkdir -p target/return-base
git archive 5dbfb33 scripts/project | tar xf - -C target/return-base
cp scripts/bench-cloth.py target/return-base/scripts/
for version in before after; do
  script=scripts/bench-cloth.py
  if [ "$version" = before ]; then script=target/return-base/$script; fi
  python3 -B "$script" target/dot "target/reveal-$version" --split test --interrupt \
    --alltracker ../alltracker --weights standard.pth --device mps
done
for version in before after; do
  python3 -B scripts/bench-cloth.py target/dot "target/reveal-$version" \
    --split test --interrupt --score
done
```

### Natural visibility stress test, revisited

We used the six scored DAVIS regions above during development of the
recovery logic. This follow-up is **not blind**. Replay the same saved fits
against the same 17 annotated points. A grid predicts the entire patch, so
one frame may contribute both a visible return and a hidden one.

| Measure | `5dbfb33` | With recovery |
|---|---:|---:|
| Visible returns | 488/807 (60.5%) | 536/807 (66.4%) |
| Visible targets within 3 px | 292/807 | 316/807 |
| Hidden returns | 44/324 | 36/324 |
| Conditional median / p90 | 2.05 / 12.09 px | 2.23 / 11.59 px |

On bike-packing the reverse check restored 28 visible targets, 23 within
3 px. On India it restored 24 visible targets but only one within 3 px.
On lab-coat, losing the off-screen majority removed eight hidden returns
and four visible returns, all four beyond 3 px. The other three counts
did not change. Compared to the older `6c761ff` baseline (640 visible,
333 correct, 103 hidden), recovery still pays a coverage cost.

The four production replays exactly matched `5dbfb33` on both vertex arrays
and loss decisions: pink 276, red 210, stripes 90 and loose fabric 96
pictures. This does not repair the striped cuff or the loose fabric.
