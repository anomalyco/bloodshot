# Performance Studio

There are two paths out of a capture. **Mocap** follows the filmed performer frame by frame. **Direction** reduces a box transfer to an editable score: six action boundaries and seven measured curves. Direction generates new steps and grasps. Use mocap to preserve the actual performance.

For headless Godot 4 playback checks on exported GLBs, see [Godot 4 runtime fidelity](godot/README.md).

## Direct motion capture

Use one continuous full-body shot with a fixed camera. With pre-recorded observations (or after capturing a BVH as shown below), run `mocap` and `verify`:

```sh
./scripts/bloodshot performance mocap target/dance.json -o target/dance
./scripts/bloodshot performance verify target/dance/capture.glb
```

Use the movie's integer frame rate where possible. Capture includes the sample at the end of the time window (200 pictures here). The solver in `src/character/solve/direct.blood` fits the observed positions jointly across time, using image visibility, hip-relative depth estimates, fixed bind lengths and a temporal penalty. Rotation around a straight limb is ambiguous; the solver transports the previous orientation and uses the bend plane when available. Short gaps are interpolated. A long torso dropout fails the solve. There are no prescribed action labels, pose keys, steps or timing changes.

To infer foot contacts and relative root depth, run `performance mocap` with `--ground`.

By default, `capture.glb` carries a 21-joint skin without a prop. `capture.bvh` is the same motion without a mesh, Y up in centimetres (import at 0.01 scale), with ground travel folded into the hips. `capture.motion` keeps the reserved Box slot at the root and leaves the contact flags unset. Verify compares the decoded hierarchy with that stream at every sample. `fit.json` includes the projected rig points, detector visibility, the camera scale and residuals in pixels. The residual is agreement with the input detector on landmarks with visibility ≥0.65, **not** an independent accuracy measurement. Projection is `u = origin_x + scale*x`, `v = origin_y - scale*y`. The camera is weak-perspective with one scale for the clip, the pelvis can move across the image but has no recovered depth travel, and the floor is approximate. Inspect hidden wrists, foot slide, twists and body intersections before using a take in a game.

For hand tracking alongside the optional depth, actor-proportion, shoulder and floor-contact fits, capture with `--hands` and compare the fits on the same pictures.

## Reduce jitter in direct captures

```sh
./scripts/bloodshot performance mocap target/dance.json --ground --steady -o target/dance-steady
```

`--steady` solves the full take on its original clock. It discourages opposing hip and shoulder turns used to fit a narrower torso, follows visible ears and nose for head orientation, and penalizes fast changes in bone direction before reconstructing positions with the bind lengths. Arm roll is weakly observed near elbow extension. The roll solver compares a continuous unwrap with a low-winding solution so a weak bend hint need not spin the entire arm. With `--ground`, a vertical jerk penalty inside the height solve reduces the bounce from contact changes. Planted feet remain constrained. The report records `steady: true`.

Compare a second export without `--steady` at the same camera angle. Fast accents and intentionally sharp twists can soften. Check the source video and image benchmark as well as the acceleration numbers. A smoother track can still miss a gesture or follow the wrong arm.

On the 25 fps FORM excerpts, the 95th percentile of local angular acceleration fell from 2.27 → 0.75°/frame² on balance, 3.53 → 1.39 on the knee drive, 4.44 → 1.93 on the side step and 1.54 → 1.29 on rope. Windows are 100 samples from capture-local frames 19, 87, 27 and 25 respectively. The knee drive starts at picture 850 of the studio dance source. Both balance fits use the reviewed ankle correction. Measure at the GLB keys: take the rotation vector of `R[i+1] R[i]ᵀ` for each parent-relative joint, then the magnitude of successive differences. Pool hips, spine, chest, head, upper arms, forearms, thighs, shins and feet. Exclude rigid duplicates. These development windows measure continuity, not anatomical accuracy. On the full side step, sparse image median improved from 31.26 to 30.15 px while p90 worsened from 65.65 to 67.08 px.

## Use a different mannequin

For a direct capture, pass a local skinned FBX in a Mixamo T-pose. Put Blender on `PATH` for this export. The output GLB plays without Blender or the FBX.

```sh
./scripts/bloodshot performance mocap target/dance.json --ground \
  --mannequin "/path/to/Y Bot.fbx" -o target/dance-mannequin
./scripts/bloodshot performance verify target/dance-mannequin
```

Use a single upright armature, arms horizontal, standard Mixamo joint names (namespaces are fine), human scale in metres after FBX import. The importer ignores animation and textures. It fits the rest surface to the 21-joint capture skeleton, maps the weights, aligns the soles with the ground model and applies a matte finish. Fingers follow the hand as a unit unless the capture includes hand landmarks and the FBX has finger chains. Inspect shoulders and crossed limbs on the actual mesh. Extra clothing and nonhuman proportions can exceed the solver's clearance model.

Only the GLB skin changes. The same observations and options produce identical `capture.motion`, `capture.bvh` and `fit.json`. The mesh node keeps the runtime name `Kite_Skin`; animation extras identify the custom skin as `spec.skin = "mannequin"`.

## Review a left/right discontinuity

`fit.json` includes `identity_review` for wrist and ankle pairs: `low_left`, `low_right`, `overlap` and `review_swaps`. These are **capture-local, half-open** picture intervals. Overlap means that the endpoints project within 0.2 torso lengths while both are visible. `review_swaps` compares the two identity paths using continuity and reach from the adjacent elbows or knees. A smooth but consistently wrong assignment can evade this check.

Inspect the original before correcting an interval. If the detector actually switched sides, an edit file can exchange the entire observation (position, depth prior, visibility) without overwriting the input or entering replacement poses. For example, to exchange wrist and hand landmarks for local pictures 20–36:

```sh
printf '%s\n' '{"swaps":[{"group":"wrists","start":20,"stop":37}]}' >target/identity.json
./scripts/bloodshot performance mocap target/dance.json --identity target/identity.json -o target/reviewed
```

`arms` includes elbows and hands, `wrists` hands only, `legs` knees and feet, `ankles` feet only. The interval is applied before fitting, so smoothing may also affect neighboring poses. The original review intervals and `applied_swaps` are recorded separately. No change is automatic. Keep manually corrected results separate from unassisted scores.

## Compare against sparse image labels

From a fresh checkout with the compiler dependencies, replay a frozen comparison without downloading footage:

```sh
./scripts/bloodshot performance benchmark scripts/performance/benchmarks/dance.json
# Optional: add a candidate and raw detector output from the same window.
./scripts/bloodshot performance benchmark scripts/performance/benchmarks/rope.json \
  --observations target/pulse/rope.json --fit target/pulse/rope/fit.json
```

Each reference records the original source and model hashes, capture window, crop, sparse labels, raw detector and original rig predictions. `--fit` and `--observations` add columns without changing the scored set. A detector miss reduces its count. Inspect `worst`, `possible_swaps`, `excluded` and `joints` alongside `summary`. A swap warning means exchanging the sides would reduce the pair error by over 40% and more than 0.35 torso lengths. It may be an annotation error. It never changes the score.

These are rough **agent annotations**, not optical or human-verified ground truth. Each clip has six marked source pictures. The historical dance has one reader. For each new clip, two agents marked original pixels independently without seeing detector or solver output. The benchmark uses the midpoint only where both supplied a mark and the separation is at most 15% of the frozen median projected torso length (mid-hip to mid-shoulder, raw detector). Single-reader marks on paired tasks and disagreements remain in the file for review. Agreement alone cannot rule out two readers making the same mistake. All metrics are fixed-side, in the original pixel grid or divided by the same torso scale.

| Reference | Scored / marked | Detector median / p90 px | Original rig median / p90 px |
|---|---:|---:|---:|
| dance | 39 / 39 | 21.99 / 70.69 | 23.05 / 64.40 |
| rooftop | 22 / 72 | 22.65 / 33.37 | 25.71 / 40.28 |
| balance | 34 / 72 | 38.50 / 106.86 | 39.54 / 111.39 |
| rope | 35 / 72 | 33.10 / 70.92 | 33.25 / 70.07 |

To regenerate a candidate, use `source`, `start_picture / fps` and `(frames - 1) / fps` from the reference as the capture URL (download locally), start and duration. For rope, first use `ffmpeg -i ORIGINAL -vf crop=864:1024:448:56 -an -c:v libx264 -crf 14 -preset fast CROPPED.mp4`. Use exactly that crop and no resize. `benchmark` adds the crop origin to both inputs. Compare only runs using the same picture content and preprocessing; the CLI checks clock and dimensions, not your local file hash.

## Run it

Run from the Bloodshot root. BVH capture, segmentation, compilation, mocap solving, benchmarking, studio, Godot checks, and sampling all run natively in Blood. `capture` accepts `.bvh` files (pass pre-recorded observation JSON for movie shots); FBX rest-pose extraction (`--mannequin`) and ONNX depth lift (`--motionbert` / `--motionagformer`) are not bundled in `0.1.0`. Node and npm are for the viewer and independent GLB checks.

```sh
npm ci --prefix scripts/performance

# Option A: real optical motion. CMU 69_70 has two reaches separated by travel.
curl -fL https://raw.githubusercontent.com/konyshevgmbh/cmu-mocap/master/data/069/69_70.bvh -o target/69_70.bvh
./scripts/bloodshot performance capture target/69_70.bvh -o target/optical.json
./scripts/bloodshot performance segment target/optical.json -o target/optical.score.json
./scripts/bloodshot performance compile target/optical.score.json --all --viewer -o target/transfers
./scripts/bloodshot performance studio target/transfers
```

Open the printed loopback URL. Click a take to compare it at the same action phase. Drag to orbit; **Ghost** overlays the first take's skeleton at that phase. **Rig** shows the current rig; **Balance** projects the estimated center of mass onto the floor. Pick a diagnostic and press **Peak** or scrub the graph. The three strips are left foot, right foot, and grip. On a paused timeline the arrow keys step one output picture. Changing direction and pressing **Compile variation** solves a new take in memory. **Export GLB** saves that animation; **Save direction** saves the controls to replay with `--direction`. To reopen offline, use `index.html` in the output folder. It embeds the assets, playback and analysis. Live compilation needs the local server.

```sh
# Option B: segment pre-recorded movie observations.
./scripts/bloodshot performance segment target/lift.json -o target/lift.score.json

# If there is a false bend or a pause, specify the six marks yourself.
# Indices are zero-based in the captured window. Use a fresh output path.
./scripts/bloodshot performance segment target/lift.json \
  --beats 10 51 97 179 221 265 -o target/marked.score.json

./scripts/bloodshot performance compile target/marked.score.json \
  --name parcel --mass-kg 12 --fatigue .35 --distance 2.1 --tempo .93 \
  --box-size .48 .38 .32 --viewer -o target/parcel
./scripts/bloodshot performance compile target/marked.score.json \
  --direction custom.direction.json -o target/replay
```

The output directory must be new. `--all` compiles light (1 kg), heavy (20 kg), oversized (double each dimension), mini (half-height actor carrying the original carton), and exhausted (initial fatigue 1). Select `--preset heavy` and override individual controls to branch from a specific variation.

## What the score preserves

- Observation JSON stores 33 image and hip-relative landmarks with visibility per timestamped picture, with `null` for a failed detection. `src/character/mesh/bvh.blood` evaluates a BVH source hierarchy, normalizes leg length, and projects it into the same observation format. CMU adds a metric root track.
- `src/character/motion/behavior.blood` reduces one action. The beat order is **start, grasp, stand, lower, release, finish**. The channels measure wrist height, hip height, torso bend, shoulder roll, head displacement, stride asymmetry and travel progression. Score values span the inclusive start–finish window. `source_frames` in the compiled JSON maps back to the original capture grid.
- `src/character/rig/style.blood` retimes within each action. Mass relative to body mass changes stance, cadence, squat and double support. Fatigue increases recovery time and redistributes bend. `tempo`, `anticipation` and `exaggeration` are independent controls. `distance` is in metres. `box_size` is full width, height, depth in metres, independent of `scale`. `style.specification` checks ranges and the grasp envelope.
- `src/character/solve/task_solve.blood` authors a straight +Z carry, plants both feet for the two reaches, plans alternating steps and solves legs, clavicles and arms. It places the rigid box first and closes both palms on its near edges. Travel, grip geometry and steps are directed constraints. This is task-space retargeting, not recovered camera calibration, measured object depth or verbatim playback of every captured joint.
- `src/character/motion/dynamics.blood` estimates load sharing, shoulder moment and angular acceleration, mass-weighted balance and activation with asymmetric rise/relaxation. Inspect `summary.suspects` for flagged intervals. A negative static support margin can occur during a step. The estimates are useful for comparing takes; they do not measure muscle forces, prove equilibrium or certify human lifting safety. See `ASSUMPTIONS` for the model.

## Game and film outputs

`library.json` indexes the clips. Each `.glb` has a single vertex-colored skinned mesh, one material, a 22-joint Y-up rig in metres and linear keys at 30 Hz. **Root** carries ground travel; the pelvis moves relative to it. Preserve vertex colors, the Box bone and root translation on import. The single transfer is nonlooping. `animation.extras.contacts` contains half-open `[start,end)` picture intervals. Each `<clip>.json` includes per-frame contact bits, diagnostics and source-clock mapping. The `.motion` file is a compact text companion for attaching Blood graphics to joints, not a mesh file.

```sh
./scripts/bloodshot performance verify target/transfers
./scripts/bloodshot performance sample target/transfers/heavy.motion 2450000000
```

Three.js samples the actual GLB at both keys and half steps. Khronos checks the container.

For directed transfers, `compile` also writes `grip_clearance` in `<clip>.json`. This Blood
check uses the welded stock hand vertices, float32 bind positions and local animation channels
at export. It samples every locked key and each midpoint with both neighbours locked.
`samples[].frame` is a zero-based frame at 30 Hz. Each hand reports `inside` (vertices strictly
inside the nominal Box), `penetrating` (deeper than 6 mm), `depth_m` (maximum inward depth),
`gap_m` (nearest distance if separated) and `vertex` (the corresponding GLB vertex index).
`ok` requires a lock and both hands within 6 mm of contact at every sample. A failed check
leaves the clip available for review. This measures vertices against the nominal rectangular
carton, ignoring bevels and tape. The separate Three.js `grip_m` and `grip_half_m` checks
measure palm markers and do not re-evaluate this export-time report.

The native loader reads `motion1 N fps joints` and N rows of `flags x y z …` in `body.NAMES` order, at seven decimal places. Flag bits 1/2/4 indicate left sole, right sole and both hands. Load once with `bloodshot.load_performance(path)` in the host. `take.joint_at(bloodshot.PerfJoint.Box.index(), t_ns)` and `take.contacts_at(t_ns)` query the same scene time, including subframes. `bloodshot.Performer.shot` projects positions to stage points. See `src/character/rig/performance.blood`, `src/stage/performer.blood` and `src/host/character/performance.blood`.

## Reproduce the checks

```sh
./scripts/bloodshot check
```

CMU example credit: The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217. BVH conversion: [Bruce Hahne / cgspeed](https://sites.google.com/a/cgspeed.com/cgspeed/motion-capture/cmu-bvh-conversion).
