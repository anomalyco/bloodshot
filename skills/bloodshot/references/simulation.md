# Record the action once

Choose the model by what the camera can disprove. A visible gap needs a contact solve. A spark in the distance may only need a birth time, an arc and a fade. Keep the seed and solver clock independent of the requested output frames.

1. Construct the rest geometry and supports. Write down length, time, gravity and axes. Start early enough to settle the initial pose.
2. Advance once in a fixed order. Record poses, velocities, contacts and stable event IDs. Drive changes in material, fragments and [foley](sound.md) from the same events.
3. Read the take at each [shutter time](camera.md#one-exposure). Interpolate inside a continuous span. Split at impact or a topology change. Seek backward to check determinism.
4. Halve the step near the worst contact. A changed first strike, lost mass or inverted triangle needs investigation before adding detail.

## The study shelf

The [simulation folders](../../../src/sim/) group the reusable solvers (with visemes in [character/rig](../../../src/character/rig/) and GPU flood/rapids tests in [host/tests](../../../src/host/tests/)). Several files form one solver. Follow the links for units, constructor arguments and worked inputs. Run a targeted test with `./scripts/bloodshot test --only src/character/rig/viseme_tests.blood`.

| Shot | Study and entry point |
|---|---|
| Fired figure, inserts and break | [ceramic](../../../src/sim/fracture/ceramic.blood) `Bead.expression` → [cleave](../../../src/sim/fracture/cleave.blood) `Crush.follow` |
| Lip sync and blinks | [viseme](../../../src/character/rig/viseme.blood) `build_track` · [timing tests](../../../src/character/rig/viseme_tests.blood) · [example](acting.md#eyes-and-speech) |
| Tailored cloth | [drape3d](../../../src/sim/drape3d.blood) `Mesh3D.drape` · [fabric tests](../../../src/sim/drape3d_tests.blood) |
| Solid halves, brittle shell, broken rock | [hemispheres](../../../src/sim/fracture/hemispheres.blood) `SplitSphere3D` · [shell3d](../../../src/sim/fracture/shell3d.blood) `Geometry3D.shell` · [stone3d](../../../src/sim/fracture/stone3d.blood) `Mesh3D.stone` |
| Drops on curved and flat surfaces | [wet_shell](../../../src/sim/fluid/wet_shell.blood) `WetShell3D` · [wet_plate](../../../src/sim/fluid/wet_plate.blood) `WetPlate3D` · [liquid_web](../../../src/sim/fluid/liquid_web.blood) `LiquidWeb3D` |
| Shallow disturbance and short ripples | [wake3d](../../../src/sim/fluid/wake3d.blood) `Wake3D` · [film_window](../../../src/sim/film_window.blood) `WetPlate3D.window` · [wave_patch](../../../src/sim/fluid/wave_patch.blood) `WavePatch3D` |
| [Hollow crown](liquid.md#build-a-hollow-crown) | [impact_grid](../../../src/sim/fluid/impact_grid.blood) `ImpactGrid3D` · [impact_pressure](../../../src/sim/fluid/impact_pressure.blood) projection · [impact_rim](../../../src/sim/fluid/impact_rim.blood) `break_rim` |
| Merge a splash back into its pool | [impact_film](../../../src/sim/fluid/impact_film.blood) `FilmTransfer3D` · [impact_skin](../../../src/sim/fluid/impact_skin.blood) `surface` · [impact_checkpoint](../../../src/sim/fluid/impact_checkpoint.blood) `ImpactState3D` |
| Carve and light a basin | [watershed](../../../src/sim/river/watershed.blood) `Watershed.carve` · [flow_field](../../../src/sim/river/flow_field.blood) `Network.chart` · [talus](../../../src/sim/fracture/talus.blood) rock falls · [terrain_light](../../../src/sim/terrain_light.blood) light transfer |
| Flood and breakers | [hydraulics](../../../src/sim/river/hydraulics.blood) `Recording.history` · [rapids](../../../src/sim/river/rapids.blood) `Rapids.record` · [flood tests](../../../src/host/tests/gpu_flood_tests.blood) · [wave tests](../../../src/host/tests/gpu_rapids_tests.blood) |
| A river close up | [river_transport](../../../src/sim/river/river_transport.blood) surface parcels · [river_optics](../../../src/sim/river/river_optics.blood) wet banks, reflection and refraction |

## Hit and break

For free flight `p(t) = p₀ + v₀t + ½gt²`. A sphere dropped from rest with gap h first touches at `√(2h/|g|)`. Solve contact at the actual face. Surface velocity is `v + ω × r` from the center of mass. Check the **relative** normal speed there. Separate the closing and sliding parts before assigning bounce and friction.

- [Bin3D](../../../src/sim/fracture/tumble3d.blood) launches pieces against box planes. Fit each support to its actual silhouette. Record the flight and read `Flight3D.at` for both shutter ends. A uniform solid hemisphere balances `3R/8` from its cut plane, toward the dome.
- Cut the intact object in rest space. Preserve UVs, [source points](geometry.md#cut-a-hole-and-paint-the-result), thickness and common boundaries. Inspect fragments assembled before separation. Use [fractured_panel or glass_fan](../../../src/sim/fracture/fractured_panel.blood), [splinter](../../../src/sim/fracture/splinter3d.blood) or an [FRG1 fracture](../../../src/sim/fracture/fracture3d.blood) on its solver clock.
- Drape a complete rectangular pattern before insertion. Supply rest lengths from the cut, align the weave to each panel and refine near contacts: the cloth tests vertices against supports. Use [guides, surface fuzz or foliage](geometry.md#hair-foliage-and-particles) for the silhouette.

## Particles, air and fire

- **Sparks:** derive age from birth time and a stable ID. [ParticleSystem.window](../../../src/sim/particles/system.blood) bounds candidates, `eval_into` compacts them, [Stage.particles](../../../src/stage/particles_draw.blood) draws an emitter. For drag toward a current use [embers](../../../src/sim/pyro/ember3d.blood). For a branching electric arc give [Mesh3D.discharge](../../../src/sim/pyro/discharge3d.blood) real contacts and hold the channel seed across restrikes.
- **Ignition:** advance heat, glow, lift, char and drifting smoke on distinct schedules. In a plume, assign [FireSurface3D](../../../src/shading/materials/material3d.blood) to `Material3D.fire`: `Obstacle` blocks flow, `Timber` burns and `Foliage` curls leaf blades as fuel runs out. Let a large shape curve and shed a lobe before adding fine turbulence. Check rapid light changes against [flash limits](qa.md#flash-safety).
- **Air:** [Scene3D.mist](../../../src/scene/scene3d.blood) places independent [Mist3D](../../../src/sim/pyro/plume3d.blood) pockets. `plume` and `burst` share a bounded air domain. Times are seconds, shutter centered on the requested pose. For non-emitting droplets on Metal use [cryo_jet and cryo_shell](../../../src/sim/pyro/cryo3d.blood), up to 32 combined per exposure.
- **Scale:** in a homogeneous segment of length d, transmission is `exp(−(σa + σs)d)`. Put a sharp dark stripe behind the steam and check three depths. Hold light and seed fixed while comparing grid spacing and step count.

## Rigid bodies, crumple, ground marks, glass and 3D debris

- **Rigid bodies, joints and vehicles:** [`RigidWorld`](../../../src/sim/rigid/world.blood) runs deterministic fixed-substep 3D physics (compound OBB/sphere/capsule, `StaticPlane`, BVH `StaticTriMesh`, `Heightfield` with `SurfaceKind`, PGS solver, breakable/yielding `RigidJoint`s, and N-wheel `VehicleRig` suspension with bump stops, anti-roll and combined-slip tires) and bakes a stateless `RigidTrack` (`sample`, `sample_shutter`, `sample_wheel`, `contacts`, `breaks`).
- **Plastic crumple:** [`CrumpleCage`](../../../src/sim/deform/cage.blood) applies `RigidTrack` contacts or `ImpactSpec`s with elastic-plastic yield, hardening and sharp accordion buckling across a shared cage (deform outer shell and interior liner together with `shared_fold: true` to prevent poke-through), returning `VertexDamage { strain, crease, scrape, dirt }` plus `bake_damage_mask`.
- **Ground marks and sand ruts:** [`SurfaceMarks`](../../../src/sim/surface_marks.blood) ingests a `RigidTrack` (or `push_stroke`) and bakes time-pure `SurfaceMarkMaps` (tire skids, metal gouges, sand scatter, fluid streaks), volume-preserving `RutField` trenches with raised flank berms (`apply_to_mesh`), and `ClodSpawn` events.
- **Curved glass fracture and crazing:** [`voronoi_shell_seeds` / `fracture_voronoi_shell`](../../../src/sim/fracture/voronoi_shell.blood) cuts any curved triangle mesh into solidified, beveled shards (`split_shell_shards`, `build_ballistic_shards`). [`bake_glass_craze`](../../../src/sim/fracture/glass_craze.blood) generates `.Laminated`, `.Tempered` or `.Hybrid` spiderweb/micro-dice PBR maps (`albedo`, `roughness`, signed `normal` for `upload_normal16`, `transmission` with optional jagged holes). For solid convex cells, `Cleave3D` adds `clip_tagged`, `facets`, `mass_properties` and `append_masked`.
- **High-count 3D debris:** [`DebrisCloud3D`](../../../src/sim/particles/debris3d.blood) simulates thousands of ballistic `GlassFlake`, `GlassCube`, `SparkStreak` and `DirtClod` particles (drag, flutter, curl, heightfield & `DebrisBox` bounce/settle, `min_angular_rad` glint floor) and emits fixed-topology, auto-chunked 2-pose `DebrisShutterBatch`es implementing `PatchSource` for `DynamicMesh3D`.
- **Daylight dust and cabin exclusion:** `Plume3D.dust(base, radius, height, age_s)` configures sunlit mineral dust with `ground_albedo` (warm bounce), HDRI sky fill, sun forward scattering and `curl_detail` in `(1.6, 3.0]` for 4th-octave Worley creases and wispy erosion (`soot` is extinction `m⁻¹` at `rho = 1`). Call `Scene3D.exclude_box(panel, VolumeExcludeBox { pose, half_size, feather })` (up to 4 per exposure on Metal) to keep `Plume3D` and `Mist3D` out of closed interiors.
