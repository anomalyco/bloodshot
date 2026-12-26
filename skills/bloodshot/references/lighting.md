# Light a shape, then a finish

Lock exposure, framing and grade. Start with one broad key, a plain material and a floor. The shadow should tell you which edge bears the weight. Add a card only where the outline vanishes. Put the material back. Now look at the shape of the reflection.

## Pick the source

Register `Mesh3D.panel()` once in `Geometry3D`. Pass its `MeshId` to the [Scene3D lights](../../../src/scene/scene3d_lights.blood) after `begin` or `begin_shutter`. A panel is a centered unit XY rectangle. The two spanning vectors are **full edges**.

| Need | Use | Power and visibility |
|---|---|---|
| Aim a key and vary its width | [area_light](../../../src/scene/photography.blood) | Center, target, nonparallel up, full width, height, **total flux**. Hidden on primary rays. `area_light_onesided` faces the target. |
| Hard-edged uniform rectangle | `softbox` or `studio_light` | Center, U, V and **linear radiance**. `studio_light` hides the emitter from the camera. `studio_light_onesided` emits from the U × V face. |
| Soft-edged rectangular light | **`diffuser`**, **`silk`** or **`aimed_silk`** | Cosine-squared feather, peak radiance at the center. `silk` hides the aperture from the camera; [`aimed_silk`](../../../src/scene/scene3d_lights.blood) aims a flux-calibrated `AimedSilk` at a target (applying the exact `4×` feather factor). `haze_light` also lights the air. |
| Light a logo or a pool on the floor | `spot` or `project` with `Spot3D` | Aim at a point. Cone half-angles in degrees; gobo uses linear R. `project` leaves no aperture reflection. Chain `.irradiance_at_aim(irr)` to compute `radiance` from target W/m² at `aim`; barn-door feather scales as `min(0.012, 0.1 * door)` and shuttered solid angle reduces NEE sampling weight. |
| Practical with measured falloff | `point_light` with [PointLight3D](../../../src/geometry/mesh/point3d.blood) | Intensity divided by `softening2 + distance²` (`softening2 > 0`). `softening2` softens falloff only, **not** shadows (no finite shadow radius; rays trace to exact `position`). Set `ignore` to match `Material3D.shadow_group` to skip a fixture housing, or use an area light or small offset cluster for soft penumbras. `specular_scale` controls direct gloss. |
| Sun | `directional` | Incoming direction, disk half-angle in degrees and beam-normal irradiance. Set `Trace3D { photons, sun_caustics: true }` on MetalRT for focused sun caustics bounded to the scene's dielectric casters (Linux CPU/WGSL stays finite-`Spot3D` only). |
| Return or subtract fill | `bounce_card` | Diffuse reflector on indirect paths. A dark card cuts the reflected room. |
| Shape a reflection separately | `scrim` | Mesh, transform, sRGB transmission map, peak radiance and set. Set 0 is shared; `Material3D.reflection_set` 1–5 adds a private set. |

**Watch the units.** `flux_to_radiance(flux, width, height)` divides by `π × area`. Widening a fixed-flux key lowers its radiance. Widening a fixed-radiance key increases output. A feather changes the integral too: `diffuser`, `silk` and `haze_light` multiply peak radiance by `cos²(πu) × cos²(πv)` over `[-0.5, 0.5]²`, giving an exact mean-to-peak factor of **0.25** (multiply `flux_to_radiance(flux, width, height)` by `4` to match a uniform panel's flux per side). For a flux-calibrated aimed silk, call [`Scene3D.aimed_silk(mut s, panel, light)`](../../../src/scene/scene3d_lights.blood) with `AimedSilk { position, target, up, width, height, flux }` (defaults: `up` = `+Y`, `width` = `1.0`, `height` = `1.0`, `flux` = `(1, 1, 1)` total linear working-side power in W): it aims `+u × v` at `target` (falling back to a perpendicular world pole when `up` is parallel to the aim axis) and applies `4 * flux_to_radiance(flux, width, height)` automatically. `kelvin_to_rgb` normalizes color to a peak of 1; scale the result for power.

**Panel occlusion and sidedness.** `softbox` and `diffuser` are visible to camera, shadow and indirect rays. `studio_light`, `area_light`, `silk`, `aimed_silk` and `haze_light` (plus `spot` with `camera_visible: false`) are hidden from primary camera rays **only**: they remain **opaque occluders** for direct-light shadow rays (including `directional` sun) and reflection/indirect rays, **even across the zero-emission feathered border** of `silk` and `diffuser`. Do not place a `silk` outside a window in front of a `directional` sun, and avoid layering a broad `silk` behind narrower feathered panes (the front panes' dark margins block the rear panel and leave bright slivers in gaps). Only `bounce_card` and `scrim` are flagged out of both camera and direct-light shadow rays; `project`, `directional` and `point_light` have no physical aperture. `softbox`, `studio_light`, `area_light`, `diffuser`, `silk`, `aimed_silk` and `haze_light` all emit **two-sided** (`aimed_silk` delegates directly to `silk`, so it remains an opaque two-sided occluder); only `studio_light_onesided` and `area_light_onesided` emit strictly into `+u × v`.

## Put a stripe on a curved rim

At a point P, take the unit surface normal N and the unit direction V **toward the eye**. Start the light along `2(N·V)N − V`: [`aim_highlight(pos, normal, eye, dist)`](../../../src/geometry/mesh/transform3d.blood) returns that world point, and [`Scene3D.aim_highlight`](../../../src/scene/scene3d_lights.blood) places a `HighlightPanel3D` (`HighlightKind3D`: `Silk`, `Diffuser`, `Studio`, `Softbox` or `Scrim`, plus `width`, `height`, `radiance`, `roll`, `map`, `reflection_set`) aimed straight back at `spot`. Read `pos`, `normal` and candidate distances directly with [`--pick x,y`](iteration.md#inspect-a-detail). Move the lamp farther away to narrow the angular footprint, or widen one edge to lengthen the stripe. Check both ends of the camera move. A rough lobe spreads the stripe around this direction.

```blood
priv fn rim_light(mut world: bloodshot.Scene3D, card: bloodshot.MeshId) {
    let center = bloodshot.v3(-2.5, 1.8, 0.0)
    let across = bloodshot.v3(0.0, 0.0, -0.8)
    let up = bloodshot.v3(0.0, 3.0, 0.0)
    world.silk(card, center, across, up, bloodshot.kelvin_to_rgb(4200.0).mul(6.0))
}
```

Call after opening the exposure, for example `rim_light(mut s, table.card)` inside [Celadon's `expose`](../examples/celadon.blood). For a curved reflection card bake `Geometry3D.softbox_map` once. It clamps the size to 8–256 and fractional feather to 0.01–0.5. Bind the result to `scrim`. Compare key alone, key plus card, then the finished surface. Keep a dark break between bright bands on metal.

## Light from a sky

- **Whole panorama:** `Geometry3D.hdr` takes Radiance RGBE file bytes (`#?RADIANCE` or `#?RGBE`, `FORMAT=32-bit_rle_rgbe`, Y-major, up to 16,384 px per side). Put the returned map in [Environment3D.image](../../../src/scene/environment3d.blood) via `Trace3D.hdri`, or call `set_environment` after opening the exposure. `Environment3D.image` is decoded strictly as 32-bit RGBE; linear `RGBA16F` maps from `Color2D.upload_hdr16` or [hdr_image16](materials.md#images-and-hdr-textures) are **incompatible** and belong on surface textures only. To build a sky procedurally in Blood, encode a linear `Color2D` directly as uncompressed 32-bit Radiance RGBE with [`Color2D.to_rgbe_bytes(c) -> Vec<u8>`](../../../src/shading/texture/tex2d_color.blood) (top-left origin, alpha ignored, negatives/`NaN` clamped to `0`, values above the RGBE ceiling/`+Inf` saturated at exponent `255`) or upload it straight into `Geometry3D.hdr` with `Color2D.upload_env_hdr(c, mut g) -> Map3D fails { Error }`. Built-in procedural domes are `studio: true` and `daylight: true` (daylight takes precedence); `linear_filter: true` enables continuous sampling on MetalRT. Y rotation is in radians; U = 0.5 faces +Z, V = 0 is zenith.
- **Hot sun:** `./scripts/bloodshot daylight noon.hdr` reports sky fill, an optional solar disk and grey-card exposure. [Geometry3D.daylight](../../../src/scene/daylight.blood) separates the beam before half-float upload. Use `sky.dome` for `hdri` and call `sunlight` with that same reading. Turn both with `Daylight3D.turned`. Adding the disk to the original panorama counts it twice.
- **Measured fixture:** [IesProfile.parse](../../../src/scene/ies.blood) accepts LM-63 text with `TILT=NONE` or inline `TILT=INCLUDE`. `sample` takes polar angle from nadir and azimuth in radians. `to_map` bakes **normalized** linear RGBA16F. Put that map in `PointLight3D.ies_map`, aim `direction` along nadir and set intensity separately using `max_candela` and the scene scale.

## Atmosphere and light shafts (Air3D)

`Trace3D.air` takes [`Air3D`](../../../src/scene/scene3d.blood) for half-resolution single scattering along the eye segment on MetalRT (Henyey-Greenstein phase `g`). Zero extinction (`sigma_s == 0` and `sigma_a == 0`) disables the air passes.

- **Fields and defaults:** `bounds: Option<AirBox3D> = .None`, `sigma_s: 0.0`, `sigma_a: 0.0`, `g: 0.0`, `distance: 40.0`, `steps: 32u32`, `variation: 0.0`, `frequency: 1.0` (cycles per world unit), `time_s: 0.0`, `equiangular: true` (finite lights) and `bilateral: true` (two-pass depth-aware softening). `AirBox3D` confines the medium to an axis-aligned box with `center`, `half_size` (world-unit half-widths) and `feather: 0.5` (fraction of each half-width falling smoothly to zero; `0.0` is sharp).
- **Per-light `scatter` defaults:** `softbox` and `directional` default to `1.0`. `Spot3D` (`spot`/`project`) and `PointLight3D` expose `scatter: f32 = 1.0`. `studio_light`, `area_light`, `diffuser` and `silk` default to `0.0` (they do not light the air); use `haze_light` for a `silk` with `scatter` set to `1.0`.
- **`distance`, `bounds` and `directional` sun:** eye-ray marching stops at `min(distance, hit_depth)` and shadow-ray transmittance clamps extinction length to `min(length, distance)`, then clips both to `bounds` when set. Without `bounds`, a distant `directional` light is attenuated across the full `Air3D.distance` before reaching a sample point; wrap an interior in `AirBox3D` (or keep `distance` tight) so sunlight is not over-extinguished outside the room.

## Check the bounce

Place a colored wall beside a white object. Watch the shadow side as the wall turns away. For diffuse transport, [Trace3D.probes](../../../src/scene/scene3d.blood) takes a `ProbeGrid3D`. It traces 64 directions per lattice point per iteration. Zero iterations disables it; two cover sky → wall → object. Fit the grid around the receiver, check thin walls for leaks, and budget it for every exposure.

For weak grounding, check the actual foot-to-floor gap first. Then test `contact_shadows` for short-range diffuse contrast. For a flat face in a bright room, lower fill or change the reflected environment. For a sparkling stripe, [separate noise from missing geometry](rendering.md).

## Reflection control, soft bulbs, physical sky and distance fog

- **Hide or soften panel reflections:** set `specular_scale` in `0..1` via `Scene3D.push_area_light` (`AreaLight`), `Scene3D.push_scrim` (`ScrimOptions`, also supports `one_sided` and `glossy_only: true` to skip diffuse-bounce emission while keeping specular/glossy/glass/coat reflections), `Scene3D.set_light_specular`, `AimedSilk.specular_scale` or `HighlightPanel3D.{specular_scale, one_sided}`. At `0.0`, camera-hidden studio and silk panels drop out of glossy reflections (mirrors and puddles see the scene behind them) while diffuse lighting stays intact.
- **Soft point-light shadows:** set `PointLight3D.radius` (metres, default `0.0`) to sample the visible spherical cap for smooth, physically matched penumbras (finite even when a surface sits inside the bulb).
- **Glossy regularization vs. firefly clamp:** `Trace3D.firefly_limit` (default `18.0`) only clamps radiance outliers. Set `Trace3D.filter_glossy` (`0..10`, default `0.0`; `BLOODSHOT_FILTER_GLOSSY` overrides) separately when you want to soften noisy indirect glossy/caustic bounces without blurring crisp secondary chrome reflections.
- **Physical sky HDR:** `bake_physical_sky(1024u32, 512u32, PhysicalSkyOptions.golden_hour())` (also `.desert_noon()`, `.blue_hour()`, `.overcast()`, or override `sun_dir`, `turbidity`, `air_density`, `dust_density`, `ozone_density`, `altitude_m`, `ground_albedo`, `sun_disc` and `clouds: CloudLayerOptions { coverage, density, scale, altitude_m, detail_octaves, cirrus, seed }`), then upload with `sky.upload_env_hdr(mut g)?`. Leave `sun_disc: false` when pairing with a directional `Light3D`.
- **Analytic distance and height fog:** set `Trace3D.fog` (`Fog { density, height_falloff, base_y, start_m, max_opacity, color, sun_inscatter, anisotropy }`) for zero-noise closed-form aerial perspective on primary surface hits, independent of `Air3D` and `Plume3D` bounds (`density: 0.0` is a no-op).
- **Shadow-transparent window/skylight fill panels:** `AreaLight`, `AimedSilk` and `HighlightPanel3D` accept `cast_shadow: bool = true`. Set `cast_shadow: false` when placing a sky-fill panel inside a window or skylight opening so a `directional` sun shines straight through with zero panel shadow while NEE and (when `specular_scale > 0`) glossy reflections stay active. `ScrimOptions` / `Scene3D.scrim` are already excluded from camera and shadow rays.
- **Directional sun sign:** `Scene3D.directional`'s `direction` points **from sun toward scene (`-toward_sun`)**.
