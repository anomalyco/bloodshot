# Follow a drop

Pick a visible parcel. Track it from reservoir to jet, ligament, free flight, contact, spread and final wet mark. At each handoff identify who owns the volume. A splash becomes implausibly heavy if the airborne parcel lands twice.

## Pick the surface

| What moves | Use | What to conserve |
|---|---|---|
| Finite pressurized spill in a box | [Spill3D](../../../src/sim/fluid/spill3d.blood) | At the first face crossing, carry time, volume and residual velocity into the deposit. |
| A drop sticks to a sphere | [WetShell3D](../../../src/sim/fluid/wet_shell.blood) | Unit sphere, tangent velocities in radii per source tick. Keep the pin until release. |
| Thin sheet stretches and tears | [LiquidWeb3D](../../../src/sim/fluid/liquid_web.blood) | Carry free flight on the same material sites. Account for released and retained volume. |
| Closed spray skin | [liquid_motion](../../../src/sim/fluid/liquid_skin.blood) | Solver lengths in, Y-up `(x,z,−y)` out. Each marker is ten little-endian floats. Keep its group and age. |
| Streaks on vertical glass | [WetFilm3D](../../../src/sim/fluid/wet_film.blood) | `receive` once, `drain` through time. The contact line can linger behind the descending body. |
| Pool on a horizontal stage | [WetPlate3D](../../../src/sim/fluid/wet_plate.blood) | Y up, outward flow can leave the chart. `Wake3D` velocity and wave speed use the time unit of `Landing3D.time`. |
| Static puddle on porous stone | `Material3D.wetness` / `wetness_map` | No extra mesh: linear R × `wetness`, exact IOR 1.333 delta Fresnel reflection, substrate darkening, and either a bound `coat_normal_map` (preserving `coat_normal_strength` and `flip_normal_y`, skipping procedural ripple taps across MetalRT, Linux CPU and WGSL) or the unchanged `texture_scale`-scaled built-in ripples when unbound. See [Wet stone and puddles](materials.md#wet-stone-and-puddles). |

For a sustained jet check `flow rate = section area × normal speed` against reservoir loss. Stretch an ellipsoid along flight by k and scale its other radii by `1/√k`. Vary thickness before the neck parts. Detached drops inherit the local velocity.

## Leave a mark

Build each requested state from a clean plate. `deposit` **adds** eligible landings; replaying the same list on a previously filled plate duplicates mass. This single oblique contact at time 0.2 leaves a skid:

```blood
priv fn skid(time: f32) -> bloodshot.Mesh3D fails { bloodshot.Error } {
    let plate = bloodshot.WetPlate3D.new(110, 0.02)?
    let drop = bloodshot.Landing3D {
        contact: bloodshot.v3(-0.27, 0.0, -0.07)
        velocity: bloodshot.v3(0.117, 0.0, 0.0)
        radius: 0.067, time: 0.2
    }
    plate.deposit([drop], time)
    plate.mesh()
}
```

Expect an empty mesh at 0.2 and a connected patch later. Skip empty meshes. Bake the others into the geometry bank and instance at the strike. U encodes optical thickness, V runs across the grain. A fresh level field plus a moving normal gives a different silhouette from an actual deposited pool.

## Build a hollow crown

1. Pick a compact window aligned to the [shallow film](simulation.md#the-study-shelf). Use `WetPlate3D.impact_box` for the local domain. Length and time units must agree: gravity is L/T², surface tension divided by density is L³/T².
2. Seed the bed from its current state with `FilmTransfer3D.begin`. Introduce the incoming volume once with `ImpactGrid3D.drop` or `ligament`. The markers share one velocity grid. Pressure acts on their union, leaving an actual cavity where the drop entered.
3. `advance` in source time. Compare the crown from above and at a grazing angle. More PIC interpolation damps the sheet; more FLIP carries velocity changes forward and can preserve noise. Check convergence before changing `flip`.
4. Use `break_rim` once, after the ejecta clears the bed. It redistributes existing motion. `couple` the boundary to the moving film and `finish` the transfer at the end. `ImpactGrid3D.surface` combines the volume and surrounding sheet into one optical surface. Avoid a second reflective plane across the cavity.
5. Use `WavePatch3D` for short traveling ripples, sharing one boundary and one optical thickness. Check a wave crossing the patch edge. For long takes, freeze [ImpactState3D](../../../src/sim/fluid/impact_checkpoint.blood) only after a complete tick. Restore ordered markers, transfer and wave history together.

**Proof:** dry plate, one drop, two intersecting drops, full spill. Check first touch, maximum cavity, rim breakup and quiet aftermath. Use a narrow reflected source with dark gaps. If the crown looks solid, inspect the silhouette, surface closure and overlapping dielectrics before tuning the reflection.
