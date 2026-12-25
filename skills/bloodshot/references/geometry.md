# Model the part the light touches

Start at the nearest view. Mark a known length, the outline, the support and the edge that catches the light. Draw a section through that edge. The underside of [Celadon](../examples/celadon.blood) has a recess, a bearing foot at Y = 0 and a floor above it. Those three decisions survive a change of light.

## Choose the construction

| Shape | Build once in Blood |
|---|---|
| Cup, spool, bottle | [Mesh3D.lathe](../../../src/geometry/mesh/mesh3d.blood) revolves `profile3d(radius, height)` around Y. Start on the lower axis, travel out, up the outside, over the lip and down the inside. Repeat the first point to close an annulus. On `Mesh3D.lathe`, adjacent segment normals are always smooth-averaged (no crease-angle split; duplicating a point emits degenerate zero-area triangles), and V advances by **point index** (`i / (path.len - 1)`), not arc length. For crisp chamfers or uniform texel density, call `Mesh3D.lathe_profile(path, options)` with `LatheOptions` (`segments: u32 = 32u32`, `crease_deg: f32 = 35.0`, `arclen_uv: bool = true`; `LatheOptions.default()`): it splits normals into separate vertex rings wherever adjacent profile segments exceed `crease_deg` (`>= 180.0` keeps all smooth) without emitting degenerate zero-area bridge triangles, skips duplicate consecutive points and on-axis zero-radius segments, returns an empty mesh if `path.len < 2` or `segments < 3`, and maps V by normalized cumulative arc length in `[0, 1]` when `arclen_uv` is `true` (or point index when `false`). (For `Scene3D.optical_shell`, rotate from `+Y` to local `+Z`; see [cover glass](materials.md#cover-glass-and-watch-crystals).) |
| Bezel, case, tabletop | `Mesh3D.ring`, `slab`, `panel`, `cyclorama`. Choose `slab_arclen` or `cyclorama_arclen` for even texture spacing over bends. A rounded slab costs 3,468 triangles; a square one costs 12. |
| Handle, piping, cable | Append [Mesh3D.sweep](../../../src/geometry/mesh/sweep3d.blood) sections along a cubic spine. Width and depth are **radii**. Separate adjacent centers and give the first section a broad axis across the path. |
| Smooth curve or wrap path | [Spline3D](../../../src/geometry/mesh/spline3d.blood) (`centripetal`, `closed`, `eval`, `tangent`, `length`, `sample_arclen`), plus `smooth_curve_gaussian`, `path_rounded_rect_loop` and `path_wrap_arch`. |
| Ribbon, tape, bow, peel | [ribbon_mesh](../../../src/geometry/mesh/ribbon3d.blood) takes `RibbonStation` and `RibbonSpec` (odd `cols` centers a notch apex; `thickness > 0` stitches a 4-side rim). `ribbon_unwrap_curl` curls stations statelessly. |
| Torus, fluted lathe, loft, join, subdiv | [mesh3d_ops](../../../src/geometry/mesh/mesh3d_ops.blood): `mesh_torus`, `mesh_lathe_fluted`, `mesh_loft` (`LoftSpec`), `mesh_grid`, `mesh_join`, `mesh_append`, `mesh_transform`, `mesh_flip_winding`, `mesh_bounds`, `mesh_recompute_normals`, `mesh_subdiv_loop` (caps at 4,000,000 tris) and `transform_axis_angle`. |
| Nearest-point queries | [KdTree3D](../../../src/geometry/mesh/kdtree3d.blood): `build`, `nearest`, `nearest_k`, `within_radius` (deterministic median split; ties break by smaller original index). |
| Crisp crystal, chipped stone | [Cleave3D](../../../src/sim/fracture/cleave3d.blood): start with `box` or `prism`, `clip` by planes, then `append_to` or `append_painted` for broken edges. |
| Blended joint, drilled part, cavity | [SdfOp3D](../../../src/geometry/sdf/sdf3d.blood) / `sdf_mesh` for small CSG, or sparse [SdfGrid](../../../src/geometry/sdf/sdf_grid.blood) (up to `1024³`) below. |
| Relief that changes the outline | [Mesh3D.displace_height](../../../src/geometry/mesh/displace3d.blood) refines shared edges. Use [slope maps](materials.md#images-and-hdr-textures) for scratches below the silhouette. |
| Repeated or mirrored pieces | Store one `MeshId` and vary the transform per instance. For named parts, mirrored twins and scatter use [Assembly](../../../src/scene/assembly/rig.blood), `seal`, [Rig.install](../../../src/host/capture/shot_install.blood), then [Rig.expose](../../../src/scene/assembly/rig_expose.blood). |
| Fur, branches, cloth, fracture, water | [Simulation index](simulation.md). Pick the model by what moves and what must stay attached. |

For a circular edge of projected radius R pixels, the maximum chord error with n sides is `R × (1 − cos(π/n))`. Choose n at the closest approach. If only the highlight facets, inspect the normals first.

## Cut a hole and paint the result

This helper makes a rounded block with a through-hole and a warm tint near its upper face. Add it beside a film constructor. Call `let part = socket(mut g)?` once on its `Geometry3D` bank. Keep the handle in the rig and pass it to `Scene3D.instance` with a transform and material.

```blood
priv fn socket(mut g: bloodshot.Geometry3D) -> bloodshot.MeshId fails { bloodshot.Error } {
    let ops: Vec<bloodshot.SdfOp3D> = [
        .Box { center: bloodshot.v3(0.0, 0.0, 0.0), half: bloodshot.v3(0.45, 0.16, 0.45), radius: 0.05 }
        .Cylinder { a: bloodshot.v3(0.0, -0.4, 0.0), b: bloodshot.v3(0.0, 0.4, 0.0), radius: 0.19 }
        .Subtract
    ]
    let mesh = bloodshot.sdf_mesh(ops.view_of(), bloodshot.SdfGrid3D {
        min: bloodshot.v3(-0.6, -0.3, -0.6), max: bloodshot.v3(0.6, 0.3, 0.6)
        nx: 48u32, ny: 24u32, nz: 48u32
    })?
    let paint = Vec.with_capacity<bloodshot.Paint3D>(mesh.positions.len())
    for p in mesh.positions {
        let a = ui.clamp01(0.5 + 2.0 * p.y)
        paint.push(bloodshot.Paint3D { tint: bloodshot.v3(1.0, 1.0 - 0.25*a, 1.0 - 0.6*a), source: p })
    }
    g.painted_mesh(move mesh, paint.view_of())?
}
```

**Distance.** Negative is inside. The program is postfix: push A, push B, then subtract B from A. End with one distance. The 15 operations are:

- Push `Sphere`, `Box`, `Capsule`, `Torus`, `Cylinder` or `Plane`. A box's radius expands its half extents.
- Combine two distances with `Union`, `Subtract`, `Intersect` or their `SmoothUnion`, `SmoothSubtract`, `SmoothIntersect` variants. A positive `k` softens the join.
- Modify the top with `Round` to expand, or `Shell` / `Onion` for `abs(d) − thickness`.

Probe a few points with `sdf_eval` before meshing. The mesher splits each cell into six tetrahedra. Keep the final zero surface strictly inside the grid for a closed result.

**Dense vs sparse SDF.** Dense `sdf_mesh` (`SdfGrid3D`) samples serially on a **64-deep** [stack](../../../src/geometry/sdf/sdf3d.blood), capped at 4,194,304 cells (`161³`; default `max_tris` 524,288). For an existing dense array, `sdf_mesh_samples` takes `(nx+1) × (ny+1) × (nz+1)` values (X fastest). For larger or custom fields, implement the `SdfField` trait (`dist`) and mesh with sparse 8³-brick [`SdfGrid`](../../../src/geometry/sdf/sdf_grid.blood) up to **`1024³`** cells (`max_active_bricks` 262,144, `max_tris` 16,777,216, `lipschitz` default 1.5 or `0.0` to disable culling). Pick `SdfMesher.MarchingCubes` or `SdfMesher.SurfaceNets`, and call `sdf_mesh_field` or `sdf_mesh_field_par` (needs `std.tasks.Tasks`; `workers: 0` uses `Tasks.width()`; bit-identical to serial). Refine shading with `sdf_recompute_normals` (4-tap gradient) and `sdf_perturb_normals`. Zero-allocation helpers in [sdf3d_ops](../../../src/geometry/sdf/sdf3d_ops.blood) add `sdf_carve_crack`, `sdf_flakes`, `sdf_project`, `sdf_extrude_wall`, primitives and `sdf_smin_quad`/`sdf_smin_cubic`.

**Vertex color (not 2D texels).** [Paint3D](../../../src/shading/materials/paint3d.blood) supplies one linear `[0,1]` base tint and finite source point **per vertex**; the tint multiplies base color and its map. For 2D procedural texture painting, use [`Field2D` / `Color2D` / `Slope2D`](materials.md#paint-a-tile-in-blood). `Paint3D.srgb` decodes 8-bit color. Use the undeformed position as `source` to carry procedural grain through a bend or cut. Split vertices at color seams. UVs, emission and roughness have their own channels.

## Place and deform

- Work right-handed, Y up. Set one length unit. `Transform3D.point` includes translation; `vector` omits it. To land a local pivot P on C, set origin to `C − R(P)` using the rotated basis. `parent.compose(child)` applies the child first. `yaw` and `pitch` take radians. For a turntable, rotate the object under a fixed key.
- Building by hand? Append `Mesh3D.vertex` for each position, normal and UV; `triangle` takes three local indices. Wind faces outward. `Geometry3D.add` returns the invalid index `0xFFFF_FFFF` on malformed input. Check nonempty triangles, finite attributes, lengths and bounds.
- For rigid motion use `moving_instance`. For bending within one exposure use `shutter_mesh` or `painted_shutter_mesh`: open mesh plus corresponding close positions and normals. An empty close-normal slice retains the open normals.
- For live deforming geometry, use [`DynamicMesh3D`](../../../src/geometry/mesh/patch3d.blood): up to **2,097,152 vertices and 4,194,304 triangles** per mesh, and up to **256** dynamic meshes per frame in any unpainted slot. Register with `Geometry3D.add_dynamic_mesh(move rest, two_pose)` and implement `PatchSource.sample_vertex` (finite positions, nonzero normals). After opening the exposure, call `Scene3D.dynamic_instance` (`two_pose: false`, 1-pose) or `Scene3D.dynamic_shutter_instance` (`two_pose: true`, 2-pose open/close deformation plus rigid motion blur). Sample each mesh once per exposure; reuse its pose with `Scene3D.instance(dyn.mesh, ...)`. Requires spatial tracing (no temporal history). Single-slot `Geometry3D.add_patch` + `sampled_instance` shares the lifted vertex/triangle cap for a single last-slot 1-pose patch.
- Attach a stud or droplet with [Geometry3D.pin](../../../src/geometry/mesh/surface_pin.blood). `SurfacePin3D.sample` follows the same triangle barycentrically in object space. Apply the owning transform; re-pin after topology changes. For a windowed bake, [mark and rewind](../../../src/geometry/io/mesh3d_io.blood) retain static prefixes. Discard handles into the dropped suffix.

## Hair, foliage and particles

- **Hair:** pair 2–4,096 ordered `HairKnot3D` sections at shutter open and close in [Groom3D.guide](../../../src/sim/organic/groom3d.blood). Block the parting and the big locks first. Keep the seed and child order stable so each root stays put. `Geometry3D.groom` stores guides; the Metal motion acceleration structure expands tapered tubes for camera, shadow and secondary rays. Register one groom per exposure; use spatial tracing. `Material3D.fiber` uses bundle reflectance for albedo and longitudinal roughness. Use `strand_dye` for a stable pigment coordinate along each strand. [Groom3D.surface_fuzz](../../../src/sim/organic/groom_fuzz.blood) builds short flyaways on a mesh. One guide accepts up to 1,048,576 strands, subject to a total limit of 238,609,294 segments per groom. Budget `(knots−1) × count` and start small.
- **Foliage:** [Growth3D.colonize](../../../src/sim/organic/growth3d.blood) grows buds toward sites from roots. Use `Mesh3D.trunk`, `branch`, `shoot`, `leaf` or `leaf_ovate`. Bury the open tube ends. Light the leaf from behind with `diffuse_transmission` on its material.
- **Droplets, bubbles, snow:** [SphereCloud3D](../../../src/geometry/mesh/sphere_cloud3d.blood) stores four floats per sphere (center, radius). Build with `push` or `from_packed`; [Scene3D.sphere_cloud](../../../src/scene/scene3d.blood) traces analytic spheres on Metal. Use an orthogonal transform with uniform positive scale and scalar material properties. UV maps are skipped. Linux and Windows skip the clouds.

## Bring in an asset

[Mesh3D.obj](../../../src/geometry/io/obj3d.blood) takes text: one mesh, convex faces, flat fallback normals. Bind the finish separately. For [glTF](../../../src/geometry/io/gltf3d.blood), `Geometry3D.glb` reads a local mesh library; `glb_scene` composes default-scene placement. `gltf_scene` takes JSON bytes, literal buffer URI and caller-provided BIN bytes. Expect one buffer, dense triangles, embedded PNG/JPEG on `TEXCOORD_0`. `COLOR_0` is already linear. Respect per-primitive materials even when mesh IDs repeat.

Check handedness, units, silhouette and foot contact in a neutral pass. For an interchange check, `./target/celadon --export-glb target/cup.glb --at f57` exports [static instances](../../../src/geometry/io/glb_export.blood). Judge the moving camera, light transport and grade in the film.
