# Writing portable stamps

The authoring boundary is `CustomShaderSpec.source()` / `FieldTable.add` in
`src/shading/stamps/`, **not** a second parser for the film or a list of built-in shaders.
Keep using the shared MSL preamble, `BmCustomUni`, entry points, binding
numbers and packing. The Mac compiles Metal. Linux and Windows lower this
subset to HLSL, compile it with `glslc` and submit SPIR-V to wgpu. Linux
uses Vulkan. Windows borrows the D3D12 canvas device for BGRA stamps, maps
and fields. Its canvas has no scene-linear base pass. Both hosts need glslc
at run time, not Python or a C compiler. Set `BLOODSHOT_GPU_INFO=1` to
see adapter, registration and shared bake decisions. Registration errors
include the entry, translator, compiler or device diagnostic and stop the
render. There is no substitute image or CPU evaluation of shader text.

* `device uchar4*` is BGRA, `device half4*` is scene-linear RGBA. Write your
  own pixel at `(u.x0,u.y0)+gid`. Use a `device const` snapshot (buffer 2)
  for spatial reads, not the destination. A `texture2d<float>` at 0 reads
  PNG data **codes**; 1 on a display kernel reads this tap's linear plate.
  Use `.read`, `.sample` with a `constexpr sampler`, `.get_width/height`,
  `.get_array_size` and `level`. Normalized or pixel coordinates, linear
  and nearest filtering, repeat or clamp-to-edge. Use explicit sampler
  settings. Value math is float32 (including half intermediates); half4
  writes round to binary16. Use explicit integer casts for sign changes.
* A linear view with two `texture3d<half>` inputs at slots 0 and 1 runs
  `<entry>_density` (writes 0) and `<entry>_light` (reads 0, writes 1)
  for each shutter tap. Both use `constant BmCustomUni &` at buffer 1
  and `uint3` coordinates. The grids are 160×96×128 with eight mip levels.
  Slot 0 keeps RG, slot 1 RGBA. Use normalized coordinates, clamp-to-edge
  or clamp-to-zero, `.get_depth()` and explicit `level`. The texture views
  and packing buffer are shared within a thread, with each exposure
  replacing the entire contents.
* Field authoring and binding tables: `src/shading/stamps/field.blood`. Full NPOT
  mip chains precede consumers. Step then detail use separate clocks; the
  two float4 work planes alternate, tick 0 must initialize from scratch.
  Write only the current cell and observation, use earlier tracer slices.
  An optional index supplies two words per model float. Scatter writes
  integer `atomic_fetch_add_explicit` or `atomic_store_explicit` with
  `memory_order_relaxed`; only use stores with one writer. The deposit
  plane is cleared before **each** exposure, including isolated seeks.
  Compiled model, static planes, histories and index are shared by exact
  bake/input bytes, dimensions and clocks; view edits never modify them.
* This is **not general Metal** or a sandbox for untrusted programs. Use
  the studio's scalar/vector math, ordinary structs, helpers, `thread T&`,
  simple typedefs, `device const float*` spans and bounded integer `for`
  loops with ++/--. No general C++ pointers, unbounded loops, barriers,
  external includes, custom resource declarations, additional namespaces
  or user compiler flags. Literal BM_ feature switches are supported. The
  host checks dimensions, clocks, active entry bindings and capacities;
  authors own finite math, indices, initialization, race freedom and total
  shader work. Do not shadow pointer names or use nonlocal output writes.
* Linux limits: 512 KiB per source, 15 s glslc per entry, 65,536 iterations
  per loop (including data-dependent bounds), 64 immutable view handles
  per thread, 512 MiB accounted persistent stamp payloads, 128 MiB per
  storage binding including **the combined field plane arena and clock
  scratch**. RGBA16F base, cover, derived, gather and tape take 8 bytes per
  sample (include mips on static surfaces); tracer and detail use 4 bytes,
  state 32 bytes per cell of the larger grid. Scale recording resolution
  and duration at authoring time for this budget. Large Metal surveys do
  not silently shrink. Handles are local to the render thread, not cache
  keys to persist across processes.

Exercise with `./scripts/bloodshot test --only gpu_custom_tests --only gpu_map_tests
--only gpu_field_tests --only gpu_flood_tests --only gpu_rapids_tests --only gpu_hdr_tests --only gpu_cloud_tests`
from the repo root. The small production Watershed survey, two independent
fluid stencils and byte tests require real dispatches, not just compilation.
