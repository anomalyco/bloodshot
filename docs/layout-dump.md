# CPU layout telemetry

`./target/copper_relay --dump-layout f0,f1 --json` returns a `frames` array.
A single timestamp returns the frame object directly. Each frame has a `draw_hash`
even without tags. `views[i]` names and summarizes `tags[i]` in declaration order;
read the corresponding tag for its rectangles and layer. Duplicate names are allowed.

## Spatial queries

`Stage.tag` records a rectangle without opening a scope. `parent_index` is the
zero-based index of the smallest-area tag whose `view_rect` fully contains this
one and is larger in at least one dimension. Shared edges are allowed. Ties go
to the earliest index; a parent may appear later. Equal rectangles, partial
overlaps and empty or nonfinite regions cannot parent each other. Roots and
invalid regions have `null` parents.

`run_count`, `box_count`, `tri_count` and `shader_count` count positive-area
intersections of each draw's axis-aligned bounds with the tag's `view_rect`.
All layers participate; overlapping views can count the same draw. Runs and
boxes use the dump's filtered, clipped `view_rect`. Stage triangles use the
bounds of their three camera- and layer-mapped vertices. `QUAD_OVERLAY`
triangles skip the camera and still receive the layer transform. Shader stamps use
their camera- and layer-mapped rectangles, one per stamp regardless of packed
size. Counts include offscreen intersections. These are layout estimates:
they ignore occlusion, layer opacity, triangle clips, lens and post effects.
Even an empty corner of a triangle's bounding box can contribute.

- `grid_mask` is a JSON integer, the union of cells touched with positive area
  by those intersections inside the logical viewport. Eight columns, five
  rows, bit `8*y+x`, from top left (0) to bottom right (39). Use `BigInt`
  for bitwise operations in JavaScript.
- `geometry_buckets` counts distinct tuples of draw family, full mapped width,
  height and box `radius` (zero for other families). Each length rounds to
  quarter points, half up, clamped to 0…1,048,575 quarter points. Position,
  color and text do not split buckets. Each triangle contributes separately.
- `curved_count` counts boxes with emitted `radius > 0` plus one per maximal
  sequence of at least two consecutive intersecting Stage triangles on the
  same layer and in the same coordinate space (world or overlay), with
  identical authored first vertices and each previous third
  vertex equal to the next second vertex. A missed triangle breaks the chain.
  Stage retains no shape IDs. This fan heuristic can count a triangulated
  rectangle, merge adjoining fans or miss reordered or differently tessellated
  curves. It cannot recover the number of authored paths.

For T tags and D draws the inspection uses O(T + D) scratch space, including
one set of distinct keys cleared and reused between views. Untagged frames
hash draws without storing draw records. Containment and membership take O(T² + TD)
comparisons. Grid work is independent of image resolution.

## Fingerprint byte order

`draw_hash` is 16 lowercase hex digits of 64-bit FNV-1a (offset
`cbf29ce484222325`, prime `1099511628211`, wrapping after each byte).
Concatenate **all emitted runs, then emitted boxes, then Stage triangles,
then Stage shader stamps**, preserving each buffer's order. No sorting by
layer, identifier or tag. This detects changes within those streams; the CPU
buffers cannot recover cross-family submission order or final GPU compositing.

Each record starts with the family byte (0 through 3 in the order above),
one layer byte (base 0, otherwise index + 1), then mapped bounds `x,y,w,h`.
Numbers are little-endian binary32 with signed zeros and nonfinite values
normalized to positive zero. Integers marked u32 are little-endian. Payloads:

1. Run: raw `size_milli`, face and align (three u32), RGBA bytes, then u32
   byte length and UTF-8 bytes of the JSON-encoded text including quotes.
2. Box: kind and flags (u32 each), radius, then fill, second ink and shadow
   as four numbers each.
3. Triangle: mapped `(x,y)` for A, B, C, then their three four-channel inks,
   then all four `TriInst.meta` words in order (u32 clip index, flags and two
   reserved words). The clip index enters the hash; the clip table does not.
4. Shader: u32 word count and numbers from `ShaderInst.pack_into(false, …)`.

Tags, frame number, images, UI-local triangles and other unlisted data do
not enter the hash. Equal records can swap undetected. Compare like builds
and font environments: measured geometry and shader packing can change.
Use picture comparison for rendered equivalence.
