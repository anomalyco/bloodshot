// Unavailable operations return the host failure sentinel. Never synthesize
// frames.
#define _GNU_SOURCE
#include "../mac/err_shared.h"
#include "trace/world.h"
void bloodshot_av_set_audio_duration(uint64_t, uint64_t) {}
uint64_t bloodshot_av_commit_captured(uint64_t) { return 0; }
uint64_t bloodshot_av_read_captured(uint64_t, const uint8_t *, uint64_t, uint8_t *, uint64_t) { return 0; }
uint64_t bloodshot_av_repeat_last(uint64_t) { return 0; }
uint64_t bloodshot_av_last_error(uint8_t *out, uint64_t cap) {
#ifdef _WIN32
  return bs_err_copy("Windows: av unavailable", 128, out, cap);
#else
  return bs_err_copy("Linux: av unavailable", 128, out, cap);
#endif
}
void bloodshot_av_set_headless_for_test(uint64_t) {}
uint64_t bloodshot_av_gui_available(void) { return 0; }
uint64_t bloodshot_av_open_with_bitrate(
    const uint8_t *, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t,
    uint64_t, uint32_t, uint32_t, uint64_t, const uint8_t *, uint64_t) {
  return 0;
}
uint64_t bloodshot_av_open_ex(
    const uint8_t *, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t,
    uint64_t, uint64_t, const uint8_t *, uint64_t) {
  return 0;
}
uint64_t bloodshot_av_write_frame(uint64_t, const uint8_t *, uint64_t) { return 0; }
uint64_t bloodshot_av_finish(uint64_t) { return 0; }
uint64_t bloodshot_av_abort(uint64_t) { return 0; }
uint64_t bloodshot_canvas_background(
    const void *, uint64_t, const void *, uint64_t, const void *, uint64_t,
    const float *, uint64_t, const void *, uint64_t, const uint64_t *, uint64_t,
    const float *, uint64_t) {
  return 0;
}
uint64_t bloodshot_canvas_filtered(
    uint64_t, uint64_t, uint32_t, const void *, uint64_t, const void *, uint64_t) {
  return 0;
}
uint64_t bloodshot_cinema_last_gpu_ns(void) { return 0; } // CPU reference pass, no GPU timestamp

// The projected PNG card bank currently uses Metal texture arrays.
uint64_t bloodshot_canvas_card_source(uint32_t, const uint8_t *, uint64_t) { return 0; }
uint64_t bloodshot_canvas_cards(const float *, uint64_t) { return 0; }
#pragma GCC visibility push(hidden)
void bs_canvas_set_error(const char *msg);
#pragma GCC visibility pop
static uint64_t stage_canvas_result(const char *err) {
  bs_canvas_set_error(err);
  return err ? 0u : 1u;
}
// Validate and stage PassReveal3D parameters for the active Scene3D
// (rendered by the Linux/Windows CPU tracer; unsupported on wgpu/WGSL).
uint64_t bloodshot_canvas_pass_reveal(const float *p, uint64_t n) {
  return stage_canvas_result(pt_reveal_stage(p, n));
}
// Validate and stage analytic SphereCloud3D side-tables for the active Scene3D
// (rendered by the Linux/Windows CPU tracer; unsupported on wgpu/WGSL).
uint64_t bloodshot_canvas_spheres(const float *spheres, uint64_t ns,
                                  const uint32_t *ext, uint64_t ne,
                                  const uint32_t *spans, uint64_t nsp,
                                  const float *materials, uint64_t nm) {
  return stage_canvas_result(pt_spheres_stage(spheres, ns, ext, ne, spans, nsp, materials, nm));
}
// Validate and stage the MatExt side-table for the active Scene3D
// (rendered by the Linux/Windows CPU tracer; unsupported on wgpu/WGSL).
uint64_t bloodshot_canvas_mat_ext(const uint32_t *exts, uint64_t nexts,
                                  const uint32_t *ext_of_draw, uint64_t ndraws) {
  return stage_canvas_result(pt_mat_ext_stage(exts, nexts, ext_of_draw, ndraws));
}
// Validate and stage heterogeneous Medium3D side-tables for the active Scene3D
// (rendered by the Linux/Windows CPU tracer; unsupported on wgpu/WGSL).
uint64_t bloodshot_canvas_mediums(const uint32_t *mediums, uint64_t nmed) {
  return stage_canvas_result(pt_mediums_stage(mediums, nmed));
}
// Viewer primary-hit draw_index outline cache is currently Metal-only.
uint32_t bloodshot_scene3d_outline(uint32_t, uint32_t, uint32_t, uint8_t *, size_t) { return 0u; }

uint32_t bloodshot_viewer_slice(uint32_t) { return 0u; }
// Sets the active full-frame physical-pixel trace scissor (0 width/height clears it).
// Honored by the Linux/Windows CPU tracer; wgpu renders the full frame and slices.
void bloodshot_pathtrace_region(uint32_t x, uint32_t y, uint32_t w, uint32_t h) {
  pt_set_region(x, y, w, h);
}
// Single-pixel CPU light-attribution probe shared by Linux and Windows.
uint64_t bloodshot_pathtrace_pick(
    const float *v, uint64_t nv, const uint32_t *i, uint64_t ni,
    const uint32_t *s, uint64_t ns, const uint32_t *maps, uint64_t nm,
    const float *p, uint64_t np, uint32_t patch_mesh, const float *patch_tail, uint64_t patch_len,
    const uint32_t *mat_exts, uint64_t nme, const uint32_t *ext_of_draw, uint64_t neod,
    uint32_t w, uint32_t h, uint32_t px, uint32_t py, float *out, uint64_t out_len) {
  static _Thread_local Scene picker;
  const bool slices_ok = (!nv || v) && (!ni || i) && (!ns || s) && (!nm || maps) &&
                         (!np || p) && (!patch_len || patch_tail) &&
                         (!nme || mat_exts) && (!neod || ext_of_draw);
  if (!slices_ok) return stage_canvas_result("invalid Scene3D pick slice");
  const char *err = pt_mat_ext_pending(mat_exts, nme, ext_of_draw, neod);
  if (err) return stage_canvas_result(err);
  Patch pose = { .data = patch_tail, .n = patch_len, .mesh = patch_mesh };
  Input in = { v, i, s, maps, p, nv, ni, ns, nm, np };
  err = pt_prepare(&picker, in, patch_len > 0 ? &pose : NULL, 0);
  pt_mat_ext_clear_pending();
  if (!err) err = pt_pick(&picker, ext_of_draw, neod, w, h, px, py, out, out_len);
  return stage_canvas_result(err);
}

// Shared by Linux and Windows. Return the byte count of the diagnostic.
uint64_t bloodshot_liquid_step(const float *, uint64_t, const float *, uint64_t,
                               float *, uint64_t, double *, uint64_t, uint8_t *err, uint64_t cap) {
    return bs_err_copy("Sparse GPU liquid requires Metal on macOS", 64, err, cap);
}

uint64_t bloodshot_liquid_surface(const float *, uint64_t, const uint32_t *, uint64_t,
                                  const uint64_t *, uint64_t, const float *, uint64_t,
                                  uint32_t *, uint64_t, uint64_t *, uint64_t, uint8_t *err, uint64_t cap) {
    return bs_err_copy("GPU liquid surfacing requires Metal on macOS", 64, err, cap);
}

uint64_t bloodshot_liquid_surface_read(uint64_t, float *, uint64_t, uint32_t *, uint64_t) {
    return 0;
}

#ifdef _WIN32
// Windows keeps the synchronous 8-bit PNG export path; open returns 0 so
// PngBatchWriter falls back cleanly without a native queue.
uint64_t bloodshot_image_png_queue_open(void) { return 0; }
uint64_t bloodshot_image_png_queue_submit(
    uint64_t, const uint8_t *, uint64_t, const uint8_t *, uint64_t,
    const uint8_t *, uint64_t, uint64_t, uint64_t, uint32_t) {
  return 0;
}
uint64_t bloodshot_image_png_queue_reap(uint64_t, uint32_t) { return 0; }
void bloodshot_image_png_queue_close(uint64_t) {}
#else
// Linux keeps the headless ui.Window PNG path (and image_png_queue_* for batches);
// return 2 so callers fall back cleanly.
uint64_t bloodshot_image_write_png_slice(
    const uint8_t *, uint64_t, const uint8_t *, uint64_t,
    uint64_t, uint64_t, uint32_t) {
  return 2;
}
#endif
