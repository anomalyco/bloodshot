// Unavailable operations return the host failure sentinel. Never synthesize
// frames.
#define _GNU_SOURCE
#include "../mac/err_shared.h"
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

#if defined(_WIN32)
uint64_t bloodshot_canvas_try_batch(
    const void *, uint64_t, const void *, uint64_t, const void *, uint64_t,
    uint64_t, const uint64_t *, uint64_t) {
  return 0;
}

uint64_t bloodshot_canvas_select(uint32_t slot) { return slot == 0; }
void bloodshot_canvas_release_children(void) {}
uint64_t bloodshot_canvas_bind_child(uint32_t, uint64_t, uint64_t) { return 0; }
uint64_t bloodshot_canvas_luts(const float *, uint64_t len) { return len == 0; }
uint64_t bloodshot_canvas_surfaces(const float *, uint64_t len) { return len == 0; }
uint64_t bloodshot_canvas_aov_map(
    uint32_t slot, uint32_t width, uint32_t height, uint32_t channels,
    const uint8_t *pixels, uint64_t len) {
  (void)pixels;
  // The clear form (all-zero geometry) always succeeds so callers can drain slots.
  return (slot < 16u && !width && !height && !channels && !len) ? 1u : 0u;
}
uint64_t bloodshot_canvas_fx_stats(uint32_t reset, uint64_t *out, uint64_t cap) {
  (void)reset;
  if (cap > 0uLL && !out) return 0u;
  if (cap > 0uLL && cap < 6uLL) return 0u;
  if (cap >= 6uLL) {
    for (uint64_t i = 0uLL; i < 6uLL; i++) out[i] = 0uLL;
  }
  return 1u;
}
uint64_t bloodshot_canvas_arm_adjustment(
    float, int32_t, const float *, uint64_t, const float *, uint64_t, uint32_t) {
  return 0;
}
uint64_t bloodshot_exr_plate_open_seq(uint32_t, int64_t, uint64_t, const uint8_t *, uint64_t, const uint8_t *, uint64_t) { return 0; }
uint64_t bloodshot_exr_plate_open_stream(const uint8_t *, uint64_t, const uint8_t *, uint64_t, const uint8_t *, uint64_t,
  const uint8_t *, uint64_t, const uint8_t *, uint64_t, const uint8_t *, uint64_t, int64_t, uint64_t, const uint32_t *,
  uint64_t) { return 0; }
void bloodshot_exr_plate_close(uint64_t) {}
uint64_t bloodshot_exr_plate_prefetch(uint64_t, uint64_t, uint64_t, uint32_t, uint32_t) { return 0; }
uint64_t bloodshot_exr_plate_bind(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t) { return 0; }
uint64_t bloodshot_canvas_exr_plate(uint64_t, uint64_t, float) { return 0; }
#endif

// The projected PNG card bank currently uses Metal texture arrays.
uint64_t bloodshot_canvas_card_source(uint32_t, const uint8_t *, uint64_t) { return 0; }
uint64_t bloodshot_canvas_cards(const float *, uint64_t) { return 0; }
// Pass reveal-pulse compositing is currently Metal-only; pass through beauty cleanly.
uint64_t bloodshot_canvas_pass_reveal(const float *p, uint64_t n) {
  return (n == 0u || (p != NULL && n == 20u)) ? 1u : 0u;
}
// Hardware MetalRT sphere clouds are currently Metal-only; validate and skip cleanly.
uint64_t bloodshot_canvas_spheres(const float *spheres, uint64_t ns,
                                     const uint32_t *spans, uint64_t nsp,
                                     const float *materials, uint64_t nm) {
  if ((ns > 0u && !spheres) || (nsp > 0u && !spans) || (nm > 0u && !materials)) return 0u;
  if ((ns % 4u) != 0u || (nsp % 2u) != 0u || nm != (nsp / 2u) * 104u) return 0u;
  const uint64_t total = ns / 4u;
  for (uint64_t c = 0u; c + 1u < nsp; c += 2u) {
    if ((uint64_t)spans[c] > total || (uint64_t)spans[c + 1u] > total - (uint64_t)spans[c]) return 0u;
  }
  return 1u;
}
// Per-parameter MatExt texture-mask side-table is currently Metal-only; validate and skip cleanly.
uint64_t bloodshot_canvas_mat_ext(const uint32_t *exts, uint64_t nexts,
                                  const uint32_t *ext_of_draw, uint64_t ndraws) {
  if ((nexts > 0u && !exts) || (ndraws > 0u && !ext_of_draw)) return 0u;
  if ((nexts % 28u) != 0u) return 0u;
  const uint64_t count = nexts / 28u;
  for (uint64_t d = 0u; d < ndraws; ++d) {
    if ((uint64_t)ext_of_draw[d] > count) return 0u;
  }
  return 1u;
}
// Heterogeneous Medium3D side-table is currently Metal-only; validate and skip cleanly.
uint64_t bloodshot_canvas_mediums(const uint32_t *mediums, uint64_t nmed) {
  if ((nmed > 0u && !mediums) || (nmed % 24u) != 0u) return 0u;
  return 1u;
}
// Viewer primary-hit draw_index outline cache is currently Metal-only.
uint32_t bloodshot_scene3d_outline(uint32_t, uint32_t, uint32_t, uint8_t *, size_t) { return 0u; }

uint32_t bloodshot_viewer_slice(uint32_t) { return 0u; }
// Region-render scissor is a MetalRT optimization; other hosts render the full frame and slice.
void bloodshot_pathtrace_region(uint32_t, uint32_t, uint32_t, uint32_t) {}
// Single-pixel MetalRT light-attribution probe is currently Metal-only.
uint64_t bloodshot_pathtrace_pick(const float *, uint64_t, const uint32_t *, uint64_t,
                                  const uint32_t *, uint64_t, const uint32_t *, uint64_t,
                                  const float *, uint64_t, uint32_t, const float *, uint64_t,
                                  const uint32_t *, uint64_t, const uint32_t *, uint64_t,
                                  uint32_t, uint32_t, uint32_t, uint32_t, float *, uint64_t) {
  return 0u;
}
