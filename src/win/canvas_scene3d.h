// Included by src/win/canvas.c. Scene3D staging and linear path-trace entry
// points, mirroring src/linux/canvas.c. Snapshot the pose and all borrowed
// geometry before returning to Blood.
#pragma once
#include "../gpu/pathtrace_mat_ext_abi.h"

static bool win_scene3d_backend_ok(void) {
  const char *mode = getenv("BLOODSHOT_TRACE");
  if (!mode || strcmp(mode, "wgpu") != 0) return true;
  if (!win_ensure()) {
    if (!frame.error[0])
      bs_err_set(frame.error, sizeof frame.error, "cannot initialize the Windows wgpu device");
    return false;
  }
  if (win.fxc) {
    fail("Scene3D wgpu tracing on D3D12 requires dxcompiler.dll (DXC); FXC cannot compile the path-tracer shader (place dxcompiler.dll on PATH, use Vulkan, or set BLOODSHOT_TRACE=cpu)");
    return false;
  }
  return true;
}

static uint64_t stage_plate(Input in, const Patch *patch) {
  if (selected) return fail("a project precomp cannot stage Scene3D geometry");
  if (!win_scene3d_backend_ok()) {
    frame.film.traced = false;
    return 0;
  }
  const float *ep = in.p;
  float *owned = NULL;
  char oerr[160] = {0};
  if (!bs_trace_apply_env_overrides(in.p, in.np, &ep, &owned, oerr, sizeof(oerr))) {
    frame.film.traced = false;
    return fail(oerr);
  }
  in.p = ep;
  const char *err = pt_prepare(&frame.film.scene, in, patch, 0);
  free(owned);
  frame.film.traced = !err;
  return err ? fail(err) : 1;
}
uint64_t bloodshot_canvas_scene3d(
    const float *v, uint64_t nv, const uint32_t *i, uint64_t ni,
    const uint32_t *s, uint64_t ns, const uint32_t *maps, uint64_t nm,
    const float *p, uint64_t np) {
  return stage_plate((Input){v, i, s, maps, p, nv, ni, ns, nm, np}, NULL);
}
uint64_t bloodshot_canvas_scene3d_sampled(
    const float *v, uint64_t nv, const uint32_t *i, uint64_t ni,
    const uint32_t *s, uint64_t ns, const uint32_t *maps, uint64_t nm,
    const float *p, uint64_t np, uint32_t mesh, const float *tail, uint64_t nt) {
  return stage_plate((Input){v, i, s, maps, p, nv, ni, ns, nm, np}, &(Patch){tail, nt, mesh});
}
uint64_t bloodshot_pathtrace_control(
    const float *v, uint64_t nv, const uint32_t *i, uint64_t ni,
    const uint32_t *s, uint64_t ns, const uint32_t *maps, uint64_t nm,
    const float *p, uint64_t np, uint32_t w, uint32_t h, uint32_t control,
    float *out, uint64_t len) {
  static _Thread_local Scene sensor;
  frame.error[0] = 0;
  if (!out || !w || !h || (uint64_t)w * h > len / 4)
    return fail("invalid Scene3D linear readback size");
  if (!win_scene3d_backend_ok()) return 0;
  const float *ep = p;
  float *owned = NULL;
  char oerr[160] = {0};
  if (!bs_trace_apply_env_overrides(p, np, &ep, &owned, oerr, sizeof(oerr))) return fail(oerr);
  Input in = {v, i, s, maps, ep, nv, ni, ns, nm, np};
  const char *e = pt_prepare(&sensor, in, NULL, control);
  free(owned);
  if (!e) e = pt_render(&sensor, w, h, NULL, out);
  return e ? fail(e) : 1;
}
uint64_t bloodshot_pathtrace_linear(
    const float *v, uint64_t nv, const uint32_t *i, uint64_t ni,
    const uint32_t *s, uint64_t ns, const uint32_t *maps, uint64_t nm,
    const float *p, uint64_t np, uint32_t w, uint32_t h, float *out, uint64_t len) {
  return bloodshot_pathtrace_control(v, nv, i, ni, s, ns, maps, nm, p, np, w, h, 0, out, len);
}
uint64_t bloodshot_pathtrace_linear_reveal(
    const float *v, uint64_t nv, const uint32_t *i, uint64_t ni,
    const uint32_t *s, uint64_t ns, const uint32_t *maps, uint64_t nm,
    const float *p, uint64_t np, const float *reveal, uint64_t nr,
    uint32_t w, uint32_t h, float *out, uint64_t len) {
  if (nr != 0u && (!reveal || nr != 20u)) return fail("Scene3D pass reveal expects 0 or 20 floats");
  return bloodshot_pathtrace_control(v, nv, i, ni, s, ns, maps, nm, p, np, w, h, 0, out, len);
}
uint64_t bloodshot_pathtrace_linear_spheres(
    const float *v, uint64_t nv, const uint32_t *i, uint64_t ni,
    const uint32_t *s, uint64_t ns, const uint32_t *maps, uint64_t nm,
    const float *p, uint64_t np, const float *spheres, uint64_t nsp_f,
    const uint32_t *sp_ext, uint64_t nsp_e,
    const uint32_t *sp_spans, uint64_t nsp_s, const float *sp_mats, uint64_t nsp_m,
    uint32_t w, uint32_t h, float *out, uint64_t len) {
  if ((nsp_f > 0u && !spheres) || (nsp_e > 0u && !sp_ext) ||
      (nsp_s > 0u && !sp_spans) || (nsp_m > 0u && !sp_mats) ||
      (nsp_f % 4u) != 0u || (nsp_s % 2u) != 0u || nsp_s / 2u > UINT64_MAX / 104u ||
      nsp_m != (nsp_s / 2u) * 104u ||
      (nsp_e != 0u && (nsp_f / 4u > UINT64_MAX / 12u ||
       (nsp_e != (nsp_f / 4u) * 4u && nsp_e != (nsp_f / 4u) * 8u && nsp_e != (nsp_f / 4u) * 12u))))
    return fail("invalid Scene3D sphere cloud slices");
  return bloodshot_pathtrace_control(v, nv, i, ni, s, ns, maps, nm, p, np, w, h, 0, out, len);
}
uint64_t bloodshot_pathtrace_linear_mat_ext(
    const float *v, uint64_t nv, const uint32_t *i, uint64_t ni,
    const uint32_t *s, uint64_t ns, const uint32_t *maps, uint64_t nm,
    const float *p, uint64_t np, const uint32_t *exts, uint64_t nexts,
    const uint32_t *ext_of_draw, uint64_t ndraws,
    uint32_t w, uint32_t h, float *out, uint64_t len) {
  if ((nexts > 0u && !exts) || (ndraws > 0u && !ext_of_draw) || (nexts % BS_MAT_EXT_WORDS) != 0u)
    return fail("invalid Scene3D MatExt slices");
  return bloodshot_pathtrace_control(v, nv, i, ni, s, ns, maps, nm, p, np, w, h, 0, out, len);
}
uint64_t bloodshot_pathtrace_linear_mediums(
    const float *v, uint64_t nv, const uint32_t *i, uint64_t ni,
    const uint32_t *s, uint64_t ns, const uint32_t *maps, uint64_t nm,
    const float *p, uint64_t np, const uint32_t *exts, uint64_t nexts,
    const uint32_t *ext_of_draw, uint64_t ndraws,
    const uint32_t *mediums, uint64_t nmed,
    uint32_t w, uint32_t h, float *out, uint64_t len) {
  if ((nexts > 0u && !exts) || (ndraws > 0u && !ext_of_draw) || (nexts % BS_MAT_EXT_WORDS) != 0u ||
      (nmed > 0u && !mediums) || (nmed % 24u) != 0u)
    return fail("invalid Scene3D MatExt/Medium3D slices");
  return bloodshot_pathtrace_control(v, nv, i, ni, s, ns, maps, nm, p, np, w, h, 0, out, len);
}
uint64_t bloodshot_pathtrace_chart(const float *c, uint64_t nc, float *out, uint64_t n) {
  frame.error[0] = 0;
  const char *e = pt_chart(c, nc, out, n);
  return e ? fail(e) : 1;
}
