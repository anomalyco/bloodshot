// MacroLens perspective warp and 64-tap disk bokeh; included once at the end of optics.h.
#pragma once

typedef struct {
  Plane src, mid;
  RGB u, v, normal;
  unsigned w, h;
  float focal, zoom, fnz, wp4, hp5, wp6, hp7, max_r, focus_z, focus_k, sheen;
  bool has_sheen;
} LensWarpJob;
static void lens_warp_row(void *ctx, unsigned y) {
  const LensWarpJob *j = ctx;
  const Plane src = j->src;
  const unsigned w = j->w, h = j->h;
  const float hf = (float)h, mx = (float)(w - 1u), my = (float)(h - 1u);
  const RGB u = j->u, v = j->v, normal = j->normal;
  const float focal = j->focal, zoom = j->zoom, fnz = j->fnz;
  const float wp4 = j->wp4, hp5 = j->hp5, wp6 = j->wp6;
  const float max_r = j->max_r, fz = j->focus_z, fk = j->focus_k, sheen = j->sheen;
  const bool has_sheen = j->has_sheen;
  const float ray_y = ((float)y + .5f - j->hp7) / hf;
  Pixel *restrict out = j->mid.v + (size_t)y * w;
  for (unsigned x = 0; x < w; x++) {
    RGB ray = {((float)x + .5f - wp6) / hf, ray_y, focal};
    float t = fnz / fmaxf(.00001f, dot(ray, normal));
    RGB pos = ray * t;
    pos.z -= focal;
    float a = dot(pos, u), b = dot(pos, v);
    float sx = wp4 + hf * a / zoom - .5f, sy = hp5 + hf * b / zoom - .5f;
    Pixel c;
    if (sx >= 0.f && sx < mx && sy >= 0.f && sy < my) {
      int ix = (int)sx, iy = (int)sy;
      float fa = sx - (float)ix, fb = sy - (float)iy;
      const Pixel *r0 = src.v + (size_t)iy * w + ix, *r1 = r0 + w;
      c = (r0[0] * (1.f - fa) + r0[1] * fa) * (1.f - fb) +
          (r1[0] * (1.f - fa) + r1[1] * fa) * fb;
    } else {
      c = bilinear(src, sx, sy);
    }
    if (has_sheen) {
      float q = (a * .62f + b * .78f + .18f) / .34f;
      c.rgb += sheen * expf(-q * q);
    }
    c.a = max_r * unit((fabsf(pos.z) - fz) * fk);
    out[x] = c;
  }
}
typedef struct {
  Plane mid;
  uint8_t *dst;
  const uint8_t *hud;
  const float *dx, *dy;
  unsigned w, h;
  float vig;
  bool has_hud;
} LensBokehJob;
static void lens_bokeh_row(void *ctx, unsigned y) {
  const LensBokehJob *j = ctx;
  const Plane mid = j->mid;
  const unsigned w = j->w, h = j->h;
  const float wf = (float)w, hf = (float)h, mx = (float)(w - 1u), my = (float)(h - 1u);
  const float fy = (float)y, by = (fy + .5f) / hf - .5f, by2 = by * by;
  const float vig2 = j->vig * 2.f;
  const bool has_hud = j->has_hud;
  const float *restrict dx = j->dx, *restrict dy = j->dy;
  const size_t off = (size_t)y * w;
  const Pixel *restrict mrow = mid.v + off;
  uint8_t *restrict drow = j->dst + 4 * off;
  const uint8_t *restrict hrow = has_hud ? j->hud + 4 * off : NULL;
  for (unsigned x = 0; x < w; x++) {
    Pixel c = mrow[x];
    float fx = (float)x, r = c.a;
    if (r > .5f) {
      RGB sum = {0};
      // Every disk tap satisfies |dx[k]|, |dy[k]| < 1, so strict clearance
      // keeps all 64 bilinear footprints inside [0, w - 1) x [0, h - 1).
      if (fx - r > 0.f && fx + r < mx && fy - r > 0.f && fy + r < my) {
        for (int k = 0; k < 64; k++) {
          float tx = fx + dx[k] * r, ty = fy + dy[k] * r;
          int ix = (int)tx, iy = (int)ty;
          float fa = tx - (float)ix, fb = ty - (float)iy;
          const Pixel *r0 = mid.v + (size_t)iy * w + ix, *r1 = r0 + w;
          sum += ((r0[0] * (1.f - fa) + r0[1] * fa) * (1.f - fb) +
                  (r1[0] * (1.f - fa) + r1[1] * fa) * fb).rgb;
        }
      } else {
        for (int k = 0; k < 64; k++)
          sum += edge(mid, fx + dx[k] * r, fy + dy[k] * r).rgb;
      }
      c.rgb = sum / 64.f;
    }
    float a = (fx + .5f) / wf - .5f;
    c.rgb *= 1.f - vig2 * (a * a + by2);
    c.a = 1.f;
    if (has_hud) {
      Pixel top = load(hrow + 4 * x);
      c = top + c * (1.f - top.a);
    }
    store(drow + 4 * x, c);
  }
}
uint64_t bloodshot_lens_apply_bgra_slice(uint8_t *dst, uint64_t bytes,
                                            const uint8_t *hud, uint64_t nh,
                                            uint32_t w, uint32_t h,
                                            const float *p, uint64_t np) {
  if (!w || !h || w > 8192 || h > 8192 || !dst || bytes < 4ull * w * h ||
      np < 16 || !p || (p[14] && (!hud || nh < 4ull * w * h)))
    return reject("invalid lens input");
  if (bs_consume_fault())
    return reject("MacroLens warp compute encoder unavailable");
  bool src_owned = false, mid_owned = false;
  Plane src = {layer_buf_get(1, (size_t)w * (size_t)h, &src_owned), (int)w, (int)h},
        mid = {layer_buf_get(2, (size_t)w * (size_t)h, &mid_owned), (int)w, (int)h};
  if (!src.v || !mid.v) {
    layer_buf_put(src.v, src_owned);
    layer_buf_put(mid.v, mid_owned);
    return 0;
  }
  load_plane(src, dst);
  float d = .01745329252f, cx = cosf(p[0] * d), sx = sinf(p[0] * d),
        cy = cosf(p[1] * d), sy = sinf(p[1] * d), cz = cosf(p[2] * d),
        sz = sinf(p[2] * d);
  RGB u = {cz * cy, sz * cy, -sy},
      v = {cz * sy * sx - sz * cx, sz * sy * sx + cz * cx, cy * sx},
      normal = cross(u, v);
  float focal = fmaxf(.2f, p[8]), zoom = fmaxf(.05f, p[3]);
  bool fin_pose = isfinite(p[0]) && isfinite(p[1]) && isfinite(p[2]) &&
                  isfinite(p[6]) && isfinite(p[7]) && isfinite(p[8]);
  LensWarpJob wj = {
      .src = src, .mid = mid, .u = u, .v = v, .normal = normal, .w = w, .h = h,
      .focal = focal, .zoom = zoom, .fnz = focal * normal.z,
      .wp4 = w * p[4], .hp5 = h * p[5], .wp6 = w * p[6], .hp7 = h * p[7],
      .max_r = fminf(96, p[9]), .focus_z = p[10], .focus_k = p[11],
      .sheen = p[13], .has_sheen = p[13] != 0.f || !fin_pose,
  };
  bool par = (uint64_t)w * (uint64_t)h >= 16384u;
  if (par) bs_rows(h, lens_warp_row, &wj);
  else for (unsigned y = 0; y < h; y++) lens_warp_row(&wj, y);
  float dx[64], dy[64];
  for (int j = 0; j < 64; j++) {
    float r = sqrtf((j + .5f) / 64);
    dx[j] = r * cosf(j * 2.399963f);
    dy[j] = r * sinf(j * 2.399963f);
  }
  LensBokehJob bj = {
      .mid = mid, .dst = dst, .hud = hud, .dx = dx, .dy = dy,
      .w = w, .h = h, .vig = p[12], .has_hud = p[14] != 0.f,
  };
  if (par) bs_rows(h, lens_bokeh_row, &bj);
  else for (unsigned y = 0; y < h; y++) lens_bokeh_row(&bj, y);
  layer_buf_put(mid.v, mid_owned);
  layer_buf_put(src.v, src_owned);
  return 1;
}
