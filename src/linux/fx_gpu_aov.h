// Fragment of fx_gpu.c, included after the pass helpers: the overflow pass
// encoders split out of fx_gpu.c to respect the file-size caps. Hosts the
// glow pyramid (tag 10), light_wrap (tag 17), the version-keyed dirty AOV
// slot upload, and the 2.5D AOV encoders (tags 20..23).
// aov0/aov1 bind read-only; the same buffer may legally occupy both slots.

// Display-referred glow pyramid (fx_glow.h): grid[0] at 0..w*h floats of
// buf_f, rows scratch at w*h, octave tiles consecutively at 2*w*h. The CPU
// placement loop is replicated exactly, including the 2*pad first octave.
typedef struct {
  uint32_t off, cols, lines, w_, h_;
} FxTile;
static bool fx_glow(FxEnc *e, const float *p, float mix) {
  const uint32_t w = e->spec->w, h = e->spec->h;
  float r = fx_clamp(p[7], 0, 512);
  float octaves = .5f * log2f(1 + r * r * .25f);
  float u6 = fx_unit(p[6]);
  float tr = fx_unit(p[3]) * u6, tg = fx_unit(p[4]) * u6, tb = fx_unit(p[5]) * u6;
  float ta = fmaxf(tr, fmaxf(tg, tb));
  float threshold = fx_unit(p[1]), knee = fx_clamp(p[2], 0, threshold);
  if (octaves == 0 || ta == 0 || !(p[9] > 0) || (threshold == 1 && knee == 0))
    return true;
  uint32_t pad_x = w / 24, pad_y = h / 24;
  if (pad_x > 3) pad_x = 3;
  if (pad_y > 3) pad_y = 3;
  float ratio = exp2f(1 - 2 * fx_unit(p[8]));
  FxTile tile[9];
  tile[0].off = 0; tile[0].cols = w; tile[0].lines = h;
  tile[0].w_ = w; tile[0].h_ = h;
  float weight[8], energy = 1;
  uint32_t W = w, H = h, x = 0, y = 0, row = 0, n = 0, atlas = 2u * w * h;
  while (n < 8 && (float)n < octaves) {
    W = (W + 1) / 2; H = (H + 1) / 2;
    uint32_t cols = W + 2 * pad_x, lines = H + 2 * pad_y;
    if (x + cols > w) { x = 0; y += row; row = 0; }
    if (y + lines > h) break;
    weight[n] = energy * fminf(1, octaves - n);
    n++;
    tile[n].off = atlas; tile[n].cols = cols; tile[n].lines = lines;
    tile[n].w_ = W; tile[n].h_ = H;
    atlas += cols * lines;
    energy *= ratio; x += cols;
    if (row < lines) row = lines;
    if (W == 1 && H == 1) break;
  }
  if (!n) return true;
  { BsFxUniform *U = fx_slot(e); if (!U) return false;
    U->u[0] = w; U->u[1] = h; U->f[0] = threshold; U->f[1] = knee;
    if (!fx_ga(e, BS_FX_PIPE_GLOW_EXTRACT, e->cur, e->alt, w, h)) return false; }
  for (unsigned lev = 0; lev < n; lev++) {
    uint32_t cols = tile[lev + 1].cols, lines = tile[lev + 1].lines;
    uint32_t px = lev == 0 ? 2 * pad_x : pad_x, py = lev == 0 ? 2 * pad_y : pad_y;
    { BsFxUniform *U = fx_slot(e); if (!U) return false;
      U->u[0] = tile[lev].cols; U->u[1] = tile[lev].lines; U->u[2] = tile[lev].off;
      U->u[3] = w * h; U->u[4] = cols; U->u[5] = px;
      if (!fx_gf(e, BS_FX_PIPE_GLOW_ACROSS, e->alt, cols, tile[lev].lines)) return false; }
    { BsFxUniform *U = fx_slot(e); if (!U) return false;
      U->u[0] = cols; U->u[1] = lines; U->u[2] = w * h; U->u[3] = tile[lev + 1].off;
      U->u[4] = tile[lev].lines; U->u[5] = py;
      if (!fx_gf(e, BS_FX_PIPE_GLOW_REDUCE, e->alt, cols, lines)) return false; }
  }
  float total = 0;
  for (unsigned c = n; c >= 1; c--) {
    total += weight[c - 1];
    if (c > 1) {
      BsFxUniform *U = fx_slot(e); if (!U) return false;
      U->u[0] = tile[c - 1].cols; U->u[1] = tile[c - 1].lines; U->u[2] = tile[c - 1].off;
      U->u[5] = tile[c].off; U->u[6] = tile[c].cols; U->u[7] = tile[c].lines;
      U->u[8] = pad_x; U->u[9] = pad_y; U->f[0] = total / (total + weight[c - 2]);
      if (!fx_gf(e, BS_FX_PIPE_GLOW_MERGE_MID, e->alt, tile[c - 1].cols, tile[c - 1].lines))
        return false;
    } else {
      BsFxUniform *U = fx_slot(e); if (!U) return false;
      U->u[0] = w; U->u[1] = h; U->u[5] = tile[1].off;
      U->u[6] = tile[1].cols; U->u[7] = tile[1].lines;
      U->u[8] = 2 * pad_x; U->u[9] = 2 * pad_y;
      U->f[0] = tr; U->f[1] = tg; U->f[2] = tb; U->f[3] = ta;
      U->f[4] = fminf(p[9], 16) * fminf(1, octaves);
      U->f[5] = fx_clamp(p[10], .5f, 2); U->f[6] = mix;
      if (!fx_ga(e, BS_FX_PIPE_GLOW_MERGE_FINAL, e->cur, e->alt, w, h)) return false;
    }
  }
  return true;
}

// Exposed-light transfer (fx_wrap.h): wrap_h rasterizes cover/donor + the
// horizontal filter into light (b2) and mass (b5); wrap_v folds vertically
// and updates cur in place. u0=(w,h,reach,backdrop_zero) f0=(ax,ay,bx,by)
// f1=(xx,xy,yx,yy) f2=(radius,edge,strength,slope) u1=(lighten,matte).
static float fx_wrap_scale(float x) {
  return fabsf(x) >= .001f ? x : (x < 0 ? -.001f : .001f);
}
static bool fx_wrap(FxEnc *e, const float *p) {
  const BsFxGpuSpec *s = e->spec;
  float radius = fx_clamp(p[2], 0, 64), edge = fx_clamp(p[3], 0, 64);
  float strength = edge != 0 ? fx_unit(p[1]) * fx_unit(radius) : 0;
  if (strength == 0 && p[6] == 0) return true;
  unsigned reach = (unsigned)ceilf(fmaxf(radius, edge));
  const float *pose = s->inputs->forward;
  float ax = pose[5], ay = pose[6], bx = pose[5] + pose[0], by = pose[6] + pose[1];
  float xx, xy, yx, yy;
  if (pose[14] == 1) {
    xx = pose[10]; xy = pose[11]; yx = pose[12]; yy = pose[13];
  } else {
    float angle = pose[4] * .01745329252f, c = cosf(angle), sn = sinf(angle);
    float sx = fx_wrap_scale(pose[2]), sy = fx_wrap_scale(pose[3]);
    xx = c * sx; xy = -sn * sy; yx = sn * sx; yy = c * sy;
  }
  { Storage a = {e->g->aux, e->g->aux ? wgpuBufferGetSize(e->g->aux) : 0};
    if (!bs_reserve(&e->loan, &a, 8ull * s->w * s->h, WGPUBufferUsage_Storage |
                    WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst))
      return fx_err(s, e->loan.error[0] ? e->loan.error : "cannot allocate light wrap field");
    e->g->aux = a.handle; }
  BsFxUniform U = {0};
  U.u[0] = s->w; U.u[1] = s->h; U.u[2] = reach;
  U.u[3] = s->backdrop_zero ? 1u : 0u;
  U.u[4] = p[5] != 0; U.u[5] = p[6] != 0;
  U.f[0] = ax; U.f[1] = ay; U.f[2] = bx; U.f[3] = by;
  U.f[4] = xx; U.f[5] = xy; U.f[6] = yx; U.f[7] = yy;
  U.f[8] = radius; U.f[9] = edge;
  U.f[10] = strength; U.f[11] = exp2f(-2 * fx_clamp(p[4], -1, 1));
  { BsFxUniform *S = fx_slot(e); if (!S) return false; *S = U; }
  { WGPUBindGroupEntry ent[4];
    ent[0] = fx_bind(1, e->cur, 0, 0); ent[1] = fx_bind(2, e->alt, 0, 0);
    ent[2] = fx_bind(4, s->backdrop_zero ? e->g->dummy : s->backdrop, 0, 0);
    ent[3] = fx_bind(5, e->g->aux, 0, 0);
    if (!fx_run(e, BS_FX_PIPE_WRAP_H, L_WRAP_H, ent, 4, s->w, s->h)) return false; }
  { BsFxUniform *S = fx_slot(e); if (!S) return false; *S = U; }
  { WGPUBindGroupEntry ent[3];
    ent[0] = fx_bind(1, e->cur, 0, 0); ent[1] = fx_bind(2, e->alt, 0, 0);
    ent[2] = fx_bind(5, e->g->aux, 0, 0);
    return fx_run(e, BS_FX_PIPE_WRAP_V, L_WRAP_V, ent, 3, s->w, s->h); }
}

static WGPUBuffer fx_aov_slot(FxEnc *e, unsigned slot) {
  const BsAovMaps *maps = e->spec->inputs ? e->spec->inputs->aov : NULL;
  if (!maps || !maps->slot[slot].data) {
    snprintf(e->loan.error, sizeof e->loan.error, "AOV map slot %u is unavailable", slot);
    return NULL;
  }
  const BsAovMap *m = &maps->slot[slot];
  BsFxAovGpu *gpu = &e->g->aov[slot];
  if (gpu->buf && gpu->version == m->version && gpu->size >= m->padded)
    return gpu->buf;
  Storage s = {gpu->buf, gpu->size};
  if (!bs_reserve(&e->loan, &s, m->padded,
                  WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst))
    return NULL;
  gpu->buf = s.handle; gpu->size = s.size; gpu->version = m->version;
  wgpuQueueWriteBuffer(e->queue, gpu->buf, 0, m->data, m->padded);
  if (e->spec->out_aov_uploads) (*e->spec->out_aov_uploads)++;
  return gpu->buf;
}

// Tag 20 normal_relight: u0=(w,h,flags,..) u1=(normal mw,mh,..)
// u2=(depth mw,mh,mch,..); flags bit0 flip_y, bit1 point, bit2 invert_depth,
// bit3 keep_zero_depth, bit4 has_depth. f0=(light xyz,dz)
// f1=(color rgb,intensity) f2=(ambient,roughness,specular,rim).
static bool fx_aov_relight(FxEnc *e, const float *p) {
  const BsAovMaps *maps = e->spec->inputs ? e->spec->inputs->aov : NULL;
  if (!maps)
    return fx_err(e->spec, e->loan.error[0] ? e->loan.error : "invalid AOV map state");
  unsigned ns = (unsigned)p[1], dp = (unsigned)p[2];
  WGPUBuffer b6 = fx_aov_slot(e, ns);
  if (!b6)
    return fx_err(e->spec, e->loan.error[0] ? e->loan.error : "cannot upload AOV normal map");
  WGPUBuffer b7 = e->g->dummy;
  unsigned dw2 = 0, dh2 = 0, dch2 = 0;
  if (dp) {
    b7 = fx_aov_slot(e, dp - 1);
    if (!b7)
      return fx_err(e->spec, e->loan.error[0] ? e->loan.error : "cannot upload AOV depth map");
    const BsAovMap *dm = &maps->slot[dp - 1];
    dw2 = dm->w; dh2 = dm->h; dch2 = dm->ch;
  }
  unsigned fl = (unsigned)p[15] & 15u;
  if (dp) fl |= 16u;
  BsFxUniform *U = fx_slot(e); if (!U) return false;
  U->u[0] = e->spec->w; U->u[1] = e->spec->h; U->u[2] = fl;
  U->u[4] = maps->slot[ns].w; U->u[5] = maps->slot[ns].h;
  U->u[8] = dw2; U->u[9] = dh2; U->u[10] = dch2;
  U->f[0] = p[3]; U->f[1] = p[4]; U->f[2] = p[5]; U->f[3] = p[14];
  U->f[4] = p[6]; U->f[5] = p[7]; U->f[6] = p[8]; U->f[7] = p[9];
  U->f[8] = p[10]; U->f[9] = p[11]; U->f[10] = p[12]; U->f[11] = p[13];
  return fx_aov(e, BS_FX_PIPE_AOV_RELIGHT, e->cur, e->alt, b6, b7,
                e->spec->w, e->spec->h);
}

// Tag 21 depth_dof: u0=(w,h,flags,samples) u1=(map mw,mh,mch,..); flags bit0
// invert_depth, bit1 keep_zero_depth, bit2 transparent_edge.
// f0=(focus,range,max_radius,near) f1=(far,bleed_guard,dz,highlight_boost).
static bool fx_aov_dof(FxEnc *e, const float *p) {
  const BsAovMaps *maps = e->spec->inputs ? e->spec->inputs->aov : NULL;
  if (!maps)
    return fx_err(e->spec, e->loan.error[0] ? e->loan.error : "invalid AOV map state");
  unsigned ds = (unsigned)p[1];
  WGPUBuffer b6 = fx_aov_slot(e, ds);
  if (!b6)
    return fx_err(e->spec, e->loan.error[0] ? e->loan.error : "cannot upload AOV depth map");
  const BsAovMap *dm = &maps->slot[ds];
  BsFxUniform *U = fx_slot(e); if (!U) return false;
  U->u[0] = e->spec->w; U->u[1] = e->spec->h;
  U->u[2] = (unsigned)p[10] & 7u; U->u[3] = (unsigned)p[7];
  U->u[4] = dm->w; U->u[5] = dm->h; U->u[6] = dm->ch;
  U->f[0] = p[2]; U->f[1] = p[3]; U->f[2] = p[4]; U->f[3] = p[5];
  U->f[4] = p[6]; U->f[5] = p[8]; U->f[6] = p[9]; U->f[7] = p[11];
  return fx_aov(e, BS_FX_PIPE_AOV_DOF, e->cur, e->alt, b6, e->g->dummy,
                e->spec->w, e->spec->h);
}

// Tag 22 depth_displace: u0=(w,h,flags,steps) u1=(depth mw,mh,mch,..)
// u2=(mask mw,mh,mch,has_mask); flags bit0 invert_depth, bit1 keep_zero_depth,
// bit2 transparent_edge. f0=(shift_x,shift_y,zoom,pivot)
// f1=(max_shift,disocclusion_fade,dz,..).
static bool fx_aov_displace(FxEnc *e, const float *p) {
  const BsAovMaps *maps = e->spec->inputs ? e->spec->inputs->aov : NULL;
  if (!maps)
    return fx_err(e->spec, e->loan.error[0] ? e->loan.error : "invalid AOV map state");
  unsigned ds = (unsigned)p[1], ms = (unsigned)p[2];
  WGPUBuffer b6 = fx_aov_slot(e, ds);
  if (!b6)
    return fx_err(e->spec, e->loan.error[0] ? e->loan.error : "cannot upload AOV depth map");
  WGPUBuffer b7 = e->g->dummy;
  unsigned mw2 = 0, mh2 = 0, mch2 = 0;
  if (ms) {
    b7 = fx_aov_slot(e, ms - 1);
    if (!b7)
      return fx_err(e->spec, e->loan.error[0] ? e->loan.error : "cannot upload AOV mask map");
    const BsAovMap *mm = &maps->slot[ms - 1];
    mw2 = mm->w; mh2 = mm->h; mch2 = mm->ch;
  }
  const BsAovMap *dm = &maps->slot[ds];
  BsFxUniform *U = fx_slot(e); if (!U) return false;
  U->u[0] = e->spec->w; U->u[1] = e->spec->h;
  U->u[2] = (unsigned)p[11] & 7u; U->u[3] = (unsigned)p[8];
  U->u[4] = dm->w; U->u[5] = dm->h; U->u[6] = dm->ch;
  U->u[8] = mw2; U->u[9] = mh2; U->u[10] = mch2; U->u[11] = ms ? 1u : 0u;
  U->f[0] = p[3]; U->f[1] = p[4]; U->f[2] = p[5]; U->f[3] = p[6];
  U->f[4] = p[7]; U->f[5] = p[9]; U->f[6] = p[10];
  return fx_aov(e, BS_FX_PIPE_AOV_DISPLACE, e->cur, e->alt, b6, b7,
                e->spec->w, e->spec->h);
}

// Tag 23 contact_shadow: u0=(w,h,flags,steps) u1=(depth mw,mh,mch,..)
// u2=(alpha mw,mh,mch,..); flags bit0 invert_depth, bit1 keep_zero_depth,
// bit2 has_depth, bit3 has_alpha, bit4 grounded mode.
// f0=(radius,strength,softness,thickness) f1=(bias,dz,..)
// f2=(dx,dy,xy_scale,z_slope) with the light march precomputed on the CPU.
static bool fx_aov_shadow(FxEnc *e, const float *p) {
  const BsAovMaps *maps = e->spec->inputs ? e->spec->inputs->aov : NULL;
  unsigned dp = (unsigned)p[1], ap = (unsigned)p[2], mode = (unsigned)p[12];
  if ((dp || ap) && !maps)
    return fx_err(e->spec, e->loan.error[0] ? e->loan.error : "invalid AOV map state");
  WGPUBuffer b6 = e->g->dummy, b7 = e->g->dummy;
  unsigned dw2 = 0, dh2 = 0, dch2 = 0, aw2 = 0, ah2 = 0, ach2 = 0;
  if (dp) {
    b6 = fx_aov_slot(e, dp - 1);
    if (!b6)
      return fx_err(e->spec, e->loan.error[0] ? e->loan.error : "cannot upload AOV depth map");
    const BsAovMap *dm = &maps->slot[dp - 1];
    dw2 = dm->w; dh2 = dm->h; dch2 = dm->ch;
  }
  if (ap) {
    b7 = fx_aov_slot(e, ap - 1);
    if (!b7)
      return fx_err(e->spec, e->loan.error[0] ? e->loan.error : "cannot upload AOV alpha map");
    const BsAovMap *am = &maps->slot[ap - 1];
    aw2 = am->w; ah2 = am->h; ach2 = am->ch;
  }
  unsigned fl = (unsigned)p[14] & 3u;
  if (dp) fl |= 4u;
  if (ap) fl |= 8u;
  if (mode == 1) fl |= 16u;
  float tx = p[3], ty = -p[4];
  float tl = sqrtf(tx * tx + ty * ty);
  float dx = 0, dy = -1;
  if (tl > 1e-5f) { dx = tx / tl; dy = ty / tl; }
  float denom = sqrtf(tl * tl + p[5] * p[5]);
  if (denom < 1e-4f) denom = 1e-4f;
  BsFxUniform *U = fx_slot(e); if (!U) return false;
  U->u[0] = e->spec->w; U->u[1] = e->spec->h; U->u[2] = fl;
  U->u[3] = (unsigned)p[13];
  U->u[4] = dw2; U->u[5] = dh2; U->u[6] = dch2;
  U->u[8] = aw2; U->u[9] = ah2; U->u[10] = ach2;
  U->f[0] = p[6]; U->f[1] = p[7]; U->f[2] = p[8]; U->f[3] = p[9];
  U->f[4] = p[10]; U->f[5] = p[11];
  U->f[8] = dx; U->f[9] = dy;
  U->f[10] = fx_clamp(tl / denom, .15f, 1.f);
  U->f[11] = (p[5] / denom) * .25f;
  return fx_aov(e, BS_FX_PIPE_AOV_SHADOW, e->cur, e->alt, b6, b7,
                e->spec->w, e->spec->h);
}
