// GPU-resident WGSL layer effects: validates the stack exactly
// like layer.c, then encodes every pass inline on the caller's encoder with
// zero CPU readback. One uniform ring slot per pass, one bind group per
// dispatch, ping-pong between the caller's filtered buffer and scratch.
#define _GNU_SOURCE
#include <webgpu/webgpu.h>
#include "fx_gpu.h"
#include "compute.h"
#include "../mac/err_shared.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static const char fx_main_wgsl[] = {
#embed "fx_gpu.wgsl.inc"
    , 0};
static const char fx_aov_wgsl[] = {
#embed "fx_aov.wgsl.inc"
    , 0};

static _Thread_local BsFxUniform ring[BS_FX_MAX_PASSES];

enum { L_LOAD = 0, L_A = 1, L_AB = 2, L_GLOW_A = 3, L_GLOW_F = 4,
       L_WRAP_H = 5, L_WRAP_V = 6, L_AOV = 7 };

typedef struct {
  Compute loan;
  BsFxGpu *g;
  const BsFxGpuSpec *spec;
  WGPUQueue queue;
  WGPUBuffer cur, alt;
  unsigned slots;
} FxEnc;

static bool fx_err(const BsFxGpuSpec *spec, const char *msg) {
  if (spec && spec->err && spec->err_cap)
    bs_err_set(spec->err, spec->err_cap, msg);
  return false;
}
static float fx_unit(float x) { return fminf(1, fmaxf(0, x)); }
static float fx_clamp(float x, float lo, float hi) { return fmaxf(lo, fminf(hi, x)); }
static void fx_swap(FxEnc *e) { WGPUBuffer t = e->cur; e->cur = e->alt; e->alt = t; }

static WGPUShaderModule fx_module(Compute *loan, const char *src) {
  WGPUShaderSourceWGSL w = WGPU_SHADER_SOURCE_WGSL_INIT;
  w.code = (WGPUStringView){src, strlen(src)};
  WGPUShaderModuleDescriptor md = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
  md.nextInChain = &w.chain;
  bs_push(loan);
  WGPUShaderModule m = wgpuDeviceCreateShaderModule(loan->device, &md);
  if (!bs_pop(loan) || !m) {
    if (m)
      wgpuShaderModuleRelease(m);
    return NULL;
  }
  return m;
}
static WGPUBindGroupLayoutEntry fx_ent(unsigned b, WGPUBufferBindingType t) {
  WGPUBindGroupLayoutEntry e = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
  e.binding = b;
  e.visibility = WGPUShaderStage_Compute;
  e.buffer.type = t;
  return e;
}
static WGPUBindGroupLayoutEntry fx_tex(unsigned b) {
  WGPUBindGroupLayoutEntry e = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
  e.binding = b;
  e.visibility = WGPUShaderStage_Compute;
  e.texture.sampleType = WGPUTextureSampleType_Float;
  e.texture.viewDimension = WGPUTextureViewDimension_2D;
  return e;
}
// Explicit layouts (no auto layout): binding numbers and types per pipeline
// family. b0 is always the 256-byte uniform slot; b8 is the ink texture.
static const unsigned char kLayN[BS_FX_LAYOUT_COUNT] = {2, 1, 2, 2, 1, 4, 3, 4};
static const unsigned char kLayB[BS_FX_LAYOUT_COUNT][4] = {
    {1, 8, 0, 0},  {1, 0, 0, 0},  {1, 2, 0, 0},  {1, 3, 0, 0},
    {3, 0, 0, 0},  {1, 2, 4, 5},  {1, 2, 5, 0},  {1, 2, 6, 7}};
static const unsigned char kLayT[BS_FX_LAYOUT_COUNT][4] = {
    {0, 2, 0, 0},  {0, 0, 0, 0},  {0, 0, 0, 0},  {0, 0, 0, 0},
    {0, 0, 0, 0},  {0, 0, 1, 0},  {0, 0, 0, 0},  {0, 0, 1, 1}};

static bool fx_init(BsFxGpu *g, Compute *loan) {
  if (g->init_attempted)
    return g->ready;
  g->init_attempted = true;
  g->mod_main = fx_module(loan, fx_main_wgsl);
  if (g->mod_main)
    g->mod_aov = fx_module(loan, fx_aov_wgsl);
  if (!g->mod_main || !g->mod_aov) {
    if (g->mod_main)
      wgpuShaderModuleRelease(g->mod_main);
    if (g->mod_aov)
      wgpuShaderModuleRelease(g->mod_aov);
    g->mod_main = g->mod_aov = NULL;
    return false;
  }
  for (unsigned L = 0; L < BS_FX_LAYOUT_COUNT; L++) {
    WGPUBindGroupLayoutEntry ent[5];
    unsigned n = 0;
    ent[n++] = fx_ent(0, WGPUBufferBindingType_Uniform);
    for (unsigned j = 0; j < kLayN[L]; j++) {
      ent[n] = kLayT[L][j] == 2 ? fx_tex(kLayB[L][j])
          : fx_ent(kLayB[L][j], kLayT[L][j] == 1
              ? WGPUBufferBindingType_ReadOnlyStorage
              : WGPUBufferBindingType_Storage);
      n++;
    }
    WGPUBindGroupLayoutDescriptor ld = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
    ld.entries = ent;
    ld.entryCount = n;
    bs_push(loan);
    g->layouts[L] = wgpuDeviceCreateBindGroupLayout(loan->device, &ld);
    if (!bs_pop(loan) || !g->layouts[L]) {
      if (g->layouts[L]) {
        wgpuBindGroupLayoutRelease(g->layouts[L]);
        g->layouts[L] = NULL;
      }
      for (unsigned k = 0; k < L; k++) {
        wgpuBindGroupLayoutRelease(g->layouts[k]);
        g->layouts[k] = NULL;
      }
      wgpuShaderModuleRelease(g->mod_main);
      wgpuShaderModuleRelease(g->mod_aov);
      g->mod_main = g->mod_aov = NULL;
      return false;
    }
  }
  g->ready = true;
  return true;
}

static const struct {
  const char *name;
  unsigned char layout, aov;
} kPipe[BS_FX_PIPE_COUNT] = {
    {"load_ink", 0, 0},     {"invert", 1, 0},      {"grade", 1, 0},
    {"shape_mask", 1, 0},   {"film_grain", 1, 0},  {"blur_h", 2, 0},
    {"blur_v", 2, 0},       {"matte_choke", 2, 0}, {"matte_feather", 2, 0},
    {"glow_extract", 3, 0},  {"glow_across", 4, 0}, {"glow_reduce", 4, 0},
    {"glow_merge_mid", 4, 0},{"glow_merge_final", 3, 0}, {"wrap_h", 5, 0},
    {"wrap_v", 6, 0},       {"aov_relight", 7, 1}, {"aov_dof", 7, 1},
    {"aov_displace", 7, 1}, {"aov_shadow", 7, 1},
};
// Pipelines are created lazily on first use so a glow-only scene never JITs
// the other entries on Lavapipe.
static WGPUComputePipeline fx_pipe(FxEnc *e, unsigned idx) {
  BsFxGpu *g = e->g;
  if (g->pipes[idx])
    return g->pipes[idx];
  WGPUPipelineLayoutDescriptor pld = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
  pld.bindGroupLayoutCount = 1;
  pld.bindGroupLayouts = &g->layouts[kPipe[idx].layout];
  bs_push(&e->loan);
  WGPUPipelineLayout pl = wgpuDeviceCreatePipelineLayout(g->device, &pld);
  WGPUComputePipeline p = NULL;
  if (pl) {
    WGPUComputePipelineDescriptor pd = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
    pd.layout = pl;
    pd.compute.module = kPipe[idx].aov ? g->mod_aov : g->mod_main;
    pd.compute.entryPoint = (WGPUStringView){kPipe[idx].name, strlen(kPipe[idx].name)};
    p = wgpuDeviceCreateComputePipeline(g->device, &pd);
    wgpuPipelineLayoutRelease(pl);
  }
  if (!bs_pop(&e->loan) || !p) {
    if (p)
      wgpuComputePipelineRelease(p);
    return NULL;
  }
  g->pipes[idx] = p;
  return p;
}

static WGPUBindGroupEntry fx_bind(unsigned b, WGPUBuffer buf, uint64_t off,
                                  uint64_t sz) {
  WGPUBindGroupEntry e = WGPU_BIND_GROUP_ENTRY_INIT;
  e.binding = b;
  e.buffer = buf;
  e.offset = off;
  e.size = sz ? sz : (wgpuBufferGetSize(buf) - off);
  return e;
}
// One dispatch: lazy pipeline, ring uniform at slot*256, its own compute pass
// (implicit barrier between sub-passes), zero CPU readback.
static bool fx_run(FxEnc *e, unsigned idx, unsigned layout,
                   const WGPUBindGroupEntry *ent, unsigned nent, uint32_t dw,
                   uint32_t dh) {
  if (e->slots >= BS_FX_MAX_PASSES)
    return fx_err(e->spec, "too many GPU layer effect passes");
  WGPUComputePipeline p = fx_pipe(e, idx);
  if (!p)
    return fx_err(e->spec, e->loan.error[0] ? e->loan.error
                                           : "cannot create GPU layer effect pipeline");
  WGPUBindGroupEntry all[6];
  all[0] = fx_bind(0, e->g->params, (uint64_t)e->slots * 256, 256);
  memcpy(all + 1, ent, nent * sizeof *ent);
  WGPUBindGroupDescriptor bg = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
  bg.layout = e->g->layouts[layout];
  bg.entries = all;
  bg.entryCount = 1 + nent;
  WGPUBindGroup grp = wgpuDeviceCreateBindGroup(e->g->device, &bg);
  if (!grp)
    return fx_err(e->spec, "cannot create GPU layer effect bind group");
  WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(e->spec->encoder, NULL);
  if (!pass) {
    wgpuBindGroupRelease(grp);
    return fx_err(e->spec, "cannot begin GPU layer effect pass");
  }
  wgpuComputePassEncoderSetPipeline(pass, p);
  wgpuComputePassEncoderSetBindGroup(pass, 0, grp, 0, NULL);
  wgpuComputePassEncoderDispatchWorkgroups(pass, (dw + 7) / 8, (dh + 7) / 8, 1);
  wgpuComputePassEncoderEnd(pass);
  wgpuComputePassEncoderRelease(pass);
  wgpuBindGroupRelease(grp);
  if (e->spec->out_dispatches)
    (*e->spec->out_dispatches)++;
  e->slots++;
  return true;
}
static bool fx_a(FxEnc *e, unsigned idx, WGPUBuffer b1, uint32_t dw, uint32_t dh) {
  WGPUBindGroupEntry ent[1];
  ent[0] = fx_bind(1, b1, 0, 0);
  return fx_run(e, idx, L_A, ent, 1, dw, dh);
}
static bool fx_ab(FxEnc *e, unsigned idx, WGPUBuffer b1, WGPUBuffer b2,
                  uint32_t dw, uint32_t dh) {
  WGPUBindGroupEntry ent[2];
  ent[0] = fx_bind(1, b1, 0, 0);
  ent[1] = fx_bind(2, b2, 0, 0);
  return fx_run(e, idx, L_AB, ent, 2, dw, dh);
}
static bool fx_ga(FxEnc *e, unsigned idx, WGPUBuffer b1, WGPUBuffer b3,
                  uint32_t dw, uint32_t dh) {
  WGPUBindGroupEntry ent[2];
  ent[0] = fx_bind(1, b1, 0, 0);
  ent[1] = fx_bind(3, b3, 0, 0);
  return fx_run(e, idx, L_GLOW_A, ent, 2, dw, dh);
}
static bool fx_gf(FxEnc *e, unsigned idx, WGPUBuffer b3, uint32_t dw, uint32_t dh) {
  WGPUBindGroupEntry ent[1];
  ent[0] = fx_bind(3, b3, 0, 0);
  return fx_run(e, idx, L_GLOW_F, ent, 1, dw, dh);
}
static bool fx_aov(FxEnc *e, unsigned idx, WGPUBuffer b1, WGPUBuffer b2,
                   WGPUBuffer b6, WGPUBuffer b7, uint32_t dw, uint32_t dh) {
  WGPUBindGroupEntry ent[4];
  ent[0] = fx_bind(1, b1, 0, 0);
  ent[1] = fx_bind(2, b2, 0, 0);
  ent[2] = fx_bind(6, b6, 0, 0);
  ent[3] = fx_bind(7, b7, 0, 0);
  return fx_run(e, idx, L_AOV, ent, 4, dw, dh);
}
static BsFxUniform *fx_slot(FxEnc *e) {
  if (e->slots >= BS_FX_MAX_PASSES) {
    fx_err(e->spec, "too many GPU layer effect passes");
    return NULL;
  }
  ring[e->slots] = (BsFxUniform){0};
  return &ring[e->slots];
}
static bool fx_load(FxEnc *e) {
  BsFxUniform *U = fx_slot(e);
  if (!U) return false;
  U->u[0] = e->spec->w; U->u[1] = e->spec->h;
  WGPUTextureView view = wgpuTextureCreateView(e->spec->target, NULL);
  if (!view)
    return fx_err(e->spec, "cannot create ink texture view");
  WGPUBindGroupEntry ent[2];
  ent[0] = fx_bind(1, e->cur, 0, 0);
  ent[1] = (WGPUBindGroupEntry)WGPU_BIND_GROUP_ENTRY_INIT;
  ent[1].binding = 8;
  ent[1].textureView = view;
  bool ok = fx_run(e, BS_FX_PIPE_LOAD, L_LOAD, ent, 2, e->spec->w, e->spec->h);
  wgpuTextureViewRelease(view);
  return ok;
}

static bool fx_invert(FxEnc *e) {
  BsFxUniform *U = fx_slot(e); if (!U) return false;
  U->u[0] = e->spec->w;
  U->u[1] = e->spec->h;
  return fx_a(e, BS_FX_PIPE_INVERT, e->cur, e->spec->w, e->spec->h);
}
// grade: f0/f1/f2/f3.xyz = white/low pivot/gamma/high pivot,
// f4 = (contrast, pivot, saturation, mix).
static bool fx_grade(FxEnc *e, const float *p, float mix) {
  BsFxUniform *U = fx_slot(e); if (!U) return false;
  U->u[0] = e->spec->w;
  U->u[1] = e->spec->h;
  U->f[0] = p[1]; U->f[1] = p[2]; U->f[2] = p[3];
  U->f[4] = p[4]; U->f[5] = p[5]; U->f[6] = p[6];
  U->f[8] = p[7]; U->f[9] = p[8]; U->f[10] = p[9];
  U->f[12] = p[10]; U->f[13] = p[11]; U->f[14] = p[12];
  U->f[16] = p[13]; U->f[17] = p[14]; U->f[18] = p[15]; U->f[19] = mix;
  return fx_a(e, BS_FX_PIPE_GRADE, e->cur, e->spec->w, e->spec->h);
}
// shape_mask: f0=(x,y,w,h) f1=(r,inner,outer,expand) f2=(cs,sn,opacity,..)
// f3.w=reach; u1=(invert,box). Angle trigonometry stays in double on the CPU.
static bool fx_shape_mask(FxEnc *e, const float *p) {
  double angle = remainder(p[6], 360.0) * (3.14159265358979323846 / 180.0);
  float w = fx_clamp(p[4], 0, 65536), h = fx_clamp(p[5], 0, 65536);
  BsFxUniform *U = fx_slot(e); if (!U) return false;
  U->u[0] = e->spec->w;
  U->u[1] = e->spec->h;
  U->u[4] = p[11] != 0;
  U->u[5] = p[1] != 0;
  U->f[0] = fx_clamp(p[2], -65536, 65536); U->f[1] = fx_clamp(p[3], -65536, 65536);
  U->f[2] = w; U->f[3] = h;
  U->f[4] = fx_clamp(p[7], 0, fminf(w, h));
  U->f[5] = fx_clamp(p[9], .5f, 65536); U->f[6] = fx_clamp(p[10], .5f, 65536);
  U->f[7] = fx_clamp(p[8], -65536, 65536);
  U->f[8] = (float)cos(angle); U->f[9] = (float)sin(angle);
  U->f[10] = fx_unit(p[12]);
  U->f[15] = fabsf(U->f[7]) + fmaxf(U->f[5], U->f[6]);
  return fx_a(e, BS_FX_PIPE_MASK, e->cur, e->spec->w, e->spec->h);
}
// film_grain: f0=(p2,p3,p1,p8) f1=(p6,p7,size,fine) f2.x=coarse, u1.x=seed.
static uint32_t fx_word(const float *p) {
  return (uint32_t)fx_clamp(p[0], 0, 65535) |
         (uint32_t)fx_clamp(p[1], 0, 65535) << 16;
}
static bool fx_grain(FxEnc *e, const float *p) {
  BsFxUniform *U = fx_slot(e); if (!U) return false;
  U->u[0] = e->spec->w;
  U->u[1] = e->spec->h;
  U->u[4] = fx_word(p + 9) ^ fx_word(p + 11);
  U->f[0] = p[2]; U->f[1] = p[3]; U->f[2] = p[1]; U->f[3] = p[8];
  U->f[4] = p[6]; U->f[5] = p[7]; U->f[6] = 1 / p[4]; U->f[7] = sqrtf(1 - p[5]);
  U->f[8] = sqrtf(p[5]);
  return fx_a(e, BS_FX_PIPE_GRAIN, e->cur, e->spec->w, e->spec->h);
}
// Separable Gaussian: u0=(w,h,radius,clamp) f0=(inv_2s2,inv_mass).
static bool fx_blur(FxEnc *e, float sigma, bool clamped) {
  if (!(sigma > .0001f) || !isfinite(sigma))
    return true;
  if (sigma > 125)
    sigma = 125;
  unsigned rad = (unsigned)ceilf(3 * sigma);
  if (rad > 375)
    rad = 375;
  float mass = 0;
  for (unsigned i = 0; i <= rad; i++)
    mass += expf(-.5f * i * i / (sigma * sigma)) * (i ? 2 : 1);
  BsFxUniform U = {0};
  U.u[0] = e->spec->w; U.u[1] = e->spec->h; U.u[2] = rad;
  U.u[3] = clamped ? 1u : 0u;
  U.f[0] = -.5f / (sigma * sigma); U.f[1] = 1 / mass;
  { BsFxUniform *S = fx_slot(e); if (!S) return false; *S = U; }
  if (!fx_ab(e, BS_FX_PIPE_BLUR_H, e->cur, e->alt, e->spec->w, e->spec->h))
    return false;
  fx_swap(e);
  { BsFxUniform *S = fx_slot(e); if (!S) return false; *S = U; }
  if (!fx_ab(e, BS_FX_PIPE_BLUR_V, e->cur, e->alt, e->spec->w, e->spec->h))
    return false;
  fx_swap(e);
  return true;
}
// matte choke/feather (fx_glow-less pair): out-of-place cur->alt then swap.
static bool fx_matte(FxEnc *e, const float *p) {
  if (p[1] != 0) {
    float r = fabsf(p[1]);
    unsigned rad = (unsigned)ceilf(r), base = (unsigned)floorf(r);
    BsFxUniform *U = fx_slot(e); if (!U) return false;
    U->u[0] = e->spec->w; U->u[1] = e->spec->h; U->u[2] = rad;
    U->u[3] = p[1] < 0 ? 1u : 0u;
    U->f[0] = (float)(base * base); U->f[1] = r - base; U->f[2] = 1 - (r - base);
    if (!fx_ab(e, BS_FX_PIPE_MATTE_CHOKE, e->cur, e->alt, e->spec->w, e->spec->h))
      return false;
    fx_swap(e);
  }
  if (p[2] != 0) {
    float sigma = .5f * fmaxf(1, p[2]);
    unsigned rad = (unsigned)ceilf(3 * sigma);
    BsFxUniform *U = fx_slot(e); if (!U) return false;
    U->u[0] = e->spec->w; U->u[1] = e->spec->h; U->u[2] = rad;
    U->f[0] = -.5f / (sigma * sigma);
    U->f[1] = expf(-4.5f); U->f[2] = 1 / (1 - expf(-4.5f));
    U->f[3] = p[3]; U->f[4] = fx_unit(p[2]);
    if (!fx_ab(e, BS_FX_PIPE_MATTE_FEATHER, e->cur, e->alt, e->spec->w, e->spec->h))
      return false;
    fx_swap(e);
  }
  return true;
}

// Stack validation with the exact layer.c error strings and fault order.
// Marks neutral/skippable effects inactive; no GPU work happens before it.
static bool fx_validate(const BsFxGpuSpec *s, const FxPlan *plan, bool *active) {
  const float *fx = s->fx;
  for (unsigned i = 0; i < plan->count; ++i) {
    const float *p = fx + 16 * i;
    float mix = plan->weighted ? fx[16 * plan->count + i] : 1.f;
    active[i] = mix != 0;
    if (mix == 0)
      continue;
    switch ((unsigned)p[0]) {
    case 1:
      if (!(p[1] >= 0 && p[1] <= 250))
        return fx_err(s, "unsupported Linux effect");
      break;
    case 2:
      if (bs_consume_fault())
        return fx_err(s, "fx_invert compute encoder unavailable");
      break;
    case 5: {
      bool neutral = p[13] == 1 && p[15] == 1;
      for (unsigned j = 0; j < 3; j++) {
        if (fabsf(p[1 + j]) > 4194304 || fabsf(p[4 + j]) > 2 || p[7 + j] < .5f ||
            p[7 + j] > 4 || p[10 + j] < 0 || p[10 + j] > 8)
          return fx_err(s, "grade white or wheel outside supported range");
        neutral = neutral && p[1 + j] == 1 && p[4 + j] == 0 && p[7 + j] == 1 &&
                  p[10 + j] == 1;
      }
      for (unsigned j = 13; j <= 15; ++j)
        if (p[j] < 0 || p[j] > 4)
          return fx_err(s, "grade contrast, pivot or saturation outside 0..4");
      if (neutral) {
        active[i] = false;
        break;
      }
      if (bs_consume_fault())
        return fx_err(s, "fx_grade compute encoder unavailable");
      break;
    }
    case 9:
      if (!(fabsf(p[1]) <= 12 && p[2] >= 0 && p[2] <= 8))
        return fx_err(s, "unsupported Linux effect");
      break;
    case 16: {
      for (unsigned j = 1; j <= 12; j++) {
        float top = j >= 9 ? 65535 : j == 4 ? 4 : (j == 2 || j == 3) ? .08f : 1;
        if (p[j] < (j == 4 ? .6f : 0) || p[j] > top ||
            (j >= 9 && floorf(p[j]) != p[j]))
          return fx_err(s, "invalid film grain parameters");
      }
      if (p[1] == 0 || (p[2] == 0 && p[3] == 0))
        active[i] = false;
      break;
    }
    case 17:
      if (!s->inputs || (!s->backdrop_zero && !s->backdrop))
        return fx_err(s, "light_wrap requires a painter backdrop and layer pose");
      break;
    case 20:
    case 21:
    case 22:
    case 23: {
      const char *v = bs_validate_aov_effect(s->inputs ? s->inputs->aov : NULL, p);
      if (v)
        return fx_err(s, v);
      break;
    }
    default:
      break;
    }
  }
  return true;
}

#include "fx_gpu_aov.h"

void bs_fx_gpu_release(BsFxGpu *g) {
  if (!g)
    return;
  for (unsigned i = 0; i < BS_FX_PIPE_COUNT; i++)
    if (g->pipes[i])
      wgpuComputePipelineRelease(g->pipes[i]);
  for (unsigned i = 0; i < BS_FX_LAYOUT_COUNT; i++)
    if (g->layouts[i])
      wgpuBindGroupLayoutRelease(g->layouts[i]);
  if (g->mod_main)
    wgpuShaderModuleRelease(g->mod_main);
  if (g->mod_aov)
    wgpuShaderModuleRelease(g->mod_aov);
  if (g->scratch)
    wgpuBufferRelease(g->scratch);
  if (g->aux)
    wgpuBufferRelease(g->aux);
  if (g->params)
    wgpuBufferRelease(g->params);
  if (g->dummy)
    wgpuBufferRelease(g->dummy);
  for (unsigned i = 0; i < BS_AOV_SLOTS; i++)
    if (g->aov[i].buf)
      wgpuBufferRelease(g->aov[i].buf);
  if (g->device)
    wgpuDeviceRelease(g->device);
  memset(g, 0, sizeof *g);
}

bool bs_fx_gpu_can_run(const float *fx, uint64_t fx_len, const FxPlan *plan,
                       uint32_t stamps, bool has_puppet) {
  const char *env = getenv("BLOODSHOT_FX_GPU");
  if (env && env[0] == '0' && !env[1])
    return false;
  if (stamps || has_puppet)
    return false;
  if (!fx_len)
    return true;
  FxPlan local;
  if (!plan) {
    if (bs_effects(fx, fx_len, &local))
      return false;
    plan = &local;
  }
  for (unsigned i = 0; i < plan->count; ++i) {
    float mix = plan->weighted ? fx[16 * plan->count + i] : 1.f;
    if (mix == 0)
      continue;
    unsigned tag = (unsigned)fx[16 * i];
    bool ok = tag == 1 || tag == 2 || tag == 5 || tag == 9 || tag == 10 ||
              tag == 11 || tag == 16 || tag == 17 || (tag >= 20 && tag <= 23);
    if (!ok)
      return false;
  }
  return true;
}

// Grows the ping-pong scratch and the uniform/dummy buffers; the aux
// (light-wrap mass) buffer stays lazy inside fx_wrap. The filtered buffer is
// grown in place so the shutter keeps reading *spec->filtered.
static bool fx_buffers(FxEnc *e, uint64_t bytes, bool need_alt) {
  BsFxGpu *g = e->g;
  const BsFxGpuSpec *s = e->spec;
  if (!g->params) {
    Storage p = {0};
    if (!bs_reserve(&e->loan, &p, 256ull * BS_FX_MAX_PASSES,
                    WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst))
      return fx_err(s, e->loan.error[0] ? e->loan.error : "cannot allocate GPU layer uniforms");
    g->params = p.handle;
  }
  if (!g->dummy) {
    Storage d = {0};
    if (!bs_reserve(&e->loan, &d, 16,
                    WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst))
      return fx_err(s, e->loan.error[0] ? e->loan.error : "cannot allocate GPU layer dummy buffer");
    g->dummy = d.handle;
  }
  if (need_alt && (!g->scratch || wgpuBufferGetSize(g->scratch) < bytes)) {
    Storage a = {g->scratch, g->scratch ? wgpuBufferGetSize(g->scratch) : 0};
    if (!bs_reserve(&e->loan, &a, bytes, WGPUBufferUsage_Storage |
                    WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst))
      return fx_err(s, e->loan.error[0] ? e->loan.error : "cannot allocate GPU layer scratch");
    g->scratch = a.handle;
  }
  uint64_t fsz = *s->filtered ? wgpuBufferGetSize(*s->filtered) : 0;
  if (fsz < bytes) {
    Storage f = {*s->filtered, fsz};
    if (!bs_reserve(&e->loan, &f, bytes, WGPUBufferUsage_Storage |
                    WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst))
      return fx_err(s, e->loan.error[0] ? e->loan.error : "cannot grow GPU layer buffer");
    *s->filtered = f.handle;
  }
  return true;
}

bool bs_fx_gpu_encode(BsFxGpu *g, const BsFxGpuSpec *spec) {
  if (!g || !spec || !spec->device || !spec->encoder || !spec->filtered ||
      !spec->w || !spec->h)
    return fx_err(spec, "invalid GPU layer effect request");
  uint64_t px = (uint64_t)spec->w * spec->h;
  if (px > 8388608ull)
    return fx_err(spec, "layer too large for GPU effects");
  uint64_t bytes = 16 * px;
  const char *env = getenv("BLOODSHOT_FX_GPU");
  if (env && env[0] == '0' && !env[1])
    return fx_err(spec, "GPU layer effects disabled by BLOODSHOT_FX_GPU");
  FxPlan local;
  const FxPlan *plan = spec->plan;
  if (!plan) {
    const char *error = bs_effects(spec->fx, spec->fx_len, &local);
    if (error)
      return fx_err(spec, error);
    plan = &local;
  }
  if (!(spec->sigma >= 0 && spec->sigma <= 125))
    return fx_err(spec, "invalid layer blur radius");
  if (g->device != spec->device) {
    if (g->device)
      bs_fx_gpu_release(g);
    wgpuDeviceAddRef(spec->device);
    g->device = spec->device;
  }
  FxEnc e = {0};
  e.g = g;
  e.spec = spec;
  e.loan.device = spec->device;
  e.queue = wgpuDeviceGetQueue(spec->device);
  if (!e.queue)
    return fx_err(spec, "cannot acquire GPU layer queue");
  e.loan.queue = e.queue;
  bool ok = true;
  if (!fx_init(g, &e.loan)) {
    fx_err(spec, e.loan.error[0] ? e.loan.error : "cannot initialize GPU layer effects");
    ok = false;
  }
  bool active[EffectLimit] = {false};
  if (ok && !fx_validate(spec, plan, active))
    ok = false;
  bool need_alt = spec->sigma > .0001f;
  for (unsigned i = 0; i < plan->count; ++i) {
    if (!active[i])
      continue;
    unsigned tag = (unsigned)spec->fx[16 * i];
    need_alt = need_alt || tag == 1 || tag == 9 || tag == 10 || tag == 17 ||
               tag >= 20;
  }
  if (ok && !fx_buffers(&e, bytes, need_alt))
    ok = false;
  if (!ok) {
    wgpuQueueRelease(e.queue);
    return false;
  }
  e.cur = *spec->filtered;
  e.alt = g->scratch;
  if (!spec->source_in_filtered) {
    if (spec->adjust) {
      if (spec->backdrop_zero)
        wgpuCommandEncoderClearBuffer(spec->encoder, *spec->filtered, 0, bytes);
      else if (spec->backdrop)
        wgpuCommandEncoderCopyBufferToBuffer(spec->encoder, spec->backdrop, 0,
                                             *spec->filtered, 0, bytes);
      else
        ok = fx_err(spec, "adjustment layer requires a painter backdrop");
    } else if (spec->target) {
      ok = fx_load(&e);
    } else {
      ok = fx_err(spec, "GPU layer effects require an ink texture");
    }
  }
  for (unsigned i = 0; ok && i < plan->count; ++i) {
    if (!active[i])
      continue;
    const float *p = spec->fx + 16 * i;
    float mix = plan->weighted ? spec->fx[16 * plan->count + i] : 1.f;
    switch ((unsigned)p[0]) {
    case 1:
      ok = fx_blur(&e, p[1] * .5f, p[2] == 0);
      break;
    case 2:
      ok = fx_invert(&e);
      break;
    case 5:
      ok = fx_grade(&e, p, mix);
      break;
    case 9:
      ok = fx_matte(&e, p);
      break;
    case 10:
      ok = fx_glow(&e, p, mix);
      break;
    case 11:
      ok = fx_shape_mask(&e, p);
      break;
    case 16:
      ok = fx_grain(&e, p);
      break;
    case 17:
      ok = fx_wrap(&e, p);
      break;
    case 20:
      ok = fx_aov_relight(&e, p);
      break;
    case 21:
      if ((ok = fx_aov_dof(&e, p)))
        fx_swap(&e);
      break;
    case 22:
      if ((ok = fx_aov_displace(&e, p)))
        fx_swap(&e);
      break;
    case 23:
      if ((ok = fx_aov_shadow(&e, p)))
        fx_swap(&e);
      break;
    default:
      ok = fx_err(spec, "unsupported Linux effect");
      break;
    }
  }
  if (ok && spec->sigma > .0001f)
    ok = fx_blur(&e, spec->sigma, false);
  if (ok && e.cur != *spec->filtered)
    wgpuCommandEncoderCopyBufferToBuffer(spec->encoder, e.cur, 0,
                                         *spec->filtered, 0, bytes);
  // Queue writes land before the caller submits the encoder: one upload for
  // every used uniform ring slot.
  if (e.slots)
    wgpuQueueWriteBuffer(e.queue, g->params, 0, ring,
                         (size_t)e.slots * sizeof(BsFxUniform));
  wgpuQueueRelease(e.queue);
  return ok;
}
