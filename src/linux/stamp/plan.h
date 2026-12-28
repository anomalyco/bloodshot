// Compile an ABI plan for portable stamp shaders. Matches only declarations on
// the requested entry, lowers intrinsics to private names, and reflects SPIR-V
// storage bindings. Pure ISO C23.
#pragma once
#include "plan_args.h"
#include "stage.h"

typedef struct {
  char *name;
  char *hlsl;
  size_t hlsl_len;
  uint32_t header[5]; // which, hdr, bindings, planes, writes
} BsStampVariant;

typedef struct {
  BsStampVariant *items;
  size_t len;
  size_t cap;
} BsStampPlan;

static inline void bs_stamp_plan_free(BsStampPlan *p) {
  for (size_t i = 0; i < p->len; i++) {
    free(p->items[i].name);
    free(p->items[i].hlsl);
  }
  free(p->items);
  p->items = NULL;
  p->len = 0;
  p->cap = 0;
}

static inline bool bs_stamp_plan_push(BsStampPlan *p, const char *name, BsBuf *hlsl,
                                      const uint32_t header[5], BsErr *err) {
  if (p->len == p->cap) {
    size_t cap = p->cap ? p->cap * 2 : 4;
    if (cap < p->cap || cap > SIZE_MAX / sizeof *p->items) return bs_err_oom(err);
    BsStampVariant *nv = realloc(p->items, cap * sizeof *p->items);
    if (!nv) return bs_err_oom(err);
    p->items = nv;
    p->cap = cap;
  }
  char *nm = bs_strndup(name, strlen(name));
  if (!nm) return bs_err_oom(err);
  if (!bs_buf_reserve(hlsl, 0)) { free(nm); return bs_err_oom(err); }
  BsStampVariant v = {.name = nm, .hlsl = hlsl->data, .hlsl_len = hlsl->len};
  memcpy(v.header, header, sizeof v.header);
  *hlsl = (BsBuf){0};
  p->items[p->len++] = v;
  return true;
}

// Field stages are the contiguous prefix [Seed, View) of enum Stage in stage.h.
enum { BS_STAMP_STAGE_FIELD_COUNT = View };

static inline const char *bs_stage_name(size_t i) {
  static const char *const names[BS_STAMP_STAGE_FIELD_COUNT] = {
      [Seed] = "field_seed",     [Cover] = "field_cover",
      [Derive] = "field_derive", [Gather] = "field_gather",
      [Step] = "field_step",     [Detail] = "field_detail",
      [Index] = "field_index",   [Scatter] = "field_scatter",
  };
  return i < BS_STAMP_STAGE_FIELD_COUNT ? names[i] : NULL;
}

static inline bool bs_is_stage_name(const char *name) {
  for (size_t i = 0; i < BS_STAMP_STAGE_FIELD_COUNT; i++) {
    if (!strcmp(name, bs_stage_name(i))) return true;
  }
  return false;
}

typedef struct {
  const char *args;
  size_t args_len;
  const char *body;
  size_t body_len;
  const char *prefix;
  size_t prefix_len;
  const char *support;
  size_t support_len;
  enum Stage which;
  bool mapped;
  bool field;
  bool look;
  bool volume;
  const BsMap *ref_fns;
} BsStampStageSpec;

static inline bool bs_stamp_stage(const BsStampStageSpec *spec,
                                  BsBuf *out, uint32_t head[5], BsErr *err) {
  const char *args = spec->args, *body_in = spec->body;
  const size_t args_len = spec->args_len, body_len = spec->body_len;
  const char *prefix = spec->prefix, *support = spec->support;
  const size_t prefix_len = spec->prefix_len, support_len = spec->support_len;
  const enum Stage which = spec->which;
  const bool mapped = spec->mapped, field = spec->field;
  const bool look = spec->look, volume = spec->volume;
  bool view = which == View, scatter = which == Scatter;
  char *out_name = NULL, *out_ty = NULL, *snap_name = NULL, *snap_ty = NULL;
  char *grid_ty = NULL, *grid_name = NULL;
  bool has_uname = false;
  uint32_t bindings = 0, planes = 0, writes = 0;
  BsBuf locals = {0}, body = {0}, combined = {0}, code = {0};
  bool ok = false;

  if (!bs_buf_add(&body, body_in, body_len)) { bs_err_oom(err); goto done; }

  // Split `args` on `(?<=\]\])\s*,`.
  size_t seg = 0;
  for (;;) {
    size_t cut = args_len, next = args_len;
    bool has_more = false;
    for (size_t i = seg; i < args_len; i++) {
      if (i >= 2 && args[i - 2] == ']' && args[i - 1] == ']') {
        size_t c = bs_skip_ws(args, args_len, i);
        if (c < args_len && args[c] == ',') {
          cut = i;
          next = c + 1;
          has_more = true;
          break;
        }
      }
    }
    BsBuf norm = {0}, tyb = {0}, nameb = {0}, slotb = {0};
    bool parsed = bs_parse_arg(args + seg, cut - seg, &norm, &tyb, &nameb, &slotb, err);
    if (parsed) {
      const char *ty = bs_buf_cstr(&tyb);
      const char *nm = bs_buf_cstr(&nameb);
      const char *sl = bs_buf_cstr(&slotb);
      const char *val = NULL;
      char valbuf[16];
      if (!strcmp(sl, "thread_position_in_grid")) {
        if (grid_ty || (strcmp(ty, "uint") && strcmp(ty, "uint2") && strcmp(ty, "uint3"))) {
          parsed = bs_err_fmt(err, "invalid thread_position_in_grid");
        } else {
          grid_ty = bs_strndup(ty, tyb.len);
          grid_name = bs_strndup(nm, nameb.len);
          if (!grid_ty || !grid_name) parsed = bs_err_oom(err);
        }
      } else {
        bool is_tex = false;
        unsigned n = 0;
        if (!bs_parse_slot(sl, slotb.len, &is_tex, &n)) {
          parsed = bs_err_fmt(err, "unsupported resource %s", sl);
        } else {
          uint32_t bit = 1u << n;
          if (is_tex) {
            if (volume) {
              bool w = false;
              if (!bs_parse_tex3d(ty, &w) || n > 1 || (planes & bit)) {
                parsed = bs_err_fmt(err, "unsupported volume texture(%u): %s", n, ty);
              } else {
                planes |= bit;
                if (w) writes |= bit;
                bs_buf_addf(&locals, "uint %s=%uu;", nm, n);
              }
            } else {
              bool arr = false, w = false;
              if (!bs_parse_tex2d(ty, &arr, &w) || (planes & bit)) {
                parsed = bs_err_fmt(err, "unsupported texture(%u): %s", n, ty);
              } else if (arr != (n == 3 || n >= 8)) {
                parsed = bs_err_fmt(err, "texture(%u) dimension mismatch", n);
              } else if (n == 1 && !view) {
                parsed = bs_err_fmt(err, "texture(1) requires an overlay");
              } else if (n != 1 && !field && !(n == 0 && mapped)) {
                parsed = bs_err_fmt(err, "texture(%u) missing a data map or field", n);
              } else {
                planes |= bit;
                if (w) writes |= bit;
                snprintf(valbuf, sizeof valbuf, "%uu", n);
                val = valbuf;
              }
            }
          } else if (n >= 8 || (bindings & bit)) {
            parsed = bs_err_fmt(err, "unsupported or duplicate buffer(%u)", n);
          } else {
            bindings |= bit;
            if (n == 0) {
              if (!view || (strcmp(ty, "deviceuchar4*") && strcmp(ty, "devicehalf4*") &&
                            strcmp(ty, "deviceuint*"))) {
                parsed = bs_err_fmt(err, "expected device uchar4*, uint* or half4* at buffer(0)");
              } else {
                out_name = bs_strndup(nm, nameb.len);
                out_ty = bs_strndup(ty + 6, tyb.len - 7);
                if (!out_name || !out_ty) parsed = bs_err_oom(err);
                else if (!strcmp(out_ty, "uint"))
                  parsed = bs_replace_word(&body, nm, "abiPixels", err);
              }
            } else if (n == 1) {
              if (!(view || scatter || volume) || strcmp(ty, "constantBmCustomUni&")) {
                parsed = bs_err_fmt(err, "buffer(1) requires a stamp");
              } else {
                has_uname = true;
                bs_buf_addf(&locals, "BmCustomUni %s=abiArgs[0].stamp;", nm);
              }
            } else if (n == 2) {
              bool cd = tyb.len >= 12 &&
                        (!strncmp(ty, "deviceconst", 11) || !strncmp(ty, "constdevice", 11)) &&
                        ty[tyb.len - 1] == '*';
              if (!view || !cd) {
                parsed = bs_err_fmt(err, "buffer(2) requires a read-only snapshot");
              } else {
                snap_name = bs_strndup(nm, nameb.len);
                snap_ty = bs_strndup(ty + 11, tyb.len - 12);
                if (!snap_name || !snap_ty) parsed = bs_err_oom(err);
                val = "0u";
              }
            } else if (n == 4) {
              if ((which != Step && which != Detail) ||
                  strcmp(ty, "constantuint4&"))
                parsed = bs_err_fmt(err, "buffer(4) requires a field clock");
              else
                bs_buf_addf(&locals, "uint4 %s=abiArgs[0].tick;", nm);
            } else if (n == 5) {
              if (view) {
                if (!field || !bs_is_const_dev(ty, "uint"))
                  parsed = bs_err_fmt(err, "buffer(5) requires a field and const uint*");
                else
                  parsed = bs_replace_word(&body, nm, "abiSum", err);
              } else if (!scatter || strcmp(ty, "deviceatomic_uint*")) {
                parsed = bs_err_fmt(err, "buffer(5) requires an atomic scatter pass");
              } else {
                val = "0u";
              }
            } else if (n == 6) {
              bool ok6 = field && ((which == Index && !strcmp(ty, "deviceuint2*")) ||
                                   ((view || scatter) && bs_is_const_dev(ty, "uint2")));
              if (!ok6) parsed = bs_err_fmt(err, "buffer(6) requires a uint2 index");
              else parsed = bs_replace_word(&body, nm, "abiIndex", err);
            } else {
              if (n == 7 && !((view || scatter) && look)) {
                parsed = bs_err_fmt(err, "buffer(7) requires a view with view_input");
              } else if (!field || !bs_is_const_dev(ty, "float")) {
                parsed = bs_err_fmt(err, "buffer(%u) requires device const float*", n);
              } else {
                bs_buf_addf(&locals, "device const float *%s=%s;", nm,
                            n == 3 ? "0u" : "0x80000000u");
              }
            }
          }
        }
      }
      if (parsed && val) bs_buf_addf(&locals, "uint %s=%s;", nm, val);
    }
    bs_buf_free(&norm);
    bs_buf_free(&tyb);
    bs_buf_free(&nameb);
    bs_buf_free(&slotb);
    if (!parsed) goto done;
    if (!has_more) break;
    seg = next;
  }

  if (!grid_ty || (view && !out_name)) {
    bs_err_fmt(err, "missing grid or device output");
    goto done;
  }
  bool hdr = out_ty && !strcmp(out_ty, "half4");
  if (snap_ty && (!out_ty || strcmp(snap_ty, out_ty) != 0)) {
    bs_err_fmt(err, "buffer(2) snapshot format mismatch");
    goto done;
  }
  if (volume) {
    uint32_t ep = which == View ? 3 : which == Density ? 1 : 3;
    uint32_t ew = which == View ? 0 : which == Density ? 1 : 2;
    if (which < View || which > Lighting ||
        planes != ep || writes != ew || !has_uname ||
        mapped || field || look) {
      bs_err_fmt(err, "volume requires density(0), lighting(0 to 1), then a linear view(0,1)");
      goto done;
    }
    if (!(view ? hdr : !strcmp(grid_ty, "uint3")) || (bindings & ~7u) != 0) {
      bs_err_fmt(err, "volume requires a linear view and uint3 grids");
      goto done;
    }
  } else {
    if (hdr && (planes & 2u)) {
      bs_err_fmt(err, "linear output cannot read plate texture(1)");
      goto done;
    }
    if (which >= Index && writes) {
      bs_err_fmt(err, "recorded textures must be read-only");
      goto done;
    }
  }

  bool prepass = volume && !view;
  const char *coord = prepass ? "abiTid"
                    : !strcmp(grid_ty, "uint") ? "abiP.x"
                    : !strcmp(grid_ty, "uint2") ? "abiP"
                    : "uint3(abiP,0)";
  bs_buf_addf(&locals, "%s %s=%s;", grid_ty, grid_name, coord);
  if (locals.oom) { bs_err_oom(err); goto done; }

  bs_buf_add(&combined, bs_buf_cstr(&locals), locals.len);
  bs_buf_push(&combined, '\n');
  bs_buf_add(&combined, bs_buf_cstr(&body), body.len);
  if (combined.oom) { bs_err_oom(err); goto done; }

  if (!bs_stamp_lower_refs(bs_buf_cstr(&combined), combined.len,
                           out_name, out_ty, snap_name, snap_ty, spec->ref_fns, &code, err))
    goto done;
  if (which >= Index && !prepass && strstr(bs_buf_cstr(&code), "abiWrite(")) {
    bs_err_fmt(err, "recorded textures must be read-only");
    goto done;
  }

  bs_buf_addf(out,
              "#define HDR %d\n#define VOLUME %d\n#define BAKE %d\n#define INDEX %d\n"
              "#define SCATTER %d\n#define MAPPED %d\n#define LOOK %d\n#define PLATE %d\n",
              (int)hdr, (int)volume, (int)(which < Index || prepass),
              (int)(which == Index),
              (int)scatter, (int)mapped, (int)((bindings & 128u) != 0),
              (int)((planes & 2u) != 0 && !volume));
  bs_buf_add(out, prefix, prefix_len);
  bs_buf_push(out, '\n');
  bs_buf_add(out, support, support_len);
  bs_buf_addf(out, "\n[numthreads(%s)] void main(uint3 abiTid:SV_DispatchThreadID){\n",
              prepass ? "8,4,4" : "8,8,1");
  if (prepass) {
    bs_buf_adds(out, "if(any(abiTid>=abiVolumeSize(0u,0u))) return;");
  } else {
    bs_buf_adds(out, "uint2 abiP=abiTid.xy;");
    bs_buf_adds(out, "uint2 abiDims=abiArgs[0].extent.xy;");
    if (which == Index)
      bs_buf_adds(out, "abiP=uint2(abiP.x+abiP.y*abiArgs[0].extent.z,0);");
    bs_buf_adds(out, "if(any(abiP>=abiDims)) return;");
  }
  bs_buf_add(out, bs_buf_cstr(&code), code.len);
  bs_buf_adds(out, "\n}\n");
  if (out->oom) { bs_err_oom(err); goto done; }

  head[0] = (uint32_t)which;
  head[1] = hdr ? 1u : 0u;
  head[2] = bindings;
  head[3] = planes;
  head[4] = writes;
  ok = true;

done:
  free(out_name);
  free(out_ty);
  free(snap_name);
  free(snap_ty);
  free(grid_ty); free(grid_name);
  bs_buf_free(&locals);
  bs_buf_free(&body);
  bs_buf_free(&combined);
  bs_buf_free(&code);
  return ok;
}

// Reflect actual SPIR-V OpDecorate Binding (71 / 33) decorations after
// optimization, checking instruction bounds safely.
static inline bool bs_stamp_bindings(const uint8_t *blob, size_t len,
                                     uint32_t *mask_out, BsErr *err) {
  if (len % 4 != 0 || len <= 20 || len > (4u << 20))
    return bs_err_fmt(err, "invalid SPIR-V size");
  size_t nwords = len / 4;
  size_t i = 5;
  uint32_t mask = 0;
  while (i < nwords) {
    uint32_t w0 = 0;
    memcpy(&w0, blob + i * 4, 4);
    uint32_t n = w0 >> 16;
    if (!n || n > nwords - i) return bs_err_fmt(err, "invalid instruction");
    if ((w0 & 65535u) == 71u) {
      if (n < 3) return bs_err_fmt(err, "invalid instruction");
      uint32_t dec = 0;
      memcpy(&dec, blob + (i + 2) * 4, 4);
      if (dec == 33u) {
        if (n < 4) return bs_err_fmt(err, "invalid instruction");
        uint32_t b = 0;
        memcpy(&b, blob + (i + 3) * 4, 4);
        if (b > 11u) return bs_err_fmt(err, "unexpected storage binding");
        mask |= 1u << b;
      }
    }
    i += n;
  }
  unsigned bits = 0;
  for (uint32_t x = mask; x; x &= x - 1u)
    bits++;
  if (bits > 8 || !(mask & 2u))
    return bs_err_fmt(err, "stamp exceeds device resources");
  *mask_out = mask;
  return true;
}

static inline bool bs_has_texture3d(const char *s, size_t n) {
  for (size_t i = 0; i < n; i++) {
    if (bs_match_kw(s, n, i, "texture3d")) {
      size_t lt = bs_skip_ws(s, n, i + 9);
      if (lt < n && s[lt] == '<') return true;
    }
  }
  return false;
}

static inline bool bs_check_volume_samplers(const char *s, size_t n, BsErr *err) {
  for (size_t i = 0; i < n; i++) {
    if (!bs_match_kw(s, n, i, "constexpr")) continue;
    size_t p = bs_skip_ws(s, n, i + 9);
    if (p == i + 9 || !bs_match_kw(s, n, p, "sampler")) continue;
    size_t ns = bs_skip_ws(s, n, p + 7);
    size_t ne = bs_skip_word(s, n, ns);
    size_t lp = bs_skip_ws(s, n, ne);
    if (ns == p + 7 || ne == ns || lp >= n || s[lp] != '(') continue;
    size_t semi = lp + 1;
    while (semi < n && s[semi] != ';') semi++;
    size_t rp = semi;
    while (rp > lp + 1 && s[rp - 1] != ')') rp--;
    if (rp <= lp + 2) continue;
    for (size_t k = lp + 1; k + 2 < rp - 1; k++) {
      if (s[k] == ':' && s[k + 1] == ':' &&
          (bs_match_kw(s, rp - 1, k + 2, "pixel") || bs_match_kw(s, rp - 1, k + 2, "repeat")))
        return bs_err_fmt(err, "volume samplers use normalized clamped coordinates");
    }
    i = rp - 1;
  }
  return true;
}

static inline bool bs_valid_entry(const char *entry) {
  if (!entry || !bs_is_alpha_(entry[0])) return false;
  for (size_t i = 1; entry[i]; i++) {
    if (!bs_is_word(entry[i])) return false;
  }
  return true;
}

typedef struct {
  const char *source;
  size_t source_len;
  const char *entry;
  const char *prefix;
  size_t prefix_len;
  bool mapped, look, history, detail, cached;
} BsStampPlanSpec;

static inline bool bs_stamp_plan_spec(const BsStampPlanSpec *spec,
                                      BsStampPlan *plan, BsErr *err) {
  const char *source = spec->source, *entry = spec->entry, *prefix = spec->prefix;
  const size_t source_len = spec->source_len, prefix_len = spec->prefix_len;
  const bool mapped = spec->mapped, look = spec->look;
  const bool history = spec->history, detail = spec->detail, cached = spec->cached;
  if (!bs_valid_utf8(source, source_len) || !bs_valid_utf8(prefix, prefix_len))
    return bs_err_fmt(err, "invalid UTF-8 in shader source");
  if (!bs_valid_entry(entry)) return bs_err_fmt(err, "invalid shader entry");

  const char *nul = memchr(source, '\0', source_len);
  bool field = nul != NULL;
  size_t p0_len = field ? (size_t)(nul - source) : source_len;
  const char *p1 = field ? nul + 1 : NULL;
  size_t p1_len = field ? source_len - p0_len - 1 : 0;
  if (field && memchr(p1, '\0', p1_len)) return bs_err_fmt(err, "invalid model source");

  BsBuf prep0 = {0}, model = {0}, joined = {0}, prep1 = {0}, full_buf = {0};
  BsBuf library = {0}, model_lib = {0};
  BsMap ref_fns = {0};
  BsKernels passes = {0}, views_buf = {0};
  bool have_model_lib = false;
  bool ok = false;

  if (!bs_stamp_prepare(source, p0_len, &prep0, err)) goto done;
  if (!bs_stamp_kernels(bs_buf_cstr(&prep0), prep0.len, &model, &passes, err)) goto done;

  const BsBuf *full = &model;
  const BsKernels *views = &passes;
  if (field) {
    bs_buf_add(&joined, source, p0_len);
    bs_buf_push(&joined, '\n');
    bs_buf_add(&joined, p1, p1_len);
    if (joined.oom) { bs_err_oom(err); goto done; }
    if (!bs_stamp_prepare(bs_buf_cstr(&joined), joined.len, &prep1, err)) goto done;
    if (!bs_stamp_kernels(bs_buf_cstr(&prep1), prep1.len, &full_buf, &views_buf, err)) goto done;
    for (size_t i = 0; i < views_buf.len; i++) {
      const char *vn = views_buf.items[i].name;
      if (!bs_kernels_find(&passes, vn, strlen(vn)) && bs_is_stage_name(vn)) {
        bs_err_fmt(err, "view cannot define model kernels");
        goto done;
      }
    }
    full = &full_buf;
    views = &views_buf;
  }

  size_t elen = strlen(entry);
  const BsKernel *ek = bs_kernels_find(views, entry, elen);
  if (!ek || (field && bs_kernels_find(&passes, entry, elen))) {
    bs_err_fmt(err, "missing entry %s", entry);
    goto done;
  }
  bool volume = bs_has_texture3d(ek->args, ek->args_len);
  if (volume) {
    if (field || mapped) {
      bs_err_fmt(err, "a 3D view cannot use a data map or field");
      goto done;
    }
    if (!bs_check_volume_samplers(bs_buf_cstr(full), full->len, err)) goto done;
  }

  if (!bs_stamp_helpers_refs(bs_buf_cstr(full), full->len, &ref_fns, &library, err)) goto done;

  BsBuf src = {0};
  uint32_t head[5] = {0};
  const BsStampStageSpec entry_spec = {
      .args = ek->args, .args_len = ek->args_len,
      .body = ek->body, .body_len = ek->body_len,
      .prefix = prefix, .prefix_len = prefix_len,
      .support = bs_buf_cstr(&library), .support_len = library.len,
      .which = View, .mapped = mapped, .field = field, .look = look,
      .volume = volume, .ref_fns = &ref_fns,
  };
  if (!bs_stamp_stage(&entry_spec, &src, head, err)) {
    bs_buf_free(&src);
    goto done;
  }
  if (!bs_stamp_plan_push(plan, entry, &src, head, err)) { bs_buf_free(&src); goto done; }

  if (volume) {
    static const char *const suffixes[2] = {"_density", "_light"};
    for (uint32_t s = 0; s < 2; s++) {
      BsBuf nm = {0};
      bs_buf_addf(&nm, "%s%s", entry, suffixes[s]);
      if (nm.oom) {
        bs_buf_free(&nm);
        bs_err_oom(err);
        goto done;
      }
      const BsKernel *vk = bs_kernels_find(views, bs_buf_cstr(&nm), nm.len);
      if (!vk) {
        bs_err_fmt(err, "missing volume prepass %s", bs_buf_cstr(&nm));
        bs_buf_free(&nm);
        goto done;
      }
      BsBuf vsrc = {0};
      uint32_t vhead[5] = {0};
      const BsStampStageSpec vspec = {
          .args = vk->args, .args_len = vk->args_len,
          .body = vk->body, .body_len = vk->body_len,
          .prefix = prefix, .prefix_len = prefix_len,
          .support = bs_buf_cstr(&library), .support_len = library.len,
          .which = (enum Stage)(Density + s), .volume = true,
      };
      bool sok = bs_stamp_stage(&vspec, &vsrc, vhead, err) &&
                 bs_stamp_plan_push(plan, bs_buf_cstr(&nm), &vsrc, vhead, err);
      bs_buf_free(&vsrc);
      bs_buf_free(&nm);
      if (!sok) goto done;
    }
    ok = true;
    goto done;
  }

  if (!field) { ok = true; goto done; }

  if (!bs_kernels_find(&passes, "field_seed", 10)) {
    bs_err_fmt(err, "missing field_seed");
    goto done;
  }
  if (bs_kernels_find(&passes, "field_gather", 12) &&
      !bs_kernels_find(&passes, "field_derive", 12)) {
    bs_err_fmt(err, "field_gather needs field_derive");
    goto done;
  }
  bool emit = (head[2] & 32u) != 0;
  if (emit && !bs_kernels_find(&passes, "field_scatter", 13)) {
    bs_err_fmt(err, "buffer(5) needs field_scatter");
    goto done;
  }
  bool need_index = (head[2] & 64u) != 0;
  const bool gated[4] = {history, detail, false, emit};
  for (uint32_t j = 0; j < BS_STAMP_STAGE_FIELD_COUNT; j++) {
    const char *sname = bs_stage_name(j);
    const BsKernel *pk = bs_kernels_find(&passes, sname, strlen(sname));
    if (j == Step || j == Detail || j == Scatter) {
      if (!gated[j - Step]) continue;
      if (!pk) { bs_err_fmt(err, "missing %s", sname); goto done; }
    } else if (!pk) {
      continue;
    }
    if (cached && j != Scatter) continue;
    if (!have_model_lib) {
      if (!bs_stamp_helpers(bs_buf_cstr(&model), model.len, &model_lib, err)) goto done;
      have_model_lib = true;
    }
    BsBuf ssrc = {0};
    uint32_t shead[5] = {0};
    const BsStampStageSpec sspec = {
        .args = pk->args, .args_len = pk->args_len,
        .body = pk->body, .body_len = pk->body_len,
        .prefix = prefix, .prefix_len = prefix_len,
        .support = bs_buf_cstr(&model_lib), .support_len = model_lib.len,
        .which = (enum Stage)j, .field = true, .look = look,
    };
    bool sok = bs_stamp_stage(&sspec, &ssrc, shead, err) &&
               bs_stamp_plan_push(plan, sname, &ssrc, shead, err);
    bs_buf_free(&ssrc);
    if (!sok) goto done;
    if (j == Scatter) need_index = need_index || (shead[2] & 64u) != 0;
  }
  if (need_index && !bs_kernels_find(&passes, "field_index", 11)) {
    bs_err_fmt(err, "buffer(6) needs field_index");
    goto done;
  }
  ok = true;

done:
  bs_buf_free(&prep0);
  bs_buf_free(&model);
  bs_buf_free(&joined);
  bs_buf_free(&prep1); bs_buf_free(&full_buf);
  bs_buf_free(&library); bs_buf_free(&model_lib);
  bs_map_free(&ref_fns);
  bs_kernels_free(&passes); bs_kernels_free(&views_buf);
  if (!ok) bs_stamp_plan_free(plan);
  return ok;
}

// Compatibility wrapper for callers in tools/linux_stamps_routes/lower_tests.h.
static inline bool bs_stamp_plan(const char *source, size_t source_len,
                                 const char *entry,
                                 const char *prefix, size_t prefix_len,
                                 bool mapped, bool look, bool history, bool detail, bool cached,
                                 BsStampPlan *plan, BsErr *err) {
  const BsStampPlanSpec spec = {
      .source = source, .source_len = source_len, .entry = entry,
      .prefix = prefix, .prefix_len = prefix_len, .mapped = mapped,
      .look = look, .history = history, .detail = detail, .cached = cached,
  };
  return bs_stamp_plan_spec(&spec, plan, err);
}
