// Optional linear HALF ZIP diagnostic AOV plates for the Linux/Windows path
// tracer. Mirrors src/mac/pathtrace_aov_mac.m for parsing, filenames, Rec.709
// metadata, and pixel encoding of guides, raw diffuse/specular, and eye media.
#include "aov.h"
#include "../../mac/linear_exr.h"
#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#ifdef _WIN32
#include <direct.h>
#include <io.h>
#else
#include <unistd.h>
#endif

#pragma GCC visibility push(hidden)

static _Thread_local char aov_err[512];

static const struct { unsigned bit; const char *name; } aov_channels[] = {
  {PtAovAlbedo, "albedo"},
  {PtAovNormal, "normal"},
  {PtAovRoughness, "roughness"},
  {PtAovDepth, "depth"},
  {PtAovDiffuse, "diffuse"},
  {PtAovSpecular, "specular"},
  {PtAovId, "id"},
  {PtAovVolume, "volume"},
  {PtAovSky, "sky"},
  {PtAovTransmittance, "transmittance"},
  {PtAovMatte, "matte"},
  {PtAovGroup0, "group0"},
  {PtAovGroup1, "group1"},
  {PtAovGroup2, "group2"},
  {PtAovGroup3, "group3"},
  {PtAovGroup4, "group4"},
  {PtAovGroup5, "group5"},
  {PtAovGroup6, "group6"},
  {PtAovGroup7, "group7"},
};
enum { AovChannelCount = sizeof(aov_channels) / sizeof(aov_channels[0]) };

static unsigned aov_parse_token(const char *s, size_t n) {
  if (n == 12 && !memcmp(s, "light_groups", 12)) return PtAovLightGroups;
  for (unsigned i = 0; i < AovChannelCount; ++i) {
    if (n == strlen(aov_channels[i].name) && !memcmp(s, aov_channels[i].name, n))
      return aov_channels[i].bit;
  }
  return 0u;
}

static bool aov_is_sep(char c) {
#ifdef _WIN32
  return c == '/' || c == '\\';
#else
  return c == '/';
#endif
}

static bool aov_is_dir(const char *path, bool *exists) {
#ifdef _WIN32
  struct _stat64 st;
  if (_stat64(path, &st) != 0) { *exists = false; return false; }
  *exists = true;
  return (st.st_mode & _S_IFMT) == _S_IFDIR;
#else
  struct stat st;
  if (stat(path, &st) != 0) { *exists = false; return false; }
  *exists = true;
  return S_ISDIR(st.st_mode);
#endif
}

static int aov_mkdir_one(const char *path) {
#ifdef _WIN32
  return _mkdir(path);
#else
  return mkdir(path, 0755);
#endif
}

static int aov_unlink_one(const char *path) {
#ifdef _WIN32
  return _unlink(path);
#else
  return unlink(path);
#endif
}

static const char *aov_mkdir_all(const char *dir) {
  bool exists = false;
  if (aov_is_dir(dir, &exists)) return NULL;
  if (exists) return "BLOODSHOT_AOV_DIR is not a directory";

  char tmp[4096];
  size_t len = strlen(dir);
  if (len >= sizeof(tmp)) return "BLOODSHOT_AOV_DIR path is too long";
  memcpy(tmp, dir, len + 1u);

  size_t i = 0;
#ifdef _WIN32
  if (len >= 2u && isalpha((unsigned char)tmp[0]) && tmp[1] == ':') {
    i = 2u;
    if (i < len && aov_is_sep(tmp[i])) ++i;
  } else if (len >= 2u && aov_is_sep(tmp[0]) && aov_is_sep(tmp[1])) {
    i = 2u;
  } else if (len >= 1u && aov_is_sep(tmp[0])) {
    i = 1u;
  }
#else
  if (len >= 1u && tmp[0] == '/') i = 1u;
#endif

  for (; i < len; ++i) {
    if (!aov_is_sep(tmp[i])) continue;
    char saved = tmp[i];
    tmp[i] = '\0';
    if (tmp[0] && aov_mkdir_one(tmp) != 0 && errno != EEXIST) {
      snprintf(aov_err, sizeof(aov_err), "creating BLOODSHOT_AOV_DIR: %s", strerror(errno));
      return aov_err;
    }
    tmp[i] = saved;
  }
  if (aov_mkdir_one(tmp) != 0 && errno != EEXIST) {
    snprintf(aov_err, sizeof(aov_err), "creating BLOODSHOT_AOV_DIR: %s", strerror(errno));
    return aov_err;
  }
  if (!aov_is_dir(dir, &exists)) return "BLOODSHOT_AOV_DIR is not a directory";
  return NULL;
}

const char *pt_aov_begin(PtAov *out, unsigned passes, uint32_t w, uint32_t h) {
  *out = (PtAov){0};
  const char *dir = getenv("BLOODSHOT_AOV_DIR");
  if (!dir || !*dir) return NULL;
  size_t len = strlen(dir);
  if (len >= sizeof(out->dir) - 64u) return "BLOODSHOT_AOV_DIR path is too long";
  memcpy(out->dir, dir, len + 1u);
  while (len > 1u && aov_is_sep(out->dir[len - 1u])) {
#ifdef _WIN32
    if (len == 3u && isalpha((unsigned char)out->dir[0]) && out->dir[1] == ':') break;
#endif
    out->dir[--len] = '\0';
  }

  unsigned mask = 0u;
  const char *spec = getenv("BLOODSHOT_AOV");
  bool explicit_spec = false;
  if (spec) {
    const char *p = spec;
    while (*p) {
      const char *comma = strchr(p, ',');
      const char *end = comma ? comma : p + strlen(p);
      const char *a = p, *b = end;
      while (a < b && isspace((unsigned char)*a)) ++a;
      while (b > a && isspace((unsigned char)b[-1])) --b;
      if (b > a) {
        explicit_spec = true;
        unsigned bit = aov_parse_token(a, (size_t)(b - a));
        if (!bit) {
          snprintf(aov_err, sizeof(aov_err),
                   "unknown BLOODSHOT_AOV channel '%.*s' "
                   "(expected albedo,normal,roughness,depth,diffuse,specular,id,volume,sky,transmittance,matte,group0..group7,light_groups)",
                   (int)(b - a), a);
          return aov_err;
        }
        mask |= bit;
      }
      p = comma ? comma + 1 : end;
    }
  }
  if (!explicit_spec) mask = PtAovDefault;
  if (!passes) {
    if (explicit_spec && (mask & (PtAovDiffuse | PtAovSpecular)))
      fprintf(stderr, "aov: skipping diffuse/specular at denoise_passes=0\n");
    mask &= ~(PtAovDiffuse | PtAovSpecular);
  }
  unsigned untracked = mask & ~PtAovSupported;
  if (untracked) {
    if (explicit_spec) {
      fprintf(stderr, "aov: skipping ");
      bool first = true;
      for (unsigned i = 0; i < AovChannelCount; ++i) {
        if (!(untracked & aov_channels[i].bit)) continue;
        fprintf(stderr, "%s%s", first ? "" : ",", aov_channels[i].name);
        first = false;
      }
      fprintf(stderr, " (not yet tracked on this backend)\n");
    }
    mask &= PtAovSupported;
  }
  if (!mask) return NULL;

  const char *err = aov_mkdir_all(out->dir);
  if (err) return err;
  if (!w || !h || w > 16384u || h > 16384u) return "AOV dimensions out of range";
  out->w = w;
  out->h = h;
  out->mask = mask;
  return NULL;
}

static uint32_t aov_hash32(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  return x ^ (x >> 16);
}

static void aov_id_rgb(uint32_t label, float out[3]) {
  const uint32_t h1 = (label + 1u) * 0x9e3779b9u;
  const uint32_t h2 = aov_hash32(label + 1u);
  const float hue = (float)(h1 >> 8) * (6.0f / 16777216.0f);
  const float sat = 0.70f + 0.25f * (float)(h2 >> 24) * (1.0f / 255.0f);
  const float val = 0.60f + 0.35f * (float)((h2 >> 16) & 0xffu) * (1.0f / 255.0f);
  const float c = val * sat;
  const float x = c * (1.0f - fabsf((hue - 2.0f * floorf(hue * 0.5f)) - 1.0f));
  const float m = val - c;
  float r = 0.0f, g = 0.0f, b = 0.0f;
  if (hue < 1.0f) { r = c; g = x; }
  else if (hue < 2.0f) { r = x; g = c; }
  else if (hue < 3.0f) { g = c; b = x; }
  else if (hue < 4.0f) { g = x; b = c; }
  else if (hue < 5.0f) { r = x; b = c; }
  else { r = c; b = x; }
  out[0] = r + m;
  out[1] = g + m;
  out[2] = b + m;
}

static BsHalf aov_half_clamp(float v, float cap) {
  return bs_half_from_float(isfinite(v) ? bound(v, 0.f, cap) : 0.f);
}

static void aov_pack_channel(const Exposure *e, size_t pixels, unsigned bit, BsHalf *dst) {
  if (bit & PtAovLightGroups) {
    unsigned k = 0u;
    while (k + 1u < PtLightGroupCount && ((unsigned)PtAovGroup0 << k) != bit) ++k;
    for (size_t i = 0; i < pixels; ++i) {
      V c = e->groups[i].g[k];
      BsHalf *o = dst + 4u * i;
      o[0] = aov_half_clamp(c.x, 65000.f);
      o[1] = aov_half_clamp(c.y, 65000.f);
      o[2] = aov_half_clamp(c.z, 65000.f);
      o[3] = BS_HALF_ONE;
    }
    return;
  }
  if (bit & (PtAovLighting | PtAovMedia | PtAovMatte)) {
    const float cap = (bit == PtAovTransmittance || bit == PtAovMatte) ? 1.f : 65000.f;
    for (size_t i = 0; i < pixels; ++i) {
      V c = bit == PtAovDiffuse ? e->output[i].xyz :
            bit == PtAovSpecular ? e->glossy[i].xyz :
            bit == PtAovVolume ? e->media[i].volume :
            bit == PtAovSky ? e->media[i].sky :
            bit == PtAovMatte ? e->matte[i] : e->media[i].transmittance;
      BsHalf *o = dst + 4u * i;
      o[0] = aov_half_clamp(c.x, cap);
      o[1] = aov_half_clamp(c.y, cap);
      o[2] = aov_half_clamp(c.z, cap);
      o[3] = BS_HALF_ONE;
    }
    return;
  }
  for (size_t i = 0; i < pixels; ++i) {
    const Guide *g = e->guide + i;
    BsHalf *o = dst + 4u * i;
    if (bit == PtAovAlbedo) {
      o[0] = bs_half_from_float(g->tint.x);
      o[1] = bs_half_from_float(g->tint.y);
      o[2] = bs_half_from_float(g->tint.z);
      o[3] = BS_HALF_ONE;
    } else if (bit == PtAovNormal) {
      o[0] = bs_half_from_float(g->normal.x);
      o[1] = bs_half_from_float(g->normal.y);
      o[2] = bs_half_from_float(g->normal.z);
      o[3] = BS_HALF_ONE;
    } else if (bit == PtAovRoughness || bit == PtAovDepth) {
      BsHalf v = bs_half_from_float(bit == PtAovRoughness ? g->rough : g->z);
      o[0] = v;
      o[1] = v;
      o[2] = v;
      o[3] = BS_HALF_ONE;
    } else {
      const uint32_t raw = g->id;
      const uint32_t label = raw & 0x7fffffffu;
      if (raw == UINT32_MAX || label == 0x7fffffffu) {
        o[0] = 0u;
        o[1] = 0u;
        o[2] = 0u;
        o[3] = 0u;
      } else {
        float c[3];
        aov_id_rgb(label, c);
        o[0] = bs_half_from_float(c[0]);
        o[1] = bs_half_from_float(c[1]);
        o[2] = bs_half_from_float(c[2]);
        o[3] = BS_HALF_ONE;
      }
    }
  }
}

static const char *aov_write_file(const char *dir, uint32_t tick, const char *name,
                                  const BsLinearExrInfo *info, const BsHalf *pack) {
  char path[4096];
  size_t dlen = strlen(dir);
  const char *sep = (dlen > 0u && aov_is_sep(dir[dlen - 1u])) ? "" : "/";
  int n = snprintf(path, sizeof(path), "%s%sf%u_%s.exr", dir, sep, tick, name);
  if (n < 0 || (size_t)n >= sizeof(path)) return "AOV output path is too long";
  if (aov_unlink_one(path) != 0 && errno != ENOENT) {
    snprintf(aov_err, sizeof(aov_err), "cannot replace AOV %s: %s", path, strerror(errno));
    return aov_err;
  }
  const size_t row_bytes = (size_t)info->width * 8u;
  const size_t total_bytes = row_bytes * (size_t)info->height;
  if (!bs_linear_exr_write(path, info, pack, row_bytes, total_bytes, aov_err, sizeof(aov_err)))
    return aov_err;
  return NULL;
}

const char *pt_aov_write(const PtAov *aov, unsigned subset, const Exposure *e, uint32_t tick) {
  unsigned mask = aov->mask & subset;
  if (!mask) return NULL;
  if (!e || !aov->w || !aov->h) return "AOV exposure missing";
  if ((mask & PtAovGuides) && !e->guide) return "AOV guide buffer missing";
  if ((mask & PtAovMedia) && !e->media) return "AOV media buffer missing";
  if ((mask & PtAovMatte) && (!e->has_matte || !e->matte)) {
    fprintf(stderr, "aov: skipping matte (not yet tracked on this backend)\n");
    mask &= ~PtAovMatte;
    if (!mask) return NULL;
  }
  if ((mask & PtAovLightGroups) && (!e->has_groups || !e->groups)) {
    fprintf(stderr, "aov: skipping light_groups (not yet tracked on this backend)\n");
    mask &= ~PtAovLightGroups;
    if (!mask) return NULL;
  }
  if ((mask & PtAovLighting) && (!e->has_glossy || !e->output || !e->glossy)) {
    fprintf(stderr, "aov: skipping diffuse/specular (raw lobe split unavailable)\n");
    mask &= ~PtAovLighting;
    if (!mask) return NULL;
  }
  const size_t pixels = (size_t)aov->w * (size_t)aov->h;
  BsHalf *pack = malloc(pixels * 4u * sizeof(BsHalf));
  if (!pack) return "AOV pack buffer allocation failed";
  const BsLinearExrInfo info = {
    .width = aov->w,
    .height = aov->h,
    .compression = BS_LINEAR_EXR_ZIP,
    .pixel_type = BS_LINEAR_EXR_HALF,
    .channel_count = 4,
    .has_alpha = true,
    .color_interop_id = "lin_rec709_scene",
    .has_chromaticities = true,
    .chromaticities = {0.64f, 0.33f, 0.30f, 0.60f, 0.15f, 0.06f, 0.3127f, 0.3290f},
  };
  const char *err = NULL;
  for (unsigned i = 0; !err && i < AovChannelCount; ++i) {
    unsigned bit = aov_channels[i].bit;
    if (!(mask & bit)) continue;
    aov_pack_channel(e, pixels, bit, pack);
    err = aov_write_file(aov->dir, tick, aov_channels[i].name, &info, pack);
  }
  free(pack);
  return err;
}

#pragma GCC visibility pop
