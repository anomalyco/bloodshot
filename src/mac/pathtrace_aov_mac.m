// Optional linear HALF ZIP plates. Capture the raw lighting and guides
// before reconstruction; fold in the final air pass only for eye media.
#import "pathtrace_internal.h"
#include "linear_exr.h"
#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#pragma GCC visibility push(hidden)

static id<MTLBuffer> aovStaging;

// Unlike guides, these layers have no other consumer. Write directly to
// aligned shared textures and read them only after the plate completes.
static const struct { unsigned bit; const char *name; } layers[] = {
    {BsAovVolume, "volume"}, {BsAovSky, "sky"}, {BsAovTransmittance, "transmittance"}, {BsAovMatte, "matte"},
    {BsAovGroup0, "group0"}, {BsAovGroup1, "group1"}, {BsAovGroup2, "group2"}, {BsAovGroup3, "group3"},
    {BsAovGroup4, "group4"}, {BsAovGroup5, "group5"}, {BsAovGroup6, "group6"}, {BsAovGroup7, "group7"},
};
enum { MediaLayerCount = 4, LayerCount = sizeof(layers) / sizeof(layers[0]) };
static BsSharedTex layerTex[LayerCount];

void bs_trace_aov_bind(id<MTLComputeCommandEncoder> ce, unsigned mask, NSUInteger first) {
    for (unsigned i = 0; i < MediaLayerCount; ++i)
        [ce setTexture:(mask & layers[i].bit) ? layerTex[i].tex : nil atIndex:first + i];
}

void bs_trace_aov_bind_groups(id<MTLComputeCommandEncoder> ce, unsigned mask, NSUInteger first) {
    for (unsigned i = MediaLayerCount; i < LayerCount; ++i)
        [ce setTexture:(mask & layers[i].bit) ? layerTex[i].tex : nil atIndex:first + (i - MediaLayerCount)];
}

static unsigned aov_parse_token(const char *s, size_t n) {
    if (n == 6 && !memcmp(s, "albedo", 6)) return BsAovAlbedo;
    if (n == 6 && !memcmp(s, "normal", 6)) return BsAovNormal;
    if (n == 9 && !memcmp(s, "roughness", 9)) return BsAovRoughness;
    if (n == 5 && !memcmp(s, "depth", 5)) return BsAovDepth;
    if (n == 7 && !memcmp(s, "diffuse", 7)) return BsAovDiffuse;
    if (n == 8 && !memcmp(s, "specular", 8)) return BsAovSpecular;
    if (n == 2 && !memcmp(s, "id", 2)) return BsAovId;
    if (n == 12 && !memcmp(s, "light_groups", 12)) return BsAovLightGroups;
    for (unsigned i = 0; i < LayerCount; ++i)
        if (n == strlen(layers[i].name) && !memcmp(s, layers[i].name, n)) return layers[i].bit;
    return 0u;
}

bool bs_trace_aov_begin(BsAovCapture *out, unsigned passes, uint32_t w, uint32_t h, char *err, size_t cap) {
    *out = (BsAovCapture){0};
    out->slotAlbedo = out->slotGuide = out->slotId = out->slotDiffuse = out->slotSpecular = -1;
    const char *dir = getenv("BLOODSHOT_AOV_DIR");
    if (!dir || !*dir) return true;
    size_t len = strlen(dir);
    if (len >= sizeof(out->dir) - 64u) {
        bs_err_set(err, cap, "BLOODSHOT_AOV_DIR path is too long");
        return false;
    }
    memcpy(out->dir, dir, len + 1u);
    while (len > 1u && out->dir[len - 1u] == '/') out->dir[--len] = '\0';

    unsigned mask = 0u;
    const char *spec = getenv("BLOODSHOT_AOV");
    bool explicitSpec = false;
    if (spec) {
        const char *p = spec;
        while (*p) {
            const char *comma = strchr(p, ',');
            const char *end = comma ? comma : p + strlen(p);
            const char *a = p, *b = end;
            while (a < b && isspace((unsigned char)*a)) ++a;
            while (b > a && isspace((unsigned char)b[-1])) --b;
            if (b > a) {
                explicitSpec = true;
                unsigned bit = aov_parse_token(a, (size_t)(b - a));
                if (!bit) {
                    snprintf(err, cap,
                             "unknown BLOODSHOT_AOV channel '%.*s' "
                             "(expected albedo,normal,roughness,depth,diffuse,specular,id,volume,sky,transmittance,matte,group0..group7,light_groups)",
                             (int)(b - a), a);
                    return false;
                }
                mask |= bit;
            }
            p = comma ? comma + 1 : end;
        }
    }
    if (!explicitSpec) mask = BsAovDefault;
    if (!passes) {
        if (explicitSpec && (mask & (BsAovDiffuse | BsAovSpecular)))
            fprintf(stderr, "aov: skipping diffuse/specular at denoise_passes=0\n");
        mask &= ~(BsAovDiffuse | BsAovSpecular);
    }
    if (!mask) return true;

    NSFileManager *fm = NSFileManager.defaultManager;
    NSString *nsDir = [NSString stringWithUTF8String:out->dir];
    if (!nsDir) {
        bs_err_set(err, cap, "BLOODSHOT_AOV_DIR must be valid UTF-8");
        return false;
    }
    NSError *nsErr = nil;
    BOOL isDir = NO;
    if (![fm createDirectoryAtPath:nsDir withIntermediateDirectories:YES attributes:nil error:&nsErr]) {
        bs_err_set_ns(err, cap, "creating BLOODSHOT_AOV_DIR", nsErr);
        return false;
    }
    if (![fm fileExistsAtPath:nsDir isDirectory:&isDir] || !isDir) {
        bs_err_set(err, cap, "BLOODSHOT_AOV_DIR is not a directory");
        return false;
    }
    if (!w || !h || w > 16384u || h > 16384u) {
        bs_err_set(err, cap, "AOV dimensions out of range");
        return false;
    }
    for (unsigned i = 0; i < LayerCount; ++i) {
        if ((mask & layers[i].bit) &&
            !bs_shared_tex_ensure(&layerTex[i], MTLPixelFormatRGBA16Float, w, h,
                                  MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite)) {
            snprintf(err, cap, "AOV %s texture allocation failed", layers[i].name);
            return false;
        }
    }
    out->w = w;
    out->h = h;
    out->mask = mask;
    return true;
}

static bool aov_check_tex(id<MTLTexture> tex, uint32_t w, uint32_t h, MTLPixelFormat fmt,
                          const char *label, char *err, size_t cap) {
    if (!tex || tex.width < w || tex.height < h || tex.pixelFormat != fmt) {
        snprintf(err, cap, "AOV source texture '%s' is unavailable or mismatched", label);
        return false;
    }
    return true;
}

static void aov_blit_slot(id<MTLBlitCommandEncoder> blit, id<MTLTexture> tex,
                          uint32_t w, uint32_t h, int8_t slot, uint64_t bpr, uint64_t slotBytes) {
    if (slot < 0) return;
    [blit copyFromTexture:tex
              sourceSlice:0
              sourceLevel:0
             sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(w, h, 1)
                 toBuffer:aovStaging
        destinationOffset:(NSUInteger)slot * (NSUInteger)slotBytes
   destinationBytesPerRow:(NSUInteger)bpr
 destinationBytesPerImage:(NSUInteger)slotBytes];
}

bool bs_trace_aov_stage(id<MTLCommandBuffer> cb, BsAovCapture *aov,
                        id<MTLTexture> albedo, id<MTLTexture> guide, id<MTLTexture> idPair,
                        id<MTLTexture> diffuse, id<MTLTexture> specular, char *err, size_t cap) {
    if (!(aov->mask & BsAovDefault)) return true;
    const uint32_t w = aov->w, h = aov->h;
    const bool needAlbedo = (aov->mask & (BsAovAlbedo | BsAovRoughness)) != 0u;
    const bool needGuide = (aov->mask & (BsAovNormal | BsAovDepth)) != 0u;
    const bool needId = (aov->mask & BsAovId) != 0u;
    const bool needDiffuse = (aov->mask & BsAovDiffuse) != 0u;
    const bool needSpecular = (aov->mask & BsAovSpecular) != 0u;
    if ((needAlbedo && !aov_check_tex(albedo, w, h, MTLPixelFormatRGBA16Float, "albedo", err, cap)) ||
        (needGuide && !aov_check_tex(guide, w, h, MTLPixelFormatRGBA16Float, "guide", err, cap)) ||
        (needId && !aov_check_tex(idPair, w, h, MTLPixelFormatRG32Uint, "idPair", err, cap)) ||
        (needDiffuse && !aov_check_tex(diffuse, w, h, MTLPixelFormatRGBA16Float, "diffuse", err, cap)) ||
        (needSpecular && !aov_check_tex(specular, w, h, MTLPixelFormatRGBA16Float, "specular", err, cap)))
        return false;

    int8_t next = 0;
    aov->slotAlbedo = needAlbedo ? next++ : -1;
    aov->slotGuide = needGuide ? next++ : -1;
    aov->slotId = needId ? next++ : -1;
    aov->slotDiffuse = needDiffuse ? next++ : -1;
    aov->slotSpecular = needSpecular ? next++ : -1;
    if (!next) return true;

    const uint64_t bpr = ((uint64_t)w * 8ull + 255ull) & ~255ull;
    const uint64_t slotBytes = bpr * (uint64_t)h;
    const uint64_t total = slotBytes * (uint64_t)next;
    if (!bs_shared_buf_ensure(&aovStaging, total)) {
        bs_err_set(err, cap, "AOV staging buffer allocation failed");
        return false;
    }
    id<MTLBlitCommandEncoder> blit = bs_metal_blit(cb, "Scene3D AOV stage", err, cap);
    if (!blit) return false;
    aov_blit_slot(blit, albedo, w, h, aov->slotAlbedo, bpr, slotBytes);
    aov_blit_slot(blit, guide, w, h, aov->slotGuide, bpr, slotBytes);
    aov_blit_slot(blit, idPair, w, h, aov->slotId, bpr, slotBytes);
    aov_blit_slot(blit, diffuse, w, h, aov->slotDiffuse, bpr, slotBytes);
    aov_blit_slot(blit, specular, w, h, aov->slotSpecular, bpr, slotBytes);
    [blit endEncoding];
    aov->bpr = bpr;
    aov->slotBytes = slotBytes;
    return true;
}

static void aov_pack_rgb1(const uint8_t *src, uint64_t bpr, uint32_t w, uint32_t h, BsHalf *dst) {
    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t *row = src + (uint64_t)y * bpr;
        BsHalf *out = dst + (size_t)y * w * 4u;
        for (uint32_t x = 0; x < w; ++x) {
            BsHalf px[4];
            memcpy(px, row + (size_t)x * 8u, sizeof(px));
            out[4u * x + 0u] = px[0];
            out[4u * x + 1u] = px[1];
            out[4u * x + 2u] = px[2];
            out[4u * x + 3u] = BS_HALF_ONE;
        }
    }
}

static void aov_pack_alpha_gray(const uint8_t *src, uint64_t bpr, uint32_t w, uint32_t h, BsHalf *dst) {
    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t *row = src + (uint64_t)y * bpr;
        BsHalf *out = dst + (size_t)y * w * 4u;
        for (uint32_t x = 0; x < w; ++x) {
            BsHalf v;
            memcpy(&v, row + (size_t)x * 8u + 6u, sizeof(v));
            out[4u * x + 0u] = v;
            out[4u * x + 1u] = v;
            out[4u * x + 2u] = v;
            out[4u * x + 3u] = BS_HALF_ONE;
        }
    }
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

static void aov_pack_id(const uint8_t *src, uint64_t bpr, uint32_t w, uint32_t h, BsHalf *dst) {
    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t *row = src + (uint64_t)y * bpr;
        BsHalf *out = dst + (size_t)y * w * 4u;
        for (uint32_t x = 0; x < w; ++x) {
            uint32_t raw = UINT32_MAX;
            memcpy(&raw, row + (size_t)x * 8u, sizeof(raw));
            const uint32_t label = raw & 0x7fffffffu;
            if (raw == UINT32_MAX || label == 0x7fffffffu) {
                out[4u * x + 0u] = 0u;
                out[4u * x + 1u] = 0u;
                out[4u * x + 2u] = 0u;
                out[4u * x + 3u] = 0u;
            } else {
                float rgb[3];
                aov_id_rgb(label, rgb);
                out[4u * x + 0u] = bs_half_from_float(rgb[0]);
                out[4u * x + 1u] = bs_half_from_float(rgb[1]);
                out[4u * x + 2u] = bs_half_from_float(rgb[2]);
                out[4u * x + 3u] = BS_HALF_ONE;
            }
        }
    }
}

static bool aov_write_file(const char *dir, uint32_t tick, const char *name,
                           const BsLinearExrInfo *info, const BsHalf *pack,
                           char *err, size_t cap) {
    char path[4096];
    const char *sep = (!strcmp(dir, "/")) ? "" : "/";
    int n = snprintf(path, sizeof(path), "%s%sf%u_%s.exr", dir, sep, tick, name);
    if (n < 0 || (size_t)n >= sizeof(path)) {
        bs_err_set(err, cap, "AOV output path is too long");
        return false;
    }
    if (unlink(path) != 0 && errno != ENOENT) {
        snprintf(err, cap, "cannot replace AOV %s: %s", path, strerror(errno));
        return false;
    }
    const size_t rowBytes = (size_t)info->width * 8u;
    const size_t totalBytes = rowBytes * (size_t)info->height;
    return bs_linear_exr_write(path, info, pack, rowBytes, totalBytes, err, cap);
}

bool bs_trace_aov_write(const BsAovCapture *aov, uint32_t tick, char *err, size_t cap) {
    if (!aov->mask) return true;
    if (((aov->mask & BsAovDefault) && !aovStaging) || !aov->w || !aov->h) {
        bs_err_set(err, cap, "AOV staging buffer missing");
        return false;
    }
    const uint8_t *base = (const uint8_t *)aovStaging.contents;
    const size_t pixels = (size_t)aov->w * (size_t)aov->h;
    BsHalf *pack = malloc(pixels * 4u * sizeof(BsHalf));
    if (!pack) {
        bs_err_set(err, cap, "AOV pack buffer allocation failed");
        return false;
    }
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
    bool ok = true;
    if (ok && (aov->mask & BsAovAlbedo)) {
        aov_pack_rgb1(base + (uint64_t)aov->slotAlbedo * aov->slotBytes, aov->bpr, aov->w, aov->h, pack);
        ok = aov_write_file(aov->dir, tick, "albedo", &info, pack, err, cap);
    }
    if (ok && (aov->mask & BsAovNormal)) {
        aov_pack_rgb1(base + (uint64_t)aov->slotGuide * aov->slotBytes, aov->bpr, aov->w, aov->h, pack);
        ok = aov_write_file(aov->dir, tick, "normal", &info, pack, err, cap);
    }
    if (ok && (aov->mask & BsAovRoughness)) {
        aov_pack_alpha_gray(base + (uint64_t)aov->slotAlbedo * aov->slotBytes, aov->bpr, aov->w, aov->h, pack);
        ok = aov_write_file(aov->dir, tick, "roughness", &info, pack, err, cap);
    }
    if (ok && (aov->mask & BsAovDepth)) {
        aov_pack_alpha_gray(base + (uint64_t)aov->slotGuide * aov->slotBytes, aov->bpr, aov->w, aov->h, pack);
        ok = aov_write_file(aov->dir, tick, "depth", &info, pack, err, cap);
    }
    if (ok && (aov->mask & BsAovDiffuse)) {
        aov_pack_rgb1(base + (uint64_t)aov->slotDiffuse * aov->slotBytes, aov->bpr, aov->w, aov->h, pack);
        ok = aov_write_file(aov->dir, tick, "diffuse", &info, pack, err, cap);
    }
    if (ok && (aov->mask & BsAovSpecular)) {
        aov_pack_rgb1(base + (uint64_t)aov->slotSpecular * aov->slotBytes, aov->bpr, aov->w, aov->h, pack);
        ok = aov_write_file(aov->dir, tick, "specular", &info, pack, err, cap);
    }
    if (ok && (aov->mask & BsAovId)) {
        aov_pack_id(base + (uint64_t)aov->slotId * aov->slotBytes, aov->bpr, aov->w, aov->h, pack);
        ok = aov_write_file(aov->dir, tick, "id", &info, pack, err, cap);
    }
    for (unsigned i = 0; ok && i < LayerCount; ++i) {
        if (!(aov->mask & layers[i].bit)) continue;
        aov_pack_rgb1(layerTex[i].buf.contents, layerTex[i].bpr, aov->w, aov->h, pack);
        ok = aov_write_file(aov->dir, tick, layers[i].name, &info, pack, err, cap);
    }
    free(pack);
    return ok;
}

#pragma GCC visibility pop
