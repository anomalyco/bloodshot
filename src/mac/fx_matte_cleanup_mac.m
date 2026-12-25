// Round alpha morphology and a 2D alpha-guided feather. Each active stage uses
// one pass and shares a premultiplied tile with its halo in threadgroup memory.
#import "fx_internal.h"

#include <math.h>

#pragma GCC visibility push(hidden)

// 440 non-centre lattice points in the radius-12 disk. The largest tile is
// (16 + 2*12)^2 RGBA32F pixels (25,600 bytes); constants fit in setBytes.
enum { kRadius = BS_FX_SPREAD_MAX, kPitch = 40, kTaps = 440 };
enum { Choke, Spread, Feather };
typedef struct {
    int32_t offset;
    float weight;
} BsMatteTap;
typedef struct {
    uint32_t halo, inner, count, mode, pad;
    float blend, protection;
    BsMatteTap taps[kTaps];
} BsMatte;

static NSString *bs_msl_fx_matte_cleanup_matte(void) {
    static const char k_msl[] = {
#embed "shaders/fx_matte_cleanup_matte.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

// In order of Euclidean distance, nearest first. Equal-distance ties are in row
// order. A fractional radius adds just the outer annulus to the inner result.
static void matte_disk(BsMatte *u, float radius, float sigma) {
    static BsMatteTap disk[kTaps];
    static uint32_t end[kRadius * kRadius + 1];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        uint32_t n = 0;
        for (int d = 1; d <= kRadius * kRadius; d++) {
            for (int y = -kRadius; y <= kRadius; y++) {
                const int x2 = d - y*y;
                if (x2 < 0) continue;
                const int x = (int)sqrt(x2);
                if (x*x != x2) continue;
                disk[n++].offset = y*kPitch - x;
                if (x) disk[n++].offset = y*kPitch + x;
            }
            end[d] = n;
        }
    });
    radius = radius > 0 ? fminf(radius, kRadius) : 0;
    if (!(sigma > 0 && isfinite(sigma))) sigma = 0;
    u->halo = (uint32_t)ceilf(radius);
    const uint32_t inner = (uint32_t)radius;
    u->inner = end[inner * inner];
    const uint32_t last = sigma > 0 ? (uint32_t)(radius * radius) : u->halo * u->halo;
    u->count = end[last];
    memcpy(u->taps, disk, u->count * sizeof(*disk));
    if (sigma > 0) {
        // Taper to zero at 3 sigma: no ring pops in as the radius animates.
        const float tail = expf(-4.5f);
        for (uint32_t d = 1; d <= last; d++) {
            if (end[d] == end[d-1]) continue;
            const float w = fmaxf(0, expf(-(float)d / (2 * sigma * sigma)) - tail) / (1 - tail);
            for (uint32_t i = end[d-1]; i < end[d]; i++)
                u->taps[i].weight = w;
        }
    }
}

static id<MTLComputePipelineState> pipeline;

// Keep the same two concentric disks and fractional annulus as matte cleanup,
// but grow into a transparent halo before filtering or shifting the mask.
bool bs_fx_spread_alpha(BsFx *fx, float radius, id<MTLTexture> dst) {
    radius = radius > 0 ? fminf(radius, kRadius) : 0;
    BsMatte u = { .mode = Spread, .pad = kRadius, .blend = radius - floorf(radius) };
    matte_disk(&u, radius, 0);
    return bs_fx_dispatch(fx, &pipeline, bs_msl_fx_matte_cleanup_matte(), @"fx_matte_cleanup", &u, sizeof(u),
                          dst.width, dst.height, fx->src, dst, nil);
}

bool bs_fx_matte_cleanup(BsFx *fx, const float *p) {
    const float radius = fminf(fabsf(p[1]), kRadius);
    const float feather = fminf(fmaxf(p[2], 0), 8);
    if (radius == 0 && feather == 0) return true;
    const NSUInteger w = fx->src.width, h = fx->src.height;
    BsMatte u = {};
    if (radius > 0) {
        u.mode = p[1] < 0 ? Spread : Choke;
        u.blend = radius - floorf(radius);
        matte_disk(&u, radius, 0);
        if (!bs_fx_pass(fx, &pipeline, bs_msl_fx_matte_cleanup_matte(), @"fx_matte_cleanup", &u, sizeof(u), w, h)) return false;
    }
    if (feather > 0) {
        u.mode = Feather;
        u.blend = fminf(feather, 1);
        u.protection = fminf(fmaxf(p[3], 0), 1);
        const float sigma = 0.5f * fmaxf(feather, 1);
        matte_disk(&u, 3 * sigma, sigma);
        if (!bs_fx_pass(fx, &pipeline, bs_msl_fx_matte_cleanup_matte(), @"fx_matte_cleanup", &u, sizeof(u), w, h)) return false;
    }
    return true;
}
