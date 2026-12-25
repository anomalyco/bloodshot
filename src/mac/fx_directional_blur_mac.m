// Integrate one translated bilinear footprint per exposure, not one ray march
// per pixel. Adjacent positive taps are merged into paired bilinear fetches,
// cutting texture samples nearly in half while keeping the exact line mass.
#import "fx_internal.h"

#include <math.h>
#include <stdlib.h>

#pragma GCC visibility push(hidden)

// Four initial corners, then at most two new corners per grid crossing.
// 4 + 2*(ceil(|dx|) + ceil(|dy|)) <= 8 + 2*sqrt(2)*160 < 464.
// Pairing adjacent corners reduces worst-case count well below 336 (8 + 336*12 = 4040 <= 4096).
enum { DIR_RAW_MAX = 464, DIR_TAP_MAX = 336 };
typedef struct {
    int16_t x, y;
    double weight;
} RawTap;
typedef struct {
    uint32_t count;
    RawTap taps[DIR_RAW_MAX];
} RawDirectional;
typedef struct { float x, y, weight; } DirectionalTap;
typedef struct {
    uint32_t count, transparent;
    DirectionalTap taps[DIR_TAP_MAX];
} Directional;
static_assert(sizeof(Directional) <= 4096, "Directional blur must fit the effect constants");

static NSString *bs_msl_fx_directional_blur_directional(void) {
    static const char k_msl[] = {
#embed "shaders/fx_directional_blur_directional.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

static inline void emit(RawDirectional *u, int x, int y, double weight) {
    if (weight > 0) u->taps[u->count++] = (RawTap){ (int16_t)x, (int16_t)y, weight };
}

static void integrate(RawDirectional *u, double length, double angle, double bias) {
    // Canonicalise the axis and reverse the bias with it. sinpi/cospi give
    // exact zero cross-axis weights for horizontal and vertical exposures.
    angle = remainder(angle, 360);
    if (angle >= 90) { angle -= 180; bias = -bias; }
    else if (angle < -90) { angle += 180; bias = -bias; }
    double dx, dy;
    __sincospi(angle / 180, &dy, &dx);
    const int sy = dy < 0 ? -1 : 1;
    dy = fabs(dy);

    // Gather in the opposite direction to the visible streak. Walk cells in
    // increasing x and reflected y; the interval may end inside either cell.
    double t = -0.5 * length * (1 + bias);
    const double end = 0.5 * length * (1 - bias);
    int x = (int)floor(t * dx), y = (int)floor(t * dy);
    double a = 0, b = 0, c = 0, d = 0;
    while (t < end) {
        const double tx = dx > 0 ? (x + 1) / dx : INFINITY;
        const double ty = dy > 0 ? (y + 1) / dy : INFINITY;
        const double next = fmin(end, fmin(tx, ty));
        const double dt = next - t, mid = (t + next) * 0.5;
        const double f = mid * dx - x, g = mid * dy - y;
        // Along the line, each bilinear basis is quadratic. Its exact mean
        // is its midpoint value plus the signed product of slopes * dt²/12.
        const double k = dx * dy * dt * dt / 12, mass = dt / length;
        a += ((1-f)*(1-g) + k) * mass;
        b += (f*(1-g) - k) * mass;
        c += ((1-f)*g - k) * mass;
        d += (f*g + k) * mass;
        t = next;
        if (t == end) break;

        // Retire the two corners behind the crossing, carrying the shared
        // edge's weights into the next cell. A vertex crosses both axes.
        if (tx <= ty) {
            emit(u, x, sy*y, a);
            emit(u, x, sy*(y+1), c);
            x++;
            a = b;
            c = d;
            b = d = 0;
        }
        if (ty <= tx) {
            emit(u, x, sy*y, a);
            emit(u, x+1, sy*y, b);
            y++;
            a = c;
            b = d;
            c = d = 0;
        }
    }
    emit(u, x, sy*y, a);
    emit(u, x+1, sy*y, b);
    emit(u, x, sy*(y+1), c);
    emit(u, x+1, sy*(y+1), d);
}

static bool pack_bilinear(const RawDirectional *raw, Directional *out) {
    bool used[DIR_RAW_MAX] = {0};
    for (uint32_t i = 0; i < raw->count; i++) {
        if (used[i]) continue;
        used[i] = true;
        const RawTap a = raw->taps[i];
        uint32_t match = raw->count;
        const uint32_t lim = i + 8u < raw->count ? i + 8u : raw->count;
        for (uint32_t j = i + 1u; j < lim; j++) {
            if (used[j]) continue;
            const int md = abs((int)raw->taps[j].x - (int)a.x) + abs((int)raw->taps[j].y - (int)a.y);
            if (md == 1) { match = j; break; }
        }
        if (out->count >= DIR_TAP_MAX) return false;
        if (match < raw->count) {
            used[match] = true;
            const RawTap b = raw->taps[match];
            const double w = a.weight + b.weight;
            out->taps[out->count++] = (DirectionalTap){
                (float)((a.x * a.weight + b.x * b.weight) / w),
                (float)((a.y * a.weight + b.y * b.weight) / w),
                (float)w,
            };
        } else {
            out->taps[out->count++] = (DirectionalTap){ (float)a.x, (float)a.y, (float)a.weight };
        }
    }
    return true;
}

bool bs_fx_directional_blur(BsFx *fx, const float *p) {
    if (p[1] <= 0) return true;
    RawDirectional raw = {0};
    integrate(&raw, fminf(p[1], 160), p[2], fminf(fmaxf(p[3], -1), 1));
    Directional u = { .transparent = p[4] != 0 };
    if (!pack_bilinear(&raw, &u)) {
        bs_err_set(fx->err, fx->cap, "directional blur tap table overflow");
        return false;
    }
    static id<MTLComputePipelineState> pipeline;
    return bs_fx_pass(fx, &pipeline, bs_msl_fx_directional_blur_directional(), @"fx_directional_blur", &u, sizeof(u),
        fx->src.width, fx->src.height);
}
