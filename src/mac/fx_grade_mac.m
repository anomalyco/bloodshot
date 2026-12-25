// Ordered, single-pass linear grade. LayerEffect.grade packs the three exposed-white
// coordinates, then lift, gamma, gain, contrast, pivot and saturation in one effect record.
#import "fx_internal.h"

#include <math.h>
#include <simd/simd.h>

#pragma GCC visibility push(hidden)

typedef struct {
    float row[3][4];  // exposure + Bradford + wheel slopes, lift in w
    float power[4];   // reciprocal RGB gamma, Oklab chroma multiplier in w
    float contrast[4];
    uint32_t origin[4];
} BsGrade;

static NSString *bs_msl_fx_grade(void) {
    static const char k_msl[] = {
#embed "shaders/fx_grade.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

// B = Bradford * Rec709.to_xyz(), each row divided by its D65 response. B*1 = 1,
// so for M = inverse(B) * diag(d) * B the three gains are d = B * (M * 1).
// Only the basis is fixed here; the temperature/tint model lives in Blood.
static simd_double3x3 grade_matrix(const float *p) {
    const simd_double3 white = { p[1], p[2], p[3] };
    if (p[1] == p[2] && p[2] == p[3]) return simd_diagonal_matrix(white);
    const simd_double3x3 b = simd_matrix_from_rows(
        (simd_double3){0.448977469149745, 0.521954013361984, 0.029068517488271},
        (simd_double3){0.053526386533055, 0.924185489677259, 0.022288123789687},
        (simd_double3){0.019618183583808, 0.080424488991698, 0.899957327424494});
    const simd_double3x3 scales = simd_diagonal_matrix(simd_mul(b, white));
    return simd_mul(simd_inverse(b), simd_mul(scales, b));
}

bool bs_fx_grade(BsFx *fx, const float *p) {
    // bs_fx_set checks finiteness. Reject unbounded raw records before the reciprocal/power.
    // Allow 64x balance headroom above +16 stops (the coldest source peaks below 30x).
    const float maxWhite = 64 * 65536;
    bool neutral = p[13] == 1 && p[15] == 1;
    for (int i = 0; i < 3; i++) {
        if (fabsf(p[1+i]) > maxWhite || fabsf(p[4+i]) > 2 || p[7+i] < 0.5f || p[7+i] > 4 ||
            p[10+i] < 0 || p[10+i] > 8) {
            bs_err_set(fx->err, fx->cap, "grade white or wheel outside supported range");
            return false;
        }
        neutral = neutral && p[1+i] == 1 && p[4+i] == 0 && p[7+i] == 1 && p[10+i] == 1;
    }
    for (int i = 13; i <= 15; i++) {
        if (p[i] < 0 || p[i] > 4) {
            bs_err_set(fx->err, fx->cap, "grade contrast, pivot or saturation outside 0..4");
            return false;
        }
    }
    if (neutral) return true;
    const simd_double3x3 m = grade_matrix(p);
    BsGrade u = { .contrast = { p[13], (1 - p[13]) * p[14], fx->amount } };
    for (int i = 0; i < 3; i++) {
        const double slope = (double)p[10+i] - p[4+i];
        for (int j = 0; j < 3; j++)
            u.row[i][j] = (float)(m.columns[j][i] * slope);
        u.row[i][3] = p[4+i];
        u.power[i] = 1 / p[7+i];
    }
    u.power[3] = p[15];
    static id<MTLComputePipelineState> pipeline;
    if (fx->has_bounds && fx->can_crop_final) {
        const long W = (long)fx->src.width, H = (long)fx->src.height;
        const long bx0 = fx->bounds[0], by0 = fx->bounds[1], bx1 = fx->bounds[2], by1 = fx->bounds[3];
        if (bx1 > bx0 && by1 > by0) {
            const long halo = 6;
            const long vx0 = bx0 > halo ? bx0 - halo : 0;
            const long vy0 = by0 > halo ? by0 - halo : 0;
            const long vx1 = bx1 + halo < W ? bx1 + halo : W;
            const long vy1 = by1 + halo < H ? by1 + halo : H;
            if ((vx1 - vx0) * (vy1 - vy0) < W * H / 2) {
                u.origin[0] = (uint32_t)vx0;
                u.origin[1] = (uint32_t)vy0;
                return bs_fx_pass(fx, &pipeline, bs_msl_fx_grade(), @"fx_grade", &u, sizeof(u), (NSUInteger)(vx1 - vx0),
                    (NSUInteger)(vy1 - vy0));
            }
        }
    }
    return bs_fx_pass(fx, &pipeline, bs_msl_fx_grade(), @"fx_grade", &u, sizeof(u), fx->src.width, fx->src.height);
}
