// Perspective warp, tag 8. Both camera planes and corner pins arrive as a screen-to-source
// homography (columns in words 1..9), a source crop (10..13) and optional upper W limit (14).
// Clip each pixel analytically in screen space, before dividing by inverse depth.
#import "fx_internal.h"

#include <math.h>
#include <string.h>

#pragma GCC visibility push(hidden)

typedef struct {
    float col[3][4];
    float edge[5][4];   // signed distance to left, top, right, bottom and near, in output pixels
    float crop[4];      // sample between the first and last texel centres of the crop
} BsProject;

static NSString *bs_msl_fx_project(void) {
    static const char k_msl[] = {
#embed "shaders/fx_project.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

// Each source constraint is linear in homogeneous space: e.g. U - left * W >= 0.
// Normalise once per layer, so an edge always takes one output pixel to go from
// transparent to opaque. Constant constraints include a front-facing parallel plane.
static void project_edge(float *out, double x, double y, double c) {
    const double n = hypot(x, y);
    if (n == 0) {
        out[2] = c >= 0 ? 1.0f : -1.0f;
        return;
    }
    out[0] = (float)(x / n);
    out[1] = (float)(y / n);
    out[2] = (float)fmax(-1e30, fmin(1e30, c / n));
}

bool bs_fx_project(BsFx *fx, const float *p) {
    const NSUInteger w = fx->src.width, h = fx->src.height;
    const float x0 = fmaxf(0, p[10]), y0 = fmaxf(0, p[11]);
    const float x1 = fminf((float)w, p[12]), y1 = fminf((float)h, p[13]);
    const float max_w = p[14];
    // Identity is a no-op only if there is no crop and every pixel survives the near clip.
    if (x0 == 0 && y0 == 0 && x1 == w && y1 == h && p[9] > 0 && (max_w == 0 || p[9] <= max_w)
        && p[1] == p[9] && p[5] == p[9] && p[2] == 0 && p[3] == 0 && p[4] == 0 && p[6] == 0
        && p[7] == 0 && p[8] == 0) return true;

    // The zero matrix still dispatches: a hidden layer must replace the previous result.
    BsProject u = {0};
    if (x1 > x0 && y1 > y0 && max_w >= 0) {
        for (int i = 0; i < 3; ++i)
            memcpy(u.col[i], p + 1 + 3 * i, 3 * sizeof(float));
        const double zx = p[3], zy = p[6], zc = p[9];
        project_edge(u.edge[0], p[1] - x0*zx, p[4] - x0*zy, p[7] - x0*zc);
        project_edge(u.edge[1], p[2] - y0*zx, p[5] - y0*zy, p[8] - y0*zc);
        project_edge(u.edge[2], x1*zx - p[1], x1*zy - p[4], x1*zc - p[7]);
        project_edge(u.edge[3], y1*zx - p[2], y1*zy - p[5], y1*zc - p[8]);
        // W = 1/Z up to a positive scale. Rejecting W <= 0 alone would reveal
        // the part between the camera and the near plane.
        if (max_w > 0) project_edge(u.edge[4], -zx, -zy, max_w - zc);
        else u.edge[4][2] = 1.0f;
        u.crop[0] = fminf(x0 + 0.5f, (x0 + x1) * 0.5f);
        u.crop[1] = fminf(y0 + 0.5f, (y0 + y1) * 0.5f);
        u.crop[2] = fmaxf(x1 - 0.5f, u.crop[0]);
        u.crop[3] = fmaxf(y1 - 0.5f, u.crop[1]);
    }
    static id<MTLComputePipelineState> pipeline;
    return bs_fx_pass(fx, &pipeline, bs_msl_fx_project(), @"fx_project", &u, sizeof(u), w, h);
}
