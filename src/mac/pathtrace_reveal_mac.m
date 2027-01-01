// Opt-in 3D CG pass reveal-pulse host (MetalRT).
// Lazily compiles shaders/pathtrace_reveal.metal.inc per traversal mode and
// allocates a private scratch plate only when `frame->reveal.mode != 0`.
#import "pathtrace_internal.h"
#include <math.h>
#include <string.h>

#pragma GCC visibility push(hidden)

typedef struct {
    simd_float4 eye;    // xyz = eye, w = slope
    simd_float4 fwd;    // xyz = unit forward, w = 0
    simd_float4 right;  // xyz = unit right, w = 0
    simd_float4 up;     // xyz = unit up, w = 0
    simd_float4 du_dx;  // xyz = axis step per +1 x px, w = width
    simd_float4 du_dy;  // xyz = axis step per +1 y px, w = height
    simd_float4 origin; // xyz = wave origin, w = radius
    simd_float4 plane;  // xyz = unit plane normal, w = planar (1/0)
    simd_float4 edge;   // rgb = HDR edge color, w = edge width
    simd_float4 wire;   // rgb = HDR wire color, w = wire width
    simd_float4 params; // band_width, depth_scale, strength, mode
} BsRevealUniform;
static_assert(sizeof(BsRevealUniform) == 176, "BsRevealUniform must match MSL RevealUniform");

static id<MTLComputePipelineState> g_revealPSO[BsTraversalCount];
static id<MTLTexture> g_revealTmp;

static inline bool reveal_err(char *err, size_t cap, const char *msg) {
    bs_err_set(err, cap, msg);
    return false;
}

bool bs_trace_reveal_parse(const float *p, uint64_t n, BsTrace *frame, char *err, size_t cap) {
    typeof(frame->reveal) *out = &frame->reveal;
    memset(out, 0, sizeof(*out));
    if (n == 0u) return true;
    if (!p || n != BsPassRevealWords)
        return reveal_err(err, cap, "Scene3D pass reveal expects 0 or 20 floats");
    for (uint64_t i = 0; i < n; ++i)
        if (!isfinite(p[i])) return reveal_err(err, cap, "non-finite Scene3D pass reveal parameter");
    const float mode_f = p[7];
    if (mode_f < 0.0f || mode_f > (float)BsRevealMax || floorf(mode_f) != mode_f)
        return reveal_err(err, cap, "invalid Scene3D pass reveal mode");
    const float edge_w = p[11], wire_w = p[15], depth_s = p[17], strength = p[18];
    if (edge_w < 0.0f || wire_w < 0.0f || depth_s < 0.0f || strength < 0.0f || strength > 1.0f)
        return reveal_err(err, cap, "invalid Scene3D pass reveal width, depth_scale or strength");
    for (int i = 8; i <= 10; ++i)
        if (p[i] < 0.0f) return reveal_err(err, cap, "Scene3D pass reveal edge_color must be non-negative");
    for (int i = 12; i <= 14; ++i)
        if (p[i] < 0.0f) return reveal_err(err, cap, "Scene3D pass reveal wire_color must be non-negative");
    const uint32_t mode = (uint32_t)mode_f;
    const float radius = p[3];
    if (mode == BsRevealOff || radius <= 0.0f || strength <= 0.0f) return true;
    simd_float3 pn = simd_make_float3(p[4], p[5], p[6]);
    const float pn_len = simd_length(pn);
    const bool planar = pn_len > 1e-8f;
    out->mode = mode;
    out->origin = simd_make_float4(p[0], p[1], p[2], radius);
    out->plane = planar ? simd_make_float4(pn / pn_len, 1.0f) : simd_make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    out->edge = simd_make_float4(p[8], p[9], p[10], edge_w);
    out->wire = simd_make_float4(p[12], p[13], p[14], wire_w);
    out->params = simd_make_float4(p[16], depth_s, strength, (float)mode);
    return true;
}

static simd_float3 reveal_lens_right(simd_float3 n) {
    simd_float3 r = simd_make_float3(n.z, 0.0f, -n.x);
    return simd_length_squared(r) > 1e-12f ? simd_normalize(r) : simd_make_float3(1.0f, 0.0f, 0.0f);
}

// Mirrors `lens_at(cam, 0.5f)` in shaders/pathtrace_msl_common.metal.inc.
static void reveal_fill_lens(const float *c, uint32_t w, uint32_t h, BsRevealUniform *u) {
    const float t = (c[BS_CAM_CLOSE_TAN_HALF_FOV] > 0.0f) ? 0.5f : 0.0f;
    const simd_float3 e0 = simd_make_float3(c[BS_CAM_EYE_X], c[BS_CAM_EYE_Y], c[BS_CAM_EYE_Z]);
    const simd_float3 e1 = simd_make_float3(c[BS_CAM_CLOSE_EYE_X], c[BS_CAM_CLOSE_EYE_Y], c[BS_CAM_CLOSE_EYE_Z]);
    const simd_float3 t0 = simd_make_float3(c[BS_CAM_TARGET_X], c[BS_CAM_TARGET_Y], c[BS_CAM_TARGET_Z]);
    const simd_float3 t1 = simd_make_float3(c[BS_CAM_CLOSE_TARGET_X], c[BS_CAM_CLOSE_TARGET_Y], c[BS_CAM_CLOSE_TARGET_Z]);
    const simd_float3 eye = simd_mix(e0, e1, t);
    const simd_float3 target = simd_mix(t0, t1, t);
    const float slope = c[BS_CAM_TAN_HALF_FOV] + t * (c[BS_CAM_CLOSE_TAN_HALF_FOV] - c[BS_CAM_TAN_HALF_FOV]);
    simd_float3 diff = target - eye;
    if (simd_length_squared(diff) <= 1e-20f) diff = t0 - e0;
    const simd_float3 fwd = simd_length_squared(diff) > 1e-20f ? simd_normalize(diff) : simd_make_float3(0.0f, 0.0f, 1.0f);
    simd_float3 right = reveal_lens_right(-fwd);
    const float spin = c[BS_CAM_CLOSE_ROLL_DEG] - c[BS_CAM_OPEN_ROLL_DEG];
    const float ang = (c[BS_CAM_OPEN_ROLL_DEG] + t * (spin - 360.0f * roundf(spin / 360.0f))) * 0.01745329252f;
    right = cosf(ang) * right - sinf(ang) * simd_cross(right, fwd);
    const simd_float3 up = simd_cross(right, fwd);
    const float step = 2.0f * slope / (float)h;
    u->eye = simd_make_float4(eye, slope);
    u->fwd = simd_make_float4(fwd, 0.0f);
    u->right = simd_make_float4(right, 0.0f);
    u->up = simd_make_float4(up, 0.0f);
    u->du_dx = simd_make_float4(right * step, (float)w);
    u->du_dy = simd_make_float4(-up * step, (float)h);
}

static NSString *reveal_msl(unsigned moving) {
    static const char k_body[] = {
#embed "shaders/pathtrace_reveal.metal.inc"
    };
    static NSString *body;
    if (!body) body = bs_embed_msl(k_body, sizeof(k_body));
    return [NSString stringWithFormat:@"%@\n%@\n%@", bs_trace_traversal_msl(moving), bs_trace_finite_msl(), body];
}

bool bs_trace_reveal_apply(id<MTLCommandBuffer> cb, BsAccel tree, const BsTrace *frame,
                           id<MTLBuffer> vertices, id<MTLBuffer> indices, NSArray<BsAccel> *meshes,
                           id<MTLTexture> plate, id<MTLTexture> guide, id<MTLTexture> albedo,
                           uint32_t w, uint32_t h, char *err, size_t cap) {
    if (!frame || frame->reveal.mode == BsRevealOff) return true;
    const unsigned moving = bs_traversal(frame);
    if (moving >= BsTraversalCount)
        return reveal_err(err, cap, "invalid Scene3D traversal mode for pass reveal");
    if (!g_revealPSO[moving]) {
        g_revealPSO[moving] = bs_metal_compile_pipeline(reveal_msl(moving), @"pass_reveal", err, cap);
        if (!g_revealPSO[moving]) return false;
    }
    if (!g_revealTmp || g_revealTmp.width != w || g_revealTmp.height != h) {
        g_revealTmp = bs_metal_texture(MTLPixelFormatRGBA16Float, w, h,
                                       MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, 1);
        if (!g_revealTmp) return reveal_err(err, cap, "Scene3D pass reveal texture allocation failed");
    }
    BsRevealUniform uni = {0};
    reveal_fill_lens(frame->camera, w, h, &uni);
    uni.origin = frame->reveal.origin;
    uni.plane = frame->reveal.plane;
    uni.edge = frame->reveal.edge;
    uni.wire = frame->reveal.wire;
    uni.params = frame->reveal.params;

    id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb, "Scene3D pass reveal", err, cap);
    if (!ce) return false;
    bs_trace_accel_wait(cb, ce);
    [ce setComputePipelineState:g_revealPSO[moving]];
    [ce setAccelerationStructure:tree atBufferIndex:0];
    if (tree) [ce useResource:tree usage:MTLResourceUsageRead];
    for (BsAccel child in (frame->burnMeshes ?: meshes)) [ce useResource:child usage:MTLResourceUsageRead];
    [ce setBuffer:frame->burnVertices ?: vertices offset:0 atIndex:1];
    [ce setBuffer:frame->groomIndices ?: indices offset:0 atIndex:2];
    [ce setBuffer:frame->objects offset:0 atIndex:3];
    [ce setBytes:&uni length:sizeof(uni) atIndex:4];
    [ce setTexture:plate atIndex:0];
    [ce setTexture:guide atIndex:1];
    [ce setTexture:albedo atIndex:2];
    [ce setTexture:g_revealTmp atIndex:3];
    if (!bs_metal_dispatch(ce, w, h)) return false;

    id<MTLBlitCommandEncoder> blit = bs_metal_blit(cb, "Scene3D pass reveal copy", err, cap);
    if (!blit) return false;
    [blit copyFromTexture:g_revealTmp
              sourceSlice:0
              sourceLevel:0
             sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(w, h, 1)
                toTexture:plate
         destinationSlice:0
         destinationLevel:0
        destinationOrigin:MTLOriginMake(0, 0, 0)];
    [blit endEncoding];
    return true;
}

#pragma GCC visibility pop