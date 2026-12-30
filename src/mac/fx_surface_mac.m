// Tag 18: a regular material grid deformed in destination pixel-centre coordinates.
// Shared vertices and one indexed draw give every internal edge a single owner.
#import "fx_internal.h"

#include <math.h>

#pragma GCC visibility push(hidden)

#include "fx_surface_pose.h"

typedef struct {
    float canvas[2];
    uint32_t cols, rows;
    float crop[4];
} Surface;
typedef struct {
    uint32_t first, second, axis;
    float phase;
    float deformation, shading, sheen, occlusion;
    float finish, strength, key_x, key_y;
    float size, relief;
    uint32_t height_axis, pad;
} Cloth;
static_assert(sizeof(Cloth) == 64);

static_assert(sizeof(Vertex) == 12 && sizeof(Vertex) * MAX_POINTS <= 4096 && sizeof(Surface) == 32);

static bool reject(char *err, size_t cap, const char *what) {
    bs_err_set(err, cap, what);
    return false;
}

// Surface-bank record layouts (plain meshes begin with cols in 2..17):
//   plain:       [cols, rows, xy...]
//   cloth (-1):  [-1, axis, deformation, shading, sheen, occlusion, relief, height_axis,
//                 cols, rows, xy..., fields (6 * axis²), dense (height_axis²)]
//   depth (-2):  [-2, cols, rows, xy..., z...]
//   both  (-3):  [-3, <same 7 cloth words>, cols, rows, xy..., z..., fields, dense]
// Each dense word packs (u8 gain << 16) + signed i16 height + 16384 into an exact 24-bit float.
enum {
    UV_SCALE = 32768,
    LIGHT_SCALE = 4096,
    CLOTH_HEADER = 8,
    CLOTH_STRIDE = 6,
    TAG_CLOTH = -1,
    TAG_DEPTH = -2,
    TAG_DEPTH_CLOTH = -3,
};

static unsigned cloth_header(const float *p) {
    return (p[0] == TAG_CLOTH || p[0] == TAG_DEPTH_CLOTH) ? CLOTH_HEADER : 0;
}

static bool depth_mesh(const float *p) {
    return p[0] == TAG_DEPTH || p[0] == TAG_DEPTH_CLOTH;
}

static const float *geometry(const float *p) {
    return p + (p[0] == TAG_DEPTH ? 1 : cloth_header(p));
}

static bool monotone(const float *corner, int n) {
    // Test the symmetric part of the Jacobian at all four bilinear extrema.
    // Convexity keeps this lower bound valid between adjacent shutter taps.
    const float bias = .86f * UV_SCALE / (n - 1);
    for (int i = 0; i < 2; ++i) {
        const float *h = corner + CLOTH_STRIDE * i * n;
        for (int j = 0; j < 2; ++j) {
            const float *v = corner + CLOTH_STRIDE * j;
            float x = h[CLOTH_STRIDE] - h[0] + bias, y = v[CLOTH_STRIDE * n + 1] - v[1] + bias;
            float shear = h[CLOTH_STRIDE + 1] - h[1] + v[CLOTH_STRIDE * n] - v[0];
            if (!(x > 0 && 4 * x * y > shear * shear)) return false;
        }
    }
    return true;
}

static bool valid_cloth(const float *data, int n) {
    for (int i = 0; i < n * n; i++) {
        const float *f = data + CLOTH_STRIDE * i;
        int x = i % n, y = i / n;
        if (!(f[2] >= 0 && f[2] <= 4 * LIGHT_SCALE && f[3] >= 0 && f[3] <= LIGHT_SCALE)) return false;
        if (((x == 0 || x == n - 1) && f[0] != 0) || ((y == 0 || y == n - 1) && f[1] != 0)) return false;
        if (!(fabsf(f[0]) <= UV_SCALE / 8 && fabsf(f[1]) <= UV_SCALE / 8)) return false;
        if (!(f[4] >= 0 && f[4] <= LIGHT_SCALE && fabsf(f[5]) <= UV_SCALE / 2)) return false;
        if (x + 1 < n && y + 1 < n && !monotone(f, n)) return false;
    }
    return true;
}

// Fail closed: even a malformed replacement invalidates old offsets.
bool bs_fx_set_surfaces(BsFxStack *stack, const float *words, uint64_t len, char *err, size_t cap) {
    stack->surfaces = (BsFxSurfaces){0};
    if (!len) return true;
    if (!words || len > MAX_WORDS) return reject(err, cap, "invalid surface bank length");
    NSData *copy = [[NSData alloc] initWithBytes:words length:len * sizeof(float)];
    NSMutableData *starts = [[NSMutableData alloc] initWithLength:(len + 7) / 8];
    if (!copy || !starts) return reject(err, cap, "allocating surface bank");
    uint8_t *bits = starts.mutableBytes;
    bool cloth = false;
    for (NSUInteger i = 0; i < len;) {
        const float *record = (const float *)copy.bytes + i;
        NSUInteger extra = record[0] == TAG_DEPTH ? 1 : 0;
        const unsigned header = cloth_header(record);
        NSUInteger heights = 0;
        if (header) {
            if (len - i < CLOTH_HEADER || !(record[1] >= 9 && record[1] <= 129) || floorf(record[1]) != record[1])
                return reject(err, cap, "invalid cloth axis");
            for (unsigned k = 2; k <= 6; ++k)
                if (!(record[k] >= 0 && record[k] <= 1)) return reject(err, cap, "invalid cloth strength");
            if (!(record[7] > record[1] && record[7] <= 513 && floorf(record[7]) == record[7]))
                return reject(err, cap, "invalid dense height axis");
            heights = (NSUInteger)record[7] * (NSUInteger)record[7];
            extra = CLOTH_HEADER + CLOTH_STRIDE * (NSUInteger)record[1] * (NSUInteger)record[1] + heights;
            cloth = true;
        }
        const float *p = geometry(record);
        if (len - i < 2 + extra || !(p[0] >= 2 && p[0] <= MAX_AXIS && p[1] >= 2 && p[1] <= MAX_AXIS)
            || p[0] != floorf(p[0]) || p[1] != floorf(p[1]))
            return reject(err, cap, "expected 2..17 columns and rows in surface grid");
        const bool folded = depth_mesh(record);
        const NSUInteger size = 2 + (folded ? 3 : 2) * (NSUInteger)p[0] * (NSUInteger)p[1];
        if (len - i < size + extra) return reject(err, cap, "truncated surface grid");
        if (!pose(p, p, 0, NULL, folded)) return reject(err, cap, "invalid, folded or overlapping surface grid");
        if (header && !valid_cloth(p + size, (int)record[1])) return reject(err, cap, "invalid cloth detail field");
        for (NSUInteger j = size + extra - heights; j < size + extra; ++j) {
            float v = record[j];
            if (!(v >= 0 && v < (1 << 24) && floorf(v) == v && ((uint32_t)v & 65535) <= UV_SCALE))
                return reject(err, cap, "invalid dense height/light pair");
        }
        bits[i / 8] |= 1u << (i % 8);
        i += size + extra;
    }
    if (cloth) {
        stack->surfaces.cloth = [bs_metal_device() newBufferWithBytes:copy.bytes length:copy.length
                                                            options:MTLResourceStorageModeShared];
        if (!stack->surfaces.cloth) return reject(err, cap, "allocating cloth detail bank");
    }
    stack->surfaces.words = copy;
    stack->surfaces.starts = starts;
    return true;
}

// The effect stack has already checked finiteness. A pair of coordinates can
// look like valid dimensions, so offsets must land on indexed record starts.
bool bs_fx_bind_surface(BsFxSurfaces *bank, const float *p, char *err, size_t cap) {
    const float *words = bank->words.bytes;
    const uint8_t *bits = bank->starts.bytes;
    const NSUInteger len = bank->words.length / sizeof(float);
    for (unsigned j = 1; j <= 2; ++j) {
        if (p[j] < 0 || p[j] >= len || p[j] != floorf(p[j]))
            return reject(err, cap, "unbound or invalid surface grid offset");
        const NSUInteger i = (NSUInteger)p[j];
        if (!(bits[i / 8] & (1u << (i % 8)))) return reject(err, cap, "surface offset is not a grid header");
    }
    const float *a = words + (NSUInteger)p[1], *b = words + (NSUInteger)p[2];
    if (depth_mesh(a) != depth_mesh(b) || cloth_header(a) != cloth_header(b) ||
        memcmp(a, b, cloth_header(a) * sizeof(float)))
        return reject(err, cap, "incompatible cloth samples");
    a = geometry(a);
    b = geometry(b);
    if (a[0] != b[0] || a[1] != b[1]) return reject(err, cap, "surface grid dimensions differ");
    if (p[3] < 0 || p[3] > 1 || p[4] < 0 || p[5] < 0 || p[6] <= 0 || p[7] <= 0)
        return reject(err, cap, "invalid surface mix or source aperture");
    if (p[8] != 0 && (!cloth_header(words + (NSUInteger)p[1]) ||
                      p[8] < 1 || p[8] > 4 || p[8] != floorf(p[8]) ||
                      p[9] < 0 || p[9] > 1 || fabsf(p[10]) > 180 || p[11] < 0.5f || p[11] > 3))
        return reject(err, cap, "invalid cloth material parameters");
    if (p[8] == 0) {
        for (unsigned i = 8; i < 12; ++i)
            if (p[i] != 0) return reject(err, cap, "unexpected surface effect parameters");
    }
    if (!isfinite(p[12]) || !isfinite(p[13]) || !isfinite(p[14]) ||
        !isfinite(1.0f + p[12]) || !(1.0f + p[12] > 0.0f) || p[15] != 0.0f)
        return reject(err, cap, "invalid surface camera transform");
    bank->armed = true;
    return true;
}

static NSString *bs_msl_fx_surface(void) {
    static const char k_msl[] = {
#embed "shaders/fx_surface.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

// The FX lock protects these immutable GPU resources. A shorter grid of the
// same width uses a prefix of the same index buffer, even within one shutter.
static id<MTLBuffer> surface_indices(unsigned cols) {
    static id<MTLBuffer> buffers[MAX_AXIS + 1];
    if (!buffers[cols]) {
        uint16_t indices[6 * (MAX_AXIS-1) * (MAX_AXIS-1)];
        unsigned n = 0;
        for (unsigned y = 0; y < MAX_AXIS-1; ++y) {
            for (unsigned x = 0; x < cols-1; ++x) {
                uint16_t tl = y * cols + x, br = tl + cols + 1;
                indices[n++] = tl;
                indices[n++] = tl + 1;
                indices[n++] = br;
                indices[n++] = tl;
                indices[n++] = br;
                indices[n++] = br - 1;
            }
        }
        buffers[cols] = [bs_metal_device() newBufferWithBytes:indices length:n * sizeof(*indices)
                                                      options:MTLResourceStorageModeShared];
    }
    return buffers[cols];
}

static id<MTLRenderPipelineState> surface_pipeline(bool cloth, bool folded, char *err, size_t cap) {
    static id<MTLRenderPipelineState> pipelines[2][2];
    if (pipelines[folded][cloth]) return pipelines[folded][cloth];
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
    if (folded) d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    pipelines[folded][cloth] = bs_metal_compile_render_pipeline(
        bs_metal_device(), bs_msl_fx_surface(), nil, "surface",
        folded ? @"folded_vertex" : @"surface_vertex",
        cloth ? @"cloth_fragment" : @"surface_fragment",
        d, err, cap);
    return pipelines[folded][cloth];
}

// A transparent texel (including an unprinted back face) writes depth
// too. Otherwise the ink on a hidden flap shines through blank fabric.
static id<MTLDepthStencilState> sheet_depth(void) {
    static id<MTLDepthStencilState> state;
    if (!state) {
        MTLDepthStencilDescriptor *d = [MTLDepthStencilDescriptor new];
        d.depthCompareFunction = MTLCompareFunctionGreaterEqual;
        d.depthWriteEnabled = YES;
        state = [bs_metal_device() newDepthStencilStateWithDescriptor:d];
    }
    return state;
}

// Subtract the larger term first: adding a tiny positive width to an origin
// exactly on the right edge can round back to the edge, even in double.
static bool fits(double origin, double size, double extent) {
    return fmin(origin, size) <= extent - fmax(origin, size);
}

bool bs_fx_surface(BsFx *fx, const float *p) {
    BsFxSurfaces *bank = &fx->stack->surfaces;
    if (!bank->armed) return reject(fx->err, fx->cap, "surface bank changed after layer arm");
    const NSUInteger w = fx->src.width, h = fx->src.height;
    if (!fits(p[4], p[6], w) || !fits(p[5], p[7], h))
        return reject(fx->err, fx->cap, "surface aperture outside canvas");
    const float *words = bank->words.bytes;
    const float *record = words + (NSUInteger)p[1];
    const float *a = geometry(record), *b = geometry(words + (NSUInteger)p[2]);
    const unsigned header = cloth_header(record);
    const bool folded = depth_mesh(record);
    Vertex vertices[MAX_POINTS];
    if (!pose(a, b, p[3], vertices, folded))
        return reject(fx->err, fx->cap, "folded or overlapping interpolated surface");
    Surface u = {{w, h}, a[0], a[1], {p[4], p[5], p[6], p[7]}};
    if (p[12] != 0.0f || p[13] != 0.0f || p[14] != 0.0f) {
        const double scale = 1.0 + (double)p[12], tx = (double)p[13], ty = (double)p[14];
        for (unsigned k = 0; k < u.cols * u.rows; ++k) {
            const double px = (double)vertices[k].x * scale + tx;
            const double py = (double)vertices[k].y * scale + ty;
            if (!(fabs(px) <= 1048576.0 && fabs(py) <= 1048576.0))
                return reject(fx->err, fx->cap, "projected surface vertex out of range");
            vertices[k].x = (float)px;
            vertices[k].y = (float)py;
        }
    }
    id<MTLRenderPipelineState> pipeline = surface_pipeline(header != 0, folded, fx->err, fx->cap);
    if (!pipeline) return false;
    id<MTLBuffer> indices = surface_indices(u.cols);
    if (!indices) return reject(fx->err, fx->cap, "allocating surface indices");

    // Consecutive surface effects must never sample their own render target.
    id<MTLTexture> __strong *dst = &bank->target[fx->src == bank->target[0] ? 1 : 0];
    if ((*dst).width != w || (*dst).height != h) {
        *dst = bs_metal_texture(MTLPixelFormatRGBA16Float, (uint32_t)w, (uint32_t)h,
                               MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget, 1);
        if (!*dst) return reject(fx->err, fx->cap, "allocating surface target");
    }
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = *dst;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    if (folded) {
        if (bank->depth.width != w || bank->depth.height != h)
            bank->depth = bs_metal_texture(MTLPixelFormatDepth32Float, (uint32_t)w, (uint32_t)h,
                                           MTLTextureUsageRenderTarget, 1);
        if (!bank->depth || !sheet_depth()) return reject(fx->err, fx->cap, "allocating surface depth");
        rp.depthAttachment.texture = bank->depth;
        rp.depthAttachment.loadAction = MTLLoadActionClear;
        rp.depthAttachment.clearDepth = 0;
        rp.depthAttachment.storeAction = MTLStoreActionDontCare;
    }
    id<MTLRenderCommandEncoder> enc = [fx->cb renderCommandEncoderWithDescriptor:rp];
    if (!enc) return reject(fx->err, fx->cap, "creating surface encoder");
    // Like Puppet, declare ShaderStamp's backing buffer as a fragment read.
    // The render pass otherwise tracks textures directly across encoder boundaries.
    if (fx->src.buffer) [enc useResource:fx->src.buffer usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
    [enc setRenderPipelineState:pipeline];
    [enc setFrontFacingWinding:MTLWindingClockwise];
    if (folded) [enc setDepthStencilState:sheet_depth()];
    [enc setVertexBytes:vertices length:u.cols * u.rows * sizeof(Vertex) atIndex:0];
    [enc setVertexBytes:&u length:sizeof(u) atIndex:1];
    [enc setFragmentBytes:&u length:sizeof(u) atIndex:0];
    if (header) {
        uint32_t skip = header + 2 + (folded ? 3 : 2) * u.cols * u.rows;
        float angle = p[10] * (float)(M_PI / 180.0);
        Cloth c = {(uint32_t)p[1] + skip, (uint32_t)p[2] + skip, (uint32_t)record[1],
                   p[3], record[2], record[3], record[4], record[5],
                   p[8], p[9], cosf(angle), sinf(angle), p[11], record[6],
                   (uint32_t)record[7], 0};
        [enc setFragmentBytes:&c length:sizeof(c) atIndex:1];
        [enc setFragmentBuffer:bank->cloth offset:0 atIndex:2];
    }
    [enc setFragmentTexture:fx->src atIndex:0];
    [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:6 * (u.cols-1) * (u.rows-1)
                     indexType:MTLIndexTypeUInt16 indexBuffer:indices indexBufferOffset:0];
    [enc endEncoding];
    double min_x = INFINITY, min_y = INFINITY, max_x = -INFINITY, max_y = -INFINITY;
    for (unsigned k = 0; k < u.cols * u.rows; ++k) {
        if (vertices[k].x < min_x) min_x = vertices[k].x;
        if (vertices[k].y < min_y) min_y = vertices[k].y;
        if (vertices[k].x > max_x) max_x = vertices[k].x;
        if (vertices[k].y > max_y) max_y = vertices[k].y;
    }
    long x0 = (long)floor(min_x) - 2, y0 = (long)floor(min_y) - 2;
    long x1 = (long)ceil(max_x) + 2, y1 = (long)ceil(max_y) + 2;
    fx->bounds[0] = x0 < 0 ? 0 : (x0 > (long)w ? (long)w : x0);
    fx->bounds[1] = y0 < 0 ? 0 : (y0 > (long)h ? (long)h : y0);
    fx->bounds[2] = x1 < 0 ? 0 : (x1 > (long)w ? (long)w : x1);
    fx->bounds[3] = y1 < 0 ? 0 : (y1 > (long)h ? (long)h : y1);
    fx->has_bounds = true;
    fx->src = *dst;
    fx->barrier = false;
    return true;
}
