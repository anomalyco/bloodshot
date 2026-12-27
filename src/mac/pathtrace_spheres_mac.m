// Hardware-accelerated MetalRT sphere cloud primitive: direct bounding-box
// primitive acceleration structure (MTLAccelerationStructureBoundingBoxGeometryDescriptor)
// paired with an analytic ray-sphere intersection function.
// Zero cost and zero bindings when a scene submits no sphere clouds.
#import "pathtrace_internal.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma GCC visibility push(hidden)

enum { BsSphereMaxClouds = 4096 };

typedef struct {
    simd_float4 cx;     // col 0, first (bits as uint32)
    simd_float4 cy;     // col 1, count (bits as uint32)
    simd_float4 cz;     // col 2, uniform scale
    simd_float4 origin; // translation, isIdentity (1/0)
} BsSphereXform;
static_assert(sizeof(BsSphereXform) == 64, "BsSphereXform must match MSL SphereXform");

static inline bool sp_err(char *err, size_t cap, const char *msg) {
    bs_err_set(err, cap, msg);
    return false;
}

static inline uint32_t f32_bits(float v) {
    uint32_t b;
    memcpy(&b, &v, sizeof(b));
    return b;
}

static inline float u32_as_f32(uint32_t b) {
    float v;
    memcpy(&v, &b, sizeof(v));
    return v;
}

static inline bool f32_finite_bits(uint32_t b) {
    return (b & 0x7f800000u) < 0x7f800000u;
}

static void split_spheres_msl(NSString * __strong *coreOut,
                              NSString * __strong *surfOut,
                              NSString * __strong *genOut) {
    static NSString *s_core, *s_surf, *s_gen;
    if (!s_core) {
        static const char bytes[] = {
#embed "shaders/pathtrace_spheres.metal.inc"
        };
        NSString *all = bs_embed_msl(bytes, sizeof(bytes));
        NSArray<NSString *> *p1 = [all componentsSeparatedByString:@"// --- SURFACE ---"];
        NSCAssert(p1.count == 2, @"Expected // --- SURFACE --- marker in pathtrace_spheres.metal.inc");
        NSArray<NSString *> *p2 = [p1[1] componentsSeparatedByString:@"// --- GEN_AABB ---"];
        NSCAssert(p2.count == 2, @"Expected // --- GEN_AABB --- marker in pathtrace_spheres.metal.inc");
        s_core = p1[0];
        s_surf = p2[0];
        s_gen = p2[1];
    }
    if (coreOut) *coreOut = s_core;
    if (surfOut) *surfOut = s_surf;
    if (genOut) *genOut = s_gen;
}

NSString *bs_trace_spheres_msl(void) {
    NSString *s = nil;
    split_spheres_msl(&s, NULL, NULL);
    return s;
}

NSString *bs_trace_spheres_surface_msl(void) {
    NSString *s = nil;
    split_spheres_msl(NULL, &s, NULL);
    return s;
}

// Resident single-entry BLAS cache (byte-compared, never address-compared) and
// reusable scratch/world/AABB buffers, protected by bs_cv_mu.
typedef struct {
    id<MTLDevice> dev;
    id<MTLComputePipelineState> genAabbPSO;
    id<MTLBuffer> raw, world, aabb;
    BsAccel blas;
    NSData *xforms;
    NSUInteger count;
    bool hasExt, hasRot;
} BsSphereBlasCache;

// Resident single-entry parse and prepared-table caches (byte-compared against
// caller slices, never caller-pointer-compared; buffers are immutable once cached
// and freshly allocated on every miss so in-flight command buffers stay safe).
typedef struct {
    id<MTLDevice> dev;
    uint64_t ns, ne, nsp, nm;
    NSData *spans, *mats;
    id<MTLBuffer> rawBuf;
    NSData *objs, *clouds, *xforms;
    uint32_t total, cloudCount, unionMask;
    bool tight, mixedMask, anyTransform, hasExt, hasRot;
} BsSphereParseCache;

typedef struct {
    id<MTLBuffer> comb;
    NSUInteger combBase;
    uint32_t combClouds;
    NSData *combObjData;
    id<MTLBuffer> combMatExt;
    id<MTLBuffer> cloudsBuf;
    NSUInteger cloudsBase;
    uint32_t cloudsCount;
    NSData *cloudsData;
    id<MTLBuffer> hdrBuf;
    BsSphereHeader hdr;
} BsSpherePrepCache;

typedef struct {
    BsSphereBlasCache blas;
    BsSphereParseCache parse;
    BsSpherePrepCache prep;
} BsSphereState;
static BsSphereState g_spheres;

static void sp_clear_parse_cache(void) { g_spheres.parse = (BsSphereParseCache){0}; }
static void sp_clear_prep_tables(void) { g_spheres.prep = (BsSpherePrepCache){0}; }

static bool sp_parse_spheres_match(const float *spheres, const uint32_t *ext,
                                   const uint32_t *rotSrc, const uint32_t *spans, uint64_t rawClouds) {
    const size_t baseBytes = (size_t)g_spheres.parse.total * 16u;
    const size_t extBytes = g_spheres.parse.hasExt ? (size_t)g_spheres.parse.total * 32u : 0u;
    const size_t rotBytes = g_spheres.parse.hasRot ? (size_t)g_spheres.parse.total * 16u : 0u;
    if (g_spheres.parse.rawBuf.length < baseBytes + extBytes + rotBytes) return false;
    const uint8_t *raw = (const uint8_t *)g_spheres.parse.rawBuf.contents;
    const uint8_t *rawExt = raw + baseBytes;
    const uint8_t *rawRot = rawExt + extBytes;
    if (g_spheres.parse.tight) {
        if (memcmp(raw, spheres, baseBytes) != 0) return false;
        return (extBytes + rotBytes == 0u) || memcmp(rawExt, ext, extBytes + rotBytes) == 0;
    }
    uint32_t outCursor = 0u;
    for (uint64_t c = 0; c < rawClouds; ++c) {
        const uint32_t first = spans[c * 2u];
        const uint32_t cnt = spans[c * 2u + 1u];
        if (cnt == 0u) continue;
        if (memcmp(raw + (size_t)outCursor * 16u, spheres + (uint64_t)first * 4u, (size_t)cnt * 16u) != 0)
            return false;
        if (g_spheres.parse.hasExt &&
            memcmp(rawExt + (size_t)outCursor * 32u, ext + (uint64_t)first * 8u, (size_t)cnt * 32u) != 0)
            return false;
        if (g_spheres.parse.hasRot &&
            memcmp(rawRot + (size_t)outCursor * 16u, rotSrc + (uint64_t)first * 4u, (size_t)cnt * 16u) != 0)
            return false;
        outCursor += cnt;
    }
    return true;
}

void bs_trace_spheres_clear(BsTrace *frame) {
    if (!frame) return;
    frame->spheres = (BsSpheres){0};
}

void bs_trace_spheres_invalidate(void) {
    sp_clear_parse_cache();
    sp_clear_prep_tables();
    g_spheres.blas.blas = nil;
    g_spheres.blas.xforms = nil;
    g_spheres.blas.count = 0;
}

static bool sp_check_xform(const BsObject *o, BsSphereXform *out, bool *isIdent, char *err, size_t cap) {
    const simd_float3 x = o->x.xyz, y = o->y.xyz, z = o->z.xyz, tr = o->origin.xyz;
    const float lx = simd_length(x), ly = simd_length(y), lz = simd_length(z);
    if (!(lx > 1e-6f) || !(ly > 1e-6f) || !(lz > 1e-6f))
        return sp_err(err, cap, "SphereCloud3D requires a non-singular transform");
    const float tol = 1e-3f * lx;
    if (fabsf(lx - ly) > tol || fabsf(lx - lz) > tol)
        return sp_err(err, cap, "SphereCloud3D requires a uniform scale transform");
    const float inv = 1.0f / lx;
    const simd_float3 ux = x * inv, uy = y * inv, uz = z * inv;
    if (fabsf(simd_dot(ux, uy)) > 1e-3f || fabsf(simd_dot(uy, uz)) > 1e-3f || fabsf(simd_dot(uz, ux)) > 1e-3f)
        return sp_err(err, cap, "SphereCloud3D requires an orthogonal transform (no shear)");
    const bool ident = (lx == 1.0f &&
                        x.x == 1.0f && x.y == 0.0f && x.z == 0.0f &&
                        y.x == 0.0f && y.y == 1.0f && y.z == 0.0f &&
                        z.x == 0.0f && z.y == 0.0f && z.z == 1.0f &&
                        tr.x == 0.0f && tr.y == 0.0f && tr.z == 0.0f);
    *isIdent = ident;
    out->cx = simd_make_float4(x, 0.0f);
    out->cy = simd_make_float4(y, 0.0f);
    out->cz = simd_make_float4(z, lx);
    out->origin = simd_make_float4(tr, ident ? 1.0f : 0.0f);
    return true;
}

bool bs_trace_spheres_parse(const float *spheres, uint64_t ns,
                            const uint32_t *ext, uint64_t ne,
                            const uint32_t *spans, uint64_t nsp,
                            const float *materials, uint64_t nm,
                            BsTrace *frame, char *err, size_t cap) {
    bs_trace_spheres_clear(frame);
    if (ns == 0u && ne == 0u && nsp == 0u && nm == 0u) return true;
    if ((ns > 0u && !spheres) || (ne > 0u && !ext) || (nsp > 0u && !spans) || (nm > 0u && !materials))
        return sp_err(err, cap, "invalid SphereCloud3D slice");
    if ((ns % 4u) != 0u || (nsp % 2u) != 0u)
        return sp_err(err, cap, "SphereCloud3D expects 4 floats per sphere and 2 u32s per span");
    const uint64_t rawSpheres = ns / 4u;
    const uint64_t rawClouds = nsp / 2u;
    if (rawSpheres > (uint64_t)UINT32_MAX / 16u)
        return sp_err(err, cap, "SphereCloud3D sphere count overflow");
    const bool hasExt = rawSpheres > 0u && (ne == rawSpheres * 8u || ne == rawSpheres * 12u);
    const bool hasRot = rawSpheres > 0u && (ne == rawSpheres * 4u || ne == rawSpheres * 12u);
    if (ne != 0u && !hasExt && !hasRot)
        return sp_err(err, cap, "SphereCloud3D ext expects 0, 4, 8, or 12 u32s per sphere");
    const uint32_t *rotSrc = hasRot ? (ext + (hasExt ? rawSpheres * 8u : 0u)) : NULL;
    if (nm != rawClouds * (uint64_t)BsInstanceFloats)
        return sp_err(err, cap, "SphereCloud3D material count does not match span count");
    if (rawClouds > BsSphereMaxClouds)
        return sp_err(err, cap, "SphereCloud3D exceeds maximum cloud count");
    if (rawClouds == 0u || rawSpheres == 0u) {
        for (uint64_t c = 0; c < rawClouds; ++c) {
            if (spans[c * 2u] != 0u || spans[c * 2u + 1u] != 0u)
                return sp_err(err, cap, "SphereCloud3D span outside empty sphere buffer");
        }
        return true;
    }

    id<MTLDevice> dev = bs_metal_device();
    const size_t spansBytes = (size_t)nsp * sizeof(uint32_t);
    const size_t matsBytes = (size_t)nm * sizeof(float);
    if (dev && g_spheres.parse.rawBuf && g_spheres.parse.dev == dev &&
        g_spheres.parse.ns == ns && g_spheres.parse.ne == ne &&
        g_spheres.parse.nsp == nsp && g_spheres.parse.nm == nm &&
        g_spheres.parse.hasExt == hasExt && g_spheres.parse.hasRot == hasRot &&
        g_spheres.parse.spans && g_spheres.parse.spans.length == spansBytes &&
        g_spheres.parse.mats && g_spheres.parse.mats.length == matsBytes &&
        memcmp(g_spheres.parse.spans.bytes, spans, spansBytes) == 0 &&
        memcmp(g_spheres.parse.mats.bytes, materials, matsBytes) == 0 &&
        sp_parse_spheres_match(spheres, ext, rotSrc, spans, rawClouds)) {
        frame->spheres.rawBuf = g_spheres.parse.rawBuf;
        frame->spheres.objectsData = g_spheres.parse.objs;
        frame->spheres.cloudsData = g_spheres.parse.clouds;
        frame->spheres.xformsData = g_spheres.parse.xforms;
        frame->spheres.totalCount = g_spheres.parse.total;
        frame->spheres.cloudCount = g_spheres.parse.cloudCount;
        frame->spheres.unionMask = g_spheres.parse.unionMask;
        frame->spheres.mixedMask = g_spheres.parse.mixedMask;
        frame->spheres.anyTransform = g_spheres.parse.anyTransform;
        frame->spheres.hasExt = g_spheres.parse.hasExt;
        frame->spheres.hasRot = g_spheres.parse.hasRot;
        return true;
    }

    // Validate each cloud's span and material, compacting empty clouds out.
    BsObject *tmpObjs = (BsObject *)calloc((size_t)rawClouds, sizeof(BsObject));
    BsSphereCloud *tmpClouds = (BsSphereCloud *)calloc((size_t)rawClouds, sizeof(BsSphereCloud));
    BsSphereXform *tmpXforms = (BsSphereXform *)calloc((size_t)rawClouds, sizeof(BsSphereXform));
    if (!tmpObjs || !tmpClouds || !tmpXforms) {
        free(tmpObjs);
        free(tmpClouds);
        free(tmpXforms);
        return sp_err(err, cap, "SphereCloud3D metadata allocation failed");
    }

    uint32_t outClouds = 0;
    uint32_t totalPacked = 0;
    uint32_t unionMask = 0;
    uint32_t firstMask = 0;
    bool mixedMask = false;
    bool anyTransform = false;
    bool anyMap = false;
    bool ok = true;

    for (uint64_t c = 0; c < rawClouds; ++c) {
        const uint32_t first = spans[c * 2u];
        const uint32_t cnt = spans[c * 2u + 1u];
        if ((uint64_t)first > rawSpheres || (uint64_t)cnt > rawSpheres - (uint64_t)first) {
            ok = sp_err(err, cap, "SphereCloud3D span outside sphere buffer");
            break;
        }
        const float *rec = materials + c * (uint64_t)BsInstanceFloats;
        for (NSUInteger k = 0; k < BsInstanceFloats; ++k) {
            if (!isfinite(rec[k])) {
                ok = sp_err(err, cap, "non-finite SphereCloud3D material parameter");
                break;
            }
        }
        if (!ok) break;
        BsObject o = {0};
        memcpy(&o, rec, (size_t)BsInstanceFloats * sizeof(float));
        if (o.finish.w != (float)BS_DRAW_INSTANCE) {
            ok = sp_err(err, cap, "SphereCloud3D material must be an ordinary instance");
            break;
        }
        if (o.closeX.w != 0.0f) {
            ok = sp_err(err, cap, "SphereCloud3D does not support burning/fire surface modes");
            break;
        }
        if (o.cone.w == 6.0f) {
            ok = sp_err(err, cap, "SphereCloud3D does not support fiber materials");
            break;
        }
        if (bs_alpha_binding(&o) != 0.0f) {
            ok = sp_err(err, cap, "SphereCloud3D does not support alpha_map");
            break;
        }
        if (o.maps.x != 0.0f || o.maps.y != 0.0f || o.maps.z != 0.0f || o.y.w != 0.0f ||
            o.pbr.x != 0.0f || o.pbr.y != 0.0f || o.pbr.z != 0.0f || o.scatter.w != 0.0f ||
            o.aux_maps.x != 0.0f || o.aux_maps.y != 0.0f || o.aux_maps.z != 0.0f) {
            anyMap = true;
        }
        if (!bs_maps_material(&o, err, cap)) { ok = false; break; }
        char why[256];
        if (!bs_material_validate(&o, why, sizeof(why))) {
            if (err && cap) snprintf(err, cap, "invalid SphereCloud3D material (cloud %llu: %s)", (unsigned long long)c, why);
            ok = false; break;
        }
        BsSphereXform xf = {0};
        bool ident = true;
        if (!sp_check_xform(&o, &xf, &ident, err, cap)) { ok = false; break; }
        if (cnt == 0u) continue;
        // Validate every referenced sphere in this cloud (finite coords and positive finite radius).
        const float *src = spheres + (uint64_t)first * 4u;
        for (uint32_t i = 0; i < cnt; ++i) {
            const uint32_t bx = f32_bits(src[i * 4u + 0u]);
            const uint32_t by = f32_bits(src[i * 4u + 1u]);
            const uint32_t bz = f32_bits(src[i * 4u + 2u]);
            const float r = src[i * 4u + 3u];
            const uint32_t br = f32_bits(r);
            if (!f32_finite_bits(bx) || !f32_finite_bits(by) || !f32_finite_bits(bz) ||
                !f32_finite_bits(br) || !(r > 0.0f)) {
                ok = sp_err(err, cap, "SphereCloud3D sphere has non-finite coordinate or radius <= 0");
                break;
            }
        }
        if (ok && hasExt) {
            const uint32_t *es = ext + (uint64_t)first * 8u;
            for (uint32_t i = 0; i < cnt; ++i) {
                const uint32_t *e = es + (uint64_t)i * 8u;
                bool fin = true;
                for (uint32_t k = 0; k < 7u; ++k) fin &= f32_finite_bits(e[k]);
                const float stretch = u32_as_f32(e[3]);
                const float ax = u32_as_f32(e[4]), ay = u32_as_f32(e[5]), az = u32_as_f32(e[6]);
                const double al2 = (double)ax * ax + (double)ay * ay + (double)az * az;
                if (!fin || !(stretch >= 1e-4f && stretch <= 1e4f) || !(al2 > 1e-12) || !isfinite(al2)) {
                    ok = sp_err(err, cap, "SphereCloud3D ext has non-finite field, invalid stretch, or zero axis");
                    break;
                }
                if (fabs(al2 - 1.0) > 1e-4) anyTransform = true;
            }
        }
        if (ok && hasRot) {
            const uint32_t *rs = rotSrc + (uint64_t)first * 4u;
            for (uint32_t i = 0; i < cnt; ++i) {
                const uint32_t *q = rs + (uint64_t)i * 4u;
                if (!f32_finite_bits(q[0]) || !f32_finite_bits(q[1]) ||
                    !f32_finite_bits(q[2]) || !f32_finite_bits(q[3])) {
                    ok = sp_err(err, cap, "SphereCloud3D rotation has non-finite component");
                    break;
                }
                const double qx = u32_as_f32(q[0]), qy = u32_as_f32(q[1]);
                const double qz = u32_as_f32(q[2]), qw = u32_as_f32(q[3]);
                const double ql2 = qx * qx + qy * qy + qz * qz + qw * qw;
                if (!(ql2 > 1e-12) || !isfinite(ql2) || fabs(ql2 - 1.0) > 1e-4) anyTransform = true;
            }
        }
        if (!ok) break;
        if ((uint64_t)totalPacked + (uint64_t)cnt > (uint64_t)UINT32_MAX / 16u) {
            ok = sp_err(err, cap, "SphereCloud3D packed sphere count overflow");
            break;
        }
        // Preserve PBR maps sampled by sphere_surface; clear height/POM and water mask.
        o.span = (simd_uint4){0, 0, 0, 0};
        o.aux_maps.z = 0.0f;
        o.aux_maps.w = 0.0f;
        o.y.w = 0.0f;
        simd_float3x3 basis = { .columns = {o.x.xyz, o.y.xyz, o.z.xyz} };
        simd_float3x3 invT = simd_transpose(simd_inverse(basis));
        o.nx = simd_make_float4(invT.columns[0], 0.0f);
        o.ny = simd_make_float4(invT.columns[1], 0.0f);
        o.nz = simd_make_float4(invT.columns[2], 0.0f);
        o.label = (simd_uint4){0u, bs_material_id(rec), 0u, 0u};

        const uint32_t mask = ((uint32_t)o.origin.w & 1u) ? 0xffu : 0xfeu;
        if (outClouds == 0u) firstMask = mask;
        else if (mask != firstMask) mixedMask = true;
        unionMask |= mask;
        anyTransform |= !ident;

        xf.cx.w = u32_as_f32(totalPacked);
        xf.cy.w = u32_as_f32(cnt);
        tmpObjs[outClouds] = o;
        tmpClouds[outClouds] = (BsSphereCloud){ .first = totalPacked, .count = cnt, .objectIndex = 0u, .mask = mask };
        tmpXforms[outClouds] = xf;
        totalPacked += cnt;
        ++outClouds;
    }

    if (!ok || outClouds == 0u) {
        bs_maps_discard();
        free(tmpObjs);
        free(tmpClouds);
        free(tmpXforms);
        return ok;
    }
    if (!bs_maps_flush(err, cap)) {
        free(tmpObjs);
        free(tmpClouds);
        free(tmpXforms);
        return false;
    }

    // Check if the caller's spans are already a tight contiguous 0..totalPacked slice.
    bool tight = (outClouds == rawClouds && totalPacked == rawSpheres);
    if (tight) {
        uint32_t cursor = 0;
        for (uint32_t c = 0; c < outClouds; ++c) {
            if (spans[c * 2u] != cursor) { tight = false; break; }
            cursor += spans[c * 2u + 1u];
        }
    }

    const NSUInteger baseBytes = (NSUInteger)totalPacked * 16u;
    const NSUInteger extBytes = hasExt ? (NSUInteger)totalPacked * 32u : 0u;
    const NSUInteger rotBytes = hasRot ? (NSUInteger)totalPacked * 16u : 0u;
    const bool hasSide = hasExt || hasRot;
    id<MTLBuffer> rawBuf = bs_trace_shared((tight && !hasSide) ? spheres : NULL, baseBytes + extBytes + rotBytes);
    if (!rawBuf) {
        free(tmpObjs);
        free(tmpClouds);
        free(tmpXforms);
        return sp_err(err, cap, "SphereCloud3D buffer allocation failed");
    }
    if (tight && hasSide) {
        uint8_t *dst = (uint8_t *)rawBuf.contents;
        memcpy(dst, spheres, baseBytes);
        memcpy(dst + baseBytes, ext, extBytes + rotBytes);
    } else if (!tight) {
        uint8_t *dst = (uint8_t *)rawBuf.contents;
        uint8_t *dstExt = dst + baseBytes;
        uint8_t *dstRot = dstExt + extBytes;
        uint32_t outCursor = 0;
        for (uint64_t c = 0; c < rawClouds; ++c) {
            const uint32_t first = spans[c * 2u];
            const uint32_t cnt = spans[c * 2u + 1u];
            if (cnt == 0u) continue;
            memcpy(dst + (size_t)outCursor * 16u, spheres + (uint64_t)first * 4u, (size_t)cnt * 16u);
            if (hasExt)
                memcpy(dstExt + (size_t)outCursor * 32u, ext + (uint64_t)first * 8u, (size_t)cnt * 32u);
            if (hasRot)
                memcpy(dstRot + (size_t)outCursor * 16u, rotSrc + (uint64_t)first * 4u, (size_t)cnt * 16u);
            outCursor += cnt;
        }
    }

    NSData *objsData = [NSData dataWithBytes:tmpObjs length:(NSUInteger)outClouds * sizeof(BsObject)];
    NSData *cloudsData = [NSData dataWithBytes:tmpClouds length:(NSUInteger)outClouds * sizeof(BsSphereCloud)];
    NSData *xformsData = [NSData dataWithBytes:tmpXforms length:(NSUInteger)outClouds * sizeof(BsSphereXform)];
    free(tmpObjs);
    free(tmpClouds);
    free(tmpXforms);
    if (!objsData || !cloudsData || !xformsData)
        return sp_err(err, cap, "SphereCloud3D metadata copy failed");

    frame->spheres.rawBuf = rawBuf;
    frame->spheres.objectsData = objsData;
    frame->spheres.cloudsData = cloudsData;
    frame->spheres.xformsData = xformsData;
    frame->spheres.totalCount = totalPacked;
    frame->spheres.cloudCount = outClouds;
    frame->spheres.unionMask = unionMask;
    frame->spheres.mixedMask = mixedMask;
    frame->spheres.anyTransform = anyTransform;
    frame->spheres.hasExt = hasExt;
    frame->spheres.hasRot = hasRot;

    if (!anyMap && dev) {
        NSData *spansCopy = [NSData dataWithBytes:spans length:spansBytes];
        NSData *matsCopy = [NSData dataWithBytes:materials length:matsBytes];
        if (spansCopy && matsCopy) {
            g_spheres.parse = (BsSphereParseCache){
                .dev = dev, .ns = ns, .ne = ne, .nsp = nsp, .nm = nm,
                .spans = spansCopy, .mats = matsCopy, .rawBuf = rawBuf,
                .objs = objsData, .clouds = cloudsData, .xforms = xformsData,
                .total = totalPacked, .cloudCount = outClouds, .unionMask = unionMask,
                .tight = tight, .mixedMask = mixedMask, .anyTransform = anyTransform,
                .hasExt = hasExt, .hasRot = hasRot,
            };
        } else {
            sp_clear_parse_cache();
        }
    } else {
        sp_clear_parse_cache();
    }
    return true;
}

bool bs_trace_spheres_prepare(id<MTLCommandBuffer> cb, BsTrace *frame, char *err, size_t cap) {
    if (!frame || frame->spheres.totalCount == 0u) return true;
    id<MTLDevice> dev = cb.device;
    if (!dev.supportsRaytracing)
        return sp_err(err, cap, "SphereCloud3D requires a Metal device with ray tracing");
    if (g_spheres.blas.dev != dev) {
        g_spheres.blas = (BsSphereBlasCache){ .dev = dev };
        sp_clear_prep_tables();
        if (g_spheres.parse.dev != dev) sp_clear_parse_cache();
    }

    const uint32_t total = frame->spheres.totalCount;
    const uint32_t cloudCount = frame->spheres.cloudCount;
    const bool hasExt = frame->spheres.hasExt, hasRot = frame->spheres.hasRot;
    const NSUInteger rawBytes = (NSUInteger)total * (16u + (hasExt ? 32u : 0u) + (hasRot ? 16u : 0u));

    // 1. Build or reuse combined objects buffer: [0..frame->count-1] triangles/lights,
    //    [frame->count..frame->count+cloudCount-1] sphere cloud materials.
    const NSUInteger baseObjs = frame->count;
    const NSUInteger baseBytes = baseObjs * sizeof(BsObject);
    const NSUInteger combBytes = (baseObjs + cloudCount) * sizeof(BsObject);
    const bool combMetaSame = g_spheres.prep.comb && g_spheres.prep.combBase == baseObjs &&
        g_spheres.prep.combClouds == cloudCount && g_spheres.prep.combMatExt == frame->matExt.buf &&
        g_spheres.prep.combObjData &&
        (g_spheres.prep.combObjData == frame->spheres.objectsData ||
         [g_spheres.prep.combObjData isEqualToData:frame->spheres.objectsData]);
    const bool combHit = combMetaSame &&
        (baseObjs == 0u ||
         (frame->objects && frame->objects.length >= baseBytes &&
          memcmp(g_spheres.prep.comb.contents, frame->objects.contents, baseBytes) == 0));
    if (combHit) {
        frame->spheres.combinedObjects = g_spheres.prep.comb;
    } else {
        id<MTLBuffer> comb = bs_trace_shared(NULL, combBytes);
        if (!comb) return sp_err(err, cap, "SphereCloud3D object table allocation failed");
        if (baseObjs > 0u) memcpy(comb.contents, frame->objects.contents, baseBytes);
        BsObject *dstObjs = (BsObject *)comb.contents + baseObjs;
        memcpy(dstObjs, frame->spheres.objectsData.bytes, (size_t)cloudCount * sizeof(BsObject));
        const uint32_t *meTbl = (frame->matExt.buf && frame->matExt.extCount > 0u)
            ? (const uint32_t *)frame->matExt.buf.contents : NULL;
        const uint32_t meDraws = meTbl ? meTbl[0] : 0u, meCount = meTbl ? meTbl[1] : 0u;
        const BsMatExt *meRecs = meTbl ? (const BsMatExt *)(meTbl + meTbl[2]) : NULL;
        for (uint32_t c = 0; c < cloudCount; ++c) {
            const uint32_t ord = (uint32_t)(baseObjs + c);
            dstObjs[c].label.x = ord;
            if (meTbl && ord < meDraws) {
                const uint32_t extId = meTbl[BS_MAT_EXT_HEADER_WORDS + ord];
                if (extId > 0u && extId <= meCount)
                    dstObjs[c].label.y = bs_material_id_ext((const float *)&dstObjs[c], extId, &meRecs[extId - 1u]);
            }
        }
        g_spheres.prep.comb = comb;
        g_spheres.prep.combBase = baseObjs;
        g_spheres.prep.combClouds = cloudCount;
        g_spheres.prep.combObjData = frame->spheres.objectsData;
        g_spheres.prep.combMatExt = frame->matExt.buf;
        frame->spheres.combinedObjects = comb;
    }

    // 2. Upload or reuse cloud descriptors (with objectIndex = baseObjs + c) and header.
    const bool cloudsHit = g_spheres.prep.cloudsBuf && g_spheres.prep.cloudsBase == baseObjs &&
        g_spheres.prep.cloudsCount == cloudCount && g_spheres.prep.cloudsData &&
        (g_spheres.prep.cloudsData == frame->spheres.cloudsData ||
         [g_spheres.prep.cloudsData isEqualToData:frame->spheres.cloudsData]);
    if (cloudsHit) {
        frame->spheres.cloudsBuf = g_spheres.prep.cloudsBuf;
    } else {
        id<MTLBuffer> cloudsBuf = bs_trace_shared(NULL, (NSUInteger)cloudCount * sizeof(BsSphereCloud));
        if (!cloudsBuf) return sp_err(err, cap, "SphereCloud3D descriptor allocation failed");
        BsSphereCloud *cd = (BsSphereCloud *)cloudsBuf.contents;
        memcpy(cd, frame->spheres.cloudsData.bytes, (size_t)cloudCount * sizeof(BsSphereCloud));
        for (uint32_t c = 0; c < cloudCount; ++c)
            cd[c].objectIndex = (uint32_t)(baseObjs + c);
        g_spheres.prep.cloudsBuf = cloudsBuf;
        g_spheres.prep.cloudsBase = baseObjs;
        g_spheres.prep.cloudsCount = cloudCount;
        g_spheres.prep.cloudsData = frame->spheres.cloudsData;
        frame->spheres.cloudsBuf = cloudsBuf;
    }

    BsSphereHeader hdr = {
        .totalSpheres = total,
        .cloudCount = cloudCount,
        .unionMask = frame->spheres.unionMask,
        .objectBase = (uint32_t)baseObjs,
        .flags = (frame->spheres.mixedMask ? 1u : 0u) | (hasExt ? 2u : 0u) | (hasRot ? 4u : 0u),
    };
    if (g_spheres.prep.hdrBuf && memcmp(&g_spheres.prep.hdr, &hdr, sizeof(hdr)) == 0) {
        frame->spheres.headerBuf = g_spheres.prep.hdrBuf;
    } else {
        id<MTLBuffer> hdrBuf = bs_trace_shared(&hdr, sizeof(hdr));
        if (!hdrBuf) return sp_err(err, cap, "SphereCloud3D header allocation failed");
        g_spheres.prep.hdrBuf = hdrBuf;
        g_spheres.prep.hdr = hdr;
        frame->spheres.headerBuf = hdrBuf;
    }
    frame->spheres.header = hdr;

    // 3. Reuse cached bounding-box BLAS when sphere bytes and transforms are identical.
    const bool cacheHit = g_spheres.blas.blas && g_spheres.blas.count == total &&
                          g_spheres.blas.hasExt == hasExt && g_spheres.blas.hasRot == hasRot &&
                          g_spheres.blas.raw && g_spheres.blas.raw.length >= rawBytes &&
                          g_spheres.blas.xforms &&
                          (g_spheres.blas.xforms == frame->spheres.xformsData ||
                           [g_spheres.blas.xforms isEqualToData:frame->spheres.xformsData]) &&
                          (g_spheres.blas.raw == frame->spheres.rawBuf ||
                           memcmp(g_spheres.blas.raw.contents, frame->spheres.rawBuf.contents, rawBytes) == 0);
    if (cacheHit) {
        frame->spheres.worldBuf = g_spheres.blas.world;
        frame->spheres.blas = g_spheres.blas.blas;
        return true;
    }

    if (!g_spheres.blas.genAabbPSO) {
        NSString *genMsl = nil;
        split_spheres_msl(NULL, NULL, &genMsl);
        g_spheres.blas.genAabbPSO = bs_metal_compile_pipeline(genMsl, @"bs_sphere_gen_aabb", err, cap);
        if (!g_spheres.blas.genAabbPSO) return false;
    }

    const NSUInteger aabbBytes = (NSUInteger)total * 24u;
    if (!g_spheres.blas.aabb || g_spheres.blas.aabb.length < aabbBytes) {
        g_spheres.blas.aabb = [dev newBufferWithLength:aabbBytes options:MTLResourceStorageModePrivate];
        if (!g_spheres.blas.aabb) return sp_err(err, cap, "SphereCloud3D AABB buffer allocation failed");
    }

    const bool writeWorld = frame->spheres.anyTransform;
    id<MTLBuffer> worldBuf = frame->spheres.rawBuf;
    if (writeWorld) {
        if (!g_spheres.blas.world || g_spheres.blas.world == g_spheres.blas.raw || g_spheres.blas.world.length < rawBytes) {
            g_spheres.blas.world = [dev newBufferWithLength:rawBytes options:MTLResourceStorageModePrivate];
            if (!g_spheres.blas.world) return sp_err(err, cap, "SphereCloud3D world buffer allocation failed");
        }
        worldBuf = g_spheres.blas.world;
    }

    id<MTLBuffer> xfBuf = bs_trace_shared(frame->spheres.xformsData.bytes, frame->spheres.xformsData.length);
    if (!xfBuf) return sp_err(err, cap, "SphereCloud3D transform buffer allocation failed");

    id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb, "Scene3D sphere AABBs", err, cap);
    if (!ce) return false;
    const simd_uint4 meta = simd_make_uint4(total, cloudCount, writeWorld ? 1u : 0u, (hasExt ? 1u : 0u) | (hasRot ? 2u : 0u));
    [ce setComputePipelineState:g_spheres.blas.genAabbPSO];
    [ce setBuffer:frame->spheres.rawBuf offset:0 atIndex:0];
    [ce setBuffer:worldBuf offset:0 atIndex:1];
    [ce setBuffer:g_spheres.blas.aabb offset:0 atIndex:2];
    [ce setBuffer:xfBuf offset:0 atIndex:3];
    [ce setBytes:&meta length:sizeof(meta) atIndex:4];
    const NSUInteger tg = MIN((NSUInteger)256u, g_spheres.blas.genAabbPSO.maxTotalThreadsPerThreadgroup);
    [ce dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [ce endEncoding];

    MTLAccelerationStructureBoundingBoxGeometryDescriptor *gd =
        [MTLAccelerationStructureBoundingBoxGeometryDescriptor descriptor];
    gd.boundingBoxBuffer = g_spheres.blas.aabb;
    gd.boundingBoxBufferOffset = 0;
    gd.boundingBoxStride = 24u;
    gd.boundingBoxCount = total;
    gd.opaque = YES;

    MTLPrimitiveAccelerationStructureDescriptor *pd = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
    pd.geometryDescriptors = @[gd];
    pd.usage = MTLAccelerationStructureUsagePreferFastBuild;

    BsAccel blas = bs_trace_build(cb, pd, err, cap);
    if (!blas) return (err && cap && err[0]) ? false : sp_err(err, cap, "SphereCloud3D BLAS build failed");

    g_spheres.blas.raw = frame->spheres.rawBuf;
    g_spheres.blas.world = worldBuf;
    g_spheres.blas.blas = blas;
    g_spheres.blas.xforms = [frame->spheres.xformsData copy];
    g_spheres.blas.count = total;
    g_spheres.blas.hasExt = hasExt;
    g_spheres.blas.hasRot = hasRot;

    frame->spheres.worldBuf = worldBuf;
    frame->spheres.blas = blas;
    return true;
}

void bs_trace_spheres_bind(id<MTLComputeCommandEncoder> ce, const BsTrace *frame, BsTraceProgram *program) {
    if (!frame || frame->spheres.totalCount == 0u || !program || !program.sphereIft) return;
    id<MTLIntersectionFunctionTable> ift = program.sphereIft;
    if (program.sphereIftWorld != frame->spheres.worldBuf) {
        [ift setBuffer:frame->spheres.worldBuf offset:0 atIndex:0];
        program.sphereIftWorld = frame->spheres.worldBuf;
    }
    if (program.sphereIftClouds != frame->spheres.cloudsBuf) {
        [ift setBuffer:frame->spheres.cloudsBuf offset:0 atIndex:1];
        program.sphereIftClouds = frame->spheres.cloudsBuf;
    }
    if (program.sphereIftHeader != frame->spheres.headerBuf) {
        [ift setBuffer:frame->spheres.headerBuf offset:0 atIndex:2];
        program.sphereIftHeader = frame->spheres.headerBuf;
    }
    [ce setAccelerationStructure:frame->spheres.blas atBufferIndex:20];
    if (frame->spheres.blas) [ce useResource:frame->spheres.blas usage:MTLResourceUsageRead];
    [ce setIntersectionFunctionTable:ift atBufferIndex:21];
    [ce setBuffer:frame->spheres.worldBuf offset:0 atIndex:22];
    [ce setBuffer:frame->spheres.cloudsBuf offset:0 atIndex:23];
    [ce setBytes:&frame->spheres.header length:sizeof(frame->spheres.header) atIndex:24];
    [ce useResource:frame->spheres.headerBuf usage:MTLResourceUsageRead];
}

#pragma GCC visibility pop
