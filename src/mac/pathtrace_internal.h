// All access, including the standalone linear test entry point, is under the canvas lock.
#pragma once
#import "metal_shared.h"
#import <simd/simd.h>
#include <math.h>
#include "../gpu/pathtrace_camera_abi.h"
#include "../gpu/pathtrace_draw_abi.h"
#include "../gpu/pathtrace_mat_ext_abi.h"

enum {
    BsCameraFloats = BS_CAM_WORDS,
    BsCloseOffset = BS_DRAW_CLOSE_OFFSET,
    BsInstanceFloats = BS_DRAW_WORDS,
    BsMaxHistory = BS_CAM_MAX_HISTORY
};
typedef id<MTLAccelerationStructure> BsAccel;
// Unpacked BS_PLUME_EXT (-4) payload shared by BsFireBox, BsAetherUni, and
// BsPlumeGpuDesc. Mirrors MSL PlumeExt (176 bytes, 16-byte aligned).
typedef struct {
    simd_float4 meta;   // has_ext (0/1), version (0 or BS_PLUME_EXT_VERSION), host rest_period ticks (0 = 144), 0
    simd_float4 shape0; // source_noise, puff_freq_hz, premix, buoyancy
    simd_float4 shape1; // smoke_weight, dissipation, evaporation, disturbance
    simd_float4 shape2; // shredding, vorticity, baroclinic, flame_lifespan_s
    simd_float4 shape3; // cooling_rate, rad_cooling, soot_yield, curl_scale
    simd_float4 shape4; // rest_period_s, cold_buoyancy, 0, 0
    simd_float4 look0;  // detail (0..4), detail_amp, detail_scale, strain_max
    simd_float4 look1;  // density_toe, density_ceil, density_gamma, shadow_density
    simd_float4 look2;  // anisotropy_back, back_weight, multi_scatter, emit_toe
    simd_float4 look3;  // emit_ceil, emit_gamma, soot_mask_fire, fire_scatter_scale
    simd_float4 look4;  // fire_scatter_tightness, light_scale, core_weight, soot_alpha
} BsPlumeExt;
static_assert(sizeof(BsPlumeExt) == 176 && alignof(BsPlumeExt) == 16,
              "BsPlumeExt must match MSL PlumeExt");
typedef struct {
    simd_float4 mode;    // render_mode, solver_flags, max_bounces, majorant_max
    simd_float4 albedo;  // spectral omega0 rgb, hg anisotropy g
    simd_float4 optics;  // droplet_um, curl_detail, extinction_scale, time_s
    simd_float4 sunDir;  // to-sun unit xyz, sun_enabled (1/0)
    simd_float4 sunRad;  // directional sun irradiance rgb, pad
    simd_float4 skyRad;  // upper sky ambient rgb, pad
    simd_float4 gndRad;  // lower ground bounce rgb, w = active exclusion box count (0..16)
    simd_float4 pt0Pos;  // primary point/fire light pos xyz, softening2 (0 = off)
    simd_float4 pt0Flux; // primary point/fire light flux rgb, pad
    simd_float4 pt1Pos;  // secondary point/fire light pos xyz, softening2 (0 = off)
    simd_float4 pt1Flux; // secondary point/fire light flux rgb, pad
    simd_float4 micro;   // shutter ticks (open/close), rest radius (0 disables), Worley offset
    simd_float4 excl[BS_EXCLUDE_BOX_MAX * 4]; // 16 OBBs: 3 inv-rot rows (xyz, -dot(r,c)), (half_xyz, feather)
    BsPlumeExt ext;      // unpacked BS_PLUME_EXT (defaults with meta.x == 0 when absent)
} BsAetherUni;
static_assert(sizeof(BsAetherUni) == 1392 && sizeof(BsAetherUni) < 4096,
              "BsAetherUni must match both Metal libraries");

// Per-plume GPU descriptor bound via MapBank when a frame contains 2..BS_PLUME_MAX plumes.
// Scene-wide exclusion boxes stay once in BsAetherUni.excl (buffer 18).
enum {
    BsPlumeTexHot = 0,
    BsPlumeTexSoot = 1,
    BsPlumeTexSootDir = 2,
    BsPlumeTexMaj = 3,
    BsPlumeTexR5Ord = 4,
    // ae36 (rmode 2) and R5 (rmode 5) are mutually exclusive, so Ao aliases R5Ord.
    BsPlumeTexAe36Ao = 4,
    BsPlumeTexAe36Bo = 5,
    BsPlumeTexAe36Ac = 6,
    BsPlumeTexAe36Bc = 7,
    BsPlumeTexPerSlot = 8,
    BsPlumeFlagSootDir = 1u << 0,
    BsPlumeFlagMaj = 1u << 1,
    BsPlumeFlagR5Ord = 1u << 2,
    BsPlumeFlagR5Lut = 1u << 3,
    BsPlumeFlagEmbers = 1u << 4,
    BsPlumeFlagAe36 = 1u << 5,
};
typedef struct {
    simd_float4 center;   // world box center xyz, 1
    simd_float4 extent;   // world box half-size xyz, feather (0..1)
    simd_float4 mode;     // render_mode, solver_flags, max_bounces, majorant_max
    simd_float4 albedo;   // spectral omega0 rgb, hg anisotropy g
    simd_float4 optics;   // droplet_um, curl_detail, extinction_scale, time_s
    simd_float4 sunDir;   // to-sun unit xyz, sun_enabled
    simd_float4 sunRad;   // directional sun irradiance rgb, staticVol (1/0)
    simd_float4 skyRad;   // upper sky ambient rgb, r5 g1
    simd_float4 gndRad;   // lower ground bounce rgb, exclCount
    simd_float4 pt0Pos;   // primary point light xyz, softening2
    simd_float4 pt0Flux;  // primary point light flux rgb, pad
    simd_float4 pt1Pos;   // secondary point light xyz, softening2
    simd_float4 pt1Flux;  // secondary point light flux rgb, pad
    simd_uint4 meta;      // x = texFlags, y = emberOffset (CoalLight), z = emberCount, w = pad
    simd_float4 activeCenter; // conservative nonempty AABB center xyz, 1 if nonempty else 0
    simd_float4 activeExtent; // conservative nonempty AABB half-size xyz, 0
    simd_float4 micro;        // shutter ticks (open/close), rest radius (0 disables), Worley offset
    BsPlumeExt ext;           // unpacked BS_PLUME_EXT (defaults with meta.x == 0 when absent)
} BsPlumeGpuDesc;
static_assert(sizeof(BsPlumeGpuDesc) == 448 && alignof(BsPlumeGpuDesc) == 16,
              "BsPlumeGpuDesc must match MSL PlumeGpuDesc");
typedef struct {
    simd_uint4 header;    // x = count (0..16), y = emitCount, z = pad, w = pad
    BsPlumeGpuDesc slot[BS_PLUME_MAX];
} BsPlumeTable;
static_assert(sizeof(BsPlumeTable) == 16 + BS_PLUME_MAX * 448,
              "BsPlumeTable must match MSL PlumeTable");

// One bit per field in a ray's intersection mask. Matches CryoSet in Metal.
enum { BsCryoMax = 32 };
typedef struct { simd_float4 lo, hi, origin, axis, bend, flow, medium; } BsCryoField;
typedef struct {
    simd_float4 lo, hi;
    BsCryoField field[BsCryoMax];
} BsCryoSet;
static_assert(sizeof(BsCryoField) == 112 && sizeof(BsCryoSet) == 3616 && sizeof(BsCryoSet) < 4096);

typedef struct {
    uint32_t first, count, objectIndex, mask;
} BsSphereCloud;
static_assert(sizeof(BsSphereCloud) == 16, "BsSphereCloud must match MSL SphereCloud");

typedef struct {
    uint32_t totalSpheres, cloudCount, unionMask, objectBase;
    uint32_t flags, pad0, pad1, pad2;
} BsSphereHeader;
static_assert(sizeof(BsSphereHeader) == 32, "BsSphereHeader must match MSL SphereHeader");

typedef struct {
    id<MTLBuffer> rawBuf, worldBuf, cloudsBuf, headerBuf, combinedObjects;
    BsAccel blas;
    NSData *objectsData, *cloudsData, *xformsData;
    BsSphereHeader header;
    uint32_t totalCount, cloudCount, unionMask;
    bool mixedMask, anyTransform, hasExt, hasRot;
} BsSpheres;

typedef struct {
    simd_float4 fog0;    // density, height_falloff, base_y, start_m
    simd_float4 fog1;    // color.rgb, max_opacity
    simd_float4 fog2;    // sun_inscatter, anisotropy, filter_glossy, caustic_cell
    simd_float4 pupil;   // barrel clip, inverse squeeze, focal plane slopes (right, up)
    simd_float4 fog3;    // sky_distance_m, sky_blend, variation, frequency
    simd_float4 fog4;    // time_s, loop_hz, 0, 0
    simd_float4 air0;    // lobe_g, lobe_weight, height_falloff, base_y
    simd_float4 air1;    // loop_hz, firefly_limit (0 = off), tri_behind_bound (0 = always), 0
} BsTraceExtra;
static_assert(sizeof(BsTraceExtra) == 128, "TraceExtra ABI");

typedef struct {
    id<MTLBuffer> objects, descriptors, transforms, distribution, lightTree;
    id<MTLTexture> environment, plume, soot, sootDir, majorant, r5Ord, r5Lut;
    simd_float3 domeMean, domeUpper; // full sphere and upper hemisphere radiance
    id<MTLTexture> steam[6];  // rest A/B at open and close, Worley LUT, local light direction
    id<MTLTexture> primary; // optional first surface distance + volume transmittance
    BsAetherUni aether;
    uint32_t plumeCount;
    BsAccel plumeWalls;
    id<MTLBuffer> plumeWallFaces;
    BsAccel staticTree, movingTree; // transient split TLAS for rigid-motion surface trace_paths
    BsCryoSet cryo;
    id<MTLBuffer> embers, burnVertices, groomIndices;
    NSArray<BsAccel> *burnMeshes;
    NSUInteger count;
    NSData *window, *mergePatches, *mergeRest;
    uint32_t mergeCount, mergeCenter;
    bool detail2x; // offline trace grid only; never part of the camera ABI
    // Only standalone linear measurements can select a control pipeline.
    unsigned control;
    // One exposure only. These fields never enter the camera packet.
    uint32_t viewerStart;
    bool viewerBatch, viewerDraft, viewerIds;
    bool deforming, hasGroom;
    uint64_t groomStaticToken;
    NSUInteger movingGroomIndexBytes;
    bool hasTies, studioMIS, planarLightsOnly, hasWideTri;
    unsigned aovMask;
    uint32_t postHalo; // extra border px for downstream bloom/halation/CA/optics when cropping
    float coverageFilter;
    simd_float4 localLight;  // contact range, strength, first mist slot, mist count
    simd_float2 denoisePhi;
    BsTraceExtra extra;
    simd_float4 causticCaster; // xyz = dielectric caster sphere center, w = radius (0 if none)
    simd_float3 sceneMin, sceneMax; // shadow-casting scene AABB (for directional-sun photons)
    float camera[BsCameraFloats];
    struct {
        uint32_t mode;      // 0 = off (bit-identical pass-through)
        simd_float4 origin; // xyz, radius
        simd_float4 plane;  // unit normal xyz, planar (1/0)
        simd_float4 edge;   // HDR rgb, edge_width
        simd_float4 wire;   // HDR rgb, wire_width
        simd_float4 params; // band_width, depth_scale, strength, mode
    } reveal;
    BsSpheres spheres;
    struct {
        id<MTLBuffer> buf;
        uint32_t extCount, drawCount, presentUnion, weatherUnion, maxMediumId;
        bool hasPriority, woven, hasSheer;
    } matExt;
    struct {
        id<MTLBuffer> buf;
        NSData *raw; // authored BsMedium3D words (mapIndex, before GPU vol_slot rewrite)
        uint32_t count;
        bool lit, active, analyticBoxes, tlasNulls;
    } mediums;
} BsTrace;
enum { BsPassRevealWords = 20, BsRevealOff = 0, BsRevealMax = 7 };

typedef struct {
    simd_float4 x, y, z, origin, base, emit, medium, finish;
    simd_float4 optic, detail, maps, pbr, coat, film, closeX, closeY, closeZ, closeOrigin, cone, lamp, media, scatter;
    simd_float4 fuzz, surface, aux_maps, spec_tint;
    simd_float4 nx, ny, nz;  // inverse transpose; w = area, light selection PDF, CDF
    simd_uint4 span;
    simd_uint4 label;        // draw ordinal, material ID, then studio links or panel bounds
} BsObject;
static_assert(sizeof(BsObject) == BsInstanceFloats * sizeof(float) + 80 && sizeof(BsObject) == 496);

// The sign of pbr.w flips normal Y. Its magnitude packs the mask and holdout
// bit; a mask borrows optic.w (normally max(scatter.rgb)) for the threshold.
static inline float bs_alpha_binding(const BsObject *o) {
    float tag = fabsf(o->pbr.w) - 1;
    return tag >= BS_DRAW_HOLDOUT_BIT ? tag - BS_DRAW_HOLDOUT_BIT : tag;
}

static inline bool bs_culls_backfaces(const BsObject *o) {
    return o->finish.w == BS_DRAW_INSTANCE && ((uint32_t)o->origin.w & BS_DRAW_CULL_BACKFACES) != 0u;
}

static inline float bs_scatter_rate(const BsObject *o) {
    return bs_alpha_binding(o) ? simd_reduce_max(o->scatter.xyz) : o->optic.w;
}

// Draw records emitted with TLAS instance mask 0 (invisible to every ray mask).
static inline bool bs_trace_is_field(float kind, float lamp_w) {
    return kind == BS_DRAW_LENS || kind == BS_DRAW_FOG || kind == BS_DRAW_CRYO || kind == BS_DRAW_MIST || kind == BS_DRAW_CONTACT_SHADOWS ||
           kind == BS_DRAW_POINT_LIGHT || kind == BS_DRAW_DIRECTIONAL || kind == BS_DRAW_PLUME ||
           kind == BS_DRAW_BURST_JET || (kind == BS_DRAW_SPOT && lamp_w == 2.0f) ||
           ((kind == BS_DRAW_STUDIO_LIGHT || kind == BS_DRAW_SILK) && lamp_w == 0.0f);
}

// Decompose an orthogonal (shear-free) 3x3 basis into signed scale and unit quaternion (x,y,z,w).
static inline bool bs_srt_decompose(simd_float3x3 m, simd_float3 *outScale, simd_float4 *outQuat, float *outSign) {
    simd_float3 c0 = m.columns[0], c1 = m.columns[1], c2 = m.columns[2];
    float sx = simd_length(c0), sy = simd_length(c1), sz = simd_length(c2);
    if (!(sx > 1e-8f && sy > 1e-8f && sz > 1e-8f && isfinite(sx + sy + sz))) return false;
    c0 /= sx; c1 /= sy; c2 /= sz;
    if (fabsf(simd_dot(c0, c1)) > 1e-2f || fabsf(simd_dot(c1, c2)) > 1e-2f || fabsf(simd_dot(c0, c2)) > 1e-2f)
        return false;
    float det = simd_dot(c0, simd_cross(c1, c2));
    float sgn = det < 0.f ? -1.f : 1.f;
    if (sgn < 0.f) { c0 = -c0; sx = -sx; }
    float tr = c0.x + c1.y + c2.z;
    simd_float4 q;
    if (tr > 0.f) {
        float s = sqrtf(tr + 1.f) * 2.f;
        q = simd_make_float4((c1.z - c2.y) / s, (c2.x - c0.z) / s, (c0.y - c1.x) / s, 0.25f * s);
    } else if (c0.x > c1.y && c0.x > c2.z) {
        float s = sqrtf(fmaxf(0.f, 1.f + c0.x - c1.y - c2.z)) * 2.f;
        q = simd_make_float4(0.25f * s, (c1.x + c0.y) / s, (c2.x + c0.z) / s, (c1.z - c2.y) / s);
    } else if (c1.y > c2.z) {
        float s = sqrtf(fmaxf(0.f, 1.f + c1.y - c0.x - c2.z)) * 2.f;
        q = simd_make_float4((c1.x + c0.y) / s, 0.25f * s, (c2.y + c1.z) / s, (c2.x - c0.z) / s);
    } else {
        float s = sqrtf(fmaxf(0.f, 1.f + c2.z - c0.x - c1.y)) * 2.f;
        q = simd_make_float4((c2.x + c0.z) / s, (c2.y + c1.z) / s, 0.25f * s, (c0.y - c1.x) / s);
    }
    *outScale = simd_make_float3(sx, sy, sz);
    *outQuat = simd_normalize(q);
    *outSign = sgn;
    return true;
}
static inline bool bs_srt_valid(simd_float3x3 a, simd_float3x3 b) {
    simd_float3 s0, s1; simd_float4 q0, q1; float g0, g1;
    return bs_srt_decompose(a, &s0, &q0, &g0) && bs_srt_decompose(b, &s1, &q1, &g1) && g0 == g1;
}
static inline simd_float3x3 bs_srt_eval(simd_float4 q0, simd_float4 q1, simd_float3 s0, simd_float3 s1, float t) {
    float d = simd_dot(q0, q1);
    if (d < 0.f) { q1 = -q1; d = -d; }
    simd_float4 q;
    if (d > 0.9995f) {
        q = simd_normalize(q0 + (q1 - q0) * t);
    } else {
        float th = acosf(fminf(1.f, fmaxf(-1.f, d)));
        float invS = 1.f / sinf(th);
        q = q0 * (sinf((1.f - t) * th) * invS) + q1 * (sinf(t * th) * invS);
    }
    simd_float3 sc = s0 + (s1 - s0) * t;
    float xx = q.x*q.x, yy = q.y*q.y, zz = q.z*q.z;
    float xy = q.x*q.y, xz = q.x*q.z, yz = q.y*q.z;
    float wx = q.w*q.x, wy = q.w*q.y, wz = q.w*q.z;
    return (simd_float3x3){ .columns = {
        simd_make_float3(1.f - 2.f*(yy + zz), 2.f*(xy + wz),       2.f*(xz - wy)) * sc.x,
        simd_make_float3(2.f*(xy - wz),       1.f - 2.f*(xx + zz), 2.f*(yz + wx)) * sc.y,
        simd_make_float3(2.f*(xz + wy),       2.f*(yz - wx),       1.f - 2.f*(xx + yy)) * sc.z,
    }};
}
static inline simd_float3x3 bs_srt_basis(simd_float3x3 a, simd_float3x3 b, float t) {
    simd_float3 s0, s1; simd_float4 q0, q1; float g0, g1;
    if (!bs_srt_decompose(a, &s0, &q0, &g0) || !bs_srt_decompose(b, &s1, &q1, &g1)) return a;
    return bs_srt_eval(q0, q1, s0, s1, t);
}

// Same four columns as Metal's Pose, packed in authored-instance order.
typedef struct { simd_float4 columns[4]; } BsPose;
static inline BsPose bs_midpose(const BsObject *o) {
    if (o->closeOrigin.w == BS_MOTION_SRT) {
        simd_float3x3 a = { .columns = { o->x.xyz, o->y.xyz, o->z.xyz } };
        simd_float3x3 b = { .columns = { o->closeX.xyz, o->closeY.xyz, o->closeZ.xyz } };
        simd_float3x3 m = bs_srt_basis(a, b, 0.5f);
        return (BsPose){ .columns = {
            simd_make_float4(m.columns[0], (o->x.w + o->closeX.w) * 0.5f),
            simd_make_float4(m.columns[1], (o->y.w + o->closeY.w) * 0.5f),
            simd_make_float4(m.columns[2], (o->z.w + o->closeZ.w) * 0.5f),
            (o->origin + o->closeOrigin) * 0.5f,
        }};
    }
    return (BsPose){.columns={(o->x+o->closeX)*.5f,(o->y+o->closeY)*.5f,
                             (o->z+o->closeZ)*.5f,(o->origin+o->closeOrigin)*.5f}};
}

// The raw guides are written at the centre of the shutter, independently
// of AA, thin-lens and time samples. IDs are present even in spatial-only mode.
typedef struct {
    id<MTLTexture> idPair, localPoint, velocity, diffuse, specular;
    id<MTLTexture> endpoint, signature, glossyVelocity, hitDistance;
    id<MTLTexture> reference, replay;
    id<MTLTexture> specularAlbedo;
} BsFeatures;
// Only the index list crosses into Metal. Order is chronological even when
// the cache slots, requested frames and wrapped sample ticks are not.
enum { BsMergeSlots = 5 };
enum { BsMergeRigid = 0u, BsMergeDeformable = 1u, BsMergeReject = 2u };
typedef struct {
    uint32_t vOffset, vCount, iOffset, triCount;
    uint32_t mode, compat, pad0, pad1;
} BsMergeDeform;
static_assert(sizeof(BsMergeDeform) == 32, "BsMergeDeform must match MSL MergeDeform");
typedef struct {
    uint32_t count, center, objects, slot[BsMergeSlots];
} BsMergeWindow;
typedef struct {
    const float *data;
    uint64_t length;
    uint32_t mesh;
} BsVertexPatch;
typedef struct {
    BsMergeWindow window;
    uint32_t index;
    bool hasDeform;
    bool hit[BsMergeSlots];
    const float *packet[BsMergeSlots];
    BsVertexPatch patch[BsMergeSlots];
    uint8_t patchDigest[BsMergeSlots][32];
    NSData *deformModes;
} BsMergePlan;
bool bs_merge_plan(BsMergePlan *plan, const BsTrace *frame, BsFeatures *f,
                   uint32_t w, uint32_t h, char *err, size_t cap);
bool bs_merge_store(id<MTLCommandBuffer> cb, const BsMergePlan *plan, const BsTrace *frame,
                    BsFeatures *f, id<MTLTexture> diff, id<MTLTexture> spec, id<MTLTexture> front,
                    id<MTLTexture> albedo, id<MTLTexture> guide, char *err, size_t cap);
void bs_merge_accept(const BsMergePlan *plan);
bool bs_merge_resolve(id<MTLCommandBuffer> cb, const BsMergePlan *plan, id<MTLTexture> dst,
                      id<MTLTexture> albedo, id<MTLTexture> guide, char *err, size_t cap);
void bs_history_forget(void);
void bs_history_forget_causal(void);
bool bs_history_setup(BsFeatures *out, uint32_t w, uint32_t h, BsTrace *frame,
                      char *err, size_t cap);
bool bs_history_has(const float *p, NSUInteger n);
void bs_history_accept(const float *p, NSUInteger n);
bool bs_history_resolve(id<MTLCommandBuffer> cb, const BsTrace *frame, BsFeatures *features,
                        id<MTLTexture> diffuse, id<MTLTexture> specular, id<MTLTexture> guide,
                        bool warm, char *err, size_t cap);
NSString *bs_trace_svgf(void);

// Snapshot of the resident geometry bank shared between pathtrace_mac.m and pathtrace_exec_mac.m.
typedef struct {
    id<MTLBuffer> vertices, indices;
    NSArray<BsAccel> *meshes;
    NSData *meshMeta, *ranges;
    uint64_t gen;
    // Increments only on bank replace, growth, or drop; never on in-place non-groom edits.
    uint64_t groomGen;
} BsTraceBank;
BsTraceBank bs_trace_bank(void);
void bs_trace_tlas_invalidate(void);
bool bs_trace_exposure(BsTrace *frame, const float *p, NSUInteger np, char *err, size_t cap);
static inline id<MTLBuffer> bs_trace_shared(const void *src, NSUInteger n) {
    return src ? [bs_metal_device() newBufferWithBytes:src length:n options:MTLResourceStorageModeShared]
               : [bs_metal_device() newBufferWithLength:n options:MTLResourceStorageModeShared];
}
static inline bool bs_trace_err(char *err, size_t cap, const char *msg) {
    bs_err_set(err, cap, msg);
    return false;
}

// One held pose (legacy final-mesh Patch3D) or a BsPatchMultiTag record stream
// of 1-pose/2-pose DynamicMesh3D updates; consumed before bs_trace_prepare returns.
enum {
    BsDynMaxVerts = BS_DYN_MESH_MAX_VERTS,
    BsDynMaxTris = BS_DYN_MESH_MAX_TRIS,
    BsDynMaxIndices = BS_DYN_MESH_MAX_INDICES,
    BsDynMaxPerFrame = BS_DYN_MESH_MAX_PER_FRAME,
    BsPatchWindowTag = 0xFFFFFFFDu,
    BsPatchWindowMagic = 0x424D5731u,
    BsPatchMultiTag = 0xFFFFFFFEu,
    BsPatchMultiMagic = 0x424D4431u,
    BsPatchNoneTag = 0xFFFFFFFFu,
};
bool bs_trace_parse_patch_window(const float *data, uint64_t length, NSUInteger records,
                                 BsVertexPatch *out, char *err, size_t cap);
bool bs_trace_apply_merge_patch(const BsVertexPatch *pose, NSData *rest, char *err, size_t cap);
bool bs_trace_prepare(BsTrace *frame, const float *vertices, uint64_t nv,
                      const uint32_t *indices, uint64_t ni, const uint32_t *spans, uint64_t ns,
                      const uint32_t *maps, uint64_t nm, const float *params, uint64_t np,
                      const BsVertexPatch *pose, char *err, size_t cap);
enum { BsViewerOff, BsViewerReset, BsViewerAdd, BsViewerClose, BsViewerDraft };
// Only the serialized viewer control path sets a sample range.
__attribute__((visibility("hidden")))
void bs_trace_accum(BsTrace *frame, uint32_t mode, uint32_t sample_start);
// Consumes the independent plate command buffer and waits for all strips and filters.
bool bs_trace_render(id<MTLCommandBuffer> cb, BsTrace *frame, BsSharedTex *plate, id<MTLTexture> backdrop,
                     uint32_t w, uint32_t h, char *err, size_t cap);
bool bs_trace_render_exposure(id<MTLCommandBuffer> cb, BsTrace *frame, BsSharedTex *plate,
                              id<MTLTexture> backdrop, bool warm, BsMergePlan *merge,
                              uint32_t w, uint32_t h, char *err, size_t cap);
BsAccel bs_trace_guide_tree(id<MTLCommandBuffer> cb, const BsTrace *frame, NSArray<BsAccel> *meshes,
                            char *err, size_t cap);
bool bs_trace_render_merge(id<MTLCommandBuffer> cb, BsTrace *frame, BsSharedTex *plate,
                           BsFeatures *features, uint32_t w, uint32_t h, char *err, size_t cap);
bool bs_trace_render_history(id<MTLCommandBuffer> cb, BsTrace *frame, BsSharedTex *plate,
                             uint32_t w, uint32_t h, char *err, size_t cap);
bool bs_trace_dome(BsTrace *frame, const uint32_t *map, char *err, size_t cap);
// Independent bits: a deforming BLAS does not require transform keys.
enum { BsStatic = 0, BsRigid = 1, BsDeform = 2, BsTraversalCount = 4 };
static inline unsigned bs_traversal(const BsTrace *f) {
    return (f->transforms ? BsRigid : 0) | (f->deforming ? BsDeform : 0);
}
NSString *bs_trace_traversal_msl(unsigned motion);
bool bs_trace_studio(BsTrace *frame,const float *v,const uint32_t *ix,float power);
NSString *bs_trace_panel_msl(void);
NSString *bs_trace_msl(unsigned motion);
NSString *bs_trace_ray_msl(unsigned motion);
NSString *bs_trace_surface_msl(unsigned motion);
NSString *bs_trace_ids_msl(unsigned motion);
NSString *bs_trace_pick_msl(unsigned motion);
typedef struct { uint32_t x, y, w, h; } BsTraceRegion;
BsTraceRegion bs_trace_region(void);
enum { BsPickHeaderFloats = 48, BsPickLightFloats = 16, BsPickMaxLights = 64 };
bool bs_trace_pick(BsTrace *frame, uint32_t w, uint32_t h, uint32_t px, uint32_t py,
                   float *out, uint64_t outLen, char *err, size_t cap);
NSString *bs_trace_ggx_msl(void);
NSString *bs_trace_svgf_msl(void);
NSString *bs_trace_kernel(void);
NSString *bs_trace_pyro(void);
NSString *bs_trace_aether(void);
NSString *bs_trace_cryo(void);
bool bs_cryo_validate(const BsObject *o, char *why, size_t cap);
BsPlumeExt bs_plume_ext_default(void);
bool bs_plume_ext_validate(const BsObject *o, BsPlumeExt *out, char *why, size_t cap);
bool bs_cryo_add(BsCryoSet *set, const BsObject *o, NSUInteger index, char *err, size_t cap);
BsAccel bs_trace_build(id<MTLCommandBuffer> cb,MTLAccelerationStructureDescriptor *desc,
                       char *err,size_t cap);
void bs_trace_accel_wait(id<MTLCommandBuffer> cb, id<MTLComputeCommandEncoder> ce);
typedef struct {
    simd_float3 bmin, bmax, normal;
    float offset;
    float maxTriAspect; // max(longest_edge^2 / (2 * area)) across poses; <= 0 = unscanned
    bool selfTies, isFlat, staticPair;
} BsMeshMeta;
BsMeshMeta bs_trace_mesh_meta(const float *v, NSUInteger n, const uint32_t *idx, NSUInteger count, bool pair);
bool bs_trace_has_ties(const BsMeshMeta *meta, NSUInteger meshCount, const BsObject *objects, NSUInteger count);
BsAccel bs_trace_blas(id<MTLCommandBuffer> cb,id<MTLBuffer> vb,NSUInteger offset,NSUInteger n,
                      id<MTLBuffer> ib,NSUInteger off,NSUInteger count,bool pair,
                      char *err,size_t cap);
MTLAccelerationStructureUsage bs_trace_blas_default_usage(bool pair);
BsAccel bs_trace_blas_into(id<MTLCommandBuffer> cb, id<MTLBuffer> vb, NSUInteger offset, NSUInteger n,
                           id<MTLBuffer> ib, NSUInteger off, NSUInteger count, bool pair,
                           MTLAccelerationStructureUsage usage, BsAccel srcRefit,
                           BsAccel __strong *dstSlot, NSUInteger *outBytes, bool *outRefitted,
                           char *err, size_t cap);
BsAccel bs_trace_blas_into_scratch(id<MTLCommandBuffer> cb, id<MTLBuffer> vb, NSUInteger offset, NSUInteger n,
                                   id<MTLBuffer> ib, NSUInteger off, NSUInteger count, bool pair,
                                   MTLAccelerationStructureUsage usage, BsAccel srcRefit,
                                   BsAccel __strong *dstSlot, id<MTLBuffer> __strong *scratchSlot,
                                   NSUInteger *outBytes, bool *outRefitted, char *err, size_t cap);
void bs_trace_dyn_stats(uint64_t *slots, uint64_t *bytes, uint64_t *refits, uint64_t *rebuilds);
// The bank contains at most UINT32_MAX floats, eight per vertex. Paint
// follows the pose(s). A guide tape is mutually exclusive with both.
enum { BsGroom = BS_SPAN_GROOM, BsPaint = BS_SPAN_PAINT, BsTwoPoses = BS_SPAN_MOVING, BsCountMask = BS_SPAN_COUNT_MASK };
static inline NSUInteger bs_span_vertices(uint32_t tag) {
    return (NSUInteger)(tag & BsCountMask) * (1u + !!(tag & BsTwoPoses) + !!(tag & BsPaint));
}
bool bs_groom_check(const float *tape,NSUInteger words,NSUInteger guides);
bool bs_groom_is_static(const float *tape,NSUInteger words,NSUInteger guides);
void bs_groom_forget(void);
void bs_groom_forget_static(void);
void bs_groom_stats(uint64_t *staticBuilds, uint64_t *cacheHits, uint64_t *motionBuilds);
void bs_groom_motion_stats(uint64_t *refits, uint64_t *slotBytes);
void bs_trace_tlas_stats(uint64_t *builds, uint64_t *hits);
bool bs_groom_expand(id<MTLCommandBuffer> cb,BsTrace *frame,id<MTLBuffer> vb,id<MTLBuffer> ib,
                     NSArray<BsAccel> *meshes,char *err,size_t cap);
bool bs_fire_canopy(id<MTLCommandBuffer> cb,BsTrace *frame,id<MTLBuffer> ib,NSArray<BsAccel> *meshes,
                    NSUInteger first,char *err,size_t cap);
bool bs_trace_distill(BsTrace *frame,id<MTLBuffer> vertices,id<MTLBuffer> indices,char *err,size_t cap);
void bs_fire_bind(id<MTLComputeCommandEncoder> ce,const BsTrace *frame);
void bs_fire_forget(void);
NSString *bs_trace_environment(void);
NSString *bs_trace_probes(void);
NSString *bs_trace_restir(void);
NSString *bs_trace_photon(void);
void bs_photon_bounds(const BsMeshMeta *metas, NSUInteger metaCount,
                      const BsObject *objects, NSUInteger count, bool moving,
                      simd_float4 *outCaster, simd_float3 *outSceneMin, simd_float3 *outSceneMax);
id<MTLBuffer> bs_photon_hash_buffer(void);
id<MTLCommandBuffer> bs_photon_shoot(id<MTLCommandBuffer> cb, BsAccel tree, BsTrace *frame,
                                     uint32_t w, uint32_t h, bool gpuInfo, double *outMs,
                                     char *err, size_t cap);
bool bs_photon_gather(id<MTLCommandBuffer> cb, id<MTLTexture> src, id<MTLTexture> dst,
                      char *err, size_t cap);
NSString *bs_trace_air(void);
bool bs_maps_prepare(const uint32_t *p,uint64_t n,char *err,size_t cap);
uint64_t bs_maps_gen(void);
const uint32_t *bs_map_record(float index);
bool bs_map_key(const uint32_t *record,uint64_t *outGen,uint32_t *outOffset);
bool bs_material_valid(const BsObject *o);
bool bs_material_validate(const BsObject *o, char *reason, size_t cap);
uint32_t bs_material_id(const float *record);
uint32_t bs_material_id_ext(const float *record, uint32_t extId, const BsMatExt *ext);
void bs_trace_mat_ext_clear(BsTrace *frame);
bool bs_trace_mat_ext_parse(const uint32_t *exts, uint64_t nexts,
                            const uint32_t *extOfDraw, uint64_t ndraws,
                            BsTrace *frame, char *err, size_t cap);
void bs_trace_mediums_clear(BsTrace *frame);
bool bs_trace_mediums_parse(const uint32_t *mediums, uint64_t nwords,
                            BsTrace *frame, char *err, size_t cap);
bool bs_trace_mediums_index_instances(BsTrace *frame, char *err, size_t cap);
void bs_trace_side_tables_share(BsTrace *dst, const BsTrace *src);
// Deferred texture upload batch: bs_maps_material queues Private uploads and mipgen
// (auto-flushing past 128 MiB and calling bs_maps_discard on failure). Callers must
// call bs_maps_flush before bs_maps_bind, or bs_maps_discard (idempotent) on any
// later error exit in the batch; unflushed slots are not visible to bs_maps_bind.
bool bs_maps_material(const BsObject *o,char *err,size_t cap);
bool bs_maps_mat_ext(const BsMatExt *ext,char *err,size_t cap);
// Call once per frame before its uploads; volumes of earlier frames become evictable.
void bs_maps_begin_volumes(void);
bool bs_maps_upload_vol3d(uint32_t mapIndex, uint32_t *outSlot, uint8_t *outNonzero, char *err, size_t cap);
void bs_maps_set_mat_ext(id<MTLBuffer> buf);
void bs_maps_set_mediums(id<MTLBuffer> buf);
// True when the bound mediums buffer holds any ior == 1 instance.
bool bs_maps_has_null_mediums(void);
enum { BsSmallLightPickMax = 16, BsPanelLoopMax = 8 };
void bs_maps_set_light_tree(id<MTLBuffer> buf);
bool bs_trace_light_tree_prepare(BsTrace *frame, uint32_t lights, bool hasPower, char *err, size_t cap);
// Mean linear red-channel transmittance of a Spot3D gobo binding (defined in pathtrace_light_mac.m).
__attribute__((visibility("hidden")))
float bs_spot_gobo_mean(float binding, uint64_t *outGen);
void bs_maps_set_plumes(id<MTLBuffer> tableBuf, id<MTLBuffer> embersBuf, uint32_t count,
                        id<MTLTexture> __unsafe_unretained const *tex3d,
                        id<MTLTexture> __unsafe_unretained const *lut1d);
void bs_maps_clear_plumes(void);
bool bs_maps_flush(char *err,size_t cap);
void bs_maps_discard(void);
void bs_maps_bind(id<MTLComputeCommandEncoder> ce);
id<MTLTexture> bs_ggx_lut(char *err,size_t cap);
NSString *bs_trace_maps(void);
NSString *bs_trace_ggx(void);
NSString *bs_trace_fiber(void);
NSString *bs_trace_procedural_noise(void);
NSString *bs_trace_procedural(void);
NSString *bs_trace_surface(void);
NSString *bs_trace_subsurface(void);
NSString *bs_trace_light(void);
NSString *bs_trace_corona(void);
NSString *bs_trace_resolve(void);
static inline bool bs_trace_has_dof(const BsTrace *f) {
    if (!f) return false;
    const float *c = f->camera;
    return c[BS_CAM_LENS_RADIUS] > 0.0f ||
           (c[BS_CAM_CLOSE_TAN_HALF_FOV] > 0.0f && c[BS_CAM_CLOSE_LENS_RADIUS] > 0.0f);
}
// Same as bs_trace_oidn, with an explicit caller gate for the primary-emitter bypass
// (cleared when min spp < 2, where average() always reports zero sample variance).
id<MTLCommandBuffer> bs_trace_oidn_frame(id<MTLCommandBuffer> cb, id<MTLTexture> diff,
                                         id<MTLTexture> spec, id<MTLTexture> front,
                                         id<MTLTexture> albedo, id<MTLTexture> guide,
                                         id<MTLTexture> dst, uint32_t ox, uint32_t oy,
                                         uint32_t w, uint32_t h, bool mist, bool allow_bypass,
                                         char *err, size_t cap);
bool bs_trace_reveal_parse(const float *p, uint64_t n, BsTrace *frame, char *err, size_t cap);
bool bs_trace_reveal_apply(id<MTLCommandBuffer> cb, BsAccel tree, const BsTrace *frame,
                           id<MTLBuffer> vertices, id<MTLBuffer> indices, NSArray<BsAccel> *meshes,
                           id<MTLTexture> plate, id<MTLTexture> guide, id<MTLTexture> albedo,
                           uint32_t w, uint32_t h, char *err, size_t cap);
enum {
    BsAovAlbedo = 1u << 0, BsAovNormal = 1u << 1, BsAovRoughness = 1u << 2,
    BsAovDepth = 1u << 3, BsAovDiffuse = 1u << 4, BsAovSpecular = 1u << 5,
    BsAovId = 1u << 6, BsAovDefault = (1u << 7) - 1u,
    BsAovVolume = 1u << 7, BsAovSky = 1u << 8, BsAovTransmittance = 1u << 9,
    BsAovMatte = 1u << 10,
    BsAovMedia = BsAovVolume | BsAovSky | BsAovTransmittance | BsAovMatte,
    BsAovGroup0 = 1u << 11, BsAovGroup1 = 1u << 12, BsAovGroup2 = 1u << 13, BsAovGroup3 = 1u << 14,
    BsAovGroup4 = 1u << 15, BsAovGroup5 = 1u << 16, BsAovGroup6 = 1u << 17, BsAovGroup7 = 1u << 18,
    BsAovLightGroups = 0xffu << 11,
};
typedef struct {
    unsigned mask;
    char dir[4096];
    uint64_t bpr, slotBytes;
    uint32_t w, h;
    int8_t slotAlbedo, slotGuide, slotId, slotDiffuse, slotSpecular;
} BsAovCapture;
bool bs_trace_aov_begin(BsAovCapture *out, unsigned passes, uint32_t w, uint32_t h, char *err, size_t cap);
bool bs_trace_aov_stage(id<MTLCommandBuffer> cb, BsAovCapture *aov,
                        id<MTLTexture> albedo, id<MTLTexture> guide, id<MTLTexture> idPair,
                        id<MTLTexture> diffuse, id<MTLTexture> specular, char *err, size_t cap);
void bs_trace_aov_bind(id<MTLComputeCommandEncoder> ce, unsigned mask, NSUInteger first);
void bs_trace_aov_bind_groups(id<MTLComputeCommandEncoder> ce, unsigned mask, NSUInteger first);
bool bs_trace_aov_write(const BsAovCapture *aov, uint32_t tick, char *err, size_t cap);
id<MTLBuffer> bs_trace_sobol(void);
NSString *bs_trace_sampling(void);
NSString *bs_trace_medium(void);
NSString *bs_trace_openpbr(void);
NSString *bs_trace_winding(void);
NSString *bs_trace_ser(void);
bool bs_trace_noise(id<MTLTexture> __strong *keys, id<MTLTexture> __strong *mask, char *err, size_t cap);
enum { BsControlLinear=1, BsControlGeneric=2, BsControlWhite=4, BsControlWide=8, BsControlViewer=256 };
bool bs_trace_chart(const float *p,uint64_t np,float *out,uint64_t n,char *err,size_t cap);
NSString *bs_trace_constants(void);
unsigned bs_trace_lanes(const BsTrace *frame);
__attribute__((visibility("hidden")))
@interface BsTraceProgram : NSObject
@property(nonatomic, strong) id<MTLComputePipelineState> state;
@property(nonatomic, strong) id<MTLIntersectionFunctionTable> order;
@property(nonatomic, strong) id<MTLIntersectionFunctionTable> sphereIft;
@property(nonatomic, weak) id<MTLBuffer> sphereIftWorld;
@property(nonatomic, weak) id<MTLBuffer> sphereIftClouds;
@property(nonatomic, weak) id<MTLBuffer> sphereIftHeader;
@property(nonatomic) BOOL surfaceOnly;
@property(nonatomic) BOOL flatLoop;
@property(nonatomic) BOOL splitTlas;
@end
bool bs_trace_wants_split_tlas(const BsTrace *frame);
BsTraceProgram *bs_trace_pipeline(const BsTrace *frame, char *err, size_t cap);
BsTraceProgram *bs_trace_aux_pipeline(NSString *source, NSString *kernel, bool moving, char *err, size_t cap);
static inline void bs_trace_aux_bind(id<MTLComputeCommandEncoder> ce, BsTraceProgram *program) {
    [ce setComputePipelineState:program.state];
    if (program.order) [ce setIntersectionFunctionTable:program.order atBufferIndex:14];
}
NSString *bs_trace_spheres_msl(void);
NSString *bs_trace_spheres_surface_msl(void);
void bs_trace_spheres_clear(BsTrace *frame);
void bs_trace_spheres_invalidate(void);
bool bs_trace_spheres_parse(const float *spheres, uint64_t ns,
                            const uint32_t *ext, uint64_t ne,
                            const uint32_t *spans, uint64_t nsp,
                            const float *materials, uint64_t nm,
                            BsTrace *frame, char *err, size_t cap);
bool bs_trace_spheres_prepare(id<MTLCommandBuffer> cb, BsTrace *frame, char *err, size_t cap);
void bs_trace_spheres_bind(id<MTLComputeCommandEncoder> ce, const BsTrace *frame, BsTraceProgram *program);
