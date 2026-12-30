#pragma once
#import "pathtrace_internal.h"
#include <stddef.h>

typedef struct { simd_float4 center, axis, flux; } BsFireLight;

typedef struct { simd_float4 reach, bow, shape; } BsFireJet;

// Position and velocity are in the same units as the mesh. Keep this
// packet in lockstep with FireBox in the simulation library.
typedef struct {
    simd_float4 lo, span, grid, tip, jet, chemistry, power, clock, sky;
    BsFireLight lights[8];
    simd_float4 streams;
    BsFireJet jets[BS_BURST_STREAMS];
    simd_float4 trail; // start, duration, radius, extinction
    simd_float4 solver; // flags, render mode, coupled lighting endpoint and order
    BsPlumeExt ext;     // unpacked BS_PLUME_EXT (defaults with meta.x == 0 when absent)
} BsFireBox;

static_assert(sizeof(BsFireLight) == 48 && alignof(BsFireLight) == 16 &&
              offsetof(BsFireLight, center) == 0 && offsetof(BsFireLight, axis) == 16 &&
              offsetof(BsFireLight, flux) == 32,
              "BsFireLight must match MSL FireLight in pathtrace_fluid_mac.m");
static_assert(sizeof(BsFireJet) == 48 && alignof(BsFireJet) == 16 &&
              offsetof(BsFireJet, reach) == 0 && offsetof(BsFireJet, bow) == 16 &&
              offsetof(BsFireJet, shape) == 32,
              "BsFireJet must match MSL FireJet in pathtrace_fluid_mac.m");
static_assert(sizeof(BsFireBox) == 2288 && sizeof(BsFireBox) < 4096 && alignof(BsFireBox) == 16 &&
              offsetof(BsFireBox, lo) == 0 && offsetof(BsFireBox, span) == 16 &&
              offsetof(BsFireBox, grid) == 32 && offsetof(BsFireBox, tip) == 48 &&
              offsetof(BsFireBox, jet) == 64 && offsetof(BsFireBox, chemistry) == 80 &&
              offsetof(BsFireBox, power) == 96 && offsetof(BsFireBox, clock) == 112 &&
              offsetof(BsFireBox, sky) == 128 && offsetof(BsFireBox, lights) == 144 &&
              offsetof(BsFireBox, streams) == 528 && offsetof(BsFireBox, jets) == 544 &&
              offsetof(BsFireBox, trail) == 2080 &&
              offsetof(BsFireBox, solver) == 2096 &&
              offsetof(BsFireBox, ext) == 2112,
              "BsFireBox must match MSL FireBox in pathtrace_fluid_mac.m");

// Opaque mid-shutter obstacles for secondary packet flights.
BsAccel bs_plume_walls(id<MTLCommandBuffer> cb,const BsTrace *frame,const BsFireBox *box,
                        const float *vertices,const uint32_t *indices,char *err,size_t cap);
// Scene-wide static mid-shutter opaque shadow TLAS for baked uncoupled plume
// lighting (MipCone, MipSH, Hybrid residual, NeumannP1).
typedef struct {
    BsAccel tree;
    NSArray<BsAccel> *blas;
    simd_uint4 meta; // x = active (0/1), y = ignore[0..3], z = ignore[4..7], w = hasShadowGroup (0/1)
    uint32_t lightObj[8];
} BsPlumeShadow;
bool bs_plume_shadow_tree(id<MTLCommandBuffer> cb, const BsTrace *frame, const uint8_t lightIgnore[8],
                          BsPlumeShadow *out, char *err, size_t cap);
void bs_plume_shadow_bind(id<MTLCommandBuffer> cb, id<MTLComputeCommandEncoder> ce,
                          const BsPlumeShadow *sh, id<MTLBuffer> objects);
void bs_plume_shadow_commit(void);
void bs_plume_shadow_discard(void);
void bs_plume_shadow_forget(void);
typedef struct {
    simd_float4 r0, r1, r2, center, halfExt, vel, omega;
} BsMovingObb;
typedef struct {
    simd_uint4 meta; // x = count (0..16), y = hasMeshVel (0/1), z/w = pad
    BsMovingObb box[BS_EXCLUDE_BOX_MAX];
} BsMovingObbSet;
static_assert(sizeof(BsMovingObb) == 112 && alignof(BsMovingObb) == 16,
              "BsMovingObb must match MSL MovingObb");
static_assert(sizeof(BsMovingObbSet) == 16 + BS_EXCLUDE_BOX_MAX * 112,
              "BsMovingObbSet must match MSL MovingObbSet");

// Filled once from the field's fuel, obstacles (static and moving), and static
// solid VolumeExcludeBox records. Moving obstacles populate *outMeshVel (RGBA32F).
bool bs_fire_surface(id<MTLTexture> shape, id<MTLTexture> __strong *outMeshVel,
                     const BsFireBox *box, float shutter,
                     const BsObject *objects, NSUInteger count, const float *vertices,
                     const uint32_t *indices, char *err, size_t cap);

NSString *bs_fire_fluid(void);
NSString *bs_fire_shading(void);

enum {
    BsPlumeOpenBounds = BS_PLUME_OPEN_BOUNDS,
    BsPlumeMultigrid = BS_PLUME_MULTIGRID,
    BsPlumeFlowMap = BS_PLUME_FLOW_MAP,
    BsPlumeWorleyCauli = BS_PLUME_WORLEY_CAULI,
    BsPlumeScaleInvariant = BS_PLUME_SCALE_INVARIANT,
    BsPlumeSteamOnly = BS_PLUME_STEAM_ONLY,
    BsPlumeCoupled = BS_PLUME_COUPLED,
    BsPlumeVapor = BS_PLUME_VAPOR,
    BsPlumeImpact = BS_PLUME_IMPACT,
    BsPlumeAdvectReflect = BS_PLUME_ADVECT_REFLECT,
    BsPlumeWaveletTurb = BS_PLUME_WAVELET_TURB,
    BsPlumeCombustion = BS_PLUME_COMBUSTION,
    BsPlumeAetherSimMask = BS_PLUME_OPEN_BOUNDS | BS_PLUME_MULTIGRID | BS_PLUME_FLOW_MAP |
                           BS_PLUME_SCALE_INVARIANT | BS_PLUME_STEAM_ONLY | BS_PLUME_ADVECT_REFLECT |
                           BS_PLUME_WAVELET_TURB | BS_PLUME_COMBUSTION,
    BsPlumeFmAnchors = 2,
    BsAetherFmHoldIdx = BsPlumeFmAnchors,
    BsAetherFmSnapCount = BsPlumeFmAnchors + 1,
    BsReferenceBounces = 256,
    BsAetherMaxBounces = 64,
};

bool bs_aether_clear_fuel(id<MTLCommandBuffer> cb,id<MTLTexture> field,char *err,size_t cap);
bool bs_impact_light_field(id<MTLCommandBuffer> cb, const BsFireBox *box, float age, float diameter,
                           id<MTLTexture> field, char *err, size_t cap);
NSString *bs_aether_vol_msl(void);
bool bs_plume_compile_pipelines(const char *kind, NSString *const *names, size_t count,
                                id<MTLComputePipelineState> __strong *out, char *err, size_t cap);
void bs_aether_forget(void);
void bs_aether_forget_slot(unsigned slot);
void bs_aether_select_slot(unsigned slot);
bool bs_aether_init(const BsFireBox *box, unsigned flags, unsigned mode,
                    bool hasMoving, bool hasSettle, bool hasVisc, char *err, size_t cap);
void bs_aether_reset_flowmap(id<MTLCommandBuffer> cb, const BsFireBox *box);
bool bs_aether_fm_save(id<MTLCommandBuffer> cb, unsigned snapIdx, int tick, bool bothTex, char *err, size_t cap);
bool bs_aether_fm_restore(id<MTLCommandBuffer> cb, unsigned snapIdx, int tick, bool bothTex, char *err, size_t cap);
typedef struct {
    const BsFireBox *box;
    int step;
    unsigned flags;
    id<MTLTexture> flowA, gasA, restA0, restB0;
    id<MTLTexture> flowB, gasB, restA1, restB1;
    id<MTLTexture> shape, adv, movGas, spin, prov, p1;
    id<MTLTexture> skinA, skinB, ashA, ashB;
    id<MTLComputePipelineState> reactPipe;
    const BsMovingObbSet *moving;
    id<MTLTexture> meshVel;
    float viscosity;
} BsAetherStepSpec;

typedef struct {
    BsTrace *frame;
    const BsFireBox *box;
    BsAetherUni *au;
    id<MTLTexture> shape;
    id<MTLTexture> flowA, flowB, gasA, gasB;
    id<MTLTexture> restA0, restB0, restA1, restB1;
    id<MTLTexture> bodyA, bodyB, volume, scatter;
    id<MTLBuffer> lights;
    const BsPlumeShadow *shadow;
    int halfIdx;
    bool doLight;
    bool copyPrefilter;
} BsAetherShadeSpec;

typedef struct {
    const BsFireBox *box;
    BsAetherUni *au;
    id<MTLTexture> dMip, shape, bodyA, bodyB, scatter, outDir;
    id<MTLBuffer> lights, objects;
    const BsPlumeShadow *shadow;
} BsAetherR5Spec;

bool bs_aether_step(id<MTLCommandBuffer> cb, const BsAetherStepSpec *spec, char *err, size_t cap);
bool bs_aether_shade(id<MTLCommandBuffer> cb, const BsAetherShadeSpec *spec, char *err, size_t cap);
void bs_aether_get_textures(id<MTLTexture> __strong *outDir, id<MTLTexture> __strong *outMaj, float *outMajMax);
bool bs_aether_get_maj_bounds(uint32_t outBounds[6]);
NSString *bs_aether_r5_msl(void);
bool bs_aether_r5_init(const BsFireBox *box, char *err, size_t cap);
bool bs_aether_r5_solve(id<MTLCommandBuffer> cb, const BsAetherR5Spec *spec, char *err, size_t cap);
void bs_aether_r5_select_slot(unsigned slot);
void bs_aether_r5_forget_slot(unsigned slot);
void bs_aether_r5_get_textures(id<MTLTexture> __strong *outOrd, id<MTLTexture> __strong *outLut);

bool bs_fire_leaves(id<MTLCommandBuffer> cb,BsTrace *frame,id<MTLBuffer> bank,
                    const BsFireBox *box,id<MTLTexture> before,id<MTLTexture> after,
                    id<MTLTexture> ash0,id<MTLTexture> ash1,char *err,size_t cap);
