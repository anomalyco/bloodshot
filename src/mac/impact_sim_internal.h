// Internal D3 launch boundary. All positions and vector components in South Bay axes,
// metres, seconds, kg, K. +Y up. Convert the 10 m scene units before calling.
// The legacy scene path never creates a BsImpactSim.
#ifndef BLOODSHOT_IMPACT_SIM_INTERNAL_H
#define BLOODSHOT_IMPACT_SIM_INTERNAL_H

#import "sparse_volume_internal.h"
#import <simd/simd.h>
#include <math.h>

enum { BsImpactFaceBytes = 48 }; // ImRegister in pathtrace_impact.metal.inc

typedef struct {
    simd_float3 nozzle_origin, nozzle_axis; // cluster centre, unit direction of exhaust
    float nozzle_radius;                   // each bell exit radius, metres
    float thrust_throttle, deluge_flow;     // [0,1], atomized liquid kg/s (plate + header)
    float mass_flux, jet_speed, jet_temp_k; // full cluster post-shock kg/s, m/s, K
    float water_temp_k, ambient_temp_k, ambient_rh; // RH fraction
    simd_float3 wind_vel;
    float dt_s, sim_time_s;                // duration and physical time of the sampled inlet
    uint32_t seed;
    // Optional: ignite groups independently. Default all 33 use thrust_throttle.
    uint32_t split_ignition;
    float outer_throttle, spray_speed, dust_flux, confinement; // fraction, m/s, kg/s, 1/s
    // Optional thin, impermeable injector back face. Zero radius omits it.
    // Offset ≥1.54 m is upstream along -nozzle_axis, clear of the bell stencil.
    float nozzle_back_radius, nozzle_back_offset; // metres
    const simd_float3 *exits; // optional surveyed 33 bell centres in world metres, valid through encode
} BsImpactState;

typedef enum { BsImpactBox, BsImpactCylinder, BsImpactTriangle } BsImpactShape;
typedef struct {
    BsImpactShape shape;
    simd_float3 a, b, c;   // box bounds; cylinder cap centres; triangle vertices
    float radius, inner;   // cylinder, inner=0 for a filled member
} BsImpactSolid;

// Metal BsSparseInfo, BsSparseOptic. Endpoints own independent maps so topology
// can change between shutter times. majorant is one conservative float/logical page.
typedef struct {
    simd_float4 origin_h;
    simd_uint4 dim;
    simd_float4 ambient; // wind.xyz, temperature
} BsSparseInfo;
// Dense liquid can exceed the half range in m^-1. Store inverse centimetres;
// sampler results and page majorants always use inverse metres.
typedef struct { _Float16 sigma_cm, temp_k, vx, vy, vz, curl; } BsSparseOptic;
_Static_assert(sizeof(BsSparseInfo) == 48 && sizeof(BsSparseOptic) == 12, "sparse optics ABI");
typedef struct {
    BsSparseInfo info;
    id<MTLBuffer> pages[2], optics[2], majorant;
} BsSparseView;

typedef struct {
    BsSparseVol vol;
    BsSparseView view;
    // q: (dry carrier kg/m^3, total H2O kg/m^3, moist enthalpy kJ/m^3, dust kg/m^3).
    // q_t = q.y/q.x; conservation is on extensive densities, not mixing ratios.
    // S0 = K, T0 = liquid kg/m^3, S1 = mixture density or -1 solid, T1 = h div_target.
    id<MTLBuffer> q, next, solid, walls, outer, old_outer, raw[2], ghost, budget;
    uint64_t bytes;
} BsImpactGrid;

typedef struct {
    BsImpactGrid grid[2]; // near, exterior
    id<MTLBuffer> clock, flux;
    uint32_t ratio, iterations;
    uint32_t endpoints;
    bool started;
} BsImpactSim;

typedef struct {
    uint32_t steps[2], live[2], peak[2], overflow[2];
    uint64_t bytes[2];
    float max_cfl, max_speed_sum, elapsed_s;
    bool complete;
    double gpu_ms;
} BsImpactStats;

// Pass .35 or .30. Zero capacities select the film pools. Allocates the two grids and
// stamps the pad proxy when pad is true. For a surveyed proxy pass false then stamp it.
// Static solids must be supplied before the first encode. Ground is always a -Y wall.
#pragma GCC visibility push(hidden)
bool bs_impact_init(BsImpactSim *s, float pitch, uint32_t near_cap, uint32_t far_cap,
                    bool pad, char *err, size_t cap);
// A smaller fine patch retains the same exterior and conservative flux interface.
bool bs_impact_init_region(BsImpactSim *s, float pitch, simd_float3 extent, uint32_t near_cap,
                           uint32_t far_cap, bool pad, char *err, size_t cap);
void bs_impact_release(BsImpactSim *s);
bool bs_impact_stamp_mesh(BsImpactSim *s, const BsImpactSolid *mesh, size_t count);

// Encode at most groups * (3 fine, 1 exterior) adaptive substeps. No CPU waits.
// When a diagnostic reports incomplete, submit the same state with resume=true.
// Starting a new interval before coverage completes is a sticky error on readback.
bool bs_impact_encode(BsImpactSim *s, id<MTLCommandBuffer> cb, const BsImpactState *in,
                      uint32_t groups, bool resume, char *err, size_t cap);
bool bs_impact_readback(BsImpactSim *s, BsImpactStats *stats, char *err, size_t cap);

// Capture endpoints explicitly, normally 0 before step, 1 after. The first capture
// duplicates into both endpoints so a frozen-field reader is well-defined.
bool bs_impact_capture(BsImpactSim *s, id<MTLCommandBuffer> cb, uint32_t endpoint, char *err, size_t cap);
void bs_impact_bind_view(id<MTLComputeCommandEncoder> ce, const BsSparseView *v, NSUInteger base);
// Diagnostic only. One float4 (sigma_t, K, |curl|, speed) per voxel, x fastest.
bool bs_impact_downsample_to_dense3d(BsImpactSim *s, id<MTLCommandBuffer> cb, id<MTLBuffer> out,
                                     simd_uint3 dim, simd_float3 lo, simd_float3 hi, float shutter_u,
                                     char *err, size_t cap);

// Control volume outside the fixed fine box. Sum with the fine inventory
// to cancel the integrated fluxes through their shared interface.
typedef struct {
    double water, water_initial, water_in, water_out;
    double enthalpy, enthalpy_initial, enthalpy_in, enthalpy_out;
} BsImpactInventory;
bool bs_impact_exterior_balance(const BsImpactSim *s, BsImpactInventory *b);

// Optional host-side measurement of the fine control volume, after readback.
// Inventory = newly covered cells + source - signed outward boundary flux.
// Energy uses moist enthalpy in kJ; vapour latent energy is already included.
typedef struct {
    double water, water_initial, water_in, water_out;
    double enthalpy, enthalpy_initial, enthalpy_in, enthalpy_out;
    double momentum, wall_jet, upward, curl_max, core_k, hot_liquid, mixing_sigma;
    double wall_speed, max_sigma, crest, left_crest, right_crest, residual;
    double radial_max, roll_left, roll_right; // outward m/s; peak signed azimuthal curl (1/s)
    uint64_t wall_faces, wet_cells, hot_cells;
} BsImpactBalance;

bool bs_impact_balance(const BsImpactSim *s, const BsImpactState *p, BsImpactBalance *b);

// Shared only between pathtrace_impact_mac.m and pathtrace_impact_exec_mac.m.
typedef enum {
    BsImpactSeed, BsImpactGrow, BsImpactCover, BsImpactMove, BsImpactSpeed,
    BsImpactBegin, BsImpactTick, BsImpactRestore, BsImpactRegister, BsImpactTransport,
    BsImpactMomentum, BsImpactPhase, BsImpactCurl, BsImpactForce, BsImpactFeedback,
    BsImpactRestrict, BsImpactCapture, BsImpactMajorant, BsImpactDense, BsImpactPassCount
} BsImpactPass;
enum { BsImpactClockBytes = 48 };
static inline bool bs_impact_valid3(simd_float3 p) {
    return isfinite(p.x) && isfinite(p.y) && isfinite(p.z);
}
__attribute__((visibility("hidden")))
id<MTLComputePipelineState> bs_impact_pipeline(BsImpactPass pass);
__attribute__((visibility("hidden")))
bool bs_impact_blocked(const BsImpactGrid *g, simd_int3 i);

// Shared only between pathtrace_sparse_mac.m and pathtrace_sparse_probe_mac.m.
static inline uint32_t bs_sparse_cell_index(const BsSparseVol *v, uint32_t x, uint32_t y, uint32_t z) {
    uint32_t s = ((const uint32_t *)v->page.contents)[(x >> 3) + v->bdim[0] * ((y >> 3) + v->bdim[1] * (z >> 3))];
    if (s == 0xFFFFFFFFu) return s;
    uint32_t lx = x & 7u, ly = y & 7u, lz = z & 7u;  // colour-split brick layout (bricks.metal.inc)
    return (s << 9) | (((lx + ly + lz) & 1u) << 8) | (lz << 5) | (ly << 2) | (lx >> 1);
}
#pragma GCC visibility pop

#endif
