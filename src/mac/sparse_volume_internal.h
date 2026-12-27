// AetherVol D3 (experimental): a shared sparse 8^3 active-brick pool carrying a variable-density
// staggered MAC gas solver (pathtrace_sparse_mac.m, shaders/pathtrace_sparse_*.metal.inc).
//
// A dense coarse page table maps every 8^3 brick of the domain to a 32-bit pool slot
// (0xFFFFFFFF = inactive), so the pool scales past 32,767 bricks. Slots are dealt in page
// order by a deterministic integer prefix sum. Each cell array is slot-major and colour-split
// (slot * 512 + 256 ((x + y + z) & 1) + 32 z + 4 y + x / 2, so a red-black half sweep touches one
// contiguous half of a brick) and lives in shared storage, so tests read it back directly.
//
// Velocity is stored on each cell's owned negative-axis faces (u at x = i, v at y = j, w at
// z = k); pressure, smoke and temperature are cell-centred. One tick: conservative
// flux-limited scalar advection, RK2 (cell-centred midpoint) semi-Lagrangian velocity advection
// with buoyancy and gravity, then a variable-density projection
//
//     beta_face = 2 / (rho_L + rho_R),  -div(beta grad pi) = (Sdiv - div u*) / dt,
//     u <- u* - dt beta grad pi,
//
// solved by PCG preconditioned with a symmetric 4-level (8,4,2,1 cells per brick side)
// red-black Gauss-Seidel V-cycle on the Galerkin piecewise-constant hierarchy, so the
// preconditioner stays SPD. Every reduction runs in a fixed order: two runs of one input are
// bit-identical on one GPU.
//
// Faces into an inactive in-domain brick are Dirichlet at the coarse background pressure
// (bs_sparse_vol_set_background); domain faces are walls unless `open_mask` opens them.
//
// Internal to src/mac: nothing here is a `bloodshot_*` symbol.

#ifndef BLOODSHOT_SPARSE_VOLUME_INTERNAL_H
#define BLOODSHOT_SPARSE_VOLUME_INTERNAL_H

#import "metal_shared.h"

enum { BsSpBrick = 8, BsSpBrickCells = 512, BsSpLevels = 4, BsSpCoarseCells = 64 + 8 + 1 };

// Pool fields, one float per cell. `*0` is the state, `*1` the predictor or next scalar.
typedef enum {
    BsSpU0, BsSpV0, BsSpW0, BsSpU1, BsSpV1, BsSpW1,
    BsSpS0, BsSpT0, BsSpS1, BsSpT1,
    BsSpPhi, BsSpRhs, BsSpR, BsSpZ, BsSpP, BsSpAp,
    BsSpFieldCount
} BsSpField;

// Mirrors `SpUni` in shaders/pathtrace_sparse_bricks.metal.inc (112 bytes).
typedef struct {
    uint32_t dimx, dimy, dimz, bx;
    uint32_t by, bz, stride, cap;
    uint32_t level, color, mode, open_mask;
    uint32_t flags, npages, pad0, pad1;
    float h, dt, rho_l, rho_h;
    float buoy_s, buoy_t, gravity, sdiv_t;
    float omega_c, thresh, h_over_ghost, release_s;
} BsSpUni;
_Static_assert(sizeof(BsSpUni) == 112, "BsSpUni must match the MSL SpUni layout");

// One tick's physics. Units: metres, seconds, kg/m^3. y is up.
typedef struct {
    float h;              // cell size
    float dt;             // tick
    float rho_l, rho_h;   // density at smoke 0 and 1 (variable_rho only)
    float buoy_s;         // Boussinesq acceleration per unit smoke along +y (-g' for a heavy fluid)
    float buoy_t;         // Boussinesq acceleration per unit temperature along +y
    float gravity;        // uniform downward gravity (variable_rho: the projection makes the torque)
    float sdiv_t;         // source divergence per unit temperature (1/s), 0 in a closed box
    float omega_c;        // coarse-correction weight of the V-cycle (> 0 keeps it SPD)
    uint32_t open_mask;   // bit d opens domain face d (-x,+x,-y,+y,-z,+z) as Dirichlet 0
    uint32_t variable_rho;
    uint32_t hydro_ref;      // gravity acts on rho - rho_l: pi is relative to the ambient column
    uint32_t pcg_iters;
    uint32_t coarse_sweeps;  // symmetric RBGS pairs on the one-cell-per-brick level
    uint32_t want_stats;
} BsSparseParams;

typedef struct {
    double res_rel;   // ||b - A pi|| / ||b|| after the solve
    double res_max;   // max |b - A pi| / max |b|
    double mass;      // sum of smoke over active cells
    double gpu_ms;    // command buffer GPU time
} BsSparseStats;

typedef struct {
    uint32_t dim[3], bdim[3];
    uint32_t npages, cap, nbricks, peak, overflow, open_mask;
    bool impact;
    id<MTLCommandBuffer> last;
    id<MTLBuffer> page, page_old, nbr, bco, bg, pflag, scan, blk, partial, scal, lx, lb, lc;
    id<MTLBuffer> f[BsSpFieldCount];
    uint64_t bytes, peak_bytes;
} BsSparseVol;

// Allocates a domain of `nx x ny x nz` cells (each a multiple of 8) with room for `cap` bricks.
bool bs_sparse_vol_init(BsSparseVol *v, uint32_t nx, uint32_t ny, uint32_t nz, uint32_t cap,
                        char *err, size_t err_cap);
void bs_sparse_vol_release(BsSparseVol *v);

// Compute-only encoders. Submit in encoding order on a single queue. The caller owns cb;
// no encode_* call commits or waits. A non-null CPU mask is copied at encode time. When
// prepared is true the caller has already written one uint/page to pflag on this queue.
bool bs_sparse_encode_activate(BsSparseVol *v, id<MTLCommandBuffer> cb, const uint8_t *mask,
                               float thresh, bool prepared, char *err, size_t err_cap);
bool bs_sparse_encode_step(BsSparseVol *v, id<MTLCommandBuffer> cb, const BsSparseParams *p,
                           char *err, size_t err_cap);
// The convenience wrappers commit asynchronously, except step with non-null stats.
// Synchronize before CPU access to buffers. Overflow is sticky until reset: the GPU skips
// all pool work on a failed scan, even if a later activation would fit.
bool bs_sparse_vol_sync(BsSparseVol *v, char *err, size_t err_cap);
bool bs_sparse_vol_activate(BsSparseVol *v, const uint8_t *mask, float thresh, char *err, size_t err_cap);
bool bs_sparse_vol_reset(BsSparseVol *v, char *err, size_t err_cap);
bool bs_sparse_vol_step(BsSparseVol *v, const BsSparseParams *p, BsSparseStats *stats,
                        char *err, size_t err_cap);

// Shared D3 stages. Bind once, then issue indirect passes (2^shift threads per live slot).
// The impact path supplies its own scalar transport and binds density, expansion velocity,
// positive boundary faces and wall/coverage bits at 12, 13, 27 and 29 before projecting.
NSString *bs_sparse_bricks_msl(void);
void bs_sparse_bind(id<MTLComputeCommandEncoder> ce, const BsSparseVol *v);
BsSpUni bs_sparse_uniform(const BsSparseVol *v, const BsSparseParams *p);
void bs_sparse_dispatch(id<MTLComputeCommandEncoder> ce, id<MTLBuffer> blk, uint32_t shift);
// Scan prepared flags and build the neighbour table. A fresh liquid grid
// needs no copy of the old topology or migration of previous fields.
void bs_sparse_assign_pages(id<MTLComputeCommandEncoder> ce, const BsSparseVol *v, BsSpUni u);
enum { BsSpLiquid = 8u };
bool bs_sparse_prepare_liquid(char *err, size_t cap);
void bs_sparse_liquid_solve(id<MTLComputeCommandEncoder> ce, const BsSparseVol *v,
                            BsSpUni u, bool first, uint32_t iterations);
bool bs_sparse_prepare_impact(char *err, size_t cap);
void bs_sparse_project(id<MTLComputeCommandEncoder> ce, const BsSparseVol *v, BsSpUni u,
                       const BsSparseParams *p);

// Dense nx*ny*nz (x fastest) copies of a field; inactive cells read `ambient`, writes skip them.
bool bs_sparse_vol_read_dense(BsSparseVol *v, BsSpField f, float *out, float ambient);
bool bs_sparse_vol_write_dense(BsSparseVol *v, BsSpField f, const float *in);

// Coarse background pressure (pi * dt / h) per page, seen by faces into inactive bricks.
bool bs_sparse_vol_set_background(BsSparseVol *v, const float *bg_pages);

// Encodes a dense export of `f` into the 3D RG32Float texture `tex` (x = value, y = 1 if active).
bool bs_sparse_vol_export(BsSparseVol *v, id<MTLCommandBuffer> cb, BsSpField f, id<MTLTexture> tex,
                          char *err, size_t err_cap);

#endif
