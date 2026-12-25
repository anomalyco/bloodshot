// Internal layer-effect ABI. See src/effects/effects.blood for the authoring contract.
#ifndef BLOODSHOT_FX_INTERNAL_H
#define BLOODSHOT_FX_INTERNAL_H

#import "metal_shared.h"

enum { BS_FX_STRIDE = 16, BS_FX_MAX = 16, BS_FX_SPREAD_MAX = 12, BS_FX_LUTS = 4 };

typedef struct {
    id<MTLTexture> table;
    float low[3], scale[3];
    bool identity;
} BsFxLut;

typedef struct {
    NSData *words, *starts; // Immutable project copy and bitset of grid headers.
    id<MTLBuffer> cloth; // Only for banks containing baked detail; same word offsets.
    bool armed; // Changing the bank invalidates offsets from a pending layer.
    id<MTLTexture> target[2]; // Renderable HALF, separate from compute scratch.
    id<MTLTexture> depth; // Cleared independently for each folded sheet.
} BsFxSurfaces;

// Bounded per-shutter filtered-layer cache. Each slot's RGBA32F storage rotates
// with scratch so hits avoid copies and rounding. Allow one tiled UHD texture.
enum { BS_FILTERED_SLOTS = 4, BS_FILTERED_BYTES = 129u << 20 };
typedef struct {
    uint8_t key[2048];
    size_t len;
    bool valid;
    id<MTLTexture> texture;
    id<MTLCommandBuffer> draw;
} BsFilteredSlot;

typedef struct {
    unsigned count;
    int active; // recording slot index, or -1
    uint32_t keep, resume;
    BsFilteredSlot slots[BS_FILTERED_SLOTS];
} BsFiltered;

// One per caller (canvas or standalone compositor), under that caller's lock.
typedef struct {
    uint32_t count;
    bool reads_backdrop; // Set at validation, before a layer can be culled.
    bool sparse; // Small pre-effect ink box; only a hint, never used to clip pixels.
    id<MTLBuffer> ink; // Four extrema of occupied 16x16 tiles, reset per eligible copy.
    float words[BS_FX_MAX][BS_FX_STRIDE];
    float amount[BS_FX_MAX];
    id<MTLTexture> scratch[2];
    BsFiltered picture;
    id<MTLBuffer> wrap; // Lazy private horizontal field and GPU tile flags.
    id<MTLTexture> shadow[2]; // Lazy, padded R16F alpha masks; never alias the layer.
    BsFxLut luts[BS_FX_LUTS]; // Immutable during playback, owned by this canvas.
    BsFxSurfaces surfaces;
} BsFxStack;

uint32_t bs_fx_picture_prefix(const BsFxStack *stack);
bool bs_fx_background_safe(const float *words, uint64_t len);
void bs_fx_filtered_reset(BsFiltered *pool, bool release);
bool bs_fx_set_luts(BsFxStack *stack, const float *words, uint64_t len, char *err, size_t cap);
bool bs_fx_set_surfaces(BsFxStack *stack, const float *words, uint64_t len, char *err, size_t cap);
bool bs_fx_bind_surface(BsFxSurfaces *bank, const float *p, char *err, size_t cap);
bool bs_fx_set(BsFxStack *stack, const float *words, uint64_t len, char *err, size_t cap);
id<MTLTexture> bs_fx_encode(BsFxStack *stack, id<MTLCommandBuffer> cb, id<MTLTexture> src,
                            id<MTLTexture> backdrop, const float *pose,
                            bool barrier, id<MTLBuffer> __strong *glow_ink,
                            long out_box[4], bool *out_bounded, char *err, size_t cap);

// The current pass. src is always full size; a multi-pass effect may use a smaller
// intermediate grid provided its next pass reads only the part it wrote.
typedef struct {
    BsFxStack *stack;
    id<MTLCommandBuffer> cb;
    id<MTLTexture> src;
    id<MTLTexture> backdrop; // Current painter target. Never retained by the stack.
    const float *pose;       // Forward layer placement, not the isolated parent's pose.
    bool barrier;
    bool uses_ink, bounded, shutter_glow;
    // A surface clears the canvas, then draws only inside these pixel bounds.
    // Only the final pass may leave texels outside the read halo unwritten.
    bool has_bounds, can_crop_final;
    long bounds[4]; // [x0, y0, x1, y1), before the layer transform
    float amount;
    char *err;
    size_t cap;
} BsFx;

// Reserve the opposite ping-pong texture for a pass with custom threadgroups.
id<MTLTexture> bs_fx_target(BsFx *fx);

bool bs_fx_pass(BsFx *fx, id<MTLComputePipelineState> __strong *pipeline, NSString *source,
                NSString *entry, const void *params, size_t bytes, NSUInteger w, NSUInteger h);

// Like bs_fx_pass, with explicit texture bindings. An intermediate dst leaves the
// layer in fx->src intact. A nil dst advances the normal RGBA ping-pong pair.
// The optional third texture is read-only (a mask in the shadow composite).
bool bs_fx_dispatch(BsFx *fx, id<MTLComputePipelineState> __strong *pipeline, NSString *source,
                    NSString *entry, const void *params, size_t bytes, NSUInteger w, NSUInteger h,
                    id<MTLTexture> src, id<MTLTexture> dst, id<MTLTexture> mask);

// Round dilation into a zero-extended R16F mask with BS_FX_SPREAD_MAX pixels per side.
bool bs_fx_spread_alpha(BsFx *fx, float radius, id<MTLTexture> dst);

// Minima stored complemented so four atomic maxima can start at zero.
// A zero box (unbounded pass or empty layer) runs the original full filter.
#define BS_FX_OUTSIDE \
"inline bool outside(int2 p, uint4 box, int pad) {\n" \
"    return box.z != 0 && (any(p < int2(~box.xy) - pad) || any(p >= int2(box.zw) + pad));\n" \
"}\n"

#endif
