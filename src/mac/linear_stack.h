// The linear Rec.709 stack: 0..8 associated RGBA16Float layers in one dispatch, and the one
// dispatch that turns a window of that light into display codes.
//
// A layer is light plus coverage. OVER and EMIT carry it additively; MULTIPLY and MATTE scale
// the accumulated light instead, for a shadow catcher and an alpha matte. Nothing here
// converts transfer, gamut or alpha: only bs_linear_to_bgra8 leaves linear light, and it does so
// after unassociating for straight alpha.

#ifndef BLOODSHOT_LINEAR_STACK_H
#define BLOODSHOT_LINEAR_STACK_H

#import "metal_shared.h"

enum { BS_SIM_MAX = 8 };

// OVER covers the backdrop by alpha * opacity. EMIT adds at any alpha. MULTIPLY scales by
// (1 - alpha * opacity) + rgb * opacity * 2^stops, so a unit alpha at full opacity is the
// layer's own color and a transparent one leaves the backdrop untouched. MATTE scales by
// mix(1, alpha, opacity).
typedef enum {
    BS_SIM_OVER = 0,
    BS_SIM_EMIT = 1,
    BS_SIM_MULTIPLY = 2,
    BS_SIM_MATTE = 3
} BsSimMode;

typedef struct {
    __unsafe_unretained id<MTLTexture> texture; // borrowed, may repeat
    float stops, opacity; // [-16,16], [0,1]
    BsSimMode mode;
} BsSimLayer;

// Bottom to top over transparent or opaque black. Same-size upright associated linear Rec.709
// RGBA16Float, at most 4096 per axis and 4096*2160 pixels. OVER and EMIT add RGB * opacity *
// 2^stops even at zero alpha; only OVER covers, by alpha * opacity. MULTIPLY and MATTE carry
// the signed accumulator, residual and alpha through the scale, and only the final HALF
// conversion saturates.
//
// Encode only. Supply a separate output and clear the shared uint32_t at invalid[0] before
// encoding. Every layer pixel is tested before any shortcut, muted layers included. After
// successful completion, reject the frame if any bit i was set: layer i had nonfinite RGBA or
// alpha outside [0,1].
bool bs_sim_encode(id<MTLCommandBuffer> cb, bool transparent, const BsSimLayer *layers,
                   uint32_t count, id<MTLTexture> out, id<MTLBuffer> invalid, char *err, size_t cap);

// Reads the [crop_x, crop_x + crop_w) x [crop_y, crop_y + crop_h) window of a linear Rec.709
// RGBA16Float texture into tight rows of dst_w x dst_h BGRA8 at dst_bgra: the exact source pixel
// when the window and the target have one size, bilinear otherwise. A transparent read
// unassociates rgb by alpha (zero at alpha zero) and keeps alpha; an opaque one clips rgb and
// writes 255. Both apply the BT.709 OETF. dst_cap must hold dst_w * dst_h * 4 bytes.
bool bs_linear_to_bgra8(id<MTLTexture> src, bool transparent,
                        uint32_t crop_x, uint32_t crop_y, uint32_t crop_w, uint32_t crop_h,
                        uint32_t dst_w, uint32_t dst_h,
                        uint8_t *dst_bgra, size_t dst_cap, char *err, size_t cap);

#endif
