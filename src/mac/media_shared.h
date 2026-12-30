// What bloodshot's ImageIO module shares with the avwriter files (image_mac.m): the image
// decoders' last-error message, the generation-checked handles of their slot table, and
// un-premultiplying a pixel.
//
// Internal to src/mac: the only `bloodshot_*` symbol behind it is `bloodshot_media_last_error`.

#ifndef BLOODSHOT_MEDIA_SHARED_H
#define BLOODSHOT_MEDIA_SHARED_H

#import <Foundation/Foundation.h>

#include <stdbool.h>
#include <stdint.h>

#include "err_shared.h"

// "`prefix`: description (failure reason, code=N)", or just `prefix` when `err` says nothing.
NSString *bs_ns_error_text(NSString *prefix, NSError *err);

// Sets the message `bloodshot_media_last_error` returns; "" clears it.
void bs_media_set_error(const char *msg);

// Reads validated PNG/JPEG dimensions from a GLB buffer view without decoding pixels.
bool bs_image_peek_embedded(const void *bytes, size_t length, size_t *w, size_t *h);

// Straight RGBA8 from a GLB buffer view. Caller frees the returned allocation.
uint8_t *bs_image_decode_embedded(const void *bytes, size_t length, size_t *w, size_t *h);

// A handle is a slot's index + 1 in its low byte and the slot's generation above it, so a closed
// or recycled handle never matches, and 0 is never a handle.
static inline uint64_t bs_handle_make(uint32_t idx, uint64_t gen) {
    return (gen << 8) | (uint64_t)(idx + 1u);
}

static inline bool bs_handle_split(uint64_t h, uint32_t max_slots, uint32_t *out_idx, uint64_t *out_gen) {
    const uint64_t low = h & 0xFFuLL;
    const uint64_t gen = h >> 8;
    if (low == 0uLL || low > (uint64_t)max_slots || gen == 0uLL) return false;
    *out_idx = (uint32_t)(low - 1uLL);
    *out_gen = gen;
    return true;
}

// The generation a slot takes when it is handed out again (never 0).
static inline uint64_t bs_handle_next_gen(uint64_t gen) {
    return gen + 1uLL == 0uLL ? 1uLL : gen + 1uLL;
}

// One premultiplied 8-bit channel `c` back to straight alpha `a` (a > 0), rounded and clamped.
static inline uint8_t bs_unpremul_u8(uint8_t c, uint8_t a) {
    const uint32_t v = ((uint32_t)c * 255u + ((uint32_t)a >> 1)) / (uint32_t)a;
    return (v > 255u) ? 255u : (uint8_t)v;
}

#endif