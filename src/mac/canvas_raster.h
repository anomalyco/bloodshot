// Exact draw keys for the native shutter. All accesses are under the canvas lock.
#ifndef BLOODSHOT_CANVAS_RASTER_H
#define BLOODSHOT_CANVAS_RASTER_H

#import "canvas_internal.h"
#import "../vendor/ui/mac/ui_abi.h"
#include <string.h>

typedef struct {
    uint8_t key[8192];
    size_t len;
    id<MTLTexture> tex;
} BsRaster;

// The sizes themselves are the first slice: identical bytes split differently are not a hit.
static inline size_t bs_raster_key(uint8_t *key, size_t capacity, bool first, const void **data,
                                   const size_t *sizes, unsigned parts) {
    size_t n = 0;
    for (unsigned i = 0; i < parts; i++) {
        if (!sizes[i]) continue;
        if (!data[i] || sizes[i] > capacity - n) return 0;
        if (first) memcpy(key + n, data[i], sizes[i]);
        else if (memcmp(key + n, data[i], sizes[i])) return 0;
        n += sizes[i];
    }
    return n;
}

// The project clear and first independent paint, after effects and LayerComp. An 8-bit canvas keeps
// it in its alternate buffer, which with no lens is idle until the final resolve; a float one has a
// texture for it.
typedef struct {
    uint8_t key[2048];
    size_t len;
    bool record;
    id<MTLCommandBuffer> draw;
} BsBackground;

static inline bool bs_background_copy(id<MTLCommandBuffer> cb, const BsCanvas *cv, bool restore) {
    char err[BS_ERR_CAP];
    id<MTLBlitCommandEncoder> blit = bs_metal_blit(cb, "shutter background", err, sizeof(err));
    if (!blit) return false;
    if (cv->deep) {
        [blit copyFromTexture:restore ? cv->film_background : cv->film toTexture:restore ? cv->film : cv->film_background];
    } else {
        const BsDualTex *src = restore ? &cv->alt : &cv->frame, *dst = restore ? &cv->frame : &cv->alt;
        [blit copyFromBuffer:src->buf sourceOffset:0 toBuffer:dst->buf destinationOffset:0
                       size:src->bpr * src->unorm.height];
    }
    [blit endEncoding];
    return true;
}

static inline bool bs_background_room(BsCanvas *cv) {
    if (!cv->width || !cv->height || (uint64_t)cv->width * cv->height > 3840u * 2160u) return false;
    if (cv->deep) return bs_canvas_texture_ensure(cv, &cv->film_background, BS_CANVAS_GROUP);
    const BsDualTex *frame = &cv->frame, *alt = &cv->alt;
    return frame->bpr == alt->bpr && frame->buf != alt->buf &&
        alt->unorm.width == frame->unorm.width && alt->unorm.height == frame->unorm.height;
}

static inline void bs_background_save(BsBackground *bg, id<MTLCommandBuffer> cb, const BsCanvas *cv) {
    if (!bg->record) return;
    bg->record = false;
    if (bs_background_copy(cb, cv, false)) bg->draw = cb;
    else bg->len = 0;
}

static inline bool bs_background_match(BsBackground *bg, id<MTLCommandBuffer> batch, id<MTLCommandBuffer> inflight,
                                       bool first, BsCanvas *cv, const QuadInst *base, uint64_t nb,
                                       const QuadInst *layer, uint64_t nq, const TriInst *tris, uint64_t nt,
                                       const float *params, uint64_t np, const ImageInst *images, uint64_t ni,
                                       const uint64_t *picture, uint64_t nk, const float *effects, uint64_t ne) {
    if (!first && (!bg->len || !bg->draw ||
        (bg->draw != batch && bg->draw != inflight && bg->draw.status != MTLCommandBufferStatusCompleted))) return false;
    if (np != BS_LY_COUNT || !nb || nb > 8 || nq > 8 || nt > 2 || ni > 1 || (!nq && !nt && !ni)) return false;
    if (nk != 3 || !picture || (ni && (!picture[0] || !picture[1]))) return false;
    if (!bs_fx_background_safe(effects, ne) || !bs_background_room(cv)) return false;

    const size_t sizes[8] = {sizeof(sizes), nb * sizeof(*base), nq * sizeof(*layer), nt * sizeof(*tris),
                             np * sizeof(*params), ni * sizeof(*images), nk * sizeof(*picture), ne * sizeof(*effects)};
    const void *data[] = {sizes, base, layer, tris, params, images, picture, effects};
    const size_t n = bs_raster_key(bg->key, sizeof(bg->key), first, data, sizes, 8);
    if (first) {
        bg->len = n;
        bg->record = n != 0;
        return false;
    }
    return n == bg->len;
}

// A single uploaded still or decoded movie picture (matte or paint, including
// inside isolated groups). Reuse the unfiltered raster only inside this
// exposure: placement, pin, effects and matte routing can all vary across taps.
enum { BS_STILL_SLOTS = 8, BS_STILL_BYTES = 32u << 20 };
typedef struct {
    ImageInst image;
    uint64_t picture[3];
    MTLRegion region;
    id<MTLTexture> tex;
    id<MTLCommandBuffer> draw;
} BsStillRaster;

typedef struct {
    uint64_t host;
    unsigned count;
    BsStillRaster slots[BS_STILL_SLOTS];
    BsStillRaster *record;
    MTLRegion coverage;  // nonempty iff only this batch_target rectangle may contain ink
} BsStillReplay;

static inline void bs_stills_reset(BsStillReplay *r, bool release) {
    if (release) {
        *r = (BsStillReplay){0};
        return;
    }
    for (unsigned i = 0; i < r->count; ++i)
        r->slots[i].draw = nil;
    r->count = 0;
    r->record = NULL;
    r->coverage = (MTLRegion){0};
}

// Other layers can leave masked, zero-sized slab nodes even in a single-image
// pass. Only accept ordinary empty rectangles with no fill, border or shadow.
static inline bool bs_still_only(const ImageInst *image, const QuadInst *q, uint64_t nq,
                                 const uint64_t *picture, uint64_t nk) {
    if (!image || !image->image || image->flags || nq > 32) return false;
    if (image->image & UI_IMAGE_EXTERNAL) {
        if (nk != 3 || !picture || !picture[0] || !picture[1]) return false;
    }
    for (uint64_t i = 0; i < nq; ++i, ++q) {
        if (q->kind || q->flags || q->rect[2] != 0 || q->rect[3] != 0 ||
            q->shadow[3] != 0 || q->second_ink[3] != 0) return false;
        for (unsigned j = 0; j < 4; ++j)
            if (q->fill[j] != 0) return false;
    }
    return true;
}

static inline ImageInst bs_still_key_image(const ImageInst *image, const uint64_t *picture, uint64_t out_pic[3]) {
    ImageInst key = *image;
    if (image->image & UI_IMAGE_EXTERNAL) {
        key.image = 0;
        memcpy(out_pic, picture, 3 * sizeof(uint64_t));
    } else {
        out_pic[0] = out_pic[1] = out_pic[2] = 0;
    }
    return key;
}

static inline void bs_still_arm(BsStillReplay *r, const ImageInst *image, const uint64_t *picture, uint32_t w, uint32_t h) {
    if (r->count >= BS_STILL_SLOTS) return;
    const float x = image->rect[0], y = image->rect[1], dx = image->rect[2], dy = image->rect[3];
    if (!isfinite(x) || !isfinite(y) || !isfinite(dx) || !isfinite(dy) || dx <= 0 || dy <= 0) return;
    const double x0 = fmax(0, floor(x) - 2), y0 = fmax(0, floor(y) - 2);
    const double x1 = fmin(w, ceil(x + dx) + 2), y1 = fmin(h, ceil(y + dy) + 2);
    if (x1 <= x0 || y1 <= y0) return;
    const MTLRegion roi = MTLRegionMake2D(x0, y0, x1 - x0, y1 - y0);
    NSUInteger used = 0;
    for (unsigned i = 0; i < r->count; ++i)
        used += r->slots[i].tex.allocatedSize;
    if (used + roi.size.width * roi.size.height * 4 > BS_STILL_BYTES) return;
    BsStillRaster *s = &r->slots[r->count];
    if (s->tex.width != roi.size.width || s->tex.height != roi.size.height) {
        s->tex = nil;
        s->tex = bs_metal_texture(bs_canvas_format(BS_CANVAS_UI), roi.size.width, roi.size.height, bs_canvas_usage(BS_CANVAS_UI), 1);
    }
    if (!s->tex) return;
    // Include alignment and any idle textures left over from larger mattes.
    for (unsigned i = r->count; i < BS_STILL_SLOTS; ++i) {
        BsStillRaster *slot = &r->slots[i];
        if (used + slot->tex.allocatedSize > BS_STILL_BYTES) slot->tex = nil;
        used += slot->tex.allocatedSize;
    }
    if (!s->tex) return;
    s->image = bs_still_key_image(image, picture, s->picture);
    s->region = roi;
    r->record = s;
    r->count++;
}

static inline void bs_still_save(BsStillReplay *r, id<MTLCommandBuffer> cb, id<MTLTexture> src) {
    BsStillRaster *s = r->record;
    r->record = NULL;
    if (!s || src.pixelFormat != s->tex.pixelFormat) return;
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    if (!blit) return;  // Optional snapshot: a miss falls back to the UI.
    [blit copyFromTexture:src sourceSlice:0 sourceLevel:0 sourceOrigin:s->region.origin sourceSize:s->region.size
                toTexture:s->tex destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
    [blit endEncoding];
    s->draw = cb;
}

static inline BsStillRaster *bs_still_lookup(BsStillReplay *r, const ImageInst *image, const uint64_t *picture) {
    uint64_t pic[3];
    const ImageInst key = bs_still_key_image(image, picture, pic);
    for (unsigned i = 0; i < r->count; ++i) {
        BsStillRaster *s = &r->slots[i];
        if (s->draw && s->draw.status == MTLCommandBufferStatusCompleted &&
            !memcmp(pic, s->picture, sizeof(pic)) &&
            !memcmp(&key, &s->image, sizeof(key))) return s;
    }
    return NULL;
}

// One bounded batch across a shutter (4x saves at most two 4K BGRA textures).
struct BsReplay {
    uint64_t owner;
    BsRaster base, layer;
    BsBackground background;
    BsStillReplay stills;
    BsLensCache lens;
    BsRaster *record;
    id<MTLCommandQueue> queue;
    id<MTLCommandBuffer> draw, batch, inflight;
    unsigned passes;
};

#endif
