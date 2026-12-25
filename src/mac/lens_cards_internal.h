// The canvas lock owns both the pending card frame and the texture caches.
#pragma once
#import "metal_shared.h"

enum { BS_CUT_WORDS = 8, BS_CARD_LIMIT = 12, BS_CARD_SOURCES = 32, BS_CARD_STRIDE = 29 };

typedef struct {
    NSString *source[BS_CARD_SOURCES];
    id<MTLTexture> image[BS_CARD_LIMIT][5];
    id<MTLTexture> flat;
    float cut[BS_CUT_WORDS];
    uint32_t count;
    float lens[4];
    float plane[BS_CARD_LIMIT][BS_CARD_STRIDE];
} BsCards;

NSString *bs_cards_msl(void);
bool bs_cards_prepare(BsCards *s, const float *p, uint64_t n, char *err, size_t cap);
bool bs_cut_encode(id<MTLCommandBuffer> cb, BsCards *s, id<MTLTexture> out, char *err, size_t cap);
bool bs_cards_encode(id<MTLCommandBuffer> cb, BsCards *s, id<MTLTexture> plate, char *err, size_t cap);
