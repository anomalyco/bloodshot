// Internal seam between pathtrace_blas_mac.m (BLAS/TLAS builds and compaction)
// and pathtrace_blas_cache_mac.m (content-addressed SLRU BLAS cache and stats).
#pragma once

#import "pathtrace_internal.h"
#import <CommonCrypto/CommonDigest.h>
#include <stdint.h>

#pragma GCC visibility push(hidden)

enum { BsBlasCacheMinTris = 64 };
static const NSUInteger kBlasCacheMaxEntry = 32u << 20;

bool bs_blas_cache_disabled(void);
bool bs_blas_cache_digest(id<MTLBuffer> vb, NSUInteger offset, NSUInteger n,
                          id<MTLBuffer> ib, NSUInteger off, NSUInteger count,
                          bool pair, uint32_t usage, uint8_t out[CC_SHA256_DIGEST_LENGTH]);
BsAccel bs_blas_cache_lookup(id<MTLDevice> dev, id<MTLCommandBuffer> cb,
                             const uint8_t digest[CC_SHA256_DIGEST_LENGTH],
                             NSUInteger n, NSUInteger count, bool pair, uint32_t usage);
void bs_blas_cache_store(id<MTLDevice> dev, id<MTLCommandBuffer> cb,
                         const uint8_t digest[CC_SHA256_DIGEST_LENGTH],
                         NSUInteger n, NSUInteger count, bool pair, uint32_t usage,
                         BsAccel accel, NSUInteger accelBytes);
void bs_blas_cache_record_compact(uint64_t beforeBytes, uint64_t afterBytes);
void bs_blas_cache_stats(uint64_t out5[5], uint64_t *cmpCount,
                         uint64_t *cmpBefore, uint64_t *cmpAfter);

#pragma GCC visibility pop
