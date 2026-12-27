// Internal seam between pathtrace_history_mac.m (causal SVGF ring) and
// pathtrace_history_merge_mac.m (symmetric temporal-merge ring).
#pragma once

#import "pathtrace_internal.h"

#pragma GCC visibility push(hidden)

void bs_merge_forget(void);
id<MTLTexture> bs_history_texture(MTLPixelFormat format, NSUInteger w, NSUInteger h, NSUInteger count);
bool bs_history_prepare_guides(BsFeatures *f, uint32_t w, uint32_t h, char *err, size_t cap);
void bs_history_store_poses(const BsTrace *frame, NSUInteger slot, id<MTLBuffer> poses, id<MTLBuffer> cameras);
void bs_history_archive(id<MTLBlitCommandEncoder> enc, id<MTLTexture> src, id<MTLTexture> dst, NSUInteger slot);

#pragma GCC visibility pop
