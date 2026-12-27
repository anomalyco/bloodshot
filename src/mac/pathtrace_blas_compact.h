#pragma once
// Hidden static-BLAS compaction entry points shared between pathtrace_blas_mac.m
// and GPU-generated static geometry caches (such as static Groom3D).
#import "pathtrace_internal.h"

#pragma GCC visibility push(hidden)

// True when a non-refittable static triangle BLAS falls inside the compaction
// size window and BLOODSHOT_NO_BLAS_CACHE is unset.
bool bs_trace_blas_wants_compact(id<MTLDevice> dev, id<MTLBuffer> vb, NSUInteger offset,
                                 NSUInteger n, id<MTLBuffer> ib, NSUInteger off,
                                 NSUInteger count);

// Builds a static triangle BLAS from already-populated GPU buffers (including
// MTLResourceStorageModePrivate). When eligible and cb is not yet enqueued,
// builds and compacts on standalone command buffers and sets *outReady = true;
// otherwise encodes an uncompacted build onto cb and sets *outReady = false.
BsAccel bs_trace_blas_static_compact(id<MTLCommandBuffer> cb, id<MTLBuffer> vb,
                                     NSUInteger offset, NSUInteger n, id<MTLBuffer> ib,
                                     NSUInteger off, NSUInteger count, bool *outReady,
                                     char *err, size_t cap);

#pragma GCC visibility pop
