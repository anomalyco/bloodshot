// Shared stable (cell, original index) sort for APIC and surface gathers.
// The caller binds the keys, scratch, histogram and zeroed ranges at 6..9.
// The sort leaves the ordered pairs at 6 and overwrites uniforms at 4.
#pragma once

#import "metal_shared.h"

static inline void bs_liquid_sort(id<MTLComputeCommandEncoder> ce,
                                  id<MTLComputePipelineState> const __strong *stages,
                                  id<MTLBuffer> __strong *pairs, id<MTLBuffer> __strong *scratch,
                                  uint32_t count, uint32_t limit) {
    const uint32_t groups = (count + 255) / 256;
    const MTLSize threads = MTLSizeMake(256, 1, 1);
    for (uint32_t shift = 0; shift < 32 && ((limit - 1) >> shift); shift += 8) {
        const uint32_t params[] = {count, shift, groups, limit};
        [ce setBytes:params length:sizeof params atIndex:4];
        for (int k = 0; k < 3; ++k) {
            [ce setComputePipelineState:stages[k]];
            [ce dispatchThreadgroups:MTLSizeMake(k == 1 ? 1 : groups, 1, 1) threadsPerThreadgroup:threads];
        }
        id<MTLBuffer> temp = *pairs;
        *pairs = *scratch;
        *scratch = temp;
        [ce setBuffer:*pairs offset:0 atIndex:6];
        [ce setBuffer:*scratch offset:0 atIndex:7];
    }
    [ce setComputePipelineState:stages[3]];
    [ce dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:threads];
}
