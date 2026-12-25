// Shared MIS and local resampling of frozen primary reservoirs.
#import "pathtrace_internal.h"

#pragma GCC visibility push(hidden)

NSString *bs_trace_restir(void) {
    static const char k_msl[] = {
#embed "shaders/pathtrace_restir.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

#pragma GCC visibility pop
