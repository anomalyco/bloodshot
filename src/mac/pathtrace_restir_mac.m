// Shared MIS, local resampling of frozen primary reservoirs, and the same
// light connections from scattering events in a heterogeneous medium.
#import "pathtrace_internal.h"

#pragma GCC visibility push(hidden)

NSString *bs_trace_restir(void) {
    static const char k_msl[] = {
#embed "shaders/pathtrace_restir.metal.inc"
    };
    static const char k_medium[] = {
#embed "shaders/pathtrace_medium_direct.metal.inc"
    };
    static NSString *s;
    if (!s) s = [@[bs_embed_msl(k_msl, sizeof(k_msl)),bs_embed_msl(k_medium, sizeof(k_medium))] componentsJoinedByString:@"\n"];
    return s;
}

#pragma GCC visibility pop
