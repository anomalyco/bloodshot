// Shadowed equiangular light shafts through world-space moving haze.
#import "pathtrace_internal.h"

#pragma GCC visibility push(hidden)

NSString *bs_trace_medium(void) {
    static const char k_msl[] = {
#embed "shaders/pathtrace_air_medium.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

NSString *bs_trace_air(void) {
    static const char k_msl[] = {
#embed "shaders/pathtrace_air.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

#pragma GCC visibility pop
