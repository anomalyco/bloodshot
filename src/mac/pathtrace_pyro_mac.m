#import "pathtrace_internal.h"
#pragma GCC visibility push(hidden)

NSString *bs_trace_pyro(void) {
    static const char k_bspline[] = {
#embed "shaders/pathtrace_aether_bspline.metal.inc"
    };
    static const char k_msl[] = {
#embed "shaders/pathtrace_pyro.metal.inc"
    };
    static NSString *s;
    if (!s) s = [@[bs_embed_msl(k_bspline, sizeof(k_bspline)), bs_embed_msl(k_msl, sizeof(k_msl))] componentsJoinedByString:@"\n"];
    return s;
}

#pragma GCC visibility pop
