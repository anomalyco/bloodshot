// Per-exposure diffuse transport in a world-space lattice of ambient cubes.
#import "pathtrace_internal.h"

#pragma GCC visibility push(hidden)

NSString *bs_trace_probes(void) {
    static const char k_msl[] = {
#embed "shaders/pathtrace_probes.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

#pragma GCC visibility pop
