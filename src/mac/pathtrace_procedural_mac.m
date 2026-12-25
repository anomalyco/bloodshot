// Procedural noise fields, regolith relief, material detail, weathering and waterlines.
#import "pathtrace_internal.h"

#pragma GCC visibility push(hidden)

NSString *bs_trace_procedural_noise(void) {
    static const char k_msl[] = {
#embed "shaders/pathtrace_procedural_noise.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

NSString *bs_trace_procedural(void) {
    static const char k_msl[] = {
#embed "shaders/pathtrace_procedural.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

#pragma GCC visibility pop
