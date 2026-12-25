// World-space diffuse transport for opaque dielectric surfaces.
#import "pathtrace_internal.h"

#pragma GCC visibility push(hidden)

NSString *bs_trace_subsurface(void) {
    static const char k_msl[] = {
#embed "shaders/pathtrace_subsurface.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

#pragma GCC visibility pop
