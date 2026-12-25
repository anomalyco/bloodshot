// Optically thin stellar volumes and inertial sky for hardware-traced primary rays.
#import "pathtrace_internal.h"

#pragma GCC visibility push(hidden)

NSString *bs_trace_corona(void) {
    static const char k_msl[] = {
#embed "shaders/pathtrace_corona.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

#pragma GCC visibility pop
