#import "metal_shared.h"
#import "plume_internal.h"
#pragma GCC visibility push(hidden)

NSString *bs_fire_fluid(void) {
    static const char k_msl[] = {
#embed "shaders/pathtrace_fluid_fire_fluid.metal.inc"
    };
    static NSString *s;
    if (!s) s = [@[bs_trace_finite_msl(), bs_embed_msl(k_msl, sizeof(k_msl))] componentsJoinedByString:@"\n"];
    return s;
}

#pragma GCC visibility pop
