#import "metal_shared.h"
#import "plume_internal.h"
#pragma GCC visibility push(hidden)

NSString *bs_fire_shading(void) {
    static const char k_msl[] = {
#embed "shaders/pathtrace_fire_shading.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

#pragma GCC visibility pop
