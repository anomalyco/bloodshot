// Barycentric motion, finite-history variance and clamped reprojection.
#import "pathtrace_internal.h"

#pragma GCC visibility push(hidden)

NSString *bs_trace_svgf(void) {
    static const char k_msl[] = {
#embed "shaders/pathtrace_svgf.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

#pragma GCC visibility pop
