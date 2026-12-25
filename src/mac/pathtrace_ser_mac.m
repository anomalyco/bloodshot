// Scale-aware ray origins, SIMD lane ballot, and tie-stable first-hit traversal.
#import "pathtrace_internal.h"

#pragma GCC visibility push(hidden)

NSString *bs_trace_ser(void) {
    static const char k_msl[] = {
#embed "shaders/pathtrace_ser.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

#pragma GCC visibility pop
