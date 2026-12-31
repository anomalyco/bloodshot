// Scale-aware ray origins, SIMD lane ballot, and tie-stable first-hit traversal.
#import "pathtrace_internal.h"

#pragma GCC visibility push(hidden)

NSString *bs_trace_winding(void) {
    static const char bytes[] = {
#embed "shaders/pathtrace_winding.metal.inc"
    };
    static NSString *s;
    if (!s) s = [NSString stringWithFormat:@"constant uint cull_backfaces_bit=%uu;\n%@",
                 (unsigned)BS_DRAW_CULL_BACKFACES, bs_embed_msl(bytes, sizeof(bytes))];
    return s;
}

NSString *bs_trace_ser(void) {
    static const char k_msl[] = {
#embed "shaders/pathtrace_ser.metal.inc"
    };
    static NSString *s;
    if (!s) s = [@[bs_trace_winding(), bs_embed_msl(k_msl, sizeof(k_msl))] componentsJoinedByString:@"\n"];
    return s;
}

#pragma GCC visibility pop
