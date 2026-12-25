// Absorbing OpenPBR slab and spectral interference at its outer interface.
#import "pathtrace_internal.h"

#pragma GCC visibility push(hidden)

NSString *bs_trace_openpbr(void) {
    static const char k_msl[] = {
#embed "shaders/pathtrace_openpbr.metal.inc"
    };
    static const char k_fuzz[] = {
#embed "shaders/pathtrace_fuzz.metal.inc"
    };
    static NSString *s;
    if (!s) s = [@[bs_embed_msl(k_msl, sizeof(k_msl)),
                   bs_embed_msl(k_fuzz, sizeof(k_fuzz))] componentsJoinedByString:@"\n"];
    return s;
}

#pragma GCC visibility pop
