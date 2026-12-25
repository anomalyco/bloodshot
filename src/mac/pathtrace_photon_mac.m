// Aperture-to-glass-to-receiver light tracing. Order-independent focus reconstruction.
#import "pathtrace_internal.h"

#pragma GCC visibility push(hidden)

NSString *bs_trace_photon(void) {
    static const char k_msl[] = {
#embed "shaders/pathtrace_photon.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

#pragma GCC visibility pop
