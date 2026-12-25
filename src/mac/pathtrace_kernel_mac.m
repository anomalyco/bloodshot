// Pixel sampling, ordered statistics and film outputs for the path integrator.
#import "pathtrace_internal.h"

#pragma GCC visibility push(hidden)

NSString *bs_trace_kernel(void) {
    static const char adapt_bytes[] = {
#embed "shaders/pathtrace_adapt_shared.metal.inc"
    };
    static const char kernel_bytes[] = {
#embed "shaders/pathtrace_kernel.metal.inc"
    };
    static const char output_bytes[] = {
#embed "shaders/pathtrace_kernel_output.metal.inc"
    };
    static NSString *s;
    if (!s) {
        s = [@[
            bs_embed_msl(adapt_bytes, sizeof(adapt_bytes)),
            bs_embed_msl(kernel_bytes, sizeof(kernel_bytes)),
            bs_embed_msl(output_bytes, sizeof(output_bytes)),
        ] componentsJoinedByString:@""];
    }
    return s;
}

#pragma GCC visibility pop
