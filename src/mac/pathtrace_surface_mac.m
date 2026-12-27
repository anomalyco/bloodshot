// Surface frames, measured maps and anisotropic GGX / Hapke / Charlie lobes.
#import "pathtrace_internal.h"

#pragma GCC visibility push(hidden)

NSString *bs_trace_surface(void) {
    static const char frames_bytes[] = {
#embed "shaders/pathtrace_surface_frames.metal.inc"
    };
    NSString *frames = bs_embed_msl(frames_bytes, sizeof(frames_bytes));
    static const char cloth_bytes[] = {
#embed "shaders/pathtrace_cloth_microcyl.metal.inc"
    };
    NSString *cloth = bs_embed_msl(cloth_bytes, sizeof(cloth_bytes));
    static const char facet_bytes[] = {
#embed "shaders/pathtrace_surface_facet.metal.inc"
    };
    NSString *facet = bs_embed_msl(facet_bytes, sizeof(facet_bytes));
    static const char lobes_bytes[] = {
#embed "shaders/pathtrace_surface_lobes.metal.inc"
    };
    NSString *lobes = bs_embed_msl(lobes_bytes, sizeof(lobes_bytes));
    return [@[frames, cloth, bs_trace_procedural_noise(), facet, bs_trace_procedural(), lobes] componentsJoinedByString:@""];
}

#pragma GCC visibility pop
