#import "pathtrace_internal.h"
#pragma GCC visibility push(hidden)

NSString *bs_trace_aether(void) {
    static const char phase_bytes[] = {
#embed "shaders/pathtrace_aether_trace_phase.metal.inc"
    };
    static const char track_bytes[] = {
#embed "shaders/pathtrace_aether_trace_track.metal.inc"
    };
    static const char coupled_bytes[] = {
#embed "shaders/pathtrace_aether_trace_coupled.metal.inc"
    };
    static const char multi_bytes[] = {
#embed "shaders/pathtrace_aether_trace_multi.metal.inc"
    };
    static const char segment_bytes[] = {
#embed "shaders/pathtrace_aether_trace_segment.metal.inc"
    };
    static NSString *s;
    if (!s) {
        s = [@[
            bs_embed_msl(phase_bytes, sizeof(phase_bytes)),
            bs_embed_msl(track_bytes, sizeof(track_bytes)),
            bs_embed_msl(coupled_bytes, sizeof(coupled_bytes)),
            bs_embed_msl(multi_bytes, sizeof(multi_bytes)),
            bs_embed_msl(segment_bytes, sizeof(segment_bytes)),
        ] componentsJoinedByString:@""];
    }
    return s;
}

#pragma GCC visibility pop
