#import "metal_shared.h"
// ShaderStamp's kernel `shader_stamp_pass`: the Metal source of the procedural stamps (KIND 1..5),
// compiled once by shader_mac.m, which owns the rect layout, the bounds and the dispatch. Its
// header documents each KIND's 16 floats; the InkWater kinds (6, 7) are shader_ink_mac.m's and this
// kernel skips them.
//
// Bytes are BGRA in memory: `uchar4(B, G, R, A)`.
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror

#import "canvas_internal.h"

// Past this line only a BLOODSHOT_EXPORT function is visible outside the linked image (err_shared.h).
#pragma GCC visibility push(hidden)

static NSString *bs_msl_shader_stamps_shader_local(void) {
    static const char k_msl[] = {
#embed "shaders/shader_stamps_local.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

// The shared prelude (metal_shared.m) once, in front of this pass's kernels, so the pipeline
// compiler sees one constant string per call and compiles it once.
NSString *bs_shader_stamp_msl(void) {
    static NSString *src = nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ src = [bs_metal_msl_common() stringByAppendingString:bs_msl_shader_stamps_shader_local()]; });
    return src;
}
