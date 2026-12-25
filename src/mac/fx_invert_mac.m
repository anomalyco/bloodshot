#import "fx_internal.h"

#pragma GCC visibility push(hidden)

static NSString *const kInvert = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"kernel void fx_invert(texture2d<float, access::read> src [[texture(0)]],\n"
"                      texture2d<float, access::write> dst [[texture(1)]],\n"
"                      uint2 q [[thread_position_in_grid]]) {\n"
"    float4 c = src.read(q);\n"
"    dst.write(float4(max(c.a - c.rgb, 0.0f), c.a), q);\n"
"}\n";

bool bs_fx_invert(BsFx *fx, const float *p) {
    (void)p;
    static id<MTLComputePipelineState> pipeline;
    return bs_fx_pass(fx, &pipeline, kInvert, @"fx_invert", NULL, 0, fx->src.width, fx->src.height);
}
