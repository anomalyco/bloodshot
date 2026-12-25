// Linear-light measurement fixtures. Compiled on demand only by GPU tests.
#import "pathtrace_internal.h"
#include <math.h>

#pragma GCC visibility push(hidden)

static NSString *measurements(void) {
    static const char k_msl[] = {
#embed "shaders/pathtrace_chart_measurements.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

bool bs_trace_chart(const float *p,uint64_t np,float *out,uint64_t n,char *err,size_t cap) {
    if (!p || np!=BsCameraFloats || !out || !n || n%8 || n>8*65536u) {
        bs_err_set(err,cap,"invalid transport chart size");
        return false;
    }
    static id<MTLComputePipelineState> chart;
    if (!chart) {
        NSString *source=[bs_trace_msl(false) stringByAppendingString:measurements()];
        chart=bs_metal_compile_pipeline(source,@"measure_transport",err,cap);
    }
    if (!chart) return false;
    MTLTextureDescriptor *d=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Float
                                                                           width:32 height:32 mipmapped:NO];
    d.textureType=MTLTextureType2DArray;
    d.arrayLength=1;
    d.storageMode=MTLStorageModeShared;
    d.usage=MTLTextureUsageShaderRead;
    id<MTLTexture> bars=[bs_metal_device() newTextureWithDescriptor:d];
    id<MTLBuffer> values=[bs_metal_device() newBufferWithLength:n*sizeof(float) options:MTLResourceStorageModeShared];
    if (!bars || !values) {
        bs_err_set(err,cap,"transport chart allocation failed");
        return false;
    }
    __fp16 pixels[32][32];
    for (int j=0;j<32;++j)
        for (int i=0;i<32;++i)
        pixels[j][i]=.5+.47*cos(M_PI*.25*i)*cos(M_PI*.25*j);
    [bars replaceRegion:MTLRegionMake2D(0,0,32,32) mipmapLevel:0 slice:0 withBytes:pixels
            bytesPerRow:sizeof(pixels[0]) bytesPerImage:sizeof(pixels)];
    id<MTLCommandBuffer> cb=[bs_metal_queue() commandBuffer];
    id<MTLComputeCommandEncoder> ce=bs_metal_compute(cb,"Scene3D transport chart",err,cap);
    if (!ce) return false;
    [ce setComputePipelineState:chart];
    [ce setTexture:bars atIndex:0];
    [ce setBytes:p length:np*sizeof(float) atIndex:0];
    [ce setBuffer:values offset:0 atIndex:1];
    [ce dispatchThreads:MTLSizeMake(n/8,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
    [ce endEncoding];
    if (!bs_metal_finish(cb,"Scene3D transport chart",err,cap)) return false;
    memcpy(out,values.contents,n*sizeof(float));
    return true;
}
#pragma GCC visibility pop
