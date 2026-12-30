// Immutable quasi-random tables, uploaded once per Metal device.
#import "pathtrace_internal.h"
#import "pathtrace_cache.h"
#include <dispatch/dispatch.h>
#include <string.h>
#include <stdlib.h>

#pragma GCC visibility push(hidden)

// Fifty-two Joe-Kuo 6 Sobol dimensions (verified against pbrt-v4 SobolMatrices32):
// dims 0..11 at offset 0 (4 camera + bounce 0 light & BSDF), followed by dims 12..51
// (5 independent bounces x 8 dims: 4 light NEE + 4 BSDF scatter/RR) in reversed digit order.
id<MTLBuffer> bs_trace_sobol(void) {
    static const uint32_t dirs[52][10] = {
        {0x80000000u,0x40000000u,0x20000000u,0x10000000u,0x8000000u,0x4000000u,0x2000000u,0x1000000u,0x800000u,0x400000u},
        {0x80000000u,0xc0000000u,0xa0000000u,0xf0000000u,0x88000000u,0xcc000000u,0xaa000000u,0xff000000u,0x80800000u,0xc0c00000u},
        {0x80000000u,0xc0000000u,0x60000000u,0x90000000u,0xe8000000u,0x5c000000u,0x8e000000u,0xc5000000u,0x68800000u,0x9cc00000u},
        {0x80000000u,0xc0000000u,0x20000000u,0x50000000u,0xf8000000u,0x74000000u,0xa2000000u,0x93000000u,0xd8800000u,0x25400000u},
        {0x80000000u,0x40000000u,0x20000000u,0xb0000000u,0xf8000000u,0xdc000000u,0x7a000000u,0x9d000000u,0x5a800000u,0x2fc00000u},
        {0x80000000u,0x40000000u,0x60000000u,0x30000000u,0xc8000000u,0x24000000u,0x56000000u,0xfb000000u,0xe0800000u,0x70400000u},
        {0x80000000u,0xc0000000u,0xa0000000u,0xd0000000u,0x58000000u,0x94000000u,0x3e000000u,0xe3000000u,0xbe800000u,0x23c00000u},
        {0x80000000u,0x40000000u,0xa0000000u,0x50000000u,0x88000000u,0x24000000u,0x12000000u,0x2d000000u,0x76800000u,0x9e400000u},
        {0x80000000u,0x40000000u,0xa0000000u,0x50000000u,0x28000000u,0xd4000000u,0x6a000000u,0x71000000u,0x38800000u,0x58400000u},
        {0x80000000u,0x40000000u,0xe0000000u,0xb0000000u,0x98000000u,0x94000000u,0x8a000000u,0x5b000000u,0x33800000u,0xd9c00000u},
        {0x80000000u,0x40000000u,0xa0000000u,0x10000000u,0x8000000u,0x6c000000u,0x9e000000u,0x23000000u,0x57800000u,0xadc00000u},
        {0x80000000u,0x40000000u,0x20000000u,0x30000000u,0x58000000u,0xac000000u,0x96000000u,0x2b000000u,0xd4800000u,0x9400000u},
        {0x80000000u,0xc0000000u,0xa0000000u,0x50000000u,0xf8000000u,0x8c000000u,0xe2000000u,0x33000000u,0xf800000u,0x21400000u},
        {0x80000000u,0xc0000000u,0x60000000u,0x90000000u,0x38000000u,0xc4000000u,0x42000000u,0xa3000000u,0xf1800000u,0xaa400000u},
        {0x80000000u,0x40000000u,0x20000000u,0xf0000000u,0xa8000000u,0x54000000u,0x9a000000u,0x9d000000u,0x1e800000u,0x5cc00000u},
        {0x80000000u,0xc0000000u,0x20000000u,0xd0000000u,0xd8000000u,0xc4000000u,0x46000000u,0x85000000u,0xa5800000u,0x76c00000u},
        {0x80000000u,0x40000000u,0x20000000u,0xf0000000u,0x38000000u,0x14000000u,0xf6000000u,0x67000000u,0x8f800000u,0x50400000u},
        {0x80000000u,0xc0000000u,0x20000000u,0xf0000000u,0x68000000u,0x64000000u,0x36000000u,0x6d000000u,0x41800000u,0xe0400000u},
        {0x80000000u,0x40000000u,0xa0000000u,0x50000000u,0x98000000u,0xf4000000u,0xae000000u,0xbb000000u,0xe7800000u,0x95c00000u},
        {0x80000000u,0xc0000000u,0xe0000000u,0xb0000000u,0xb8000000u,0x3c000000u,0xce000000u,0x41000000u,0x21800000u,0x51c00000u},
        {0x80000000u,0xc0000000u,0xe0000000u,0xd0000000u,0x68000000u,0x3c000000u,0x8a000000u,0x51000000u,0xa9800000u,0xddc00000u},
        {0x80000000u,0x40000000u,0x60000000u,0xd0000000u,0x38000000u,0x8c000000u,0x7e000000u,0x71000000u,0xc8800000u,0x4c00000u},
        {0x80000000u,0xc0000000u,0xa0000000u,0x90000000u,0x8000000u,0x64000000u,0x6a000000u,0x89000000u,0xa5800000u,0xcb400000u},
        {0x80000000u,0xc0000000u,0x20000000u,0xd0000000u,0x48000000u,0x8c000000u,0xd6000000u,0x39000000u,0xd5800000u,0x32400000u},
        {0x80000000u,0xc0000000u,0x20000000u,0x50000000u,0xd8000000u,0xf4000000u,0x3e000000u,0x95000000u,0x8f800000u,0x3d400000u},
        {0x80000000u,0x40000000u,0xa0000000u,0xb0000000u,0x98000000u,0xa4000000u,0x7a000000u,0xd5000000u,0x2800000u,0x60400000u},
        {0x80000000u,0xc0000000u,0xa0000000u,0x30000000u,0x18000000u,0x34000000u,0x8a000000u,0x9d000000u,0x67800000u,0x82400000u},
        {0x80000000u,0x40000000u,0xe0000000u,0xd0000000u,0x8000000u,0x4c000000u,0x2000000u,0xb5000000u,0x36800000u,0xc2c00000u},
        {0x80000000u,0xc0000000u,0xe0000000u,0x50000000u,0x68000000u,0x4c000000u,0x76000000u,0xf7000000u,0x36800000u,0xd7400000u},
        {0x80000000u,0x40000000u,0x60000000u,0x90000000u,0xc8000000u,0x74000000u,0x52000000u,0x3000000u,0xeb800000u,0x6f400000u},
        {0x80000000u,0xc0000000u,0xa0000000u,0xd0000000u,0xb8000000u,0x4000000u,0x6e000000u,0x97000000u,0xf2800000u,0xedc00000u},
        {0x80000000u,0xc0000000u,0xe0000000u,0x30000000u,0x68000000u,0xec000000u,0x22000000u,0x2b000000u,0x36800000u,0x9d400000u},
        {0x80000000u,0xc0000000u,0x20000000u,0x30000000u,0x28000000u,0xd4000000u,0x8a000000u,0xff000000u,0x84800000u,0x73c00000u},
        {0x80000000u,0x40000000u,0xa0000000u,0x50000000u,0xb8000000u,0x84000000u,0x1a000000u,0xaf000000u,0xbd800000u,0xdfc00000u},
        {0x80000000u,0x40000000u,0xe0000000u,0x70000000u,0x8000000u,0xf4000000u,0xf6000000u,0x8b000000u,0xc9800000u,0x55400000u},
        {0x80000000u,0x40000000u,0xe0000000u,0x90000000u,0x68000000u,0xf4000000u,0x62000000u,0xdf000000u,0x79800000u,0xdd400000u},
        {0x80000000u,0xc0000000u,0x60000000u,0x50000000u,0x18000000u,0xdc000000u,0x42000000u,0x37000000u,0x20800000u,0xf1400000u},
        {0x80000000u,0xc0000000u,0x20000000u,0xf0000000u,0xf8000000u,0x34000000u,0x62000000u,0xf5000000u,0xa8800000u,0xfcc00000u},
        {0x80000000u,0xc0000000u,0xa0000000u,0xf0000000u,0xf8000000u,0xec000000u,0x7e000000u,0x61000000u,0x5c800000u,0xe6c00000u},
        {0x80000000u,0xc0000000u,0x20000000u,0xb0000000u,0x58000000u,0x2c000000u,0x9a000000u,0xf9000000u,0x3c800000u,0xb2c00000u},
        {0x80000000u,0xc0000000u,0x20000000u,0xb0000000u,0xd8000000u,0xac000000u,0x8e000000u,0x9000000u,0x9e800000u,0xa1c00000u},
        {0x80000000u,0x40000000u,0xe0000000u,0xf0000000u,0xa8000000u,0x2c000000u,0xa2000000u,0x2d000000u,0xda800000u,0xf9400000u},
        {0x80000000u,0xc0000000u,0xe0000000u,0x30000000u,0xc8000000u,0x7c000000u,0x82000000u,0x4f000000u,0xbe800000u,0xedc00000u},
        {0x80000000u,0xc0000000u,0x20000000u,0x10000000u,0x98000000u,0x2c000000u,0x6000000u,0xcd000000u,0x8a800000u,0x1bc00000u},
        {0x80000000u,0x40000000u,0xa0000000u,0x90000000u,0x98000000u,0x54000000u,0x3a000000u,0x9d000000u,0x7e800000u,0x7f400000u},
        {0x80000000u,0xc0000000u,0xe0000000u,0xb0000000u,0x8000000u,0x84000000u,0xb2000000u,0xb9000000u,0xbe800000u,0x4fc00000u},
        {0x80000000u,0xc0000000u,0x60000000u,0x30000000u,0x78000000u,0x24000000u,0x9e000000u,0x47000000u,0x67800000u,0xf7400000u},
        {0x80000000u,0xc0000000u,0xe0000000u,0xb0000000u,0x78000000u,0x9c000000u,0xee000000u,0x1b000000u,0xcb800000u,0xc3400000u},
        {0x80000000u,0x40000000u,0x60000000u,0x10000000u,0x58000000u,0x7c000000u,0xc2000000u,0xe1000000u,0xd800000u,0xd7c00000u},
        {0x80000000u,0x40000000u,0x20000000u,0x30000000u,0xb8000000u,0xac000000u,0x72000000u,0xb1000000u,0x3800000u,0xd2c00000u},
        {0x80000000u,0xc0000000u,0xe0000000u,0x70000000u,0x88000000u,0x44000000u,0x4a000000u,0x47000000u,0xdd800000u,0x42400000u},
        {0x80000000u,0xc0000000u,0x20000000u,0x50000000u,0xd8000000u,0xfc000000u,0xf6000000u,0xd5000000u,0xbf800000u,0x2c400000u}
    };
    uint32_t *table = calloc(1024u * 52u, sizeof(uint32_t));
    if (!table) return nil;
    for (unsigned d = 0; d < 52; ++d) {
        uint32_t v = 0;
        for (unsigned j = 1; j < 1024; ++j) {
            v ^= __builtin_bitreverse32(dirs[d][__builtin_ctz(j)]);
            if (d < 12) table[j * 12u + d] = v;
            else table[1024u * 12u + j * 40u + (d - 12u)] = v;
        }
    }
    id<MTLBuffer> buf = [bs_metal_device() newBufferWithBytes:table length:1024u * 52u * sizeof(uint32_t)
        options:MTLResourceStorageModeShared];
    free(table);
    return buf;
}

// Heitz-style scrambling keys. In a dyadic Sobol prefix, each stratum has
// one sample. Train each of the next eight error bits (the half-stratum
// step functions) against the screen filter. Swapping opposite signs leaves
// the histogram balanced. The cost of a swap uses F^T F, NOT F: F is the
// actual separable [1 4 6 4 1]/16 kernel. Periodic boundaries in both axes.
enum { Side=128, Area=Side*Side, Frames=64 };
static const int corr[5]={70,56,28,8,1};

static uint32_t mix32(uint32_t s) {
    s^=s>>16;
    s*=0x7feb352du;
    s^=s>>15;
    s*=0x846ca68bu;
    return s^(s>>16);
}

static void scatter(int *cost, int i, int sign) {
    for (int y=-4;y<=4;++y) {
        int row=((i/Side+y)&127)*Side;
        int w=sign*corr[abs(y)];
        for (int x=-4;x<=4;++x)
            cost[row+((i+x)&127)]+=w*corr[abs(x)];
    }
}

static void train_bit(uint8_t *plane, unsigned bit) {
    int cost[Area];
    uint32_t state=mix32(33+bit);
    memset(cost,0,sizeof(cost));
    // Reversible mixing on fourteen bits gives exactly half coverage.
    for (unsigned i=0;i<Area;++i) {
        unsigned u=(i*(state|1u)+(state>>16))&(Area-1);
        u^=u>>7;
        u=(u*0x2c1bu)&(Area-1);
        u^=u>>4;
        u=(u*0x179du)&(Area-1);
        uint8_t on=(uint8_t)((u^(u>>7))&1u);
        plane[i]=on;
        scatter(cost,(int)i,on ? 1 : -1);
    }
    for (unsigned k=0;k<Area*12;++k) {
        state=state*1664525u+1013904223u;
        int a=(int)((state>>2)&(Area-1)), b=(int)(state>>18);
        if (plane[a]==plane[b]) continue;
        int dx=abs((a&127)-(b&127)), dy=abs(a/Side-b/Side);
        dx=MIN(dx,Side-dx); dy=MIN(dy,Side-dy);
        int cross=(dx<=4 && dy<=4) ? corr[dx]*corr[dy] : 0;
        int sign=plane[a] ? 1 : -1;
        if (sign*(cost[a]-cost[b])<=2*(corr[0]*corr[0]-cross)) continue;
        plane[a]^=1u; plane[b]^=1u;
        scatter(cost,a,-2*sign);
        scatter(cost,b,2*sign);
    }
}

static void merge_bit(uint32_t *keys, const uint8_t *plane, unsigned bit) {
    const uint32_t flag=1u<<bit;
    for (unsigned i=0;i<Area;++i)
        if (plane[i]) keys[i]|=flag;
}

static void train(uint32_t *keys) {
    // Each bit plane uses an independent seed and cost grid; train all 32 in
    // parallel and merge sequentially so keys[] stays bit-exact.
    uint8_t *planes=malloc(32u*(size_t)Area);
    if (!planes) {
        uint8_t plane[Area];
        for (unsigned bit=0;bit<32;++bit) {
            train_bit(plane,bit);
            merge_bit(keys,plane,bit);
        }
        return;
    }
    dispatch_apply(32,DISPATCH_APPLY_AUTO,^(size_t bit) {
        train_bit(planes+bit*(size_t)Area,(unsigned)bit);
    });
    for (unsigned bit=0;bit<32;++bit)
        merge_bit(keys,planes+(size_t)bit*(size_t)Area,bit);
    free(planes);
}
static const char k_fast_msl[] = {
#embed "shaders/pathtrace_sampling_fast.metal.inc"
};
// Embedded as raw bytes (no path expansion) so edits to train(), mix32(),
// scatter(), corr[], Side/Frames, or the relax dispatch invalidate the cache.
static const uint8_t k_sampling_src[] = {
#embed "pathtrace_sampling_mac.m"
};
// Bump when the on-disk cache layout changes; generator source and Side/Frames
// are hashed into srcHash below.
static const uint64_t k_noise_cache_version = 1ull;

static uint64_t noise_source_hash(void) {
    const uint8_t sep = 0xffu;
    const uint32_t dims[2] = { (uint32_t)Side, (uint32_t)Frames };
    uint64_t h = bs_cache_fnv1a(bs_cache_fnv1a_init(), k_fast_msl, sizeof(k_fast_msl));
    h = bs_cache_fnv1a(h, &sep, 1);
    h = bs_cache_fnv1a(h, k_sampling_src, sizeof(k_sampling_src));
    h = bs_cache_fnv1a(h, &sep, 1);
    h = bs_cache_fnv1a(h, dims, sizeof(dims));
    return bs_cache_mix_os(h);
}

static NSString *fast_source(void) {
    static NSString *s;
    if (!s) s = bs_embed_msl(k_fast_msl, sizeof(k_fast_msl));
    return s;
}

static bool alloc_noise_textures(id<MTLDevice> device, id<MTLTexture> __strong *spatial,
                                 id<MTLTexture> __strong *volume) {
    *spatial=bs_metal_texture(MTLPixelFormatR32Uint,Side,Side,MTLTextureUsageShaderRead,1);
    MTLTextureDescriptor *d=[MTLTextureDescriptor new];
    d.textureType=MTLTextureType3D;
    d.pixelFormat=MTLPixelFormatRGBA8Unorm;
    d.width=d.height=Side;
    d.depth=Frames;
    d.mipmapLevelCount=1;
    d.storageMode=MTLStorageModePrivate;
    d.usage=MTLTextureUsageShaderRead;
    *volume=[device newTextureWithDescriptor:d];
    return *spatial && *volume;
}

bool bs_trace_noise(id<MTLTexture> __strong *keys, id<MTLTexture> __strong *mask, char *err, size_t cap) {
    if (*keys && *mask) return true;
    id<MTLDevice> device=bs_metal_device();
    const NSUInteger keyBytes=Area*4, maskBytes=Area*Frames*4, totalBytes=keyBytes+maskBytes;
    const bool useCache=device && bs_cache_available();
    const uint64_t srcHash=useCache ? noise_source_hash() : 0ull;
    id<MTLBuffer> staging=nil;
    if (useCache) {
        staging=[device newBufferWithLength:totalBytes options:MTLResourceStorageModeShared];
        if (staging && bs_cache_read("trace-noise",BS_CACHE_MAGIC_NOISE,k_noise_cache_version,
                                     device.registryID,srcHash,staging.contents,totalBytes)) {
            id<MTLTexture> spatial=nil, volume=nil;
            if (!alloc_noise_textures(device,&spatial,&volume)) {
                bs_err_set(err,cap,"Scene3D noise table allocation failed");
                return false;
            }
            id<MTLCommandBuffer> cb=[bs_metal_queue() commandBuffer];
            id<MTLBlitCommandEncoder> blit=bs_metal_blit(cb,"Scene3D noise upload",err,cap);
            if (!blit) return false;
            [blit copyFromBuffer:staging sourceOffset:0 sourceBytesPerRow:Side*4 sourceBytesPerImage:keyBytes
                      sourceSize:MTLSizeMake(Side,Side,1) toTexture:spatial destinationSlice:0 destinationLevel:0
               destinationOrigin:MTLOriginMake(0,0,0)];
            [blit copyFromBuffer:staging sourceOffset:keyBytes sourceBytesPerRow:Side*4 sourceBytesPerImage:keyBytes
                      sourceSize:MTLSizeMake(Side,Side,Frames) toTexture:volume destinationSlice:0 destinationLevel:0
               destinationOrigin:MTLOriginMake(0,0,0)];
            [blit endEncoding];
            if (!bs_metal_finish(cb,"Scene3D noise upload",err,cap)) return false;
            *keys=spatial; *mask=volume;
            return true;
        }
    }
    id<MTLComputePipelineState> pass=bs_metal_compile_pipeline(fast_source(),@"relax",err,cap);
    if (!pass) return false;
    const bool saveCache=useCache && staging!=nil;
    if (!staging) staging=[device newBufferWithLength:keyBytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> a=[device newBufferWithLength:maskBytes options:MTLResourceStorageModePrivate];
    id<MTLBuffer> b=[device newBufferWithLength:maskBytes options:MTLResourceStorageModePrivate];
    id<MTLTexture> spatial=nil, volume=nil;
    if (!staging || !a || !b || !alloc_noise_textures(device,&spatial,&volume)) {
        bs_err_set(err,cap,"Scene3D noise table allocation failed");
        return false;
    }
    memset(staging.contents,0,keyBytes);
    train(staging.contents);
    id<MTLCommandBuffer> cb=[bs_metal_queue() commandBuffer];
    id<MTLComputeCommandEncoder> ce=bs_metal_compute(cb,"Scene3D sampling volume",err,cap);
    if (!ce) return false;
    [ce setComputePipelineState:pass];
    for (uint32_t round=0;round<=32;++round) {
        [ce setBuffer:a offset:0 atIndex:0];
        [ce setBuffer:b offset:0 atIndex:1];
        [ce setBytes:&round length:sizeof(round) atIndex:2];
        [ce dispatchThreads:MTLSizeMake(Area*Frames,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
        id<MTLBuffer> tmp=b;
        b=a;
        a=tmp;
    }
    [ce endEncoding];
    id<MTLBlitCommandEncoder> blit=bs_metal_blit(cb,"Scene3D noise upload",err,cap);
    if (!blit) return false;
    [blit copyFromBuffer:staging sourceOffset:0 sourceBytesPerRow:Side*4 sourceBytesPerImage:keyBytes
              sourceSize:MTLSizeMake(Side,Side,1) toTexture:spatial destinationSlice:0 destinationLevel:0
       destinationOrigin:MTLOriginMake(0,0,0)];
    [blit copyFromBuffer:a sourceOffset:0 sourceBytesPerRow:Side*4 sourceBytesPerImage:keyBytes
              sourceSize:MTLSizeMake(Side,Side,Frames) toTexture:volume destinationSlice:0 destinationLevel:0
       destinationOrigin:MTLOriginMake(0,0,0)];
    if (saveCache)
        [blit copyFromBuffer:a sourceOffset:0 toBuffer:staging destinationOffset:keyBytes size:maskBytes];
    [blit endEncoding];
    if (!bs_metal_finish(cb,"Scene3D sampling volume",err,cap)) return false;
    if (saveCache)
        bs_cache_write("trace-noise",BS_CACHE_MAGIC_NOISE,k_noise_cache_version,
                       device.registryID,srcHash,staging.contents,totalBytes);
    *keys=spatial; *mask=volume;
    return true;
}
NSString *bs_trace_sampling(void) {
    static const char k_msl[] = {
#embed "shaders/pathtrace_sampling.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

#pragma GCC visibility pop
