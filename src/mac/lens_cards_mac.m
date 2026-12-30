// LensCards: a bounded cache of plates and their own premultiplied aperture
// images. The key is the actual source file(s) and development settings.
// Time, camera pose, sampling order and shutter position are not cache state.
#import "lens_cards_internal.h"
#import "media_shared.h"
#import <simd/simd.h>
#include <math.h>
#include <sys/stat.h>

#pragma GCC visibility push(hidden)

enum { Levels = 7, DiscLevels = 6, Pad = 160, MaxTaps = 128 };

typedef struct {
    struct stat file;
    id<MTLTexture> image;
} Photo;

typedef struct {
    id<MTLTexture> sharp, disc;
    id<MTLTexture> sharp_mip[Levels], disc_mip[DiscLevels];
    id<MTLTexture> input[5];
    float crop[8], light[5];
    bool developed, defocused;
} Stock;

typedef struct {
    simd_float4 pin, matte, light, image;
    float feather;
} Development;
typedef struct { simd_float4 dx, dy, origin, image, lens, grade; } Gate;
typedef struct {
    simd_float4 taps[MaxTaps];
    uint32_t count;
} Pupil;

static Photo files[BS_CARD_SOURCES];
static Stock stocks[BS_CARD_SOURCES];
static Pupil pupils[2];
static id<MTLSamplerState> aniso;
static id<MTLComputePipelineState> develop, reduce, aperture, photograph;

static bool fail(char *err, size_t cap, const char *why) {
    bs_err_set(err, cap, why);
    return false;
}

// Integrate a circular aperture in horizontal chords. Adjacent texels in
// each chord become one exact bilinear pair; fractional endpoint coverage
// comes from 32 evenly spaced subrows. A constant stays exactly constant.
static void pupil(Pupil *p, int r) {
    p->count = 0;
    double total = 0;
    for (int y = -r; y < r; ++y) {
        double row[16] = {0};
        for (int i = 0; i < 32; ++i) {
            double v = y + (i + .5)/32;
            double half = sqrt(r*r-v*v);
            for (int x = -r; x < r; ++x)
                row[x+r] += fmax(0, fmin(x+1, half)-fmax(x, -half));
        }
        for (int x = -r; x < r; x += 2) {
            double a = row[x+r], b = row[x+1+r], weight = a+b;
            if (!weight) continue;
            p->taps[p->count++] = (simd_float4){x+.5+b/weight, y+.5, weight, 0};
            total += weight;
        }
    }
    for (uint32_t i=0; i<p->count; ++i)
        p->taps[i].z /= total;
}

static bool setup(char *err, size_t cap) {
    if (aniso) return true;
    NSString *msl = bs_cards_msl();
    develop = bs_metal_compile_pipeline(msl, @"develop", err, cap);
    if (!develop) return false;
    reduce = bs_metal_compile_pipeline(msl, @"reduce_card", err, cap);
    if (!reduce) return false;
    aperture = bs_metal_compile_pipeline(msl, @"aperture_card", err, cap);
    if (!aperture) return false;
    photograph = bs_metal_compile_pipeline(msl, @"photograph", err, cap);
    if (!photograph) return false;
    for (int i=0; i<2; ++i)
        pupil(&pupils[i], 4<<i);
    MTLSamplerDescriptor *d = [MTLSamplerDescriptor new];
    d.minFilter = d.magFilter = MTLSamplerMinMagFilterLinear;
    d.mipFilter = MTLSamplerMipFilterLinear;
    d.sAddressMode = d.tAddressMode = MTLSamplerAddressModeClampToZero;
    d.maxAnisotropy = 16;
    aniso = [bs_metal_device() newSamplerStateWithDescriptor:d];
    return aniso || fail(err, cap, "lens card anisotropic sampler unavailable");
}

// The PNG sequences share hard-linked empty handles and held app states.
// Keep just the last decoded object per source, including across subframes.
static id<MTLTexture> load(Photo *last, NSString *name) {
    struct stat st;
    if (stat(name.fileSystemRepresentation, &st) != 0 || !S_ISREG(st.st_mode)) return nil;
    if (last->image && last->file.st_dev == st.st_dev && last->file.st_ino == st.st_ino &&
        last->file.st_size == st.st_size && last->file.st_mtimespec.tv_sec == st.st_mtimespec.tv_sec &&
        last->file.st_mtimespec.tv_nsec == st.st_mtimespec.tv_nsec) return last->image;
    NSData *bytes = [NSData dataWithContentsOfFile:name options:NSDataReadingMappedIfSafe error:nil];
    size_t width, height;
    uint8_t *rgba = bytes ? bs_image_decode_embedded(bytes.bytes, bytes.length, &width, &height) : NULL;
    if (!rgba) return nil;
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm_sRGB
                                                                                  width:width height:height mipmapped:NO];
    d.storageMode = MTLStorageModeShared;
    d.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> image = [bs_metal_device() newTextureWithDescriptor:d];
    [image replaceRegion:MTLRegionMake2D(0,0,width,height) mipmapLevel:0 withBytes:rgba bytesPerRow:4*width];
    free(rgba);
    last->file = st;
    last->image = image;
    return image;
}

static float binding(const float *v, int i) { return i ? v[19+i] : v[0]; }

static NSString *path(NSString *source, uint32_t frame) {
    if ([source.pathExtension.lowercaseString isEqualToString:@"png"]) return source;
    return [source stringByAppendingPathComponent:[NSString stringWithFormat:@"%06u.png",frame]];
}

// A flat cut carries one original exposure. No optical stack or film
// transform touches it. A unit crop reads the actual texels, including
// single-pixel controls and the antialiased contour of the pointer.
typedef struct {
    simd_float2 origin;
    float step, opacity, matte;
} Crop;

static bool prepare_cut(BsCards *s, const float *p, char *err, size_t cap) {
    for (int i=0;i<BS_CUT_WORDS;++i)
        if (!isfinite(p[i])) return fail(err,cap,"non-finite exposure");
    if (p[0]<1 || p[0]>BS_CARD_SOURCES || p[0]!=floorf(p[0]) ||
        p[1]<0 || p[1]>999999 || p[1]!=floorf(p[1]) || p[2]<0 || p[2]>1 ||
        p[5]<=0 || p[5]>1 || p[6]<0 || p[7]<0 || p[7]>1)
        return fail(err,cap,"invalid frame or crop");
    int i=(int)p[0]-1;
    if (!s->source[i]) return fail(err,cap,"missing exposure source");
    NSString *name=path(s->source[i],(uint32_t)p[1]);
    id<MTLTexture> flat=load(&files[i],name);
    if (!flat) {
        snprintf(err,cap,"cannot decode exposure: %s",name.UTF8String);
        return false;
    }
    for (uint32_t k=0;k<s->count;++k)
        for (int j=0;j<5;++j)
            s->image[k][j]=nil;
    s->count=0;
    s->flat=flat;
    memcpy(s->cut,p,sizeof(s->cut));
    return true;
}

static bool scan(id<MTLCommandBuffer> cb, id<MTLComputePipelineState> pipe,
                 id<MTLTexture> src, id<MTLTexture> dst, Crop c, char *err, size_t cap) {
    if (!pipe) return false;
    id<MTLComputeCommandEncoder> ce=bs_metal_compute(cb,"screen crop",err,cap);
    if (!ce) return false;
    [ce setComputePipelineState:pipe];
    [ce setTexture:src atIndex:0];
    [ce setTexture:dst atIndex:1];
    [ce setBytes:&c length:sizeof(c) atIndex:0];
    return bs_metal_dispatch(ce,dst.width,dst.height);
}

bool bs_cut_encode(id<MTLCommandBuffer> cb, BsCards *s, id<MTLTexture> out, char *err, size_t cap) {
    static id<MTLTexture> rows;
    static id<MTLComputePipelineState> native, horizontal, vertical;
    const float *p=s->cut;
    const simd_float2 frame={(float)s->flat.width,(float)s->flat.height}, canvas={(float)out.width,(float)out.height};
    const bool inset=p[6]>0;
    const float step=inset ? frame.x/(p[6]*canvas.y) : p[5]*frame.x/canvas.x;
    const simd_float2 centre={p[3]*frame.x,p[4]*frame.y};
    const simd_float2 origin=centre-.5f*canvas*step;
    if (!(step>=1.f && step<=16.f)) return fail(err,cap,"screen crop would upscale or exceed 16:1");
    if (!inset && (simd_any(origin<-.001f) || simd_any(origin+canvas*step>frame+.001f)))
        return fail(err,cap,"screen crop exceeds the capture");
    const float grey=p[7]<=.04045f?p[7]/12.92f:powf((p[7]+.055f)/1.055f,2.4f);
    const Crop c={origin,step,p[2],inset?grey:-1.f};
    if (!inset && step==1.f && origin.x==floorf(origin.x) && origin.y==floorf(origin.y)) {
        if (!native) native=bs_metal_compile_pipeline(bs_cards_msl(),@"cut_native",err,cap);
        return scan(cb,native,s->flat,out,c,err,cap);
    }
    if (!horizontal) horizontal=bs_metal_compile_pipeline(bs_cards_msl(),@"cut_horizontal",err,cap);
    if (!horizontal) return false;
    if (!vertical) vertical=bs_metal_compile_pipeline(bs_cards_msl(),@"cut_vertical",err,cap);
    if (!vertical) return false;
    if (!rows || rows.width!=out.width || rows.height!=s->flat.height)
        rows=bs_metal_texture(MTLPixelFormatRGBA16Float,out.width,s->flat.height,
            MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite,1);
    if (!rows) return fail(err,cap,"cannot allocate screen crop rows");
    return scan(cb,horizontal,s->flat,rows,c,err,cap) && scan(cb,vertical,rows,out,c,err,cap);
}

bool bs_cards_prepare(BsCards *s, const float *p, uint64_t n, char *err, size_t cap) {
    if (p && n==BS_CUT_WORDS) return prepare_cut(s,p,err,cap);
    if (!p || n < 4+BS_CARD_STRIDE || n > 4+BS_CARD_STRIDE*BS_CARD_LIMIT || (n-4)%BS_CARD_STRIDE)
        return fail(err, cap, "invalid lens card packet");
    for (uint64_t i=0; i<n; ++i)
        if (!isfinite(p[i])) return fail(err, cap, "non-finite card lens or transform");
    if (p[0] <= 0 || p[1] <= 0 || p[2] < 0 || p[3] < 0 || p[3] >= 1)
        return fail(err, cap, "invalid focus, focal length or aperture");
    uint32_t count = (uint32_t)(n-4)/BS_CARD_STRIDE;
    uint32_t active = 0;
    for (uint32_t k=0; k<count; ++k) {
        const float *v = p + 4 + (uint64_t)k * BS_CARD_STRIDE;
        if (v[1] < 0 || v[1] > 999999 || v[1] != floorf(v[1]) || v[6] <= 0 || v[7] <= 0)
            return fail(err, cap, "invalid lens card depth, scale or source frame");
        for (int j=0; j<5; ++j) {
            float id = binding(v,j);
            if (j && !id) continue;
            if (id < 1 || id > BS_CARD_SOURCES || id != floorf(id) || !s->source[(int)id-1])
                return fail(err, cap, "unbound lens card source");
            active |= 1u << ((unsigned)id-1);
        }
    }
    if (!setup(err,cap)) return false;
    typedef struct { id<MTLTexture> image[BS_CARD_LIMIT][5]; } StagedImages;
    StagedImages staged = {};
    StagedImages *dst = &staged;
    // Each job has exclusive access to one source and its cache. No decode
    // can outlive this frame or land after a random-access seek.
    dispatch_apply(BS_CARD_SOURCES, DISPATCH_APPLY_AUTO, ^(size_t slot) {
        if (!(active & (1u << slot))) return;
        @autoreleasepool {
            for (uint32_t k=0; k<count; ++k) {
                const float *v = p + 4 + (uint64_t)k * BS_CARD_STRIDE;
                for (int j=0; j<5; ++j) if (binding(v,j) == (float)(slot+1)) {
                    NSString *name = path(s->source[slot], (uint32_t)v[1]);
                    dst->image[k][j] = load(&files[slot],name);
                }
            }
        }
    });
    for (uint32_t k=0; k<count; ++k) {
        const float *v = p + 4 + (uint64_t)k * BS_CARD_STRIDE;
        for (int j=0; j<5; ++j) if (binding(v,j)) {
            id<MTLTexture> t = staged.image[k][j];
            if (!t) {
                NSString *name = path(s->source[(int)binding(v,j)-1], (uint32_t)v[1]);
                snprintf(err, cap, "cannot read lens card PNG: %s", name.UTF8String);
                return false;
            }
            if (t.width != staged.image[k][0].width || t.height != staged.image[k][0].height)
                return fail(err, cap, "lens card alpha passes must match the plate dimensions");
        }
    }
    memcpy(s->lens,p,4*sizeof(float));
    memcpy(s->plane,p+4,(n-4)*sizeof(float));
    for (uint32_t k=0; k<BS_CARD_LIMIT; ++k)
        for (int j=0; j<5; ++j)
            s->image[k][j] = k < count ? staged.image[k][j] : nil;
    s->flat = nil;
    s->count = count;
    return true;
}

static id<MTLTexture> mip_cached(id<MTLTexture> t, id<MTLTexture> __strong *slot, NSUInteger index) {
    if (!*slot) {
        *slot = [t newTextureViewWithPixelFormat:t.pixelFormat textureType:MTLTextureType2D
                                         levels:NSMakeRange(index,1) slices:NSMakeRange(0,1)];
    }
    return *slot;
}

static bool filter(id<MTLComputeCommandEncoder> ce, id<MTLTexture> src, id<MTLTexture> dst,
                   const Pupil *disc, char *err, size_t cap) {
    if (!src || !dst) return fail(err, cap, "lens card mip allocation failed");
    [ce setComputePipelineState:disc ? aperture : reduce];
    [ce setTexture:src atIndex:0];
    [ce setTexture:dst atIndex:1];
    if (disc) {
        [ce setBytes:disc->taps length:disc->count*sizeof(simd_float4) atIndex:0];
        [ce setBytes:&disc->count length:sizeof(uint32_t) atIndex:1];
    }
    [ce dispatchThreads:MTLSizeMake(dst.width,dst.height,1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];
    return true;
}

static bool expose(id<MTLComputeCommandEncoder> ce, Stock *stock, const BsCards *s, uint32_t k,
                   Gate *g, char *err, size_t cap) {
    const float *v = s->plane[k];
    id<MTLTexture> base = s->image[k][0];
    uint32_t w = (uint32_t)base.width, h = (uint32_t)base.height;
    // Round the *transparent gutter*, never stretch an odd-sized image.
    const uint32_t multiple = 1u << Levels;
    uint32_t W = (w+2*Pad+multiple-1) & ~(multiple-1);
    uint32_t H = (h+2*Pad+multiple-1) & ~(multiple-1);
    simd_float4 pin = {v[12]<0 ? .5f*w : v[12], v[13]<0 ? .5f*h : v[13], v[14], v[15]};
    g->image = (simd_float4){pin.x+Pad, pin.y+Pad, 1.f/W, 1.f/H};
    bool hit = stock->developed && !memcmp(stock->crop,v+12,sizeof(stock->crop)) &&
               !memcmp(stock->light,v+24,sizeof(stock->light));
    for (int i=0; i<5; ++i)
        hit = hit && stock->input[i] == s->image[k][i];
    const MTLTextureUsage rw = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    if (!hit) {
        stock->developed = stock->defocused = false;
        if (!stock->sharp || stock->sharp.width != W || stock->sharp.height != H) {
            stock->sharp = bs_metal_texture(MTLPixelFormatRGBA16Float,W,H,rw,Levels);
            for (int i=0; i<Levels; ++i) stock->sharp_mip[i] = nil;
            stock->disc = nil;
            for (int i=0; i<DiscLevels; ++i) stock->disc_mip[i] = nil;
        }
        if (!stock->sharp) return fail(err, cap, "failed allocating lens card");
        Development dev = {.pin=pin, .image={w,h,Pad,Pad}, .feather=v[28]};
        memcpy(&dev.matte,v+16,4*sizeof(float));
        for (int i=0; i<4; ++i)
            dev.light[i] = s->image[k][i+1] ? v[24+i] : 0;
        id<MTLTexture> prev = mip_cached(stock->sharp,&stock->sharp_mip[0],0);
        if (!prev) return fail(err, cap, "failed allocating card base");
        [ce setComputePipelineState:develop];
        for (int i=0; i<5; ++i) {
            stock->input[i] = s->image[k][i];
            [ce setTexture:stock->input[i] ?: base atIndex:i];
        }
        [ce setTexture:prev atIndex:5];
        [ce setBytes:&dev length:sizeof(dev) atIndex:0];
        [ce dispatchThreads:MTLSizeMake(W,H,1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];
        for (int i=1; i<Levels; ++i) {
            // Barrier between aliased mip-level texture views of stock->sharp.
            [ce memoryBarrierWithScope:MTLBarrierScopeTextures];
            id<MTLTexture> next = mip_cached(stock->sharp,&stock->sharp_mip[i],i);
            if (!filter(ce,prev,next,NULL,err,cap)) return false;
            prev = next;
        }
        [ce memoryBarrierWithScope:MTLBarrierScopeTextures];
        memcpy(stock->crop,v+12,sizeof(stock->crop));
        memcpy(stock->light,v+24,sizeof(stock->light));
        stock->developed = true;
    }
    if (!stock->defocused && g->lens.y > 0 && (g->lens.w < 1 || g->lens.x != g->grade.x)) {
        if (!stock->disc) stock->disc = bs_metal_texture(MTLPixelFormatRGBA16Float,W,H,rw,DiscLevels);
        if (!stock->disc) return fail(err, cap, "failed allocating lens card aperture pyramid");
        // Keep at least eight texels across the pupil diameter. A two-
        // texel pupil would look like the sampler's bilinear footprint.
        for (int i=0; i<DiscLevels; ++i) {
            int kernel = i ? 1 : 0;
            if (!filter(ce,mip_cached(stock->sharp,&stock->sharp_mip[i-kernel],i-kernel),
                        mip_cached(stock->disc,&stock->disc_mip[i],i),&pupils[kernel],err,cap)) return false;
        }
        [ce memoryBarrierWithScope:MTLBarrierScopeTextures];
        stock->defocused = true;
    }
    return true;
}

// The denominator of H is eye-space z, so the inverse also supplies 1/z
// for thin-lens focus. No interpolated triangle seams or finite differences.
static bool project(Gate *g, const float *lens, const float *v, float width, float height) {
    const float rad = M_PI/180;
    float sy = sinf(v[8]*rad), cy = cosf(v[8]*rad);
    float sp = sinf(v[9]*rad), cp = cosf(v[9]*rad);
    float sr = sinf(v[10]*rad), cr = cosf(v[10]*rad);
    simd_float3 right = {cy*cr,cy*sr,-sy/lens[0]};
    simd_float3 down = {sy*sp*cr-cp*sr,sy*sp*sr+cp*cr,cy*sp/lens[0]};
    simd_float3 centre = {v[4]-960,v[5]-540,1};
    simd_float3x3 h = simd_matrix(right*v[7],down*v[7],centre*v[6]);
    if (fabsf(simd_determinant(h)) < 1e-7f) return false;
    simd_float3x3 inv = simd_inverse(h);
    float px = 1080/height;
    g->dx.xyz = inv.columns[0]*px;
    g->dy.xyz = inv.columns[1]*px;
    g->origin.xyz = inv.columns[2] + (.5f-width*.5f)*g->dx.xyz + (.5f-height*.5f)*g->dy.xyz;
    g->lens = (simd_float4){1/lens[1],lens[2],lens[3],fminf(1,fmaxf(0,v[11]))};
    g->grade = (simd_float4){1/v[6],fminf(1,fmaxf(0,v[2])),v[3],1/px};
    return true;
}

bool bs_cards_encode(id<MTLCommandBuffer> cb, BsCards *s, id<MTLTexture> plate, char *err, size_t cap) {
    if (!s->count) return true;
    id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb, "photograph lens card", err, cap);
    if (!ce) return false;
    const MTLSize grid = MTLSizeMake(plate.width,plate.height,1), group = MTLSizeMake(16,16,1);
    for (uint32_t k=0; k<s->count; ++k) {
        const float *v = s->plane[k];
        Stock *stock = &stocks[(int)v[0]-1];
        Gate g = {0};
        if (!project(&g,s->lens,v,plate.width,plate.height)) {
            [ce endEncoding];
            return fail(err,cap,"singular card projection");
        }
        if (!expose(ce,stock,s,k,&g,err,cap)) {
            [ce endEncoding];
            return false;
        }
        [ce setComputePipelineState:photograph];
        [ce setSamplerState:aniso atIndex:0];
        [ce setTexture:stock->sharp atIndex:0];
        [ce setTexture:stock->defocused ? stock->disc : stock->sharp atIndex:1];
        [ce setTexture:plate atIndex:2];
        [ce setBytes:&g length:sizeof(g) atIndex:0];
        [ce dispatchThreads:grid threadsPerThreadgroup:group];
    }
    [ce endEncoding];
    return true;
}
