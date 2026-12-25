// Scene-linear environment and matched per-steradian sampling densities.
#import "pathtrace_internal.h"
#import <simd/simd.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdlib.h>
#include <unistd.h>

#pragma GCC visibility push(hidden)

// Smooth barn doors on an angular interval. The broad diffuser, dark ribs and
// narrow luminous seams have distinct angular scales even at the closest focus.
static float panel(float x, float centre, float radius, float feather) {
    float t = fminf(1,fmaxf(0,(radius+feather-fabsf(x-centre))/(2*feather)));
    return t*t*(3-2*t);
}

static simd_float3 studio(float az, float el) {
    float c = cosf(el);
    simd_float3 d = simd_make_float3(c*sinf(az),sinf(el),c*cosf(az));
    simd_float3 silver = simd_make_float3(.82f,.91f,1);
    simd_float3 silk = simd_make_float3(1,.88f,.71f);
    // Matte cyclorama return, cove, recessed window bays and ceiling soffit.
    float ribs = .5f+.5f*cosf(36*az);
    float room = .028f+.13f*panel(el,.14f,.33f,.22f)*(.25f+.75f*ribs);
    simd_float3 L = room*silver;
    if (d.y > .08f) {
        float x = d.x/d.y, z = d.z/d.y;
        float grid = 1-.77f*panel(fabsf(sinf(5.5f*z)),0,.055f,.048f);
        L += silk*(2.1f+1.6f*grid)*panel(x,-.28f,.78f,.12f)*panel(z,0,1.2f,.22f);
        L += 8*silver*panel(x,1.05f,.065f,.026f)*panel(z,0,1.6f,.15f);
        L += .38f*silver*panel(x,-1.6f,.28f,.26f)*panel(z,0,2,.22f);
    }
    float tall = panel(el,.21f,.66f,.13f);
    float scrim = panel(az,-.91f,.38f,.09f)*(.32f+.68f*panel(az,-.70f,.23f,.19f));
    float flags = 1-.91f*panel(az,-1.086f,.020f,.009f)-.76f*panel(az,-.644f,.009f,.006f);
    L += silver*3.3f*scrim*tall*flags;
    float strip = az-1.51f-.32f*el*el;
    L += silk*tall*(5.1f*panel(strip,0,.051f,.025f)+1.8f*panel(strip,.106f,.012f,.010f));
    L += silver*6.8f*panel(az,-2.14f,.078f,.018f)*panel(el,.23f,.79f,.12f);
    L += silk*.88f*panel(az,2.54f,.32f,.14f)*panel(el,.11f,.49f,.14f);
    L += silver*(.25f+1.55f*panel(el,.22f,.023f,.012f))*panel(az,.39f,.22f,.036f)*tall;
    // Curved traveling reflection of an overhead ribbon in the polished shoulder.
    L += 4.4f*silk*panel(el,.54f+.16f*cosf(az*2),.035f,.027f)*panel(az,.24f,1.47f,.31f);
    return L;
}

// Warm aerosol forward lobe over a blue Rayleigh vault. The collimated
// disk is a separate directional light so the aperture can cast hard shadows.
// The horizon has two ridges and a broken treeline below the bright sky.
static simd_float3 day_sky(float az, float el) {
    float y = sinf(el), c = cosf(el);
    float mu = c*.887f*cosf(az+2.16f)+.462f*y;
    float haze = expf(-fmaxf(y,0)*4.7f);
    float line = .022f+.038f*sinf(7*az)+.018f*cosf(19*az)+.008f*sinf(56*az);
    float trees = line+.009f*sinf(315*az)+.012f*sinf(131*az)+.015f*cosf(67*az);
    simd_float3 warm = simd_make_float3(1,.74f,.41f);
    simd_float3 cool = simd_make_float3(.23f,.53f,1);
    if (el<trees) return (.12f+.035f*cosf(53*az))*cool+.10f*warm;
    if (el<line+.06f+.016f*cosf(43*az)) return .82f*cool+.52f*warm;
    float mie = .135f/powf(fmaxf(.019f,1.019f-mu),1.29f);
    float cloud = .5f+.25f*sinf(8*az+19*y)+.16f*sinf(17*az-51*y)+.09f*cosf(41*az+90*y);
    return cool*(1.55f+.92f*mu*mu)+warm*(haze*3.7f+mie+cloud*.61f);
}

static float g_rgbe_scale[256];
static void init_rgbe_scale(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        g_rgbe_scale[0] = 0.0f;
        for (int e = 1; e < 256; ++e)
            g_rgbe_scale[e] = ldexpf(1.0f, e - 136);
    });
}

static inline simd_float3 rgbe(uint32_t pixel) {
    uint32_t e = pixel>>24;
    if (!e) return simd_make_float3(0,0,0);
    simd_float3 mantissa = simd_make_float3(pixel&255,(pixel>>8)&255,(pixel>>16)&255);
    return simd_min(mantissa*g_rgbe_scale[e],simd_make_float3(65000,65000,65000));
}

// One interval per uniform quantile narrows the inverse lookup without
// changing its CDF, residual or MIS density. Bound storage for large HDRIs.
static NSUInteger stride(NSUInteger n) { return n+2+MIN(n,1024u); }

static void index_cdf(float *cdf, NSUInteger n) {
    NSUInteger bins=MIN(n,1024u), j=0;
    float *index=cdf+n+1;
    for (NSUInteger i=0;i<bins;++i) {
        while (j+1<n && cdf[j+1]*bins<i) ++j;
        index[i]=(float)j;
    }
    index[bins]=(float)(n-1);
}

typedef struct { double x, y, z; } BsRowRgb;

static void bake_rows(const uint32_t *map, int mode, NSUInteger w, NSUInteger h,
                      NSUInteger y0, NSUInteger rBegin, NSUInteger rEnd,
                      _Float16 *stage, float *marginal, double *rowSum,
                      double *colSum, BsRowRgb *rowInt, BsRowRgb *rowHemi) {
    const NSUInteger sh = stride(h), sw = stride(w);
    const double sinHalf = sin(.5*M_PI/(double)h);
    const double areaBase = 4.0*M_PI/(double)w;
    for (NSUInteger r=rBegin; r<rEnd; ++r) {
        const NSUInteger y = y0+r;
        _Float16 *row = stage+r*w*4;
        float *cond = marginal+sh+y*sw;
        const double midTheta = ((double)y+.5)*M_PI/(double)h;
        const double area = areaBase*sin(midTheta)*sinHalf;
        const float el = (float)(M_PI_2-midTheta);
        const bool inHemi = 2*y<h, halfHemi = 2*y+1==h;
        double weight = 0;
        simd_double3 rInt = 0, rHemi = 0;
        rowSum[0] = 0;
        cond[0] = 0;
        for (NSUInteger x=0; x<w; ++x) {
            simd_float3 L;
            if (map) {
                L = rgbe(map[2+y*w+x]);
            } else if (mode == -2 || mode == -1) {
                float az = (float)(((x+.5)/w-.5)*2*M_PI);
                L = mode == -2 ? day_sky(az,el) : studio(az,el);
            } else {
                L = simd_make_float3(0,0,0);
            }
            for (int c=0;c<3;++c)
                row[4*x+c] = (_Float16)L[c];
            row[4*x+3] = 1;
            simd_double3 flux = area*simd_make_double3(row[4*x],row[4*x+1],row[4*x+2]);
            rInt += flux;
            if (inHemi) rHemi += halfHemi ? .5*flux : flux;
            weight += fmax(1e-9,.2126*row[4*x]+.7152*row[4*x+1]+.0722*row[4*x+2]);
            rowSum[x+1] = weight;
        }
        // Normalize in double before rounding to float32 to avoid double-rounding drift.
        for (NSUInteger x=1;x<w;++x)
            cond[x] = fmaxf(cond[x-1],fminf(1.f,(float)(rowSum[x]/weight)));
        cond[w] = 1;
        index_cdf(cond,w);
        colSum[y+1] = weight*area;
        rowInt[y] = (BsRowRgb){ rInt.x, rInt.y, rInt.z };
        rowHemi[y] = (BsRowRgb){ rHemi.x, rHemi.y, rHemi.z };
    }
}

// Cache by (maps_gen, mode, map_offset) from the immutable content-checked map
// bank (bs_maps_prepare bumps maps_gen only when bank bytes change, and
// bs_map_record folds half-integer filtered IDs onto the same offset), avoiding
// a per-exposure full-HDRI memcmp and duplicate NSData copy. The canvas lock
// also covers the standalone linear test entry point.
bool bs_trace_dome(BsTrace *frame, const uint32_t *map, char *err, size_t cap) {
    static id<MTLTexture> dome;
    static id<MTLBuffer> dist;
    static int baked;
    static bool bakedHasKey;
    static uint64_t bakedGen;
    static uint32_t bakedOffset;
    static simd_float3 mean, upper;
    float *p = frame->camera;
    float index = p[BS_CAM_HDRI_SOURCE];
    int mode = map ? 1 : (int)index;
    // Both filters share the RGBE cache and CDF. Negative GPU source IDs
    // sample continuously with longitude wrap, like the procedural skies.
    if (map && index != floorf(index)) p[BS_CAM_HDRI_SOURCE] = -2 - floorf(index);
    p[BS_CAM_HDRI_PROB] = !mode || p[BS_CAM_HDRI_STRENGTH] == 0 ? 0 : p[BS_CAM_GPU_LIGHT_COUNT] == 0 ? 1 : p[BS_CAM_HDRI_PROB];
    NSUInteger w = map ? map[0] : mode ? 1024 : 1;
    NSUInteger h = map ? map[1] : mode ? 512 : 1;
    if (!w || !h || w > 16384 || h > 16384) {
        bs_err_set(err,cap,"Scene3D environment dimensions out of range");
        return false;
    }
    uint64_t mapGen = 0;
    uint32_t mapOff = 0;
    const bool hasKey = map && bs_map_key(map, &mapGen, &mapOff);
    if (dome && baked == mode && (!map || (hasKey && bakedHasKey && bakedGen == mapGen && bakedOffset == mapOff))) {
        frame->environment = dome;
        frame->distribution = dist;
        frame->domeMean = mean*p[BS_CAM_HDRI_STRENGTH];
        frame->domeUpper = upper*p[BS_CAM_HDRI_STRENGTH];
        return true;
    }
    if (map) init_rgbe_scale();
    id<MTLDevice> dev = bs_metal_device();
    MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                            width:w height:h mipmapped:NO];
    desc.storageMode = MTLStorageModePrivate;
    desc.usage = MTLTextureUsageShaderRead;
    // Bound staging to 64 MiB (one blit up to 4Kx2K, row strips for 8K+/16K).
    const NSUInteger bpr = w*4*sizeof(_Float16);
    const NSUInteger stripRows = MAX((NSUInteger)1u, MIN(h, (NSUInteger)(64u << 20) / bpr));
    NSUInteger lanes = 1;
    if (w*h >= 16384u && stripRows > 1u) {
        long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
        lanes = MIN(stripRows, (NSUInteger)(ncpu > 1 ? (ncpu > 16 ? 16 : ncpu) : 1));
    }
    id<MTLTexture> tex = [dev newTextureWithDescriptor:desc];
    id<MTLBuffer> buf = [dev newBufferWithLength:(stride(h)+stride(w)*h)*sizeof(float)
                                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> staging = [dev newBufferWithLength:bpr*stripRows options:MTLResourceStorageModeShared];
    double *rowSums = malloc(lanes*(w+1)*sizeof(double));
    double *colSum = malloc((h+1)*sizeof(double));
    BsRowRgb *rowInt = malloc(h*sizeof(BsRowRgb));
    BsRowRgb *rowHemi = malloc(h*sizeof(BsRowRgb));
    if (!tex || !buf || !staging || !rowSums || !colSum || !rowInt || !rowHemi) {
        free(rowSums);
        free(colSum);
        free(rowInt);
        free(rowHemi);
        bs_err_set(err,cap,"Scene3D environment allocation failed");
        return false;
    }
    float *marginal = buf.contents;
    _Float16 *stage = staging.contents;
    colSum[0] = 0;
    marginal[0] = 0;
    bool ok = true;
    for (NSUInteger y0=0; y0<h; y0+=stripRows) {
        const NSUInteger rows = MIN(stripRows, h-y0);
        const NSUInteger active = MIN(lanes, rows);
        if (active <= 1u) {
            bake_rows(map, mode, w, h, y0, 0, rows, stage, marginal, rowSums, colSum, rowInt, rowHemi);
        } else {
            dispatch_apply(active, DISPATCH_APPLY_AUTO, ^(size_t lane) {
                const NSUInteger r0 = (rows * lane) / active;
                const NSUInteger r1 = (rows * (lane + 1u)) / active;
                bake_rows(map, mode, w, h, y0, r0, r1, stage, marginal,
                          rowSums + lane*(w+1), colSum, rowInt, rowHemi);
            });
        }
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [bs_metal_queue() commandBuffer];
            id<MTLBlitCommandEncoder> blit = bs_metal_blit(cb, "Scene3D environment upload", err, cap);
            if (!blit) { ok = false; }
            else {
                [blit copyFromBuffer:staging sourceOffset:0 sourceBytesPerRow:bpr
                 sourceBytesPerImage:bpr*rows sourceSize:MTLSizeMake(w,rows,1)
                           toTexture:tex destinationSlice:0 destinationLevel:0
                   destinationOrigin:MTLOriginMake(0,y0,0)];
                [blit endEncoding];
                if (!bs_metal_finish(cb, "Scene3D environment upload", err, cap)) ok = false;
            }
        }
        if (!ok) break;
    }
    staging = nil;
    free(rowSums);
    if (!ok) {
        free(colSum);
        free(rowInt);
        free(rowHemi);
        return false;
    }
    // Integrate RGB over solid angle alongside the luminance CDF, reducing
    // per-row totals sequentially in y order for deterministic output.
    double sum = 0;
    simd_double3 integral = 0, hemi = 0;
    for (NSUInteger y=0; y<h; ++y) {
        sum += colSum[y+1];
        colSum[y+1] = sum;
        integral += simd_make_double3(rowInt[y].x, rowInt[y].y, rowInt[y].z);
        hemi += simd_make_double3(rowHemi[y].x, rowHemi[y].y, rowHemi[y].z);
    }
    free(rowInt);
    free(rowHemi);
    for (NSUInteger y=1;y<h;++y)
        marginal[y] = fmaxf(marginal[y-1],fminf(1.f,(float)(colSum[y]/sum)));
    free(colSum);
    marginal[h] = 1;
    index_cdf(marginal,h);
    bakedHasKey = hasKey;
    bakedGen = mapGen;
    bakedOffset = mapOff;
    baked = mode;
    frame->environment = dome = tex;
    frame->distribution = dist = buf;
    mean = simd_make_float3(integral.x,integral.y,integral.z)/(4.f*(float)M_PI);
    upper = simd_make_float3(hemi.x,hemi.y,hemi.z)/(2.f*(float)M_PI);
    frame->domeMean = mean*p[BS_CAM_HDRI_STRENGTH];
    frame->domeUpper = upper*p[BS_CAM_HDRI_STRENGTH];
    return true;
}

NSString *bs_trace_environment(void) {
    static const char k_msl[] = {
#embed "shaders/pathtrace_environment.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

#pragma GCC visibility pop
