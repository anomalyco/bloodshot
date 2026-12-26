// A finite cache of unfiltered, independently reproducible path integrals.
// All access is under the canvas lock. A slot becomes valid only after its
// command buffer completes. Neither validity nor lookup relies on addresses.
#import "pathtrace_internal.h"
#include "temporal_packet.h"

#pragma GCC visibility push(hidden)

// Each ring preserves the shader's consecutive modulo-13 layout. Interleaved
// taps have the same frame numbers, so choose the ring whose *packets* match
// the requested window. Ring selection changes work only, never validity.
enum { Slots=BsMaxHistory+1, MaxRings=16 };
typedef struct {
    NSData *keys[Slots];
    id<MTLBuffer> cameras, poses;
    id<MTLTexture> rawDiffuse, rawSpecular, surfaces, labels, endpoints, signatures;
    id<MTLTexture> references, replays;
    uint64_t used;
} HistoryRing;
static HistoryRing rings[MaxRings], *active=rings;
static uint64_t serial;
static id<MTLComputePipelineState> project, accumulate;

void bs_history_forget(void) {
    for (NSUInteger i=0;i<MaxRings;++i) {
        for (NSUInteger j=0;j<Slots;++j)
            rings[i].keys[j]=nil;
        rings[i].used=0;
    }
    active=rings;
}

static bool matches(const HistoryRing *ring, const float *p, NSUInteger n) {
    NSData *key=ring->keys[(NSUInteger)p[BS_CAM_SAMPLE_TICK]%Slots];
    return key.length==n*sizeof(float) && !memcmp(key.bytes,p,key.length);
}

bool bs_history_has(const float *p, NSUInteger n) {
    return matches(active,p,n);
}

void bs_history_accept(const float *p, NSUInteger n) {
    active->keys[(NSUInteger)p[BS_CAM_SAMPLE_TICK]%Slots]=[NSData dataWithBytes:p length:n*sizeof(float)];
}

static id<MTLTexture> texture(MTLPixelFormat format, NSUInteger w, NSUInteger h, NSUInteger count) {
    MTLTextureDescriptor *d=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
    d.textureType=count>1 ? MTLTextureType2DArray : MTLTextureType2D;
    d.arrayLength=count;
    d.storageMode=MTLStorageModePrivate;
    d.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;
    return [bs_metal_device() newTextureWithDescriptor:d];
}

static bool allocate_ring(HistoryRing *r, NSUInteger w, NSUInteger h, NSUInteger count) {
    if (r->rawDiffuse) return true;
    // Publish the ring only after its final allocation succeeds. A failed
    // optional cache allocation falls back to the original single ring.
    HistoryRing t={0};
    t.cameras=[bs_metal_device() newBufferWithLength:Slots*BsCameraFloats*sizeof(float)
                                             options:MTLResourceStorageModeShared];
    t.poses=[bs_metal_device() newBufferWithLength:count*Slots*sizeof(BsPose)
                                           options:MTLResourceStorageModeShared];
    NSUInteger gw=(w+2)/3, gh=(h+2)/3;
    t.references=texture(MTLPixelFormatR32Float,gw,gh,Slots);
    t.replays=texture(MTLPixelFormatR32Float,gw,gh,Slots);
    t.endpoints=texture(MTLPixelFormatRGBA32Float,w,h,Slots);
    t.signatures=texture(MTLPixelFormatRG32Uint,w,h,Slots);
    t.rawDiffuse=texture(MTLPixelFormatRGBA16Float,w,h,Slots);
    t.rawSpecular=texture(MTLPixelFormatRGBA16Float,w,h,Slots);
    t.surfaces=texture(MTLPixelFormatRGBA16Float,w,h,Slots);
    t.labels=texture(MTLPixelFormatRG32Uint,w,h,Slots);
    if (!t.cameras || !t.poses || !t.references || !t.replays || !t.endpoints ||
        !t.signatures || !t.rawDiffuse || !t.rawSpecular || !t.surfaces || !t.labels)
        return false;
    *r=t;
    return true;
}

static bool choose_ring(const BsTrace *frame, NSUInteger w, NSUInteger h) {
    NSUInteger count=frame->count, n=BsCameraFloats+count*BsInstanceFloats;
    if (rings[0].rawDiffuse.width!=w || rings[0].rawDiffuse.height!=h ||
        rings[0].poses.length!=count*Slots*sizeof(BsPose)) {
        for (NSUInteger i=0;i<MaxRings;++i)
            rings[i]=(HistoryRing){0};
        active=rings;
    }
    // Charge both guide grids, six full-size arrays, camera, poses and
    // packet copies. Only request another ring on an actual phase conflict.
    uint64_t cost=Slots*(56ull*w*h+8ull*((w+2)/3)*((h+2)/3)+
                        count*sizeof(BsPose)+(n+BsCameraFloats)*sizeof(float));
    uint64_t budget=MIN(6ull<<30,bs_metal_device().recommendedMaxWorkingSetSize/12);
    NSUInteger limit=MAX(1ull,MIN((uint64_t)MaxRings,budget/cost));
    if ((NSUInteger)(active-rings)>=limit) active=rings;
    const float *p=frame->window.bytes;
    NSUInteger frameID=(NSUInteger)p[BS_CAM_SAMPLE_TICK], prior=(NSUInteger)frame->camera[BS_CAM_HISTORY_EXTRA];
    HistoryRing *best=active, *oldest=rings;
    NSUInteger score=0;
    bool conflict=false;
    for (NSUInteger i=0;i<limit;++i) {
        HistoryRing *r=&rings[i];
        if (r->used<oldest->used) oldest=r;
        if (!r->used) continue;
        NSData *key=r->keys[frameID%Slots];
        if (key && ((const float *)key.bytes)[BS_CAM_SAMPLE_TICK]==p[BS_CAM_SAMPLE_TICK]) conflict=true;
        NSUInteger hits=0;
        for (NSUInteger k=1;k<=prior;++k) {
            const float *old=p+k*n;
            if (old[BS_CAM_SAMPLE_TICK]==p[BS_CAM_SAMPLE_TICK]-k) hits+=matches(r,old,n);
        }
        if (hits>score || (hits==score && matches(r,p,n))) { score=hits; best=r; }
        if (score==prior && (!conflict || matches(best,p,n))) break;
    }
    if (!score && conflict && !matches(best,p,n)) best=oldest;
    if (!allocate_ring(best,w,h,count)) {
        best=rings;
        if (!best->rawDiffuse) return false;
    }
    active=best;
    active->used=++serial;
    return true;
}

// Keep complete raw packet keys for caching, but never reconstruct across
// a relight. Validate the full requested clock even after finding a cut.
static bool clip_history(BsTrace *frame, char *err, size_t cap) {
    static_assert((int)BsCameraFloats==BsHistoryCameraWords && (int)BsInstanceFloats==BsHistoryDrawWords);
    const float *now=frame->window.bytes;
    NSUInteger stride=BsCameraFloats+frame->count*BsInstanceFloats;
    NSUInteger requested=(NSUInteger)frame->camera[BS_CAM_HISTORY_EXTRA], usable=requested;
    // bs_history_setup runs before bs_trace_distill populates frame->plume, so
    // detect a plume directly from the current exposure's draw records.
    bool fire=false;
    for (NSUInteger j=0; requested>0 && j<frame->count; ++j) {
        const float *rec=now+BsCameraFloats+j*BsInstanceFloats;
        if (rec[BS_DRAW_KIND_SLOT]==BS_DRAW_PLUME && rec[BS_PLUME_RESOLUTION]>0) { fire=true; break; }
    }
    for (NSUInteger age=1; age<=requested; ++age) {
        const float *past=now+age*stride;
        if (past[64]!=now[64]-age || !(past[65]>0) || past[67]!=0) {
            bs_err_set(err,cap,"Scene3D history must contain consecutive raw exposures");
            return false;
        }
        if (age<=usable && !bs_history_compatible(now,past,frame->count,fire))
            usable=age-1;
    }
    frame->camera[BS_CAM_HISTORY_EXTRA]=(float)usable;
    return true;
}

bool bs_history_setup(BsFeatures *f, uint32_t w, uint32_t h, BsTrace *frame,
                      char *err, size_t cap) {
    if (f->idPair.width!=w || f->idPair.height!=h)
        f->idPair=texture(MTLPixelFormatRG32Uint,w,h,1);
    if (f->hitDistance.width!=w || f->hitDistance.height!=h)
        f->hitDistance=texture(MTLPixelFormatR32Float,w,h,1);
    if (!f->hitDistance || !f->idPair) { bs_err_set(err,cap,"Scene3D identity allocation failed"); return false; }
    if (frame->camera[BS_CAM_HISTORY_COUNT]<=0) return true;
    if (!clip_history(frame,err,cap)) return false;
    if (f->diffuse.width!=w || f->diffuse.height!=h || !f->localPoint || !f->velocity ||
        !f->specular || !f->reference || !f->replay || !f->endpoint || !f->signature || !f->glossyVelocity) {
        f->localPoint=texture(MTLPixelFormatRGBA32Float,w,h,1);
        f->velocity=texture(MTLPixelFormatRGBA32Float,w,h,1);
        f->diffuse=texture(MTLPixelFormatRGBA16Float,w,h,1);
        f->specular=texture(MTLPixelFormatRGBA16Float,w,h,1);
        f->glossyVelocity=texture(MTLPixelFormatRGBA32Float,w,h,1);
        f->reference=texture(MTLPixelFormatR32Float,(w+2)/3,(h+2)/3,1);
        f->replay=texture(MTLPixelFormatR32Float,(w+2)/3,(h+2)/3,1);
        f->endpoint=texture(MTLPixelFormatRGBA32Float,w,h,1);
        f->signature=texture(MTLPixelFormatRG32Uint,w,h,1);
    }
    if (!f->localPoint || !f->velocity || !f->diffuse || !f->specular || !f->reference ||
        !f->replay || !f->endpoint || !f->signature || !f->glossyVelocity || !choose_ring(frame,w,h)) {
        bs_err_set(err,cap,"Scene3D temporal allocation failed");
        return false;
    }
    if (!project) project=bs_metal_compile_pipeline(bs_trace_svgf_msl(),@"motion_vectors",err,cap);
    if (!project) return false;
    if (!accumulate) accumulate=bs_metal_compile_pipeline(bs_trace_svgf_msl(),@"svgf",err,cap);
    return accumulate!=nil;
}

static void store_poses(const BsTrace *frame, NSUInteger slot) {
    const BsObject *objects=frame->objects.contents;
    BsPose *out=(BsPose *)active->poses.contents+slot*frame->count;
    for (NSUInteger j=0;j<frame->count;++j) {
        const BsObject *o=objects+j;
        // Each mid-exposure affine transform acts on the same object-local
        // point. Interleaving camera-flagged lamps never renumbers draw IDs.
        out[o->label.x]=bs_midpose(o);
    }
    memcpy((float *)active->cameras.contents+slot*BsCameraFloats,frame->camera,sizeof(frame->camera));
}

static void archive(id<MTLBlitCommandEncoder> enc, id<MTLTexture> src, id<MTLTexture> dst, NSUInteger slot) {
    [enc copyFromTexture:src sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
              sourceSize:MTLSizeMake(src.width,src.height,1) toTexture:dst destinationSlice:slot
        destinationLevel:0 destinationOrigin:MTLOriginMake(0,0,0)];
}

bool bs_history_resolve(id<MTLCommandBuffer> cb, const BsTrace *frame, BsFeatures *f,
                        id<MTLTexture> diffuse, id<MTLTexture> specular, id<MTLTexture> guide,
                        bool warm, char *err, size_t cap) {
    uint32_t slot=(uint32_t)frame->camera[BS_CAM_SAMPLE_TICK]%Slots;
    active->keys[slot]=nil;
    store_poses(frame,slot);
    id<MTLBlitCommandEncoder> blit=bs_metal_blit(cb,"Scene3D raw history",err,cap);
    if (!blit) return false;
    archive(blit,diffuse,active->rawDiffuse,slot);
    archive(blit,specular,active->rawSpecular,slot);
    archive(blit,guide,active->surfaces,slot);
    archive(blit,f->idPair,active->labels,slot);
    archive(blit,f->endpoint,active->endpoints,slot);
    archive(blit,f->signature,active->signatures,slot);
    archive(blit,f->reference,active->references,slot);
    archive(blit,f->replay,active->replays,slot);
    [blit endEncoding];
    if (warm) return true;
    simd_uint2 info={slot,(uint32_t)frame->count};
    for (int pass=0;pass<2;++pass) {
        id<MTLComputeCommandEncoder> ce=bs_metal_compute(cb,pass ? "Scene3D temporal moments" : "Scene3D motion",err,cap);
        if (!ce) return false;
        [ce setComputePipelineState:pass ? accumulate : project];
        [ce setBuffer:active->cameras offset:0 atIndex:0];
        [ce setBuffer:active->poses offset:0 atIndex:1];
        [ce setBytes:&info length:sizeof(info) atIndex:2];
        [ce setTexture:f->localPoint atIndex:0];
        [ce setTexture:f->velocity atIndex:1];
        [ce setTexture:active->labels atIndex:2];
        [ce setTexture:active->endpoints atIndex:8];
        [ce setTexture:active->signatures atIndex:9];
        [ce setTexture:f->glossyVelocity atIndex:10];
        [ce setTexture:active->surfaces atIndex:3];
        if (pass) {
            [ce setTexture:active->references atIndex:11];
            [ce setTexture:active->replays atIndex:12];
            [ce setTexture:active->rawDiffuse atIndex:4];
            [ce setTexture:active->rawSpecular atIndex:5];
            [ce setTexture:f->diffuse atIndex:6];
            [ce setTexture:f->specular atIndex:7];
        }
        if (!bs_metal_dispatch(ce,diffuse.width,diffuse.height)) return false;
    }
    return true;
}

#pragma GCC visibility pop
