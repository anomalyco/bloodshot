// Voxelize the actual fuel, including the curled laminae of foliage. A
// weighted arrival solve runs on that skin only. It cannot cross an empty
// gap: detached islands catch only if the moving gas subsequently heats them.
#import "plume_internal.h"
#import "pathtrace_fire_voxel.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#pragma GCC visibility push(hidden)

typedef struct {
    simd_float4 *cells;   // impermeability, wood, leaf, earliest front (seconds)
    simd_float4 *vel;     // optional moving-obstacle velocity (xyz) and occupancy (w)
    uint32_t *heap, *slot, used;
    simd_uint3 n;
    simd_float3 pitch;
} Bed;

static float speckle(uint32_t x) {
    x^=x>>16;
    x*=0x7feb352du;
    x^=x>>15;
    x*=0x846ca68bu;
    x^=x>>16;
    return (float)(x>>8)*0x1p-24f;
}

static inline uint32_t location(const Bed *b,simd_uint3 p) {
    return (p.z*b->n.y+p.y)*b->n.x+p.x;
}

// One entry per occupied cell, including while decreasing a tentative
// arrival time. Ties are resolved in the same order on every seek.
static void earlier(Bed *b,uint32_t id,float t) {
    if (t>=b->cells[id].w) return;
    b->cells[id].w=t;
    uint32_t i=b->slot[id];
    if (!i) i=++b->used;
    while (i>1 && t<b->cells[b->heap[i/2]].w) {
        b->heap[i]=b->heap[i/2];
        b->slot[b->heap[i]]=i;
        i/=2;
    }
    b->heap[i]=id; b->slot[id]=i;
}

static uint32_t pop_earliest(Bed *b) {
    uint32_t id=b->heap[1], last=b->heap[b->used--], i=1;
    while (2*i<=b->used) {
        uint32_t j=2*i;
        if (j<b->used && b->cells[b->heap[j+1]].w<b->cells[b->heap[j]].w) ++j;
        if (b->cells[last].w<=b->cells[b->heap[j]].w) break;
        b->heap[i]=b->heap[j];
        b->slot[b->heap[i]]=i;
        i=j;
    }
    b->heap[i]=last;
    b->slot[last]=i;
    b->slot[id]=0;
    return id;
}

static void fronts(Bed *b,const BsFireBox *box) {
    uint32_t count=b->n.x*b->n.y*b->n.z,seed=(uint32_t)box->chemistry.w;
    for (uint32_t i=0;i<count;++i) {
        b->cells[i].w=65504.f;
        if (b->cells[i].y+b->cells[i].z<=0 || b->cells[i].x>=1) continue;
        simd_float3 p=simd_make_float3(i%b->n.x,i/b->n.x%b->n.y,i/(b->n.x*b->n.y));
        simd_float3 delta=(p+.5f)*b->pitch+box->lo.xyz-box->tip.xyz;
        float d=simd_length(delta);
        if (d<=box->tip.w && simd_reduce_max(box->power.xyz)>0)
            earlier(b,i,.09f*d/box->tip.w);
    }
    while (b->used) {
        uint32_t i=pop_earliest(b);
        simd_int3 ijk=simd_make_int3(i%b->n.x,i/b->n.x%b->n.y,i/(b->n.x*b->n.y));
        for (int z=-1;z<=1;++z)
            for (int y=-1;y<=1;++y)
                for (int x=-1;x<=1;++x) {
            if (!x && !y && !z) continue;
            simd_int3 v=ijk+simd_make_int3(x,y,z);
            if (simd_reduce_min(v)<0 || v.x>=(int)b->n.x || v.y>=(int)b->n.y || v.z>=(int)b->n.z) continue;
            uint32_t k=location(b,simd_make_uint3(v.x,v.y,v.z));
            simd_float4 cell=b->cells[k];
            if (cell.w<=b->cells[i].w || cell.x>=1 || cell.y+cell.z<=0) continue;
            // Brush burns faster than wood. Across the grain a head fire
            // travels with the rising gas; the backing fire advances slowly.
            simd_float3 step=b->pitch*simd_make_float3(x,y,z);
            float d=simd_length(step), up=step.y/d;
            float mobility=cell.z>cell.y ? .83f : .49f;
            float drag=(1.23f-.52f*up)*(1.19f+.76f*speckle(seed^k));
            earlier(b,k,b->cells[i].w+d*drag/mobility);
        }
    }
}

static simd_float3 world_point_open(const BsObject *o, const float *p) {
    return o->origin.xyz+p[0]*o->x.xyz+p[1]*o->y.xyz+p[2]*o->z.xyz;
}
static simd_float3 cell_point(const BsObject *o, const float *p,simd_float3 lo,simd_float3 pitch) {
    return (world_point_open(o,p)-lo)/pitch;
}

static void stamp_fuel(Bed *b,simd_float3 a,simd_float3 c,simd_float3 d,unsigned kind) {
    simd_float3 u=c-a,v=d-a;
    float area=.5f*simd_length(simd_cross(u,v));
    if (!(area>0)) return;
    float reach=fmaxf(simd_length(u-v),fmaxf(simd_length(u),simd_length(v)));
    uint32_t n=(uint32_t)fminf(768.f,fmaxf(1.f,ceilf(1.76f*reach)));
    float weight=area*2.f/((n+1)*(n+2));
    for (uint32_t i=0;i<=n;++i)
        for (uint32_t j=0;j<=n-i;++j) {
        float fi=(float)i/(float)n, fj=(float)j/(float)n;
        simd_float3 p=a+u*fi+v*fj;
        if (!(simd_reduce_min(p)>=0 && p.x<b->n.x && p.y<b->n.y && p.z<b->n.z)) continue;
        uint32_t k=location(b,simd_make_uint3(p.x,p.y,p.z));
        if (kind==2) b->cells[k].y=fminf(1,b->cells[k].y+weight);
        else b->cells[k].z=fminf(1,b->cells[k].z+weight);
    }
}

static void stamp_solid_exclude_box(Bed *b,const BsFireBox *box,const BsObject *o) {
    simd_float3 cx=o->x.xyz, cy=o->y.xyz, cz=o->z.xyz;
    float sx=simd_length(cx), sy=simd_length(cy), sz=simd_length(cz);
    if (!(sx>1e-8f && sy>1e-8f && sz>1e-8f)) return;
    simd_float3x3 R={ .columns={ cx/sx, cy/sy, cz/sz } };
    if (fabsf(simd_determinant(R))<1e-6f) return;
    simd_float3x3 invR=simd_inverse(R);
    simd_float3 r0=simd_make_float3(invR.columns[0].x,invR.columns[1].x,invR.columns[2].x);
    simd_float3 r1=simd_make_float3(invR.columns[0].y,invR.columns[1].y,invR.columns[2].y);
    simd_float3 r2=simd_make_float3(invR.columns[0].z,invR.columns[1].z,invR.columns[2].z);
    simd_float3 he=simd_make_float3(o->base.x*sx,o->base.y*sy,o->base.z*sz);
    simd_float3 ctr=o->origin.xyz;
    simd_float3 ext=simd_abs(R.columns[0])*he.x+simd_abs(R.columns[1])*he.y+simd_abs(R.columns[2])*he.z;
    simd_float3 loC=(ctr-ext-box->lo.xyz)/b->pitch;
    simd_float3 hiC=(ctr+ext-box->lo.xyz)/b->pitch;
    int x0=(int)fmaxf(0.f,floorf(loC.x)), x1=(int)fminf((float)b->n.x-1.f,ceilf(hiC.x));
    int y0=(int)fmaxf(0.f,floorf(loC.y)), y1=(int)fminf((float)b->n.y-1.f,ceilf(hiC.y));
    int z0=(int)fmaxf(0.f,floorf(loC.z)), z1=(int)fminf((float)b->n.z-1.f,ceilf(hiC.z));
    for (int z=z0;z<=z1;++z)
        for (int y=y0;y<=y1;++y)
            for (int x=x0;x<=x1;++x) {
                simd_float3 p=box->lo.xyz+(simd_make_float3(x,y,z)+.5f)*b->pitch-ctr;
                simd_float3 q=simd_make_float3(simd_dot(r0,p),simd_dot(r1,p),simd_dot(r2,p));
                if (simd_all(simd_abs(q)<=he))
                    b->cells[location(b,simd_make_uint3(x,y,z))].x=1.f;
            }
}

bool bs_fire_surface(id<MTLTexture> shape, id<MTLTexture> __strong *outMeshVel,
                     const BsFireBox *box, float shutter,
                     const BsObject *objects, NSUInteger count,const float *vertices,
                     const uint32_t *indices,char *err,size_t cap) {
    if (outMeshVel) *outMeshVel=nil;
    uint32_t volume=(uint32_t)(shape.width*shape.height*shape.depth);
    Bed b={.n=simd_make_uint3(shape.width,shape.height,shape.depth),
           .pitch=box->span.xyz/box->grid.xyz};
    b.cells=calloc(volume,sizeof(simd_float4));
    b.slot=calloc(volume,sizeof(uint32_t));
    b.heap=calloc(volume+1,sizeof(uint32_t));
    bool ok=b.cells && b.slot && b.heap;
    if (!ok) bs_err_set(err,cap,"Scene3D fuel surface allocation failed");
    float dtPose=fmaxf(shutter,fmaxf(box->grid.w,1e-4f));
    bool anyMoving=false;
    for (NSUInteger i=0;ok && i<count;++i) {
        const BsObject *o=objects+i;
        if (o->finish.w==BS_DRAW_PLUME && o->detail.x==BS_PLUME_EXCLUDE_BOX && o->cone.y>0.5f) {
            if (simd_length_squared(o->fuzz.xyz)==0.f && simd_length_squared(o->surface.xyz)==0.f)
                stamp_solid_exclude_box(&b,box,o);
            continue;
        }
        if (o->finish.w!=0 || o->closeX.w==0) continue;
        unsigned kind=(unsigned)o->closeX.w;
        bool moving=(o->closeOrigin.w>0 || (o->span.y&BsTwoPoses));
        if (moving && kind!=1u) {
            bs_err_set(err,cap,"Scene3D burning fuel requires fixed geometry");
            ok=false; break;
        }
        if (moving && !b.vel) {
            b.vel=calloc(volume,sizeof(simd_float4));
            if (!b.vel) { bs_err_set(err,cap,"Scene3D moving obstacle allocation failed"); ok=false; break; }
        }
        const float *v=vertices+8ul*o->span.x;
        const uint32_t *ix=indices+o->span.z;
        if (kind==1u) {
            BsPose mid=moving ? bs_midpose(o) : (BsPose){0};
            BsFireVoxelGrid vg={.cells=b.cells,.vel=b.vel,.n=b.n,.lo=box->lo.xyz,.pitch=b.pitch};
            if (!bs_fire_voxelize_obstacle(&vg,o,v,ix,moving,mid,dtPose,err,cap)) {
                ok=false; break;
            }
            if (moving) anyMoving=true;
            continue;
        }
        for (NSUInteger j=0;j<o->span.w;j+=3) {
            simd_float3 p[3];
            for (int m=0;m<3;++m)
                p[m]=cell_point(o,v+8ul*ix[j+m],box->lo.xyz,b.pitch);
            stamp_fuel(&b,p[0],p[1],p[2],kind);
        }
    }
    if (ok) {
        fronts(&b,box);
        NSUInteger row=shape.width*sizeof(simd_float4);
        [shape replaceRegion:MTLRegionMake3D(0,0,0,shape.width,shape.height,shape.depth)
                 mipmapLevel:0 slice:0 withBytes:b.cells bytesPerRow:row bytesPerImage:row*shape.height];
        if (anyMoving && outMeshVel && b.vel) {
            MTLTextureDescriptor *td=[MTLTextureDescriptor new];
            td.textureType=MTLTextureType3D;
            td.pixelFormat=MTLPixelFormatRGBA32Float;
            td.width=shape.width; td.height=shape.height; td.depth=shape.depth;
            td.storageMode=MTLStorageModeShared;
            td.usage=MTLTextureUsageShaderRead;
            id<MTLTexture> vt=[shape.device newTextureWithDescriptor:td];
            if (!vt) {
                bs_err_set(err,cap,"Scene3D moving obstacle velocity texture failed");
                ok=false;
            } else {
                [vt replaceRegion:MTLRegionMake3D(0,0,0,shape.width,shape.height,shape.depth)
                      mipmapLevel:0 slice:0 withBytes:b.vel bytesPerRow:row bytesPerImage:row*shape.height];
                *outMeshVel=vt;
            }
        }
    }
    free(b.vel);
    free(b.cells);
    free(b.slot);
    free(b.heap);
    return ok;
}

// The hydraulic boundary uses a closed shell. It seals the injector,
// but it cannot answer optical queries through stairs, truss and pipes.
// Build an opaque triangle set for secondary flights at mid-shutter.
// Masked proxies are not optical walls. The primary tracer resolves
// cutouts and refraction with the full scene and sampled shutter time.
BsAccel bs_plume_walls(id<MTLCommandBuffer> cb,BsTrace *frame,const BsFireBox *box,
                        const float *vertices,const uint32_t *indices,char *err,size_t cap) {
    const BsObject *objects=frame->objects.contents;
    simd_float3 lo=box->lo.xyz, hi=lo+box->span.xyz;
    NSMutableData *mesh=[NSMutableData data];
    bool hasFaces=false;
    for (NSUInteger j=0;j<frame->count;++j) {
        const BsObject *o=objects+j;
        if (o->finish.w!=BS_DRAW_INSTANCE || bs_alpha_binding(o)>0 || (o->span.y & BsGroom)) continue;
        BsPose pose=bs_midpose(o);
        const bool cull=bs_culls_backfaces(o);
        simd_float3x3 basis={.columns={pose.columns[0].xyz,pose.columns[1].xyz,pose.columns[2].xyz}};
        // n_local dot (M^-1 d) = (M^-T n_local) dot d, including mirrors.
        if (cull) basis=simd_transpose(simd_inverse(basis));
        const float *v=vertices+8ul*o->span.x;
        const uint32_t *ix=indices+o->span.z;
        NSUInteger step=(o->span.y & BsTwoPoses) ? 8ul*(o->span.y & BsCountMask) : 0;
        for (NSUInteger i=0;i<o->span.w;i+=3) {
            simd_float3 p[3], local[3];
            for (int k=0;k<3;++k) {
                const float *a=v+8ul*ix[i+k], *b=a+step;
                local[k]=simd_make_float3(.5f*(a[0]+b[0]),.5f*(a[1]+b[1]),.5f*(a[2]+b[2]));
                p[k]=pose.columns[3].xyz;
                for (int t=0;t<3;++t) p[k]+=local[k][t]*pose.columns[t].xyz;
            }
            if (simd_any(simd_max(p[0],simd_max(p[1],p[2]))<lo) ||
                simd_any(simd_min(p[0],simd_min(p[1],p[2]))>hi)) continue;
            // Reuse the three padding words of the float3 vertex stride.
            // A zero normal denotes a two-sided wall.
            simd_float3 n=0;
            if (cull) {
                simd_float3 a=local[1]-local[0], b=local[2]-local[1], c=local[0]-local[2];
                float x=simd_dot(a,a), y=simd_dot(b,b), z=simd_dot(c,c);
                n=simd_mul(basis,x>=y && x>=z ? simd_cross(b,c) :
                                 y>=z ? simd_cross(c,a) : simd_cross(a,b));
                if (!simd_any(n!=0)) continue;
                hasFaces=true;
            }
            simd_float4 wall[3]={simd_make_float4(p[0],n.x),simd_make_float4(p[1],n.y),simd_make_float4(p[2],n.z)};
            [mesh appendBytes:wall length:sizeof wall];
        }
    }
    // Metal needs a bound structure even for a medium without walls.
    if (!mesh.length) [mesh increaseLengthBy:3*sizeof(simd_float4)];
    id<MTLBuffer> vb=[cb.device newBufferWithBytes:mesh.bytes length:mesh.length options:MTLResourceStorageModeShared];
    if (!vb) return nil;
    frame->plumeWallFaces=hasFaces ? vb : nil;
    MTLAccelerationStructureTriangleGeometryDescriptor *geo=[MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
    geo.vertexBuffer=vb;
    geo.vertexStride=sizeof(simd_float4);
    geo.vertexFormat=MTLAttributeFormatFloat3;
    geo.triangleCount=mesh.length/(3*sizeof(simd_float4));
    geo.opaque=YES;
    MTLPrimitiveAccelerationStructureDescriptor *desc=[MTLPrimitiveAccelerationStructureDescriptor descriptor];
    desc.geometryDescriptors=@[geo];
    return bs_trace_build(cb,desc,err,cap);
}

typedef struct {
    id<MTLDevice> dev;
    uint64_t gen;
    BsAccel tree;
    NSArray<BsAccel> *blas;
    NSData *descs;
} BsPlumeShadowCache;

static BsPlumeShadowCache g_shCache, g_shPending;
static BsPlumeShadowCache g_shEmpty, g_shEmptyPending;

void bs_plume_shadow_commit(void) {
    if (g_shPending.tree) { g_shCache = g_shPending; g_shPending = (BsPlumeShadowCache){0}; }
    if (g_shEmptyPending.tree) { g_shEmpty = g_shEmptyPending; g_shEmptyPending = (BsPlumeShadowCache){0}; }
}

void bs_plume_shadow_discard(void) {
    g_shPending = (BsPlumeShadowCache){0};
    g_shEmptyPending = (BsPlumeShadowCache){0};
}

void bs_plume_shadow_forget(void) {
    g_shCache = (BsPlumeShadowCache){0};
    g_shPending = (BsPlumeShadowCache){0};
    g_shEmpty = (BsPlumeShadowCache){0};
    g_shEmptyPending = (BsPlumeShadowCache){0};
}

static bool plume_shadow_empty(id<MTLCommandBuffer> cb, BsPlumeShadow *out, char *err, size_t cap) {
    id<MTLDevice> dev = cb.device;
    if (g_shEmpty.tree && g_shEmpty.dev == dev) {
        out->tree = g_shEmpty.tree; out->blas = g_shEmpty.blas; return true;
    }
    if (g_shEmptyPending.tree && g_shEmptyPending.dev == dev) {
        out->tree = g_shEmptyPending.tree; out->blas = g_shEmptyPending.blas; return true;
    }
    // Metal validation requires a bound TLAS even when meta.x == 0 skips traversal.
    simd_float3 tri[3] = {0};
    id<MTLBuffer> vb = [dev newBufferWithBytes:tri length:sizeof(tri) options:MTLResourceStorageModeShared];
    if (!vb) return bs_trace_err(err, cap, "Scene3D plume shadow buffer allocation failed");
    MTLAccelerationStructureTriangleGeometryDescriptor *geo =
        [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
    geo.vertexBuffer = vb;
    geo.vertexStride = sizeof(simd_float3);
    geo.vertexFormat = MTLAttributeFormatFloat3;
    geo.triangleCount = 1;
    geo.opaque = YES;
    MTLPrimitiveAccelerationStructureDescriptor *pd = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
    pd.geometryDescriptors = @[geo];
    BsAccel blas = bs_trace_build(cb, pd, err, cap);
    if (!blas) return false;
    MTLAccelerationStructureInstanceDescriptor inst = {0};
    inst.transformationMatrix.columns[0].x = 1.f;
    inst.transformationMatrix.columns[1].y = 1.f;
    inst.transformationMatrix.columns[2].z = 1.f;
    inst.options = MTLAccelerationStructureInstanceOptionOpaque;
    id<MTLBuffer> db = [dev newBufferWithBytes:&inst length:sizeof(inst) options:MTLResourceStorageModeShared];
    if (!db) return bs_trace_err(err, cap, "Scene3D plume shadow descriptor allocation failed");
    MTLInstanceAccelerationStructureDescriptor *idDesc = [MTLInstanceAccelerationStructureDescriptor descriptor];
    idDesc.instancedAccelerationStructures = @[blas];
    idDesc.instanceCount = 1;
    idDesc.instanceDescriptorBuffer = db;
    idDesc.usage = MTLAccelerationStructureUsagePreferFastBuild;
    BsAccel tree = bs_trace_build(cb, idDesc, err, cap);
    if (!tree) return false;
    g_shEmptyPending = (BsPlumeShadowCache){ .dev = dev, .tree = tree, .blas = @[blas] };
    out->tree = tree; out->blas = g_shEmptyPending.blas;
    return true;
}

static bool plume_shadow_is_caster(const BsTrace *frame, const BsObject *o, uint32_t srcMask,
                                   const uint32_t *extOfDraw, uint32_t drawCount,
                                   const BsMatExt *recs, uint32_t extCount) {
    if ((srcMask & 2u) == 0u) return false;
    // Groom BLASes expand after distillation; two-pose BLASes require a motion TLAS.
    if ((o->span.y & (BsGroom | BsTwoPoses)) != 0u) return false;
    const float kind = o->finish.w;
    if (kind == BS_DRAW_PANE || kind == BS_DRAW_OPTICAL_SHELL || kind == BS_DRAW_STAR) return false;
    if (kind != BS_DRAW_INSTANCE) return true;
    // Skip alpha-cutout cards and transparent-shadow dielectrics so the baked
    // opaque pre-pass does not paint solid black shadows through them.
    if (bs_alpha_binding(o) > 0.f) return false;
    if (((uint32_t)o->origin.w & BS_DRAW_TRANSPARENT_SHADOWS_BIT) != 0u &&
        o->medium.w > 1.f && o->lamp.w > 0.f) return false;
    if (extOfDraw && o->label.x < drawCount) {
        const uint32_t extId = extOfDraw[o->label.x];
        if (extId > 0u && extId <= extCount) {
            const BsMatExt *ext = &recs[extId - 1u];
            if (frame->mediums.tlasNulls && o->medium.w == 1.f &&
                ext->medium_id > 0u && ext->medium_id <= frame->mediums.count) return false;
            if (frame->matExt.hasSheer && o->medium.w <= 1.f && (ext->sheer & 0xffffu) != 0u) return false;
        }
    }
    return true;
}

bool bs_plume_shadow_tree(id<MTLCommandBuffer> cb, const BsTrace *frame, const uint8_t lightIgnore[8],
                          BsPlumeShadow *out, char *err, size_t cap) {
    uint32_t ignLo = 0u, ignHi = 0u;
    if (lightIgnore) {
        for (uint32_t k = 0; k < 4u; ++k) {
            ignLo |= (uint32_t)lightIgnore[k] << (k * 8u);
            ignHi |= (uint32_t)lightIgnore[k + 4u] << (k * 8u);
        }
    }
    *out = (BsPlumeShadow){ .meta = simd_make_uint4(0u, ignLo, ignHi, 0u) };
    const BsTraceBank bank = bs_trace_bank();
    const NSUInteger nMeshes = bank.meshes.count;
    if (!frame->count || !frame->objects || !frame->descriptors || !nMeshes)
        return plume_shadow_empty(cb, out, err, cap);
    const bool hasExt = (frame->mediums.tlasNulls || frame->matExt.hasSheer) && frame->matExt.buf != nil;
    const uint32_t *meTbl = hasExt ? (const uint32_t *)frame->matExt.buf.contents : NULL;
    const uint32_t drawCount = hasExt ? meTbl[0] : 0u, extCount = hasExt ? meTbl[1] : 0u;
    const uint32_t *extOfDraw = hasExt ? (meTbl + BS_MAT_EXT_HEADER_WORDS) : NULL;
    const BsMatExt *recs = hasExt ? (const BsMatExt *)(meTbl + meTbl[2]) : NULL;
    const bool moving = bs_traversal(frame) != BsStatic;
    const BsObject *objects = frame->objects.contents;
    const MTLAccelerationStructureInstanceDescriptor *sDesc = frame->descriptors.contents;
    const MTLAccelerationStructureMotionInstanceDescriptor *mDesc = frame->descriptors.contents;
    const NSUInteger descBytes = frame->count * sizeof(MTLAccelerationStructureInstanceDescriptor);
    NSMutableData *descData = [NSMutableData dataWithLength:descBytes];
    uint32_t *remap = malloc(nMeshes * sizeof(uint32_t));
    if (!descData || !remap) {
        free(remap);
        return bs_trace_err(err, cap, "Scene3D plume shadow scratch allocation failed");
    }
    memset(remap, 0xff, nMeshes * sizeof(uint32_t));
    NSMutableArray<BsAccel> *compact = [NSMutableArray array];
    MTLAccelerationStructureInstanceDescriptor *dst = descData.mutableBytes;
    NSUInteger casters = 0;
    uint32_t casterFlags = 0u;
    for (NSUInteger j = 0; j < frame->count; ++j) {
        const BsObject *o = objects + j;
        const uint32_t srcMask = moving ? mDesc[j].mask : sDesc[j].mask;
        const uint32_t blasIdx = moving ? mDesc[j].accelerationStructureIndex : sDesc[j].accelerationStructureIndex;
        dst[j].options = MTLAccelerationStructureInstanceOptionOpaque;
        if (blasIdx < nMeshes && plume_shadow_is_caster(frame, o, srcMask, extOfDraw, drawCount, recs, extCount)) {
            if (remap[blasIdx] == UINT32_MAX) {
                remap[blasIdx] = (uint32_t)compact.count;
                [compact addObject:bank.meshes[blasIdx]];
            }
            dst[j].mask = 2u;
            dst[j].accelerationStructureIndex = remap[blasIdx];
            if (!moving) {
                dst[j].transformationMatrix = sDesc[j].transformationMatrix;
            } else {
                BsPose pose = bs_midpose(o);
                for (int c = 0; c < 4; ++c)
                    memcpy(&dst[j].transformationMatrix.columns[c], &pose.columns[c], 3 * sizeof(float));
            }
            if (o->finish.w == BS_DRAW_INSTANCE && (((uint32_t)o->origin.w >> 1u) & 255u) != 0u)
                casterFlags |= 1u;
            if (bs_culls_backfaces(o)) casterFlags |= 2u;
            ++casters;
        } else {
            // Keep instance_id aligned with frame->objects for shadow_group lookup.
            dst[j].transformationMatrix.columns[0].x = 1.f;
            dst[j].transformationMatrix.columns[1].y = 1.f;
            dst[j].transformationMatrix.columns[2].z = 1.f;
        }
    }
    free(remap);
    if (!casters) return plume_shadow_empty(cb, out, err, cap);
    id<MTLDevice> dev = cb.device;
    out->meta = simd_make_uint4(1u, ignLo, ignHi, casterFlags);
    if (g_shCache.tree && g_shCache.dev == dev && g_shCache.gen == bank.gen &&
        [g_shCache.descs isEqualToData:descData] && [g_shCache.blas isEqualToArray:compact]) {
        out->tree = g_shCache.tree; out->blas = g_shCache.blas; return true;
    }
    id<MTLBuffer> db = [dev newBufferWithBytes:descData.bytes length:descBytes options:MTLResourceStorageModeShared];
    if (!db) return bs_trace_err(err, cap, "Scene3D plume shadow descriptor allocation failed");
    MTLInstanceAccelerationStructureDescriptor *desc = [MTLInstanceAccelerationStructureDescriptor descriptor];
    desc.instancedAccelerationStructures = compact;
    desc.instanceCount = frame->count;
    desc.instanceDescriptorBuffer = db;
    desc.usage = MTLAccelerationStructureUsagePreferFastBuild;
    BsAccel tree = bs_trace_build(cb, desc, err, cap);
    if (!tree) return false;
    g_shPending = (BsPlumeShadowCache){
        .dev = dev, .gen = bank.gen, .tree = tree, .blas = [compact copy], .descs = [descData copy]
    };
    out->tree = tree; out->blas = g_shPending.blas;
    return true;
}

void bs_plume_shadow_bind(id<MTLCommandBuffer> cb, id<MTLComputeCommandEncoder> ce,
                          const BsPlumeShadow *sh, id<MTLBuffer> objects) {
    bs_trace_accel_wait(cb, ce);
    if (objects) [ce setBuffer:objects offset:0 atIndex:3];
    [ce setAccelerationStructure:sh->tree atBufferIndex:4];
    [ce useResource:sh->tree usage:MTLResourceUsageRead];
    const NSUInteger n = sh->blas.count;
    id<MTLResource> __unsafe_unretained buf[256];
    for (NSUInteger off = 0; off < n; off += 256u) {
        const NSUInteger chunk = MIN(n - off, (NSUInteger)256u);
        [sh->blas getObjects:(id __unsafe_unretained *)buf range:NSMakeRange(off, chunk)];
        [ce useResources:buf count:chunk usage:MTLResourceUsageRead];
    }
    [ce setBytes:&sh->meta length:sizeof(sh->meta) atIndex:5];
    bs_maps_bind(ce);
    [ce setBytes:sh->lightObj length:sizeof(sh->lightObj) atIndex:7];
    const BsTraceBank bank = bs_trace_bank();
    [ce setBuffer:bank.vertices ?: objects offset:0 atIndex:8];
    [ce setBuffer:bank.indices ?: objects offset:0 atIndex:9];
}

#pragma GCC visibility pop
