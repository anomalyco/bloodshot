// Voxelize the actual fuel, including the curled laminae of foliage. A
// weighted arrival solve runs on that skin only. It cannot cross an empty
// gap: detached islands catch only if the moving gas subsequently heats them.
#import "plume_internal.h"
#include <math.h>
#include <stdlib.h>
#pragma GCC visibility push(hidden)

typedef struct {
    simd_float4 *cells;   // impermeability, wood, leaf, earliest front (seconds)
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

static simd_float3 cell_point(const BsObject *o, const float *p,simd_float3 lo,simd_float3 pitch) {
    return (o->origin.xyz+p[0]*o->x.xyz+p[1]*o->y.xyz+p[2]*o->z.xyz-lo)/pitch;
}

static void stamp(Bed *b,simd_float3 a,simd_float3 c,simd_float3 d,unsigned kind) {
    simd_float3 u=c-a,v=d-a;
    float area=.5f*simd_length(simd_cross(u,v));
    if (!(area>0)) return;
    float reach=fmaxf(simd_length(u-v),fmaxf(simd_length(u),simd_length(v)));
    uint32_t n=(uint32_t)fminf(768.f,fmaxf(1.f,ceilf(1.76f*reach)));
    float weight=area*2.f/((n+1)*(n+2));
    for (uint32_t i=0;i<=n;++i)
        for (uint32_t j=0;j<=n-i;++j) {
        simd_float3 p=a+(u*(float)i+v*(float)j)/(float)n;
        if (!(simd_reduce_min(p)>=0 && p.x<b->n.x && p.y<b->n.y && p.z<b->n.z)) continue;
        uint32_t k=location(b,simd_make_uint3(p.x,p.y,p.z));
        if (kind==1) b->cells[k].x=1;
        else if (kind==2) b->cells[k].y=fminf(1,b->cells[k].y+weight);
        else b->cells[k].z=fminf(1,b->cells[k].z+weight);
    }
}

bool bs_fire_surface(id<MTLTexture> shape, const BsFireBox *box,
                     const BsObject *objects, NSUInteger count,const float *vertices,
                     const uint32_t *indices,char *err,size_t cap) {
    uint32_t volume=(uint32_t)(shape.width*shape.height*shape.depth);
    Bed b={.n=simd_make_uint3(shape.width,shape.height,shape.depth),
           .pitch=box->span.xyz/box->grid.xyz};
    b.cells=calloc(volume,sizeof(simd_float4));
    b.slot=calloc(volume,sizeof(uint32_t));
    b.heap=calloc(volume+1,sizeof(uint32_t));
    bool ok=b.cells && b.slot && b.heap;
    if (!ok) bs_err_set(err,cap,"Scene3D fuel surface allocation failed");
    for (NSUInteger i=0;ok && i<count;++i) {
        const BsObject *o=objects+i;
        if (o->finish.w!=0 || o->closeX.w==0) continue;
        if (o->closeOrigin.w>0 || (o->span.y&BsTwoPoses)) {
            bs_err_set(err,cap,"Scene3D fuel and obstacles require fixed geometry");
            ok=false; break;
        }
        const float *v=vertices+8ul*o->span.x;
        const uint32_t *ix=indices+o->span.z;
        for (NSUInteger j=0;j<o->span.w;j+=3) {
            simd_float3 p[3];
            for (int m=0;m<3;++m)
                p[m]=cell_point(o,v+8ul*ix[j+m],box->lo.xyz,b.pitch);
            stamp(&b,p[0],p[1],p[2],(unsigned)o->closeX.w);
        }
    }
    if (ok) {
        fronts(&b,box);
        NSUInteger row=shape.width*sizeof(simd_float4);
        [shape replaceRegion:MTLRegionMake3D(0,0,0,shape.width,shape.height,shape.depth)
                 mipmapLevel:0 slice:0 withBytes:b.cells bytesPerRow:row bytesPerImage:row*shape.height];
    }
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
BsAccel bs_plume_walls(id<MTLCommandBuffer> cb,const BsTrace *frame,const BsFireBox *box,
                        const float *vertices,const uint32_t *indices) {
    const BsObject *objects=frame->objects.contents;
    simd_float3 lo=box->lo.xyz, hi=lo+box->span.xyz;
    NSMutableData *mesh=[NSMutableData data];
    for (NSUInteger j=0;j<frame->count;++j) {
        const BsObject *o=objects+j;
        if (o->finish.w!=BS_DRAW_INSTANCE || bs_alpha_binding(o)>0 || (o->span.y & BsGroom)) continue;
        BsPose pose=bs_midpose(o);
        const float *v=vertices+8ul*o->span.x;
        const uint32_t *ix=indices+o->span.z;
        NSUInteger step=(o->span.y & BsTwoPoses) ? 8ul*(o->span.y & BsCountMask) : 0;
        for (NSUInteger i=0;i<o->span.w;i+=3) {
            simd_float3 p[3];
            for (int k=0;k<3;++k) {
                const float *a=v+8ul*ix[i+k], *b=a+step;
                p[k]=pose.columns[3].xyz;
                for (int t=0;t<3;++t)
                    p[k]+=.5f*(a[t]+b[t])*pose.columns[t].xyz;
            }
            if (simd_any(simd_max(p[0],simd_max(p[1],p[2]))<lo) ||
                simd_any(simd_min(p[0],simd_min(p[1],p[2]))>hi)) continue;
            [mesh appendBytes:p length:sizeof p];
        }
    }
    // Metal needs a bound structure even for a medium without walls.
    if (!mesh.length) [mesh increaseLengthBy:3*sizeof(simd_float3)];
    id<MTLBuffer> vb=[cb.device newBufferWithBytes:mesh.bytes length:mesh.length options:MTLResourceStorageModeShared];
    if (!vb) return nil;
    MTLAccelerationStructureTriangleGeometryDescriptor *geo=[MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
    geo.vertexBuffer=vb;
    geo.vertexStride=sizeof(simd_float3);
    geo.vertexFormat=MTLAttributeFormatFloat3;
    geo.triangleCount=mesh.length/(3*sizeof(simd_float3));
    geo.opaque=YES;
    MTLPrimitiveAccelerationStructureDescriptor *desc=[MTLPrimitiveAccelerationStructureDescriptor descriptor];
    desc.geometryDescriptors=@[geo];
    return bs_trace_build(cb,desc);
}

#pragma GCC visibility pop
