// Symmetric multi-frame temporal-merge ring (rigid and same-topology deforming meshes).
// All access is under the canvas lock; shares texture and pose helpers with pathtrace_history_mac.m.
#import "pathtrace_history_internal.h"
#import <CommonCrypto/CommonDigest.h>
#include <stdio.h>
#include <stdlib.h>
#include "temporal_packet.h"

#pragma GCC visibility push(hidden)

// Static Groom3D strands reproject rigidly via instance pose and match by
// instance ID + depth band in resolve_merge_deform (points.w = 3).
enum { BsMergeGroom = 3u };

typedef struct {
    NSData *keys[BsMergeSlots];
    NSData *sideKey, *deformKey;
    id<MTLBuffer> cameras, poses, deformTable, emptyBuf;
    id<MTLBuffer> slotVerts[BsMergeSlots];
    id<MTLTexture> color, albedo, surfaces, labels, points, endpoints, signatures;
    unsigned control;
} MergeRing;
static MergeRing merge;
static id<MTLComputePipelineState> packMerge, resolveMerge, packMergeDeform, resolveMergeDeform;

void bs_merge_forget(void) {
    for (NSUInteger i=0;i<BsMergeSlots;++i) {
        merge.keys[i]=nil;
        merge.slotVerts[i]=nil;
    }
    merge.sideKey=nil;
    merge.deformKey=nil;
}

// Unlike the causal ring, ticks on opposite sides of a loop may collide
// modulo any cache size. Pin every hit before assigning the missing slots.
static bool allocate_merge(uint32_t w, uint32_t h, NSUInteger count, unsigned control) {
    if (merge.color.width==w && merge.color.height==h &&
        merge.poses.length==count*BsMergeSlots*sizeof(BsPose) && merge.control==control) return true;
    merge=(MergeRing){0};
    MergeRing r={.control=control};
    r.cameras=bs_trace_shared(NULL,BsMergeSlots*BsCameraFloats*sizeof(float));
    r.poses=bs_trace_shared(NULL,count*BsMergeSlots*sizeof(BsPose));
    r.color=bs_history_texture(MTLPixelFormatRGBA16Float,w,h,BsMergeSlots);
    r.albedo=bs_history_texture(MTLPixelFormatRGBA16Float,w,h,BsMergeSlots);
    r.surfaces=bs_history_texture(MTLPixelFormatRGBA16Float,w,h,BsMergeSlots);
    r.labels=bs_history_texture(MTLPixelFormatRG32Uint,w,h,BsMergeSlots);
    r.points=bs_history_texture(MTLPixelFormatRGBA32Float,w,h,BsMergeSlots);
    r.endpoints=bs_history_texture(MTLPixelFormatRGBA32Float,w,h,BsMergeSlots);
    r.signatures=bs_history_texture(MTLPixelFormatRG32Uint,w,h,BsMergeSlots);
    if (!r.cameras || !r.poses || !r.color || !r.albedo || !r.surfaces || !r.labels ||
        !r.points || !r.endpoints || !r.signatures) return false;
    merge=r;
    return true;
}

// Exact key for the active MatExt and Medium3D side tables. Uses authored
// Medium3D words (mapIndex) rather than transient GPU volume slot indices.
static NSData *merge_side_key(const BsTrace *frame) {
    const uint64_t meLen=(frame->matExt.extCount && frame->matExt.buf) ? (uint64_t)frame->matExt.buf.length : 0u;
    const uint64_t medLen=(frame->mediums.count && frame->mediums.raw) ? (uint64_t)frame->mediums.raw.length : 0u;
    if (!meLen && !medLen) return nil;
    NSMutableData *key=[NSMutableData dataWithCapacity:(NSUInteger)(2u*sizeof(uint64_t)+meLen+medLen)];
    [key appendBytes:&meLen length:sizeof(meLen)];
    [key appendBytes:&medLen length:sizeof(medLen)];
    if (meLen) [key appendBytes:frame->matExt.buf.contents length:(NSUInteger)meLen];
    if (medLen) [key appendBytes:frame->mediums.raw.bytes length:(NSUInteger)medLen];
    return key;
}

// Mirror bs_history_compatible(..., true) while allowing a non-emissive,
// non-burning BS_DRAW_INSTANCE to swap BS_DRAW_MESH_SLOT across frames
// (e.g. baked per-frame shutter_mesh or tearing cloth). Same-topology swaps
// reproject by (primitive_id, barycentrics); mismatched topologies are
// rejected per-pixel in bs_merge_resolve so surrounding static surfaces merge.
static unsigned merge_first_diff(const float *a, const float *b, unsigned start, unsigned end) {
    for (unsigned i=start; i<end; ++i)
        if (memcmp(a+i,b+i,sizeof(float))!=0) return i;
    return start;
}

static bool merge_break_cam(const float *now, const float *old, bool log, const char *field) {
    if (log) fprintf(stderr, "trace: merge break f%u vs f%u: camera %s\n",
                     (unsigned)now[BS_CAM_SAMPLE_TICK], (unsigned)old[BS_CAM_SAMPLE_TICK], field);
    return false;
}

static bool merge_break_draw(const float *now, const float *old, bool log,
                             size_t draw, const char *role, float kind, unsigned word) {
    if (log) fprintf(stderr, "trace: merge break f%u vs f%u: draw %zu (%s kind=%g) word %u\n",
                     (unsigned)now[BS_CAM_SAMPLE_TICK], (unsigned)old[BS_CAM_SAMPLE_TICK],
                     draw, role, kind, word);
    return false;
}

static bool merge_packet_compatible(const float *now, const float *old, size_t count, bool log) {
    if (memcmp(now+BS_CAM_SKY_R,old+BS_CAM_SKY_R,3*sizeof(float))) return merge_break_cam(now,old,log,"sky");
    if (memcmp(now+BS_CAM_BOUNCES,old+BS_CAM_BOUNCES,4*sizeof(float))) return merge_break_cam(now,old,log,"limits");
    if (memcmp(now+BS_CAM_ZENITH_R,old+BS_CAM_ZENITH_R,20*sizeof(float))) return merge_break_cam(now,old,log,"env");
    if (memcmp(now+BS_CAM_PROBE_X,old+BS_CAM_PROBE_X,8*sizeof(float))) return merge_break_cam(now,old,log,"probes");
    if (memcmp(now+BS_CAM_AIR_BOX_X,old+BS_CAM_AIR_BOX_X,8*sizeof(float))) return merge_break_cam(now,old,log,"air_box");
    if (now[BS_CAM_SPLIT_GLASS]!=old[BS_CAM_SPLIT_GLASS]) return merge_break_cam(now,old,log,"split_glass");
    if (now[BS_CAM_IN_FILTER_GLOSSY]!=old[BS_CAM_IN_FILTER_GLOSSY]) return merge_break_cam(now,old,log,"filter_glossy");
    for (size_t j=0; j<count; ++j) {
        const float *a=now+BsHistoryCameraWords+j*BsHistoryDrawWords;
        const float *b=old+BsHistoryCameraWords+j*BsHistoryDrawWords;
        float kind=a[BS_DRAW_KIND_SLOT];
        if (kind>0 || kind==BS_DRAW_LENS || kind==BS_DRAW_FOG || kind==BS_DRAW_CRYO ||
            kind==BS_DRAW_PLUME || kind==BS_DRAW_MIST || kind==BS_DRAW_CONTACT_SHADOWS ||
            a[BS_DRAW_FIRE_SLOT]) {
            if (memcmp(a,b,BsHistoryDrawWords*sizeof(float))) {
                const char *role=kind>0 ? "light" : (a[BS_DRAW_FIRE_SLOT] ? "fire" : "field");
                return merge_break_draw(now,old,log,j,role,kind,
                                        log ? merge_first_diff(a,b,0,BsHistoryDrawWords) : 0u);
            }
            continue;
        }
        for (unsigned i=3; i<16; i+=4) {
            if (a[i]!=b[i]) return merge_break_draw(now,old,log,j,"pose-tag",kind,i);
            if (a[BS_DRAW_CLOSE_OFFSET+i]!=b[BS_DRAW_CLOSE_OFFSET+i])
                return merge_break_draw(now,old,log,j,"pose-tag",kind,BS_DRAW_CLOSE_OFFSET+i);
        }
        const bool allowMeshSwap = kind==BS_DRAW_INSTANCE && a[20]==0.f && a[21]==0.f && a[22]==0.f;
        if (allowMeshSwap) {
            // Compare 16..55 excluding BS_DRAW_MESH_SLOT (30).
            if (memcmp(a+16,b+16,(BS_DRAW_MESH_SLOT-16)*sizeof(float)))
                return merge_break_draw(now,old,log,j,"material",kind,
                                        log ? merge_first_diff(a,b,16,BS_DRAW_MESH_SLOT) : 0u);
            if (memcmp(a+BS_DRAW_MESH_SLOT+1,b+BS_DRAW_MESH_SLOT+1,(56-(BS_DRAW_MESH_SLOT+1))*sizeof(float)))
                return merge_break_draw(now,old,log,j,"material",kind,
                                        log ? merge_first_diff(a,b,BS_DRAW_MESH_SLOT+1,56) : 0u);
        } else if (memcmp(a+16,b+16,40*sizeof(float))) {
            return merge_break_draw(now,old,log,j,"material",kind,
                                    log ? merge_first_diff(a,b,16,56) : 0u);
        }
        if (memcmp(a+BS_DRAW_CTL_OFFSET,b+BS_DRAW_CTL_OFFSET,(BsHistoryDrawWords-BS_DRAW_CTL_OFFSET)*sizeof(float)))
            return merge_break_draw(now,old,log,j,"control",kind,
                                    log ? merge_first_diff(a,b,BS_DRAW_CTL_OFFSET,BsHistoryDrawWords) : 0u);
    }
    return true;
}

// Heterogeneous Medium3D instances are shaded in object-local space and cast
// volumetric shadows and in-scattering; treat a moving container as a cut,
// matching plume, mist and cryo records in bs_history_compatible.
static bool merge_compatible(const BsTrace *frame, const float *now, const float *other, bool log) {
    if (!merge_packet_compatible(now,other,frame->count,log)) return false;
    if (!frame->mediums.count || !frame->matExt.extCount || !frame->matExt.buf) return true;
    const uint32_t *tbl=(const uint32_t *)frame->matExt.buf.contents;
    const uint32_t *extOfDraw=tbl+BS_MAT_EXT_HEADER_WORDS;
    const BsMatExt *recs=(const BsMatExt *)(tbl+tbl[2]);
    const NSUInteger limit=MIN(frame->count,(NSUInteger)frame->matExt.drawCount);
    for (NSUInteger j=0;j<limit;++j) {
        const uint32_t extId=extOfDraw[j];
        if (!extId || !recs[extId-1u].medium_id) continue;
        const float *a=now+BsCameraFloats+j*BsInstanceFloats;
        const float *b=other+BsCameraFloats+j*BsInstanceFloats;
        if (memcmp(a,b,BsInstanceFloats*sizeof(float))!=0)
            return merge_break_draw(now,other,log,j,"medium",a[BS_DRAW_KIND_SLOT],
                                    log ? merge_first_diff(a,b,0,BsInstanceFloats) : 0u);
    }
    return true;
}

static bool patch_contains_mesh(const BsVertexPatch *patch, uint32_t mesh) {
    if (!patch || !patch->data || !patch->length) return false;
    if (patch->mesh != BsPatchMultiTag) return patch->mesh == mesh;
    if (patch->length < 4) return false;
    uint32_t nrec=0; memcpy(&nrec, patch->data+1, sizeof(nrec));
    uint64_t at=4;
    for (uint32_t r=0; r<nrec && patch->length-at>=4; ++r) {
        uint32_t hdr[4]; memcpy(hdr, patch->data+at, sizeof(hdr));
        if (hdr[0]==mesh) return true;
        const uint64_t blocks=(uint64_t)hdr[2]+((hdr[3]&1u) ? 1u : 0u);
        at += 4 + blocks*(uint64_t)hdr[1]*8u;
    }
    return false;
}

static NSData *merge_classify_deform(const BsTrace *frame, const float *p, NSUInteger n,
                                     uint32_t first, uint32_t last, uint32_t center,
                                     const BsVertexPatch *patches, bool *outHasDeform) {
    *outHasDeform=false;
    BsTraceBank bank=bs_trace_bank();
    const uint32_t *s=bank.ranges.bytes;
    const NSUInteger meshCount=bank.ranges.length/16;
    const float *vb=bank.vertices ? (const float *)bank.vertices.contents : NULL;
    const float *now=p+center*n;
    bool pyro=false;
    for (NSUInteger j=0;j<frame->count;++j) {
        const float *q=now+BsCameraFloats+j*BsInstanceFloats;
        if (q[BS_DRAW_KIND_SLOT]==BS_DRAW_PLUME && q[BS_PLUME_RESOLUTION]>0) { pyro=true; break; }
    }
    NSMutableData *modes=[NSMutableData dataWithLength:frame->count];
    if (!modes) return nil;
    uint8_t *out=modes.mutableBytes;
    for (NSUInteger j=0;j<frame->count;++j) {
        const float *q=now+BsCameraFloats+j*BsInstanceFloats;
        const float kind=q[BS_DRAW_KIND_SLOT];
        if (bs_trace_is_field(kind, q[BS_DRAW_CTL_OFFSET+7])) continue;
        const float mf=q[BS_DRAW_MESH_SLOT];
        if (!(mf>=0 && mf<(float)meshCount && floorf(mf)==mf)) continue;
        const uint32_t m=(uint32_t)mf;
        const uint32_t tag=s[4*m+1];
        bool swapped=false, anyGroom=false;
        for (uint32_t k=first;k<=last;++k) {
            const float *qk=p+k*n+BsCameraFloats+j*BsInstanceFloats;
            const float mkf=qk[BS_DRAW_MESH_SLOT];
            if (mkf!=mf) swapped=true;
            if (mkf>=0 && mkf<(float)meshCount && floorf(mkf)==mkf && (s[4*(uint32_t)mkf+1]&BsGroom))
                anyGroom=true;
        }
        if (tag & BsGroom) {
            const bool isStatic=vb && bs_groom_is_static(vb+(NSUInteger)s[4*m]*8u, tag&BsCountMask, s[4*m+3]);
            out[j]=(isStatic && !swapped) ? BsMergeGroom : BsMergeReject;
            *outHasDeform=true;
        } else if (anyGroom || (pyro && kind==BS_DRAW_INSTANCE && q[BsCloseOffset+3]==4)) {
            out[j]=BsMergeReject; *outHasDeform=true;
        } else {
            bool patched=false;
            for (uint32_t k=first;k<=last && !patched;++k)
                patched=patch_contains_mesh(&patches[k], m);
            if (patched || (tag & BsTwoPoses) || swapped) {
                out[j]=BsMergeDeformable; *outHasDeform=true;
            }
        }
    }
    return *outHasDeform ? modes : nil;
}

static void merge_patch_digest(const BsVertexPatch *patch, uint8_t out[32]) {
    memset(out, 0, 32);
    if (!patch || !patch->data || !patch->length) return;
    CC_SHA256_CTX ctx;
    if (!CC_SHA256_Init(&ctx)) return;
    const uint8_t *bytes=(const uint8_t *)patch->data;
    uint64_t rem=patch->length*sizeof(float);
    while (rem>0) {
        const CC_LONG chunk=(CC_LONG)MIN(rem,(uint64_t)0x40000000u);
        CC_SHA256_Update(&ctx, bytes, chunk);
        bytes+=chunk; rem-=chunk;
    }
    CC_SHA256_Final(out, &ctx);
}

static NSData *merge_slot_key(const BsMergePlan *plan, uint32_t i, NSUInteger n) {
    const NSUInteger pbytes=n*sizeof(float);
    const BsVertexPatch *patch=&plan->patch[i];
    if (!patch->data) return [NSData dataWithBytes:plan->packet[i] length:pbytes];
    const uint32_t mesh=patch->mesh;
    const uint64_t len=patch->length;
    NSMutableData *key=[NSMutableData dataWithCapacity:pbytes+sizeof(mesh)+sizeof(len)+32];
    [key appendBytes:plan->packet[i] length:pbytes];
    [key appendBytes:&mesh length:sizeof(mesh)];
    [key appendBytes:&len length:sizeof(len)];
    [key appendBytes:plan->patchDigest[i] length:32];
    return key;
}

static bool merge_key_matches(NSData *key, const BsMergePlan *plan, uint32_t i, NSUInteger n) {
    const NSUInteger pbytes=n*sizeof(float);
    const BsVertexPatch *patch=&plan->patch[i];
    if (!patch->data) return key.length==pbytes && !memcmp(key.bytes,plan->packet[i],pbytes);
    const NSUInteger want=pbytes+sizeof(uint32_t)+sizeof(uint64_t)+32;
    if (key.length!=want) return false;
    const uint8_t *b=key.bytes;
    const uint32_t mesh=patch->mesh;
    const uint64_t len=patch->length;
    return !memcmp(b,plan->packet[i],pbytes) &&
           !memcmp(b+pbytes,&mesh,sizeof(mesh)) &&
           !memcmp(b+pbytes+sizeof(mesh),&len,sizeof(len)) &&
           !memcmp(b+pbytes+sizeof(mesh)+sizeof(len),plan->patchDigest[i],32);
}

bool bs_merge_plan(BsMergePlan *plan, const BsTrace *frame, BsFeatures *f,
                   uint32_t w, uint32_t h, char *err, size_t cap) {
    if (!allocate_merge(w,h,frame->count,frame->control))
        return bs_trace_err(err,cap,"Scene3D merge cache allocation failed");
    NSData *side=merge_side_key(frame);
    bool sameSide=(!side && !merge.sideKey) || (side && merge.sideKey && [side isEqualToData:merge.sideKey]);
    if (!sameSide) {
        for (NSUInteger i=0;i<BsMergeSlots;++i) merge.keys[i]=nil;
        merge.sideKey=side;
    }
    if (!bs_history_prepare_guides(f,w,h,err,cap)) return false;
    BsVertexPatch allPatches[BsMergeSlots]={0};
    if (frame->mergePatches &&
        !bs_trace_parse_patch_window(frame->mergePatches.bytes, frame->mergePatches.length/sizeof(float),
                                     frame->mergeCount, allPatches, err, cap))
        return false;
    const float *p=frame->window.bytes;
    NSUInteger n=BsCameraFloats+frame->count*BsInstanceFloats;
    uint32_t center=frame->mergeCenter, first=center, last=center;
    const float *now=p+center*n;
    // Treat relights and incompatible draw records as additional cuts.
    const bool logBreak=getenv("BLOODSHOT_GPU_INFO")!=NULL;
    while (first && merge_compatible(frame,now,p+(first-1)*n,logBreak)) --first;
    while (last+1<frame->mergeCount && merge_compatible(frame,now,p+(last+1)*n,logBreak)) ++last;
    bool hasDeform=false;
    NSData *deformKey=merge_classify_deform(frame,p,n,first,last,center,allPatches,&hasDeform);
    bool sameDeform=(!deformKey && !merge.deformKey) ||
                    (deformKey && merge.deformKey && [deformKey isEqualToData:merge.deformKey]);
    if (!sameDeform) {
        for (NSUInteger i=0;i<BsMergeSlots;++i) { merge.keys[i]=nil; merge.slotVerts[i]=nil; }
        merge.deformKey=deformKey;
    }
    if (hasDeform) {
        const NSUInteger tblBytes=frame->count*BsMergeSlots*sizeof(BsMergeDeform);
        if (!merge.deformTable || merge.deformTable.length!=tblBytes)
            merge.deformTable=bs_trace_shared(NULL,tblBytes);
        if (!merge.emptyBuf) merge.emptyBuf=bs_trace_shared(NULL,16);
        if (!merge.deformTable || !merge.emptyBuf)
            return bs_trace_err(err,cap,"Scene3D merge deform allocation failed");
        if (!packMergeDeform) packMergeDeform=bs_metal_compile_pipeline(bs_trace_svgf_msl(),@"pack_merge_deform",err,cap);
        if (!packMergeDeform) return false;
        if (!resolveMergeDeform) resolveMergeDeform=bs_metal_compile_pipeline(bs_trace_svgf_msl(),@"resolve_merge_deform",err,cap);
        if (!resolveMergeDeform) return false;
    } else {
        if (!packMerge) packMerge=bs_metal_compile_pipeline(bs_trace_svgf_msl(),@"pack_merge",err,cap);
        if (!packMerge) return false;
        if (!resolveMerge) resolveMerge=bs_metal_compile_pipeline(bs_trace_svgf_msl(),@"resolve_merge",err,cap);
        if (!resolveMerge) return false;
    }
    plan->hasDeform=hasDeform;
    plan->deformModes=deformKey;
    BsMergeWindow *win=&plan->window;
    win->count=last-first+1;
    win->center=center-first;
    win->objects=(uint32_t)frame->count;
    bool pinned[BsMergeSlots]={0};
    for (uint32_t i=0;i<win->count;++i) {
        plan->packet[i]=p+(first+i)*n;
        plan->patch[i]=allPatches[first+i];
        merge_patch_digest(&plan->patch[i], plan->patchDigest[i]);
        for (uint32_t j=0;j<BsMergeSlots;++j) {
            if (!pinned[j] && merge_key_matches(merge.keys[j],plan,i,n)) {
                pinned[j]=plan->hit[i]=true;
                win->slot[i]=j;
                break;
            }
        }
    }
    uint32_t freeSlot=0;
    for (uint32_t i=0;i<win->count;++i) if (!plan->hit[i]) {
        while (pinned[freeSlot]) ++freeSlot;
        win->slot[i]=freeSlot++;
    }
    return true;
}

void bs_merge_accept(const BsMergePlan *plan) {
    NSUInteger n=BsCameraFloats+(NSUInteger)plan->window.objects*BsInstanceFloats;
    merge.keys[plan->window.slot[plan->index]]=merge_slot_key(plan,plan->index,n);
}

static bool store_deform_slot(const BsMergePlan *plan, const BsTrace *frame, uint32_t slot,
                              const BsTraceBank *bank, char *err, size_t cap) {
    const NSUInteger count=frame->count;
    const uint8_t *modes=plan->deformModes.bytes;
    const BsObject *objects=frame->objects.contents;
    BsMergeDeform *tbl=(BsMergeDeform *)merge.deformTable.contents+slot*count;
    memset(tbl, 0, count*sizeof(BsMergeDeform));
    const NSUInteger bankVerts=bank->vertices ? bank->vertices.length/32u : 0u;
    const NSUInteger bankIdx=bank->indices ? bank->indices.length/4u : 0u;
    // Deduplicate shared mesh spans across multiple instances of one deforming mesh.
    NSMutableData *seenData=[NSMutableData dataWithCapacity:count*sizeof(simd_uint4)];
    uint64_t totalVerts=0;
    for (NSUInteger j=0;j<count;++j) {
        const BsObject *o=objects+j;
        const uint32_t drawId=o->label.x;
        if (drawId>=count) continue;
        uint32_t mode=modes[drawId];
        if (mode==BsMergeRigid) continue;
        if (mode==BsMergeReject || mode==BsMergeGroom) { tbl[drawId].mode=mode; continue; }
        const uint32_t tag=o->span.y, n=tag&BsCountMask, icount=o->span.w;
        const NSUInteger sv=bs_span_vertices(tag);
        if ((tag&BsGroom) || !n || !icount || (icount%3u) ||
            (NSUInteger)o->span.x>bankVerts || sv>bankVerts-(NSUInteger)o->span.x ||
            (NSUInteger)o->span.z>bankIdx || icount>bankIdx-(NSUInteger)o->span.z) {
            tbl[drawId].mode=BsMergeReject;
            continue;
        }
        const simd_uint4 *seen=seenData.bytes;
        const NSUInteger nseen=seenData.length/sizeof(simd_uint4);
        uint32_t vOff=UINT32_MAX;
        for (NSUInteger k=0;k<nseen;++k) {
            if (seen[k].x==o->span.x && seen[k].y==tag) { vOff=seen[k].z; break; }
        }
        if (vOff==UINT32_MAX) {
            if (totalVerts+n>UINT32_MAX/3u)
                return bs_trace_err(err,cap,"Scene3D merge deform vertex overflow");
            vOff=(uint32_t)totalVerts;
            totalVerts+=n;
            simd_uint4 rec={o->span.x, tag, vOff, n};
            [seenData appendBytes:&rec length:sizeof(rec)];
        }
        tbl[drawId]=(BsMergeDeform){
            .vOffset=vOff, .vCount=n, .iOffset=o->span.z, .triCount=icount/3u,
            .mode=BsMergeDeformable, .compat=0u,
        };
    }
    if (totalVerts==0) return true;
    const uint64_t bytes=totalVerts*3u*sizeof(float);
    if (!merge.slotVerts[slot] || merge.slotVerts[slot].length<(NSUInteger)bytes) {
        merge.slotVerts[slot]=bs_trace_shared(NULL,(NSUInteger)bytes);
        if (!merge.slotVerts[slot])
            return bs_trace_err(err,cap,"Scene3D merge deform buffer allocation failed");
    }
    const float *src=(const float *)bank->vertices.contents;
    float *dst=(float *)merge.slotVerts[slot].contents;
    const simd_uint4 *seen=seenData.bytes;
    const NSUInteger nseen=seenData.length/sizeof(simd_uint4);
    for (NSUInteger k=0;k<nseen;++k) {
        const NSUInteger first=seen[k].x, n=seen[k].w;
        const bool pair=(seen[k].y&BsTwoPoses)!=0;
        const float *a=src+first*8u;
        float *out=dst+(NSUInteger)seen[k].z*3u;
        if (pair) {
            const float *b=a+n*8u;
            for (NSUInteger v=0;v<n;++v) {
                out[3*v+0]=0.5f*(a[8*v+0]+b[8*v+0]);
                out[3*v+1]=0.5f*(a[8*v+1]+b[8*v+1]);
                out[3*v+2]=0.5f*(a[8*v+2]+b[8*v+2]);
            }
        } else {
            for (NSUInteger v=0;v<n;++v) {
                out[3*v+0]=a[8*v+0];
                out[3*v+1]=a[8*v+1];
                out[3*v+2]=a[8*v+2];
            }
        }
    }
    return true;
}

bool bs_merge_store(id<MTLCommandBuffer> cb, const BsMergePlan *plan, const BsTrace *frame,
                    BsFeatures *f, id<MTLTexture> diff, id<MTLTexture> spec, id<MTLTexture> front,
                    id<MTLTexture> albedo, id<MTLTexture> guide, char *err, size_t cap) {
    uint32_t slot=plan->window.slot[plan->index];
    merge.keys[slot]=nil;
    bs_history_store_poses(frame,slot,merge.poses,merge.cameras);
    BsTraceBank bank={0};
    if (plan->hasDeform) {
        bank=bs_trace_bank();
        if (!store_deform_slot(plan,frame,slot,&bank,err,cap)) return false;
    }
    id<MTLBlitCommandEncoder> enc=bs_metal_blit(cb,"Scene3D merge guides",err,cap);
    if (!enc) return false;
    bs_history_archive(enc,albedo,merge.albedo,slot);
    bs_history_archive(enc,guide,merge.surfaces,slot);
    bs_history_archive(enc,f->idPair,merge.labels,slot);
    bs_history_archive(enc,f->endpoint,merge.endpoints,slot);
    bs_history_archive(enc,f->signature,merge.signatures,slot);
    [enc endEncoding];
    id<MTLComputeCommandEncoder> ce=bs_metal_compute(cb,"Scene3D raw merge exposure",err,cap);
    if (!ce) return false;
    [ce setComputePipelineState:plan->hasDeform ? packMergeDeform : packMerge];
    [ce setBuffer:frame->objects offset:0 atIndex:0];
    simd_uint4 info={slot,plan->window.objects,spec!=nil,front!=nil};
    [ce setBytes:&info length:sizeof(info) atIndex:1];
    if (plan->hasDeform) {
        [ce setBuffer:merge.deformTable offset:(NSUInteger)slot*frame->count*sizeof(BsMergeDeform) atIndex:2];
        [ce setBuffer:frame->burnVertices ?: bank.vertices offset:0 atIndex:3];
        [ce setBuffer:frame->groomIndices ?: bank.indices offset:0 atIndex:4];
    }
    [ce setTexture:diff atIndex:0];
    [ce setTexture:spec ?: diff atIndex:1];
    [ce setTexture:front ?: diff atIndex:2];
    [ce setTexture:albedo atIndex:3];
    [ce setTexture:f->localPoint atIndex:4];
    [ce setTexture:f->idPair atIndex:5];
    [ce setTexture:merge.color atIndex:6];
    [ce setTexture:merge.points atIndex:7];
    return bs_metal_dispatch(ce,diff.width,diff.height);
}

bool bs_merge_resolve(id<MTLCommandBuffer> cb, const BsMergePlan *plan, id<MTLTexture> dst,
                      id<MTLTexture> albedo, id<MTLTexture> guide, char *err, size_t cap) {
    BsTraceBank bank={0};
    if (plan->hasDeform) {
        bank=bs_trace_bank();
        const uint32_t *idx=bank.indices ? (const uint32_t *)bank.indices.contents : NULL;
        const NSUInteger bankIdx=bank.indices ? bank.indices.length/4u : 0u;
        const NSUInteger count=plan->window.objects;
        const uint32_t here=plan->window.slot[plan->window.center];
        BsMergeDeform *tbl=(BsMergeDeform *)merge.deformTable.contents;
        for (uint32_t i=0;i<plan->window.count;++i) {
            if (i==plan->window.center) continue;
            const uint32_t slot=plan->window.slot[i];
            for (NSUInteger j=0;j<count;++j) {
                const BsMergeDeform *dh=&tbl[here*count+j];
                BsMergeDeform *dk=&tbl[slot*count+j];
                bool ok=dh->mode==BsMergeDeformable && dk->mode==BsMergeDeformable &&
                        dh->vCount>0 && dh->vCount==dk->vCount && dh->triCount==dk->triCount &&
                        idx && (uint64_t)dh->iOffset+(uint64_t)dh->triCount*3u<=bankIdx &&
                        (uint64_t)dk->iOffset+(uint64_t)dk->triCount*3u<=bankIdx &&
                        (dh->iOffset==dk->iOffset ||
                         memcmp(idx+dh->iOffset, idx+dk->iOffset, (size_t)dh->triCount*3u*sizeof(uint32_t))==0);
                dk->compat=ok ? 1u : 0u;
            }
        }
    }
    id<MTLComputeCommandEncoder> ce=bs_metal_compute(cb,"Scene3D symmetric merge",err,cap);
    if (!ce) return false;
    [ce setComputePipelineState:plan->hasDeform ? resolveMergeDeform : resolveMerge];
    [ce setBuffer:merge.cameras offset:0 atIndex:0];
    [ce setBuffer:merge.poses offset:0 atIndex:1];
    [ce setBytes:&plan->window length:sizeof(plan->window) atIndex:2];
    if (plan->hasDeform) {
        [ce setBuffer:merge.deformTable offset:0 atIndex:3];
        [ce setBuffer:bank.indices ?: merge.emptyBuf offset:0 atIndex:4];
        for (uint32_t s=0;s<BsMergeSlots;++s)
            [ce setBuffer:merge.slotVerts[s] ?: merge.emptyBuf offset:0 atIndex:5+s];
    }
    [ce setTexture:merge.color atIndex:0];
    [ce setTexture:merge.albedo atIndex:1];
    [ce setTexture:merge.surfaces atIndex:2];
    [ce setTexture:merge.labels atIndex:3];
    [ce setTexture:merge.points atIndex:4];
    [ce setTexture:merge.endpoints atIndex:5];
    [ce setTexture:merge.signatures atIndex:6];
    [ce setTexture:dst atIndex:7];
    [ce setTexture:albedo atIndex:8];
    [ce setTexture:guide atIndex:9];
    return bs_metal_dispatch(ce,dst.width,dst.height);
}
#pragma GCC visibility pop
