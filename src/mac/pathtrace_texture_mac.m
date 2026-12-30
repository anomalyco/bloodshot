// The CPU owns the immutable image stream. Map IDs are dense, one-based,
// independent of byte size. Reserve two slots per source because the same
// bytes can supply both sRGB colour and linear data. Upload only used roles.
#import "pathtrace_internal.h"
#import "media_shared.h"
#include "../gpu/pathtrace_map_abi.h"
#include <dispatch/dispatch.h>

#pragma GCC visibility push(hidden)

enum {
    MapSlots=2*BS_MAP_MAX_COUNT,
    FirstImage=BS_MAP_BIND_MODES+1,
    MatExtSlot=FirstImage+MapSlots,
    MediumSlot=MatExtSlot+1,
    FirstVolume=MediumSlot+1,
    PlumeTableSlot=FirstVolume+BS_VOL3D_MAX_COUNT,
    PlumeEmbersSlot=PlumeTableSlot+1,
    FirstPlumeTex=PlumeEmbersSlot+1,
    PlumeTexSlots=BS_PLUME_MAX*BsPlumeTexPerSlot,
    FirstPlumeLut=FirstPlumeTex+PlumeTexSlots,
    LightTreeSlot=FirstPlumeLut+BS_PLUME_MAX,
};
static_assert(LightTreeSlot == 4318, "MapBank.lightTree id");
// Append the per-volume buffers after the existing map layout.
enum { FirstVolumeBounds=LightTreeSlot+1 };
static_assert(FirstVolumeBounds == 4319, "MapBank.volumeBounds id");
static const size_t kMaxPendingBytes = 128u << 20;
static const size_t kMaxDecodeBatchBytes = 256u << 20;
enum { kMaxDecodeBatch = 16 };
static NSData *source;
static uint64_t mapsGen;
static uint32_t offsets[BS_MAP_MAX_COUNT], count;
static id<MTLArgumentEncoder> layout;
static id<MTLBuffer> table;
static id<MTLBuffer> matExtBuf, mediumBuf, plumeTableBuf, plumeEmbersBuf, lightTreeBuf;
static id<MTLTexture> plumeStrong[PlumeTexSlots + BS_PLUME_MAX];
static id<MTLResource> __unsafe_unretained plumeResident[PlumeTexSlots + BS_PLUME_MAX];
static NSUInteger plumeResidentCount;
static id<MTLSamplerState> samplers[BS_MAP_BIND_MODES];
static id<MTLTexture> energy, textures[MapSlots], volTextures[BS_VOL3D_MAX_COUNT];
static id<MTLBuffer> volBounds[BS_VOL3D_MAX_COUNT];
static uint32_t volMapIndex[BS_VOL3D_MAX_COUNT], volCount;
static uint8_t volNonzero[BS_VOL3D_MAX_COUNT]; // bits 0..3: any voxel R/G/B/A > 0
// An animated volume is one bank record per frame. Slots stamped before the
// current frame may be reused; residentRaw position of each slot in volResident.
static uint64_t volStamp[BS_VOL3D_MAX_COUNT], volFrame;
static NSUInteger volResident[BS_VOL3D_MAX_COUNT];
// Flat residency list (energy at 0, then unique images, volumes and bounds) backed by
// strong references in energy, textures[], volTextures[] and volBounds[].
static id<MTLResource> __unsafe_unretained residentRaw[MapSlots + 2*BS_VOL3D_MAX_COUNT + 1];
static NSUInteger residentCount;
// Staged Private textures stay out of textures[]/layout/residentRaw until
// bs_maps_flush completes their single batched upload + mipgen command buffer.
static id<MTLTexture> pending[MapSlots];
static uint32_t pendingSlots[MapSlots], pendingCount;
static bool pendingUnique[MapSlots];
static size_t pendingBytes;
static id<MTLCommandBuffer> pendingCb;
static id<MTLBlitCommandEncoder> pendingBlit;
// Deferred encoded (glTF PNG/JPEG) records, keyed by 0-based map index with
// role bits (1 = linear, 2 = sRGB) so bs_maps_flush decodes each once in parallel.
static uint32_t encIndices[BS_MAP_MAX_COUNT], encCount;
static uint8_t encMask[BS_MAP_MAX_COUNT];

void bs_maps_discard(void) {
    if (pendingBlit) { [pendingBlit endEncoding]; pendingBlit = nil; }
    pendingCb = nil;
    for (uint32_t i = 0; i < pendingCount; ++i) {
        const uint32_t s = pendingSlots[i];
        pending[s] = nil;
        pendingUnique[s] = false;
    }
    pendingCount = 0;
    pendingBytes = 0;
    for (uint32_t i = 0; i < encCount; ++i) encMask[encIndices[i]] = 0;
    encCount = 0;
}

static bool flush_staged(char *err, size_t cap) {
    if (!pendingCount && !pendingCb) return true;
    if (pendingBlit) { [pendingBlit endEncoding]; pendingBlit = nil; }
    id<MTLCommandBuffer> cb = pendingCb;
    pendingCb = nil;
    pendingBytes = 0;
    if (cb && !bs_metal_finish(cb, "Scene3D image mip chain", err, cap)) {
        bs_maps_discard();
        return false;
    }
    for (uint32_t i = 0; i < pendingCount; ++i) {
        const uint32_t s = pendingSlots[i];
        id<MTLTexture> image = pending[s];
        textures[s] = image;
        [layout setTexture:image atIndex:s + FirstImage];
        if (pendingUnique[s]) residentRaw[residentCount++] = image;
        pending[s] = nil;
        pendingUnique[s] = false;
    }
    pendingCount = 0;
    return true;
}

static bool fail(char *err,size_t cap,const char *why) {
    bs_err_set(err,cap,why);
    return false;
}

// The table layout is MapBank in the shared ray library. Keep the same
// binding for pinhole guides, path continuations, probes, photons and air.
static bool setup(char *err,size_t cap) {
    if (table) return true;
    id<MTLDevice> dev=bs_metal_device();
    MTLArgumentDescriptor *s=[MTLArgumentDescriptor argumentDescriptor];
    s.dataType=MTLDataTypeSampler;
    s.index=0;
    s.arrayLength=BS_MAP_BIND_MODES;
    MTLArgumentDescriptor *lut=[MTLArgumentDescriptor argumentDescriptor];
    lut.index=BS_MAP_BIND_MODES;
    lut.dataType=MTLDataTypeTexture;
    lut.textureType=MTLTextureType2DArray;
    MTLArgumentDescriptor *t=[MTLArgumentDescriptor argumentDescriptor];
    t.index=FirstImage;
    t.dataType=MTLDataTypeTexture;
    t.textureType=MTLTextureType2D;
    t.arrayLength=MapSlots;
    MTLArgumentDescriptor *me=[MTLArgumentDescriptor argumentDescriptor];
    me.index=MatExtSlot;
    me.dataType=MTLDataTypePointer;
    MTLArgumentDescriptor *md=[MTLArgumentDescriptor argumentDescriptor];
    md.index=MediumSlot;
    md.dataType=MTLDataTypePointer;
    MTLArgumentDescriptor *vt=[MTLArgumentDescriptor argumentDescriptor];
    vt.index=FirstVolume;
    vt.dataType=MTLDataTypeTexture;
    vt.textureType=MTLTextureType3D;
    vt.arrayLength=BS_VOL3D_MAX_COUNT;
    MTLArgumentDescriptor *pt=[MTLArgumentDescriptor argumentDescriptor];
    pt.index=PlumeTableSlot;
    pt.dataType=MTLDataTypePointer;
    MTLArgumentDescriptor *pe=[MTLArgumentDescriptor argumentDescriptor];
    pe.index=PlumeEmbersSlot;
    pe.dataType=MTLDataTypePointer;
    MTLArgumentDescriptor *px=[MTLArgumentDescriptor argumentDescriptor];
    px.index=FirstPlumeTex;
    px.dataType=MTLDataTypeTexture;
    px.textureType=MTLTextureType3D;
    px.arrayLength=PlumeTexSlots;
    MTLArgumentDescriptor *pl=[MTLArgumentDescriptor argumentDescriptor];
    pl.index=FirstPlumeLut;
    pl.dataType=MTLDataTypeTexture;
    pl.textureType=MTLTextureType1D;
    pl.arrayLength=BS_PLUME_MAX;
    MTLArgumentDescriptor *lt=[MTLArgumentDescriptor argumentDescriptor];
    lt.index=LightTreeSlot;
    lt.dataType=MTLDataTypePointer;
    MTLArgumentDescriptor *vb=[MTLArgumentDescriptor argumentDescriptor];
    vb.index=FirstVolumeBounds;
    vb.dataType=MTLDataTypePointer;
    vb.arrayLength=BS_VOL3D_MAX_COUNT;
    layout=[dev newArgumentEncoderWithArguments:@[s,lut,t,me,md,vt,pt,pe,px,pl,lt,vb]];
    MTLSamplerDescriptor *desc=[MTLSamplerDescriptor new];
    desc.supportArgumentBuffers=YES;
    desc.minFilter=desc.magFilter=MTLSamplerMinMagFilterLinear;
    desc.mipFilter=MTLSamplerMipFilterLinear;
    desc.maxAnisotropy=16;
    if (!layout) return fail(err,cap,"Scene3D argument encoder unavailable");
    const MTLSamplerAddressMode wrap[]={MTLSamplerAddressModeRepeat,MTLSamplerAddressModeClampToEdge,
                                        MTLSamplerAddressModeMirrorRepeat};
    for (unsigned i=0;i<BS_MAP_BIND_MODES;++i) {
        desc.sAddressMode=wrap[i%3];
        desc.tAddressMode=wrap[i/3];
        samplers[i]=[dev newSamplerStateWithDescriptor:desc];
        if (!samplers[i]) return fail(err,cap,"Scene3D anisotropic sampler unavailable");
    }
    energy=bs_ggx_lut(err,cap);
    if (!energy) return false;
    table=[dev newBufferWithLength:layout.encodedLength options:MTLResourceStorageModeShared];
    if (!table) return fail(err,cap,"Scene3D image table allocation failed");
    [layout setArgumentBuffer:table offset:0];
    for (unsigned i=0;i<BS_MAP_BIND_MODES;++i)
        [layout setSamplerState:samplers[i] atIndex:i];
    [layout setTexture:energy atIndex:BS_MAP_BIND_MODES];
    [layout setBuffer:nil offset:0 atIndex:MatExtSlot];
    [layout setBuffer:nil offset:0 atIndex:MediumSlot];
    [layout setBuffer:nil offset:0 atIndex:LightTreeSlot];
    residentRaw[0]=energy;
    residentCount=1;
    return true;
}

bool bs_maps_prepare(const uint32_t *p,uint64_t n,char *err,size_t cap) {
    if (n>UINT32_MAX || (n && !p)) return fail(err,cap,"invalid Scene3D image bank");
    bs_maps_discard();
    if (source && source.length==4*n && (!n || !memcmp(source.bytes,p,4*n))) return true;
    uint32_t starts[BS_MAP_MAX_COUNT], used=0;
    for (uint64_t i=0;i<n;) {
        if (used==BS_MAP_MAX_COUNT || n-i<2 || !p[i+1])
            return fail(err,cap,"invalid Scene3D image record or too many maps");
        const uint32_t raw=p[i];
        const uint32_t flags=raw&BS_MAP_FLAGS_MASK;
        if (flags&(flags-1u)) return fail(err,cap,"conflicting Scene3D 16-bit map flags");
        const bool norm16=(raw&BS_MAP_NORM16_BIT)!=0;
        const bool hdr16=(raw&BS_MAP_HDR16_BIT)!=0;
        const bool r16=(raw&BS_MAP_R16_BIT)!=0;
        const bool vol3d=(raw&BS_MAP_VOL3D_BIT)!=0;
        const bool wide=norm16||hdr16;
        uint64_t w=raw&~(uint32_t)BS_MAP_FLAGS_MASK, h=p[i+1];
        if (!w && raw)
            return fail(err,cap,
            vol3d ? "empty Scene3D 3D volume" : r16 ? "empty Scene3D r16 image" : hdr16 ? "empty Scene3D hdr16 image"
            : norm16 ? "empty Scene3D normal16 image" : "empty Scene3D slope image");
        // Width zero tags an encoded GLB view. Its byte count excludes
        // the last word's padding. Norm16/Hdr16 store 2 words/texel.
        uint64_t words;
        if (vol3d) {
            const uint64_t ny=h&BS_VOL3D_HEIGHT_MASK;
            const uint64_t nz=(h>>BS_VOL3D_DEPTH_SHIFT)&BS_VOL3D_DEPTH_MASK;
            const bool vf16=(h&BS_VOL3D_F16_BIT)!=0;
            if (w>BS_VOL3D_MAX_DIM || !ny || ny>BS_VOL3D_MAX_DIM || !nz || nz>BS_VOL3D_MAX_DIM)
                return fail(err,cap,"truncated or oversized Scene3D 3D volume");
            const uint64_t vx=w*ny*nz;
            if (vx>(vf16 ? (uint64_t)BS_MAP_MAX_WIDE_TEXELS : (uint64_t)BS_MAP_MAX_TEXELS))
                return fail(err,cap,"truncated or oversized Scene3D 3D volume");
            words=vf16 ? 2*vx : vx;
        } else if (w) {
            if (w>BS_MAP_MAX_DIM || h>BS_MAP_MAX_DIM)
                return fail(err,cap,"truncated or oversized Scene3D map");
            uint64_t px=(uint64_t)w*(uint64_t)h;
            if (px>(wide ? (uint64_t)BS_MAP_MAX_WIDE_TEXELS : (uint64_t)BS_MAP_MAX_TEXELS))
                return fail(err,cap,"truncated or oversized Scene3D map");
            words=wide ? 2*px : r16 ? (px+1)/2 : px;
        } else {
            words=(h+3)/4;
        }
        if (words>n-i-2)
            return fail(err,cap,"truncated or oversized Scene3D map");
        starts[used++]=(uint32_t)i;
        i+=2+words;
    }
    if (!setup(err,cap)) return false;
    NSData *bytes=[NSData dataWithBytes:p length:n*4];
    if (!bytes) return fail(err,cap,"Scene3D image bank allocation failed");
    bs_history_forget();
    for (uint32_t j=0;j<2*count;++j) {
        if (textures[j]) [layout setTexture:nil atIndex:j+FirstImage];
        textures[j]=nil;
    }
    for (uint32_t j=0;j<volCount;++j) {
        [layout setTexture:nil atIndex:j+FirstVolume];
        [layout setBuffer:nil offset:0 atIndex:j+FirstVolumeBounds];
        volTextures[j]=nil;
        volBounds[j]=nil;
        volMapIndex[j]=0;
    }
    volCount=0;
    residentRaw[0]=energy;
    residentCount=1;
    memcpy(offsets,starts,used*sizeof(uint32_t));
    count=used;
    source=bytes;
    ++mapsGen;
    return true;
}
uint64_t bs_maps_gen(void) { return mapsGen; }

const uint32_t *bs_map_record(float index) {
    // Dome sources reserve half-integer IDs for filtered RGBE. Material
    // bindings must be integral before they reach this shared lookup.
    if (index - floorf(index) == 0.5f) index -= 0.5f;
    if (!(index>=1 && index<=count && index==floorf(index))) return NULL;
    return (const uint32_t *)source.bytes+offsets[(uint32_t)index-1];
}

bool bs_map_key(const uint32_t *record,uint64_t *outGen,uint32_t *outOffset) {
    if (!source || !record) return false;
    const uintptr_t base=(uintptr_t)source.bytes, rec=(uintptr_t)record;
    if (rec<base || rec-base>=source.length || ((rec-base)%sizeof(uint32_t))!=0) return false;
    *outGen=mapsGen;
    *outOffset=(uint32_t)((rec-base)/sizeof(uint32_t));
    return true;
}

static bool stage_texture(uint32_t slot,MTLTextureDescriptor *d,id<MTLBuffer> staging,
                          size_t bpr,size_t bytes,size_t w,size_t h,size_t charge,
                          char *err,size_t cap) {
    d.usage=MTLTextureUsageShaderRead;
    d.storageMode=MTLStorageModePrivate;
    id<MTLTexture> image=staging ? [bs_metal_device() newTextureWithDescriptor:d] : nil;
    if (!image || !staging) return fail(err,cap,"Scene3D sampled texture allocation failed");
    if (!pendingCb) {
        pendingCb=[bs_metal_queue() commandBuffer];
        pendingBlit=bs_metal_blit(pendingCb,"Scene3D image mip chain",err,cap);
        if (!pendingBlit) { pendingCb=nil; return false; }
    }
    [pendingBlit copyFromBuffer:staging sourceOffset:0 sourceBytesPerRow:bpr
     sourceBytesPerImage:bytes sourceSize:MTLSizeMake(w,h,1)
               toTexture:image destinationSlice:0 destinationLevel:0
       destinationOrigin:MTLOriginMake(0,0,0)];
    if (image.mipmapLevelCount>1) [pendingBlit generateMipmapsForTexture:image];
    pending[slot]=image;
    pendingUnique[slot]=true;
    pendingSlots[pendingCount++]=slot;
    pendingBytes+=charge;
    return true;
}

typedef struct { uint8_t *rgba; size_t w, h; } BsDecodedMap;

bool bs_maps_flush(char *err, size_t cap) {
    const uint32_t *base = source ? (const uint32_t *)source.bytes : NULL;
    for (uint32_t off = 0; off < encCount;) {
        uint32_t m = 0;
        if (encCount - off == 1u) {
            m = 1u;
        } else {
            size_t batchBytes = 0;
            while (m < (uint32_t)kMaxDecodeBatch && off + m < encCount) {
                const uint32_t *rec = base + offsets[encIndices[off + m]];
                size_t pw = 0, ph = 0;
                const size_t est = bs_image_peek_embedded(rec + 2, rec[1], &pw, &ph)
                    ? pw * ph * 4u : kMaxDecodeBatchBytes;
                if (m > 0u && est > kMaxDecodeBatchBytes - batchBytes) break;
                batchBytes += MIN(est, kMaxDecodeBatchBytes - batchBytes);
                ++m;
            }
        }
        BsDecodedMap dec[kMaxDecodeBatch] = {};
        BsDecodedMap *decPtr = dec;
        if (m == 1u) {
            const uint32_t *rec = base + offsets[encIndices[off]];
            dec[0].rgba = bs_image_decode_embedded(rec + 2, rec[1], &dec[0].w, &dec[0].h);
        } else {
            dispatch_apply(m, DISPATCH_APPLY_AUTO, ^(size_t k) {
                const uint32_t *rec = base + offsets[encIndices[off + k]];
                decPtr[k].rgba = bs_image_decode_embedded(rec + 2, rec[1], &decPtr[k].w, &decPtr[k].h);
            });
        }
        bool ok = true;
        for (uint32_t k = 0; k < m; ++k) {
            if (!ok) { free(dec[k].rgba); continue; }
            const uint32_t id0 = encIndices[off + k];
            const uint8_t mask = encMask[id0];
            encMask[id0] = 0;
            if (!dec[k].rgba) {
                ok = fail(err, cap, "glTF: cannot decode embedded PNG or JPEG");
                continue;
            }
            const size_t w = dec[k].w, h = dec[k].h, bpr = 4u * w, bytes = bpr * h;
            if (pendingBytes > 0 && bytes > kMaxPendingBytes - MIN(pendingBytes, kMaxPendingBytes)) {
                if (!flush_staged(err, cap)) { free(dec[k].rgba); ok = false; continue; }
            }
            // Share one staging buffer when both linear and sRGB roles bind the same
            // encoded image; keep separate textures so each generates its own mip chain.
            id<MTLBuffer> staging = [bs_metal_device() newBufferWithBytes:dec[k].rgba length:bytes
                                                                  options:MTLResourceStorageModeShared];
            free(dec[k].rgba);
            size_t charge = bytes;
            for (uint32_t role = 0; role < 2u && ok; ++role) {
                if (!(mask & (1u << role))) continue;
                const MTLPixelFormat fmt = role ? MTLPixelFormatRGBA8Unorm_sRGB : MTLPixelFormatRGBA8Unorm;
                MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                             width:w height:h mipmapped:YES];
                ok = stage_texture(2u * id0 + role, d, staging, bpr, bytes, w, h, charge, err, cap);
                charge = 0;
            }
        }
        if (!ok) { bs_maps_discard(); return false; }
        off += m;
    }
    encCount = 0;
    return flush_staged(err, cap);
}

static bool upload(float binding,bool colour,char *err,size_t cap) {
    if (!binding) return true;
    if (binding<0 || binding>=BS_MAP_BIND_MAX || binding!=floorf(binding))
        return fail(err,cap,"invalid Scene3D texture binding");
    uint32_t index=(uint32_t)binding&BS_MAP_BIND_MASK;
    const uint32_t *record=bs_map_record(index);
    if (!record) return fail(err,cap,"invalid Scene3D material map index");
    uint32_t slot=2*(index-1)+colour;
    if (textures[slot] || pending[slot]) return true;
    const uint32_t raw=record[0];
    const bool slope=(raw&BS_MAP_SLOPE_BIT)!=0;
    const bool norm16=(raw&BS_MAP_NORM16_BIT)!=0;
    const bool hdr16=(raw&BS_MAP_HDR16_BIT)!=0;
    const bool r16=(raw&BS_MAP_R16_BIT)!=0;
    const bool wide=norm16||hdr16;
    if ((raw&BS_MAP_VOL3D_BIT)!=0) return fail(err,cap,"3D volume cannot be bound as a 2D texture");
    if (slope && colour) return fail(err,cap,"slope image cannot supply sRGB colour");
    if (norm16 && colour) return fail(err,cap,"normal16 image cannot supply sRGB colour");
    if (r16 && colour) return fail(err,cap,"r16 scalar image cannot supply sRGB colour");
    size_t w=raw&~(uint32_t)BS_MAP_FLAGS_MASK, h=record[1];
    if (hdr16) {
        // RGBA16Float is strictly linear for both colour and data bindings; reuse the sibling slot.
        const uint32_t peerSlot=2*(index-1)+!colour;
        if (textures[peerSlot]) {
            textures[slot]=textures[peerSlot];
            [layout setTexture:textures[peerSlot] atIndex:slot+FirstImage];
            return true;
        }
        if (pending[peerSlot]) {
            pending[slot]=pending[peerSlot];
            pendingUnique[slot]=false;
            pendingSlots[pendingCount++]=slot;
            return true;
        }
        const size_t words=2*w*h;
        for (size_t k=0;k<words;++k) {
            const uint32_t word=record[2+k];
            for (int lane=0;lane<2;++lane) {
                const uint32_t half_bits=(word>>(lane*16))&0xffffu;
                if ((half_bits&0x7c00u)==0x7c00u) return fail(err,cap,"invalid Scene3D RGBA16F non-finite texel");
                if ((half_bits&0x8000u) && (half_bits&0x7fffu)) return fail(err,cap,"invalid Scene3D RGBA16F negative texel");
            }
        }
    }
    if (!w) {
        const uint32_t id0=index-1u;
        const uint8_t bit=(uint8_t)(1u<<(colour ? 1u : 0u));
        if (!encMask[id0]) encIndices[encCount++]=id0;
        encMask[id0]|=bit;
        return true;
    }
    MTLPixelFormat format=colour ? MTLPixelFormatRGBA8Unorm_sRGB : MTLPixelFormatRGBA8Unorm;
    if (slope) format=MTLPixelFormatRG16Unorm;
    else if (norm16) format=MTLPixelFormatRGBA16Unorm;
    else if (hdr16) format=MTLPixelFormatRGBA16Float;
    else if (r16) format=MTLPixelFormatR16Unorm;
    MTLTextureDescriptor *d=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:YES];
    // An ordinary tangent normal with Z=1 is a signed pair of slopes.
    if (slope) d.swizzle=MTLTextureSwizzleChannelsMake(MTLTextureSwizzleRed,MTLTextureSwizzleGreen,
                                                      MTLTextureSwizzleOne,MTLTextureSwizzleOne);
    else if (r16) d.swizzle=MTLTextureSwizzleChannelsMake(MTLTextureSwizzleRed,MTLTextureSwizzleRed,
                                                         MTLTextureSwizzleRed,MTLTextureSwizzleOne);
    const size_t bpr=(wide ? 8u : r16 ? 2u : 4u)*w;
    const size_t bytes=bpr*h;
    if (pendingBytes > 0 && bytes > kMaxPendingBytes - MIN(pendingBytes, kMaxPendingBytes)) {
        if (!flush_staged(err,cap)) return false;
    }
    id<MTLBuffer> staging=[bs_metal_device() newBufferWithBytes:record+2 length:bytes options:MTLResourceStorageModeShared];
    return stage_texture(slot,d,staging,bpr,bytes,w,h,bytes,err,cap);
}

bool bs_maps_material(const BsObject *o,char *err,size_t cap) {
    if (o->finish.w == BS_DRAW_PLUME || o->finish.w == BS_DRAW_CRYO) return true;
    bool inst = o->finish.w == BS_DRAW_INSTANCE;
    bool ok = upload(o->maps.x,true,err,cap) && upload(o->maps.y,false,err,cap) &&
        upload(o->maps.z,false,err,cap) && upload(o->y.w,false,err,cap) &&
        (inst || upload(o->lamp.y,false,err,cap)) && upload(o->pbr.x,false,err,cap) &&
        upload(o->pbr.y,true,err,cap) && upload(o->pbr.z,false,err,cap) &&
        upload(o->scatter.w,false,err,cap) && upload(bs_alpha_binding(o),false,err,cap) &&
        (!inst || (upload(o->aux_maps.x,false,err,cap) && upload(o->aux_maps.y,false,err,cap) &&
                   upload(o->aux_maps.z,false,err,cap)));
    if (!ok) bs_maps_discard();
    return ok;
}

bool bs_maps_mat_ext(const BsMatExt *ext,char *err,size_t cap) {
    if (!ext) return true;
    for (unsigned k=0;k<BS_MAT_EXT_SLOTS;++k) {
        const uint32_t ref=ext->slots[k];
        if (!ref) continue;
        const float binding=(float)(ref&BS_MASK_BIND_MASK);
        const bool srgb=(ref&BS_MASK_SRGB_BIT)!=0u;
        if (!upload(binding,srgb,err,cap)) { bs_maps_discard(); return false; }
    }
    if (ext->weave_warp && !upload((float)(ext->weave_warp&BS_MASK_BIND_MASK),(ext->weave_warp&BS_MASK_SRGB_BIT)!=0u,err,cap)) {
        bs_maps_discard();
        return false;
    }
    return true;
}

void bs_maps_begin_volumes(void) { ++volFrame; }

static uint32_t reusable_volume_slot(void) {
    if (volCount<BS_VOL3D_MAX_COUNT) return volCount;
    uint32_t oldest=BS_VOL3D_MAX_COUNT;
    for (uint32_t j=0;j<volCount;++j) {
        if (volStamp[j]<volFrame && (oldest==BS_VOL3D_MAX_COUNT || volStamp[j]<volStamp[oldest])) oldest=j;
    }
    return oldest;
}

// Build in the upload command buffer, before publishing either resource.
// Cache and evict the two resources as a pair, including in the residency list.
static id<MTLBuffer> volume_bounds(id<MTLCommandBuffer> cb, id<MTLTexture> tex, char *err, size_t cap) {
    static id<MTLComputePipelineState> pipeline;
    if (!pipeline) {
        static const char code[] = {
#embed "shaders/pathtrace_volume_bounds.metal.inc"
        };
        pipeline=bs_metal_compile_pipeline(bs_embed_msl(code,sizeof(code)),@"volume_bounds",err,cap);
        if (!pipeline) return nil;
    }
    const NSUInteger nx=(tex.width+7)/8, ny=(tex.height+7)/8, nz=(tex.depth+7)/8;
    id<MTLBuffer> bounds=[bs_metal_device() newBufferWithLength:nx*ny*nz*sizeof(simd_half4)
                                                   options:MTLResourceStorageModePrivate];
    if (!bounds) { bs_err_set(err,cap,"Scene3D volume bounds allocation failed"); return nil; }
    id<MTLComputeCommandEncoder> ce=bs_metal_compute(cb,"Scene3D volume bounds",err,cap);
    if (!ce) return nil;
    [ce setComputePipelineState:pipeline];
    [ce setTexture:tex atIndex:0];
    [ce setBuffer:bounds offset:0 atIndex:0];
    [ce dispatchThreads:MTLSizeMake(nx,ny,nz) threadsPerThreadgroup:MTLSizeMake(8,4,1)];
    [ce endEncoding];
    return bounds;
}

bool bs_maps_upload_vol3d(uint32_t mapIndex, uint32_t *outSlot, uint8_t *outNonzero, char *err, size_t cap) {
    if (!outSlot || !mapIndex) return fail(err,cap,"invalid Scene3D 3D volume index");
    for (uint32_t j=0;j<volCount;++j) {
        if (volMapIndex[j]==mapIndex) {
            volStamp[j]=volFrame; *outSlot=j;
            if (outNonzero) *outNonzero=volNonzero[j];
            return true;
        }
    }
    const uint32_t *record=bs_map_record((float)mapIndex);
    if (!record) return fail(err,cap,"invalid Scene3D 3D volume map index");
    const uint32_t raw=record[0], h1=record[1];
    if ((raw&BS_MAP_VOL3D_BIT)==0u) return fail(err,cap,"Scene3D Medium3D volume is not a 3D volume record");
    const uint32_t slot=reusable_volume_slot();
    if (slot>=BS_VOL3D_MAX_COUNT) return fail(err,cap,"Scene3D exceeds 64 active 3D volumes in one frame");
    const size_t nx=raw&~(uint32_t)BS_MAP_FLAGS_MASK;
    const size_t ny=h1&BS_VOL3D_HEIGHT_MASK;
    const size_t nz=(h1>>BS_VOL3D_DEPTH_SHIFT)&BS_VOL3D_DEPTH_MASK;
    const bool vf16=(h1&BS_VOL3D_F16_BIT)!=0u;
    uint8_t nzMask=0u;
    if (vf16) {
        const size_t words=2u*nx*ny*nz;
        for (size_t k=0;k<words;++k) {
            const uint32_t word=record[2+k];
            const unsigned base=(unsigned)((k&1u)<<1);
            for (int lane=0;lane<2;++lane) {
                const uint32_t hb=(word>>(lane*16))&0xffffu;
                if ((hb&0x7c00u)==0x7c00u) return fail(err,cap,"invalid Scene3D Vol3D RGBA16F non-finite voxel");
                if ((hb&0x8000u) && (hb&0x7fffu)) return fail(err,cap,"invalid Scene3D Vol3D RGBA16F negative voxel");
                if (hb&0x7fffu) nzMask|=(uint8_t)(1u<<(base+(unsigned)lane));
            }
        }
    } else {
        const size_t words=nx*ny*nz;
        uint32_t any=0u;
        for (size_t k=0;k<words;++k) any|=record[2+k];
        if (any&0x000000ffu) nzMask|=1u;
        if (any&0x0000ff00u) nzMask|=2u;
        if (any&0x00ff0000u) nzMask|=4u;
        if (any&0xff000000u) nzMask|=8u;
    }
    const size_t bpr=(vf16 ? 8u : 4u)*nx;
    const size_t bpi=bpr*ny;
    const size_t bytes=bpi*nz;
    id<MTLDevice> dev=bs_metal_device();
    MTLTextureDescriptor *d=[MTLTextureDescriptor new];
    d.textureType=MTLTextureType3D;
    d.pixelFormat=vf16 ? MTLPixelFormatRGBA16Float : MTLPixelFormatRGBA8Unorm;
    d.width=nx;
    d.height=ny;
    d.depth=nz;
    d.mipmapLevelCount=1;
    d.usage=MTLTextureUsageShaderRead;
    d.storageMode=MTLStorageModePrivate;
    id<MTLTexture> tex=[dev newTextureWithDescriptor:d];
    id<MTLBuffer> staging=tex ? [dev newBufferWithBytes:record+2 length:bytes options:MTLResourceStorageModeShared] : nil;
    if (!tex || !staging) return fail(err,cap,"Scene3D 3D volume texture allocation failed");
    id<MTLCommandBuffer> cb=[bs_metal_queue() commandBuffer];
    id<MTLBlitCommandEncoder> blit=bs_metal_blit(cb,"Scene3D 3D volume upload",err,cap);
    if (!blit) return false;
    [blit copyFromBuffer:staging sourceOffset:0 sourceBytesPerRow:bpr
     sourceBytesPerImage:bpi sourceSize:MTLSizeMake(nx,ny,nz)
               toTexture:tex destinationSlice:0 destinationLevel:0
       destinationOrigin:MTLOriginMake(0,0,0)];
    [blit endEncoding];
    id<MTLBuffer> bounds=volume_bounds(cb,tex,err,cap);
    if (!bounds || !bs_metal_finish(cb,"Scene3D 3D volume upload",err,cap)) return false;
    if (slot==volCount) { ++volCount; volResident[slot]=residentCount; residentCount+=2; }
    volTextures[slot]=tex;
    volBounds[slot]=bounds;
    volMapIndex[slot]=mapIndex;
    volNonzero[slot]=nzMask;
    volStamp[slot]=volFrame;
    [layout setTexture:tex atIndex:FirstVolume+slot];
    [layout setBuffer:bounds offset:0 atIndex:FirstVolumeBounds+slot];
    residentRaw[volResident[slot]]=tex;
    residentRaw[volResident[slot]+1]=bounds;
    *outSlot=slot;
    if (outNonzero) *outNonzero=nzMask;
    return true;
}

void bs_maps_set_mat_ext(id<MTLBuffer> buf) {
    matExtBuf=buf;
    if (layout && table) [layout setBuffer:buf offset:0 atIndex:MatExtSlot];
}

void bs_maps_set_mediums(id<MTLBuffer> buf) {
    mediumBuf=buf;
    if (layout && table) [layout setBuffer:buf offset:0 atIndex:MediumSlot];
}

bool bs_maps_has_null_mediums(void) {
    if (!mediumBuf || mediumBuf.length < 2u * sizeof(uint32_t)) return false;
    if (mediumBuf.storageMode == MTLStorageModePrivate) return true;
    const uint32_t *hdr = (const uint32_t *)mediumBuf.contents;
    return hdr && hdr[1] > 0u;
}

void bs_maps_set_light_tree(id<MTLBuffer> buf) {
    lightTreeBuf=buf;
    if (layout && table) [layout setBuffer:buf offset:0 atIndex:LightTreeSlot];
}

void bs_maps_clear_plumes(void) {
    plumeTableBuf=nil;
    plumeEmbersBuf=nil;
    for (NSUInteger i=0;i<plumeResidentCount;++i) {
        plumeStrong[i]=nil;
        plumeResident[i]=nil;
    }
    plumeResidentCount=0;
    if (layout && table) {
        [layout setBuffer:nil offset:0 atIndex:PlumeTableSlot];
        [layout setBuffer:nil offset:0 atIndex:PlumeEmbersSlot];
        for (NSUInteger i=0;i<PlumeTexSlots;++i)
            [layout setTexture:nil atIndex:FirstPlumeTex+i];
        for (NSUInteger i=0;i<BS_PLUME_MAX;++i)
            [layout setTexture:nil atIndex:FirstPlumeLut+i];
    }
}

void bs_maps_set_plumes(id<MTLBuffer> tableBuf, id<MTLBuffer> embersBuf, uint32_t n,
                        id<MTLTexture> __unsafe_unretained const *tex3d,
                        id<MTLTexture> __unsafe_unretained const *lut1d) {
    bs_maps_clear_plumes();
    if (!tableBuf || n == 0u || !layout || !table) return;
    if (n > BS_PLUME_MAX) n = BS_PLUME_MAX;
    plumeTableBuf=tableBuf;
    plumeEmbersBuf=embersBuf;
    [layout setBuffer:tableBuf offset:0 atIndex:PlumeTableSlot];
    [layout setBuffer:embersBuf offset:0 atIndex:PlumeEmbersSlot];
    for (uint32_t i=0;i<n*BsPlumeTexPerSlot;++i) {
        id<MTLTexture> tx=tex3d[i];
        if (!tx) continue;
        [layout setTexture:tx atIndex:FirstPlumeTex+i];
        plumeStrong[plumeResidentCount]=tx;
        plumeResident[plumeResidentCount++]=tx;
    }
    for (uint32_t i=0;i<n;++i) {
        id<MTLTexture> tx=lut1d[i];
        if (!tx) continue;
        [layout setTexture:tx atIndex:FirstPlumeLut+i];
        plumeStrong[plumeResidentCount]=tx;
        plumeResident[plumeResidentCount++]=tx;
    }
}

void bs_maps_bind(id<MTLComputeCommandEncoder> ce) {
    NSCAssert(pendingCount == 0 && encCount == 0 && !pendingCb, @"bs_maps_bind called with unflushed textures");
    [ce setBuffer:table offset:0 atIndex:6];
    if (residentCount > 0) [ce useResources:residentRaw count:residentCount usage:MTLResourceUsageRead];
    if (matExtBuf) [ce useResource:matExtBuf usage:MTLResourceUsageRead];
    if (mediumBuf) [ce useResource:mediumBuf usage:MTLResourceUsageRead];
    if (plumeTableBuf) [ce useResource:plumeTableBuf usage:MTLResourceUsageRead];
    if (plumeEmbersBuf) [ce useResource:plumeEmbersBuf usage:MTLResourceUsageRead];
    if (lightTreeBuf) [ce useResource:lightTreeBuf usage:MTLResourceUsageRead];
    if (plumeResidentCount > 0) [ce useResources:plumeResident count:plumeResidentCount usage:MTLResourceUsageRead];
}

NSString *bs_trace_maps(void) {
    static const char k_msl[] = {
#embed "shaders/pathtrace_texture_maps.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

#pragma GCC visibility pop
