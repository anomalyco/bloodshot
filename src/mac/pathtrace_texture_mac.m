// The CPU owns the immutable image stream. Map IDs are dense, one-based,
// independent of byte size. Reserve two slots per source because the same
// bytes can supply both sRGB colour and linear data. Upload only used roles.
#import "pathtrace_internal.h"
#import "media_shared.h"
#include "../gpu/pathtrace_map_abi.h"
#include <dispatch/dispatch.h>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#include <stdatomic.h>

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
static id<MTLBuffer> sourceBuf;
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

static bool map_bytes_equal(const void *a, const void *b, size_t len) {
    const size_t kMinPar = 16u << 20;
    if (len < kMinPar) return memcmp(a, b, len) == 0;
    const size_t chunks = 16u;
    const uint8_t *pa = (const uint8_t *)a, *pb = (const uint8_t *)b;
    __block atomic_bool diff = false;
    dispatch_apply(chunks, DISPATCH_APPLY_AUTO, ^(size_t c) {
        if (atomic_load_explicit(&diff, memory_order_relaxed)) return;
        const size_t o0 = (len * c) / chunks;
        const size_t o1 = (len * (c + 1u)) / chunks;
        if (memcmp(pa + o0, pb + o0, o1 - o0) != 0)
            atomic_store_explicit(&diff, true, memory_order_relaxed);
    });
    return !atomic_load_explicit(&diff, memory_order_relaxed);
}

// Returns 0 when all packed RGBA16F halves are finite and >= 0 (-0.0 allowed),
// 1 if the first invalid half is non-finite, or 2 if it is negative.
static int map_scan_f16_scalar(const uint32_t *src, size_t words, uint8_t *outNz) {
    uint8_t mask = 0u;
    for (size_t k = 0; k < words; ++k) {
        const uint32_t word = src[k];
        const unsigned base = (unsigned)((k & 1u) << 1);
        for (int lane = 0; lane < 2; ++lane) {
            const uint32_t hb = (word >> (lane * 16)) & 0xffffu;
            if ((hb & 0x7c00u) == 0x7c00u) return 1;
            if ((hb & 0x8000u) && (hb & 0x7fffu)) return 2;
            if (hb & 0x7fffu) mask |= (uint8_t)(1u << (base + (unsigned)lane));
        }
    }
    if (outNz) *outNz = mask;
    return 0;
}

// k0 must be even so uint16 lanes stay aligned to RGBA channels.
static int map_scan_f16_chunk(const uint32_t *src, size_t k0, size_t k1, uint8_t *outNz) {
#if defined(__ARM_NEON)
    static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "RGBA16F lane order assumes little-endian");
    const uint16x8_t mAbs = vdupq_n_u16(0x7fffu);
    const uint16x8_t mInf = vdupq_n_u16(0x7c00u);
    const uint16x8_t mNeg0 = vdupq_n_u16(0x8000u);
    uint16x8_t bad = vdupq_n_u16(0), nz = vdupq_n_u16(0);
    size_t k = k0;
    for (; k + 16u <= k1; k += 16u) {
        const uint16_t *p = (const uint16_t *)(src + k);
        for (unsigned j = 0; j < 4u; ++j) {
            const uint16x8_t v = vld1q_u16(p + j * 8u);
            const uint16x8_t a = vandq_u16(v, mAbs);
            bad = vorrq_u16(bad, vorrq_u16(vcgeq_u16(a, mInf), vcgtq_u16(v, mNeg0)));
            nz = vorrq_u16(nz, a);
        }
    }
    if (vmaxvq_u16(bad) != 0u) return map_scan_f16_scalar(src + k0, k1 - k0, outNz);
    const uint16x4_t lo = vorr_u16(vget_low_u16(nz), vget_high_u16(nz));
    uint8_t mask = (uint8_t)((vget_lane_u16(lo, 0) ? 1u : 0u) | (vget_lane_u16(lo, 1) ? 2u : 0u) |
                             (vget_lane_u16(lo, 2) ? 4u : 0u) | (vget_lane_u16(lo, 3) ? 8u : 0u));
    if (k < k1) {
        uint8_t tail = 0u;
        const int rc = map_scan_f16_scalar(src + k, k1 - k, &tail);
        if (rc) return rc;
        mask |= tail;
    }
    if (outNz) *outNz = mask;
    return 0;
#else
    return map_scan_f16_scalar(src + k0, k1 - k0, outNz);
#endif
}

static int map_scan_f16(const uint32_t *src, size_t words, uint8_t *outNz) {
    const size_t kMinParWords = (2u * 1024u * 1024u) / sizeof(uint32_t);
    if (words < kMinParWords) return map_scan_f16_chunk(src, 0, words, outNz);
    const size_t chunks = MIN((size_t)32u, (words + kMinParWords - 1u) / kMinParWords);
    int rcs[32] = {};
    uint8_t nzs[32] = {};
    int *rcPtr = rcs;
    uint8_t *nzPtr = nzs;
    dispatch_apply(chunks, DISPATCH_APPLY_AUTO, ^(size_t c) {
        const size_t k0 = ((words * c) / chunks) & ~(size_t)1u;
        const size_t k1 = (c + 1u == chunks) ? words : (((words * (c + 1u)) / chunks) & ~(size_t)1u);
        rcPtr[c] = map_scan_f16_chunk(src, k0, k1, &nzPtr[c]);
    });
    uint8_t mask = 0u;
    for (size_t c = 0; c < chunks; ++c) {
        if (rcs[c]) return rcs[c];
        mask |= nzs[c];
    }
    if (outNz) *outNz = mask;
    return 0;
}
bool bs_maps_prepare(const uint32_t *p,uint64_t n,char *err,size_t cap) {
    if (n>UINT32_MAX || (n && !p)) return fail(err,cap,"invalid Scene3D image bank");
    bs_maps_discard();
    if (source && source.length==4*n && (!n || map_bytes_equal(source.bytes,p,(size_t)(4*n)))) return true;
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
    const size_t byteLen=(size_t)(n*4);
    id<MTLDevice> dev=bs_metal_device();
    id<MTLBuffer> buf=(byteLen>0 && byteLen<=dev.maxBufferLength)
        ? [dev newBufferWithBytes:p length:byteLen options:MTLResourceStorageModeShared] : nil;
    NSData *bytes=buf
        ? [NSData dataWithBytesNoCopy:buf.contents length:byteLen freeWhenDone:NO]
        : [NSData dataWithBytes:p length:byteLen];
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
    sourceBuf=buf;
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

// Reuse the shared map-bank MTLBuffer directly when the record payload meets
// Metal's per-pixel sourceOffset alignment; otherwise allocate a staging copy.
static id<MTLBuffer> map_staging_for(const uint32_t *payload,size_t bytes,size_t bpp,size_t *outOff) {
    if (sourceBuf && source) {
        const size_t off=(size_t)((uintptr_t)payload-(uintptr_t)source.bytes);
        if ((off%bpp)==0u) { *outOff=off; return sourceBuf; }
    }
    *outOff=0;
    return [bs_metal_device() newBufferWithBytes:payload length:bytes options:MTLResourceStorageModeShared];
}

static bool stage_texture(uint32_t slot,MTLTextureDescriptor *d,id<MTLBuffer> staging,
                          size_t srcOff,size_t bpr,size_t bytes,size_t w,size_t h,size_t charge,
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
    [pendingBlit copyFromBuffer:staging sourceOffset:srcOff sourceBytesPerRow:bpr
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
                ok = stage_texture(2u * id0 + role, d, staging, 0, bpr, bytes, w, h, charge, err, cap);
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
        const int rc=map_scan_f16(record+2,2*w*h,NULL);
        if (rc==1) return fail(err,cap,"invalid Scene3D RGBA16F non-finite texel");
        if (rc==2) return fail(err,cap,"invalid Scene3D RGBA16F negative texel");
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
    const size_t bpp=wide ? 8u : r16 ? 2u : 4u;
    const size_t bpr=bpp*w;
    const size_t bytes=bpr*h;
    const bool direct=sourceBuf && source && (((size_t)((uintptr_t)(record+2)-(uintptr_t)source.bytes)%bpp)==0u);
    if (!direct && pendingBytes > 0 && bytes > kMaxPendingBytes - MIN(pendingBytes, kMaxPendingBytes)) {
        if (!flush_staged(err,cap)) return false;
    }
    size_t srcOff=0;
    id<MTLBuffer> staging=map_staging_for(record+2,bytes,bpp,&srcOff);
    const size_t charge=(staging==sourceBuf) ? 0u : bytes;
    return stage_texture(slot,d,staging,srcOff,bpr,bytes,w,h,charge,err,cap);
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

#import "pathtrace_texture_vol.h"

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
