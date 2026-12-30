// Included by pathtrace_strips.h after g_strips and pathtrace_strip_pace.h.
// Negative RGBA16F probe-point receipts and paced command-buffer verification
// so a missed, partial, or preempted strip dispatch is caught before filtering.
#pragma once

static const uint64_t unwritten = 0xc400c200c000bc00ull; // -1, -2, -3, -4

static void strip_clear_pending(void) {
    for (NSUInteger i = 0; i < SingleSlots; ++i) g_strips.pending[i] = false;
}

// Distinct probe coordinates spanning all four corners plus interior columns
// (<= 128 px apart up to 1920 px, <= 256 px at 3840 px) and top/mid/bottom rows,
// so a partially unwritten interior column band cannot slip past the receipt.
static NSUInteger strip_probe_points(MTLRegion tile, MTLOrigin out[StampMax]) {
    const NSUInteger w = tile.size.width, h = tile.size.height;
    const NSUInteger nx = w <= 2u ? w : MIN((NSUInteger)StampCols, MAX((NSUInteger)3u, (w + 127u) / 128u + 1u));
    const NSUInteger ny = h <= 2u ? h : (NSUInteger)StampRows;
    NSUInteger n = 0;
    for (NSUInteger iy = 0; iy < ny; ++iy) {
        const NSUInteger dy = ny == 1u ? 0u : (iy * (h - 1u)) / (ny - 1u);
        for (NSUInteger ix = 0; ix < nx; ++ix) {
            const NSUInteger dx = nx == 1u ? 0u : (ix * (w - 1u)) / (nx - 1u);
            out[n++] = MTLOriginMake(tile.origin.x + dx, tile.origin.y + dy, tile.origin.z);
        }
    }
    return n;
}

static bool strip_mark(id<MTLCommandBuffer> cb, id<MTLTexture> dst, MTLRegion tile,
                       NSUInteger slot, bool check, char *err, size_t cap) {
    if (!g_strips.stamp || g_strips.stamp.device != cb.device) {
        const NSUInteger slots = StripRing + SingleSlots;
        g_strips.stamp = [cb.device newBufferWithLength:(1+StampMax*slots)*StampStride
                                            options:MTLResourceStorageModeShared];
        if (!g_strips.stamp) return error(err,cap,"Scene3D strip receipt unavailable");
        // Offset 0 holds the immutable unwritten pattern read by all in-flight tiles.
        memcpy(g_strips.stamp.contents,&unwritten,sizeof(unwritten));
    }
    MTLOrigin pts[StampMax];
    const NSUInteger npts = strip_probe_points(tile, pts);
    id<MTLBlitCommandEncoder> blit = bs_metal_blit(cb,"Scene3D strip receipt",err,cap);
    if (!blit) return false;
    const MTLSize one = MTLSizeMake(1,1,1);
    for (NSUInteger i=0;i<npts;++i) {
        const MTLOrigin p = pts[i];
        NSUInteger offset=StampStride*(1+StampMax*slot+i);
        if (check) {
            [blit copyFromTexture:dst sourceSlice:0 sourceLevel:0 sourceOrigin:p sourceSize:one
                         toBuffer:g_strips.stamp destinationOffset:offset
           destinationBytesPerRow:StampStride destinationBytesPerImage:0];
        } else {
            // Reset the receipt too: a missed copy must never look current.
            memcpy((uint8_t *)g_strips.stamp.contents+offset,&unwritten,sizeof(unwritten));
            [blit copyFromBuffer:g_strips.stamp sourceOffset:0 sourceBytesPerRow:StampStride
             sourceBytesPerImage:0 sourceSize:one toTexture:dst destinationSlice:0
                destinationLevel:0 destinationOrigin:p];
        }
    }
    [blit endEncoding];
    return true;
}

static bool strip_check_receipt(MTLRegion tile, NSUInteger slot, char *err, size_t cap) {
    MTLOrigin pts[StampMax];
    const NSUInteger npts = strip_probe_points(tile, pts);
    for (NSUInteger i=0;i<npts;++i) {
        uint64_t texel;
        memcpy(&texel,(const uint8_t *)g_strips.stamp.contents+StampStride*(1+StampMax*slot+i),sizeof(texel));
        if (texel==unwritten) {
            snprintf(err,cap,"Scene3D incomplete strip at (%lu,%lu), %lu x %lu (probe %lu,%lu)",
                     (unsigned long)tile.origin.x,(unsigned long)tile.origin.y,
                     (unsigned long)tile.size.width,(unsigned long)tile.size.height,
                     (unsigned long)pts[i].x,(unsigned long)pts[i].y);
            return false;
        }
    }
    return true;
}

static bool strip_verify_pending(char *err, size_t cap) {
    bool ok = true;
    for (NSUInteger i = 0; i < SingleSlots; ++i) {
        if (g_strips.pending[i]) {
            g_strips.pending[i] = false;
            if (ok && !strip_check_receipt(g_strips.pendingTile[i], StripRing + i, err, cap))
                ok = false;
        }
    }
    return ok;
}

static bool strip_verify_paced(id<MTLCommandBuffer> cb, MTLRegion tile, NSUInteger slot,
                               BsStripPacer *pacer, bool *outPreempted, double *outGpuMs,
                               char *err, size_t cap) {
    if (outPreempted) *outPreempted = false;
    if (outGpuMs) *outGpuMs = 0.0;
    if (!bs_metal_wait(cb, "Scene3D tiled dispatch", err, cap)) {
        if (outPreempted && cb) *outPreempted = bs_strip_error_is_preemption(cb.error);
        return false;
    }
    if (outGpuMs) *outGpuMs = bs_strip_gpu_ms(cb);
    NSError *simErr = bs_strip_pacer_sim_error(pacer);
    if (simErr) {
        if (outPreempted) *outPreempted = bs_strip_error_is_preemption(simErr);
        bs_err_set_ns(err, cap, "Scene3D tiled dispatch (status=5)", simErr);
        return false;
    }
    return strip_check_receipt(tile, slot, err, cap);
}

static bool strip_verify(id<MTLCommandBuffer> cb, MTLRegion tile, NSUInteger slot,
                         char *err, size_t cap) {
    return strip_verify_paced(cb, tile, slot, NULL, NULL, NULL, err, cap);
}
