// Included by pathtrace_exec_mac.m. Bounds spatial-denoise MetalRT scratch
// allocations to the active trace ROI (for --crop) and to horizontal bands
// with exact halo carry-over (above 1080p for fixed-sample, 1080p+ for
// multi-wave adaptive, aligned to adaptive strip boundaries).
// Every pixel in the ROI is traced once using its full-frame coordinates,
// camera projection, and RNG seed; output is bit-identical to full-frame.
#pragma once

enum {
    BsBandTriggerPixels = 1920u * 1080u, // keep <= 1080p 1x on the single-pass path
    BsBandDefaultRows   = 256u,          // ~1.0M px @ 4K 1x, ~2.0M px @ 4K 2x
    BsBandMaxCorePixels = 2u << 20,      // cap band core rows on ultra-wide (e.g. 16K) grids
    BsBandMaxHalo       = 128u,
};

typedef struct {
    bool compact;
    bool traceAligned;
    BsTraceRegion roi;
    uint32_t halo;
    uint32_t coreRows;
    uint32_t firstEnd;
    uint32_t maxBh;
    uint32_t bands;
    uint32_t outW;
    uint32_t outH;
} BsBandPlan;

typedef struct {
    id<MTLTexture> rad, gloss, tmp, idPair, hitDist;
} BsBandHalo;
static BsBandHalo g_bandHalo;

static void release_band_halo(void) {
    g_bandHalo = (BsBandHalo){0};
}

// Exact cumulative vertical/horizontal support of `atrous` in pathtrace_resolve.metal.inc.
// Returns UINT32_MAX when the support exceeds BsBandMaxHalo so callers fail closed.
static uint32_t atrous_exact_halo(const BsTrace *frame, unsigned passes) {
    if (passes == 0u) return 0u;
    const unsigned maxPasses = frame->studioMIS ? 5u : 6u;
    if (passes > maxPasses) return UINT32_MAX;
    const uint32_t rad = frame->studioMIS ? 4u : 2u;
    uint32_t ah = rad * ((1u << passes) - 1u);
    if (frame->coverageFilter > 0.0f && ah < 4u) ah = 4u;
    return ah <= BsBandMaxHalo ? ah : UINT32_MAX;
}

static uint32_t align_adapt_band_rows(uint32_t target, uint32_t stripRows, uint32_t halo, bool even) {
    uint64_t mult = MAX(1u, target / stripRows);
    uint64_t step = mult * stripRows;
    if (step <= halo) {
        mult = (uint64_t)(halo / stripRows) + 1ull;
        step = mult * stripRows;
    }
    if (even && (step & 1ull)) step *= 2ull;
    return (uint32_t)MIN(step, (uint64_t)UINT32_MAX);
}

static bool plan_trace_bands(id<MTLDevice> dev, const BsTrace *frame, uint32_t w, uint32_t h,
                             BsTraceRegion roi, bool cropped, bool eligible,
                             unsigned passes, BsBandPlan *out, char *err, size_t cap) {
    *out = (BsBandPlan){
        .roi = roi,
        .outW = frame->detail2x ? w / 2u : w,
        .outH = frame->detail2x ? h / 2u : h,
    };
    uint32_t overrideRows = 0u;
    const char *env = getenv("BLOODSHOT_TRACE_BAND_ROWS");
    if (env && env[0] != '\0') {
        if (!bs_trace_parse_u32_env("BLOODSHOT_TRACE_BAND_ROWS", env, 2, 16384,
                                    &overrideRows, err, cap))
            return false;
        if (frame->detail2x) overrideRows = MAX(2u, overrideRows & ~1u);
    }
    if (!eligible) return true;
    if (frame->detail2x && ((roi.x | roi.y | roi.w | roi.h) & 1u)) return true;
    const uint32_t halo = atrous_exact_halo(frame, passes);
    if (halo == UINT32_MAX) return true;

    const bool generic = (frame->control & BsControlGeneric) != 0u;
    // Raw 1x non-generic traces write directly into output->tex with 1x1 unused guides.
    if (passes == 0u && !frame->detail2x && !generic) return true;

    // Multi-wave adaptive sampling smooths error over a 3x3 window clamped to
    // each strip tile, so align newly traced band slices to exact strip-row
    // multiples to keep every stopping decision bit-identical to unbanded.
    const BsStripGrid sg = trace_strip_dims(dev, frame, false, bs_trace_lanes(frame), roi.w, w);
    const bool adaptMulti = sg.adaptWave && sg.numWaves > 1u;
    const uint64_t roiPx = (uint64_t)roi.w * (uint64_t)roi.h;
    const bool autoBand = adaptMulti ? (roiPx >= BsBandTriggerPixels) : (roiPx > BsBandTriggerPixels);
    uint32_t coreRows = roi.h;
    if (overrideRows > 0u) {
        const uint32_t req = adaptMulti ? align_adapt_band_rows(overrideRows, sg.rows, halo, frame->detail2x)
                                        : overrideRows;
        coreRows = MIN(roi.h, req);
    } else if (autoBand) {
        uint32_t rows = BsBandDefaultRows;
        if ((uint64_t)roi.w * rows > BsBandMaxCorePixels)
            rows = (uint32_t)MAX(2ull, (uint64_t)BsBandMaxCorePixels / MAX(1u, roi.w));
        if (adaptMulti) {
            rows = align_adapt_band_rows(rows, sg.rows, halo, frame->detail2x);
        } else if (rows >= 8u) {
            rows &= ~7u;
        } else if (frame->detail2x) {
            rows = MAX(2u, rows & ~1u);
        }
        if ((uint64_t)rows + 2ull * halo < roi.h) coreRows = rows;
    }
    const uint32_t roiEndY = roi.y + roi.h;
    uint32_t firstEnd = roiEndY;
    uint32_t bands = (roi.h + coreRows - 1u) / coreRows;
    if (adaptMulti && coreRows < roi.h) {
        // Anchor internal band trace splits on full-frame (0, 0) strip multiples
        // so cropped multi-band renders never cut an adaptive tile mid-strip.
        const uint64_t fe = (((uint64_t)roi.y + halo) / coreRows + 1ull) * coreRows;
        if (fe < roiEndY) {
            firstEnd = (uint32_t)fe;
            bands = 1u + (uint32_t)(((uint64_t)roiEndY - fe + coreRows - 1u) / coreRows);
        } else {
            coreRows = roi.h;
            bands = 1u;
        }
    }
    const bool wantCompact = cropped || bands > 1u || frame->detail2x;
    if (!wantCompact) return true;

    out->compact = true;
    out->traceAligned = adaptMulti && bands > 1u;
    out->halo = halo;
    out->coreRows = coreRows;
    out->firstEnd = firstEnd;
    out->maxBh = (bands > 1u) ? (uint32_t)MIN((uint64_t)roi.h, (uint64_t)coreRows + 2ull * halo) : roi.h;
    out->bands = bands;
    return true;
}

static bool ensure_band_scratch(BsTrace *frame, const BsBandPlan *plan, unsigned passes,
                                BsSharedTex *output, char *err, size_t cap) {
    const float *c = frame->camera;
    const uint32_t sw = plan->roi.w, sh = plan->maxBh;
    const bool hasFront = passes > 0u && (c[BS_CAM_SPLIT_GLASS] > 0 || c[BS_CAM_GPU_SUN_INDEX] > 0);
    const bool hasSpecAlb = passes > 0u && frame->studioMIS;
    const bool generic = (frame->control & BsControlGeneric) != 0u;
    const bool needGuides = passes > 0u || generic;
    const uint32_t gw = needGuides ? sw : 1u, gh = needGuides ? sh : 1u;

    if (detailPlate.buf) detailPlate = (BsSharedTex){0};
    fog = nil; fogTmp = nil; focused = nil;
    reservoirs = nil; diGuide = nil;
    if (!hasFront) glints = nil;
    if (!hasSpecAlb) features.specularAlbedo = nil;
    if (passes == 0u) {
        radiance[1] = nil;
        glossy[0] = nil;
        glossy[1] = nil;
        features.idPair = nil;
        features.hitDistance = nil;
    } else if (passes == 1u) {
        glossy[1] = nil;
    }

    const bool needHalo = plan->bands > 1u && plan->halo > 0u;
    if (!needHalo) release_band_halo();

    if (!sobol ||
        !ensure_tex(&guide, gw, gh) ||
        !ensure_tex(&albedo, gw, gh) ||
        !ensure_tex(&radiance[0], sw, sh) ||
        (passes > 0u && !ensure_tex(&radiance[1], sw, sh)) ||
        (passes > 0u && !ensure_tex(&glossy[0], sw, sh)) ||
        (passes > 1u && !ensure_tex(&glossy[1], sw, sh)) ||
        (hasFront && !ensure_tex(&glints, sw, sh)) ||
        (hasSpecAlb && !ensure_tex(&features.specularAlbedo, sw, sh)) ||
        !bs_shared_tex_ensure(output, MTLPixelFormatRGBA16Float, plan->outW, plan->outH,
                              MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead))
        return error(err, cap, "Scene3D plate or guide allocation failed");

    if (passes > 0u && !bs_history_setup(&features, sw, sh, frame, err, cap))
        return false;

    if (needHalo) {
        const uint32_t hh = 2u * plan->halo;
        if (!ensure_tex(&g_bandHalo.rad, sw, hh) ||
            !ensure_tex(&g_bandHalo.gloss, sw, hh) ||
            !ensure_tex(&g_bandHalo.tmp, sw, hh) ||
            !ensure_tex_fmt(&g_bandHalo.idPair, MTLPixelFormatRG32Uint, sw, hh) ||
            !ensure_tex_fmt(&g_bandHalo.hitDist, MTLPixelFormatR32Float, sw, hh))
            return error(err, cap, "Scene3D band halo allocation failed");
    }
    return true;
}

static bool ensure_full_scratch(BsTrace *frame, BsSharedTex *plate, uint32_t w, uint32_t h,
                                unsigned passes, bool temporal, bool merge, bool oidn, bool di,
                                bool air, bool bilateral, bool photons, bool reveal,
                                uint32_t aovMask, char *err, size_t cap) {
    release_band_halo();
    const float *c = frame->camera;
    const bool post = air || photons;
    const uint32_t aw = (w + 1u) / 2u, ah = (h + 1u) / 2u;
    if (passes && !temporal && !merge && !bs_history_setup(&features, w, h, frame, err, cap))
        return false;
    const bool needGuides = passes || post || oidn || reveal || (aovMask & BsAovDefault) ||
                            merge || temporal || di || (frame->control & BsControlGeneric);
    const uint32_t gw = needGuides ? w : 1u, gh = needGuides ? h : 1u;
    const bool hasFront = passes && (c[BS_CAM_SPLIT_GLASS] > 0 || c[BS_CAM_GPU_SUN_INDEX] > 0);
    if (!(passes || post)) radiance[0] = nil;
    if (!(passes && (passes > 1 || post))) radiance[1] = nil;
    if (!hasFront) glints = nil;
    if (!(passes && frame->studioMIS)) features.specularAlbedo = nil;
    if (!passes) glossy[0] = nil;
    if (passes <= 1) glossy[1] = nil;
    if (!air) fog = nil;
    if (!bilateral) fogTmp = nil;
    if (!((air || oidn) && photons)) focused = nil;
    if (!sobol || !ensure_tex(&guide, gw, gh) || !ensure_tex(&albedo, gw, gh) ||
        ((passes || post) && !ensure_tex(&radiance[0], w, h)) ||
        (passes && (passes > 1 || post) && !ensure_tex(&radiance[1], w, h)) ||
        (hasFront && !ensure_tex(&glints, w, h)) ||
        (passes && frame->studioMIS && !ensure_tex(&features.specularAlbedo, w, h)) ||
        (passes && !ensure_tex(&glossy[0], w, h)) || (passes > 1 && !ensure_tex(&glossy[1], w, h)) ||
        (air && !ensure_tex(&fog, aw, ah)) || (bilateral && !ensure_tex(&fogTmp, aw, ah)) ||
        ((air || oidn) && photons && !ensure_tex(&focused, w, h)) ||
        !bs_shared_tex_ensure(plate, MTLPixelFormatRGBA16Float, w, h,
                              MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead))
        return error(err, cap, "Scene3D plate or guide allocation failed");
    return true;
}

static id<MTLCommandBuffer> encode_atrous(id<MTLCommandBuffer> cb, const BsTrace *frame,
                                          unsigned passes, bool temporal, id<MTLTexture> finalDst,
                                          BsTraceRegion localRoi, simd_uint2 origin,
                                          uint32_t fullW, uint32_t fullH,
                                          bool splitPasses, bool flushLast,
                                          char *err, size_t cap) {
    const float *c = frame->camera;
    const bool hasFront = c[BS_CAM_SPLIT_GLASS] > 0 || c[BS_CAM_GPU_SUN_INDEX] > 0;
    float slope = c[BS_CAM_CLOSE_TAN_HALF_FOV] > 0
        ? .5f * (c[BS_CAM_TAN_HALF_FOV] + c[BS_CAM_CLOSE_TAN_HALF_FOV])
        : c[BS_CAM_TAN_HALF_FOV];
    if (frame->control & BsControlWide) slope = 0;
    const float pupil = slope > 0
        ? .5f * (c[BS_CAM_LENS_RADIUS] + c[BS_CAM_CLOSE_LENS_RADIUS]) * fullH / (2 * slope)
        : 0;
    // Use the smallest eligible spatial budget for the coverage guide.
    float samples = c[BS_CAM_OPAQUE_SPP] > 0 ? fminf(c[BS_CAM_SPP], c[BS_CAM_OPAQUE_SPP]) : c[BS_CAM_SPP];
    if (c[BS_CAM_ADAPTIVE_ERROR] > 0) samples = fminf(samples, c[BS_CAM_MIN_SPP]);
    if (frame->viewerBatch) samples += frame->viewerStart;

    for (unsigned j = 0; j < passes; ++j) {
        id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb, "Scene3D atrous", err, cap);
        if (!ce) return nil;
        const bool last = j + 1u == passes;
        [ce setComputePipelineState:filter];
        [ce setTexture:(temporal && j == 0) ? features.diffuse : radiance[j % 2] atIndex:0];
        [ce setTexture:features.idPair atIndex:7];
        [ce setTexture:guide atIndex:1];
        [ce setTexture:albedo atIndex:2];
        [ce setTexture:last ? finalDst : radiance[1 - j % 2] atIndex:3];
        [ce setTexture:(temporal && j == 0) ? features.specular : glossy[j % 2] atIndex:4];
        [ce setTexture:!last ? glossy[1 - j % 2] : nil atIndex:5];
        // Clear slot 6 explicitly and gate it in tuning[11]: otherwise an
        // unbound front texture can alias svgf's f->diffuse or the HDRI dome.
        [ce setTexture:hasFront ? glints : nil atIndex:6];
        [ce setTexture:features.hitDistance atIndex:8];
        [ce setTexture:frame->studioMIS ? features.specularAlbedo : nil atIndex:9];
        const float tuning[21] = {
            (float)j, (float)passes, frame->denoisePhi.x, frame->denoisePhi.y,
            c[BS_CAM_HISTORY_COUNT], 2 * slope / fullH, frame->coverageFilter, pupil,
            .5f * (1 / c[BS_CAM_FOCUS] + 1 / c[BS_CAM_CLOSE_FOCUS]), samples,
            frame->studioMIS, hasFront ? 1.f : 0.f, frame->viewerDraft ? 1.f : 0.f,
            (float)localRoi.x, (float)localRoi.y,
            (float)(localRoi.x + localRoi.w - 1u), (float)(localRoi.y + localRoi.h - 1u),
            (float)origin.x, (float)origin.y, (float)(fullW - 1u), (float)(fullH - 1u),
        };
        [ce setBytes:tuning length:sizeof(tuning) atIndex:0];
        if (!bs_metal_dispatch(ce, localRoi.w, localRoi.h)) return nil;
        if (splitPasses && (!last || flushLast)) {
            if (!bs_metal_finish(cb, "Scene3D atrous", err, cap) || !strip_verify_pending(err, cap)) {
                strip_clear_pending();
                bs_trace_spheres_invalidate();
                return nil;
            }
            cb = [bs_metal_queue() commandBuffer];
            if (!cb) { bs_err_set(err, cap, "Scene3D command buffer unavailable"); return nil; }
        }
    }
    return cb;
}

static void band_copy_rows(id<MTLBlitCommandEncoder> blit, id<MTLTexture> src, uint32_t srcY,
                           id<MTLTexture> dst, uint32_t dstY, uint32_t w, uint32_t rows) {
    [blit copyFromTexture:src sourceSlice:0 sourceLevel:0
             sourceOrigin:MTLOriginMake(0, srcY, 0) sourceSize:MTLSizeMake(w, rows, 1)
                toTexture:dst destinationSlice:0 destinationLevel:0
        destinationOrigin:MTLOriginMake(0, dstY, 0)];
}

static void band_shift_rows(id<MTLBlitCommandEncoder> blit, id<MTLTexture> tex,
                            id<MTLTexture> scratch, uint32_t srcY, uint32_t w, uint32_t rows) {
    if (!tex || srcY == 0u) return;
    band_copy_rows(blit, tex, srcY, scratch, 0u, w, rows);
    band_copy_rows(blit, scratch, 0u, tex, 0u, w, rows);
}

static id<MTLCommandBuffer> run_trace_bands(id<MTLCommandBuffer> cb, Accel tree, BsTrace *frame,
                                            BsSharedTex *output, id<MTLTexture> backdrop,
                                            const BsBandPlan *plan, uint32_t w, uint32_t h,
                                            unsigned passes, bool gpuInfo, char *err, size_t cap) {
    const float *c = frame->camera;
    const BsTraceRegion roi = plan->roi;
    const uint32_t roiEndY = roi.y + roi.h;
    const bool hasFront = passes > 0u && (c[BS_CAM_SPLIT_GLASS] > 0 || c[BS_CAM_GPU_SUN_INDEX] > 0);
    const bool hasSpecAlb = passes > 0u && frame->studioMIS;
    const simd_uint2 full = simd_make_uint2(w, h);
    uint32_t prevOv = 0u, prevSrcY = 0u;
    double maxBandMs = 0.0;

    for (uint32_t b = 0u; b < plan->bands; ++b) {
        struct timespec bt0 = {0};
        if (gpuInfo && plan->bands > 1u) clock_gettime(CLOCK_MONOTONIC, &bt0);
        uint32_t cy0, cy1, by0, by1;
        if (plan->traceAligned) {
            const uint32_t prevEnd = b == 0u ? roi.y : plan->firstEnd + (b - 1u) * plan->coreRows;
            by1 = b == 0u ? plan->firstEnd : (uint32_t)MIN((uint64_t)roiEndY, (uint64_t)prevEnd + plan->coreRows);
            cy0 = b == 0u ? roi.y : prevEnd - plan->halo;
            cy1 = by1 == roiEndY ? roiEndY : by1 - plan->halo;
            by0 = (cy0 > roi.y + plan->halo) ? (cy0 - plan->halo) : roi.y;
        } else {
            cy0 = roi.y + b * plan->coreRows;
            cy1 = MIN(roiEndY, cy0 + plan->coreRows);
            by0 = (cy0 > roi.y + plan->halo) ? (cy0 - plan->halo) : roi.y;
            by1 = (uint32_t)MIN((uint64_t)roiEndY, (uint64_t)cy1 + plan->halo);
        }
        const uint32_t bh = by1 - by0;
        const simd_uint2 origin = simd_make_uint2(roi.x, by0);

        if (prevOv > 0u) {
            id<MTLBlitCommandEncoder> blit = bs_metal_blit(cb, "Scene3D band halo restore", err, cap);
            if (!blit) return nil;
            band_copy_rows(blit, g_bandHalo.rad, 0u, radiance[0], 0u, roi.w, prevOv);
            band_copy_rows(blit, g_bandHalo.gloss, 0u, glossy[0], 0u, roi.w, prevOv);
            if (prevSrcY > 0u) {
                band_copy_rows(blit, g_bandHalo.idPair, 0u, features.idPair, 0u, roi.w, prevOv);
                band_copy_rows(blit, g_bandHalo.hitDist, 0u, features.hitDistance, 0u, roi.w, prevOv);
                band_shift_rows(blit, guide, g_bandHalo.tmp, prevSrcY, roi.w, prevOv);
                band_shift_rows(blit, albedo, g_bandHalo.tmp, prevSrcY, roi.w, prevOv);
                if (hasFront) band_shift_rows(blit, glints, g_bandHalo.tmp, prevSrcY, roi.w, prevOv);
                if (hasSpecAlb) band_shift_rows(blit, features.specularAlbedo, g_bandHalo.tmp, prevSrcY, roi.w, prevOv);
            }
            [blit endEncoding];
        }

        const uint32_t newY = by0 + prevOv;
        if (by1 > newY) {
            const BsTraceRegion traceRoi = { roi.x, newY, roi.w, by1 - newY };
            frame->aovMask = 0u;
            cb = trace_strips_at(cb, tree, frame, radiance[0], backdrop, false,
                                 traceRoi, origin, full, err, cap);
            if (!cb) return nil;
        }

        uint32_t nextOv = 0u, nextSrcY = 0u;
        if (b + 1u < plan->bands && plan->halo > 0u) {
            const uint32_t nextBy0 = (cy1 > roi.y + plan->halo) ? (cy1 - plan->halo) : roi.y;
            if (by1 > nextBy0) {
                nextOv = by1 - nextBy0;
                nextSrcY = nextBy0 - by0;
                id<MTLBlitCommandEncoder> blit = bs_metal_blit(cb, "Scene3D band halo save", err, cap);
                if (!blit) return nil;
                band_copy_rows(blit, radiance[0], nextSrcY, g_bandHalo.rad, 0u, roi.w, nextOv);
                band_copy_rows(blit, glossy[0], nextSrcY, g_bandHalo.gloss, 0u, roi.w, nextOv);
                if (nextSrcY > 0u) {
                    band_copy_rows(blit, features.idPair, nextSrcY, g_bandHalo.idPair, 0u, roi.w, nextOv);
                    band_copy_rows(blit, features.hitDistance, nextSrcY, g_bandHalo.hitDist, 0u, roi.w, nextOv);
                }
                [blit endEncoding];
            }
        }

        id<MTLTexture> bandOut = radiance[0];
        if (passes > 0u) {
            bandOut = radiance[passes % 2u];
            const BsTraceRegion localRoi = { 0u, 0u, roi.w, bh };
            cb = encode_atrous(cb, frame, passes, false, bandOut, localRoi, origin, w, h, false, false, err, cap);
            if (!cb) return nil;
        }

        const uint32_t coreOffY = cy0 - by0, coreH = cy1 - cy0;
        if (frame->detail2x) {
            if (!detail_resolve_region(cb, bandOut, output->tex, nil, nil,
                                       simd_make_uint4(0u, coreOffY, roi.x / 2u, cy0 / 2u),
                                       roi.w / 2u, coreH / 2u, err, cap))
                return nil;
        } else {
            id<MTLBlitCommandEncoder> blit = bs_metal_blit(cb, "Scene3D band publish", err, cap);
            if (!blit) return nil;
            [blit copyFromTexture:bandOut sourceSlice:0 sourceLevel:0
                     sourceOrigin:MTLOriginMake(0, coreOffY, 0) sourceSize:MTLSizeMake(roi.w, coreH, 1)
                        toTexture:output->tex destinationSlice:0 destinationLevel:0
                destinationOrigin:MTLOriginMake(roi.x, cy0, 0)];
            [blit endEncoding];
        }

        prevOv = nextOv;
        prevSrcY = nextSrcY;
        if (b + 1u < plan->bands) {
            if (!bs_metal_finish(cb, "Scene3D band", err, cap) || !strip_verify_pending(err, cap)) {
                strip_clear_pending();
                bs_trace_spheres_invalidate();
                return nil;
            }
            if (gpuInfo) {
                struct timespec bt1 = {0};
                clock_gettime(CLOCK_MONOTONIC, &bt1);
                double ms = (double)(bt1.tv_sec - bt0.tv_sec) * 1000.0 +
                            (double)(bt1.tv_nsec - bt0.tv_nsec) * 1e-6;
                if (ms > maxBandMs) maxBandMs = ms;
            }
            cb = [bs_metal_queue() commandBuffer];
            if (!cb) { bs_err_set(err, cap, "Scene3D band command buffer unavailable"); return nil; }
        }
    }
    if (gpuInfo && plan->bands > 1u)
        fprintf(stderr, "trace: bands=%u core_rows=%u halo=%u scratch=%ux%u max_band_ms=%.1f\n",
                plan->bands, plan->coreRows, plan->halo, roi.w, plan->maxBh, maxBandMs);
    return cb;
}
