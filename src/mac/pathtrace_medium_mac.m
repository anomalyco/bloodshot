// Medium3D side-table parsing and index-matched (ior == 1) instance indexing.
#import "pathtrace_internal.h"
#include <math.h>
#include <string.h>

#pragma GCC visibility push(hidden)

void bs_trace_mediums_clear(BsTrace *frame) {
    if (!frame) return;
    frame->mediums.buf = nil;
    frame->mediums.raw = nil;
    frame->mediums.count = 0;
    frame->mediums.lit = false;
    frame->mediums.active = false;
    frame->mediums.analyticBoxes = false;
    frame->mediums.tlasNulls = false;
}

static bool medium_finite_nonneg3(const float v[3]) {
    return isfinite(v[0]) && isfinite(v[1]) && isfinite(v[2]) &&
           v[0] >= 0.f && v[1] >= 0.f && v[2] >= 0.f;
}

// Conservative across trilinear neighbours: check global per-channel nonzero bits
// (R=scatter, G=absorption, B=emission, A=mask) before multiplying by the mask.
static bool medium_is_active(const BsMedium3D *m, uint8_t nz) {
    if (m->sigma_a_base[0] > 0.f || m->sigma_a_base[1] > 0.f || m->sigma_a_base[2] > 0.f)
        return true;
    if ((nz & 8u) == 0u) return false;
    if (m->sigma_s_scale > 0.f && (nz & 1u) != 0u) return true;
    if ((m->sigma_a_scale[0] > 0.f || m->sigma_a_scale[1] > 0.f || m->sigma_a_scale[2] > 0.f) &&
        (nz & 2u) != 0u) return true;
    if (m->emit_scale > 0.f &&
        (m->emit_color[0] > 0.f || m->emit_color[1] > 0.f || m->emit_color[2] > 0.f) &&
        (nz & 4u) != 0u) return true;
    return false;
}

bool bs_trace_mediums_parse(const uint32_t *mediums, uint64_t nwords,
                            BsTrace *frame, char *err, size_t cap) {
    bs_trace_mediums_clear(frame);
    if (!frame) return bs_trace_err(err, cap, "invalid Scene3D Medium3D target");
    if (nwords > 0 && !mediums) return bs_trace_err(err, cap, "invalid Scene3D Medium3D slice");
    if (nwords == 0) return true;
    if ((nwords % BS_MEDIUM_WORDS) != 0)
        return bs_trace_err(err, cap, "invalid Scene3D Medium3D record stride");
    const uint64_t count64 = nwords / BS_MEDIUM_WORDS;
    if (count64 > BS_MEDIUM_MAX_COUNT)
        return bs_trace_err(err, cap, "oversized Scene3D Medium3D side-table");
    const uint32_t mcount = (uint32_t)count64;
    const BsMedium3D *src = (const BsMedium3D *)mediums;
    for (uint32_t i = 0; i < mcount; ++i) {
        const BsMedium3D *m = &src[i];
        if (!isfinite(m->center[0]) || !isfinite(m->center[1]) || !isfinite(m->center[2]))
            return bs_trace_err(err, cap, "non-finite Scene3D Medium3D center");
        if (!isfinite(m->half_extent[0]) || !isfinite(m->half_extent[1]) || !isfinite(m->half_extent[2]) ||
            m->half_extent[0] <= 0.f || m->half_extent[1] <= 0.f || m->half_extent[2] <= 0.f)
            return bs_trace_err(err, cap, "invalid Scene3D Medium3D half_extent");
        if (!isfinite(m->majorant) || m->majorant <= 0.f ||
            !isfinite(m->sigma_s_scale) || m->sigma_s_scale < 0.f ||
            !isfinite(m->emit_scale) || m->emit_scale < 0.f ||
            !medium_finite_nonneg3(m->sigma_a_base) ||
            !medium_finite_nonneg3(m->sigma_a_scale) ||
            !medium_finite_nonneg3(m->emit_color))
            return bs_trace_err(err, cap, "invalid Scene3D Medium3D optical coefficient");
        if (!isfinite(m->phase_g) || m->phase_g < -0.99f || m->phase_g > 0.99f)
            return bs_trace_err(err, cap, "Scene3D Medium3D phase_g out of [-0.99, 0.99]");
        if (!isfinite(m->skin_frost) || m->skin_frost < 0.f || m->skin_frost > 1.f)
            return bs_trace_err(err, cap, "Scene3D Medium3D skin_frost out of [0, 1]");
        if (m->vol_slot == 0u || m->vol_slot > BS_MAP_MAX_COUNT)
            return bs_trace_err(err, cap, "invalid Scene3D Medium3D volume index");
        if (m->max_steps == 0u || m->max_steps > BS_MEDIUM_MAX_STEPS ||
            m->max_scatters > BS_MEDIUM_MAX_SCATTERS)
            return bs_trace_err(err, cap, "Scene3D Medium3D step or scatter cap out of range");
        if (m->flags & ~(uint32_t)BS_MEDIUM_FLAGS_VALID)
            return bs_trace_err(err, cap, "Scene3D Medium3D reserved flags nonzero");
    }
    const NSUInteger totalBytes = (NSUInteger)((BS_MEDIUM_HEADER_WORDS + nwords) * sizeof(uint32_t));
    id<MTLBuffer> buf = bs_trace_shared(NULL, totalBytes);
    if (!buf) return bs_trace_err(err, cap, "Scene3D Medium3D buffer allocation failed");
    uint32_t *hdr = (uint32_t *)buf.contents;
    hdr[0] = mcount;
    hdr[1] = 0u;
    hdr[2] = 0u;
    hdr[3] = 0u;
    BsMedium3D *dst = (BsMedium3D *)(hdr + BS_MEDIUM_HEADER_WORDS);
    memcpy(dst, src, (size_t)nwords * sizeof(uint32_t));
    bs_maps_begin_volumes();
    bool lit = false, active = false;
    for (uint32_t i = 0; i < mcount; ++i) {
        uint32_t slot = 0u;
        uint8_t nz = 0u;
        if (!bs_maps_upload_vol3d(src[i].vol_slot, &slot, &nz, err, cap)) return false;
        dst[i].vol_slot = slot;
        if (medium_is_active(&src[i], nz)) {
            active = true;
            lit = lit || (src[i].flags & BS_MEDIUM_LIT) != 0u;
        }
    }
    frame->mediums.lit = lit;
    frame->mediums.active = active;
    frame->mediums.buf = buf;
    frame->mediums.raw = [NSData dataWithBytes:mediums length:(NSUInteger)nwords * sizeof(uint32_t)];
    frame->mediums.count = mcount;
    // Studio MIS assumes empty air between panels and optical shells (no active open-air Vol3D).
    if (active) frame->studioMIS = false;
    return true;
}

// Append a compact list of index-matched (ior == 1) Medium3D instance bounds
// after the HeteroMedium records in frame->mediums.buf so primary and PaneSplit
// rays can seed their enclosing medium stack without scanning frame->objects.
#import "pathtrace_medium_box.h"

// Header words: [0] = mcount, [1] = nullVolCount, [2] = wordOffset, [3] = analyticBoxes.
// Each entry is two float4s: (bmin.xyz, bitcast(inst)), (bmax.xyz, bitcast(prio)).
bool bs_trace_mediums_index_instances(BsTrace *frame, char *err, size_t cap) {
    if (!frame || !frame->mediums.count || !frame->mediums.buf) return true;
    frame->mediums.analyticBoxes = false;
    frame->mediums.tlasNulls = false;
    const uint32_t *medSrc = (const uint32_t *)frame->mediums.buf.contents;
    const uint32_t mcount = frame->mediums.count;
    const uint32_t baseWords = BS_MEDIUM_HEADER_WORDS + mcount * BS_MEDIUM_WORDS;
    const bool hasExt = frame->matExt.extCount > 0u && frame->matExt.buf != nil &&
                        frame->objects != nil && frame->count > 0u;
    const uint32_t *meTbl = hasExt ? (const uint32_t *)frame->matExt.buf.contents : NULL;
    const uint32_t drawCount = hasExt ? meTbl[0] : 0u;
    const uint32_t extCount = hasExt ? meTbl[1] : 0u;
    const uint32_t *extOfDraw = hasExt ? (meTbl + BS_MAT_EXT_HEADER_WORDS) : NULL;
    const BsMatExt *recs = hasExt ? (const BsMatExt *)(meTbl + meTbl[2]) : NULL;
    const BsObject *objs = hasExt ? (const BsObject *)frame->objects.contents : NULL;
    // Even when every Medium3D is optically empty, keep the medium path active if
    // an instance uses dielectric_priority (nested air cavity) or attaches a
    // Medium3D to an ior != 1 shell whose homogeneous tint/interior it overrides.
    if (!frame->mediums.active && hasExt) {
        for (NSUInteger i = 0; i < frame->count; ++i) {
            const BsObject *o = &objs[i];
            if (o->finish.w != BS_DRAW_INSTANCE) continue;
            const uint32_t d = o->label.x;
            if (d >= drawCount) continue;
            const uint32_t extId = extOfDraw[d];
            if (!extId || extId > extCount) continue;
            const BsMatExt *ext = &recs[extId - 1u];
            if (!ext->medium_id || ext->medium_id > mcount) continue;
            const bool overridesShell = o->medium.w != 1.f &&
                (simd_reduce_max(o->medium.xyz) > 0.f || bs_scatter_rate(o) > 0.f ||
                 (!o->pbr.y && simd_reduce_max(o->emit.xyz) > 0.f) ||
                 o->base.x != 1.f || o->base.y != 1.f || o->base.z != 1.f);
            if (ext->dielectric_priority > 0u || overridesShell) {
                frame->mediums.active = true;
                frame->studioMIS = false;
                break;
            }
        }
    }
    // Hide optically empty ior == 1 Medium3D hulls from the TLAS so tier=surface
    // never hits them as opaque blockers; keep BsControlGeneric on the full path.
    if (!frame->mediums.active && !(frame->control & BsControlGeneric)) {
        if (hasExt && frame->descriptors) {
            const bool moving = bs_traversal(frame) != BsStatic;
            for (NSUInteger i = 0; i < frame->count; ++i) {
                const BsObject *o = &objs[i];
                if (o->finish.w != BS_DRAW_INSTANCE || o->medium.w != 1.f) continue;
                const uint32_t d = o->label.x;
                if (d >= drawCount) continue;
                const uint32_t extId = extOfDraw[d];
                if (!extId || extId > extCount || !recs[extId - 1u].medium_id ||
                    recs[extId - 1u].medium_id > mcount) continue;
                if (moving)
                    ((MTLAccelerationStructureMotionInstanceDescriptor *)frame->descriptors.contents)[i].mask = 0u;
                else
                    ((MTLAccelerationStructureInstanceDescriptor *)frame->descriptors.contents)[i].mask = 0u;
            }
        }
        return true;
    }
    uint32_t nVol = 0u;
    if (hasExt) {
        for (NSUInteger i = 0; i < frame->count; ++i) {
            const BsObject *o = &objs[i];
            if (o->finish.w != BS_DRAW_INSTANCE || o->medium.w != 1.f) continue;
            const uint32_t d = o->label.x;
            if (d >= drawCount) continue;
            const uint32_t extId = extOfDraw[d];
            if (extId && extId <= extCount && recs[extId - 1u].medium_id > 0u &&
                recs[extId - 1u].medium_id <= mcount)
                ++nVol;
        }
    }
    if (nVol == 0u && medSrc[1] == 0u) return true;
    const NSUInteger totalBytes = ((NSUInteger)baseWords + (NSUInteger)nVol * 8u) * sizeof(uint32_t);
    id<MTLBuffer> buf = bs_trace_shared(NULL, totalBytes);
    if (!buf) return bs_trace_err(err, cap, "Scene3D Medium3D instance index allocation failed");
    uint32_t *dst = (uint32_t *)buf.contents;
    memcpy(dst, medSrc, (size_t)baseWords * sizeof(uint32_t));
    dst[1] = nVol;
    dst[2] = baseWords;
    dst[3] = 0u;
    if (nVol > 0u) {
        const BsMedium3D *meds = (const BsMedium3D *)(medSrc + BS_MEDIUM_HEADER_WORDS);
        const BsTraceBank bank = bs_trace_bank();
        const BsMeshMeta *metas = (const BsMeshMeta *)bank.meshMeta.bytes;
        const NSUInteger metaCount = bank.meshMeta.length / sizeof(BsMeshMeta);
        simd_float4 *out = (simd_float4 *)(dst + baseWords);
        bool analytic = nVol <= 8u && !(frame->control & BsControlGeneric) &&
                        !frame->viewerIds && !frame->burnMeshes && !frame->plume &&
                        frame->cryo.lo.w <= 0.f && frame->localLight.w <= 0.f &&
                        frame->camera[BS_CAM_AIR_SIGMA_S] <= 0.f &&
                        frame->camera[BS_CAM_AIR_SIGMA_A] <= 0.f && frame->descriptors != nil;
        for (NSUInteger i = 0; analytic && i < frame->count; ++i)
            if (objs[i].finish.w == BS_DRAW_PANE || objs[i].finish.w == BS_DRAW_OPTICAL_SHELL) analytic = false;
        uint32_t k = 0u;
        for (NSUInteger i = 0; i < frame->count && k < nVol; ++i) {
            const BsObject *o = &objs[i];
            if (o->finish.w != BS_DRAW_INSTANCE || o->medium.w != 1.f) continue;
            const uint32_t d = o->label.x;
            if (d >= drawCount) continue;
            const uint32_t extId = extOfDraw[d];
            if (!extId || extId > extCount) continue;
            const BsMatExt *ext = &recs[extId - 1u];
            if (!ext->medium_id || ext->medium_id > mcount) continue;
            const uint32_t mi = (uint32_t)o->finish.z;
            simd_float3 bmin, bmax;
            if (metas && mi < metaCount) {
                bmin = metas[mi].bmin;
                bmax = metas[mi].bmax;
            } else {
                const BsMedium3D *m = &meds[ext->medium_id - 1u];
                simd_float3 c = simd_make_float3(m->center[0], m->center[1], m->center[2]);
                simd_float3 h = simd_make_float3(m->half_extent[0], m->half_extent[1], m->half_extent[2]);
                bmin = c - h;
                bmax = c + h;
            }
            const uint32_t inst = (uint32_t)i, prio = ext->dielectric_priority & 0xffu;
            float instBits = 0.f, prioBits = 0.f;
            memcpy(&instBits, &inst, sizeof(instBits));
            memcpy(&prioBits, &prio, sizeof(prioBits));
            out[2u * k] = simd_make_float4(bmin, instBits);
            out[2u * k + 1u] = simd_make_float4(bmax, prioBits);
            if (analytic && !(metas && mi < metaCount && bs_is_analytic_null_box(o, ext, &bank, bmin, bmax)))
                analytic = false;
            ++k;
        }
        // Sort outermost (largest world-space box volume) first, tie-breaking by
        // ascending authored draw ordinal (label.x), so equal-priority nested
        // boxes push outer-before-inner and match outside-entry LIFO order.
        for (uint32_t a = 1u; a < k; ++a) {
            const simd_float4 loA = out[2u * a], hiA = out[2u * a + 1u];
            uint32_t instA = 0u;
            const float wA = loA.w; memcpy(&instA, &wA, sizeof(instA));
            const BsObject *oA = &objs[instA];
            const simd_float3 eA = simd_max(hiA.xyz - loA.xyz, 0.f);
            const float detA = fabsf(simd_dot(oA->x.xyz, simd_cross(oA->y.xyz, oA->z.xyz)));
            const float volA = eA.x * eA.y * eA.z * detA;
            uint32_t b = a;
            while (b > 0u) {
                const simd_float4 loB = out[2u * (b - 1u)], hiB = out[2u * (b - 1u) + 1u];
                uint32_t instB = 0u;
                const float wB = loB.w; memcpy(&instB, &wB, sizeof(instB));
                const BsObject *oB = &objs[instB];
                const simd_float3 eB = simd_max(hiB.xyz - loB.xyz, 0.f);
                const float detB = fabsf(simd_dot(oB->x.xyz, simd_cross(oB->y.xyz, oB->z.xyz)));
                const float volB = eB.x * eB.y * eB.z * detB;
                if (volB > volA || (volB == volA && oB->label.x <= oA->label.x)) break;
                out[2u * b] = loB;
                out[2u * b + 1u] = hiB;
                --b;
            }
            out[2u * b] = loA;
            out[2u * b + 1u] = hiA;
        }
        dst[1] = k;
        if (analytic && k > 0u) {
            const bool moving = bs_traversal(frame) != BsStatic;
            for (uint32_t a = 0u; a < k; ++a) {
                uint32_t inst = 0u; const float w = out[2u * a].w; memcpy(&inst, &w, sizeof(inst));
                if (moving) ((MTLAccelerationStructureMotionInstanceDescriptor *)frame->descriptors.contents)[inst].mask = 0u;
                else ((MTLAccelerationStructureInstanceDescriptor *)frame->descriptors.contents)[inst].mask = 0u;
            }
            dst[3] = 1u;
            frame->mediums.analyticBoxes = true;
        } else if (k > 0u) {
            frame->mediums.tlasNulls = true;
        }
    }
    frame->mediums.buf = buf;
    return true;
}

#pragma GCC visibility pop
