// Material validation and identity for the packed Scene3D records.
#import "pathtrace_internal.h"
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#pragma GCC visibility push(hidden)

static bool bs_integer(float x, float a, float b) {
    return x >= a && x <= b && floorf(x) == x;
}
static inline bool bs_in(float x, float a, float b) { return x >= a && x <= b; }
static inline bool bs_ge0(float x) { return x >= 0.0f && isfinite(x); }
static inline bool bs_gt(float x, float a) { return x > a && isfinite(x); }

__attribute__((format(printf, 3, 4)))
static bool bs_mat_fail(char *reason, size_t cap, const char *fmt, ...) {
    if (reason && cap > 0) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(reason, cap, fmt, ap);
        va_end(ap);
    }
    return false;
}

bool bs_material_validate(const BsObject *o, char *reason, size_t cap) {
    const float kind = o->finish.w;
    if (!bs_integer(kind, BS_DRAW_KIND_MIN, BS_DRAW_KIND_MAX))
        return bs_mat_fail(reason, cap, "kind=%g out of integer [%d, %d]", kind, BS_DRAW_KIND_MIN, BS_DRAW_KIND_MAX);
    float binding = bs_alpha_binding(o);
    if (!bs_integer(binding, 0, 9 * 4096 - 1))
        return bs_mat_fail(reason, cap, "invalid alpha_map binding");
    if (binding && !(o->optic.w >= 0 && o->optic.w <= 1))
        return bs_mat_fail(reason, cap, "alpha_cutoff=%g out of [0, 1]", o->optic.w);
    if (!bs_integer(o->closeY.w, 0, 5))
        return bs_mat_fail(reason, cap, "reflection_set=%g out of integer [0, 5]", o->closeY.w);
    if (kind == BS_DRAW_CRYO) return bs_cryo_validate(o, reason, cap);
    if (kind == -8) {
        if (!bs_in(o->cone.y, 0, 1))
            return bs_mat_fail(reason, cap, "mist folds=%g out of [0, 1]", o->cone.y);
        if (!simd_all((o->base.xyz >= 0) & (o->base.xyz < INFINITY)))
            return bs_mat_fail(reason, cap, "mist source has negative or non-finite component (%g)", simd_reduce_min(o->base.xyz));
    }
    if (kind == -6) {
        if (!bs_gt(o->medium.w, 1))
            return bs_mat_fail(reason, cap, "optical_shell ior=%g must be > 1", o->medium.w);
        if (!bs_gt(o->cone.x, 0))
            return bs_mat_fail(reason, cap, "optical_shell thickness=%g must be > 0", o->cone.x);
        if (o->lamp.w != 1)
            return bs_mat_fail(reason, cap, "optical_shell transmission=%g must be 1", o->lamp.w);
    }
    const bool sss = kind != BS_DRAW_PLUME && (o->closeZ.w > 0 || simd_reduce_max(o->media.xyz) > 0);
    if (!bs_ge0(o->closeZ.w))
        return bs_mat_fail(reason, cap, "subsurface=%g must be >= 0", o->closeZ.w);
    if (sss) {
        if (kind != 0)
            return bs_mat_fail(reason, cap, "subsurface requires ordinary instance (kind=%g)", kind);
        if (o->cone.w == 6)
            return bs_mat_fail(reason, cap, "subsurface cannot combine with fiber");
        if (o->medium.w > 1 && o->lamp.w >= 1)
            return bs_mat_fail(reason, cap,
                "subsurface cannot combine with full dielectric transmission (ior=%g, transmission=%g)", o->medium.w, o->lamp.w);
        if (o->lamp.z > 0)
            return bs_mat_fail(reason, cap, "subsurface cannot combine with diffuse_transmission");
        if (o->emit.w > 0)
            return bs_mat_fail(reason, cap, "subsurface cannot combine with metallic=%g", o->emit.w);
        if (o->pbr.x > 0)
            return bs_mat_fail(reason, cap, "subsurface cannot combine with metallic_roughness_map");
        if (o->pbr.z > 0)
            return bs_mat_fail(reason, cap, "subsurface cannot combine with metallic_map");
        if (o->x.w > 0)
            return bs_mat_fail(reason, cap, "subsurface cannot combine with wetness=%g", o->x.w);
    }
    if (!bs_in(o->z.w, 0, 1))
        return bs_mat_fail(reason, cap, "weathering=%g out of [0, 1]", o->z.w);
    if (!bs_in(o->x.w, 0, 1))
        return bs_mat_fail(reason, cap, "wetness=%g out of [0, 1]", o->x.w);
    if (!simd_all((o->coat.xyz >= 0) & (o->coat.xyz <= 1)))
        return bs_mat_fail(reason, cap, "coat_color=(%g, %g, %g) out of [0, 1]", o->coat.x, o->coat.y, o->coat.z);
    if (!bs_in(o->coat.w, 1, 3))
        return bs_mat_fail(reason, cap, "coat_ior=%g out of [1, 3]", o->coat.w);
    if (!bs_in(o->film.w, 1, 3))
        return bs_mat_fail(reason, cap, "base_ior=%g out of [1, 3]", o->film.w);
    if (!bs_in(o->film.x, 0, 1e6f))
        return bs_mat_fail(reason, cap, "film_thickness_nm=%g out of [0, 1e6]", o->film.x);
    if (!bs_in(o->film.y, 1, 4))
        return bs_mat_fail(reason, cap, "film_ior=%g out of [1, 4]", o->film.y);
    if (!bs_ge0(o->film.z))
        return bs_mat_fail(reason, cap, "film_sigma_nm=%g must be >= 0", o->film.z);
    if (kind == 0) {
        if (!bs_integer(o->origin.w, 0, 1023))
            return bs_mat_fail(reason, cap, "shadow_group/camera_visible/transparent_shadows tag=%g out of integer [0, 1023]", o->origin.w);
        if (!bs_in(o->lamp.x, 0, 1))
            return bs_mat_fail(reason, cap, "print_mix=%g out of [0, 1]", o->lamp.x);
        if (!bs_in(o->lamp.y, 0, 1))
            return bs_mat_fail(reason, cap, "transmission_roughness=%g out of [0, 1]", o->lamp.y);
        if (!simd_all((o->cone.xyz >= 0) & (o->cone.xyz < INFINITY)))
            return bs_mat_fail(reason, cap, "print_color has negative or non-finite component (%g)", simd_reduce_min(o->cone.xyz));
        if (!simd_all((o->fuzz.xyz >= 0) & (o->fuzz.xyz <= 1)))
            return bs_mat_fail(reason, cap, "fuzz_color=(%g, %g, %g) out of [0, 1]", o->fuzz.x, o->fuzz.y, o->fuzz.z);
        if (!bs_in(o->fuzz.w, 0, 1))
            return bs_mat_fail(reason, cap, "fuzz_weight=%g out of [0, 1]", o->fuzz.w);
        if (!bs_in(o->surface.x, 0, 1))
            return bs_mat_fail(reason, cap, "fuzz_roughness=%g out of [0, 1]", o->surface.x);
        if (!bs_in(o->surface.y, 0, 1))
            return bs_mat_fail(reason, cap, "diffuse_roughness=%g out of [0, 1]", o->surface.y);
        if (!bs_ge0(o->surface.z))
            return bs_mat_fail(reason, cap, "specular_weight=%g must be >= 0", o->surface.z);
        if (!bs_ge0(o->surface.w))
            return bs_mat_fail(reason, cap, "coat_normal_strength=%g must be >= 0", o->surface.w);
        if (!bs_ge0(o->aux_maps.w))
            return bs_mat_fail(reason, cap, "height_scale=%g must be >= 0", o->aux_maps.w);
        if (!simd_all((o->spec_tint.xyz >= 0) & (o->spec_tint.xyz <= 1)))
            return bs_mat_fail(reason, cap, "specular_tint=(%g, %g, %g) out of [0, 1]", o->spec_tint.x, o->spec_tint.y, o->spec_tint.z);
        if (!bs_in(o->spec_tint.w, 0, 1))
            return bs_mat_fail(reason, cap, "ao_strength=%g out of [0, 1]", o->spec_tint.w);
    }
    if (kind == -4) {
        if (!bs_gt(o->medium.w, 1))
            return bs_mat_fail(reason, cap, "pane ior=%g must be > 1", o->medium.w);
        if (!bs_gt(o->cone.x, 0))
            return bs_mat_fail(reason, cap, "pane thickness=%g must be > 0", o->cone.x);
        if (!bs_in(o->cone.z, 0, .087267f))
            return bs_mat_fail(reason, cap, "pane slope_rms_rad=%g out of [0, 0.087267]", o->cone.z);
    }
    if (kind == -2) {
        if (!bs_gt(o->cone.x, 0))
            return bs_mat_fail(reason, cap, "regolith radius=%g must be > 0", o->cone.x);
        if (!bs_ge0(o->cone.y))
            return bs_mat_fail(reason, cap, "regolith max_relief=%g must be >= 0", o->cone.y);
        if (o->lamp.y) {
            if (!bs_gt(o->cone.y, 0))
                return bs_mat_fail(reason, cap, "surveyed_regolith max_relief=%g must be > 0 with detail map", o->cone.y);
            if (!simd_all((o->lamp.xw > 0) & (o->lamp.xw < INFINITY)))
                return bs_mat_fail(reason, cap, "surveyed_regolith size=(%g, %g) must be > 0", o->lamp.x, o->lamp.w);
            if (!simd_all((o->cone.zw >= 0) & (o->cone.zw < INFINITY)))
                return bs_mat_fail(reason, cap, "surveyed_regolith uv=(%g, %g) must be >= 0", o->cone.z, o->cone.w);
            if (!simd_all((o->cone.zw + o->lamp.xw) <= 1))
                return bs_mat_fail(reason, cap, "surveyed_regolith uv rect exceeds [0, 1] (end=(%g, %g))",
                    o->cone.z + o->lamp.x, o->cone.w + o->lamp.w);
        }
    }
    if (kind == 4) {
        if (!bs_gt(o->x.x, 0))
            return bs_mat_fail(reason, cap, "star radius=%g must be > 0", o->x.x);
        if (!simd_all((o->cone >= 0) & (o->cone < INFINITY)))
            return bs_mat_fail(reason, cap, "star corona has negative or non-finite component (%g)", simd_reduce_min(o->cone));
    }
    if (kind == 5 && !(o->cone.x > o->cone.y && o->cone.y > 0 && o->cone.x <= 1))
        return bs_mat_fail(reason, cap,
            "spot cone cos(inner)=%g, cos(outer)=%g must satisfy 0 < cos(outer) < cos(inner) <= 1", o->cone.x, o->cone.y);
    if (kind == 8) {
        if (!bs_gt(o->cone.z, 0))
            return bs_mat_fail(reason, cap, "point_light softening2=%g must be > 0", o->cone.z);
        if (!bs_ge0(o->lamp.z))
            return bs_mat_fail(reason, cap, "point_light radius=%g must be >= 0", o->lamp.z);
        if (!bs_integer(o->cone.w, 0, 255))
            return bs_mat_fail(reason, cap, "point_light ignore=%g out of integer [0, 255]", o->cone.w);
        if (!isfinite(o->cone.y) || (o->cone.y >= 0 && !(o->cone.y < o->cone.x && o->cone.x <= 1)))
            return bs_mat_fail(reason, cap,
                "point_light cone inner_cos=%g, outer_cos=%g must satisfy outer_cos < inner_cos <= 1", o->cone.x, o->cone.y);
    }
    if ((kind == BS_DRAW_SOFTBOX || kind == BS_DRAW_STUDIO_LIGHT ||
         kind == BS_DRAW_DIFFUSER || kind == BS_DRAW_SILK) && !bs_integer(o->cone.w, 0, 255))
        return bs_mat_fail(reason, cap, "panel_light ignore=%g out of integer [0, 255]", o->cone.w);
    if (kind == 6 && !(o->cone.x > 0 && o->cone.x <= 1))
        return bs_mat_fail(reason, cap, "directional cos(radius)=%g out of (0, 1]", o->cone.x);
    if (!(fabsf(o->optic.x) <= 1))
        return bs_mat_fail(reason, cap, "anisotropy=%g out of [-1, 1]", o->optic.x);
    if (!(o->optic.y >= 0 && o->optic.y <= 1))
        return bs_mat_fail(reason, cap, "%s=%g out of [0, 1]", kind == -5 ? "plume shutter_s" : "coat_roughness", o->optic.y);
    if (!(o->optic.z >= 0 && o->optic.z <= 0.1f))
        return bs_mat_fail(reason, cap, "dispersion=%g out of [0, 0.1]", o->optic.z);
    if (!bs_ge0(o->optic.w))
        return bs_mat_fail(reason, cap, "%s=%g must be >= 0",
            kind == -5 ? "plume burst" : (kind == 4 ? "corona extinction" : "sigma_s"), o->optic.w);
    if (!(fabsf(o->detail.z) < 1))
        return bs_mat_fail(reason, cap, "phase_g=%g out of (-1, 1)", o->detail.z);
    if (!bs_in(o->base.w, 0, 1))
        return bs_mat_fail(reason, cap, "%s=%g out of [0, 1]",
            kind == -5 ? "plume turbulence" : (kind == -7 ? "burst_jet taper" : "roughness"), o->base.w);
    if (!bs_in(o->emit.w, 0, 1))
        return bs_mat_fail(reason, cap, "metallic=%g out of [0, 1]", o->emit.w);
    if (!bs_in(o->finish.x, 0, 1))
        return bs_mat_fail(reason, cap, "clearcoat=%g out of [0, 1]", o->finish.x);
    if (!simd_all((o->medium.xyz >= 0) & (o->medium.xyz < INFINITY)))
        return bs_mat_fail(reason, cap, "%s has negative or non-finite component (%g)",
            kind == -5 ? "plume trail" : "sigma_a", simd_reduce_min(o->medium.xyz));
    if (!simd_all((o->emit.xyz >= 0) & (o->emit.xyz < INFINITY)))
        return bs_mat_fail(reason, cap, "emission has negative or non-finite component (%g)", simd_reduce_min(o->emit.xyz));
    if (kind != BS_DRAW_PLUME && !simd_all((o->media >= 0) & (o->media < INFINITY))) {
        if (!bs_ge0(o->media.w))
            return bs_mat_fail(reason, cap, "thin_thickness=%g must be >= 0", o->media.w);
        return bs_mat_fail(reason, cap, "subsurface_radius has negative or non-finite component (%g)", simd_reduce_min(o->media.xyz));
    }
    if (!simd_all((o->scatter.xyz >= 0) & (o->scatter.xyz < INFINITY)))
        return bs_mat_fail(reason, cap, "sigma_s has negative or non-finite component (%g)", simd_reduce_min(o->scatter.xyz));
    if (!bs_ge0(o->lamp.x))
        return bs_mat_fail(reason, cap, "%s=%g must be >= 0",
            kind == 0 ? "print_mix" : (kind == -4 ? "pane residue optical_depth" : "scatter"), o->lamp.x);
    if (!(o->lamp.w >= 0) || !(o->lamp.w <= 1 || (kind == 5 && o->lamp.w == 2))) {
        if (kind == BS_DRAW_POINT_LIGHT || kind == BS_DRAW_SOFTBOX || kind == BS_DRAW_STUDIO_LIGHT ||
            kind == BS_DRAW_DIFFUSER || kind == BS_DRAW_SILK || kind == BS_DRAW_BOUNCE_CARD)
            return bs_mat_fail(reason, cap, "specular_scale=%g out of [0, 1]", o->lamp.w);
        return bs_mat_fail(reason, cap,
            kind == 5 ? "spot visibility mode=%g must be in [0, 1] or 2" : "transmission=%g out of [0, 1]", o->lamp.w);
    }
    if (o->lamp.z && kind != 5 && kind != BS_DRAW_DIRECTIONAL && kind != BS_DRAW_POINT_LIGHT) {
        if (kind != 0)
            return bs_mat_fail(reason, cap, "diffuse_transmission=%g requires ordinary instance (kind=%g)", o->lamp.z, kind);
        if (o->lamp.z < 0) {
            if (!sss || !bs_sss_random_walk_valid(o->lamp.z))
                return bs_mat_fail(reason, cap, "diffuse_transmission=%g out of [0, 1]", o->lamp.z);
        } else {
            if (!(o->lamp.z >= 0 && o->lamp.z <= 1))
                return bs_mat_fail(reason, cap, "diffuse_transmission=%g out of [0, 1]", o->lamp.z);
            if (!(o->medium.w <= 1))
                return bs_mat_fail(reason, cap, "diffuse_transmission=%g cannot combine with ior=%g > 1", o->lamp.z, o->medium.w);
        }
    }
    return true;
}

bool bs_material_valid(const BsObject *o) {
    return bs_material_validate(o, NULL, 0);
}

// Motion changes the pose but not the identity. Include mesh, mapped
// properties and the dielectric stack; never hash affine columns or padding.
uint32_t bs_material_id(const float *p) {
    uint32_t key=2166136261u;
    for (unsigned i=0;i<BsInstanceFloats;++i) {
        if (i<16 && i%4!=3) continue;
        if (i>=BsCloseOffset && i<BsCloseOffset+16) {
            // Y.w links the reflection set. Z.w is a nonzero scattering length on skin.
            if (i!=BsCloseOffset+7 && !(i==BsCloseOffset+11 && p[i]>0)) continue;
        }
        uint32_t bits;
        memcpy(&bits,p+i,sizeof(bits));
        key=(key^bits)*16777619u;
    }
    return key;
}

uint32_t bs_material_id_ext(const float *p, uint32_t extId, const BsMatExt *ext) {
    uint32_t key = bs_material_id(p);
    if (!extId || !ext) return key;
    key = (key ^ (0x9e3779b9u ^ extId)) * 16777619u;
    const uint32_t *words = (const uint32_t *)ext;
    for (unsigned i = 0; i < BS_MAT_EXT_WORDS; ++i)
        key = (key ^ words[i]) * 16777619u;
    return key;
}

void bs_trace_mat_ext_clear(BsTrace *frame) {
    if (!frame) return;
    frame->matExt.buf = nil;
    frame->matExt.extCount = 0;
    frame->matExt.drawCount = 0;
    frame->matExt.presentUnion = 0;
    frame->matExt.weatherUnion = 0;
    frame->matExt.maxMediumId = 0;
    frame->matExt.hasPriority = false;
    frame->matExt.woven = false;
    frame->matExt.hasSheer = false;
}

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

// Fold each draw's MatExt identity into its material fingerprint so
// SVGF, temporal merge and ReSTIR never bleed across differently masked instances.
static void apply_mat_ext_labels(BsTrace *frame, const uint32_t *extOfDraw,
                                 uint32_t drawCount, const BsMatExt *recs) {
    if (!frame->objects || frame->count == 0 || drawCount == 0) return;
    BsObject *objects = (BsObject *)frame->objects.contents;
    for (NSUInteger i = 0; i < frame->count; ++i) {
        BsObject *o = &objects[i];
        const uint32_t ord = o->label.x;
        if (ord < drawCount && extOfDraw[ord] > 0u) {
            const uint32_t extId = extOfDraw[ord];
            o->label.y = bs_material_id_ext((const float *)o, extId, &recs[extId - 1u]);
        }
    }
}

void bs_trace_side_tables_share(BsTrace *dst, const BsTrace *src) {
    dst->matExt = src->matExt;
    dst->mediums = src->mediums;
    if (src->mediums.active || src->matExt.hasPriority || src->matExt.hasSheer) dst->studioMIS = false;
    if (src->matExt.buf && src->matExt.extCount > 0u && src->matExt.drawCount > 0u) {
        const uint32_t *tbl = (const uint32_t *)src->matExt.buf.contents;
        const uint32_t *extOfDraw = tbl + BS_MAT_EXT_HEADER_WORDS;
        const BsMatExt *recs = (const BsMatExt *)(tbl + tbl[2]);
        apply_mat_ext_labels(dst, extOfDraw, src->matExt.drawCount, recs);
    }
}

bool bs_trace_mat_ext_parse(const uint32_t *exts, uint64_t nexts,
                            const uint32_t *extOfDraw, uint64_t ndraws,
                            BsTrace *frame, char *err, size_t cap) {
    bs_trace_mat_ext_clear(frame);
    if (!frame) return bs_trace_err(err, cap, "invalid Scene3D MatExt target");
    if ((nexts > 0 && !exts) || (ndraws > 0 && !extOfDraw))
        return bs_trace_err(err, cap, "invalid Scene3D MatExt slice");
    if (nexts == 0 && ndraws == 0) return true;
    if ((nexts % BS_MAT_EXT_WORDS) != 0)
        return bs_trace_err(err, cap, "invalid Scene3D MatExt record stride");
    const uint64_t extCount64 = nexts / BS_MAT_EXT_WORDS;
    if (extCount64 > BS_MAT_EXT_MAX_COUNT || ndraws > (uint64_t)UINT32_MAX - 16u)
        return bs_trace_err(err, cap, "oversized Scene3D MatExt side-table");
    const uint32_t extCount = (uint32_t)extCount64;
    const uint32_t drawCount = (uint32_t)ndraws;
    for (uint32_t d = 0; d < drawCount; ++d) {
        if (extOfDraw[d] > extCount)
            return bs_trace_err(err, cap, "Scene3D MatExt draw index out of range");
    }
    if (extCount == 0) return true;

    const BsMatExt *recs = (const BsMatExt *)exts;
    uint32_t presentUnion = 0, weatherUnion = 0, maxMediumId = 0;
    bool hasPriority = false, woven = false, hasSheer = false;
    for (uint32_t i = 0; i < extCount; ++i) {
        const BsMatExt *e = &recs[i];
        if ((e->present_bits & ~(uint32_t)BS_MAT_EXT_PRESENT_MASK) != 0u)
            return bs_trace_err(err, cap, "Scene3D MatExt reserved present_bits set");
        if (e->medium_id > BS_MEDIUM_MAX_COUNT)
            return bs_trace_err(err, cap, "Scene3D MatExt medium_id out of range");
        if (e->matte_group > BS_MATTE_GROUP_MAX)
            return bs_trace_err(err, cap, "Scene3D MatExt matte_group out of range (expected 0..3)");
        if (e->dielectric_priority > BS_DIELECTRIC_PRIORITY_MAX)
            return bs_trace_err(err, cap, "Scene3D MatExt dielectric_priority out of range (expected 0..255)");
        if (e->dielectric_priority > 0u) hasPriority = true;
        if ((e->weather_flags & ~(uint32_t)BS_WEATHER_VALID_MASK) != 0u)
            return bs_trace_err(err, cap, "Scene3D MatExt reserved weather_flags set");
        if (!bs_ge0(e->triplanar_scale))
            return bs_trace_err(err, cap, "Scene3D MatExt triplanar_scale must be finite and >= 0");
        if (!bs_in(e->ao[0], 0, 1) || !bs_in(e->ao[1], 0, 1) || !bs_in(e->ao[2], 0, 1) || !bs_in(e->ao[3], 0, 1) ||
            !bs_in(e->mottle[0], 0, 1) || !bs_in(e->mottle[1], 0, 1) || !bs_ge0(e->mottle[2]) || !bs_ge0(e->mottle[3]) ||
            !bs_in(e->top[0], 0, 1) || !bs_in(e->top[1], 0, 1) || !bs_in(e->top[2], 0, 1) || !bs_in(e->top[3], 0, 1) ||
            !bs_in(e->grime[0], 0, 1) || !bs_in(e->grime[1], 0, 1) || !bs_in(e->grime[2], 0, 1) || !bs_in(e->grime[3], 0, 1) ||
            !bs_ge0(e->weather_params[0]) || !bs_in(e->weather_params[1], 0, 1) ||
            !bs_ge0(e->weather_params[2]) || !bs_in(e->weather_params[3], 0, 1) ||
            !isfinite(e->grime_base_y) || !bs_in(e->top_threshold, -1, 1) || !bs_ge0(e->streak_scale))
            return bs_trace_err(err, cap, "Scene3D MatExt weathering parameter out of range");
        const uint32_t wantWeather =
            ((e->ao[3] > 0.f && e->weather_params[0] > 0.f) ? BS_WEATHER_AO : 0u) |
            ((e->mottle[0] > 0.f || e->mottle[1] > 0.f || e->mottle[2] > 0.f) ? BS_WEATHER_MOTTLE : 0u) |
            ((e->top[3] > 0.f) ? BS_WEATHER_TOP : 0u) |
            (((e->grime[3] > 0.f && e->weather_params[2] > 0.f) || e->weather_params[3] > 0.f) ? BS_WEATHER_GRIME : 0u) |
            ((e->triplanar_scale > 0.f) ? BS_WEATHER_TRIPLANAR : 0u) |
            (e->weather_flags & BS_WEATHER_WETNESS_MESH_UV);
        if (e->weather_flags != wantWeather)
            return bs_trace_err(err, cap, "Scene3D MatExt weather_flags mismatch");
        if ((wantWeather & (BS_WEATHER_MOTTLE | BS_WEATHER_TOP | BS_WEATHER_GRIME)) && !(e->mottle[3] > 0.f))
            return bs_trace_err(err, cap, "Scene3D MatExt weathering scale must be > 0");
        if (e->weather_params[3] > 0.f && !(e->streak_scale > 0.f))
            return bs_trace_err(err, cap, "Scene3D MatExt weathering streak_scale must be > 0");
        if (!bs_mask_ref_valid(e->weave_warp))
            return bs_trace_err(err, cap, "invalid Scene3D Weave warp mask");
        if (!bs_in(e->weft_anisotropy, 0, 1) || !bs_in(e->specular_aa, 0, 1))
            return bs_trace_err(err, cap, "Scene3D MatExt weft_anisotropy or specular_aa out of [0, 1]");
        if (!bs_mat_ext_cloth_valid(e))
            return bs_trace_err(err, cap, "Scene3D MatExt reserved cloth bits set");
        woven |= e->weave_warp != 0u;
        hasSheer |= (e->sheer & BS_MAT_EXT_SHEER_COVER_MASK) != 0u;
        weatherUnion |= wantWeather;
        if (e->medium_id > maxMediumId) maxMediumId = e->medium_id;
        uint32_t actual = 0;
        for (unsigned k = 0; k < BS_MAT_EXT_SLOTS; ++k) {
            const uint32_t ref = e->slots[k];
            if (!bs_mask_ref_valid(ref))
                return bs_trace_err(err, cap, "invalid Scene3D Mask3D reference");
            if (ref) actual |= (1u << k);
        }
        if (actual != e->present_bits)
            return bs_trace_err(err, cap, "Scene3D MatExt present_bits mismatch");
        presentUnion |= actual;
    }

    for (uint32_t i = 0; i < extCount; ++i) {
        if (!bs_maps_mat_ext(&recs[i], err, cap)) {
            bs_maps_discard();
            return false;
        }
    }
    if (!bs_maps_flush(err, cap)) return false;

    const uint64_t paddedDraws = ((uint64_t)drawCount + 3u) & ~UINT64_C(3);
    const uint64_t extOffWords = BS_MAT_EXT_HEADER_WORDS + paddedDraws;
    const uint64_t totalWords = extOffWords + (uint64_t)extCount * BS_MAT_EXT_WORDS;
    if (totalWords > (UINT32_MAX / sizeof(uint32_t)))
        return bs_trace_err(err, cap, "oversized Scene3D MatExt GPU buffer");
    const NSUInteger totalBytes = (NSUInteger)(totalWords * sizeof(uint32_t));
    id<MTLBuffer> buf = bs_trace_shared(NULL, totalBytes);
    if (!buf) return bs_trace_err(err, cap, "Scene3D MatExt buffer allocation failed");
    uint32_t *dst = (uint32_t *)buf.contents;
    memset(dst, 0, totalBytes);
    dst[0] = drawCount;
    dst[1] = extCount;
    dst[2] = (uint32_t)extOffWords;
    dst[3] = 0u;
    if (drawCount > 0) memcpy(dst + BS_MAT_EXT_HEADER_WORDS, extOfDraw, (size_t)drawCount * sizeof(uint32_t));
    memcpy(dst + extOffWords, exts, (size_t)nexts * sizeof(uint32_t));

    apply_mat_ext_labels(frame, extOfDraw, drawCount, recs);

    frame->matExt.buf = buf;
    frame->matExt.extCount = extCount;
    frame->matExt.drawCount = drawCount;
    frame->matExt.presentUnion = presentUnion;
    frame->matExt.weatherUnion = weatherUnion;
    frame->matExt.maxMediumId = maxMediumId;
    frame->matExt.hasPriority = hasPriority;
    frame->matExt.woven = woven;
    frame->matExt.hasSheer = hasSheer;
    if (hasPriority || hasSheer) frame->studioMIS = false;
    return true;
}

#pragma GCC visibility pop
