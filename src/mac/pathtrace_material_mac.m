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

static inline float bs_nz(float x) { return x == 0.0f ? 0.0f : x; }
static inline simd_float4 bs_nz4(simd_float4 v) {
    return simd_make_float4(bs_nz(v.x), bs_nz(v.y), bs_nz(v.z), bs_nz(v.w));
}

BsPlumeExt bs_plume_ext_default(void) {
    return (BsPlumeExt){
        .meta   = simd_make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        .shape0 = simd_make_float4(0.0f, 0.0f, 0.0f, 1.0f),
        .shape1 = simd_make_float4(0.0f, 0.044f, 0.0f, 0.0f),
        .shape2 = simd_make_float4(0.0f, 1.0f, 0.0f, 0.0f),
        .shape3 = simd_make_float4(1.0f, 0.0f, 1.0f, 1.0f),
        .shape4 = simd_make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        .look0  = simd_make_float4(0.0f, 0.5f, 1.0f, 0.0f),
        .look1  = simd_make_float4(0.0f, 1.0f, 1.0f, 1.0f),
        .look2  = simd_make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        .look3  = simd_make_float4(1.0f, 1.0f, 0.0f, 1.0f),
        .look4  = simd_make_float4(1.0f, 1.0f, 1.0f, 0.0f),
    };
}

bool bs_plume_ext_validate(const BsObject *o, BsPlumeExt *out, char *reason, size_t cap) {
    const float *raw = (const float *)o;
    for (int j = 0; j < BS_DRAW_WORDS; ++j) {
        if (!isfinite(raw[j]))
            return bs_mat_fail(reason, cap, "non-finite plume extension slot %d", j);
    }
    if (raw[BS_PEXT_VERSION] != (float)BS_PLUME_EXT_VERSION)
        return bs_mat_fail(reason, cap, "unsupported plume extension version=%g", raw[BS_PEXT_VERSION]);
    if (raw[BS_PEXT_RESERVED_46] != 0.0f)
        return bs_mat_fail(reason, cap, "plume extension reserved slot 46 must be 0");
    static const struct { uint8_t slot; float lo, hi; const char *name; } ranges[] = {
        { BS_PEXT_SOURCE_NOISE,           0.0f,   1.0f,  "shape.source_noise" },
        { BS_PEXT_PUFF_FREQ_HZ,          -1.0f,  20.0f,  "shape.puff_freq_hz" },
        { BS_PEXT_PREMIX,                 0.0f,   1.0f,  "shape.premix" },
        { BS_PEXT_BUOYANCY,              -2.0f,  10.0f,  "shape.buoyancy" },
        { BS_PEXT_SMOKE_WEIGHT,           0.0f,   5.0f,  "shape.smoke_weight" },
        { BS_PEXT_DISSIPATION,            0.0f,  10.0f,  "shape.dissipation" },
        { BS_PEXT_EVAPORATION,            0.0f,   5.0f,  "shape.evaporation" },
        { BS_PEXT_DISTURBANCE,            0.0f,   2.0f,  "shape.disturbance" },
        { BS_PEXT_SHREDDING,              0.0f,   2.0f,  "shape.shredding" },
        { BS_PEXT_VORTICITY,              0.0f,   3.0f,  "shape.vorticity" },
        { BS_PEXT_BAROCLINIC,             0.0f,   2.0f,  "shape.baroclinic" },
        { BS_PEXT_FLAME_LIFESPAN_S,       0.0f,  10.0f,  "shape.flame_lifespan_s" },
        { BS_PEXT_COOLING_RATE,           0.0f,  10.0f,  "shape.cooling_rate" },
        { BS_PEXT_RAD_COOLING,            0.0f,   5.0f,  "shape.rad_cooling" },
        { BS_PEXT_SOOT_YIELD,             0.0f,   5.0f,  "shape.soot_yield" },
        { BS_PEXT_CURL_SCALE,             0.0f,   2.0f,  "shape.curl_scale" },
        { BS_PEXT_REST_PERIOD_S,          0.0f,   4.0f,  "shape.rest_period_s" },
        { BS_PEXT_COLD_BUOYANCY,         -2.0f,   5.0f,  "shape.cold_buoyancy" },
        { BS_PEXT_DETAIL_AMP,             0.0f,   2.0f,  "look.detail_amp" },
        { BS_PEXT_DETAIL_SCALE,           0.1f,   8.0f,  "look.detail_scale" },
        { BS_PEXT_STRAIN_MAX,             0.0f,  12.0f,  "look.strain_max" },
        { BS_PEXT_DENSITY_TOE,            0.0f,   0.95f, "look.density_toe" },
        { BS_PEXT_DENSITY_GAMMA,          0.2f,   4.0f,  "look.density_gamma" },
        { BS_PEXT_SHADOW_DENSITY,         0.05f,  8.0f,  "look.shadow_density" },
        { BS_PEXT_ANISOTROPY_BACK,       -0.95f,  0.0f,  "look.anisotropy_back" },
        { BS_PEXT_BACK_WEIGHT,            0.0f,   1.0f,  "look.back_weight" },
        { BS_PEXT_MULTI_SCATTER,          0.0f,   2.0f,  "look.multi_scatter" },
        { BS_PEXT_EMIT_TOE,               0.0f,   0.95f, "look.emit_toe" },
        { BS_PEXT_EMIT_GAMMA,             0.2f,   4.0f,  "look.emit_gamma" },
        { BS_PEXT_SOOT_MASK_FIRE,         0.0f,   1.0f,  "look.soot_mask_fire" },
        { BS_PEXT_FIRE_SCATTER_SCALE,     0.0f,   4.0f,  "look.fire_scatter_scale" },
        { BS_PEXT_FIRE_SCATTER_TIGHTNESS, 0.2f,   8.0f,  "look.fire_scatter_tightness" },
        { BS_PEXT_LIGHT_SCALE,            0.0f,  16.0f,  "look.light_scale" },
        { BS_PEXT_CORE_WEIGHT,            0.0f,   2.0f,  "look.core_weight" },
        { BS_PEXT_SOOT_ALPHA,             0.0f,   3.0f,  "look.soot_alpha" },
    };
    for (size_t i = 0; i < sizeof(ranges) / sizeof(ranges[0]); ++i) {
        float v = raw[ranges[i].slot];
        if (!bs_in(v, ranges[i].lo, ranges[i].hi))
            return bs_mat_fail(reason, cap, "plume %s=%g out of [%g, %g]",
                               ranges[i].name, v, ranges[i].lo, ranges[i].hi);
    }
    if (!bs_integer(raw[BS_PEXT_DETAIL], 0.0f, (float)BS_PLUME_DETAIL_MAX))
        return bs_mat_fail(reason, cap, "plume look.detail=%g out of integer [0, %d]",
                           raw[BS_PEXT_DETAIL], BS_PLUME_DETAIL_MAX);
    float dToe = raw[BS_PEXT_DENSITY_TOE], dCeil = raw[BS_PEXT_DENSITY_CEIL];
    if (!(dCeil > 0.0f && dCeil <= 4.0f && dCeil > dToe))
        return bs_mat_fail(reason, cap, "plume look.density_ceil=%g must be in (0, 4] and > density_toe=%g",
                           dCeil, dToe);
    float eToe = raw[BS_PEXT_EMIT_TOE], eCeil = raw[BS_PEXT_EMIT_CEIL];
    if (!(eCeil > 0.0f && eCeil <= 2.0f && eCeil > eToe))
        return bs_mat_fail(reason, cap, "plume look.emit_ceil=%g must be in (0, 2] and > emit_toe=%g",
                           eCeil, eToe);
    if (out) {
        *out = (BsPlumeExt){
            .meta   = simd_make_float4(1.0f, (float)BS_PLUME_EXT_VERSION, 0.0f, 0.0f),
            .shape0 = bs_nz4(o->maps),
            .shape1 = bs_nz4(o->cone),
            .shape2 = bs_nz4(o->lamp),
            .shape3 = bs_nz4(o->media),
            .shape4 = simd_make_float4(bs_nz(o->pbr.x), bs_nz(o->pbr.y), 0.0f, 0.0f),
            .look0  = bs_nz4(o->scatter),
            .look1  = bs_nz4(o->fuzz),
            .look2  = bs_nz4(o->surface),
            .look3  = bs_nz4(o->aux_maps),
            .look4  = bs_nz4(o->spec_tint),
        };
    }
    return true;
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
    if (kind == BS_DRAW_PLUME && o->detail.x == BS_PLUME_EXT)
        return bs_plume_ext_validate(o, NULL, reason, cap);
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
        if (o->lamp.z == BS_SSS_RW_DT_CONFLICT)
            return bs_mat_fail(reason, cap, "subsurface_random_walk cannot combine with diffuse_transmission");
        if (o->emit.w >= 1.0f && !(o->pbr.x > 0) && !(o->pbr.z > 0))
            return bs_mat_fail(reason, cap, "subsurface cannot combine with metallic=%g", o->emit.w);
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
        float baseTag = o->origin.w >= (float)BS_DRAW_CAMERA_ONLY_BIT ? o->origin.w - (float)BS_DRAW_CAMERA_ONLY_BIT : o->origin.w;
        if (!bs_integer(baseTag, 0, BS_DRAW_ORIGIN_TAG_MAX))
            return bs_mat_fail(reason, cap, "shadow_group/camera_visible/transparent_shadows/light_group/camera_only tag=%g out of integer [0, 8191] (plus optional camera_only bit 262144; light_group must be 0..7)", o->origin.w);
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
    if (bs_draw_supports_ignore(kind) && (!bs_integer(o->fuzz.x, 0, 65535) || !bs_integer(o->fuzz.y, 0, 65535)))
        return bs_mat_fail(reason, cap, "light ignore_mask=(%g, %g) out of integer [0, 65535]", o->fuzz.x, o->fuzz.y);
    if ((kind > 0 || kind == BS_DRAW_BOUNCE_CARD) && !bs_integer(o->origin.w, 0, BS_DRAW_ORIGIN_TAG_MAX))
        return bs_mat_fail(reason, cap, "light_group tag=%g out of integer [0, 8191] (light_group must be 0..7)", o->origin.w);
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
        if (!bs_mat_ext_dt_color_valid(e))
            return bs_trace_err(err, cap, "Scene3D MatExt diffuse_transmission_color out of [0, 1]");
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
