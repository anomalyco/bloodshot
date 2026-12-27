// Spatial reconstruction of two lighting lobes, depth-aware air and optional OIDN.
#import "pathtrace_internal.h"
#import "pathtrace_oidn.h"
#include <dirent.h>
#include <dlfcn.h>
#include <limits.h>
#include <mach/mach_time.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma GCC visibility push(hidden)

NSString *bs_trace_resolve(void) {
    static const char k_msl[] = {
#embed "shaders/pathtrace_resolve.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

// --- Opt-in GPU OpenImageDenoise (OIDN 2.x) Metal backend (BLOODSHOT_DENOISE=oidn) ---
// Dynamic dlopen avoids vendoring or link-time dependencies. Enum values match
// upstream RenderKit/oidn include/OpenImageDenoise/oidn.h (OIDN 2.x).

typedef struct OIDNDeviceImpl *OidnDevice;
typedef struct OIDNBufferImpl *OidnBuffer;
typedef struct OIDNFilterImpl *OidnFilter;

enum {
    BS_OIDN_DEVICE_METAL = 5,
    BS_OIDN_ERROR_NONE = 0,
    BS_OIDN_ERROR_INVALID_ARGUMENT = 2,
    BS_OIDN_FORMAT_FLOAT3 = 3,
    BS_OIDN_FORMAT_HALF3 = 259,
    BS_OIDN_QUALITY_DEFAULT = 0,
    BS_OIDN_QUALITY_FAST = 4,
    BS_OIDN_QUALITY_BALANCED = 5,
    BS_OIDN_QUALITY_HIGH = 6,
    BS_OIDN_HALF_PIXEL_BYTES = 8,
    BS_OIDN_FLOAT_PIXEL_BYTES = 16,
};

typedef enum {
    BS_OIDN_AUX_PREFILTER = 0,
    BS_OIDN_AUX_CLEAN = 1,
    BS_OIDN_AUX_NOISY = 2,
} BsOidnAuxMode;

typedef struct { uint32_t w, h, flags, ox, oy; } BsOidnParams;

typedef bool (*FnOidnIsMetalSupported)(void *);
typedef OidnDevice (*FnOidnNewMetalDevice)(void *const *, int);
typedef OidnDevice (*FnOidnNewDevice)(int);
typedef void (*FnOidnReleaseDevice)(OidnDevice);
typedef void (*FnOidnCommitDevice)(OidnDevice);
typedef int (*FnOidnGetDeviceError)(OidnDevice, const char **);
typedef int (*FnOidnGetDeviceInt)(OidnDevice, const char *);
typedef OidnBuffer (*FnOidnNewSharedBufMetal)(OidnDevice, void *);
typedef OidnBuffer (*FnOidnNewBuffer)(OidnDevice, size_t);
typedef void (*FnOidnReleaseBuffer)(OidnBuffer);
typedef void (*FnOidnWriteBuffer)(OidnBuffer, size_t, size_t, const void *);
typedef void (*FnOidnReadBuffer)(OidnBuffer, size_t, size_t, void *);
typedef OidnFilter (*FnOidnNewFilter)(OidnDevice, const char *);
typedef void (*FnOidnReleaseFilter)(OidnFilter);
typedef void (*FnOidnSetFilterImage)(OidnFilter, const char *, OidnBuffer, int, size_t, size_t, size_t, size_t, size_t);
typedef void (*FnOidnSetFilterBool)(OidnFilter, const char *, bool);
typedef void (*FnOidnSetFilterInt)(OidnFilter, const char *, int);
typedef void (*FnOidnCommitFilter)(OidnFilter);
typedef void (*FnOidnExecuteFilter)(OidnFilter);
typedef void (*FnOidnSyncDevice)(OidnDevice);

typedef struct {
    bool ready, useShared, sharedQueue, bufF32, bound, pendingAsync;
    BsOidnAuxMode auxMode;
    int version, quality;
    double pendingInitMs;
    void *lib;
    OidnDevice dev;
    OidnFilter filter, albedoFilter, normalFilter;
    OidnBuffer oidnColor, oidnAlbedo, oidnNormal;
    uint64_t bufBytes, alphaBytes;
    uint32_t w, h;
    FnOidnIsMetalSupported isMetalSupported;
    FnOidnNewMetalDevice newMetalDevice;
    FnOidnNewDevice newDevice;
    FnOidnReleaseDevice releaseDevice;
    FnOidnCommitDevice commitDevice;
    FnOidnGetDeviceError getDeviceError;
    FnOidnGetDeviceInt getDeviceInt;
    FnOidnNewSharedBufMetal newSharedBufMetal;
    FnOidnNewBuffer newBuffer;
    FnOidnReleaseBuffer releaseBuffer;
    FnOidnWriteBuffer writeBuffer;
    FnOidnReadBuffer readBuffer;
    FnOidnNewFilter newFilter;
    FnOidnReleaseFilter releaseFilter;
    FnOidnSetFilterImage setFilterImage;
    FnOidnSetFilterBool setFilterBool;
    FnOidnSetFilterInt setFilterInt;
    FnOidnCommitFilter commitFilter;
    FnOidnExecuteFilter executeFilter;
    FnOidnExecuteFilter executeFilterAsync;
    FnOidnSyncDevice syncDevice;
    id<MTLBuffer> mtlColor, mtlAlbedo, mtlNormal, mtlAlpha;
    id<MTLComputePipelineState> packPSO[2], unpackPSO[2];
    id<MTLCommandBuffer> pendingPackCb;
} BsOidnState;
static BsOidnState g_oidn;

// Alpha is stored in a dedicated float buffer so in-place OIDN albedo/normal prefiltering
// cannot clobber the fourth padding lane of a HALF3/FLOAT3 strided pixel.
static const char k_oidn_msl[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct OidnParams { uint w, h, flags, ox, oy; };\n"
    "static inline float3 fin3(float3 v) { return select(float3(0.0f), v, isfinite(v)); }\n"
    "kernel void oidn_pack(texture2d<half, access::read> diff [[texture(0)]],\n"
    "                      texture2d<half, access::read> spec [[texture(1)]],\n"
    "                      texture2d<half, access::read> front [[texture(2)]],\n"
    "                      texture2d<half, access::read> albedo [[texture(3)]],\n"
    "                      texture2d<half, access::read> guide [[texture(4)]],\n"
    "                      device BS_T4 *outColor [[buffer(0)]],\n"
    "                      device BS_T4 *outAlbedo [[buffer(1)]],\n"
    "                      device BS_T4 *outNormal [[buffer(2)]],\n"
    "                      device float *outAlpha [[buffer(4)]],\n"
    "                      constant OidnParams &u [[buffer(3)]],\n"
    "                      uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x >= u.w || p.y >= u.h) return;\n"
    "    uint2 sp = p + uint2(u.ox, u.oy);\n"
    "    float4 d = float4(diff.read(sp));\n"
    "    float4 a = float4(albedo.read(sp));\n"
    "    float4 g = float4(guide.read(sp));\n"
    "    float3 alb = clamp(fin3(a.rgb), 0.0f, 1.0f);\n"
    "    float3 col;\n"
    "    float alpha;\n"
    "    if ((u.flags & 1u) != 0u) {\n"
    "        float4 s = is_null_texture(spec) ? float4(0.0f) : float4(spec.read(sp));\n"
    "        float3 f = ((u.flags & 2u) != 0u && !is_null_texture(front)) ? fin3(float3(front.read(sp).rgb)) : float3(0.0f);\n"
    "        col = fin3(a.rgb) * fin3(d.rgb) + fin3(s.rgb) + f;\n"
    "        alpha = (isfinite(d.w) ? d.w : 0.0f) + (isfinite(s.w) ? s.w : 0.0f);\n"
    "    } else {\n"
    "        col = fin3(d.rgb);\n"
    "        alpha = isfinite(d.w) ? d.w : 1.0f;\n"
    "    }\n"
    "    col = clamp(fin3(col), 0.0f, 65000.0f);\n"
    "    alpha = clamp(isfinite(alpha) ? alpha : 1.0f, 0.0f, 65000.0f);\n"
    "    float3 n = g.xyz;\n"
    "    if (!all(isfinite(n)) || n.z < -1.25f) {\n"
    "        n = float3(0.0f);\n"
    "    } else {\n"
    "        float len = length(n);\n"
    "        if (len > 1.0f) n /= len;\n"
    "        n = clamp(n, -1.0f, 1.0f);\n"
    "    }\n"
    "    uint idx = p.y * u.w + p.x;\n"
    "    outColor[idx] = BS_T4(BS_T3(col), BS_T1(1.0f));\n"
    "    outAlbedo[idx] = BS_T4(BS_T3(alb), BS_T1(0.0f));\n"
    "    outNormal[idx] = BS_T4(BS_T3(n), BS_T1(0.0f));\n"
    "    outAlpha[idx] = alpha;\n"
    "}\n"
    "kernel void oidn_unpack(device const BS_T4 *inColor [[buffer(0)]],\n"
    "                        device const float *inAlpha [[buffer(1)]],\n"
    "                        texture2d<half, access::write> dst [[texture(0)]],\n"
    "                        constant OidnParams &u [[buffer(2)]],\n"
    "                        uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x >= u.w || p.y >= u.h) return;\n"
    "    uint idx = p.y * u.w + p.x;\n"
    "    float3 c = clamp(fin3(float3(inColor[idx].rgb)), 0.0f, 65000.0f);\n"
    "    dst.write(half4(half3(c), half(inAlpha[idx])), p + uint2(u.ox, u.oy));\n"
    "}\n";

static double oidn_ms_since(uint64_t t0) {
    static mach_timebase_info_data_t tb;
    if (!tb.denom) mach_timebase_info(&tb);
    return (double)(mach_absolute_time() - t0) * (double)tb.numer / ((double)tb.denom * 1e6);
}

// A path that scatters in a lit medium leaves no guide, so guides seen through one are noisy.
static BsOidnAuxMode oidn_aux_mode_env(bool mist) {
    const char *v = getenv("BLOODSHOT_DENOISE_AUX");
    if (!v || !v[0] || strcmp(v, "auto") == 0) return mist ? BS_OIDN_AUX_PREFILTER : BS_OIDN_AUX_CLEAN;
    if (strcmp(v, "prefilter") == 0) return BS_OIDN_AUX_PREFILTER;
    if (strcmp(v, "noisy") == 0) return BS_OIDN_AUX_NOISY;
    return BS_OIDN_AUX_CLEAN;
}

static const char *oidn_aux_mode_name(BsOidnAuxMode m) {
    switch (m) {
        case BS_OIDN_AUX_CLEAN: return "clean";
        case BS_OIDN_AUX_NOISY: return "noisy";
        default: return "prefilter";
    }
}

static bool oidn_use_f32_env(void) {
    const char *v = getenv("BLOODSHOT_DENOISE_F32");
    return v && strcmp(v, "1") == 0;
}

static bool oidn_check_err(const char *what, char *err, size_t cap) {
    const char *msg = NULL;
    int code = g_oidn.getDeviceError(g_oidn.dev, &msg);
    if (code == BS_OIDN_ERROR_NONE) return true;
    if (err && cap > 0u)
        snprintf(err, cap, "BLOODSHOT_DENOISE=oidn %s failed (code %d): %s",
                 what, code, msg ? msg : "unknown error");
    return false;
}

static int oidn_quality_env(void) {
    const char *v = getenv("BLOODSHOT_DENOISE_QUALITY");
    if (!v || !v[0] || strcmp(v, "high") == 0) return BS_OIDN_QUALITY_HIGH;
    if (strcmp(v, "balanced") == 0) return BS_OIDN_QUALITY_BALANCED;
    if (strcmp(v, "fast") == 0) return BS_OIDN_QUALITY_FAST;
    return BS_OIDN_QUALITY_HIGH;
}

static int oidn_aux_quality(int beautyQuality) {
    // Aux prefilters only smooth albedo/normal guides; step down one tier from beauty.
    return beautyQuality > BS_OIDN_QUALITY_FAST ? beautyQuality - 1 : BS_OIDN_QUALITY_FAST;
}

static const char *oidn_quality_name(int q) {
    switch (q) {
        case BS_OIDN_QUALITY_FAST: return "fast";
        case BS_OIDN_QUALITY_BALANCED: return "balanced";
        case BS_OIDN_QUALITY_HIGH: return "high";
        default: return "default";
    }
}

static bool oidn_set_quality(OidnFilter f, int quality, char *err, size_t cap) {
    if (!g_oidn.setFilterInt || !f) return true;
    if (g_oidn.version > 0 && g_oidn.version < 20100) return true;
    g_oidn.setFilterInt(f, "quality", quality);
    const char *msg = NULL;
    int code = g_oidn.getDeviceError(g_oidn.dev, &msg);
    if (code == BS_OIDN_ERROR_NONE || code == BS_OIDN_ERROR_INVALID_ARGUMENT) return true;
    snprintf(err, cap, "BLOODSHOT_DENOISE=oidn oidnSetFilterInt(quality) failed (code %d): %s",
             code, msg ? msg : "unknown error");
    return false;
}

static bool oidn_ensure_pipelines(bool f32, char *err, size_t cap) {
    const int slot = f32 ? 1 : 0;
    if (g_oidn.packPSO[slot] && g_oidn.unpackPSO[slot]) return true;
    NSString *body = bs_embed_msl(k_oidn_msl, sizeof(k_oidn_msl) - 1u);
    NSString *defs = f32
        ? @"#define BS_T4 float4\n#define BS_T3 float3\n#define BS_T1 float\n"
        : @"#define BS_T4 half4\n#define BS_T3 half3\n#define BS_T1 half\n";
    NSString *src = [defs stringByAppendingString:body];
    if (!g_oidn.packPSO[slot]) g_oidn.packPSO[slot] = bs_metal_compile_pipeline(src, @"oidn_pack", err, cap);
    if (!g_oidn.unpackPSO[slot]) g_oidn.unpackPSO[slot] = bs_metal_compile_pipeline(src, @"oidn_unpack", err, cap);
    return g_oidn.packPSO[slot] && g_oidn.unpackPSO[slot];
}

static void oidn_release_bufs(void) {
    if (g_oidn.releaseBuffer) {
        if (g_oidn.oidnColor) g_oidn.releaseBuffer(g_oidn.oidnColor);
        if (g_oidn.oidnAlbedo) g_oidn.releaseBuffer(g_oidn.oidnAlbedo);
        if (g_oidn.oidnNormal) g_oidn.releaseBuffer(g_oidn.oidnNormal);
    }
    g_oidn.oidnColor = g_oidn.oidnAlbedo = g_oidn.oidnNormal = NULL;
    g_oidn.mtlColor = g_oidn.mtlAlbedo = g_oidn.mtlNormal = g_oidn.mtlAlpha = nil;
    g_oidn.bufBytes = g_oidn.alphaBytes = 0u;
    g_oidn.w = g_oidn.h = 0u;
    g_oidn.bound = false;
}

static bool oidn_ensure_prefilters(int auxQuality, char *err, size_t cap) {
    if (g_oidn.albedoFilter && g_oidn.normalFilter) return true;
    if (!g_oidn.albedoFilter) {
        g_oidn.albedoFilter = g_oidn.newFilter(g_oidn.dev, "RT");
        if (!oidn_check_err("oidnNewFilter(RT/albedo)", err, cap) || !g_oidn.albedoFilter) {
            if (!err || !err[0]) bs_err_set(err, cap, "BLOODSHOT_DENOISE=oidn: albedo prefilter returned NULL");
            return false;
        }
        g_oidn.setFilterBool(g_oidn.albedoFilter, "hdr", false);
        if (!oidn_check_err("oidnSetFilterBool(albedo)", err, cap)) return false;
        if (!oidn_set_quality(g_oidn.albedoFilter, auxQuality, err, cap)) return false;
    }
    if (!g_oidn.normalFilter) {
        g_oidn.normalFilter = g_oidn.newFilter(g_oidn.dev, "RT");
        if (!oidn_check_err("oidnNewFilter(RT/normal)", err, cap) || !g_oidn.normalFilter) {
            if (!err || !err[0]) bs_err_set(err, cap, "BLOODSHOT_DENOISE=oidn: normal prefilter returned NULL");
            return false;
        }
        g_oidn.setFilterBool(g_oidn.normalFilter, "hdr", false);
        if (!oidn_check_err("oidnSetFilterBool(normal)", err, cap)) return false;
        if (!oidn_set_quality(g_oidn.normalFilter, auxQuality, err, cap)) return false;
    }
    return true;
}

// Checks whether the directory holding a loaded OIDN dylib also ships the Metal device plugin.
static bool oidn_has_metal_plugin(void *lib) {
    void *sym = lib ? dlsym(lib, "oidnNewDevice") : NULL;
    Dl_info info;
    if (!sym || !dladdr(sym, &info) || !info.dli_fname) return false;
    const char *slash = strrchr(info.dli_fname, '/');
    if (!slash) return false;
    const size_t dir_len = (size_t)(slash - info.dli_fname);
    if (dir_len == 0 || dir_len >= PATH_MAX) return false;
    char dir[PATH_MAX];
    memcpy(dir, info.dli_fname, dir_len);
    dir[dir_len] = '\0';
    DIR *d = opendir(dir);
    if (!d) return false;
    bool found = false;
    struct dirent *ent = NULL;
    while ((ent = readdir(d)) != NULL) {
        if (strncmp(ent->d_name, "libOpenImageDenoise_device_metal", 32) == 0 &&
            strstr(ent->d_name, ".dylib") != NULL) {
            found = true;
            break;
        }
    }
    closedir(d);
    return found;
}

static bool oidn_load_lib(char *err, size_t cap) {
    const char *env = getenv("BLOODSHOT_OIDN_LIB");
    void *lib = NULL;
    if (env && env[0] != '\0') {
        lib = dlopen(env, RTLD_NOW | RTLD_LOCAL);
        if (!lib) {
            const char *dl = dlerror();
            snprintf(err, cap, "BLOODSHOT_DENOISE=oidn failed to load BLOODSHOT_OIDN_LIB='%s': %s",
                     env, dl ? dl : "dlopen failed");
            return false;
        }
    } else {
        char home_link[PATH_MAX], home_ver[PATH_MAX];
        const char *paths[5];
        size_t n_paths = 0;
        const char *home = getenv("HOME");
        if (home && home[0] != '\0') {
            int n1 = snprintf(home_link, sizeof(home_link), "%s/.local/opt/oidn/lib/libOpenImageDenoise.dylib", home);
            if (n1 > 0 && (size_t)n1 < sizeof(home_link)) paths[n_paths++] = home_link;
            int n2 = snprintf(home_ver, sizeof(home_ver), "%s/.local/opt/oidn-2.5.1/lib/libOpenImageDenoise.dylib", home);
            if (n2 > 0 && (size_t)n2 < sizeof(home_ver)) paths[n_paths++] = home_ver;
        }
        paths[n_paths++] = "/opt/homebrew/opt/open-image-denoise/lib/libOpenImageDenoise.dylib";
        paths[n_paths++] = "/Applications/Blender.app/Contents/Resources/lib/libOpenImageDenoise.dylib";
        paths[n_paths++] = "libOpenImageDenoise.dylib";
        const char *cpu_only = NULL;
        for (size_t i = 0; i < n_paths; ++i) {
            void *cand = dlopen(paths[i], RTLD_NOW | RTLD_LOCAL);
            if (!cand) continue;
            if (!dlsym(cand, "oidnNewMetalDevice") || !oidn_has_metal_plugin(cand)) {
                if (!cpu_only) cpu_only = paths[i];
                dlclose(cand);
                continue;
            }
            lib = cand;
            break;
        }
        if (!lib) {
            if (cpu_only) {
                snprintf(err, cap,
                         "BLOODSHOT_DENOISE=oidn found only a CPU-only OIDN at '%s' "
                         "(missing libOpenImageDenoise_device_metal*.dylib); "
                         "run ./scripts/bloodshot setup to install Metal-enabled OIDN or set BLOODSHOT_OIDN_LIB",
                         cpu_only);
            } else {
                snprintf(err, cap,
                         "BLOODSHOT_DENOISE=oidn could not find libOpenImageDenoise.dylib "
                         "(run ./scripts/bloodshot setup on macOS arm64 or set BLOODSHOT_OIDN_LIB)");
            }
            return false;
        }
    }
#define OIDN_REQ(field, sym) do { \
    void *p_ = dlsym(lib, sym); \
    if (!p_) { \
        void *h_ = lib; \
        snprintf(err, cap, "BLOODSHOT_DENOISE=oidn: missing required symbol '%s'", sym); \
        g_oidn = (BsOidnState){0}; \
        dlclose(h_); \
        return false; \
    } \
    memcpy(&g_oidn.field, &p_, sizeof(p_)); \
} while (0)
#define OIDN_OPT(field, sym) do { \
    void *p_ = dlsym(lib, sym); \
    if (p_) memcpy(&g_oidn.field, &p_, sizeof(p_)); \
    else memset(&g_oidn.field, 0, sizeof(g_oidn.field)); \
} while (0)
    OIDN_OPT(isMetalSupported, "oidnIsMetalDeviceSupported");
    OIDN_OPT(newMetalDevice, "oidnNewMetalDevice");
    OIDN_OPT(newSharedBufMetal, "oidnNewSharedBufferFromMetal");
    OIDN_OPT(getDeviceInt, "oidnGetDeviceInt");
    OIDN_OPT(setFilterInt, "oidnSetFilterInt");
    OIDN_OPT(executeFilterAsync, "oidnExecuteFilterAsync");
    OIDN_OPT(syncDevice, "oidnSyncDevice");
    OIDN_REQ(newDevice, "oidnNewDevice");
    OIDN_REQ(releaseDevice, "oidnReleaseDevice");
    OIDN_REQ(commitDevice, "oidnCommitDevice");
    OIDN_REQ(getDeviceError, "oidnGetDeviceError");
    OIDN_REQ(newBuffer, "oidnNewBuffer");
    OIDN_REQ(releaseBuffer, "oidnReleaseBuffer");
    OIDN_REQ(writeBuffer, "oidnWriteBuffer");
    OIDN_REQ(readBuffer, "oidnReadBuffer");
    OIDN_REQ(newFilter, "oidnNewFilter");
    OIDN_REQ(releaseFilter, "oidnReleaseFilter");
    OIDN_REQ(setFilterImage, "oidnSetFilterImage");
    OIDN_REQ(setFilterBool, "oidnSetFilterBool");
    OIDN_REQ(commitFilter, "oidnCommitFilter");
    OIDN_REQ(executeFilter, "oidnExecuteFilter");
#undef OIDN_REQ
#undef OIDN_OPT
    g_oidn.lib = lib;
    return true;
}

bool bs_trace_oidn_enabled(void) {
    const char *v = getenv("BLOODSHOT_DENOISE");
    return v && strcmp(v, "oidn") == 0;
}

bool bs_trace_oidn_ready(bool mist, char *err, size_t cap) {
    const bool logInfo = getenv("BLOODSHOT_GPU_INFO") != NULL;
    const uint64_t tInit0 = logInfo ? mach_absolute_time() : 0u;
    const bool f32 = oidn_use_f32_env();
    const BsOidnAuxMode auxMode = oidn_aux_mode_env(mist);
    const int quality = oidn_quality_env();
    const int auxQuality = oidn_aux_quality(quality);
    if (g_oidn.ready) {
        if (!oidn_ensure_pipelines(f32, err, cap)) return false;
        if (auxMode == BS_OIDN_AUX_PREFILTER && !oidn_ensure_prefilters(auxQuality, err, cap)) return false;
        if (logInfo) g_oidn.pendingInitMs += oidn_ms_since(tInit0);
        return true;
    }
    id<MTLDevice> mtlDev = bs_metal_device();
    id<MTLCommandQueue> mtlQ = bs_metal_queue();
    if (!mtlDev || !mtlQ) {
        bs_err_set(err, cap, "BLOODSHOT_DENOISE=oidn: Metal device or command queue unavailable");
        return false;
    }
    if (!oidn_ensure_pipelines(f32, err, cap)) return false;
    if (!oidn_load_lib(err, cap)) return false;
    const char *cpu_hint = (!g_oidn.newMetalDevice || !oidn_has_metal_plugin(g_oidn.lib))
        ? " (missing libOpenImageDenoise_device_metal*.dylib — CPU-only build; run ./scripts/bloodshot setup)"
        : "";
    if (g_oidn.isMetalSupported && !g_oidn.isMetalSupported((__bridge void *)mtlDev)) {
        snprintf(err, cap, "BLOODSHOT_DENOISE=oidn: Metal device is not supported by OIDN%s", cpu_hint);
        goto fail;
    }
    g_oidn.sharedQueue = false;
    if (g_oidn.newMetalDevice) {
        void *rawQ = (__bridge void *)mtlQ;
        g_oidn.dev = g_oidn.newMetalDevice(&rawQ, 1);
        if (g_oidn.dev) g_oidn.sharedQueue = true;
    }
    if (!g_oidn.dev) {
        (void)g_oidn.getDeviceError(NULL, NULL);
        g_oidn.dev = g_oidn.newDevice(BS_OIDN_DEVICE_METAL);
    }
    if (!g_oidn.dev) {
        const char *msg = NULL;
        int code = g_oidn.getDeviceError(NULL, &msg);
        snprintf(err, cap, "BLOODSHOT_DENOISE=oidn: failed to create Metal device (code %d): %s%s",
                 code, msg ? msg : "unknown error", cpu_hint);
        goto fail;
    }
    g_oidn.commitDevice(g_oidn.dev);
    if (!oidn_check_err("oidnCommitDevice", err, cap)) goto fail;
    g_oidn.version = g_oidn.getDeviceInt ? g_oidn.getDeviceInt(g_oidn.dev, "version") : 0;
    g_oidn.filter = g_oidn.newFilter(g_oidn.dev, "RT");
    if (!oidn_check_err("oidnNewFilter(RT)", err, cap) || !g_oidn.filter) {
        if (!err || !err[0]) bs_err_set(err, cap, "BLOODSHOT_DENOISE=oidn: oidnNewFilter(RT) returned NULL");
        goto fail;
    }
    g_oidn.setFilterBool(g_oidn.filter, "hdr", true);
    g_oidn.setFilterBool(g_oidn.filter, "cleanAux", auxMode != BS_OIDN_AUX_NOISY);
    if (!oidn_check_err("oidnSetFilterBool", err, cap)) goto fail;
    if (!oidn_set_quality(g_oidn.filter, quality, err, cap)) goto fail;
    if (auxMode == BS_OIDN_AUX_PREFILTER && !oidn_ensure_prefilters(auxQuality, err, cap)) goto fail;
    g_oidn.auxMode = auxMode;
    g_oidn.quality = quality;
    g_oidn.bufF32 = f32;
    g_oidn.ready = true;
    if (logInfo) {
        g_oidn.pendingInitMs += oidn_ms_since(tInit0);
        const int ver = g_oidn.version;
        fprintf(stderr, "trace: oidn initialized (Metal, OIDN %d.%d.%d, aux=%s, f32=%d, quality=%s, async=%d)\n",
                ver / 10000, (ver / 100) % 100, ver % 100,
                oidn_aux_mode_name(auxMode), f32 ? 1 : 0,
                g_oidn.setFilterInt ? oidn_quality_name(quality) : "default",
                (g_oidn.sharedQueue && g_oidn.executeFilterAsync) ? 1 : 0);
    }
    return true;
fail:
    if (g_oidn.albedoFilter) g_oidn.releaseFilter(g_oidn.albedoFilter);
    if (g_oidn.normalFilter) g_oidn.releaseFilter(g_oidn.normalFilter);
    if (g_oidn.filter) g_oidn.releaseFilter(g_oidn.filter);
    if (g_oidn.dev) g_oidn.releaseDevice(g_oidn.dev);
    if (g_oidn.lib) dlclose(g_oidn.lib);
    g_oidn = (BsOidnState){0};
    return false;
}

static bool oidn_ensure_bufs(uint32_t w, uint32_t h, bool f32, bool *rebound, char *err, size_t cap) {
    const uint64_t pixelBytes = f32 ? (uint64_t)BS_OIDN_FLOAT_PIXEL_BYTES : (uint64_t)BS_OIDN_HALF_PIXEL_BYTES;
    const uint64_t need = (uint64_t)w * (uint64_t)h * pixelBytes;
    const uint64_t needAlpha = (uint64_t)w * (uint64_t)h * sizeof(float);
    if (g_oidn.bufF32 == f32 && g_oidn.bufBytes >= need && g_oidn.alphaBytes >= needAlpha &&
        g_oidn.oidnColor && g_oidn.oidnAlbedo && g_oidn.oidnNormal &&
        g_oidn.mtlColor && g_oidn.mtlAlbedo && g_oidn.mtlNormal && g_oidn.mtlAlpha) {
        return true;
    }
    oidn_release_bufs();
    if (!bs_shared_buf_ensure(&g_oidn.mtlColor, need) ||
        !bs_shared_buf_ensure(&g_oidn.mtlAlbedo, need) ||
        !bs_shared_buf_ensure(&g_oidn.mtlNormal, need) ||
        !bs_shared_buf_ensure(&g_oidn.mtlAlpha, needAlpha)) {
        oidn_release_bufs();
        bs_err_set(err, cap, "BLOODSHOT_DENOISE=oidn: Metal scratch buffer allocation failed");
        return false;
    }
    g_oidn.useShared = false;
    if (g_oidn.newSharedBufMetal) {
        g_oidn.oidnColor = g_oidn.newSharedBufMetal(g_oidn.dev, (__bridge void *)g_oidn.mtlColor);
        g_oidn.oidnAlbedo = g_oidn.newSharedBufMetal(g_oidn.dev, (__bridge void *)g_oidn.mtlAlbedo);
        g_oidn.oidnNormal = g_oidn.newSharedBufMetal(g_oidn.dev, (__bridge void *)g_oidn.mtlNormal);
        if (g_oidn.oidnColor && g_oidn.oidnAlbedo && g_oidn.oidnNormal &&
            g_oidn.getDeviceError(g_oidn.dev, NULL) == BS_OIDN_ERROR_NONE) {
            g_oidn.useShared = true;
        } else {
            (void)g_oidn.getDeviceError(g_oidn.dev, NULL);
            if (g_oidn.oidnColor) g_oidn.releaseBuffer(g_oidn.oidnColor);
            if (g_oidn.oidnAlbedo) g_oidn.releaseBuffer(g_oidn.oidnAlbedo);
            if (g_oidn.oidnNormal) g_oidn.releaseBuffer(g_oidn.oidnNormal);
            g_oidn.oidnColor = g_oidn.oidnAlbedo = g_oidn.oidnNormal = NULL;
        }
    }
    if (!g_oidn.useShared) {
        g_oidn.oidnColor = g_oidn.newBuffer(g_oidn.dev, (size_t)need);
        g_oidn.oidnAlbedo = g_oidn.newBuffer(g_oidn.dev, (size_t)need);
        g_oidn.oidnNormal = g_oidn.newBuffer(g_oidn.dev, (size_t)need);
        if (!oidn_check_err("oidnNewBuffer", err, cap) ||
            !g_oidn.oidnColor || !g_oidn.oidnAlbedo || !g_oidn.oidnNormal) {
            if (!err || !err[0]) bs_err_set(err, cap, "BLOODSHOT_DENOISE=oidn: oidnNewBuffer failed");
            oidn_release_bufs();
            return false;
        }
    }
    g_oidn.bufF32 = f32;
    g_oidn.bufBytes = need;
    g_oidn.alphaBytes = needAlpha;
    *rebound = true;
    return true;
}

static bool oidn_bind_filters(uint32_t w, uint32_t h, bool f32, BsOidnAuxMode auxMode,
                              int quality, char *err, size_t cap) {
    const int fmt = f32 ? BS_OIDN_FORMAT_FLOAT3 : BS_OIDN_FORMAT_HALF3;
    const size_t pxStride = f32 ? (size_t)BS_OIDN_FLOAT_PIXEL_BYTES : (size_t)BS_OIDN_HALF_PIXEL_BYTES;
    const size_t rowStride = (size_t)w * pxStride;
    if (!oidn_set_quality(g_oidn.filter, quality, err, cap)) return false;
    g_oidn.setFilterBool(g_oidn.filter, "cleanAux", auxMode != BS_OIDN_AUX_NOISY);
    g_oidn.setFilterImage(g_oidn.filter, "color", g_oidn.oidnColor, fmt, w, h, 0, pxStride, rowStride);
    g_oidn.setFilterImage(g_oidn.filter, "albedo", g_oidn.oidnAlbedo, fmt, w, h, 0, pxStride, rowStride);
    g_oidn.setFilterImage(g_oidn.filter, "normal", g_oidn.oidnNormal, fmt, w, h, 0, pxStride, rowStride);
    g_oidn.setFilterImage(g_oidn.filter, "output", g_oidn.oidnColor, fmt, w, h, 0, pxStride, rowStride);
    g_oidn.commitFilter(g_oidn.filter);
    if (!oidn_check_err("oidnCommitFilter", err, cap)) return false;
    if (auxMode == BS_OIDN_AUX_PREFILTER) {
        if (!g_oidn.albedoFilter || !g_oidn.normalFilter || !g_oidn.oidnAlbedo || !g_oidn.oidnNormal) {
            bs_err_set(err, cap, "BLOODSHOT_DENOISE=oidn: prefilter handle or guide buffer unavailable");
            return false;
        }
        const int auxQuality = oidn_aux_quality(quality);
        if (!oidn_set_quality(g_oidn.albedoFilter, auxQuality, err, cap)) return false;
        g_oidn.setFilterImage(g_oidn.albedoFilter, "albedo", g_oidn.oidnAlbedo, fmt, w, h, 0, pxStride, rowStride);
        g_oidn.setFilterImage(g_oidn.albedoFilter, "output", g_oidn.oidnAlbedo, fmt, w, h, 0, pxStride, rowStride);
        g_oidn.commitFilter(g_oidn.albedoFilter);
        if (!oidn_check_err("oidnCommitFilter(albedo)", err, cap)) return false;
        if (!oidn_set_quality(g_oidn.normalFilter, auxQuality, err, cap)) return false;
        g_oidn.setFilterImage(g_oidn.normalFilter, "normal", g_oidn.oidnNormal, fmt, w, h, 0, pxStride, rowStride);
        g_oidn.setFilterImage(g_oidn.normalFilter, "output", g_oidn.oidnNormal, fmt, w, h, 0, pxStride, rowStride);
        g_oidn.commitFilter(g_oidn.normalFilter);
        if (!oidn_check_err("oidnCommitFilter(normal)", err, cap)) return false;
    }
    return true;
}

id<MTLCommandBuffer> bs_trace_oidn(id<MTLCommandBuffer> cb, id<MTLTexture> diff,
                                   id<MTLTexture> spec, id<MTLTexture> front,
                                   id<MTLTexture> albedo, id<MTLTexture> guide,
                                   id<MTLTexture> dst, uint32_t ox, uint32_t oy,
                                   uint32_t w, uint32_t h, bool mist, char *err, size_t cap) {
    if (!cb || !diff || !albedo || !guide || !dst || !w || !h || w > 16384u || h > 16384u ||
        ox >= diff.width || oy >= diff.height || w > diff.width - ox || h > diff.height - oy) {
        bs_err_set(err, cap, "BLOODSHOT_DENOISE=oidn: invalid texture or dimensions");
        return nil;
    }
    const bool logInfo = getenv("BLOODSHOT_GPU_INFO") != NULL;
    if (!bs_trace_oidn_ready(mist, err, cap)) return nil;
    const uint64_t tBind0 = logInfo ? mach_absolute_time() : 0u;
    const bool f32 = oidn_use_f32_env();
    const BsOidnAuxMode auxMode = oidn_aux_mode_env(mist);
    const int quality = oidn_quality_env();
    bool rebound = false;
    if (!oidn_ensure_bufs(w, h, f32, &rebound, err, cap)) return nil;
    if (rebound || !g_oidn.bound || g_oidn.w != w || g_oidn.h != h ||
        g_oidn.auxMode != auxMode || g_oidn.quality != quality) {
        if (!oidn_bind_filters(w, h, f32, auxMode, quality, err, cap)) {
            g_oidn.bound = false;
            g_oidn.w = g_oidn.h = 0u;
            return nil;
        }
        g_oidn.w = w;
        g_oidn.h = h;
        g_oidn.auxMode = auxMode;
        g_oidn.quality = quality;
        g_oidn.bound = true;
    }
    const double initMs = logInfo ? (g_oidn.pendingInitMs + oidn_ms_since(tBind0)) : 0.0;
    g_oidn.pendingInitMs = 0.0;

    const int psoSlot = f32 ? 1 : 0;
    const BsOidnParams params = { w, h, (spec ? 1u : 0u) | ((spec && front) ? 2u : 0u), ox, oy };
    id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb, "Scene3D OIDN pack", err, cap);
    if (!ce) return nil;
    [ce setComputePipelineState:g_oidn.packPSO[psoSlot]];
    [ce setTexture:diff atIndex:0];
    [ce setTexture:spec atIndex:1];
    [ce setTexture:front atIndex:2];
    [ce setTexture:albedo atIndex:3];
    [ce setTexture:guide atIndex:4];
    [ce setBuffer:g_oidn.mtlColor offset:0 atIndex:0];
    [ce setBuffer:g_oidn.mtlAlbedo offset:0 atIndex:1];
    [ce setBuffer:g_oidn.mtlNormal offset:0 atIndex:2];
    [ce setBytes:&params length:sizeof(params) atIndex:3];
    [ce setBuffer:g_oidn.mtlAlpha offset:0 atIndex:4];
    if (!bs_metal_dispatch(ce, w, h)) return nil;

    // On a shared MTLCommandQueue with shared MTLBuffers, committing `cb` and calling
    // oidnExecuteFilterAsync keeps pack -> prefilters -> beauty -> unpack ordered FIFO
    // on the GPU without a synchronous CPU wait before denoising.
    const bool canAsync = g_oidn.useShared && g_oidn.sharedQueue && g_oidn.executeFilterAsync != NULL;
    FnOidnExecuteFilter runFilter = canAsync ? g_oidn.executeFilterAsync : g_oidn.executeFilter;
    if (!canAsync && !bs_metal_finish(cb, "Scene3D OIDN pack", err, cap)) return nil;

    id<MTLCommandBuffer> outCb = nil;
    const uint64_t t0 = logInfo ? mach_absolute_time() : 0u;
    if (canAsync) {
        g_oidn.pendingPackCb = cb;
        g_oidn.pendingAsync = true;
        [cb commit];
    }
    const size_t pxBytes = f32 ? (size_t)BS_OIDN_FLOAT_PIXEL_BYTES : (size_t)BS_OIDN_HALF_PIXEL_BYTES;
    const size_t bytes = (size_t)w * (size_t)h * pxBytes;
    if (!g_oidn.useShared) {
        g_oidn.writeBuffer(g_oidn.oidnColor, 0, bytes, g_oidn.mtlColor.contents);
        g_oidn.writeBuffer(g_oidn.oidnAlbedo, 0, bytes, g_oidn.mtlAlbedo.contents);
        g_oidn.writeBuffer(g_oidn.oidnNormal, 0, bytes, g_oidn.mtlNormal.contents);
        if (!oidn_check_err("oidnWriteBuffer", err, cap)) goto fail_async;
    }
    if (auxMode == BS_OIDN_AUX_PREFILTER) {
        runFilter(g_oidn.albedoFilter);
        if (!oidn_check_err("oidnExecuteFilter(albedo)", err, cap)) goto fail_async;
        runFilter(g_oidn.normalFilter);
        if (!oidn_check_err("oidnExecuteFilter(normal)", err, cap)) goto fail_async;
    }
    runFilter(g_oidn.filter);
    if (!oidn_check_err("oidnExecuteFilter", err, cap)) goto fail_async;
    if (!g_oidn.useShared) {
        g_oidn.readBuffer(g_oidn.oidnColor, 0, bytes, g_oidn.mtlColor.contents);
        if (!oidn_check_err("oidnReadBuffer", err, cap)) goto fail_async;
    }
    if (logInfo) {
        // Sync only when logging telemetry so oidn_exec_ms reflects GPU execution rather
        // than CPU enqueue latency; normal renders let unpack stay pipelined on the queue.
        if (canAsync && g_oidn.syncDevice) {
            g_oidn.syncDevice(g_oidn.dev);
            if (!oidn_check_err("oidnSyncDevice", err, cap)) goto fail_async;
        }
        const double execMs = oidn_ms_since(t0);
        fprintf(stderr,
                "trace: oidn %ux%u %.2f ms (oidn_ms=%.2f, oidn_init_ms=%.2f, oidn_exec_ms=%.2f, "
                "shared=%d, async=%d, split=%d, aux=%s, quality=%s, f32=%d)\n",
                w, h, execMs, initMs + execMs, initMs, execMs,
                g_oidn.useShared ? 1 : 0, canAsync ? 1 : 0, spec ? 1 : 0,
                oidn_aux_mode_name(auxMode), oidn_quality_name(quality), f32 ? 1 : 0);
    }

    outCb = [bs_metal_queue() commandBuffer];
    if (!outCb) {
        bs_err_set(err, cap, "BLOODSHOT_DENOISE=oidn: unpack command buffer unavailable");
        goto fail_async;
    }
    ce = bs_metal_compute(outCb, "Scene3D OIDN unpack", err, cap);
    if (!ce) goto fail_async;
    [ce setComputePipelineState:g_oidn.unpackPSO[psoSlot]];
    [ce setBuffer:g_oidn.mtlColor offset:0 atIndex:0];
    [ce setBuffer:g_oidn.mtlAlpha offset:0 atIndex:1];
    [ce setBytes:&params length:sizeof(params) atIndex:2];
    [ce setTexture:dst atIndex:0];
    if (!bs_metal_dispatch(ce, w, h)) goto fail_async;
    return outCb;

fail_async:
    if (canAsync && g_oidn.syncDevice) g_oidn.syncDevice(g_oidn.dev);
    (void)bs_trace_oidn_finish(NULL, 0);
    return nil;
}

bool bs_trace_oidn_finish(char *err, size_t cap) {
    id<MTLCommandBuffer> packCb = g_oidn.pendingPackCb;
    const bool wasAsync = g_oidn.pendingAsync;
    g_oidn.pendingPackCb = nil;
    g_oidn.pendingAsync = false;
    bool ok = !packCb || bs_metal_wait(packCb, "Scene3D OIDN pack", err, cap);
    if (wasAsync && g_oidn.ready && g_oidn.getDeviceError) {
        if (!oidn_check_err("oidnExecuteFilterAsync", ok ? err : NULL, ok ? cap : 0u)) ok = false;
    }
    return ok;
}
#pragma GCC visibility pop
