// Opt-in GPU OpenImageDenoise (OIDN 2.x) Metal runtime (BLOODSHOT_DENOISE=oidn).
// Dynamic dlopen avoids vendoring or link-time dependencies. Enum values match
// upstream RenderKit/oidn include/OpenImageDenoise/oidn.h (OIDN 2.x).
#import "metal_shared.h"
#import "pathtrace_oidn.h"
#include <dirent.h>
#include <dlfcn.h>
#include <limits.h>
#include <mach/mach_time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma GCC visibility push(hidden)

typedef struct OIDNDeviceImpl *OidnDevice;
typedef struct OIDNBufferImpl *OidnBuffer;
typedef struct OIDNFilterImpl *OidnFilter;
typedef void (*FnOidnExecuteFilter)(OidnFilter);

enum {
    BS_OIDN_DEVICE_METAL = 5, BS_OIDN_ERROR_NONE = 0, BS_OIDN_ERROR_INVALID_ARGUMENT = 2,
    BS_OIDN_FORMAT_FLOAT3 = 3, BS_OIDN_FORMAT_HALF3 = 259,
    BS_OIDN_QUALITY_FAST = 4, BS_OIDN_QUALITY_BALANCED = 5, BS_OIDN_QUALITY_HIGH = 6,
    BS_OIDN_HALF_PIXEL_BYTES = 8, BS_OIDN_FLOAT_PIXEL_BYTES = 16,
};

typedef enum { BS_OIDN_AUX_PREFILTER = 0, BS_OIDN_AUX_CLEAN = 1, BS_OIDN_AUX_NOISY = 2 } BsOidnAuxMode;

typedef struct {
    bool ready, useShared, sharedQueue, bufF32, bound, colorBound, pendingAsync;
    BsOidnAuxMode auxMode;
    int version, quality, colorQuality;
    double pendingInitMs;
    void *lib;
    OidnDevice dev;
    OidnFilter filter, colorFilter, albedoFilter, normalFilter;
    OidnBuffer oidnBuf[3]; // color, albedo, normal
    id<MTLBuffer> mtlBuf[3], mtlAlpha;
    id<MTLCommandBuffer> pendingPackCb;
    uint64_t bufBytes, alphaBytes;
    uint32_t w, h, colorW, colorH;
    bool (*isMetalSupported)(void *);
    OidnDevice (*newMetalDevice)(void *const *, int);
    OidnDevice (*newDevice)(int);
    void (*releaseDevice)(OidnDevice);
    void (*commitDevice)(OidnDevice);
    int (*getDeviceError)(OidnDevice, const char **);
    int (*getDeviceInt)(OidnDevice, const char *);
    OidnBuffer (*newSharedBufMetal)(OidnDevice, void *);
    OidnBuffer (*newBuffer)(OidnDevice, size_t);
    void (*releaseBuffer)(OidnBuffer);
    void (*writeBuffer)(OidnBuffer, size_t, size_t, const void *);
    void (*readBuffer)(OidnBuffer, size_t, size_t, void *);
    OidnFilter (*newFilter)(OidnDevice, const char *);
    void (*releaseFilter)(OidnFilter);
    void (*setFilterImage)(OidnFilter, const char *, OidnBuffer, int, size_t, size_t, size_t, size_t, size_t);
    void (*setFilterBool)(OidnFilter, const char *, bool);
    void (*setFilterInt)(OidnFilter, const char *, int);
    void (*commitFilter)(OidnFilter);
    FnOidnExecuteFilter executeFilter, executeFilterAsync;
    void (*syncDevice)(OidnDevice);
} BsOidnState;
static BsOidnState g_oidn;

static double oidn_ms_since(uint64_t t0) {
    static mach_timebase_info_data_t tb;
    if (!tb.denom) mach_timebase_info(&tb);
    return (double)(mach_absolute_time() - t0) * (double)tb.numer / ((double)tb.denom * 1e6);
}

static bool g_oidn_dof;

// Lit-medium scattering and finite-aperture DOF both leave noisy primary guides.
static BsOidnAuxMode oidn_aux_mode_env(bool mist) {
    const char *v = getenv("BLOODSHOT_DENOISE_AUX");
    if (!v || !v[0] || strcmp(v, "auto") == 0) return (mist || g_oidn_dof) ? BS_OIDN_AUX_PREFILTER : BS_OIDN_AUX_CLEAN;
    if (strcmp(v, "prefilter") == 0) return BS_OIDN_AUX_PREFILTER;
    return strcmp(v, "noisy") == 0 ? BS_OIDN_AUX_NOISY : BS_OIDN_AUX_CLEAN;
}

static const char *oidn_aux_mode_name(BsOidnAuxMode m) {
    return m == BS_OIDN_AUX_CLEAN ? "clean" : (m == BS_OIDN_AUX_NOISY ? "noisy" : "prefilter");
}

static bool oidn_use_f32_env(void) {
    const char *v = getenv("BLOODSHOT_DENOISE_F32");
    return v && strcmp(v, "1") == 0;
}

static int oidn_quality_env(void) {
    const char *v = getenv("BLOODSHOT_DENOISE_QUALITY");
    if (v && strcmp(v, "balanced") == 0) return BS_OIDN_QUALITY_BALANCED;
    if (v && strcmp(v, "fast") == 0) return BS_OIDN_QUALITY_FAST;
    return BS_OIDN_QUALITY_HIGH;
}

// Aux prefilters only smooth albedo/normal guides; step down one tier from beauty.
static int oidn_aux_quality(int q) { return q > BS_OIDN_QUALITY_FAST ? q - 1 : BS_OIDN_QUALITY_FAST; }

static const char *oidn_quality_name(int q) {
    if (q == BS_OIDN_QUALITY_FAST) return "fast";
    if (q == BS_OIDN_QUALITY_BALANCED) return "balanced";
    return q == BS_OIDN_QUALITY_HIGH ? "high" : "default";
}

static bool oidn_check_err(const char *what, char *err, size_t cap) {
    const char *msg = NULL;
    int code = g_oidn.getDeviceError(g_oidn.dev, &msg);
    if (code == BS_OIDN_ERROR_NONE) return true;
    if (err && cap > 0u)
        snprintf(err, cap, "BLOODSHOT_DENOISE=oidn %s failed (code %d): %s", what, code, msg ? msg : "unknown error");
    return false;
}

static bool oidn_set_quality(OidnFilter f, int quality, char *err, size_t cap) {
    if (!g_oidn.setFilterInt || !f || (g_oidn.version > 0 && g_oidn.version < 20100)) return true;
    g_oidn.setFilterInt(f, "quality", quality);
    const char *msg = NULL;
    int code = g_oidn.getDeviceError(g_oidn.dev, &msg);
    if (code == BS_OIDN_ERROR_NONE || code == BS_OIDN_ERROR_INVALID_ARGUMENT) return true;
    if (err && cap > 0u)
        snprintf(err, cap, "BLOODSHOT_DENOISE=oidn oidnSetFilterInt(quality) failed (code %d): %s",
                 code, msg ? msg : "unknown error");
    return false;
}

static void oidn_release_oidn_bufs(void) {
    for (int i = 0; i < 3; ++i) {
        if (g_oidn.releaseBuffer && g_oidn.oidnBuf[i]) g_oidn.releaseBuffer(g_oidn.oidnBuf[i]);
        g_oidn.oidnBuf[i] = NULL;
    }
}

static void oidn_release_bufs(void) {
    oidn_release_oidn_bufs();
    for (int i = 0; i < 3; ++i) g_oidn.mtlBuf[i] = nil;
    g_oidn.mtlAlpha = nil;
    g_oidn.bufBytes = g_oidn.alphaBytes = 0u;
    g_oidn.w = g_oidn.h = g_oidn.colorW = g_oidn.colorH = 0u;
    g_oidn.bound = g_oidn.colorBound = false;
}

static bool oidn_new_rt_filter(OidnFilter *slot, bool hdr, int quality, const char *label, char *err, size_t cap) {
    if (*slot) return true;
    OidnFilter f = g_oidn.newFilter(g_oidn.dev, "RT");
    if (!oidn_check_err(label, err, cap) || !f) {
        if (!err || !err[0]) bs_err_set(err, cap, "BLOODSHOT_DENOISE=oidn: oidnNewFilter(RT) returned NULL");
        return false;
    }
    g_oidn.setFilterBool(f, "hdr", hdr);
    if (!oidn_check_err("oidnSetFilterBool(hdr)", err, cap) || !oidn_set_quality(f, quality, err, cap)) {
        g_oidn.releaseFilter(f);
        return false;
    }
    *slot = f;
    return true;
}

static bool oidn_ensure_prefilters(int auxQuality, char *err, size_t cap) {
    return oidn_new_rt_filter(&g_oidn.albedoFilter, false, auxQuality, "oidnNewFilter(RT/albedo)", err, cap) &&
           oidn_new_rt_filter(&g_oidn.normalFilter, false, auxQuality, "oidnNewFilter(RT/normal)", err, cap);
}

// Checks whether the directory holding a loaded OIDN dylib also ships the Metal device plugin.
static bool oidn_has_metal_plugin(void *lib) {
    void *sym = lib ? dlsym(lib, "oidnNewDevice") : NULL;
    Dl_info info;
    if (!sym || !dladdr(sym, &info) || !info.dli_fname) return false;
    const char *slash = strrchr(info.dli_fname, '/');
    const size_t dir_len = slash ? (size_t)(slash - info.dli_fname) : 0u;
    if (dir_len == 0 || dir_len >= PATH_MAX) return false;
    char dir[PATH_MAX];
    memcpy(dir, info.dli_fname, dir_len);
    dir[dir_len] = '\0';
    DIR *d = opendir(dir);
    if (!d) return false;
    bool found = false;
    for (struct dirent *ent = readdir(d); ent && !found; ent = readdir(d))
        found = strncmp(ent->d_name, "libOpenImageDenoise_device_metal", 32) == 0 && strstr(ent->d_name, ".dylib");
    closedir(d);
    return found;
}

static void *oidn_open_dylib(char *err, size_t cap) {
    const char *env = getenv("BLOODSHOT_OIDN_LIB");
    if (env && env[0] != '\0') {
        if (env[0] != '/') {
            snprintf(err, cap,
                     "BLOODSHOT_DENOISE=oidn requires BLOODSHOT_OIDN_LIB to be an absolute path (got '%s')",
                     env);
            return NULL;
        }
        void *lib = dlopen(env, RTLD_NOW | RTLD_LOCAL);
        if (!lib) {
            const char *dl = dlerror();
            snprintf(err, cap, "BLOODSHOT_DENOISE=oidn failed to load BLOODSHOT_OIDN_LIB='%s': %s",
                     env, dl ? dl : "dlopen failed");
        }
        return lib;
    }
    char home_buf[2][PATH_MAX];
    const char *paths[4];
    size_t n_paths = 0;
    const char *home = getenv("HOME");
    if (home && home[0] == '/') {
        static const char *const rel[2] = { "oidn", "oidn-2.5.1" };
        for (int i = 0; i < 2; ++i) {
            int n = snprintf(home_buf[i], PATH_MAX, "%s/.local/opt/%s/lib/libOpenImageDenoise.dylib", home, rel[i]);
            if (n > 0 && (size_t)n < PATH_MAX) paths[n_paths++] = home_buf[i];
        }
    }
    paths[n_paths++] = "/opt/homebrew/opt/open-image-denoise/lib/libOpenImageDenoise.dylib";
    paths[n_paths++] = "/Applications/Blender.app/Contents/Resources/lib/libOpenImageDenoise.dylib";
    const char *cpu_only = NULL;
    for (size_t i = 0; i < n_paths; ++i) {
        void *cand = dlopen(paths[i], RTLD_NOW | RTLD_LOCAL);
        if (!cand) continue;
        if (dlsym(cand, "oidnNewMetalDevice") && oidn_has_metal_plugin(cand)) return cand;
        if (!cpu_only) cpu_only = paths[i];
        dlclose(cand);
    }
    if (cpu_only) {
        snprintf(err, cap,
                 "BLOODSHOT_DENOISE=oidn found only a CPU-only OIDN at '%s' "
                 "(missing libOpenImageDenoise_device_metal*.dylib); "
                 "run ./scripts/bloodshot setup to install Metal-enabled OIDN or set BLOODSHOT_OIDN_LIB", cpu_only);
    } else {
        snprintf(err, cap,
                 "BLOODSHOT_DENOISE=oidn could not find libOpenImageDenoise.dylib "
                 "(run ./scripts/bloodshot setup on macOS arm64 or set BLOODSHOT_OIDN_LIB)");
    }
    return NULL;
}

static bool oidn_load_lib(char *err, size_t cap) {
    void *lib = oidn_open_dylib(err, cap);
    if (!lib) return false;
    const struct { void *dst; const char *name; bool req; } syms[] = {
        { &g_oidn.isMetalSupported, "oidnIsMetalDeviceSupported", false },
        { &g_oidn.newMetalDevice, "oidnNewMetalDevice", false },
        { &g_oidn.newSharedBufMetal, "oidnNewSharedBufferFromMetal", false },
        { &g_oidn.getDeviceInt, "oidnGetDeviceInt", false },
        { &g_oidn.setFilterInt, "oidnSetFilterInt", false },
        { &g_oidn.executeFilterAsync, "oidnExecuteFilterAsync", false },
        { &g_oidn.syncDevice, "oidnSyncDevice", false },
        { &g_oidn.newDevice, "oidnNewDevice", true },
        { &g_oidn.releaseDevice, "oidnReleaseDevice", true },
        { &g_oidn.commitDevice, "oidnCommitDevice", true },
        { &g_oidn.getDeviceError, "oidnGetDeviceError", true },
        { &g_oidn.newBuffer, "oidnNewBuffer", true },
        { &g_oidn.releaseBuffer, "oidnReleaseBuffer", true },
        { &g_oidn.writeBuffer, "oidnWriteBuffer", true },
        { &g_oidn.readBuffer, "oidnReadBuffer", true },
        { &g_oidn.newFilter, "oidnNewFilter", true },
        { &g_oidn.releaseFilter, "oidnReleaseFilter", true },
        { &g_oidn.setFilterImage, "oidnSetFilterImage", true },
        { &g_oidn.setFilterBool, "oidnSetFilterBool", true },
        { &g_oidn.commitFilter, "oidnCommitFilter", true },
        { &g_oidn.executeFilter, "oidnExecuteFilter", true },
    };
    for (size_t i = 0; i < sizeof(syms) / sizeof(syms[0]); ++i) {
        void *p = dlsym(lib, syms[i].name);
        if (!p && syms[i].req) {
            snprintf(err, cap, "BLOODSHOT_DENOISE=oidn: missing required symbol '%s'", syms[i].name);
            g_oidn = (BsOidnState){0};
            dlclose(lib);
            return false;
        }
        memcpy(syms[i].dst, &p, sizeof(p));
    }
    g_oidn.lib = lib;
    return true;
}

bool bs_trace_oidn_enabled(void) {
    const char *v = getenv("BLOODSHOT_DENOISE");
    return v && strcmp(v, "oidn") == 0;
}

void bs_trace_oidn_set_dof(bool active) { g_oidn_dof = active; }

bool bs_trace_oidn_ready(bool mist, char *err, size_t cap) {
    const bool logInfo = getenv("BLOODSHOT_GPU_INFO") != NULL;
    const uint64_t tInit0 = logInfo ? mach_absolute_time() : 0u;
    const bool f32 = oidn_use_f32_env();
    const BsOidnAuxMode auxMode = oidn_aux_mode_env(mist);
    const int quality = oidn_quality_env();
    const int auxQuality = oidn_aux_quality(quality);
    if (g_oidn.ready) {
        if (!bs_oidn_ensure_pipelines(f32, err, cap)) return false;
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
    if (!bs_oidn_ensure_pipelines(f32, err, cap) || !oidn_load_lib(err, cap)) return false;
    const char *cpu_hint = (!g_oidn.newMetalDevice || !oidn_has_metal_plugin(g_oidn.lib))
        ? " (missing libOpenImageDenoise_device_metal*.dylib — CPU-only build; run ./scripts/bloodshot setup)" : "";
    if (g_oidn.isMetalSupported && !g_oidn.isMetalSupported((__bridge void *)mtlDev)) {
        snprintf(err, cap, "BLOODSHOT_DENOISE=oidn: Metal device is not supported by OIDN%s", cpu_hint);
        goto fail;
    }
    g_oidn.sharedQueue = false;
    if (g_oidn.newMetalDevice) {
        void *rawQ = (__bridge void *)mtlQ;
        g_oidn.sharedQueue = (g_oidn.dev = g_oidn.newMetalDevice(&rawQ, 1)) != NULL;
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
    if (!oidn_new_rt_filter(&g_oidn.filter, true, quality, "oidnNewFilter(RT)", err, cap)) goto fail;
    g_oidn.setFilterBool(g_oidn.filter, "cleanAux", auxMode != BS_OIDN_AUX_NOISY);
    if (!oidn_check_err("oidnSetFilterBool", err, cap)) goto fail;
    if (auxMode == BS_OIDN_AUX_PREFILTER && !oidn_ensure_prefilters(auxQuality, err, cap)) goto fail;
    g_oidn.auxMode = auxMode;
    g_oidn.quality = quality;
    g_oidn.bufF32 = f32;
    g_oidn.ready = true;
    if (logInfo) {
        g_oidn.pendingInitMs += oidn_ms_since(tInit0);
        const int ver = g_oidn.version;
        fprintf(stderr, "trace: oidn initialized (Metal, OIDN %d.%d.%d, aux=%s, f32=%d, quality=%s, async=%d)\n",
                ver / 10000, (ver / 100) % 100, ver % 100, oidn_aux_mode_name(auxMode), f32 ? 1 : 0,
                g_oidn.setFilterInt ? oidn_quality_name(quality) : "default",
                (g_oidn.sharedQueue && g_oidn.executeFilterAsync) ? 1 : 0);
    }
    return true;
fail:
    OidnFilter fs[4] = { g_oidn.albedoFilter, g_oidn.normalFilter, g_oidn.colorFilter, g_oidn.filter };
    for (int i = 0; i < 4; ++i) if (fs[i]) g_oidn.releaseFilter(fs[i]);
    if (g_oidn.dev) g_oidn.releaseDevice(g_oidn.dev);
    if (g_oidn.lib) dlclose(g_oidn.lib);
    g_oidn = (BsOidnState){0};
    return false;
}

static bool oidn_ensure_bufs(uint32_t w, uint32_t h, bool f32, bool *rebound, char *err, size_t cap) {
    const uint64_t px = f32 ? (uint64_t)BS_OIDN_FLOAT_PIXEL_BYTES : (uint64_t)BS_OIDN_HALF_PIXEL_BYTES;
    const uint64_t need = (uint64_t)w * (uint64_t)h * px;
    const uint64_t needAlpha = (uint64_t)w * (uint64_t)h * (uint64_t)BS_OIDN_HALF_PIXEL_BYTES;
    if (g_oidn.bufF32 == f32 && g_oidn.bufBytes >= need && g_oidn.alphaBytes >= needAlpha &&
        g_oidn.oidnBuf[0] && g_oidn.oidnBuf[1] && g_oidn.oidnBuf[2] &&
        g_oidn.mtlBuf[0] && g_oidn.mtlBuf[1] && g_oidn.mtlBuf[2] && g_oidn.mtlAlpha) return true;
    oidn_release_bufs();
    for (int i = 0; i < 3; ++i) if (!bs_shared_buf_ensure(&g_oidn.mtlBuf[i], need)) goto alloc_fail;
    if (!bs_shared_buf_ensure(&g_oidn.mtlAlpha, needAlpha)) goto alloc_fail;
    g_oidn.useShared = false;
    if (g_oidn.newSharedBufMetal) {
        bool ok = true;
        for (int i = 0; i < 3; ++i) {
            g_oidn.oidnBuf[i] = g_oidn.newSharedBufMetal(g_oidn.dev, (__bridge void *)g_oidn.mtlBuf[i]);
            ok = ok && g_oidn.oidnBuf[i] != NULL;
        }
        if (ok && g_oidn.getDeviceError(g_oidn.dev, NULL) == BS_OIDN_ERROR_NONE) g_oidn.useShared = true;
        else { (void)g_oidn.getDeviceError(g_oidn.dev, NULL); oidn_release_oidn_bufs(); }
    }
    if (!g_oidn.useShared) {
        bool ok = true;
        for (int i = 0; i < 3; ++i) {
            g_oidn.oidnBuf[i] = g_oidn.newBuffer(g_oidn.dev, (size_t)need);
            ok = ok && g_oidn.oidnBuf[i] != NULL;
        }
        if (!oidn_check_err("oidnNewBuffer", err, cap) || !ok) {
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
alloc_fail:
    oidn_release_bufs();
    bs_err_set(err, cap, "BLOODSHOT_DENOISE=oidn: Metal scratch buffer allocation failed");
    return false;
}

static bool oidn_bind_inplace(OidnFilter f, const char *name, OidnBuffer buf, int fmt, uint32_t w, uint32_t h,
                              size_t px, int quality, const char *label, char *err, size_t cap) {
    if (!oidn_set_quality(f, quality, err, cap)) return false;
    const size_t row = (size_t)w * px;
    g_oidn.setFilterImage(f, name, buf, fmt, w, h, 0, px, row);
    g_oidn.setFilterImage(f, "output", buf, fmt, w, h, 0, px, row);
    g_oidn.commitFilter(f);
    return oidn_check_err(label, err, cap);
}

static bool oidn_bind_guided(uint32_t w, uint32_t h, int fmt, size_t px, BsOidnAuxMode auxMode,
                             int quality, char *err, size_t cap) {
    const size_t row = (size_t)w * px;
    if (!oidn_set_quality(g_oidn.filter, quality, err, cap)) return false;
    g_oidn.setFilterBool(g_oidn.filter, "cleanAux", auxMode != BS_OIDN_AUX_NOISY);
    g_oidn.setFilterImage(g_oidn.filter, "color", g_oidn.oidnBuf[0], fmt, w, h, 0, px, row);
    g_oidn.setFilterImage(g_oidn.filter, "albedo", g_oidn.oidnBuf[1], fmt, w, h, 0, px, row);
    g_oidn.setFilterImage(g_oidn.filter, "normal", g_oidn.oidnBuf[2], fmt, w, h, 0, px, row);
    g_oidn.setFilterImage(g_oidn.filter, "output", g_oidn.oidnBuf[0], fmt, w, h, 0, px, row);
    g_oidn.commitFilter(g_oidn.filter);
    if (!oidn_check_err("oidnCommitFilter", err, cap)) return false;
    if (auxMode != BS_OIDN_AUX_PREFILTER) return true;
    if (!g_oidn.albedoFilter || !g_oidn.normalFilter) {
        bs_err_set(err, cap, "BLOODSHOT_DENOISE=oidn: prefilter handle unavailable");
        return false;
    }
    const int auxQ = oidn_aux_quality(quality);
    return oidn_bind_inplace(g_oidn.albedoFilter, "albedo", g_oidn.oidnBuf[1], fmt, w, h, px, auxQ,
                             "oidnCommitFilter(albedo)", err, cap) &&
           oidn_bind_inplace(g_oidn.normalFilter, "normal", g_oidn.oidnBuf[2], fmt, w, h, px, auxQ,
                             "oidnCommitFilter(normal)", err, cap);
}

bool bs_oidn_prepare(uint32_t w, uint32_t h, bool guided, bool mist,
                     BsOidnScratch *out, double *init_ms, char *err, size_t cap) {
    if (g_oidn.pendingAsync && !bs_trace_oidn_finish(err, cap)) return false;
    const bool logInfo = getenv("BLOODSHOT_GPU_INFO") != NULL;
    if (!bs_trace_oidn_ready(guided && mist, err, cap)) return false;
    const uint64_t tBind0 = logInfo ? mach_absolute_time() : 0u;
    const bool f32 = oidn_use_f32_env();
    const int fmt = f32 ? BS_OIDN_FORMAT_FLOAT3 : BS_OIDN_FORMAT_HALF3;
    const size_t px = f32 ? (size_t)BS_OIDN_FLOAT_PIXEL_BYTES : (size_t)BS_OIDN_HALF_PIXEL_BYTES;
    const int quality = oidn_quality_env();
    bool rebound = false;
    if (!oidn_ensure_bufs(w, h, f32, &rebound, err, cap)) return false;
    if (guided) {
        const BsOidnAuxMode auxMode = oidn_aux_mode_env(mist);
        if (rebound || !g_oidn.bound || g_oidn.w != w || g_oidn.h != h ||
            g_oidn.auxMode != auxMode || g_oidn.quality != quality) {
            g_oidn.bound = oidn_bind_guided(w, h, fmt, px, auxMode, quality, err, cap);
            g_oidn.w = g_oidn.bound ? w : 0u;
            g_oidn.h = g_oidn.bound ? h : 0u;
            if (!g_oidn.bound) return false;
            g_oidn.auxMode = auxMode;
            g_oidn.quality = quality;
        }
    } else {
        if (!oidn_new_rt_filter(&g_oidn.colorFilter, true, quality, "oidnNewFilter(RT/color)", err, cap)) return false;
        if (rebound || !g_oidn.colorBound || g_oidn.colorW != w || g_oidn.colorH != h ||
            g_oidn.colorQuality != quality) {
            g_oidn.colorBound = oidn_bind_inplace(g_oidn.colorFilter, "color", g_oidn.oidnBuf[0], fmt, w, h, px,
                                                  quality, "oidnCommitFilter(color)", err, cap);
            g_oidn.colorW = g_oidn.colorBound ? w : 0u;
            g_oidn.colorH = g_oidn.colorBound ? h : 0u;
            if (!g_oidn.colorBound) return false;
            g_oidn.colorQuality = quality;
        }
    }
    *init_ms = logInfo ? (g_oidn.pendingInitMs + oidn_ms_since(tBind0)) : 0.0;
    g_oidn.pendingInitMs = 0.0;
    *out = (BsOidnScratch){ g_oidn.mtlBuf[0], g_oidn.mtlBuf[1], g_oidn.mtlBuf[2], g_oidn.mtlAlpha, f32 };
    return true;
}

void bs_oidn_abort_async(void) {
    if (g_oidn.pendingAsync && g_oidn.syncDevice) g_oidn.syncDevice(g_oidn.dev);
    (void)bs_trace_oidn_finish(NULL, 0);
}

bool bs_oidn_execute(id<MTLCommandBuffer> cb, uint32_t w, uint32_t h,
                     bool guided, bool split, double init_ms, char *err, size_t cap) {
    // On a shared MTLCommandQueue with shared MTLBuffers, committing `cb` and calling
    // oidnExecuteFilterAsync keeps pack -> prefilters -> beauty -> unpack ordered FIFO
    // on the GPU without a synchronous CPU wait before denoising.
    const bool logInfo = getenv("BLOODSHOT_GPU_INFO") != NULL;
    const bool f32 = g_oidn.bufF32;
    const bool canAsync = g_oidn.useShared && g_oidn.sharedQueue && g_oidn.executeFilterAsync != NULL;
    FnOidnExecuteFilter runFilter = canAsync ? g_oidn.executeFilterAsync : g_oidn.executeFilter;
    if (!canAsync && !bs_metal_finish(cb, "Scene3D OIDN pack", err, cap)) return false;
    const uint64_t t0 = logInfo ? mach_absolute_time() : 0u;
    if (canAsync) {
        g_oidn.pendingPackCb = cb;
        g_oidn.pendingAsync = true;
        [cb commit];
    }
    const size_t bytes = (size_t)w * (size_t)h * (f32 ? BS_OIDN_FLOAT_PIXEL_BYTES : BS_OIDN_HALF_PIXEL_BYTES);
    if (!g_oidn.useShared) {
        const int n = guided ? 3 : 1;
        for (int i = 0; i < n; ++i) g_oidn.writeBuffer(g_oidn.oidnBuf[i], 0, bytes, g_oidn.mtlBuf[i].contents);
        if (!oidn_check_err("oidnWriteBuffer", err, cap)) goto fail_async;
    }
    if (guided && g_oidn.auxMode == BS_OIDN_AUX_PREFILTER) {
        runFilter(g_oidn.albedoFilter);
        if (!oidn_check_err("oidnExecuteFilter(albedo)", err, cap)) goto fail_async;
        runFilter(g_oidn.normalFilter);
        if (!oidn_check_err("oidnExecuteFilter(normal)", err, cap)) goto fail_async;
    }
    runFilter(guided ? g_oidn.filter : g_oidn.colorFilter);
    if (!oidn_check_err("oidnExecuteFilter", err, cap)) goto fail_async;
    if (!g_oidn.useShared) {
        g_oidn.readBuffer(g_oidn.oidnBuf[0], 0, bytes, g_oidn.mtlBuf[0].contents);
        if (!oidn_check_err("oidnReadBuffer", err, cap)) goto fail_async;
    }
    if (logInfo) {
        // Sync only when logging telemetry so oidn_exec_ms reflects GPU execution rather than enqueue latency.
        if (canAsync && g_oidn.syncDevice) {
            g_oidn.syncDevice(g_oidn.dev);
            if (!oidn_check_err("oidnSyncDevice", err, cap)) goto fail_async;
        }
        const double execMs = oidn_ms_since(t0);
        const int q = guided ? g_oidn.quality : g_oidn.colorQuality;
        fprintf(stderr,
                "trace: oidn %ux%u %.2f ms (oidn_ms=%.2f, oidn_init_ms=%.2f, oidn_exec_ms=%.2f, "
                "shared=%d, async=%d, split=%d, aux=%s, quality=%s, f32=%d)\n",
                w, h, execMs, init_ms + execMs, init_ms, execMs, g_oidn.useShared ? 1 : 0, canAsync ? 1 : 0,
                split ? 1 : 0, guided ? oidn_aux_mode_name(g_oidn.auxMode) : "none", oidn_quality_name(q), f32 ? 1 : 0);
    }
    return true;
fail_async:
    bs_oidn_abort_async();
    return false;
}

bool bs_trace_oidn_finish(char *err, size_t cap) {
    id<MTLCommandBuffer> packCb = g_oidn.pendingPackCb;
    const bool wasAsync = g_oidn.pendingAsync;
    g_oidn.pendingPackCb = nil;
    g_oidn.pendingAsync = false;
    bool ok = !packCb || bs_metal_wait(packCb, "Scene3D OIDN pack", err, cap);
    if (wasAsync && g_oidn.ready && g_oidn.getDeviceError &&
        !oidn_check_err("oidnExecuteFilterAsync", ok ? err : NULL, ok ? cap : 0u)) ok = false;
    return ok;
}

#pragma GCC visibility pop
