// AetherVol-X R5 (Neumann-P1) Metal orchestration: analytic Legendre p1..p4 phase LUT +
// half-resolution 4-order phase-importance-sampled gather + 4-level RGB screened-Helmholtz P1.
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror
#import "plume_internal.h"
#include <math.h>
#include <string.h>

#pragma GCC visibility push(hidden)

enum { R5Init, R5Gather, R5Setup, R5CoefDown, R5Smooth, R5Restrict, R5Prolong, R5PackOrd, R5PackFull, R5Count };
enum { R5Levels = 4, R5LMax = 256, R5LutW = 1024 };
typedef struct { simd_float4 dim, cDim, h, meta, albedo, skyRad, sunRad; } R5DiffUni;
static_assert(sizeof(R5DiffUni) == 112 && alignof(R5DiffUni) == 16 &&
              offsetof(R5DiffUni, dim) == 0 && offsetof(R5DiffUni, cDim) == 16 &&
              offsetof(R5DiffUni, h) == 32 && offsetof(R5DiffUni, meta) == 48 &&
              offsetof(R5DiffUni, albedo) == 64 && offsetof(R5DiffUni, skyRad) == 80 &&
              offsetof(R5DiffUni, sunRad) == 96,
              "R5DiffUni must match MSL R5DiffUni");

static id<MTLComputePipelineState> g_r5[R5Count];
typedef struct {
    id<MTLTexture> outOrd, lut;
    float lutDroplet, lutG, lutGBack, lutWBack, lutG1;
    bool lutValid;
} BsR5Slot;
static id<MTLTexture> g_sigL, g_ptsE1, g_e2, g_e3, g_e4, g_sky;
static id<MTLTexture> g_phi[R5Levels][2], g_rhs[R5Levels], g_coef[R5Levels];
static BsR5Slot g_r5Slots[BS_PLUME_MAX];
static unsigned g_r5Active = 0;

void bs_aether_r5_select_slot(unsigned slot) {
    g_r5Active = slot < BS_PLUME_MAX ? slot : 0u;
}

void bs_aether_r5_forget_slot(unsigned slot) {
    if (slot >= BS_PLUME_MAX) return;
    g_r5Slots[slot] = (BsR5Slot){0};
}

void bs_aether_r5_forget(void) {
    g_sigL = nil;
    g_ptsE1 = nil;
    g_e2 = nil;
    g_e3 = nil;
    g_e4 = nil;
    g_sky = nil;
    for (unsigned s = 0; s < BS_PLUME_MAX; ++s)
        g_r5Slots[s] = (BsR5Slot){0};
    for (int l = 0; l < R5Levels; ++l) {
        g_phi[l][0] = nil; g_phi[l][1] = nil;
        g_rhs[l] = nil; g_coef[l] = nil;
    }
}

NSString *bs_aether_r5_msl(void) {
    static const char k_msl[] = {
#embed "shaders/pathtrace_aether_r5.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

static bool r5_tex(id<MTLTexture> __strong *out, NSUInteger w, NSUInteger h, NSUInteger d, MTLPixelFormat fmt) {
    if (w < 1) w = 1;
    if (h < 1) h = 1;
    if (d < 1) d = 1;
    id<MTLTexture> t = *out;
    if (t && t.width == w && t.height == h && t.depth == d && t.pixelFormat == fmt) return true;
    MTLTextureDescriptor *td = [MTLTextureDescriptor new];
    td.textureType = MTLTextureType3D;
    td.width = w;
    td.height = h;
    td.depth = d;
    td.pixelFormat = fmt; td.storageMode = MTLStorageModePrivate;
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    *out = [bs_metal_device() newTextureWithDescriptor:td];
    return *out != nil;
}

#define R5_TEX(...) (id<MTLTexture> __unsafe_unretained const[]){ __VA_ARGS__ }, \
    (sizeof((id<MTLTexture> __unsafe_unretained const[]){ __VA_ARGS__ }) / sizeof(id<MTLTexture>))

static void r5_enc(id<MTLComputeCommandEncoder> ce, int k, NSUInteger w, NSUInteger h, NSUInteger d,
                   const void *b0, size_t l0, const void *b1, size_t l1,
                   id<MTLBuffer> b2buf, const void *b2, size_t l2,
                   id<MTLTexture> __unsafe_unretained const *ts, NSUInteger nts) {
    [ce setComputePipelineState:g_r5[k]];
    if (b0 && l0) [ce setBytes:b0 length:l0 atIndex:0];
    if (b1 && l1) [ce setBytes:b1 length:l1 atIndex:1];
    if (b2buf) [ce setBuffer:b2buf offset:0 atIndex:2];
    else if (b2 && l2) [ce setBytes:b2 length:l2 atIndex:2];
    for (NSUInteger i = 0; i < nts; ++i)
        [ce setTexture:ts[i] atIndex:i];
    [ce dispatchThreads:MTLSizeMake(w, h, d) threadsPerThreadgroup:MTLSizeMake(4, 4, 4)];
}

static double r5_draine_d(double u, double g, double a) {
    double d = fmax(1e-12, 1.0 + g * g - 2.0 * g * u);
    return ((1.0 - g * g) * (1.0 + a * u * u)) / (4.0 * (1.0 + a * (1.0 + 2.0 * g * g) / 3.0) * M_PI * d * sqrt(d));
}

static bool r5_ensure_lut(float dropletUm, float gIn, float gBackIn, float wBackIn,
                          float *outG1, char *err, size_t cap) {
    float wbF = (wBackIn > 0.0f) ? fminf(wBackIn, 1.0f) : 0.0f;
    float gbF = (wbF > 0.0f) ? fmaxf(-0.95f, fminf(0.0f, gBackIn)) : 0.0f;
    BsR5Slot *sl = &g_r5Slots[g_r5Active];
    if (sl->lut && sl->lutValid && fabsf(dropletUm - sl->lutDroplet) < 1e-4f &&
        fabsf(gIn - sl->lutG) < 1e-4f && fabsf(gbF - sl->lutGBack) < 1e-4f &&
        fabsf(wbF - sl->lutWBack) < 1e-4f) {
        *outG1 = sl->lutG1;
        return true;
    }
    double aL[R5LMax + 1] = {0};
    double wb = (double)wbF, gb = (double)gbF;
    if (dropletUm < 2.0f) {
        double g = fmax(-0.95, fmin(0.95, (double)gIn));
        for (int l = 0; l <= R5LMax; ++l)
            aL[l] = (wb > 0.0) ? ((1.0 - wb) * pow(g, l) + wb * pow(gb, l)) : pow(g, l);
    } else {
        double d = fmax(2.0, fmin(200.0, (double)dropletUm));
        double gh = fmax(0.05, fmin(0.992, exp(-0.0990567 / (d - 1.67154))));
        double gd = fmax(0.05, fmin(0.95, exp(-2.20679 / (d + 3.91029) - 0.428934)));
        double a  = fmax(0.05, fmin(42.0, exp(3.62489 - 8.29288 / (d + 5.52825))));
        double wd = fmax(0.0, fmin(0.95, exp(-0.599085 / (d - 0.641583) - 0.665888)));
        const int nq = 2048;
        double dL[R5LMax + 1] = {0};
        for (int k = 0; k < nq; ++k) {
            double u = -1.0 + 2.0 * (k + 0.5) / nq;
            double pv = r5_draine_d(u, gd, a) * 2.0 * M_PI * (2.0 / nq);
            double p0 = 1.0, p1 = u;
            dL[0] += pv * p0; dL[1] += pv * p1;
            for (int l = 2; l <= R5LMax; ++l) {
                double pl = ((2 * l - 1) * u * p1 - (l - 1) * p0) / l;
                dL[l] += pv * pl;
                p0 = p1;
                p1 = pl;
            }
        }
        for (int l = 0; l <= R5LMax; ++l) {
            double hgd = (1.0 - wd) * pow(gh, l) + wd * (dL[l] / fmax(dL[0], 1e-12));
            aL[l] = (wb > 0.0) ? ((1.0 - wb) * hgd + wb * pow(gb, l)) : hgd;
        }
    }
    float lut[R5LutW * 4];
    double a1 = aL[1], a1_2 = a1 * a1, a1_3 = a1_2 * a1, a1_4 = a1_2 * a1_2;
    for (int k = 0; k < R5LutW; ++k) {
        double u = -1.0 + 2.0 * (k + 0.5) / R5LutW;
        double p0 = 1.0, p1 = u;
        double s[4] = { 1.0 + 3.0 * a1 * p1, 1.0 + 3.0 * a1_2 * p1,
                        1.0 + 3.0 * a1_3 * p1, 1.0 + 3.0 * a1_4 * p1 };
        for (int l = 2; l <= R5LMax; ++l) {
            double pl = ((2 * l - 1) * u * p1 - (l - 1) * p0) / l;
            double al = aL[l], al2 = al * al;
            s[0] += (2 * l + 1) * al * pl; s[1] += (2 * l + 1) * al2 * pl;
            s[2] += (2 * l + 1) * al2 * al * pl; s[3] += (2 * l + 1) * al2 * al2 * pl;
            p0 = p1; p1 = pl;
        }
        for (int j = 0; j < 4; ++j)
            lut[4 * k + j] = (float)fmax(0.0, s[j] / (4.0 * M_PI));
    }
    if (!sl->lut) {
        MTLTextureDescriptor *td = [MTLTextureDescriptor new];
        td.textureType = MTLTextureType1D;
        td.width = R5LutW;
        td.pixelFormat = MTLPixelFormatRGBA32Float;
        td.storageMode = MTLStorageModeShared; td.usage = MTLTextureUsageShaderRead;
        sl->lut = [bs_metal_device() newTextureWithDescriptor:td];
        if (!sl->lut) { bs_err_set(err, cap, "AetherVol R5: phase LUT allocation failed"); return false; }
    }
    [sl->lut replaceRegion:MTLRegionMake1D(0, R5LutW) mipmapLevel:0 withBytes:lut bytesPerRow:R5LutW * 16];
    sl->lutDroplet = dropletUm;
    sl->lutG = gIn;
    sl->lutGBack = gbF;
    sl->lutWBack = wbF;
    sl->lutG1 = (float)aL[1];
    sl->lutValid = true;
    *outG1 = sl->lutG1;
    return true;
}

bool bs_aether_r5_init(id<MTLLibrary> lib, const BsFireBox *box, char *err, size_t cap) {
    static NSString *const names[R5Count] = {
        @"ae_r5_init", @"ae_r5_gather", @"ae_r5_setup", @"ae_r5_coef_down", @"ae_r5_smooth",
        @"ae_r5_restrict", @"ae_r5_prolong", @"ae_r5_pack_ord", @"ae_r5_pack_full"
    };
    if (!g_r5[R5PackFull] &&
        !bs_metal_archive_library_pipelines(lib, bs_plume_library_digest(), "aether-r5",
                                            names, R5Count, 0.0, g_r5, err, cap)) {
        return false;
    }
    NSUInteger lw = ((NSUInteger)box->grid.x + 1) >> 1;
    NSUInteger lh = ((NSUInteger)box->grid.y + 1) >> 1;
    NSUInteger ld = ((NSUInteger)box->grid.z + 1) >> 1;
    if (!r5_tex(&g_sigL, lw, lh, ld, MTLPixelFormatRGBA16Float) ||
        !r5_tex(&g_ptsE1, lw, lh, ld, MTLPixelFormatRGBA16Float) ||
        !r5_tex(&g_e2, lw, lh, ld, MTLPixelFormatR16Float) ||
        !r5_tex(&g_e3, lw, lh, ld, MTLPixelFormatR16Float) ||
        !r5_tex(&g_e4, lw, lh, ld, MTLPixelFormatR16Float) ||
        !r5_tex(&g_sky, lw, lh, ld, MTLPixelFormatR16Float) ||
        !r5_tex(&g_r5Slots[g_r5Active].outOrd, lw, lh, ld, MTLPixelFormatRGBA16Float)) goto oom;
    NSUInteger cw = lw, ch = lh, cd = ld;
    for (int l = 0; l < R5Levels; ++l) {
        if (!r5_tex(&g_phi[l][0], cw, ch, cd, MTLPixelFormatRGBA16Float) ||
            !r5_tex(&g_phi[l][1], cw, ch, cd, MTLPixelFormatRGBA16Float) ||
            !r5_tex(&g_rhs[l], cw, ch, cd, MTLPixelFormatRGBA16Float) ||
            !r5_tex(&g_coef[l], cw, ch, cd, MTLPixelFormatRGBA16Float)) goto oom;
        cw = (cw + 1) >> 1;
        ch = (ch + 1) >> 1;
        cd = (cd + 1) >> 1;
    }
    return true;
oom:
    bs_aether_r5_forget();
    bs_err_set(err, cap, "AetherVol R5: 3D texture allocation failed");
    return false;
}

bool bs_aether_r5_solve(id<MTLCommandBuffer> cb, const BsAetherR5Spec *sp, char *err, size_t cap) {
    const BsFireBox *box = sp->box;
    BsAetherUni *au = sp->au;
    simd_float3 w0p = simd_clamp(au->albedo.xyz, simd_make_float3(0,0,0), simd_make_float3(0.999f,0.999f,0.999f));
    bool steamOnly = ((unsigned)au->mode.y & BsPlumeSteamOnly) != 0u;
    if (au->ext.meta.x <= 0.5f && steamOnly && w0p.x + w0p.y + w0p.z < 1e-4f)
        w0p = simd_make_float3(0.92f, 0.93f, 0.95f);
    float dEff = au->optics.x;
    if (dEff < 2.0f && steamOnly && au->ext.look2.z > 0.0f && !(au->ext.look2.y > 0.0f) &&
        (0.2126f * w0p.x + 0.7152f * w0p.y + 0.0722f * w0p.z) >= 0.5f)
        dEff = 5.0f;
    float g1 = 0.0f;
    if (!r5_ensure_lut(dEff, au->albedo.w, au->ext.look2.x, au->ext.look2.y, &g1, err, cap)) return false;
    au->skyRad.w = g1;
    id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb, "AetherVol R5", err, cap);
    if (!ce) return false;
    if (sp->shadow) bs_plume_shadow_bind(cb, ce, sp->shadow, sp->objects);
    NSUInteger lw = g_sigL.width, lh = g_sigL.height, ld = g_sigL.depth;
    r5_enc(ce, R5Init, lw, lh, ld, box, sizeof(*box), au, sizeof(*au), sp->lights, NULL, 0,
           R5_TEX(sp->dMip, sp->shape, g_sigL, g_ptsE1));
    int k2 = 2, k3 = 3, k4 = 4;
    r5_enc(ce, R5Gather, lw, lh, ld, box, sizeof(*box), au, sizeof(*au), nil, &k2, 4, R5_TEX(g_sigL, g_sigL, g_e2));
    r5_enc(ce, R5Gather, lw, lh, ld, box, sizeof(*box), au, sizeof(*au), nil, &k3, 4, R5_TEX(g_sigL, g_e2, g_e3));
    r5_enc(ce, R5Gather, lw, lh, ld, box, sizeof(*box), au, sizeof(*au), nil, &k4, 4, R5_TEX(g_sigL, g_e3, g_e4));
    r5_enc(ce, R5Setup, lw, lh, ld, box, sizeof(*box), au, sizeof(*au), nil, NULL, 0,
           R5_TEX(g_sigL, g_e4, g_ptsE1, g_coef[0], g_rhs[0], g_phi[0][0], g_sky));
    for (int l = 1; l < R5Levels; ++l) {
        r5_enc(ce, R5CoefDown, g_coef[l].width, g_coef[l].height, g_coef[l].depth,
               NULL, 0, NULL, 0, nil, NULL, 0, R5_TEX(g_coef[l - 1], g_coef[l]));
    }
    simd_float3 w0 = simd_clamp(au->albedo.xyz, simd_make_float3(0,0,0), simd_make_float3(0.999f,0.999f,0.999f));
    if (au->ext.meta.x <= 0.5f && ((unsigned)au->mode.y & BsPlumeSteamOnly) != 0u && w0.x + w0.y + w0.z < 1e-4f)
        w0 = simd_make_float3(0.92f, 0.93f, 0.95f);
    // meta = (omega, g1, coupled, level); meta.z stays 0 here (coupled mode uses 1),
    // and coarse levels (meta.w > 0) solve signed defect corrections.
    R5DiffUni du0 = { simd_make_float4(0), simd_make_float4(0), simd_make_float4(0),
                      simd_make_float4(0.80f, g1, 0, 0), simd_make_float4(w0, 0), au->skyRad, au->sunRad };
    for (int vc = 0; vc < 2; ++vc) {
        for (int l = 0; l < R5Levels - 1; ++l) {
            R5DiffUni du = du0;
            du.dim = simd_make_float4(g_coef[l].width, g_coef[l].height, g_coef[l].depth, 0);
            du.cDim = simd_make_float4(g_coef[l+1].width, g_coef[l+1].height, g_coef[l+1].depth, 0);
            du.h = simd_make_float4(box->span.x / du.dim.x, box->span.y / du.dim.y, box->span.z / du.dim.z, 0);
            du.meta.w = (float)l;
            for (int s = 0; s < 2; ++s)
                r5_enc(ce, R5Smooth, du.dim.x, du.dim.y, du.dim.z, &du, sizeof(du), NULL, 0, nil, NULL, 0,
                       R5_TEX(g_phi[l][s&1], g_rhs[l], g_coef[l], g_phi[l][1-(s&1)]));
            r5_enc(ce, R5Restrict, du.cDim.x, du.cDim.y, du.cDim.z, &du, sizeof(du), NULL, 0, nil, NULL, 0,
                   R5_TEX(g_phi[l][0], g_rhs[l], g_coef[l], g_rhs[l+1], g_phi[l+1][0]));
        }
        int c = R5Levels - 1;
        R5DiffUni duc = du0;
        duc.dim = simd_make_float4(g_coef[c].width, g_coef[c].height, g_coef[c].depth, 0);
        duc.h = simd_make_float4(box->span.x / duc.dim.x, box->span.y / duc.dim.y, box->span.z / duc.dim.z, 0);
        duc.meta.w = (float)c;
        for (int s = 0; s < 14; ++s)
            r5_enc(ce, R5Smooth, duc.dim.x, duc.dim.y, duc.dim.z, &duc, sizeof(duc), NULL, 0, nil, NULL, 0,
                   R5_TEX(g_phi[c][s&1], g_rhs[c], g_coef[c], g_phi[c][1-(s&1)]));
        for (int l = R5Levels - 2; l >= 0; --l) {
            R5DiffUni du = du0;
            du.dim = simd_make_float4(g_coef[l].width, g_coef[l].height, g_coef[l].depth, 0);
            du.h = simd_make_float4(box->span.x / du.dim.x, box->span.y / du.dim.y, box->span.z / du.dim.z, 0);
            du.meta.w = (float)l;
            r5_enc(ce, R5Prolong, du.dim.x, du.dim.y, du.dim.z, &du, sizeof(du), NULL, 0, nil, NULL, 0,
                   R5_TEX(g_phi[l+1][0], g_phi[l][0], g_coef[l], g_phi[l][1]));
            for (int s = 1; s <= 3; ++s)
                r5_enc(ce, R5Smooth, du.dim.x, du.dim.y, du.dim.z, &du, sizeof(du), NULL, 0, nil, NULL, 0,
                       R5_TEX(g_phi[l][s&1], g_rhs[l], g_coef[l], g_phi[l][1-(s&1)]));
        }
    }
    r5_enc(ce, R5PackOrd, lw, lh, ld, NULL, 0, NULL, 0, nil, NULL, 0, R5_TEX(g_sigL, g_e2, g_e3, g_e4, g_r5Slots[g_r5Active].outOrd));
    NSUInteger fw = (NSUInteger)box->grid.x, fh = (NSUInteger)box->grid.y, fd = (NSUInteger)box->grid.z;
    r5_enc(ce, R5PackFull, fw, fh, fd, box, sizeof(*box), au, sizeof(*au), nil, NULL, 0,
           R5_TEX(g_sigL, g_phi[0][0], g_ptsE1, g_sky, sp->bodyA, sp->bodyB, sp->scatter, sp->outDir));
    [ce endEncoding];
    return true;
}

void bs_aether_r5_get_textures(id<MTLTexture> __strong *outOrd, id<MTLTexture> __strong *outLut) {
    if (outOrd) *outOrd = g_r5Slots[g_r5Active].outOrd;
    if (outLut) *outLut = g_r5Slots[g_r5Active].lut;
}

#pragma GCC visibility pop