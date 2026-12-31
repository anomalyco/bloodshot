// AetherVol-X R5 (Neumann-P1): 4 phase-importance-sampled directional scattering orders
// + half-resolution RGB screened-Helmholtz P1 multigrid closure
// for orders 5..inf (harmonic face conductances, Marshak escape boundaries, zero wall leakage).

struct R5DiffUni { float4 dim, cDim, h, meta, albedo, skyRad, sunRad; };
static_assert(sizeof(R5DiffUni) == 112 && alignof(R5DiffUni) == 16 &&
              __builtin_offsetof(R5DiffUni, dim) == 0 && __builtin_offsetof(R5DiffUni, cDim) == 16 &&
              __builtin_offsetof(R5DiffUni, h) == 32 && __builtin_offsetof(R5DiffUni, meta) == 48 &&
              __builtin_offsetof(R5DiffUni, albedo) == 64 && __builtin_offsetof(R5DiffUni, skyRad) == 80 &&
              __builtin_offsetof(R5DiffUni, sunRad) == 96, "R5DiffUni ABI");

inline void r5_hgd(float d_um, thread float &gh, thread float &gd, thread float &a, thread float &wd) {
    float d = clamp(d_um, 2.0f, 200.0f);
    gh = clamp(exp(-0.0990567f / (d - 1.67154f)), 0.05f, 0.992f);
    gd = clamp(exp(-2.20679f / (d + 3.91029f) - 0.428934f), 0.05f, 0.95f);
    a  = clamp(exp(3.62489f - 8.29288f / (d + 5.52825f)), 0.05f, 42.0f);
    wd = clamp(exp(-0.599085f / (d - 0.641583f) - 0.665888f), 0.0f, 0.95f);
}
inline float r5_samp_hg(float xi, float g) {
    if (abs(g) < 1e-3f) return 2.0f * xi - 1.0f;
    float s = (1.0f - g*g) / (1.0f - g + 2.0f*g*xi);
    return clamp((1.0f + g*g - s*s) / (2.0f*g), -1.0f, 1.0f);
}
inline float r5_samp_dr(float xi, float g, float a) {
    xi = clamp(xi, 1e-5f, 1.0f - 1e-5f);
    float g2=g*g, g3=g*g2, g4=g2*g2, g6=g2*g4, pg=(1.0f+g2)*(1.0f+g2);
    float T1a=-a+a*g4, T1a3=T1a*T1a*T1a;
    float T2=-1296.0f*(-1.0f+g2)*(a-a*g2)*T1a*(4.0f*g2+a*pg);
    float T3=3.0f*g2*(1.0f+g*(-1.0f+2.0f*xi))+a*(2.0f+g2+g3*(1.0f+2.0f*g2)*(-1.0f+2.0f*xi));
    float T4a=432.0f*T1a3+T2+432.0f*(a-a*g2)*T3*T3, T4b=-144.0f*a*g2+288.0f*a*g4-144.0f*a*g6;
    float T4=T4a+sqrt(max(0.0f,-4.0f*T4b*T4b*T4b+T4a*T4a));
    float T4p3=copysign(powr(max(abs(T4),1e-20f),1.0f/3.0f),T4);
    if (abs(T4p3)<1e-10f) return r5_samp_hg(xi,g);
    const float c2=1.25992105f;
    float T6=(2.0f*T1a+(48.0f*c2*(-(a*g2)+2.0f*a*g4-a*g6))/T4p3+T4p3/(3.0f*c2))/(a-a*g2);
    float sT5=sqrt(max(1e-6f,6.0f*(1.0f+g2)+T6));
    float r=-0.5f*sT5+0.5f*sqrt(max(0.0f,6.0f*(1.0f+g2)-(8.0f*T3)/(a*(-1.0f+g2)*sT5)-T6));
    float mu=(1.0f+g2-r*r)/(2.0f*g);
    return ((as_type<uint>(mu) & 0x7f800000u) != 0x7f800000u) ? clamp(mu, -1.0f, 1.0f) : r5_samp_hg(xi, g);
}

inline float r5_sig_tau(Grid sigL, float3 uv0, float3 duv, float ds0, float maxD, float shadowDens = 1.0f) {
    float t = 0.0f, ds = ds0, tau = 0.0f;
    for (int k = 0; k < 32 && t < maxD && tau < 28.0f; ++k) {
        float st = min(ds, maxD - t);
        float3 uv = uv0 + duv * (t + 0.5f * st);
        if (any(uv < 0.0f) || any(uv > 1.0f)) break;
        float4 v = float4(sigL.sample(ae_zero, uv, level(0.0f)));
        if (v.z > 0.5f) return 36.0f;
        tau += (v.x * shadowDens) * st;
        t += st; ds *= 1.12f;
    }
    return tau;
}

kernel void ae_r5_init(constant FireBox &s [[buffer(0)]], constant AetherUni &au [[buffer(1)]],
                       device const CoalLight *lights [[buffer(2)]],
                       device const Object *obj [[buffer(3)]],
                       metal::raytracing::instance_acceleration_structure shadowTree [[buffer(4)]],
                       constant uint4 &shadowMeta [[buffer(5)]],
                       device const MapBank &bank [[buffer(6)]],
                       constant uint *lightObj [[buffer(7)]],
                       device const Vertex *vertices [[buffer(8)]],
                       device const uint *indices [[buffer(9)]],
                       Grid dMip [[texture(0)]], Skin shape [[texture(1)]],
                       Output sigL [[texture(2)]], Output ptsE1 [[texture(3)]],
                       uint3 i [[thread_position_in_grid]]) {
    uint3 ld = uint3(sigL.get_width(), sigL.get_height(), sigL.get_depth());
    if (any(i >= ld)) return;
    float3 uv = (float3(i) + 0.5f) / float3(ld);
    float3 wp = s.lo.xyz + uv * s.span.xyz;
    uint3 fd = uint3(dMip.get_width(), dMip.get_height(), dMip.get_depth());
    float sig = 0.0f, solid = 0.0f;
    for (uint z=0;z<2;z++)
    for (uint y=0;y<2;y++)
    for (uint x=0;x<2;x++) {
        uint3 q = min(i*2u + uint3(x,y,z), fd - 1u);
        sig += float(dMip.read(q).x);
        if (shape.read(q).x > 0.99f) solid += 1.0f;
    }
    sig *= 0.125f;
    if (solid >= 6.0f) {
        sigL.write(half4(0.0h, 0.0h, 1.0h, 0.0h), i);
        ptsE1.write(half4(0.0h), i);
        return;
    }
    if (sig < 1e-4f) {
        sigL.write(half4(0.0h), i);
        ptsE1.write(half4(0.0h), i);
        return;
    }
    float maxD = length(s.span.xyz);
    float trS = 0.0f;
    if (au.sunDir.w > 0.5f) {
        float3 sd = normalize(au.sunDir.xyz);
        if (!ae_shadow_occluded(shadowTree, obj, shadowMeta, vertices, indices, wp, sd, INFINITY, 0u))
            trS = exp(-ae_cone_tau(dMip, s, wp, sd, maxD));
    }
    float3 w0 = clamp(au.albedo.rgb, float3(0.0f), float3(0.999f));
    if (au.ext.meta.x <= 0.5f && (uint(au.mode.y) & 32u) != 0u && dot(w0, float3(1.0f)) < 1e-4f) w0 = float3(0.92f, 0.93f, 0.95f);
    float cell = s.span.y / s.grid.y;
    float3 pE = float3(0.0f);
    for (uint j = 0; j < 8u; j++) {
        FireLight q = s.lights[j];
        if (q.center.w == 0.0f) break;
        float3 dl = q.center.xyz - wp;
        float d2 = dot(dl, dl), dist = sqrt(max(d2, 1e-6f));
        float3 ldir = dl / dist;
        float area = q.center.w;
        float beam = plume_lamp_beam(q, obj[lightObj[j]], -ldir, bank);
        if (beam <= 0.0f) continue;
        float soft = max(abs(area), cell * cell * 4.0f);
        float gain = (area < 0.0f) ? (beam / (d2 + soft)) : (area * beam / (d2 + soft));
        uint ign = ((j < 4u ? shadowMeta.y : shadowMeta.z) >> ((j & 3u) * 8u)) & 255u;
        if (ae_shadow_occluded(shadowTree, obj, shadowMeta, vertices, indices, wp, ldir, dist, ign)) continue;
        pE += q.flux.xyz * (gain * exp(-ae_cone_tau(dMip, s, wp, ldir, dist)) * w0);
    }
    float fsScale = au.ext.look3.w;
    if ((uint(au.mode.y) & 32u) == 0u && fsScale > 0.0f && (s.power.x + s.power.y + s.power.z) > 1e-4f) {
        uint3 sz = uint3(s.grid.xyz) / 4u, tiles = (sz + 5u) / 6u;
        uint begin = sz.x * sz.y * sz.z;
        float soft2 = max(cell * cell * 18.0f, 0.004f * maxD * maxD);
        float fsTight = au.ext.look4.x;
        float coalCap = (fsTight == 1.0f) ? 56.0f : min(56.0f / fsTight, 120.0f);
        for (uint j = 0; j < tiles.x * tiles.y * tiles.z; j++) {
            CoalLight src = lights[begin + j];
            if (src.power.w < 1e-5f) continue;
            float3 dl = src.center.xyz - wp;
            float d2 = dot(dl, dl), dist = sqrt(max(d2, 1e-6f));
            // Internal firelight uses fire_scatter_tightness alone, decoupled from external shadow_density.
            float tauC = ae_cone_tau(dMip, s, wp, dl / dist, dist, coalCap, false, false);
            if (fsTight != 1.0f) tauC *= fsTight;
            float trC = exp(-tauC);
            if (fsScale != 1.0f) trC *= fsScale;
            pE += src.power.xyz * (w0 * trC / (d2 + src.center.w + soft2));
        }
    }
    sigL.write(half4(half(min(sig, 60000.0f)), half(trS), 0.0h, 1.0h), i);
    float invEm = ((uint(au.mode.y) & 32u) == 0u && s.sky.w > 1.0f) ? (1.0f / s.sky.w) : 1.0f;
    ptsE1.write(half4(half3(min(pE * invEm, float3(60000.0f))), 1.0h), i);
}

kernel void ae_r5_gather(constant FireBox &s [[buffer(0)]], constant AetherUni &au [[buffer(1)]],
                         constant int &orderK [[buffer(2)]],
                         Grid sigL [[texture(0)]], Grid prevE [[texture(1)]], Output outE [[texture(2)]],
                         uint3 i [[thread_position_in_grid]]) {
    uint3 ld = uint3(sigL.get_width(), sigL.get_height(), sigL.get_depth());
    if (any(i >= ld)) return;
    float4 c = float4(sigL.read(i));
    if (c.w < 0.5f || c.z > 0.5f || au.sunDir.w < 0.5f) { outE.write(half4(0.0h), i); return; }
    float3 uv = (float3(i) + 0.5f) / float3(ld);
    float3 invSpan = 1.0f / s.span.xyz;
    float3 h = s.span.xyz / float3(ld);
    float hMin = min(h.x, min(h.y, h.z)), maxD = length(s.span.xyz);
    float3 kSun = -normalize(au.sunDir.xyz);
    float3 ref = abs(kSun.y) < 0.95f ? float3(0,1,0) : float3(1,0,0);
    float3 tx = normalize(cross(ref, kSun)), ty = cross(kSun, tx);
    float g1 = clamp(au.skyRad.w, -0.95f, 0.98f);
    float wb = (orderK == 2 && au.ext.look2.y > 0.0f) ? clamp(au.ext.look2.y, 0.0f, 1.0f) : 0.0f;
    float gb = (wb > 0.0f) ? clamp(au.ext.look2.x, -0.95f, 0.0f) : 0.0f;
    float d_um = au.optics.x;
    if (orderK == 2 && d_um < 2.0f && (uint(au.mode.y) & 32u) != 0u && au.ext.look2.z > 0.0f && wb == 0.0f) {
        float3 w0p = clamp(au.albedo.rgb, float3(0.0f), float3(0.999f));
        if (au.ext.meta.x <= 0.5f && dot(w0p, float3(1.0f)) < 1e-4f) w0p = float3(0.92f, 0.93f, 0.95f);
        if (dot(w0p, float3(0.2126f, 0.7152f, 0.0722f)) >= 0.5f) d_um = 5.0f;
    }
    float gh=0, gd=0, a=0, wd=0;
    bool useHgd = (orderK == 2 && d_um >= 2.0f);
    if (useHgd) r5_hgd(d_um, gh, gd, a, wd);
    float g = max(g1, 0.f);
    float gCone = (orderK == 2) ? clamp(au.albedo.w, -0.95f, 0.95f) : g * g * (orderK == 4 ? g : 1.f);
    uint seed = (i.x * 73856093u ^ i.y * 19349663u ^ i.z * 83492791u ^ uint(orderK * 99991)) | 1u;
    float u1o = float((seed * 2654435761u) >> 8u) * 0x1p-24f;
    float u2o = float(((seed ^ 0x517cc1b7u) * 2246822519u) >> 8u) * 0x1p-24f;
    const int M = 10;
    float acc = 0.0f;
    for (int m = 0; m < M; ++m) {
        float xi1 = (float(m) + fract(u1o + 0.618033989f * float(m))) / float(M);
        float xi2 = fract(u2o + 0.754877666f * float(m));
        float xi3 = fract(u1o * 0.5f + 0.569840291f * float(m));
        float mu;
        if (wb > 0.0f && xi3 < wb) {
            mu = r5_samp_hg(xi1, gb);
        } else if (useHgd) {
            float xh = (wb > 0.0f) ? ((xi3 - wb) / max(1.0f - wb, 1e-6f)) : xi3;
            mu = (xh < wd) ? r5_samp_dr(xi1, gd, a) : r5_samp_hg(xi1, gh);
        } else {
            mu = r5_samp_hg(xi1, gCone);
        }
        float st = sqrt(max(0.0f, 1.0f - mu*mu)), phi = 6.2831853f * xi2;
        float cp, sp = sincos(phi, cp);
        float3 march = -normalize(tx*(st*cp) + ty*(st*sp) + kSun*mu);
        float3 duv = march * invSpan;
        float t = hMin * 0.45f, ds = hMin * 0.85f, T = 1.0f, rad = 0.0f;
        for (int k = 0; k < 18 && t < maxD && T > 0.003f; ++k) {
            float3 quv = uv + duv * (t + 0.5f * ds);
            if (any(quv < 0.0f) || any(quv > 1.0f)) break;
            float4 qv = float4(sigL.sample(ae_zero, quv, level(0.0f)));
            if (qv.z > 0.5f) break;
            if (qv.x > 1e-4f) {
                float tr = exp(-qv.x * ds);
                float pe = (orderK == 2) ? qv.y : float(prevE.sample(ae_zero, quv, level(0.0f)).x);
                rad += T * (1.0f - tr) * pe;
                T *= tr;
            }
            t += ds; ds *= 1.20f;
        }
        acc += rad;
    }
    outE.write(half4(half(acc * (1.0f / float(M))), 0.0h, 0.0h, 0.0h), i);
}

kernel void ae_r5_setup(constant FireBox &s [[buffer(0)]], constant AetherUni &au [[buffer(1)]],
                        Grid sigL [[texture(0)]], Grid e4T [[texture(1)]], Grid ptsE1 [[texture(2)]],
                        Output coef [[texture(3)]], Output rhs [[texture(4)]], Output phi [[texture(5)]],
                        Output skyOut [[texture(6)]], uint3 i [[thread_position_in_grid]]) {
    uint3 d = uint3(sigL.get_width(), sigL.get_height(), sigL.get_depth());
    if (any(i >= d)) return;
    float4 c = float4(sigL.read(i));
    if (c.z > 0.5f || c.w < 0.5f) {
        coef.write(half4(0.0h, 0.0h, half(c.z), 0.0h), i);
        rhs.write(half4(0.0h), i);
        phi.write(half4(0.0h), i);
        skyOut.write(half4(1.0h), i);
        return;
    }
    float3 uv = (float3(i) + 0.5f) / float3(d);
    float3 invSpan = 1.0f / s.span.xyz;
    float3 h = s.span.xyz / float3(d);
    float hMin = min(h.x, min(h.y, h.z)), ds0 = hMin * 0.75f, maxD = length(s.span.xyz);
    uint seed = (i.x * 73856093u ^ i.y * 19349663u ^ i.z * 83492791u) | 1u;
    float uo = float((seed * 2654435761u) >> 8u) * 0x1p-24f;
    float openSky = 0.0f;
    for (int m = 0; m < 8; ++m) {
        float y = 1.0f - (float(m) + 0.5f) * 0.25f;
        float r = sqrt(max(0.0f, 1.0f - y*y)), th = 2.39996323f * float(m) + uo * 6.283185f;
        float cth, sth = sincos(th, cth);
        openSky += exp(-r5_sig_tau(sigL, uv, float3(cth*r, y, sth*r) * invSpan, ds0, maxD, au.ext.look1.w));
    }
    openSky *= 0.125f;
    float3 w0 = clamp(au.albedo.rgb, float3(0.0f), float3(0.999f));
    if (au.ext.meta.x <= 0.5f && (uint(au.mode.y) & 32u) != 0u && dot(w0, float3(1.0f)) < 1e-4f) w0 = float3(0.92f, 0.93f, 0.95f);
    float wM = max(w0.x, max(w0.y, w0.z)), g1 = clamp(au.skyRad.w, -0.95f, 0.98f);
    float sig = c.x, sig_tr = max(sig * (1.0f - wM * g1), 1e-4f);
    float D = min(1.0f / (3.0f * sig_tr), 1.5f * hMin);
    float e4 = float(e4T.read(i).x);
    float3 w2 = w0*w0, w4 = w2*w2;
    float3 pE = float3(ptsE1.read(i).rgb);
    float3 amb = 0.5f * (au.skyRad.rgb + au.gndRad.rgb);
    // Exact source: sun order 4 + point lights order 1 + sky/ground order 1!
    // Historical, uncoupled steam footage only; coupled uses ae_coupled_setup.
    float ptDiffK = ((uint(au.mode.y) & 32u) != 0u) ? 0.06f : 1.0f;
    float invEm = ((uint(au.mode.y) & 32u) == 0u && s.sky.w > 1.0f) ? (1.0f / s.sky.w) : 1.0f;
    float3 src = (sig * w4) * (au.sunRad.rgb * invEm) * e4 + (sig * ptDiffK) * pE + (sig * w0) * (amb * invEm) * (12.5663706f * openSky);
    coef.write(half4(half(min(sig, 60000.0f)), half(min(D, 60000.0f)), 0.0h, 1.0h), i);
    rhs.write(half4(half3(min(src, float3(60000.0f))), 0.0h), i);
    phi.write(half4(0.0h), i);
    skyOut.write(half4(half(openSky), 0.0h, 0.0h, 1.0h), i);
}

kernel void ae_r5_coef_down(Grid fine [[texture(0)]], Output coarse [[texture(1)]], uint3 i [[thread_position_in_grid]]) {
    uint3 cd = uint3(coarse.get_width(), coarse.get_height(), coarse.get_depth());
    if (any(i >= cd)) return;
    uint3 fd = uint3(fine.get_width(), fine.get_height(), fine.get_depth());
    float sSig=0, sInvD=0, cnt=0, walls=0;
    for (uint z=0;z<2;z++)
    for (uint y=0;y<2;y++)
    for (uint x=0;x<2;x++) {
        float4 c = float4(fine.read(min(i*2u + uint3(x,y,z), fd - 1u)));
        if (c.z > 0.5f) { walls += 1.0f; continue; }
        if (c.w > 0.5f) {
            sSig += c.x;
            sInvD += 1.0f / max(c.y, 1e-6f);
            cnt += 1.0f;
        }
    }
    if (walls >= 4.0f) { coarse.write(half4(0.0h, 0.0h, 1.0h, 0.0h), i); return; }
    if (cnt < 0.5f)    { coarse.write(half4(0.0h), i); return; }
    coarse.write(half4(half(min(sSig*0.125f, 60000.0f)), half(min(cnt/max(sInvD,1e-6f), 60000.0f)), 0.0h, 1.0h), i);
}

inline void r5_face(Grid phi, Grid coef, int3 q, int3 d, float Di, float invH, float invH2, thread float &diag, thread float3 &nb) {
    if (any(q < 0) || any(q >= d)) { diag += 0.5f * invH; return; }
    float4 cj = float4(coef.read(uint3(q)));
    if (cj.z > 1.5f) { diag += 0.5f * invH; return; } // Coupled black boundary, no cross-wall flux.
    if (cj.z > 0.5f) return; // Legacy reflecting obstacle.
    if (cj.w < 0.5f) { diag += 0.5f * invH; return; } // Marshak vacuum escape BC!
    float a = (2.0f * Di * cj.y / max(Di + cj.y, 1e-7f)) * invH2;
    diag += a; nb += a * float3(phi.read(uint3(q)).rgb);
}

kernel void ae_r5_smooth(constant R5DiffUni &du [[buffer(0)]], Grid phi [[texture(0)]], Grid rhs [[texture(1)]],
                         Grid coef [[texture(2)]], Output dst [[texture(3)]], uint3 i [[thread_position_in_grid]]) {
    int3 d = int3(du.dim.xyz);
    if (any(int3(i) >= d)) return;
    float4 ci = float4(coef.read(i));
    if (ci.w < 0.5f) { dst.write(half4(0.0h), i); return; }
    float3 sigA = du.meta.z>0 ? max(0.f,ci.x+ci.z*du.albedo.rgb) : ci.x * max(1.0f - du.albedo.rgb, float3(0.0f));
    float3 invH = 1.0f / du.h.xyz, invH2 = invH * invH;
    float diag = 0.0f;
    float3 nb = 0.0f;
    int3 ii = int3(i);
    r5_face(phi, coef, ii+int3(-1,0,0), d, ci.y, invH.x, invH2.x, diag, nb);
    r5_face(phi, coef, ii+int3( 1,0,0), d, ci.y, invH.x, invH2.x, diag, nb);
    r5_face(phi, coef, ii+int3(0,-1,0), d, ci.y, invH.y, invH2.y, diag, nb);
    r5_face(phi, coef, ii+int3(0, 1,0), d, ci.y, invH.y, invH2.y, diag, nb);
    r5_face(phi, coef, ii+int3(0,0,-1), d, ci.y, invH.z, invH2.z, diag, nb);
    r5_face(phi, coef, ii+int3(0,0, 1), d, ci.y, invH.z, invH2.z, diag, nb);
    float3 jac = (float3(rhs.read(i).rgb) + nb) / max(sigA + diag, float3(1e-7f));
    if (du.meta.z>0) {
        // Coupled mode: coarse levels solve the signed defect equation.
        float3 res=mix(float3(phi.read(i).rgb),jac,du.meta.x);
        dst.write(half4(float4(clamp(res,-65000.f,65000.f),1)),i);
        return;
    }
    // Uncoupled R5: meta.w > 0 marks coarse levels solving signed defect corrections.
    float lo = (du.meta.w > 0.5f) ? -60000.0f : 0.0f;
    float3 res = clamp(mix(float3(phi.read(i).rgb), jac, du.meta.x), float3(lo), float3(60000.0f));
    dst.write(half4(half3(res), 0.0h), i);
}

kernel void ae_r5_restrict(constant R5DiffUni &du [[buffer(0)]], Grid phi [[texture(0)]], Grid rhs [[texture(1)]],
                           Grid coef [[texture(2)]], Output cRhs [[texture(3)]], Output cPhi [[texture(4)]],
                           uint3 i [[thread_position_in_grid]]) {
    uint3 cd = uint3(du.cDim.xyz);
    if (any(i >= cd)) return;
    int3 fd = int3(du.dim.xyz);
    float3 invH = 1.0f / du.h.xyz, invH2 = invH * invH;
    float3 acc = 0.0f;
    for (uint z=0;z<2;z++)
    for (uint y=0;y<2;y++)
    for (uint x=0;x<2;x++) {
        uint3 q = i*2u + uint3(x,y,z);
        if (any(int3(q) >= fd)) continue;
        float4 ci = float4(coef.read(q));
        if (ci.w < 0.5f) continue;
        float3 sigA = du.meta.z>0 ? max(0.f,ci.x+ci.z*du.albedo.rgb) : ci.x * max(1.0f - du.albedo.rgb, float3(0.0f));
        float diag = 0.0f;
        float3 nb = 0.0f;
        int3 qi = int3(q);
        r5_face(phi, coef, qi+int3(-1,0,0), fd, ci.y, invH.x, invH2.x, diag, nb);
        r5_face(phi, coef, qi+int3( 1,0,0), fd, ci.y, invH.x, invH2.x, diag, nb);
        r5_face(phi, coef, qi+int3(0,-1,0), fd, ci.y, invH.y, invH2.y, diag, nb);
        r5_face(phi, coef, qi+int3(0, 1,0), fd, ci.y, invH.y, invH2.y, diag, nb);
        r5_face(phi, coef, qi+int3(0,0,-1), fd, ci.y, invH.z, invH2.z, diag, nb);
        r5_face(phi, coef, qi+int3(0,0, 1), fd, ci.y, invH.z, invH2.z, diag, nb);
        acc += float3(rhs.read(q).rgb) - ((sigA + diag) * float3(phi.read(q).rgb) - nb);
    }
    cRhs.write(half4(half3(clamp(acc * 0.125f, float3(-60000.0f), float3(60000.0f))), 0.0h), i);
    cPhi.write(half4(0.0h), i);
}

kernel void ae_r5_prolong(constant R5DiffUni &du [[buffer(0)]], Grid cPhi [[texture(0)]], Grid fPhi [[texture(1)]],
                          Grid coef [[texture(2)]], Output dst [[texture(3)]], uint3 i [[thread_position_in_grid]]) {
    uint3 fd = uint3(du.dim.xyz);
    if (any(i >= fd)) return;
    if (coef.read(i).w < 0.5f) { dst.write(half4(0.0h), i); return; }
    float3 uv = (float3(i) + 0.5f) / float3(fd);
    if (du.meta.z>0) {
        float3 v=float3(fPhi.read(i).rgb);
        if (cPhi.read(i/2u).a>0) v+=float3(cPhi.sample(ae_lin,uv,level(0.f)).rgb);
        dst.write(half4(float4(clamp(v,-65000.f,65000.f),1)),i);
        return;
    }
    float lo = (du.meta.w > 0.5f) ? -60000.0f : 0.0f;
    float3 v = clamp(float3(fPhi.read(i).rgb) + float3(cPhi.sample(ae_lin, uv, level(0.0f)).rgb), float3(lo), float3(60000.0f));
    dst.write(half4(half3(v), 0.0h), i);
}

kernel void ae_r5_pack_ord(Grid sigL [[texture(0)]], Grid e2T [[texture(1)]], Grid e3T [[texture(2)]],
                           Grid e4T [[texture(3)]], Output outOrd [[texture(4)]], uint3 i [[thread_position_in_grid]]) {
    uint3 d = uint3(outOrd.get_width(), outOrd.get_height(), outOrd.get_depth());
    if (any(i >= d)) return;
    float4 c = float4(sigL.read(i));
    if (c.w < 0.5f) { outOrd.write(half4(0.0h), i); return; }
    outOrd.write(half4(half(c.y), e2T.read(i).x, e3T.read(i).x, e4T.read(i).x), i);
}

kernel void ae_r5_pack_full(constant FireBox &s [[buffer(0)]], constant AetherUni &au [[buffer(1)]],
                            Grid sigL [[texture(0)]], Grid phi [[texture(1)]], Grid ptsE1 [[texture(2)]],
                            Grid skyT [[texture(3)]], Grid body0 [[texture(4)]], Grid body1 [[texture(5)]],
                            Output outSoot [[texture(6)]], Output outDir [[texture(7)]],
                            uint3 i [[thread_position_in_grid]]) {
    uint3 d = uint3(outSoot.get_width(), outSoot.get_height(), outSoot.get_depth());
    if (any(i >= d)) return;
    float burnt = mix(voxel(body0, i).y, voxel(body1, i).y, s.clock.y);
    float3 uv = (float3(i) + 0.5f) / float3(d);
    float occ = float(sigL.sample(ae_zero, uv, level(0.0f)).w);
    if (occ < 1e-4f) {
        outSoot.write(half4(0.0h, 0.0h, 0.0h, half(burnt)), i);
        outDir.write(half4(0.0h), i);
        return;
    }
    float3 ph = float3(phi.sample(ae_zero, uv, level(0.0f)).rgb);
    float3 pE = float3(ptsE1.sample(ae_zero, uv, level(0.0f)).rgb);
    float openSky = float(skyT.sample(ae_zero, uv, level(0.0f)).x);
    float3 amb = 0.5f * (au.skyRad.rgb + au.gndRad.rgb);
    // outSoot.rgb = Phi_d + 4pi*openSky*amb (occupancy-weighted by occ stored in outDir.a); outDir.rgb = pE * occ
    float invEm = ((uint(au.mode.y) & 32u) == 0u && s.sky.w > 1.0f) ? (1.0f / s.sky.w) : 1.0f;
    outSoot.write(half4(half3(min(ph + (amb * invEm) * (12.5663706f * openSky * occ), float3(60000.0f))), half(burnt)), i);
    outDir.write(half4(half3(min(pE, float3(60000.0f))), half(occ)), i);
}

// Ballistic fluence is linear in all emitters. Sum the independently
// propagated beams only after the fourth directional flight.
inline float4 ae_residual(Grid ballistic,uint3 i,uint depth) {
    float4 B=float4(ballistic.read(i));
    if (ballistic.get_depth()>depth) B.rgb+=float3(ballistic.read(i+uint3(0,0,depth)).rgb);
    return B;
}

// The isotropic part of the sky has zero first moment. Supply its partial
// current on the same open faces used for Marshak escape, instead of
// reconstructing an HG beam from an attenuated isotropic distribution.
// Across a vacuum gap use the face normal as the incoming ordinate.
// Screen the exterior radiance by intervening absorption and solid walls.
inline float3 ae_sky_face(Grid medium,int3 i,int3 n,int k,int step,float h,float3 albedo) {
    i[k]+=step;
    if (i[k]<0 || i[k]>=n[k]) return 1;
    float4 m=float4(medium.read(uint3(i)));
    if (m.x+m.w>0 || m.z>0) return 0;
    float3 tau=0;
    for (i[k]+=step;i[k]>=0 && i[k]<n[k];i[k]+=step) {
        m=float4(medium.read(uint3(i)));
        if (m.z>0) return 0;
        tau+=h*max(0.f,(m.x+m.w)-m.y*albedo);
    }
    return exp(-tau);
}
// E1..4 already include the albedo of their own collision. After the
// final flight, Q5 = sigma_s' * Phi4 enters diffusion. The eye integrates
// sigma_s' * (Phi4 + Phi5+) / (4*pi) exactly once. Coefficients hold
// (total extinction, K, -medium, active); the negative lane preserves
// spectral absorption without consuming another 3D texture.
kernel void ae_coupled_setup(constant FireBox &s [[buffer(0)]],constant AetherUni &au [[buffer(1)]],
                             Grid medium [[texture(0)]],Grid ballistic [[texture(1)]],
                             Output coef [[texture(2)]],Output rhs [[texture(3)]],Output phi [[texture(4)]],
                             uint3 i [[thread_position_in_grid]]) {
    uint3 n=uint3(medium.get_width(),medium.get_height(),medium.get_depth());
    if (any(i>=n)) return;
    float4 m=float4(medium.read(i));
    // Assemble in metres for D3. The incident solve stores inverse cm;
    // storing the already radiance-scaled RHS per cm loses the low end
    // of the half range in dilute spray and at the diffusion boundary.
    float scale=(uint(au.mode.y)&256u) ? 100.f : 1.f;
    float total=(m.x+m.w)*scale, scatter=m.y*scale;
    float3 a=ae_lobes(au);
    float g=mix(a.x,a.y,a.z);
    float3 h=(ae_density_unit(au)/scale)*s.span.xyz/float3(n);
    bool wall=m.z>.5f || (scatter==0 && total*min(h.x,min(h.y,h.z))>=1);
    float4 c=0;
    float3 Q=0;
    if (wall) c.z=2;
    else if (total>0) {
        float sigmaS=scatter*max(au.albedo.r,max(au.albedo.g,au.albedo.b));
        float sigmaTr=(total-sigmaS)+sigmaS*(1-g);
        c=float4(total,1.f/(3*sigmaTr),-scatter,1);
        Q=scatter*(au.albedo.rgb-ae_forward(au))*ae_residual(ballistic,i,n.z).rgb;
        if (any(au.skyRad.rgb>0)) {
            // Jn = Phi/2 - 2*pi*L_in. With unit albedo and no other
            // source, constant sky L then admits the solution Phi=4*pi*L.
            // D3 has a closed ground plane (im_solid). The partial
            // current from the visible hemisphere, divided by pi*L,
            // is (1 + n.up)/2 on a face with outward normal n.
            float3 exposure=0;
            for (int k=0;k<3;++k)
                for (int sign=-1;sign<=1;sign+=2) {
                    float view=(uint(au.mode.y)&256u) ? .5f*(1+(k==1 ? sign : 0)) : 1.f;
                    exposure+=view*ae_sky_face(medium,int3(i),int3(n),k,sign,h[k]*scale,au.albedo.rgb)/h[k];
                }
            Q+=(2*pi/au.pt1Flux.x)*au.skyRad.rgb*exposure;
        }
    }
    coef.write(half4(clamp(c,-65000.f,65000.f)),i);
    rhs.write(half4(float4(min(Q,65000.f),0)),i);
    // The dilute D3 fringe sees a hemisphere of incoming radiation.
    // D diverges as density falls. Starting from zero can stall a half
    // precision relaxation there before it transmits the sky boundary.
    // The source, absorption and wall equations are unchanged.
    float3 ambient=(uint(au.mode.y)&256u) && c.w>0 ? (2*pi/au.pt1Flux.x)*au.skyRad.rgb : float3(0);
    phi.write(half4(float4(min(ambient,65000.f),0)),i);
}

// Restrict K by volume (the parallel-conduction upper bound). Averaging
// 1/K here underestimates the stiffness of tenuous steam beside a dense
// roll and can amplify corrections every cycle. Faces on every level
// still use harmonic conductance. A wall blocks the coarse correction;
// the fine smoother resolves the adjacent fluid.
kernel void ae_coupled_down(Grid fine [[texture(0)]],Output coarse [[texture(1)]],uint3 i [[thread_position_in_grid]]) {
    uint3 n=uint3(fine.get_width(),fine.get_height(),fine.get_depth());
    if (any(2u*i>=n)) return;
    float2 sigma=0;
    float sum=0, count=0;
    for (uint k=0;k<8;++k) {
        uint3 j=2u*i+uint3(k%2,k/2%2,k/4);
        if (any(j>=n)) continue;
        float4 c=float4(fine.read(j));
        if (c.z>1) { coarse.write(half4(0,0,2,0),i); return; }
        if (c.w==0) continue;
        sigma+=c.xz;
        sum+=c.y; count++;
    }
    float4 c=count>0 ? float4(sigma.x*.125f,sum/count,sigma.y*.125f,1) : float4(0);
    coarse.write(half4(c),i);
}

kernel void ae_coupled_phi(constant FireBox &s [[buffer(0)]],Grid phi [[texture(0)]],
                           Output out [[texture(1)]],Grid ballistic [[texture(2)]],uint3 i [[thread_position_in_grid]]) {
    uint3 n=uint3(phi.get_width(),phi.get_height(),phi.get_depth());
    if (any(i>=n)) return;
    float4 f=ae_residual(ballistic,i,n.z);
    f.rgb+=max(0.f,float3(phi.read(i).rgb));
    out.write(half4(min(f,65000.f)),ae_plane(i,n,s));
}
