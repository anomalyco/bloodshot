// Anisotropic GGX VNDF, EON and Oren-Nayar diffuse, thin-film Airy reflectance,
// and clearcoat layering. Ported from src/linux/trace/gpu/{closure,coat}.wgsl.inc
// with exact energy and PDF parity. Included by path.comp (GLSL 460).

struct Closure {
    vec3 f0;
    vec3 f0Diel;
    vec3 kd;
    vec3 kt;
    vec3 remaining;
    vec3 boost;
    vec3 view;
    vec2 alpha;
    float ps;
    float pc;
    float pf;
    float fuzzWeight;
    vec3 fuzzColor;
    vec3 fuzzLtc;
    float coat;
    float gloss;
    float through;
    float tail;
    float tailDiel;
    float diffuseRough;
    float kind;
    uint id;
    mat3 coatAxes;
    vec3 coatView;
    vec3 coatBoost;
    vec3 coatReturn;
    bool hasKt;
    bool fiber;
};

struct Response {
    vec3 matte;
    vec3 spec;
    float pdf;
};

float smith(vec3 v, vec2 a) {
    return 2.0 * v.z / max(1e-7, v.z + length(vec3(v.xy * a, v.z)));
}

vec3 normalSample(vec3 view, vec2 a, vec2 xy) {
    vec3 v = unit(vec3(view.xy * a, view.z));
    vec3 t = v.z < 0.99999 ? unit(vec3(-v.y, v.x, 0.0)) : vec3(1.0, 0.0, 0.0);
    vec2 p = vec2(xy.x, mix(sqrt(saturate(1.0 - xy.x * xy.x)), xy.y, 0.5 * (1.0 + v.z)));
    vec3 h = t * p.x + cross(v, t) * p.y + v * sqrt(saturate(1.0 - dot(p, p)));
    return unit(vec3(h.xy * a, max(0.0, h.z)));
}

float density(vec3 v, vec3 h, vec2 a) {
    vec3 u = vec3(h.xy / a, h.z);
    float hPdf = 1.0 / (pi * a.x * a.y * sq(dot(u, u)));
    return hPdf * smith(v, a) / (4.0 * max(1e-6, v.z));
}

// Directional white-furnace LUT (28 x 28 per slice, 10 stretch x 5 heading).
vec2 energyGrid(uint k, uint cell, vec2 d) {
    uint p = k * 784u + cell;
    vec2 a = mix(tables.energy[p], tables.energy[p + 1u], d.x);
    vec2 b = mix(tables.energy[p + 28u], tables.energy[p + 29u], d.x);
    return mix(a, b, d.y);
}

vec2 energy(vec3 v, float rough, float aniso) {
    vec2 xy = vec2(sqrt(saturate(v.z)), saturate(rough)) * 27.0;
    uvec2 idx = uvec2(min(vec2(26.0), xy));
    vec2 d = xy - vec2(idx);
    uint cell = idx.x + 28u * idx.y;
    if (aniso == 0.0) {
        return energyGrid(0u, cell, d);
    }
    float aspect = sqrt(1.0 - 0.92 * abs(aniso));
    float s = saturate((1.0 - aspect) / (1.0 - sqrt(0.08))) * 9.0;
    float heading = aniso < 0.0 ? v.y : v.x;
    float t = saturate(sq(heading) / max(1e-7, dot(v.xy, v.xy))) * 4.0;
    uint i = min(uint(s), 8u);
    uint j = min(uint(t), 3u);
    uint k = i * 5u + j;
    float ft = t - float(j);
    vec2 a = mix(energyGrid(k, cell, d), energyGrid(k + 1u, cell, d), ft);
    vec2 b = mix(energyGrid(k + 5u, cell, d), energyGrid(k + 6u, cell, d), ft);
    return mix(a, b, s - float(i));
}

// Zeltner, Burley & Chiang (2022) 32x32x3 LTC sheen (mirrors src/linux/trace/fuzz.h).
vec3 fuzzTexel(uint r, uint c) {
    uint i = 3u * (r * 32u + c);
    return vec3(tables.fuzz[i], tables.fuzz[i + 1u], tables.fuzz[i + 2u]);
}

vec3 fuzzLtc(float nv, float rough) {
    float r = clamp(rough, 0.01, 1.0) * 31.0;
    float c = saturate(nv) * 31.0;
    uint ri = uint(min(30.0, floor(r)));
    uint ci = uint(min(30.0, floor(c)));
    float rf = saturate(r - float(ri));
    float cf = saturate(c - float(ci));
    vec3 a = mix(fuzzTexel(ri, ci), fuzzTexel(ri, ci + 1u), cf);
    vec3 b = mix(fuzzTexel(ri + 1u, ci), fuzzTexel(ri + 1u, ci + 1u), cf);
    return mix(a, b, rf);
}

float fuzzEvalLtc(vec3 v, vec3 l, float aInv, float bInv) {
    if (l.z <= 0.0 || aInv < 1e-5) return 0.0;
    float xy2 = v.x * v.x + v.y * v.y;
    float lx = l.x, ly = l.y;
    if (xy2 > 1e-10) {
        float inv = 1.0 / sqrt(xy2);
        float tx = v.x * inv, ty = v.y * inv;
        lx = tx * l.x + ty * l.y;
        ly = -ty * l.x + tx * l.y;
    }
    float wx = aInv * lx + bInv * l.z;
    float wy = aInv * ly;
    float len2 = wx * wx + wy * wy + l.z * l.z;
    if (!(len2 > 1e-20)) return 0.0;
    float q = aInv / len2;
    return (l.z / pi) * (q * q);
}

vec3 fuzzSampleLtc(vec3 v, vec2 xy, float uz, float aInv, float bInv) {
    vec3 s = vec3(xy.x - uz * bInv, xy.y, uz * aInv);
    float len2 = dot(s, s);
    if (!(len2 > 1e-20)) return vec3(0.0, 0.0, 1.0);
    s *= 1.0 / sqrt(len2);
    float xy2 = v.x * v.x + v.y * v.y;
    if (xy2 > 1e-10) {
        float inv = 1.0 / sqrt(xy2);
        float tx = v.x * inv, ty = v.y * inv;
        return vec3(tx * s.x - ty * s.y, ty * s.x + tx * s.y, s.z);
    }
    return s;
}

// Two-interface Airy film in RGB. Roughness and aperture-scale thickness
// variation damp the fringes towards the incoherent multiple return.
float transmitted(float mu, float n) {
    return sqrt(max(1e-8, 1.0 - (1.0 - mu * mu) / sq(n)));
}

vec3 airy(float a, float b, vec3 cphase, vec3 weight) {
    float a2 = sq(a);
    float b2 = sq(b);
    float ab2 = a2 * b2;
    float mean = a2 + sq(1.0 - a2) * b2 / max(1e-8, 1.0 - ab2);
    vec3 z = (2.0 * a * b) * cphase;
    return saturate(mix(vec3(mean), (a2 + b2 + z) / max(vec3(1e-8), 1.0 + ab2 + z), weight));
}

vec3 reflectance(uint id, float cosine) {
    vec4 fin = objects[id].finish;
    float mediumW = objects[id].medium.w;
    bool useCoatIor = (hasCoat && fin.w == 0.0 && fin.x > 0.0) || mediumW <= 1.0;
    float nc = useCoatIor ? objects[id].coat.w : mediumW;
    vec4 film = objects[id].film;
    float c0 = max(1e-5, saturate(cosine));
    float c2 = transmitted(c0, nc);
    if (film.x == 0.0) {
        return vec3(dielectric(c0, 1.0 / nc, c2));
    }
    float nf = film.y;
    float c1 = transmitted(c0, nf);
    float as0 = (c0 - nf * c1) / (c0 + nf * c1);
    float bs = (nf * c1 - nc * c2) / (nf * c1 + nc * c2);
    float ap = (nf * c0 - c1) / (nf * c0 + c1);
    float bp = (nc * c1 - nf * c2) / (nc * c1 + nf * c2);
    vec3 wave = (tau * nf * c1) / vec3(610.0, 550.0, 460.0);
    float variance = sq(film.z) + sq(film.x) * (0.0016 + sq(sq(objects[id].optic.y) * (1.0 - c1)));
    vec3 cphase = cos(2.0 * wave * film.x);
    vec3 vis = exp(-2.0 * wave * wave * variance);
    return 0.5 * (airy(as0, bs, cphase, vis) + airy(ap, bp, cphase, vis));
}

vec3 coatPath(uint id, float mu) {
    vec4 coat = objects[id].coat;
    if (coat.xyz == vec3(1.0)) {
        return vec3(1.0);
    }
    return pow(max(coat.xyz, vec3(0.0)), vec3(0.5 / transmitted(mu, coat.w)));
}

vec3 internalReturn(uint id, float mu, vec3 albedo, vec3 fraction) {
    vec4 coat = objects[id].coat;
    float n = coat.w;
    float hemi = max(0.0, log((10893.0 * n - 1438.2) / (-774.4 * n * n + 10212.0 * n + 1.0)));
    float kr = 1.0 - (1.0 - hemi) / (n * n);
    float ks = dielectric(mu, 1.0 / n, transmitted(mu, n));
    vec3 k = kr + (ks - kr) * fraction;
    return (1.0 - k) / max(vec3(1e-6), 1.0 - k * albedo * coat.xyz);
}

vec3 coatFinish(inout Closure l, float alpha, float coatRough, vec3 albedo) {
    uint id = l.id;
    l.gloss = max(0.0004, sq(coatRough));
    vec2 e = energy(l.coatView, coatRough, 0.0);
    vec3 fc = reflectance(id, 1.0);
    l.coatBoost = 1.0 + fc * ((1.0 - e.x) / max(0.0001, e.x));
    vec3 refl = saturate(l.coatBoost * (fc * e.x + (1.0 - fc) * e.y));
    vec3 base = saturate(albedo + l.remaining * l.kd);
    vec3 fraction = saturate(albedo / max(base, vec3(1e-6))) * (1.0 - alpha);
    float z = l.coatView.z;
    l.coatReturn = (1.0 - refl) * internalReturn(id, z, base, fraction) * coatPath(id, z);
    return refl;
}

Closure finish(uint id, Surface s, vec3 view) {
    Closure l;
    l.f0 = vec3(0.0);
    l.f0Diel = vec3(0.0);
    l.kd = s.base * s.ao;
    l.remaining = vec3(1.0);
    l.boost = vec3(1.0);
    l.view = view * s.axes;
    l.view.z = max(1e-5, l.view.z);
    l.alpha = vec2(0.0004);
    l.ps = 0.0;
    l.pc = 0.0;
    l.pf = 0.0;
    l.fuzzWeight = 0.0;
    l.fuzzColor = vec3(0.0);
    l.fuzzLtc = vec3(0.0);
    l.coat = 0.0;
    l.gloss = 0.0;
    l.through = 0.0;
    l.tail = 0.0;
    l.tailDiel = 0.0;
    l.diffuseRough = 0.0;
    l.id = id;
    l.coatAxes = mat3(1.0);
    l.coatView = vec3(0.0, 0.0, 1.0);
    l.coatBoost = vec3(1.0);
    l.coatReturn = vec3(1.0);
    l.kt = vec3(0.0);
    l.hasKt = false;
    l.fiber = false;

    vec4 fin = objects[id].finish;
    bool inst = fin.w == 0.0;
    l.kind = fin.w;
    if (hasFiber && s.strand.y != 0.0) {
        float ox = objects[id].optic.x;
        float fn = ox > 0.0 ? max(0.10, ox) : 0.30;
        l.fiber = true;
        activeFiber = makeFiber(s, view, fn);
        l.kd = vec3(0.0);
        l.ps = 1.0;
        l.gloss = s.rough;
        l.alpha = vec2(s.rough, fn);
        return l;
    }
    float sw = 1.0;
    if (inst) {
        vec4 surf = objects[id].surface;
        l.diffuseRough = saturate(surf.y);
        sw = max(0.0, surf.z);
    }
    if (l.kind < 0.0) {
        float aniso = objects[id].optic.x;
        float a = sqrt(1.0 - 0.92 * abs(aniso));
        vec2 axis = max(vec2(0.0004), sq(s.rough) * vec2(1.0 / a, a));
        l.alpha = aniso < 0.0 ? axis.yx : axis;
        return l;
    }
    l.through = inst ? max(0.0, objects[id].lamp.z) : 0.0;
    if (inst && l.through > 0.0 && cam.extBase != 0u) {
        uint dtc = cam.tree[cam.extBase + 4u * id + 3u];
        if ((dtc >> 24u) == 1u) {
            l.kt = unpackUnorm4x8(dtc).xyz * s.ao;
            l.hasKt = true;
        }
    }
    vec3 diffW = l.hasKt ? mix(l.kd, l.kt, l.through) : l.kd;
    float under = peak(diffW);
    if (hasGloss) {
        float n = objects[id].film.w;
        float f0 = sq((1.0 - n) / (1.0 + n));
        float alpha = sq(s.rough);
        float rough = s.rough;
        float coatRough = s.coatRough;
        if (hasCoat && inst && fin.x > 0.0) {
            l.coat = fin.x;
            l.coatAxes = s.coatAxes;
            l.coatView = view * s.coatAxes;
            l.coatView.z = max(1e-5, l.coatView.z);
            if (l.through > 0.0 && s.footprint > 0.0) {
                float fp = saturate(s.footprint * 18.0);
                coatRough = sqrt(saturate(coatRough * coatRough + fp * fp * 0.14));
            }
            float q = n / objects[id].coat.w;
            f0 = mix(f0, sq((1.0 - q) / (1.0 + q)), l.coat);
            float coatAdd = hasSpecAa ? max(0.0, sq(sq(coatRough)) - s.coatWiden) : sq(sq(coatRough));
            alpha = sqrt(min(1.0, sq(alpha) + 2.0 * l.coat * coatAdd));
            rough = sqrt(alpha);
        }
        vec3 st = inst ? saturate(objects[id].spec_tint.xyz) : vec3(1.0);
        float diel = min(1.0, f0 * sw);
        vec3 dielF0 = min(vec3(1.0), diel * st);
        float wetScale = hasDetail ? 1.0 - 0.94 * s.water : 1.0;
        l.tailDiel = min(1.0, sw * saturate(25.0 * f0));
        l.f0Diel = dielF0 * wetScale;
        l.tail = mix(l.tailDiel, 1.0, s.metal);
        l.f0 = mix(dielF0, s.base, s.metal) * wetScale;
        l.kd *= 1.0 - s.metal;
        if (l.hasKt) l.kt *= 1.0 - s.metal;
        diffW = l.hasKt ? mix(l.kd, l.kt, l.through) : l.kd;
        under = peak(diffW);
        if (peak(l.f0) > 0.0 || l.tail > 0.0 || l.coat > 0.0) {
            float aniso = objects[id].optic.x;
            float a = sqrt(1.0 - 0.92 * abs(aniso));
            vec2 axis = max(vec2(0.0004), alpha * vec2(1.0 / a, a));
            l.alpha = aniso < 0.0 ? axis.yx : axis;
            vec2 e = energy(l.view, rough, aniso);
            float comp = (1.0 - e.x) / max(0.0001, e.x);
            l.boost = 1.0 + l.f0 * comp;
            vec3 albedo = l.boost * (l.f0 * e.x + (1.0 - l.f0) * (l.tail * e.y));
            // Only the dielectric share sits above the (1 - metallic) diffuse substrate.
            vec3 dielBoost = 1.0 + l.f0Diel * comp;
            vec3 dielAlbedo = dielBoost * (l.f0Diel * e.x + (1.0 - l.f0Diel) * (l.tailDiel * e.y));
            l.remaining = saturate(1.0 - dielAlbedo);
            if (s.metal > 0.0 && s.metal < 1.0) {
                l.remaining = min(l.remaining, saturate((1.0 - albedo) / (1.0 - s.metal)));
            }
            vec3 coatR = vec3(0.0);
            vec3 trans = vec3(1.0);
            if (hasCoat && l.coat > 0.0) {
                vec3 refl = coatFinish(l, alpha, coatRough, albedo);
                coatR = l.coat * refl;
                trans = mix(vec3(1.0), l.coatReturn, l.coat);
            }
            float wc = peak(coatR);
            float ws = peak(trans * albedo);
            float wd = peak(trans * l.remaining * diffW);
            float wt = wc + ws + wd;
            under = wt;
            if (wt > 1e-6) {
                if (hasCoat && l.coat > 0.0) {
                    l.pc = clamp(wc / wt, l.coat * mix(0.25, 0.05, coatRough), 0.95);
                }
                if (ws > 1e-6) {
                    float share = wd <= 1e-6
                        ? 1.0
                        : clamp(ws / max(ws + wd, 1e-6), mix(0.25, 0.05, rough), 0.98);
                    l.ps = (1.0 - l.pc) * share;
                }
            }
        }
    }
    if (hasFuzz && inst) {
        float fwRaw = objects[id].fuzz.w;
        if (fwRaw > 0.0) {
            float fw = saturate(fwRaw);
            vec3 ltc = fuzzLtc(l.view.z, clamp(objects[id].surface.x, 0.01, 1.0));
            if (ltc.x >= 1e-5 && ltc.z >= 1e-5) {
                vec3 fc = saturate(objects[id].fuzz.xyz) * s.ao;
                l.fuzzWeight = fw;
                l.fuzzColor = fc;
                l.fuzzLtc = ltc;
                float wf = fw * ltc.z * peak(fc);
                float wu = (1.0 - fw * ltc.z) * under;
                if (wf > 1e-6) {
                    float pf = wu <= 1e-6 ? 1.0 : clamp(wf / (wf + wu), 0.05 * fw, 0.95);
                    l.pf = pf;
                    float keep = 1.0 - pf;
                    l.pc *= keep;
                    l.ps *= keep;
                }
            }
        }
    }
    return l;
}

// OpenPBR 1.0 / Portsmouth et al. 2024 EON rough diffuse (BRDF * nl).
// Singularity-free Fujii G(mu) and analytic cancellation of (1 - E_f)/(1 - E_avg).
float eonG(float mu) {
    float m = saturate(mu);
    float s = sqrt(max(0.0, 1.0 - m * m));
    float t1 = s * (acos(m) - m * s);
    float t2 = (2.0 / 3.0) * s * (m * (1.0 + s + s * s) / (1.0 + s) - 1.0);
    return (t1 + t2) / pi;
}

vec3 eonDiffuse(vec3 rho, float rough, vec3 wi, vec3 v, float nl, float nv) {
    if (rough <= 0.0) {
        return rho * (nl / pi);
    }
    float r = saturate(rough);
    float c1 = 0.5 - 2.0 / (3.0 * pi);
    float c2 = 2.0 / 3.0 - 28.0 / (15.0 * pi);
    float af = 1.0 / (1.0 + c1 * r);
    float s = wi.x * v.x + wi.y * v.y;
    float t = s > 0.0 ? max(1e-6, max(nl, nv)) : 1.0;
    vec3 fSs = (rho / pi) * (af * max(0.0, 1.0 + r * s / t));
    float eAvg = af * (1.0 + c2 * r);
    float dv = max(0.0, c1 - eonG(nv));
    float dl = max(0.0, c1 - eonG(nl));
    vec3 rhoMs = (rho * rho) * eAvg / max(vec3(1e-7), 1.0 - rho * (1.0 - eAvg));
    vec3 fMs = (rhoMs / pi) * (af * r * dv * dl / (c1 - c2));
    return (fSs + fMs) * nl;
}

// Classic Oren-Nayar diffuse for negative draw kinds (terrain, bounce cards),
// and Hapke regolith (kind == -2) with opposition surge and two-lobe HG phase.
float hgPhase(float mu, float g) {
    float d = 1.0 + g * g - 2.0 * g * mu;
    return (1.0 - g * g) / (d * sqrt(d));
}
vec3 rock(Closure l, vec3 wi) {
    float nv = l.view.z;
    float nl = wi.z;
    float cosine = clamp(dot(wi, l.view), -1.0, 1.0);
    float r = l.alpha.x;
    float a = 1.0 - 0.5 * r / (r + 0.33);
    float b = 0.45 * r / (r + 0.09);
    float rough = a + b * max(0.0, cosine - nv * nl) / max(nl, nv);
    if (!hasRock || l.kind != -2.0) return l.kd * (nl / pi) * rough;
    float opposition = 1.32 / (1.0 + sqrt((1.0 - cosine) / max(1e-6, 1.0 + cosine)) / 0.066);
    float p = 0.79 * hgPhase(cosine, 0.355) + 0.21 * hgPhase(cosine, -0.32);
    vec3 gamma = sqrt(1.0 - min(l.kd, vec3(0.76)));
    vec3 h = (1.0 + 2.0 * nl) * (1.0 + 2.0 * nv) / ((1.0 + 2.0 * nl * gamma) * (1.0 + 2.0 * nv * gamma));
    float dust = 1.0 + 0.44 * sq(sq(1.0 - nv)) * (1.0 - nv) * saturate(-cosine);
    return l.kd * (dust * nl / (4.0 * pi * (nl + nv))) * (p * (1.0 + opposition) + (h - 1.0) * rough);
}

Response evaluate(Closure l, vec3 d, mat3 axes) {
    if (hasFiber && l.fiber) {
        vec4 r = fiberEval(activeFiber, axes[1], d);
        return Response(vec3(0.0), r.xyz, r.w);
    }
    vec3 wi = d * axes;
    bool hasC = hasCoat && l.coat > 0.0;
    vec3 dcDir = hasC ? d * l.coatAxes : wi;
    Response e = Response(vec3(0.0), vec3(0.0), 0.0);
    if (wi.z <= 0.0 && l.through == 0.0 && !(hasC && dcDir.z > 0.0)) {
        return e;
    }
    vec3 coat = vec3(1.0);
    if (hasC) {
        coat = mix(coat, l.coatReturn * coatPath(l.id, max(1e-5, abs(dcDir.z))), l.coat);
    }
    float pf = (hasFuzz && l.pf > 0.0) ? min(l.pf, max(0.0, 1.0 - l.ps - l.pc)) : 0.0;
    float pd = max(0.0, 1.0 - l.ps - l.pc - pf);
    if (wi.z > 0.0 || l.through > 0.0) {
        float diffuse = (wi.z >= 0.0 ? 1.0 - l.through : l.through) * abs(wi.z) / pi;
        e.pdf = diffuse * pd;
        if (l.kind < 0.0) {
            e.matte = rock(l, wi);
            return e;
        }
        if (hasGloss && wi.z > 0.0 && l.ps > 0.0) {
            vec3 h = unit(l.view + wi);
            float pdf = density(l.view, h, l.alpha);
            float cosI = 1.0 - saturate(dot(l.view, h));
            float p5 = sq(sq(cosI)) * cosI;
            vec3 f = mix(l.f0, vec3(1.0), l.tail * p5);
            vec3 fd = mix(l.f0Diel, vec3(1.0), l.tailDiel * p5);
            vec3 diffScale = min(vec3(1.0) - fd, l.remaining);
            e.pdf += l.ps * pdf;
            if (l.diffuseRough > 0.0) {
                e.matte = eonDiffuse(l.kd, l.diffuseRough, wi, l.view, wi.z, l.view.z)
                    * diffScale * (1.0 - l.through) * coat;
            } else {
                e.matte = l.kd * diffScale * diffuse * coat;
            }
            e.spec = pdf * f * smith(wi, l.alpha) * l.boost * coat;
            if (l.kind == 0.0 && objects[l.id].cone.w == 8.0 && !(hasFuzz && l.fuzzWeight > 0.0)) {
                // Convex Charlie NDF / Neubelt visibility blend under the coat (knit).
                float power = 2.0 / (1.0 + sqrt(l.alpha.x * l.alpha.y));
                float pile = (2.0 + power) * pow(saturate(1.0 - h.z * h.z), 0.5 * power) / tau;
                float w = 0.187 * saturate(objects[l.id].finish.y) * (1.0 - objects[l.id].emit.w);
                float nv = l.view.z;
                e.matte *= 1.0 - w;
                e.spec = mix(e.spec, coat * (pile * wi.z / (4.0 * (wi.z + nv - wi.z * nv))), w);
            }
        } else {
            if (wi.z > 0.0 && l.diffuseRough > 0.0) {
                e.matte = eonDiffuse(l.kd, l.diffuseRough, wi, l.view, wi.z, l.view.z)
                    * l.remaining * (1.0 - l.through);
            } else {
                vec3 kd = l.kd * l.remaining;
                if (wi.z < 0.0 && l.through > 0.0) {
                    if (l.hasKt) {
                        kd = l.kt * l.remaining;
                    } else {
                        kd *= pow(saturate(l.kd / max(peak(l.kd), 1e-4)), vec3(0.42));
                    }
                }
                e.matte = kd * diffuse;
            }
            if (hasC) {
                e.matte *= coat;
            }
        }
    }
    if (hasGloss && hasC && (l.ps > 0.0 || l.pc > 0.0) && dcDir.z > 0.0) {
        vec3 vc = l.coatView;
        vec3 hc = unit(vc + dcDir);
        vec2 axis = vec2(l.gloss);
        float dc = density(vc, hc, axis);
        e.spec += dc * l.coat * reflectance(l.id, saturate(dot(vc, hc)))
            * smith(dcDir, axis) * l.coatBoost;
        e.pdf += l.pc * dc;
    }
    if (hasFuzz && l.fuzzWeight > 0.0) {
        float att = 1.0 - l.fuzzWeight * l.fuzzLtc.z;
        e.matte *= att;
        e.spec *= att;
        if (wi.z > 0.0) {
            float df = fuzzEvalLtc(l.view, wi, l.fuzzLtc.x, l.fuzzLtc.y);
            e.matte += l.fuzzColor * (l.fuzzWeight * l.fuzzLtc.z * df);
            e.pdf += pf * df;
        }
    }
    return e;
}

vec3 scatter(Closure l, Net n, uint key, float z, mat3 axes) {
    float b = draw(n, key + 9u);
    float a = draw(n, key + 8u);
    if (hasFiber && l.fiber) return fiberScatter(activeFiber, axes[1], a, b, z);
    vec2 xy = disk(a, b);
    float pf = (hasFuzz && l.pf > 0.0) ? min(l.pf, max(0.0, 1.0 - l.ps - l.pc)) : 0.0;
    if (hasFuzz && pf > 0.0 && z >= 1.0 - pf) {
        return axes * fuzzSampleLtc(l.view, xy, sqrt(max(0.0, 1.0 - b)), l.fuzzLtc.x, l.fuzzLtc.y);
    }
    if (hasGloss && z < l.ps + l.pc) {
        bool useCoat = hasCoat && l.coat > 0.0 && z < l.pc;
        mat3 frame = useCoat ? l.coatAxes : axes;
        vec3 v = useCoat ? l.coatView : l.view;
        vec2 ax = useCoat ? vec2(l.gloss) : l.alpha;
        return frame * reflect(-v, normalSample(v, ax, xy));
    }
    float pd = max(0.0, 1.0 - pf - l.ps - l.pc);
    float side = z < (1.0 - pf) - l.through * pd ? 1.0 : -1.0;
    return axes * vec3(xy, side * sqrt(max(0.0, 1.0 - b)));
}
// 8-slot priority-sorted nested dielectric stack (Schmidt & Budge 2002; mirrors mat_ext.h).
// When hasPrio is true, each slot packs (prio << 24u) | obj (w->count <= 2^24 in dispatch.c).
struct MediumStack { uint id[8]; uint n; };
MediumStack emptyMedia() { return MediumStack(uint[8](0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u), 0u); }
uint objPrio(uint id) { return (hasPrio && cam.extBase != 0u) ? (cam.tree[cam.extBase + 4u * id + 2u] & 0xffu) : 0u; }
bool isDielectric(Object m, uint prio) {
    return m.medium.w > 1.0 || (hasPrio && prio > 0u && m.finish.w == 0.0 && m.medium.w == 1.0 && m.media.w == 0.0);
}
uint mediumSlotId(uint v) { return hasPrio ? (v & 0x00ffffffu) : v; }
uint mediumTop(MediumStack st) { return st.n == 0u ? none : mediumSlotId(st.id[st.n - 1u]); }
uint mediumTopPrio(MediumStack st) { return (!hasPrio || st.n == 0u) ? 0u : (st.id[st.n - 1u] >> 24u); }
bool mediumHas(MediumStack st, uint obj) {
    for (uint i = st.n; i > 0u; ) {
        i--;
        if (mediumSlotId(st.id[i]) == obj) return true;
    }
    return false;
}
void mediumPush(inout MediumStack st, uint obj) {
    if (mediumHas(st, obj)) return;
    uint n = st.n;
    if (!hasPrio) {
        if (n < 8u) { st.id[n] = obj; st.n = n + 1u; }
        else st.id[7u] = obj;
        return;
    }
    uint prio = objPrio(obj), entry = obj | (prio << 24u), pos = n;
    while (pos > 0u && (st.id[pos - 1u] >> 24u) > prio) pos--;
    if (n < 8u) {
        for (uint j = n; j > pos; j--) st.id[j] = st.id[j - 1u];
        st.id[pos] = entry; st.n = n + 1u;
    } else if (pos == 0u) {
        return;
    } else if (prio > (st.id[0u] >> 24u)) {
        for (uint j = 0u; j + 1u < pos; j++) st.id[j] = st.id[j + 1u];
        st.id[pos - 1u] = entry;
    } else {
        st.id[7u] = entry;
    }
}
void mediumRemove(inout MediumStack st, uint obj) {
    uint n = st.n;
    for (uint i = n; i > 0u; ) {
        i--;
        if (mediumSlotId(st.id[i]) == obj) {
            for (uint j = i; j + 1u < n; j++) st.id[j] = st.id[j + 1u];
            st.n = n - 1u;
            return;
        }
    }
}
uint mediumAfterRemove(MediumStack st, uint obj) {
    uint n = st.n;
    for (uint i = n; i > 0u; ) {
        i--;
        if (mediumSlotId(st.id[i]) == obj) {
            if (i + 1u == n) return n >= 2u ? mediumSlotId(st.id[n - 2u]) : none;
            return mediumSlotId(st.id[n - 1u]);
        }
    }
    return mediumTop(st);
}
bool mediumFalseBoundary(MediumStack st, uint hitId, uint hitPrio, bool entering) {
    if (st.n == 0u) return false;
    return entering ? (hasPrio && hitPrio < mediumTopPrio(st)) : (mediumSlotId(st.id[st.n - 1u]) != hitId);
}
uint mediumStep(inout MediumStack st, uint obj, bool entering) {
    if (entering) mediumPush(st, obj);
    else mediumRemove(st, obj);
    return mediumTop(st);
}
float mediumIor(uint obj, float lambda) {
    Object m = objects[obj];
    if (hasDispersion && m.optic.z > 0.0 && lambda > 0.0)
        return m.medium.w + m.optic.z * (1.0 / sq(lambda) - 1.0 / sq(0.5876));
    return m.medium.w;
}
float mediumEta(MediumStack st, uint hitId, uint hitPrio, float ior, bool entering, float lambda) {
    uint cur = mediumTop(st);
    if (entering) {
        if (cur == none) return 1.0 / ior;
        if (hasPrio && hitPrio < mediumTopPrio(st)) return 1.0;
        float nFrom = mediumIor(cur, lambda);
        return nFrom == ior ? 1.0 : nFrom / ior;
    }
    uint outer = mediumAfterRemove(st, hitId);
    if (outer == none) return ior;
    if (cur != none && cur == outer && cur != hitId) return 1.0;
    float nTo = mediumIor(outer, lambda);
    return ior == nTo ? 1.0 : ior / nTo;
}

struct RoughDiel {
    bool ok, transmit, tir;
    vec3 dir, scale;
};

// Isotropic GGX VNDF rough dielectric scatter (mirrors bsdf.c:pt_rough_dielectric).
RoughDiel roughDielectric(uint id, Surface s, vec3 inDir, float eta, float trRough,
                          uint depth, float u0, float u1, float u2) {
    RoughDiel miss = RoughDiel(false, false, false, vec3(0.0), vec3(0.0));
    float alpha = max(1e-4, trRough * trRough);
    vec2 a = vec2(alpha);
    vec3 v = -inDir;
    vec3 lv = v * s.axes;
    if (lv.z <= 1e-6) return miss;
    vec3 lh = normalSample(lv, a, disk(u0, saturate(u1)));
    vec3 h = unit(s.axes * lh);
    float vh = dot(v, h);
    if (vh <= 1e-6) return miss;
    vh = min(vh, 1.0);
    float ct = sqrt(saturate(1.0 - eta * eta * (1.0 - vh * vh)));
    vec3 rho = ct > 0.0
        ? (objects[id].film.x > 0.0 ? reflectance(id, s.front ? vh : ct) : vec3(dielectric(vh, eta, ct)))
        : vec3(1.0);
    float fr = clamp((rho.x + rho.y + rho.z) * (1.0 / 3.0), 0.0, 1.0);
    float p = depth < 4u ? max(fr, 0.15) : fr;
    bool isTir = false;
    if (fr <= 1e-6) p = 0.0;
    else if (fr >= 1.0 - 1e-6 || ct <= 0.0) { p = 1.0; isTir = ct <= 0.0; }
    bool doReflect = p >= 1.0 || (p > 0.0 && u2 < p);
    vec3 outDir;
    vec3 scale;
    if (doReflect) {
        outDir = unit(reflect(inDir, h));
        vec3 loV = outDir * s.axes;
        if (loV.z <= 0.0 || dot(outDir, s.geometric) <= 0.0) return miss;
        scale = (rho / p) * smith(loV, a);
    } else {
        outDir = unit(eta * inDir + (eta * vh - ct) * h);
        vec3 loV = outDir * s.axes;
        if (loV.z >= 0.0 || dot(outDir, s.geometric) >= 0.0 || dot(outDir, -h) <= 0.0) return miss;
        scale = ((vec3(1.0) - rho) / max(1.0 - p, 1e-6)) * smith(vec3(loV.x, loV.y, -loV.z), a);
    }
    if (!(peak(scale) > 0.0)) return miss;
    return RoughDiel(true, !doReflect, isTir, outDir, scale);
}
