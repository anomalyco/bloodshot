// Next-event estimation, MIS, environment dome, and emitter evaluation.
// Included in path.comp (GLSL 460). Parity with light.c, aperture.h, dome.c,
// and gpu/{light,aperture,reuse}.wgsl.inc (stars, probes, reservoirs, fibers,
// plumes, air, and optical panes are gated out by the caller).

struct LightSample {
    vec3 d;
    float dist;
    vec3 power;
    float pdf;
    bool delta;
    uint skip;
    float specularScale;
};

struct Portal {
    vec3 u;
    vec3 v;
    float w;
    float h;
    float x;
    float y;
    float z;
    float warp;
};

LightSample emptyLight() {
    return LightSample(vec3(0.0), 0.0, vec3(0.0), 0.0, false, 0u, 1.0);
}

// Match math3.h smooth(): avoid GLSL smoothstep UB when edge0 == edge1.
float smoothRange(float edge0, float edge1, float x) {
    if (edge0 == edge1) return x >= edge1 ? 1.0 : 0.0;
    return smoothstep(edge0, edge1, x);
}

// Power-heuristic MIS weight; guard against r*r overflowing float32.
float balance(float a, float b) {
    float r = b / max(1.e-30, a);
    return r >= 1.e19 ? 0.0 : 1.0 / (1.0 + sq(r));
}

bool studioBackface(Object m, vec3 outgoing) {
    return (m.finish.w == 2.0 || m.finish.w == -3.0) &&
           m.cone.x > 0.0 && dot(m.z.xyz, outgoing) <= 0.0;
}

float lampSpecScale(Object m) {
    float k = m.finish.w;
    return (k == 1.0 || k == 2.0 || k == 3.0 || k == 7.0 || k == 8.0 || k == -3.0)
        ? m.lamp.w : 1.0;
}

float lampDiffScale(Object m) {
    return (m.finish.w == -3.0 && m.cone.y > 0.0) ? 0.0 : 1.0;
}

bool lampHiddenField(Object m) {
    float k = m.finish.w;
    return (k == 5.0 && m.lamp.w == 2.0) || ((k == 2.0 || k == 7.0) && m.lamp.w == 0.0);
}

uint lampIgnore(Object m) {
    float k = m.finish.w;
    return (k == 1.0 || k == 2.0 || k == 3.0 || k == 7.0 || k == 8.0) ? uint(m.cone.w) : 0u;
}

// Approximate solid-angle sampling for near orthogonal panels (aperture.h).
// All densities returned here are relative to uniform area.
bool makePortal(Object m, vec3 p, out Portal l) {
    vec3 x = m.x.xyz;
    vec3 y = m.y.xyz;
    vec3 d = m.offset.xyz - p;
    float w2 = dot(x, x);
    float h2 = dot(y, y);
    float r2 = 0.25 * max(w2, h2);
    float z = abs(dot(m.z.xyz, d));
    if (z * z >= r2 || abs(dot(x, y)) > 1.e-5 * m.nx.w) return false;
    float w = sqrt(w2);
    float h = sqrt(h2);
    vec3 u = x / w;
    vec3 v = y / h;
    float a = dot(u, d);
    float b = dot(v, d);
    float d2 = z * z + sq(max(0.0, abs(a) - 0.5 * w)) + sq(max(0.0, abs(b) - 0.5 * h));
    if (d2 >= r2) return false;
    l = Portal(u, v, w, h, a, b, z, min(1.0, 1.5 * (1.0 - d2 / r2)));
    return true;
}

float stripX(Portal l) {
    float y = max(0.0, abs(l.y) - 0.5 * l.h);
    return l.warp / max(0.02 * l.w, sqrt(l.z * l.z + y * y));
}

float stripY(Portal l, float x) {
    return l.warp / max(0.02 * l.h, sqrt(l.z * l.z + x * x));
}

// F(v) = v / (1 + k|v|); cancel terms explicitly when the interval does not
// cross zero so both MIS directions share the exact same warp.
vec2 panelStrip(float x, float w, float k, float u) {
    float a = x - 0.5 * w;
    float b = x + 0.5 * w;
    float aDen = 1.0 + k * abs(a);
    float bDen = 1.0 + k * abs(b);
    if (a >= 0.0 || b <= 0.0) {
        float t = bDen + u * (aDen - bDen);
        return vec2(a + u * w * (aDen / t), t * t / (aDen * bDen));
    }
    float low = a / aDen;
    float delta = b / bDen - low;
    float q = low + u * delta;
    float den = 1.0 - k * abs(q);
    return vec2(clamp(q / den, a, b), w * den * den / delta);
}

float panelRatio(float x, float w, float k, float v) {
    float a = x - 0.5 * w;
    float b = x + 0.5 * w;
    float aDen = 1.0 + k * abs(a);
    float bDen = 1.0 + k * abs(b);
    float jac = (a < 0.0 && b > 0.0) ? (w / (b / bDen - a / aDen)) : (aDen * bDen);
    return jac / sq(1.0 + k * abs(v));
}

float portalDensity(Object m, Ray r, float t) {
    Portal l;
    if (!makePortal(m, r.o, l)) return 1.0;
    vec3 stepVec = r.d * t;
    float x = dot(stepVec, l.u);
    float y = dot(stepVec, l.v);
    return panelRatio(l.x, l.w, stripX(l), x) * panelRatio(l.y, l.h, stripY(l, x), y);
}

vec4 portalDraw(Object m, vec3 p, float a, float b) {
    Portal l;
    if (!makePortal(m, p, l)) {
        return vec4(m.offset.xyz + (a - 0.5) * m.x.xyz + (b - 0.5) * m.y.xyz, 1.0);
    }
    vec2 x = panelStrip(l.x, l.w, stripX(l), a);
    vec2 y = panelStrip(l.y, l.h, stripY(l, x.x), b);
    return vec4(m.offset.xyz + (x.x - l.x) * l.u + (y.x - l.y) * l.v, x.y * y.y);
}

vec4 skyTexel(uint i) {
    return texelAt(cam.skyOffset + i);
}

bool skyLinear() {
    return cam.env.x > 0.0 && cam.env.x != floor(cam.env.x);
}

// Match dome.c:dome_bilinear: repeat in longitude (u in [0, 1]), clamp in latitude (v).
vec3 skyBilinear(float u, float v) {
    float fw = float(cam.skySize.x), fh = float(cam.skySize.y);
    float fx = u * fw - 0.5, fy = clamp(v * fh - 0.5, 0.0, fh - 1.0);
    float ix = floor(fx), iy = floor(fy);
    float tx = fx - ix, ty = fy - iy;
    int ixi = int(ix);
    uint x0 = ixi < 0 ? cam.skySize.x - 1u : uint(ixi) % cam.skySize.x;
    uint x1 = x0 + 1u == cam.skySize.x ? 0u : x0 + 1u;
    uint y0 = uint(iy), y1 = min(y0 + 1u, cam.skySize.y - 1u);
    uint r0 = y0 * cam.skySize.x, r1 = y1 * cam.skySize.x;
    return mix(mix(skyTexel(r0 + x0).xyz, skyTexel(r0 + x1).xyz, tx),
               mix(skyTexel(r1 + x0).xyz, skyTexel(r1 + x1).xyz, tx), ty);
}

LightSample skyCellFrom(uint row, vec4 v, float cdfNext, vec3 dir) {
    float a = pi / float(cam.skySize.y);
    float b = (float(row) + 0.5) * a;
    float area = (2.0 * tau / float(cam.skySize.x)) * sin(b) * sin(0.5 * a);
    float pdf = cam.envP * (cdfNext - v.w) / area;
    return LightSample(dir, far, v.xyz * cam.env.y, pdf, false, 0u, 1.0);
}

vec3 escaped(vec3 d, float pdf, uint back, bool terminal) {
    vec3 sky = vec3(0.0);
    bool useEnv = terminal || back == none;
    if (!terminal) {
        if (back != none) {
            sky = aux[back].xyz;
        } else {
            sky = cam.sky.xyz;
            if (any(notEqual(cam.dome.xyz, vec3(0.0)))) {
                float dy = saturate(d.y);
                float g = dy > 0.0 ? pow(dy, cam.dome.w) : (cam.dome.w == 0.0 ? 1.0 : 0.0);
                sky += cam.dome.xyz * g;
            }
        }
    }
    if (useEnv && cam.envP > 0.0 && !any(isnan(d)) && !any(isinf(d))) {
        float az = (d.x == 0.0 && d.z == 0.0) ? 0.0 : atan(d.x, d.z);
        float u = fract(0.5 + (cam.env.z - az) / tau);
        float v = acos(clamp(d.y, -1.0, 1.0)) / pi;
        bool lin = skyLinear();
        if (lin && u >= 1.0) u = 0.0;
        uvec2 q = min(cam.skySize - uvec2(1u), uvec2(vec2(u, v) * vec2(cam.skySize)));
        uint idx = q.y * cam.skySize.x + q.x;
        vec4 sv = skyTexel(idx);
        if (lin) sv.xyz = skyBilinear(u, v);
        if (pdf > 0.0) {
            LightSample env = skyCellFrom(q.y, sv, skyTexel(idx + 1u).w, d);
            sky += env.power * balance(pdf, env.pdf);
        } else {
            sky += sv.xyz * cam.env.y;
        }
    }
    if (hasSun) {
        bool useTree = cam.lightTree != 0u;
        uint count = useTree ? cam.tree[3u] : cam.lights;
        uint off = useTree ? cam.tree[6u] : 0u;
        for (uint j = 0u; j < count; j++) {
            uint id = useTree ? cam.tree[off + 2u * j] : objects[j].light;
            if (objects[id].finish.w != 6.0) continue;
            float k = objects[id].cone.x;
            if (k < 1.0 && -dot(d, objects[id].z.xyz) >= k) {
                float p = (1.0 - cam.envP) * objects[id].ny.w / (tau * (1.0 - k));
                float w = pdf > 0.0 ? balance(pdf, p) : 1.0;
                sky += objects[id].emit.xyz * (w / (pi * (1.0 - k) * (1.0 + k)));
            }
        }
    }
    return sky;
}

// Conservative, unbiased local importance picking for 2..16 lights. Mirrors
// src/linux/trace/light_pick.h and gpu/light.wgsl.inc so away-facing
// spotlights, one-sided studio panels, and distant high-power lamps cannot
// starve weak local lights. When cam.lightTree != 0u, the SAOH light tree
// (light_tree.glsl) runs instead.
const uint smallLightPickMax = 16u;
struct LightPick { uint id; float pmf; };

bool isFiniteF32(float x) {
    return (floatBitsToUint(x) & 0x7f800000u) != 0x7f800000u;
}

bool smallLightActive() {
    return cam.lights > 1u && cam.lights <= smallLightPickMax;
}

bool isDistantKind(float kind) {
    return kind == 4.0 || kind == 6.0;
}

float ltEmitEnergy(vec3 e) {
    vec3 c = max(e, vec3(0.0));
    return 0.5 * (luma(c) + peak(c));
}

float ltCosSub(float sa, float ca, float sb, float cb) {
    return ca >= cb ? 1.0 : clamp(ca * cb + sa * sb, -1.0, 1.0);
}

vec3 lightPickNormal(Surface s, Closure l) {
    if (l.through > 0.0) return vec3(0.0);
    if (hasCoat && l.coat > 0.0 && dot(l.coatAxes[2], s.axes[2]) < 0.9999) return vec3(0.0);
    return s.axes[2];
}

float spotDoorTighten(vec4 cone, inout float cosE) {
    float ce = cone.y;
    if (!((cone.z > 0.0 || cone.w > 0.0) && ce > 0.0)) return 1.0;
    float tanR = sqrt(max(0.0, 1.0 - ce * ce)) / ce;
    float dx = cone.z > 0.0 ? min(cone.z, tanR) : tanR;
    float dy = cone.w > 0.0 ? min(cone.w, tanR) : tanR;
    float corner2 = dx * dx + dy * dy;
    if (!isFiniteF32(corner2)) return 1.0;
    float s = sqrt(1.0 + corner2);
    float rect = (4.0 / pi) * atan((dx * dy) / s);
    float boundOmega = 2.0 * (1.0 - ce);
    if (corner2 < tanR * tanR) {
        cosE = max(cosE, 1.0 / s);
        boundOmega = 2.0 * corner2 / (s * (1.0 + s));
    }
    return boundOmega > 0.0 ? sqrt(clamp(rect / boundOmega, 1.e-4, 1.0)) : 1.0;
}

float smallLightWeight(uint id, vec3 p, vec3 n) {
    if (!(objects[id].ny.w > 0.0)) return 0.0;
    float energy = ltEmitEnergy(objects[id].emit.xyz);
    if (!(energy > 0.0)) return 0.0;
    float kind = objects[id].finish.w;
    vec4 cone = objects[id].cone;
    vec3 toC = objects[id].offset.xyz - p;
    float d2c = dot(toC, toC);
    float dc = sqrt(d2c);
    bool hasN = dot(n, n) > 0.25;
    vec3 z = vec3(0.0);
    float r = 0.0, r2 = 0.0, flux = 0.0, d2eff = 1.0;
    bool omni = true, two = false, hasCone = false;
    float cosE = -1.0, cosOuter = -1.0, cosIn = 1.0;
    if (kind == 8.0) {
        r = max(0.0, objects[id].lamp.z);
        r2 = r * r;
        flux = energy;
        d2eff = max(d2c + max(0.0, cone.z), max(0.25 * r2, 1.e-4));
        float scaleEps = 1.e-5 * max(1.0, dc + r);
        if (hasN && dot(n, toC) + r <= -scaleEps) return 0.0;
        if (cone.y >= 0.0) {
            z = objects[id].z.xyz;
            float z2 = dot(z, z);
            if (z2 > 1.e-24 && isFiniteF32(z2)) {
                z *= inversesqrt(z2);
                hasCone = true;
                omni = false;
                cosOuter = cone.y;
                cosE = cosOuter;
                cosIn = cone.x;
                if (-dot(z, toC) + r <= -scaleEps) return 0.0;
            }
        }
    } else {
        vec3 lx = objects[id].x.xyz;
        vec3 ly = objects[id].y.xyz;
        vec3 dp = lx + ly;
        vec3 dm = lx - ly;
        r2 = 0.25 * max(dot(dp, dp), dot(dm, dm));
        r = sqrt(r2);
        flux = objects[id].nx.w * energy * ((kind == 3.0 || kind == 7.0) ? 0.25 : 1.0);
        d2eff = max(d2c, max(0.25 * r2, 1.e-4));
        float scaleEps = 1.e-5 * max(1.0, dc + r);
        if (hasN) {
            float extN = 0.5 * (abs(dot(n, lx)) + abs(dot(n, ly)));
            if (dot(n, toC) + extN <= -scaleEps) return 0.0;
        }
        z = objects[id].z.xyz;
        float z2 = dot(z, z);
        bool validZ = z2 > 1.e-24 && isFiniteF32(z2);
        if (validZ) z *= inversesqrt(z2);
        bool isSpot = validZ && kind == 5.0;
        bool oneSided = validZ && kind == 2.0 && cone.x > 0.0;
        omni = !validZ;
        two = validZ && !isSpot && !oneSided;
        hasCone = isSpot;
        cosE = isSpot ? cone.y : 0.0;
        if (isSpot) {
            cosOuter = cone.y;
            cosIn = cone.x;
            flux *= spotDoorTighten(cone, cosE);
        }
        if ((isSpot || oneSided) && cosE >= 0.0) {
            float extZ = 0.5 * (abs(dot(z, lx)) + abs(dot(z, ly)));
            if (-dot(z, toC) + extZ <= -scaleEps) return 0.0;
        }
    }
    float emitF = 1.0, recvF = 1.0;
    if (d2c > r2 * 1.0002 && d2c > 1.e-20) {
        float invDc = 1.0 / dc;
        vec3 wi = toC * invDc;
        bool hasR = r > 0.0;
        float sinU = 0.0, cosU = 1.0;
        if (hasR) {
            sinU = min(1.0, r * invDc);
            cosU = sqrt(max(0.0, 1.0 - sinU * sinU));
        }
        if (!omni) {
            float cosT = -dot(z, wi);
            if (two) cosT = abs(cosT);
            cosT = clamp(cosT, -1.0, 1.0);
            float cosTp = hasR ? ltCosSub(sqrt(max(0.0, 1.0 - cosT * cosT)), cosT, sinU, cosU) : cosT;
            if (cosTp <= cosE - 2.e-4) return 0.0;
            if (hasCone) {
                float beam = cosIn > cosOuter ? smoothstep(cosOuter, cosIn, cosTp + 2.e-4) : 1.0;
                emitF = (kind == 8.0 ? 1.0 : max(cosTp, 1.e-4)) * max(beam, 1.e-4);
            } else {
                emitF = max(cosTp, 1.e-4);
            }
        }
        if (hasN) {
            float cosI = clamp(dot(n, wi), -1.0, 1.0);
            float cosIp = hasR ? ltCosSub(sqrt(max(0.0, 1.0 - cosI * cosI)), cosI, sinU, cosU) : cosI;
            if (cosIp <= -2.e-4) return 0.0;
            recvF = max(cosIp, 1.e-4);
        }
    }
    float imp = (flux * emitF * recvF) / d2eff;
    uint bits = floatBitsToUint(imp);
    if (bits >= 0x80000000u || bits == 0u || bits > 0x7f800000u) return 0.0;
    return bits == 0x7f800000u ? 1.e28 : clamp(imp, 1.e-28, 1.e28);
}

// Keeps distant emitters (stars, directional disks) at their exact stored joint
// PMF `m.ny.w * (1 - envP)` so escaped() BSDF-hit MIS stays unchanged.
LightPick smallLightSample(vec3 p, vec3 n, float uIn) {
    float rest = 1.0 - cam.envP;
    if (!(rest > 0.0)) return LightPick(none, 0.0);
    uint count = cam.lights;
    float ws[16];
    float distMass = 0.0, finMass = 0.0, wSumRaw = 0.0;
    uint live = 0u, lastLive = 0u;
    for (uint k = 0u; k < count; k++) {
        ws[k] = 0.0;
        uint id = objects[k].light;
        float pmf = objects[id].ny.w;
        if (!(pmf > 0.0)) continue;
        if (isDistantKind(objects[id].finish.w)) { distMass += pmf; continue; }
        finMass += pmf;
        float wt = smallLightWeight(id, p, n);
        if (wt > 0.0) { ws[k] = wt; wSumRaw += wt; live += 1u; lastLive = k; }
    }
    float allMass = distMass + finMass;
    if (!(allMass > 0.0)) return LightPick(none, 0.0);
    float oneMinusUlp = uintBitsToFloat(0x3f7fffffu);
    float u = clamp(uIn, 0.0, oneMinusUlp);
    float pDistCond = distMass > 0.0 ? distMass / allMass : 0.0;
    if (distMass > 0.0 && u < pDistCond) {
        float goal = (u / pDistCond) * distMass;
        float run = 0.0, chosenPmf = 0.0;
        uint chosen = none;
        for (uint k = 0u; k < count; k++) {
            uint id = objects[k].light;
            float pmf = objects[id].ny.w;
            if (!(pmf > 0.0) || !isDistantKind(objects[id].finish.w)) continue;
            chosen = id; chosenPmf = pmf; run += pmf;
            if (goal < run) break;
        }
        if (chosen == none) return LightPick(none, 0.0);
        float outPmf = chosenPmf * rest;
        return outPmf > 0.0 ? LightPick(chosen, outPmf) : LightPick(none, 0.0);
    }
    if (live == 0u || !(wSumRaw > 0.0) || !(finMass > 0.0)) return LightPick(none, 0.0);
    float pf = 1.0 - pDistCond;
    float pFinJoint = rest * pf;
    if (!(pf > 0.0) || !(pFinJoint > 0.0)) return LightPick(none, 0.0);
    if (live == 1u) return LightPick(objects[lastLive].light, pFinJoint);
    float uf = pDistCond > 0.0 ? min((u - pDistCond) / pf, oneMinusUlp) : u;
    float floorW = 1.e-6 * wSumRaw;
    float wSum = wSumRaw + float(live) * floorW;
    float goal = uf * wSum;
    float run = 0.0, chosenW = 0.0;
    uint chosen = lastLive;
    for (uint k = 0u; k < count; k++) {
        float wt = ws[k];
        if (!(wt > 0.0)) continue;
        float we = wt + floorW;
        chosen = k; chosenW = we; run += we;
        if (goal < run) break;
    }
    float outPmf = pFinJoint * (chosenW / wSum);
    return outPmf > 0.0 ? LightPick(objects[chosen].light, outPmf) : LightPick(none, 0.0);
}

float smallLightPmf(uint targetId, vec3 p, vec3 n) {
    float rest = 1.0 - cam.envP;
    if (!(rest > 0.0) || !(objects[targetId].ny.w > 0.0) || isDistantKind(objects[targetId].finish.w))
        return 0.0;
    uint count = cam.lights;
    float distMass = 0.0, finMass = 0.0, wSumRaw = 0.0, wTarget = 0.0;
    uint live = 0u;
    for (uint k = 0u; k < count; k++) {
        uint id = objects[k].light;
        float pmf = objects[id].ny.w;
        if (!(pmf > 0.0)) continue;
        if (isDistantKind(objects[id].finish.w)) { distMass += pmf; continue; }
        finMass += pmf;
        float wt = smallLightWeight(id, p, n);
        if (wt > 0.0) {
            wSumRaw += wt;
            live += 1u;
            if (id == targetId) wTarget = wt;
        }
    }
    if (!(wTarget > 0.0) || live == 0u || !(wSumRaw > 0.0) || !(finMass > 0.0)) return 0.0;
    float allMass = distMass + finMass;
    if (!(allMass > 0.0)) return 0.0;
    float pDistCond = distMass > 0.0 ? distMass / allMass : 0.0;
    float pf = 1.0 - pDistCond;
    float pFinJoint = rest * pf;
    if (!(pf > 0.0) || !(pFinJoint > 0.0)) return 0.0;
    if (live == 1u) return pFinJoint;
    float floorW = 1.e-6 * wSumRaw;
    float wSum = wSumRaw + float(live) * floorW;
    float outPmf = pFinJoint * ((wTarget + floorW) / wSum);
    return outPmf > 0.0 ? outPmf : 0.0;
}

#include "light_tree.glsl"

float finiteLightPmf(uint id, vec3 ltP, vec3 ltN) {
    if (cam.lightTree != 0u) return ltPmf(id, ltP, ltN);
    if (smallLightActive()) return smallLightPmf(id, ltP, ltN);
    return (1.0 - cam.envP) * objects[id].ny.w;
}

LightPick pickEmitter(vec3 ltP, vec3 ltN, float choice) {
    if (cam.lightTree != 0u) return ltSample(ltP, ltN, choice);
    if (smallLightActive()) return smallLightSample(ltP, ltN, choice);
    uint low = 0u;
    uint high = cam.lights - 1u;
    while (low < high) {
        uint mid = low + ((high - low) >> 1u);
        if (objects[objects[mid].light].nz.w > choice) high = mid; else low = mid + 1u;
    }
    uint id = objects[low].light;
    return LightPick(id, (1.0 - cam.envP) * objects[id].ny.w);
}

float uniformPanelPdf(Object m, float pick, vec3 d, float dist) {
    if (studioBackface(m, -d)) return 0.0;
    return pick * sq(dist) / max(1.e-15, abs(dot(d, m.z.xyz)) * m.nx.w);
}

float lightPdf(uint id, Ray r, float dist, vec3 ltP, vec3 ltN) {
    Object m = objects[id];
    if (studioBackface(m, -r.d)) return 0.0;
    float p = uniformPanelPdf(m, finiteLightPmf(id, ltP, ltN), r.d, dist);
    if (p <= 0.0) return 0.0;
    return p * portalDensity(m, r, dist);
}

vec3 pointFlux(Object m, vec3 outgoing, float d2) {
    float cone = 1.0;
    if (m.cone.y >= 0.0) {
        cone = smoothRange(m.cone.y, m.cone.x, dot(outgoing, m.z.xyz));
    }
    if (hasMaps && m.lamp.y > 0.0) {
        // Match IesProfile.to_map: theta from nadir (+z) in [0, pi] -> v, phi = atan2(y, x) -> u.
        float v = acos(clamp(dot(outgoing, m.z.xyz), -1.0, 1.0)) / pi;
        float lx = dot(outgoing, m.x.xyz);
        float ly = dot(outgoing, m.y.xyz);
        float u = 0.0;
        if (lx * lx + ly * ly > 1.e-12) {
            float phi = atan(ly, lx);
            u = phi / tau + (phi < 0.0 ? 1.0 : 0.0);
        }
        cone *= max(0.0, textureMap(m.lamp.y, false, vec2(u, v), 0.0).x);
    }
    return m.emit.xyz * (cone / (m.cone.z + d2));
}

vec3 emittedObject(Object m, vec3 p, vec3 dir) {
    if (studioBackface(m, dir)) return vec3(0.0);
    if (m.finish.w == 3.0 || m.finish.w == 7.0) {
        vec3 q = p - m.offset.xyz;
        return m.emit.xyz * sq(cos(pi * dot(m.nx.xyz, q)) * cos(pi * dot(m.ny.xyz, q)));
    }
    if (m.finish.w == 5.0) {
        float z = dot(m.z.xyz, dir);
        if (z <= m.cone.y) return vec3(0.0);
        float k = smoothRange(m.cone.y, m.cone.x, z);
        float x = dot(unit(m.x.xyz), dir) / z;
        float y = dot(unit(m.y.xyz), dir) / z;
        if (m.cone.z > 0.0) {
            float e = min(0.012, m.cone.z * 0.1);
            k *= 1.0 - smoothRange(m.cone.z - e, m.cone.z, abs(x));
        }
        if (m.cone.w > 0.0) {
            float e = min(0.012, m.cone.w * 0.1);
            k *= 1.0 - smoothRange(m.cone.w - e, m.cone.w, abs(y));
        }
        if (hasMaps && m.lamp.y != 0.0) {
            float radius = sqrt(max(0.0, 1.0 - sq(m.cone.y))) / m.cone.y;
            vec2 uv = vec2(0.5) + vec2(x, -y) * (0.5 / radius);
            k *= textureMap(m.lamp.y, false, uv, 0.0).x;
        }
        return m.emit.xyz * k;
    }
    return m.emit.xyz;
}

vec3 emitted(uint id, vec3 p, vec3 dir) {
    return emittedObject(objects[id], p, dir);
}

LightSample proposeLight(vec3 p, vec3 ltP, vec3 ltN, float a, float b, float u) {
    if (u < cam.envP || cam.envP == 1.0) {
        // Row-then-column binary search on the flat CDF (matches dome.c and
        // keeps the column probes within one contiguous row without division).
        uint nx = cam.skySize.x;
        uint row = 0u;
        uint rowEnd = cam.skySize.y;
        while (row + 1u < rowEnd) {
            uint mid = row + ((rowEnd - row) >> 1u);
            if (skyTexel(mid * nx).w <= a) row = mid; else rowEnd = mid;
        }
        uint rowBase = row * nx;
        uint low = rowBase;
        uint end = rowBase + nx;
        while (low + 1u < end) {
            uint mid = low + ((end - low) >> 1u);
            if (skyTexel(mid).w <= a) low = mid; else end = mid;
        }
        vec4 v = skyTexel(low);
        float cdfNext = skyTexel(low + 1u).w;
        float span = cdfNext - v.w;
        float t = span > 0.0 ? saturate((a - v.w) / max(1.e-20, span)) : 0.0;
        uint col = low - rowBase;
        float phi = tau * (0.5 - (float(col) + t) / float(nx)) + cam.env.z;
        float k = pi / float(cam.skySize.y);
        float y = float(row);
        float mu = mix(cos(k * y), cos(k * (y + 1.0)), b);
        float r = sqrt(saturate(1.0 - mu * mu));
        if (skyLinear()) {
            v.xyz = skyBilinear((float(col) + t) / float(nx), acos(clamp(mu, -1.0, 1.0)) / pi);
        }
        return skyCellFrom(row, v, cdfNext, vec3(r * sin(phi), mu, r * cos(phi)));
    }
    if (cam.lights == 0u) return emptyLight();
    float choice = (u - cam.envP) / (1.0 - cam.envP);
    LightPick chosen = pickEmitter(ltP, ltN, choice);
    if (chosen.id == none) return emptyLight();
    Object m = objects[chosen.id];
    float pick = chosen.pmf;
    if (m.finish.w == 8.0) {
        vec3 to = m.offset.xyz - p;
        float d2 = dot(to, to);
        float r = m.lamp.z;
        vec3 d = vec3(0.0);
        float dist = 0.0;
        float gain = 1.0;
        if (r > 0.0) {
            float r2 = r * r;
            if (d2 > r2) {
                float s2 = saturate(r2 / d2);
                float h = s2 / (1.0 + sqrt(max(0.0, 1.0 - s2)));
                float k = a * h;
                d = basis(to * inversesqrt(d2)) * vec3(disk(b, max(0.0, k * (2.0 - k))), 1.0 - k);
                float along = dot(to, d);
                vec3 lateral = to - along * d;
                dist = max(0.0, along - sqrt(max(0.0, r2 - dot(lateral, lateral))));
                gain = 2.0 / (2.0 - h);
            } else {
                float z = 1.0 - 2.0 * a;
                vec3 delta = to + r * vec3(disk(b, max(0.0, 1.0 - z * z)), z);
                float sd2 = dot(delta, delta);
                if (sd2 <= 1.e-12) return emptyLight();
                dist = sqrt(sd2);
                d = delta / dist;
            }
        } else {
            if (d2 <= 0.0) return emptyLight();
            dist = sqrt(d2);
            d = to / dist;
        }
        return LightSample(d, dist, pointFlux(m, -d, d2) * gain, pick, true, uint(m.cone.w), m.lamp.w);
    }
    if (m.finish.w == 6.0) {
        float c = m.cone.x;
        if (c >= 1.0) return LightSample(-m.z.xyz, far, m.emit.xyz, pick, true, 0u, 1.0);
        float z = 1.0 - a * (1.0 - c);
        vec3 d = basis(-m.z.xyz) * vec3(disk(b, max(0.0, 1.0 - z * z)), z);
        float pdf = 1.0 / (tau * (1.0 - c));
        return LightSample(d, far, m.emit.xyz * (2.0 / (1.0 + c)) * pdf, pick * pdf, false, 0u, 1.0);
    }
    vec4 pt = portalDraw(m, p, a, b);
    vec3 q = pt.xyz;
    vec3 diff = q - p;
    float dist = length(diff);
    if (dist < 1.e-8) return emptyLight();
    vec3 d = diff / dist;
    float pdf = uniformPanelPdf(m, pick, d, dist) * pt.w;
    if (pdf <= 0.0) return emptyLight();
    vec3 power = emittedObject(m, q, -d);
    return LightSample(d, dist, power, pdf, lampHiddenField(m), lampIgnore(m), lampSpecScale(m));
}

struct Split { vec3 total, diff; };

Split direct(Surface s, Closure l, Net n, uint key, bool last) {
    Split zero = Split(vec3(0.0), vec3(0.0));
    if (cam.lights == 0u && cam.envP <= 0.0) return zero;
    vec3 u = vec3(draw(n, key + 5u), draw(n, key + 6u), draw(n, key + 7u));
    // Keep one query point across translucent-sheet flips so NEE and BSDF-hit
    // MIS evaluate the exact same selection PMF.
    vec3 ltP = surfOffset(s, s.geometric);
    vec3 ltN = (cam.lightTree != 0u || smallLightActive()) ? lightPickNormal(s, l) : vec3(0.0);
    vec3 p = ltP;
    LightSample light = proposeLight(p, ltP, ltN, u.x, u.y, u.z);
    if (l.through > 0.0 && dot(light.d, s.axes[2]) < 0.0) {
        p = surfOffset(s, -s.geometric);
        light = proposeLight(p, ltP, ltN, u.x, u.y, u.z);
    }
    if (!(light.pdf > 0.0) || peak(light.power) <= 0.0) return zero;
    Response e = evaluate(l, light.d, s.axes);
    e.spec *= light.specularScale;
    vec3 brdf = e.matte + e.spec;
    if (peak(brdf) <= 0.0) return zero;
    float w = (last || light.delta) ? 1.0 : balance(light.pdf, e.pdf);
    float scale = w / light.pdf;
    vec3 flux = light.power * (scale * brdf);
    if (peak(flux) <= 0.0) return zero;
    vec3 diff = light.power * (scale * e.matte);
    vec4 vis = visibilitySkipped(Ray(p, light.d), light.dist, light.skip);
    if (peak(vis.xyz) <= 0.0) return zero;
    // A BSDF continuation ray stops on an ignored shadow_group occluder, so NEE owns the full weight.
    if (vis.w > 0.0 && w > 1.e-12 && w < 1.0) { flux /= w; diff /= w; }
    return Split(vis.xyz * flux, vis.xyz * diff);
}
