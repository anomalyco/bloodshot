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
    if ((hasFiber && l.fiber) || l.through > 0.0) return vec3(0.0);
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
