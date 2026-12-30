// SAOH many-light BVH traversal mirroring src/gpu/light_tree_sample.h,
// lt_sample/lt_pmf in src/linux/trace/light.c, and gpu/light_tree.wgsl.inc.
// Reads the host-built BsLightTreeHeader / BsLightTreeNode[] / order[] /
// BsLightTreeDistant[] buffer packed into cam.tree[] when cam.lightTree != 0u.
const uint ltFlagTwoSided = 1u;
const uint ltFlagOmni = 2u;
const uint ltHeaderWords = 16u;
const uint ltNodeWords = 16u;

float ltF32(uint word) { return uintBitsToFloat(cam.tree[word]); }

float ltSinSub(float sa, float ca, float sb, float cb) {
    return ca >= cb ? 0.0 : clamp(sa * cb - ca * sb, 0.0, 1.0);
}

float ltImportance(uint nodeOff, vec3 p, vec3 n) {
    float flux = ltF32(nodeOff + 3u);
    if (!(flux > 0.0)) return 0.0;
    vec3 bmin = vec3(ltF32(nodeOff), ltF32(nodeOff + 1u), ltF32(nodeOff + 2u));
    vec3 bmax = vec3(ltF32(nodeOff + 4u), ltF32(nodeOff + 5u), ltF32(nodeOff + 6u));
    vec3 pc = 0.5 * (bmin + bmax);
    vec3 h = 0.5 * (bmax - bmin);
    float r2 = dot(h, h);
    vec3 toC = pc - p;
    float d2c = dot(toC, toC);
    vec3 db = p - clamp(p, bmin, bmax);
    float d2Box = dot(db, db);
    bool hasN = dot(n, n) > 0.25;
    uint flags = cam.tree[nodeOff + 15u];
    bool omni = (flags & ltFlagOmni) != 0u;
    bool two = (flags & ltFlagTwoSided) != 0u;
    float scaleEps = 1.e-5 * max(1.0, sqrt(d2c) + sqrt(r2));

    float maxNd = 0.0;
    if (hasN) {
        maxNd = dot(n, toC) + dot(abs(n), h);
        if (maxNd <= -scaleEps) return 0.0;
    }
    float cosO = ltF32(nodeOff + 7u);
    vec3 axis = vec3(ltF32(nodeOff + 8u), ltF32(nodeOff + 9u), ltF32(nodeOff + 10u));
    float cosE = ltF32(nodeOff + 11u);
    float sinO = sqrt(max(0.0, 1.0 - cosO * cosO));
    if (!omni && !two && cosO > 0.0 && cosE >= 0.0) {
        float sinE = sqrt(max(0.0, 1.0 - cosE * cosE));
        float cosOe = cosO * cosE - sinO * sinE;
        if (cosOe >= 0.0) {
            float maxAd = -dot(axis, toC) + dot(abs(axis), h);
            float req = max(0.0, cosOe - 2.e-4) * sqrt(d2Box);
            if (maxAd <= req - scaleEps) return 0.0;
        }
    }
    float emitF = 1.0, recvF = 1.0;
    if (d2c > r2 * 1.0002 && d2c > 1.e-20) {
        float invDc = 1.0 / sqrt(d2c);
        vec3 wi = toC * invDc;
        float sinU = min(1.0, sqrt(r2) * invDc);
        float cosU = sqrt(max(0.0, 1.0 - sinU * sinU));
        if (!omni) {
            float cosT = -dot(axis, wi);
            if (two) cosT = abs(cosT);
            cosT = clamp(cosT, -1.0, 1.0);
            float sinT = sqrt(max(0.0, 1.0 - cosT * cosT));
            float cosT1 = ltCosSub(sinT, cosT, sinO, cosO);
            float sinT1 = ltSinSub(sinT, cosT, sinO, cosO);
            float cosTp = ltCosSub(sinT1, cosT1, sinU, cosU);
            if (cosTp <= cosE - 2.e-4) return 0.0;
            emitF = cosE >= 0.0 ? max(cosTp, 1.e-4) : max(cosTp, 0.25);
        }
        if (hasN) {
            float cosI = clamp(dot(n, wi), -1.0, 1.0);
            float sinI = sqrt(max(0.0, 1.0 - cosI * cosI));
            float cosIp = ltCosSub(sinI, cosI, sinU, cosU);
            if (cosIp <= -2.e-4) return 0.0;
            recvF = max(cosIp, 1.e-4);
        }
    } else {
        if (hasN && d2Box > 1.e-12) {
            recvF = clamp(maxNd / sqrt(max(d2Box, maxNd * maxNd)), 1.e-4, 1.0);
        }
        if (!omni && !two && cosO > 0.9999 && cosE >= 0.0 && d2Box > 1.e-12) {
            float ad = -dot(axis, toC) + dot(abs(axis), h);
            emitF = clamp(ad / sqrt(max(d2Box, ad * ad)), 1.e-4, 1.0);
        }
    }
    float d2Eff = max(d2c, max(0.25 * r2, 1.e-4));
    float imp = (flux * emitF * recvF) / d2Eff;
    uint bits = floatBitsToUint(imp);
    if (bits >= 0x80000000u || bits == 0u || bits > 0x7f800000u) return 0.0;
    return bits == 0x7f800000u ? 1.e30 : min(imp, 1.e30);
}

float ltBranchProb(uint leftOff, uint rightOff, vec3 p, vec3 n) {
    float wl = ltImportance(leftOff, p, n);
    float wr = ltImportance(rightOff, p, n);
    if (wl <= 0.0 && wr <= 0.0) {
        wl = ltF32(leftOff + 3u);
        wr = ltF32(rightOff + 3u);
        if (wl <= 0.0 && wr <= 0.0) return 0.5;
    }
    if (wr <= 0.0) return 1.0;
    if (wl <= 0.0) return 0.0;
    float pl = 0.0;
    if (wl >= wr) { pl = 1.0 / (1.0 + wr / wl); }
    else { float r = wl / wr; pl = r / (1.0 + r); }
    return clamp(pl, 1.e-6, 1.0 - 1.e-6);
}

LightPick ltSample(vec3 p, vec3 n, float uIn) {
    float oneMinusUlp = uintBitsToFloat(0x3f7fffffu);
    float u = clamp(uIn, 0.0, oneMinusUlp);
    uint distCount = cam.tree[3u];
    float pDistCond = ltF32(8u);
    if (distCount > 0u && u < pDistCond) {
        float ud = min(u / pDistCond, oneMinusUlp);
        uint distOff = cam.tree[6u];
        uint left = 0u, right = distCount - 1u;
        while (left < right) {
            uint mid = (left + right) >> 1u;
            if (ud >= ltF32(distOff + 2u * mid + 1u)) left = mid + 1u; else right = mid;
        }
        uint id = cam.tree[distOff + 2u * left];
        float pmf = objects[id].ny.w * (1.0 - cam.envP);
        if (!(pmf > 0.0)) return LightPick(none, 0.0);
        return LightPick(id, pmf);
    }
    if (pDistCond > 0.0) {
        float pf = 1.0 - pDistCond;
        if (pf <= 0.0) return LightPick(none, 0.0);
        u = min((u - pDistCond) / pf, oneMinusUlp);
    }
    uint finiteCount = cam.tree[2u];
    if (finiteCount == 0u) return LightPick(none, 0.0);
    uint guard = cam.tree[7u] + 2u;
    uint idx = 0u;
    float pmf = 1.0;
    for (uint it = 0u; it < guard; it++) {
        uint off = ltHeaderWords + idx * ltNodeWords;
        uint childOrLight = cam.tree[off + 12u];
        if (cam.tree[off + 14u] <= 1u) {
            float outPmf = pmf * ltF32(9u);
            if (!(outPmf > 0.0)) return LightPick(none, 0.0);
            return LightPick(childOrLight, outPmf);
        }
        uint li = idx + 1u, ri = childOrLight;
        float pl = ltBranchProb(ltHeaderWords + li * ltNodeWords, ltHeaderWords + ri * ltNodeWords, p, n);
        if (pl >= 1.0) { idx = li; }
        else if (pl <= 0.0) { idx = ri; }
        else if (u < pl) { u = min(u / pl, oneMinusUlp); pmf *= pl; idx = li; }
        else { float pr = 1.0 - pl; u = min((u - pl) / pr, oneMinusUlp); pmf *= pr; idx = ri; }
    }
    return LightPick(none, 0.0);
}

float ltPmf(uint lightIdx, vec3 p, vec3 n) {
    if (lightIdx >= cam.tree[4u]) return 0.0;
    uint rank = cam.tree[cam.tree[5u] + lightIdx];
    if (rank >= cam.tree[2u]) return 0.0;
    uint guard = cam.tree[7u] + 2u;
    uint idx = 0u;
    float pmf = 1.0;
    for (uint it = 0u; it < guard; it++) {
        uint off = ltHeaderWords + idx * ltNodeWords;
        if (cam.tree[off + 14u] <= 1u) return ltF32(9u) * pmf;
        uint li = idx + 1u, ri = cam.tree[off + 12u];
        uint lOff = ltHeaderWords + li * ltNodeWords;
        float pl = ltBranchProb(lOff, ltHeaderWords + ri * ltNodeWords, p, n);
        if (rank < cam.tree[lOff + 13u] + cam.tree[lOff + 14u]) { pmf *= pl; idx = li; }
        else { pmf *= 1.0 - pl; idx = ri; }
        if (pmf <= 0.0) return 0.0;
    }
    return 0.0;
}